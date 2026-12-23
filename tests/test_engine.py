"""The streaming engine must give the same bits as a full pass, however it is driven."""
import numpy as np
import pytest
from pathlib import Path
from pretick import Engine

ROOT = Path(__file__).resolve().parents[1]


def bits(a):
    return np.asarray(a, np.float32).view(np.int32)


@pytest.fixture(scope="module")
def engine():
    return Engine.from_file(ROOT / "weights" / "fi2010_k100.bin")


@pytest.fixture(scope="module")
def rows():
    return np.fromfile(ROOT / "web" / "rows.f32", "<f4").reshape(-1, 40)[:900]


@pytest.fixture(scope="module")
def reference(engine, rows):
    return engine.run(rows, full=True)


def test_same_bits_as_full_pass(engine, rows, reference):
    assert (bits(engine.run(rows)) == bits(reference)).all()


@pytest.mark.parametrize("prepare", ["never", "a little", "random"])
def test_same_bits_whatever_happens_between_ticks(engine, rows, reference, prepare):
    """A burst can leave no time to prepare. That may cost time, never correctness."""
    rng = np.random.default_rng(1)
    engine.reset()
    got = []
    for row in rows:
        y = engine.tick(row)
        if y is not None:
            got.append(y)
        if prepare == "a little":
            engine.prepare(5)
        elif prepare == "random" and rng.random() < 0.4:
            engine.prepare(int(rng.integers(0, 120)))
    assert (bits(got) == bits(reference)).all()


def test_same_bits_on_random_numbers(engine):
    x = np.random.default_rng(0).normal(size=(400, 40)).astype(np.float32)
    assert (bits(engine.run(x)) == bits(engine.run(x, full=True))).all()


def test_no_look_ahead_and_no_memory_past_100_rows(engine, rows):
    """Changing row t must not move earlier answers, nor any answer from t+100 on."""
    a = engine.run(rows)
    x = rows.copy(); x[300] *= 1.5
    changed = np.flatnonzero((bits(engine.run(x)) != bits(a)).any(1)) + 99
    assert changed.min() == 300 and changed.max() <= 399


def test_first_answer_comes_with_row_100(engine, rows):
    engine.reset()
    assert [engine.tick(r) is None for r in rows[:101]] == [True] * 99 + [False] * 2


def test_bad_shapes_are_refused(engine):
    with pytest.raises(ValueError):
        engine.tick(np.zeros(39))
    with pytest.raises(ValueError):
        engine.full(np.zeros((99, 40)))
    with pytest.raises(ValueError):
        Engine(np.zeros(10))


def test_matches_pytorch():
    torch = pytest.importorskip("torch")
    from pretick.model import DeepLOB
    torch.manual_seed(3)
    model = DeepLOB()
    x = torch.randn(64, 1, 100, 40)
    model.train(); model(x)                      # gives batch norm real statistics
    model.eval()
    e = Engine(model.state_dict())
    with torch.no_grad():
        want = model.double()(x[:16].double()).numpy()
    got = np.stack([e.full(x[i, 0].numpy()) for i in range(16)])
    assert np.abs(got - want).max() < 5e-6
