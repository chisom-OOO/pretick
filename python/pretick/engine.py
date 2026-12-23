"""Thin ctypes wrapper around the C++ engine."""
import ctypes as ct
from pathlib import Path
import numpy as np
from .export import flatten

_F = ct.POINTER(ct.c_float)


def _library():
    here = Path(__file__).parent
    found = [p for p in here.glob("_core*") if p.suffix in (".so", ".dll", ".dylib", ".pyd")]
    if not found:
        raise ImportError("the C++ core is not built; run `pip install .` from the repository")
    lib = ct.CDLL(str(found[0]))
    lib.pt_sizeof.restype = lib.pt_weight_floats.restype = ct.c_size_t
    lib.pt_weights.restype, lib.pt_weights.argtypes = _F, [ct.c_void_p]
    lib.pt_reset.argtypes = lib.pt_prepare_critical.argtypes = [ct.c_void_p]
    lib.pt_tick.argtypes = lib.pt_full.argtypes = [ct.c_void_p, _F, _F]
    lib.pt_prepare.argtypes = [ct.c_void_p, ct.c_int]
    lib.pt_run.argtypes = [ct.c_void_p, _F, ct.c_int, _F, ct.c_int]
    return lib


def _ptr(a):
    return a.ctypes.data_as(_F)


class Engine:
    """DeepLOB, one tick at a time.

        engine = Engine.from_file("weights/fi2010_k100.bin")   # or Engine(model.state_dict())
        for row in feed:                    # row: 40 float32 values
            scores = engine.tick(row)       # None for the first 99 rows
            act_on(scores)
            engine.prepare()                # get ready for the next tick
    """

    def __init__(self, weights):
        self._lib = _library()
        w = flatten(weights) if hasattr(weights, "keys") else np.asarray(weights, "<f4")
        if w.size != self._lib.pt_weight_floats():
            raise ValueError(f"expected {self._lib.pt_weight_floats()} weights, got {w.size}")
        self._mem = np.zeros(self._lib.pt_sizeof() + 64, np.uint8)
        self._e = self._mem.ctypes.data + (-self._mem.ctypes.data) % 64
        np.ctypeslib.as_array(self._lib.pt_weights(self._e), (w.size,))[:] = w
        self._out = np.zeros(3, np.float32)
        self.reset()

    @classmethod
    def from_file(cls, path):
        return cls(np.fromfile(path, "<f4"))

    def reset(self):
        self._lib.pt_reset(self._e)

    def tick(self, row):
        row = np.ascontiguousarray(row, np.float32)
        if row.shape != (40,):
            raise ValueError("a row is 40 numbers: ask price, ask size, bid price, bid size, for 10 levels")
        return self._out.copy() if self._lib.pt_tick(self._e, _ptr(row), _ptr(self._out)) else None

    def prepare(self, steps=1 << 30):
        """Do work the next tick would otherwise wait for. True if some is left (see `steps`)."""
        return bool(self._lib.pt_prepare(self._e, steps))

    def full(self, window):
        """The usual way: the whole network over a (100, 40) window."""
        window = np.ascontiguousarray(window, np.float32)
        if window.shape != (100, 40):
            raise ValueError("a window is (100, 40)")
        out = np.zeros(3, np.float32)
        self._lib.pt_full(self._e, _ptr(window), _ptr(out))
        return out

    def run(self, rows, full=False):
        """Scores for every row from the 100th on, streaming (default) or by full windows."""
        rows = np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2 or rows.shape[1] != 40 or len(rows) < 100:
            raise ValueError("rows must be (n >= 100, 40)")
        out = np.zeros((len(rows) - 99, 3), np.float32)
        self._lib.pt_run(self._e, _ptr(rows), len(rows), _ptr(out), int(full))
        return out
