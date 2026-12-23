<p align="center"><a href="https://chisom-ooo.github.io/pretick/"><img src="assets/demo.gif" width="100%" alt="Live order-book heatmap with DeepLOB's predictions beside it"></a></p>

# pretick

**DeepLOB for live order books, with 99% of the work done before the tick arrives.**

[Live demo](https://chisom-ooo.github.io/pretick/) &nbsp; [Paper (PDF)](paper/pretick.pdf) &nbsp; ![tests](https://github.com/chisom-OOO/pretick/actions/workflows/test.yml/badge.svg)

[DeepLOB](https://arxiv.org/abs/1808.03668) (Zhang, Zohren and Roberts, 2019) reads the last 100 updates of an order book and predicts whether the price is about to go up, down or nowhere. The usual code re-reads all 100 every time one new update comes in.

pretick reads only the new one. It takes any trained DeepLOB, needs no retraining, and gives **the same answer down to the last bit**.

| One CPU core, one tick at a time | Typical | Slowest 1% |
|---|---:|---:|
| **pretick** | **@TickMed@ µs** | **@TickTail@ µs** |
| ONNX Runtime | @OrtMed@ µs | @OrtTail@ µs |
| This engine, re-reading the whole window | @FullMed@ µs | @FullTail@ µs |
| PyTorch | @PtMed@ µs | @PtTail@ µs |

Checked on all @Preds@ test windows of the FI-2010 benchmark with the original authors' released weights: **@Differ@ answers differ by even one bit**, and accuracy is @AccA@%, the figure their notebook reports.

## How it works

<img src="assets/cone.png" width="100%" alt="Seven stages of the network. Only the newest one to three cells in each depend on the new tick.">

Each strip is a stage of the network and each cell is a moment in time. Only the coral cells depend on the update that just arrived. The rest is worked out in the gap before it.

1. **Convolutions.** One new row in means one new row out. Three quarters of that row's sum is also added up early.
2. **Window edges.** The inception layers pad with zeros, so the rows at both ends of a window are special. They are tracked separately.
3. **The LSTM.** Every window starts it from zero, so its memory can't just be carried over. pretick keeps one LSTM going for each of the next 78 windows and moves them all along together.
4. **Most urgent first.** After each answer it prepares what the very next tick needs (@CritMed@ µs), then the rest (@RestMed@ µs). A burst of ticks can cost time, never correctness.

<img src="assets/load.png" width="78%" alt="Time from tick to answer against update rate. The usual way falls behind past about 1,000 updates a second, pretick past about 11,000.">

## Use it

```
pip install git+https://github.com/chisom-OOO/pretick
```

No Visual Studio or gcc needed: the build brings its own compiler.

```python
from pretick import Engine

engine = Engine(model.state_dict())      # your trained DeepLOB
# or: Engine.from_file("weights/fi2010_k100.bin")

for row in feed:                         # 40 numbers: ask price, ask size, bid price, bid size x 10 levels
    scores = engine.tick(row)            # up, flat, down. None for the first 99 rows
    engine.prepare()                     # get ready for the next tick
```

The core is one C++ header with no dependencies, [`cpp/pretick.hpp`](cpp/pretick.hpp). The same file compiles to the 67 KB WebAssembly behind the demo.

## When it doesn't apply

- **Each window normalised by its own mean.** Then every row changes with every tick, and nothing can be done early. Normalise with fixed or previous-day statistics, as FI-2010 does.
- **Transformers and MLP mixers** such as TLOB and MLPLOB. They mix all 100 rows together, so most of their work really does need the new tick.
- **Making money.** A faster prediction is not a better one.

Timings are from one shared cloud machine (@Cpu@), without the network or feed handler.

## Reproduce it

```
python tools/prepare_fi2010.py data      # the four FI-2010 files, see the note inside
python tools/train.py --data data --out weights/mine.pt
python tools/export.py weights/mine.pt weights/mine.bin
python tools/evaluate.py weights/mine.bin data/test.npy
g++ -O3 -march=native -std=c++17 -ffp-contract=fast -o bench/bench bench/bench.cpp
```

The bundled weights are our own (@AccO@% test accuracy, three epochs). Raw benchmark output is in [`results/`](results/results.json).

## Cite

```bibtex
@software{obidimalor2026pretick,
  author = {Obidimalor, Chisom},
  title  = {pretick: bit-identical streaming inference for DeepLOB},
  year   = {2026},
  url    = {https://github.com/chisom-OOO/pretick}
}
```

Please also cite the model it runs, [DeepLOB](https://doi.org/10.1109/TSP.2019.2907260), and the data, [FI-2010](https://doi.org/10.1002/for.2543) (CC BY 4.0).

Related work worth knowing: [continual-inference](https://github.com/LukasHedegaard/continual-inference) and [StreamiNNC](https://doi.org/10.1609/aaai.v39i17.33958) stream convolutions, [Zegers and Van hamme](https://arxiv.org/abs/2009.00551) stagger LSTM states, and [RESYNC](https://arxiv.org/abs/2611.16523) gives approximate answers for a wider range of models. [LightTrader](https://doi.org/10.1109/HPCA56546.2023.10070930) and [deeplob-fpga](https://github.com/Rafi-1410/deeplob-fpga) run DeepLOB-style models on special hardware, and [inference-optimization](https://github.com/jakubkuceradev/inference-optimization) gets a much smaller model to 5.6 µs on a CPU.

MIT licence.
