"""Merge raw benchmark output into results/results.json, the web page, and the paper's numbers.

    python tools/collect.py bench.json baselines.json accuracy_authors.json accuracy_ours.json "CPU name"
"""
import json, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = Path(__file__).resolve().parents[1]
bench, base, acc_a, acc_o = (json.loads(Path(p).read_text()) for p in sys.argv[1:5])
R = dict(cpu=sys.argv[5], bench=bench, baselines=base, accuracy=dict(authors_weights=acc_a, our_weights=acc_o))
(ROOT / "results/results.json").write_text(json.dumps(R, indent=1))

rows = [("pretick", bench["tick"]), ("ONNX Runtime, full window", base["onnxruntime"]),
        ("This engine, full window", bench["full"]), ("PyTorch, full window", base["pytorch"])]
rows = [dict(name=n, p50=v["p50"], p99=v["p99"]) for n, v in rows]
page = ROOT / "web/index.html"
page.write_text(re.sub(r"/\*RESULTS\*/.*?</script>", lambda m: "/*RESULTS*/" + json.dumps(dict(cpu=R["cpu"], rows=rows)) + "</script>", page.read_text("utf-8"), flags=re.S), "utf-8")

f = lambda x: f"{x:,.1f}" if x < 100 else f"{x:,.0f}"
ok = [r["gap_us"] for r in bench["replay"] if r["engine"] == "pretick" and r["p50"] < 100]
okf = [r["gap_us"] for r in bench["replay"] if r["engine"] == "full" and r["p50"] < 2 * bench["full"]["p50"]]
M = dict(TickMed=f(bench["tick"]["p50"]), TickTail=f(bench["tick"]["p99"]), CritMed=f(bench["prepare_critical"]["p50"]),
         RestMed=f(bench["prepare_rest"]["p50"]), FullMed=f(bench["full"]["p50"]), FullTail=f(bench["full"]["p99"]),
         OrtMed=f(base["onnxruntime"]["p50"]), OrtTail=f(base["onnxruntime"]["p99"]), PtMed=f(base["pytorch"]["p50"]), PtTail=f(base["pytorch"]["p99"]),
         VsOrt=str(round(base["onnxruntime"]["p50"] / bench["tick"]["p50"])), VsPt=str(round(base["pytorch"]["p50"] / bench["tick"]["p50"])),
         VsOrtTail=str(round(base["onnxruntime"]["p99"] / bench["tick"]["p99"])),
         GapOk=f"{min(ok):g}", GapOkFull=f"{min(okf):,.0f}", Preds=f'{acc_a["predictions"]:,}', Differ=str(acc_a["predictions_with_any_different_bit"]),
         AccA=f'{100*acc_a["accuracy"]:.2f}', AccO=f'{100*acc_o["accuracy"]:.2f}', FoneO=f'{100*acc_o["macro_f1"]:.2f}', FoneA=f'{100*acc_a["macro_f1"]:.2f}',
         TorchV=base["versions"]["torch"].split("+")[0], OrtV=base["versions"]["onnxruntime"], Cpu=R["cpu"])
(ROOT / "paper/numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
readme = (ROOT / "tools/README.template.md").read_text("utf-8")
for k, v in M.items(): readme = readme.replace(f"@{k}@", v)
assert not re.search(r"@[A-Z][A-Za-z]+@", readme)
(ROOT / "README.md").write_text(readme, "utf-8")
print(json.dumps(M, indent=1))

INK, BLUE, CORAL, SOFT, PAPER = "#16205c", "#2447e0", "#ff5647", "#6c749c", "#fbfcfe"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#d5daee"})
fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=170, facecolor=PAPER); ax.set_facecolor(PAPER)
for name, c, lab, xy in (("full", CORAL, "Usual way", (330, 2.2e3)), ("pretick", BLUE, "pretick", (330, 45))):
    r = [q for q in bench["replay"] if q["engine"] == name]
    x = [1e6 / q["gap_us"] for q in r]
    ax.plot(x, [q["p50"] for q in r], color=c, lw=2.4, marker="o", ms=4); ax.text(*xy, lab, color=c, weight="bold", ha="left")
ax.set(xscale="log", yscale="log", ylim=(4, 6e6), xlabel="Order-book updates per second"); ax.set_ylabel("Median time from tick to answer")
ax.set_yticks([10, 1e2, 1e3, 1e4, 1e5, 1e6], ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s"]); ax.set_xticks([200, 1000, 10000], ["200", "1,000", "10,000"]); ax.minorticks_off()
ax.grid(axis="y", color="#e4e8f5", lw=.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0); fig.tight_layout(); fig.savefig(ROOT / "assets/load.png", facecolor=PAPER); fig.savefig(ROOT / "paper/load.pdf", facecolor="white")
