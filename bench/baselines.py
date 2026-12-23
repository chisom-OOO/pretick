"""PyTorch and ONNX Runtime on the same windows, one thread, batch of one. Prints JSON."""
import json, sys, time
from pathlib import Path
import numpy as np, torch, onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pretick.model import DeepLOB

sd, rows = sys.argv[1], np.fromfile(sys.argv[2], "<f4").reshape(-1, 40)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
torch.set_num_threads(1)
m = DeepLOB().eval(); m.load_state_dict(torch.load(sd, weights_only=True))
W = np.lib.stride_tricks.sliding_window_view(rows[: n + 99], 100, axis=0).transpose(0, 2, 1)


def timed(f, warm=200):
    t = []
    for i in range(n):
        x = np.ascontiguousarray(W[i])[None, None]
        a = time.perf_counter_ns(); f(x); t.append((time.perf_counter_ns() - a) / 1e3)
    t = np.array(t[warm:])
    return {k: round(float(np.percentile(t, q)), 2) for k, q in (("p50", 50), ("p90", 90), ("p99", 99), ("p999", 99.9))}


out = {}
with torch.inference_mode():
    out["pytorch"] = timed(lambda x: m(torch.from_numpy(x)))
torch.onnx.export(m, torch.zeros(1, 1, 100, 40), "/tmp/deeplob.onnx", input_names=["x"], output_names=["y"], dynamo=False)
o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
s = ort.InferenceSession("/tmp/deeplob.onnx", o, providers=["CPUExecutionProvider"])
out["onnxruntime"] = timed(lambda x: s.run(None, {"x": x}))
out["versions"] = dict(torch=torch.__version__, onnxruntime=ort.__version__)
print(json.dumps(out, indent=1))
