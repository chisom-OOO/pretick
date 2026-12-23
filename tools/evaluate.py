"""Every test-set prediction, both ways: same bits? same accuracy?

    python tools/evaluate.py weights.bin test.npy [--skip-full]
"""
import json, sys, time
import numpy as np
from pretick import Engine

e = Engine.from_file(sys.argv[1]); z = np.load(sys.argv[2])
rows, y = z[:, :40].copy(), z[99:, 44].astype(int) - 1
t = time.time(); a = e.run(rows); ts = time.time() - t
p = a.argmax(1); C = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
f1 = np.mean(2 * C.diagonal() / (C.sum(0) + C.sum(1)))
r = dict(predictions=len(y), accuracy=float((p == y).mean()), macro_f1=float(f1), stream_seconds=round(ts, 1))
if "--skip-full" not in sys.argv:
    t = time.time(); b = e.run(rows, full=True); r["full_seconds"] = round(time.time() - t, 1)
    r["predictions_with_any_different_bit"] = int((a.view(np.int32) != b.view(np.int32)).any(1).sum())
print(json.dumps(r, indent=1))
