"""Train DeepLOB on FI-2010 (setup 2: first 7 days train, last 3 test, horizon 100).

    python tools/train.py --data DIR --out weights/fi2010_k100.pt

DIR holds train.npy / test.npy from tools/prepare_fi2010.py. Model selection uses the
last 20% of the training days; the test days are read once, at the end.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pretick.model import DeepLOB, WINDOW

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1.5e-3); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(name):
    z = np.load(Path(a.data) / name)
    return torch.from_numpy(z[:, :40]), torch.from_numpy(z[:, 44].astype(np.int64) - 1)


X, Y = load("train.npy")
cut = int(len(X) * 0.8)
XV, YV, X, Y = X[cut:], Y[cut:], X[:cut], Y[:cut]
offsets = torch.arange(-WINDOW + 1, 1)


def batch(X, Y, last):
    return X[last[:, None] + offsets].unsqueeze(1).to(dev), Y[last].to(dev)


def evaluate(model, X, Y, stride=1):
    model.eval(); C = torch.zeros(3, 3, dtype=torch.long)
    with torch.no_grad():
        for last in torch.arange(WINDOW - 1, len(X), stride).split(1024):
            x, y = batch(X, Y, last)
            C += torch.bincount((y * 3 + model(x).argmax(1)).cpu(), minlength=9).view(3, 3)
    tp = C.diag().float()
    f1 = (2 * tp / (C.sum(0) + C.sum(1)).clamp(min=1)).mean().item()
    return (tp.sum() / C.sum()).item(), f1


model = DeepLOB().to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-3)
steps = (len(X) - WINDOW + 1) // a.batch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.15)
best, log = -1, []
for ep in range(a.epochs):
    model.train(); t = time.time(); tot = 0
    for i, last in enumerate((torch.randperm(len(X) - WINDOW + 1) + WINDOW - 1).split(a.batch)[:steps]):
        x, y = batch(X, Y, last)
        loss = torch.nn.functional.cross_entropy(model(x), y, label_smoothing=0.02)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.item()
        if i % 200 == 0: print(f"  epoch {ep+1} step {i}/{steps} loss {tot/(i+1):.4f} {time.time()-t:.0f}s", flush=True)
    acc, f1 = evaluate(model, XV, YV, 4)
    log.append(dict(epoch=ep + 1, train_loss=tot / steps, val_acc=acc, val_f1=f1))
    print(log[-1], flush=True)
    if f1 > best:
        best = f1; torch.save(model.state_dict(), a.out)
model.load_state_dict(torch.load(a.out, weights_only=True))
XT, YT = load("test.npy")
acc, f1 = evaluate(model, XT, YT)
out = dict(test_acc=acc, test_macro_f1=f1, args=vars(a), log=log)
Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1))
print("TEST", acc, f1)
