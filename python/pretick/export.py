"""PyTorch state dict -> the flat float32 layout of `struct Weights` in cpp/pretick.hpp."""
import numpy as np

_CONVS = [("conv1", 0), ("conv1", 3), ("conv1", 6), ("conv2", 0), ("conv2", 3), ("conv2", 6),
          ("conv3", 0), ("conv3", 3), ("conv3", 6), ("inp1", 0), ("inp1", 3), ("inp2", 0), ("inp2", 3), ("inp3", 1)]


def flatten(sd, eps=1e-5):
    g = lambda k: sd[k].detach().cpu().numpy().astype(np.float64)
    parts = []
    for block, i in _CONVS:
        w = g(f"{block}.{i}.weight")                                   # (out, in, rows, cols)
        o, c, kt, kw = w.shape
        # rows stay the kernel axis; a column kernel becomes extra inputs (level first, then channel)
        parts.append(w.transpose(2, 3, 1, 0).reshape(-1))
        parts.append(g(f"{block}.{i}.bias"))
        n = f"{block}.{i + 2}."
        scale = g(n + "weight") / np.sqrt(g(n + "running_var") + eps)
        parts += [scale, g(n + "bias") - g(n + "running_mean") * scale]
    ih = g("lstm.weight_ih_l0").T                                      # (192, 256), gates i f g o
    parts += [ih[:64], ih[128:], ih[64:128], g("lstm.weight_hh_l0").T]
    parts.append(g("lstm.bias_ih_l0") + g("lstm.bias_hh_l0"))
    parts += [np.pad(g("fc1.weight").T, ((0, 0), (0, 1))), np.pad(g("fc1.bias"), (0, 1))]
    return np.concatenate([p.reshape(-1) for p in parts]).astype("<f4")


def write_bin(sd, path):
    flatten(sd).tofile(path)
