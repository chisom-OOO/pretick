"""FI-2010 text files -> train.npy and test.npy (40 book columns + 5 label columns).

    python tools/prepare_fi2010.py DIR

DIR holds the four *_NoAuction_DecPre_CF_*.txt files. The DeepLOB authors host them as
data/data.zip in github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books
"""
import sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1])


def read(name):
    a = np.loadtxt(D / name, dtype=np.float32)
    return np.vstack([a[:40], a[-5:]]).T


np.save(D / "train.npy", read("Train_Dst_NoAuction_DecPre_CF_7.txt"))
np.save(D / "test.npy", np.vstack([read(f"Test_Dst_NoAuction_DecPre_CF_{i}.txt") for i in (7, 8, 9)]))
