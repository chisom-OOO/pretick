"""Write a DeepLOB state dict as the flat little-endian float32 file the C++ engine reads.

    python tools/export.py weights.pt weights/model.bin
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pretick.export import write_bin

if __name__ == "__main__":
    write_bin(torch.load(sys.argv[1], map_location="cpu", weights_only=True), sys.argv[2])
