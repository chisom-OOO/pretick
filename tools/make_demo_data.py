"""Cut one stretch of the FI-2010 test days for the web page: rows.f32 and labels.u8."""
import sys
from pathlib import Path
import numpy as np
z = np.load(sys.argv[1]); a, n = int(sys.argv[2]), int(sys.argv[3]); out = Path(__file__).resolve().parents[1] / "web"
z[a:a + n, :40].astype("<f4").tofile(out / "rows.f32"); z[a:a + n, 44].astype(np.uint8).tofile(out / "labels.u8")
