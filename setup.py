"""Builds cpp/capi.cpp with the zig C++ compiler from PyPI, so no Visual Studio or gcc is needed."""
import subprocess, sys
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent.resolve()
EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


class Build(build_py):
    def run(self):
        super().run()
        base = ROOT / "python" if self.editable_mode else Path(self.build_lib)
        out = base / "pretick" / f"_core{EXT}"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17", "-mcpu=native",
                               "-ffp-contract=fast", "-fno-sanitize=all", "-shared", *([] if sys.platform == "win32" else ["-fPIC"]),
                               "-o", str(out), str(ROOT / "cpp" / "capi.cpp")])
        for junk in out.parent.glob("*.pdb"): junk.unlink()
        for junk in out.parent.glob("*.lib"): junk.unlink()


class Native(Distribution):
    def has_ext_modules(self):
        return True


setup(packages=["pretick"], package_dir={"": "python"}, cmdclass={"build_py": Build}, distclass=Native)
