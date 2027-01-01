"""Compile the optional CPU backend locally with Zig's C compiler."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    (root / "build").mkdir(exist_ok=True)
    ext = ".dll" if sys.platform == "win32" else ".so"
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-std=c11", "-O3",
                    "-mcpu=baseline+avx2+f16c+fma", "-shared",
                    "decode.c", "-o", "build/kv_decode" + ext, "-lm"], cwd=root, check=True)
