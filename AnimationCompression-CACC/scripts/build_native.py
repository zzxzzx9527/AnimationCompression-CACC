"""Build the CACC native C++17 shared library across Windows, Linux, and macOS."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "native" / "cacc_codec.cpp"
OUT_DIR = ROOT / "src" / "cacc" / "_bin"


def target_filename() -> str:
    if sys.platform.startswith("win"):
        return "cacc_codec.dll"
    if sys.platform == "darwin":
        return "libcacc_codec.dylib"
    return "libcacc_codec.so"


def build(zig_path: str | None = None, cxx: str | None = None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / target_filename()

    if zig_path:
        cmd = [zig_path, "c++", "-O3", "-std=c++17", "-shared", str(SRC), "-o", str(out)]
    elif cxx:
        cmd = [cxx, "-O3", "-std=c++17", "-shared"]
        if not sys.platform.startswith("win"):
            cmd.append("-fPIC")
        cmd.extend([str(SRC), "-o", str(out)])
    else:
        for cand in ("zig", "clang++", "g++"):
            found = shutil.which(cand)
            if found:
                if cand == "zig":
                    cmd = [found, "c++", "-O3", "-std=c++17", "-shared", str(SRC), "-o", str(out)]
                else:
                    cmd = [found, "-O3", "-std=c++17", "-shared"]
                    if not sys.platform.startswith("win"):
                        cmd.append("-fPIC")
                    cmd.extend([str(SRC), "-o", str(out)])
                break
        else:
            raise RuntimeError(
                "No C++17 compiler found in PATH (tried zig, clang++, g++). "
                "Pass --zig <path-to-zig> or --cxx <path-to-compiler>."
            )

    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    print(f"Built native CACC library: {out} ({out.stat().st_size:,} bytes)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CACC native C++17 library.")
    parser.add_argument("--zig", default=None, help="Path to zig executable (uses 'zig c++').")
    parser.add_argument("--cxx", default=None, help="Path to g++/clang++ compiler.")
    args = parser.parse_args()
    build(zig_path=args.zig, cxx=args.cxx)


if __name__ == "__main__":
    main()
