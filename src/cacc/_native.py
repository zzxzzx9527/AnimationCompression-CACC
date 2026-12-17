"""Cross-platform ctypes loader for the compiled CACC native C++17 kernel."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys

_LIB: ct.CDLL | None = None


def _lib_filename() -> str:
    if sys.platform.startswith("win"):
        return "cacc_codec.dll"
    if sys.platform == "darwin":
        return "libcacc_codec.dylib"
    return "libcacc_codec.so"


def find_native_library() -> Path:
    env_path = os.environ.get("CACC_NATIVE_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    name = _lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_bin" / name,
        pkg_dir.parent.parent / "native" / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Compiled CACC native library ({name}) not found. "
        "Build it first with: python scripts/build_native.py"
    )


def load_native() -> ct.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = find_native_library()
    dll = ct.CDLL(str(lib_path))

    f_ptr = ct.POINTER(ct.c_float)
    u8_ptr = ct.POINTER(ct.c_uint8)
    i64_ptr = ct.POINTER(ct.c_int64)

    dll.cacc_encode.argtypes = [
        f_ptr, ct.c_int64, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        u8_ptr, ct.c_int64, i64_ptr,
    ]
    dll.cacc_encode.restype = ct.c_int64

    dll.cacc_decode.argtypes = [
        u8_ptr, ct.c_int64, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        f_ptr, ct.c_int64,
    ]
    dll.cacc_decode.restype = ct.c_int64

    dll.cacc_state_bytes.argtypes = [ct.c_int, ct.c_int, ct.c_int]
    dll.cacc_state_bytes.restype = ct.c_int64

    _LIB = dll
    return dll
