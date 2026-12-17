"""High-level CACC container encoding/decoding and replay-wait analysis."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import json
import struct
import zlib
import numpy as np

from ._native import load_native

MAGIC = b"CACC"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sBBBBHI")  # magic, ver, bits, max_span, lookback, flags, meta_len
SUPPORTED_BITS = (8, 10, 12, 14)

# Feature bitmask (all 4 mechanisms enabled by default = 15)
FEATURE_AGPBR = 1
FEATURE_CHTIER = 2
FEATURE_OSTAS = 4
FEATURE_SUBMSB = 8
FEATURE_ALL = FEATURE_AGPBR | FEATURE_CHTIER | FEATURE_OSTAS | FEATURE_SUBMSB


@dataclass(frozen=True)
class CACCConfig:
    bits: int = 12
    max_span: int = 18
    lookback: int = 2
    carry_counts: bool = True
    feature_mask: int = FEATURE_ALL


@dataclass(frozen=True)
class CACCMetadata:
    channel_names: list[str]
    fps: float
    frames: int
    bits: int
    max_span: int
    lookback: int
    carry_counts: bool
    feature_mask: int


@dataclass(frozen=True)
class StreamStats:
    frames: int
    channels: int
    payload_bytes: int
    records: int
    max_wait_frames: int
    max_wait_ms: float
    deficit_closures: int
    total_closures: int
    native_state_bytes: int


def quantize(controls: np.ndarray, bits: int = 12) -> np.ndarray:
    """Quantize float controls in [0, 1] onto the exact 2^bits uniform grid."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit depth {bits}; expected one of {SUPPORTED_BITS}")
    arr = np.asarray(controls, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (frames, channels), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("Controls must be finite values in [0.0, 1.0]")
    scale = float(1 << bits)
    levels = np.floor(arr * scale + 0.5).astype(np.int64)
    levels = np.clip(levels, 0, 1 << bits)
    out = (levels.astype(np.float64) / scale).astype(np.float32)
    out[out == 0.0] = 0.0  # canonicalize -0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def state_bytes(channels: int, bits: int = 12, feature_mask: int = FEATURE_ALL) -> int:
    """Return exact native decoder/encoder runtime state footprint in bytes."""
    dll = load_native()
    n = int(dll.cacc_state_bytes(int(channels), int(bits), int(feature_mask)))
    if n < 0:
        raise ValueError(f"Invalid parameters: channels={channels}, bits={bits}")
    return n


def _replay_wait_stats(stat: np.ndarray, payload_bytes: int, channels: int,
                       bits: int, feature_mask: int, cadence: int, fps: float) -> StreamStats:
    T = int(stat.shape[0])
    spans: list[tuple[int, int]] = []
    s0 = 0
    for t in range(T):
        if stat[t, 2] == 1:
            spans.append((s0, t))
            s0 = t + 1
    if s0 < T:
        spans.append((s0, T - 1))

    span_id_of = np.empty(T, dtype=np.int64)
    for sid, (a, b) in enumerate(spans):
        span_id_of[a : b + 1] = sid

    periodic_steps = [u for u in range(cadence - 1, T, cadence)]
    records = 0
    prev_emitted = 0
    prev_span_id = 0
    for u in periodic_steps:
        sid_u = int(span_id_of[u])
        if sid_u > prev_span_id or stat[u, 2] == 1 or int(stat[u, 0]) > prev_emitted:
            records += 1
            prev_emitted = 0 if stat[u, 2] == 1 else int(stat[u, 0])
            prev_span_id = sid_u + (1 if stat[u, 2] == 1 else 0)
    records += 1  # final footer record

    send_steps = sorted(set(periodic_steps + [T - 1]))
    send_arr = np.array(send_steps, dtype=np.int64)

    max_wait_frames = 0
    for a, b in spans:
        for t in range(a, b + 1):
            need = int(stat[t, 1])
            v_commit = b
            for v in range(t, b):
                if int(stat[v, 0]) >= need:
                    v_commit = v
                    break
            s_t = int(send_arr[int(np.searchsorted(send_arr, v_commit))])
            w = s_t - t
            if w > max_wait_frames:
                max_wait_frames = w

    return StreamStats(
        frames=T,
        channels=channels,
        payload_bytes=payload_bytes,
        records=records,
        max_wait_frames=max_wait_frames,
        max_wait_ms=1000.0 * max_wait_frames / float(fps),
        deficit_closures=int(stat[:, 3].sum()),
        total_closures=int(stat[:, 2].sum()),
        native_state_bytes=state_bytes(channels, bits, feature_mask),
    )


def encode_payload(
    controls: np.ndarray,
    config: CACCConfig | None = None,
    *,
    cadence: int = 1,
    fps: float = 30.0,
) -> tuple[bytes, StreamStats]:
    """Encode exact-grid float32 controls into raw CACC payload bytes and replay stats."""
    cfg = config or CACCConfig()
    if cfg.bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit depth {cfg.bits}; expected one of {SUPPORTED_BITS}")
    x = np.ascontiguousarray(controls, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D float32 array, got shape {x.shape}")
    T, C = int(x.shape[0]), int(x.shape[1])

    dll = load_native()
    f_ptr = ct.POINTER(ct.c_float)
    u8_ptr = ct.POINTER(ct.c_uint8)
    i64_ptr = ct.POINTER(ct.c_int64)

    cap = max(8192, T * C * 4 + 1024)
    out_buf = np.empty(cap, dtype=np.uint8)
    stat = np.empty((T, 4), dtype=np.int64)

    nbytes = int(
        dll.cacc_encode(
            x.ctypes.data_as(f_ptr),
            T,
            C,
            cfg.bits,
            cfg.feature_mask,
            cfg.max_span,
            cfg.lookback,
            1 if cfg.carry_counts else 0,
            out_buf.ctypes.data_as(u8_ptr),
            cap,
            stat.ctypes.data_as(i64_ptr),
        )
    )
    if nbytes <= 0:
        raise ValueError(f"CACC encode failed with error code {nbytes} (ensure controls are quantized to {cfg.bits} bits)")

    stats = _replay_wait_stats(stat, nbytes, C, cfg.bits, cfg.feature_mask, cadence, fps)
    return out_buf[:nbytes].tobytes(), stats


def decode_payload(
    payload: bytes | bytearray | memoryview,
    frames: int,
    channels: int,
    config: CACCConfig | None = None,
) -> np.ndarray:
    """Decode raw CACC payload bytes back to exact float32 controls."""
    cfg = config or CACCConfig()
    buf = np.frombuffer(payload, dtype=np.uint8)
    if buf.size < 9:
        raise ValueError("Payload too short to be a valid CACC stream")

    dll = load_native()
    f_ptr = ct.POINTER(ct.c_float)
    u8_ptr = ct.POINTER(ct.c_uint8)

    out = np.empty((int(frames), int(channels)), dtype=np.float32)
    decoded = int(
        dll.cacc_decode(
            buf.ctypes.data_as(u8_ptr),
            int(buf.size),
            int(channels),
            cfg.bits,
            cfg.feature_mask,
            cfg.max_span,
            1 if cfg.carry_counts else 0,
            out.ctypes.data_as(f_ptr),
            int(frames),
        )
    )
    if decoded != int(frames):
        raise ValueError(f"CACC decode failed (returned {decoded}, expected {frames})")
    return out


def encode(
    controls: np.ndarray,
    channel_names: list[str],
    fps: float,
    bits: int = 12,
    *,
    max_span: int = 18,
    lookback: int = 2,
    carry_counts: bool = True,
    feature_mask: int = FEATURE_ALL,
    auto_quantize: bool = False,
) -> bytes:
    """Encode controls into a self-describing .cacc binary container."""
    x = quantize(controls, bits) if auto_quantize else np.ascontiguousarray(controls, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array (frames, channels), got shape {x.shape}")
    T, C = int(x.shape[0]), int(x.shape[1])
    if len(channel_names) != C:
        raise ValueError(f"channel_names length ({len(channel_names)}) must match channels ({C})")

    cfg = CACCConfig(
        bits=bits,
        max_span=max_span,
        lookback=lookback,
        carry_counts=carry_counts,
        feature_mask=feature_mask,
    )
    payload, _ = encode_payload(x, cfg, cadence=1, fps=fps)

    meta_bytes = json.dumps(
        {"channels": list(channel_names), "fps": float(fps), "frames": T},
        separators=(",", ":"),
    ).encode("utf-8")
    flags = (1 if carry_counts else 0) | ((feature_mask & 0x0F) << 1)
    header = HEADER_STRUCT.pack(
        MAGIC, FORMAT_VERSION, bits, max_span, lookback, flags, len(meta_bytes)
    )
    body = header + meta_bytes + payload
    crc = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    return body + crc


def decode(blob: bytes | bytearray | memoryview) -> tuple[np.ndarray, CACCMetadata]:
    """Decode a .cacc binary container into (controls, CACCMetadata)."""
    mv = memoryview(blob)
    if len(mv) < HEADER_STRUCT.size + 4:
        raise ValueError("Input too short to be a valid .cacc container")

    body = mv[:-4]
    expected_crc = struct.unpack("<I", mv[-4:])[0]
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"Container CRC-32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})")

    magic, ver, bits, max_span, lookback, flags, meta_len = HEADER_STRUCT.unpack_from(body, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic header {bytes(magic)!r}; expected {MAGIC!r}")
    if ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported .cacc format version {ver}")

    meta_start = HEADER_STRUCT.size
    meta_end = meta_start + meta_len
    if meta_end > len(body):
        raise ValueError("Truncated .cacc metadata section")

    meta_obj = json.loads(bytes(body[meta_start:meta_end]).decode("utf-8"))
    carry_counts = bool(flags & 1)
    feature_mask = (flags >> 1) & 0x0F

    cfg = CACCConfig(
        bits=bits,
        max_span=max_span,
        lookback=lookback,
        carry_counts=carry_counts,
        feature_mask=feature_mask,
    )
    controls = decode_payload(
        body[meta_end:],
        frames=int(meta_obj["frames"]),
        channels=len(meta_obj["channels"]),
        config=cfg,
    )
    metadata = CACCMetadata(
        channel_names=list(meta_obj["channels"]),
        fps=float(meta_obj["fps"]),
        frames=int(meta_obj["frames"]),
        bits=bits,
        max_span=max_span,
        lookback=lookback,
        carry_counts=carry_counts,
        feature_mask=feature_mask,
    )
    return controls, metadata
