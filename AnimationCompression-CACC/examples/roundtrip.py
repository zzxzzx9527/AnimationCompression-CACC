"""Minimal CACC roundtrip example with synthetic facial and skeletal streams."""
from __future__ import annotations

from time import perf_counter_ns
import numpy as np

from cacc import CACCConfig, decode, encode, encode_payload, quantize


def make_synthetic_stream(frames: int, channels: int, sparsity: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full((frames, channels), 0.5, dtype=np.float64)
    for t in range(1, frames):
        active = rng.random(channels) > sparsity
        step = rng.normal(0.0, 0.008, size=channels) * active
        # Introduce bilateral channel correlation on adjacent pairs
        for j in range(1, channels, 2):
            if active[j] and active[j - 1]:
                step[j] = step[j - 1] + rng.normal(0.0, 0.001)
        x[t] = np.clip(x[t - 1] + step, 0.0, 1.0)
    return quantize(x, bits=12)


def main() -> None:
    for label, frames, channels, fps, cadence, sparsity, seed in [
        ("Synthetic 30 Hz facial (93 ch)", 180, 93, 30.0, 1, 0.43, 42),
        ("Synthetic 120 Hz skeletal (62 ch)", 360, 62, 120.0, 3, 0.75, 43),
    ]:
        controls = make_synthetic_stream(frames, channels, sparsity, seed)
        names = [f"ch_{i:02d}" for i in range(channels)]

        t0 = perf_counter_ns()
        blob = encode(controls, names, fps, bits=12)
        t1 = perf_counter_ns()
        restored, meta = decode(blob)
        t2 = perf_counter_ns()

        np.testing.assert_array_equal(restored, controls)
        _, stats = encode_payload(controls, CACCConfig(bits=12), cadence=cadence, fps=fps)

        bitrate_kbps = (stats.payload_bytes * 8.0) / (frames / fps) / 1000.0
        print(f"=== {label} ===")
        print(f"  Verified bit-exact lossless: True ({meta.frames} frames x {len(meta.channel_names)} ch)")
        print(f"  Payload rate:      {bitrate_kbps:.2f} kb/s ({stats.payload_bytes} B payload, {len(blob)} B .cacc)")
        print(f"  Max replay wait:   {stats.max_wait_ms:.2f} ms ({stats.max_wait_frames} frames, cadence={cadence})")
        print(f"  Deficit closures:  {stats.deficit_closures} / {stats.total_closures} spans")
        print(f"  Native state:      {stats.native_state_bytes / 1024.0:.2f} KiB")
        print(f"  Encode / Decode:   {(t1 - t0) / 1e3 / frames:.2f} / {(t2 - t1) / 1e3 / frames:.2f} us/frame")


if __name__ == "__main__":
    main()
