"""Unit test suite for CACC (Causal Avatar Control Codec)."""
from __future__ import annotations

import unittest
import numpy as np

from cacc import (
    CACCConfig,
    decode,
    decode_payload,
    encode,
    encode_payload,
    quantize,
    state_bytes,
)


class TestCACC(unittest.TestCase):
    def _synthetic(self, frames: int, channels: int, bits: int, seed: int, jump_prob: float = 0.05) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = np.full((frames, channels), 0.5, dtype=np.float64)
        for t in range(1, frames):
            mask = rng.random(channels) < 0.35
            step = rng.normal(0.0, 0.01, size=channels) * mask
            jumps = rng.random(channels) < jump_prob
            step[jumps] = rng.uniform(-0.45, 0.45, size=int(jumps.sum()))
            x[t] = np.clip(x[t - 1] + step, 0.0, 1.0)
        return quantize(x, bits=bits)

    def test_bit_exact_all_bit_depths(self) -> None:
        for bits in (8, 10, 12, 14):
            controls = self._synthetic(120, 62, bits=bits, seed=100 + bits, jump_prob=0.12)
            names = [f"c{i}" for i in range(62)]
            blob = encode(controls, names, fps=120.0, bits=bits)
            restored, meta = decode(blob)
            np.testing.assert_array_equal(restored, controls)
            self.assertEqual(meta.bits, bits)
            self.assertEqual(meta.frames, 120)
            self.assertEqual(meta.channel_names, names)

    def test_edge_cases_and_periodic_boundary(self) -> None:
        # 1. Single frame
        one = quantize(np.array([[0.0, 0.5, 1.0]], dtype=np.float32), bits=12)
        restored, _ = decode(encode(one, ["a", "b", "c"], 30.0, bits=12))
        np.testing.assert_array_equal(restored, one)

        # 2. All zeros and all ones (extreme boundary stasis)
        zeros = np.zeros((64, 32), dtype=np.float32)
        ones = np.ones((64, 32), dtype=np.float32)
        for arr in (zeros, ones):
            r, _ = decode(encode(arr, [f"c{i}" for i in range(32)], 60.0, bits=12))
            np.testing.assert_array_equal(r, arr)

        # 3. Crossing the 576-frame periodic mandatory span boundary
        long_seq = self._synthetic(650, 16, bits=12, seed=777, jump_prob=0.08)
        r_long, meta = decode(encode(long_seq, [f"j{i}" for i in range(16)], 120.0, bits=12))
        np.testing.assert_array_equal(r_long, long_seq)
        self.assertEqual(meta.frames, 650)

    def test_deterministic_delay_bound(self) -> None:
        # Proposition 2: max_wait_frames <= L + k - 1 under periodic sending
        controls = self._synthetic(360, 62, bits=12, seed=2026, jump_prob=0.02)
        for lookback in (1, 2, 3):
            for cadence in (1, 2, 3):
                cfg = CACCConfig(bits=12, max_span=18, lookback=lookback, carry_counts=True)
                payload, stats = encode_payload(controls, cfg, cadence=cadence, fps=120.0)
                restored = decode_payload(payload, 360, 62, cfg)
                np.testing.assert_array_equal(restored, controls)
                self.assertLessEqual(
                    stats.max_wait_frames,
                    lookback + cadence - 1,
                    f"Delay bound violated for L={lookback}, k={cadence}",
                )

    def test_native_state_footprint(self) -> None:
        # Exact sub-2 KiB state footprints reported in the paper at 12-bit
        self.assertAlmostEqual(state_bytes(51, 12) / 1024.0, 1.33, places=2)
        self.assertAlmostEqual(state_bytes(62, 12) / 1024.0, 1.43, places=2)
        self.assertAlmostEqual(state_bytes(93, 12) / 1024.0, 1.74, places=2)

    def test_ablation_masks_and_reset_mode(self) -> None:
        controls = self._synthetic(90, 24, bits=12, seed=99)
        for mask in (0, 1, 3, 7, 15):
            for carry in (True, False):
                cfg = CACCConfig(bits=12, max_span=18, lookback=2, carry_counts=carry, feature_mask=mask)
                payload, _ = encode_payload(controls, cfg, cadence=2, fps=60.0)
                restored = decode_payload(payload, 90, 24, cfg)
                np.testing.assert_array_equal(restored, controls)

    def test_crc_corruption_detected(self) -> None:
        controls = self._synthetic(40, 8, bits=12, seed=11)
        blob = bytearray(encode(controls, [f"c{i}" for i in range(8)], 30.0, bits=12))
        blob[len(blob) // 2] ^= 0x01
        with self.assertRaises(ValueError):
            decode(bytes(blob))


if __name__ == "__main__":
    unittest.main()
