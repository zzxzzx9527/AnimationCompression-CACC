# CACC: Causal Avatar Control Codec

**CACC** (Causal Avatar Control Codec) is a lightweight, strictly division-free, frame-causal entropy codec for real-time facial blendshape and full-body skeletal animation control streams under a strict 40 ms replay-wait budget.

## Key Features

- **Deterministic replay-wait bound**: Separates arithmetic span closure from packet transmission via closed-loop decoder byte-deficit tracking, guaranteeing worst-case replay wait of at most $L + k - 1$ frame intervals under periodic sending (cadence $k$, lookback $L$) with loss-free, in-order delivery while carrying all model state across span closures.
- **Compact, sub-2 KiB causal source model**:
  - **Unified AG-PBR**: Activity-Gated Punctured-Domain Momentum Bijection onto $\{0, \ldots, M\} \setminus \{x_{t-1,j}\}$ with implicit sign recovery.
  - **ChTier**: Branchless four-tier channel activity gating (`ema` fixed point 240, 2-byte packed 8-bit gates).
  - **W=4 Embedded OSTAS**: Topology-free online spatio-temporal anchor selection packed into four 4-bit saturating vote counters inside a 10-byte per-channel state (no skeleton hierarchy or named blendshape table required).
  - **Sub-MSB & 8-bit rescaled arithmetic coding**: Adaptive sub-leading plane modeling with 4-byte `uint32_t` four-symbol models (rescaled at total count 255).
- **Zero runtime hardware divisions**: A 1 KiB read-only reciprocal table replaces all modeled-symbol divisions with 32-bit multiply-shifts, and uniform bypass groups use branchless shift-and-subtract comparisons.
- **Ultra-low latency & footprint**: 1.23–3.85 us/frame single-thread CPU encode/decode and 1.33–1.74 KiB native state (51–93 channels at 12-bit quantization).

## Quick Start

Requires Python 3.9+, NumPy, and any C++17 compiler (`zig`, `clang++`, or `g++`).

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build the native C++17 shared library
python scripts/build_native.py
# Or specify Zig explicitly (e.g., on Windows):
# python scripts/build_native.py --zig /path/to/zig

# 3. Install package in editable mode
pip install -e .

# 4. Run roundtrip demo and unit tests
python examples/roundtrip.py
python -m unittest discover -s tests -v
```

## Python API

```python
import numpy as np
from cacc import CACCConfig, encode, decode, encode_payload, decode_payload, quantize, state_bytes

# Quantize normalized controls in [0, 1] onto the exact 12-bit grid
controls = quantize(np.random.rand(180, 93).astype(np.float32), bits=12)
names = [f"ch_{i:02d}" for i in range(93)]

# Self-describing .cacc container (includes metadata and CRC-32)
blob = encode(controls, names, fps=30.0, bits=12)
restored, meta = decode(blob)
np.testing.assert_array_equal(restored, controls)

# Raw payload with replay-wait & span-closure statistics
cfg = CACCConfig(bits=12, max_span=18, lookback=2, carry_counts=True)
payload, stats = encode_payload(controls, cfg, cadence=1, fps=30.0)
decoded = decode_payload(payload, frames=180, channels=93, config=cfg)
np.testing.assert_array_equal(decoded, controls)

print(f"Max replay wait: {stats.max_wait_ms:.2f} ms | Native state: {state_bytes(93, 12) / 1024:.2f} KiB")
```

## Benchmark Summary (12-bit, <= 40 ms Replay Budget)

| Corpus | Channels / Rate | CACC Rate (kb/s) | Max Wait (ms) | Encode / Decode (us/frame) | Native State (KiB) |
|---|---|---:|---:|---:|---:|
| CREMA-D (GNM facial, 180 clips) | 93 ch @ 30 Hz | 16.74 | 33.4 | 3.41 / 3.85 | 1.74 |
| RAVDESS (GNM facial, 88 clips) | 93 ch @ 30 Hz | 14.99 | 33.4 | 3.33 / 3.77 | 1.74 |
| BEAT (native ARKit, 20 takes) | 51 ch @ 60 Hz | 13.95 | 33.3 | 2.05 / 2.29 | 1.33 |
| CMU MoCap (200 unseen 3 s) | 62 ch @ 120 Hz | 15.26 | 33.3 | 1.23 / 1.37 | 1.43 |
| CMU MoCap (200 unseen full) | 62 ch @ 120 Hz | 12.23 | 33.3 | 1.23 / 1.37 | 1.43 |

## Repository Layout

```text
AnimationCompression-CACC/
├── native/
│   └── cacc_codec.cpp        # Self-contained division-free C++17 reference kernel
├── src/cacc/
│   ├── __init__.py           # Public Python API
│   ├── _native.py            # Cross-platform ctypes loader
│   └── codec.py              # .cacc container framing and replay-wait analyzer
├── scripts/
│   └── build_native.py       # Cross-platform native build script (zig / clang++ / g++)
├── examples/
│   └── roundtrip.py          # Synthetic facial & skeletal roundtrip demo
├── tests/
│   └── test_cacc.py          # Bit-exact, delay-bound, footprint, and CRC unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## License

MIT License — see [LICENSE](LICENSE).
