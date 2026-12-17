// CACC (Causal Avatar Control Codec) — Division-Free Native C++17 Reference Kernel
//
// Architecture:
//   - Unified Activity-Gated Punctured-Domain Momentum Bijection (AG-PBR)
//   - Branchless Four-Tier Channel Activity Gating (ChTier)
//   - Topology-Free Embedded Local-Window Spatio-Temporal Anchor Selection (W=4 OSTAS)
//   - Sub-Leading Plane Modeling (Sub-MSB) with Dual-Axis Rank Contexts
//   - 8-bit Rescaled 4-Symbol & Binary Models (total <= 255) + 1 KiB Read-Only Reciprocal Table
//   - Strictly Division-Free Runtime Encoder & Decoder (shift-and-subtract bypass decoding)
//   - Closed-Loop Decoder Byte-Deficit Span Termination with Cross-Span State Carry-Over
//
// Supported quantization bit depths: 8, 10, 12, 14.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define CACC_API extern "C" __declspec(dllexport)
#else
#define CACC_API extern "C" __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CACC_INLINE __attribute__((always_inline)) static inline
#define CACC_LIKELY(x) __builtin_expect(!!(x), 1)
#define CACC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define CACC_INLINE static inline
#define CACC_LIKELY(x) (x)
#define CACC_UNLIKELY(x) (x)
#endif

namespace cacc {

static constexpr uint32_t kContinueProb = 65280U; // 255/256
static constexpr uint32_t kNoCloseProb = 61440U;  // 15/16

CACC_INLINE int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }

static const std::array<uint32_t, 256> &crc_table() {
    static const auto table = []() {
        std::array<uint32_t, 256> a{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1U) ? 0xEDB88320U : 0U);
            a[i] = v;
        }
        return a;
    }();
    return table;
}

static uint32_t crc_add(uint32_t v, const uint8_t *p, int64_t n) {
    const auto &a = crc_table();
    for (int64_t i = 0; i < n; ++i) v = a[(v ^ p[i]) & 255U] ^ (v >> 8);
    return v;
}

static void put_le(uint8_t *p, uint64_t v, int n) {
    for (int j = 0; j < n; ++j) p[j] = uint8_t(v >> (8 * j));
}

static uint32_t span_crc(const uint8_t *data, int64_t n, uint32_t seq, int nf) {
    uint8_t h[6];
    put_le(h, seq, 4);
    put_le(h + 4, uint64_t(nf), 2);
    return crc_add(crc_add(0xFFFFFFFFU, data, n), h, 6) ^ 0xFFFFFFFFU;
}

// Byte-normalized 32-bit range writer with carry-cache tracking.
struct RangeWriter {
    uint8_t *out;
    int64_t capacity;
    int64_t pos;
    uint64_t low;
    uint64_t cache_size;
    uint32_t range;
    uint8_t cache;

    inline bool shift() {
        const uint32_t lo = uint32_t(low);
        const uint32_t carry = uint32_t(low >> 32);
        if (lo < 0xFF000000U || carry) {
            uint8_t temp = cache;
            do {
                if (pos >= capacity) return false;
                out[pos++] = uint8_t(temp + carry);
                temp = 0xFFU;
            } while (--cache_size);
            cache = uint8_t(lo >> 24);
        }
        ++cache_size;
        low = uint32_t(lo << 8);
        return true;
    }

    inline bool bit(int b, uint32_t p) {
        const uint32_t bound = (range >> 16) * p;
        if (!b) {
            range = bound;
        } else {
            low += bound;
            range -= bound;
        }
        if (range < 0x01000000U) {
            range <<= 8;
            return shift();
        }
        return true;
    }
};

// 1 KiB L1-resident read-only floor-reciprocal table (0 B per-instance runtime state).
static constexpr std::array<uint32_t, 256> make_recip256() {
    std::array<uint32_t, 256> t{};
    t[0] = 0;
    t[1] = 0xFFFFFFFFU;
    for (uint32_t d = 2; d < 256; ++d) {
        t[d] = uint32_t((uint64_t(1) << 32) / d);
    }
    return t;
}
static constexpr auto kRecip256 = make_recip256();

static constexpr uint32_t kModel8Init = 1U | (2U << 8) | (3U << 16) | (4U << 24);

static constexpr int rank_rows_for_bits(int bits) {
    return 16 + 20 * ((bits + 1) / 2);
}

CACC_INLINE int rank_context_row(int plane, bool prefix, int64_t neighbor, int64_t temporal) {
    const int64_t shifted_temporal = temporal >> (2 * plane);
    const int nearby = int((neighbor >> (2 * plane)) & 3);
    const int low = int(shifted_temporal & 3);
    return prefix ? 4 * nearby + low : 16 + 20 * plane + 4 * int(min64(4, shifted_temporal)) + nearby;
}

CACC_INLINE uint32_t model8_update(uint32_t row, int sym) {
    static constexpr uint32_t kInc[4] = {0x01010101U, 0x01010100U, 0x01010000U, 0x01000000U};
    row += kInc[sym];
    if (CACC_UNLIKELY((row >> 24) >= 255U)) {
        const uint32_t c0 = row & 0xFFU;
        const uint32_t c1 = (row >> 8) & 0xFFU;
        const uint32_t c2 = (row >> 16) & 0xFFU;
        const uint32_t tot = row >> 24;
        const uint32_t f0 = (c0 + 1U) >> 1;
        const uint32_t f1 = ((c1 - c0) + 1U) >> 1;
        const uint32_t f2 = ((c2 - c1) + 1U) >> 1;
        const uint32_t f3 = ((tot - c2) + 1U) >> 1;
        const uint32_t s1 = f0 + f1;
        const uint32_t s2 = s1 + f2;
        const uint32_t s3 = s2 + f3;
        row = f0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    return row;
}

CACC_INLINE bool model8_write(RangeWriter &w, uint32_t row, int sym) {
    const uint32_t tot = row >> 24;
    const uint32_t unit = uint32_t((uint64_t(w.range) * kRecip256[tot]) >> 32);
    const uint64_t shifted = (uint64_t(row) << 8) >> (sym << 3);
    const uint32_t cum = uint32_t(shifted & 0xFFU);
    const uint32_t freq = uint32_t((shifted >> 8) & 0xFFU) - cum;
    w.low += uint64_t(cum) * unit;
    w.range = unit * freq;
    while (w.range < 0x01000000U) {
        w.range <<= 8;
        if (!w.shift()) return false;
    }
    return true;
}

CACC_INLINE uint32_t gate_prob8(uint16_t packed) {
    const uint32_t g0 = packed & 0xFFU;
    const uint32_t sum = g0 + (packed >> 8);
    uint32_t p = uint32_t((uint64_t(g0) * kRecip256[sum]) >> 16);
    if (p < 1U) p = 1U;
    else if (p > 65535U) p = 65535U;
    return p;
}

CACC_INLINE void gate_update8(uint16_t &packed, int active) {
    uint32_t g0 = packed & 0xFFU;
    uint32_t g1 = packed >> 8;
    if (active) ++g1;
    else ++g0;
    if (CACC_UNLIKELY(g0 + g1 >= 255U)) {
        g0 = (g0 + 1U) >> 1;
        g1 = (g1 + 1U) >> 1;
    }
    packed = uint16_t(g0 | (g1 << 8));
}

struct SpanTerminator {
    int count = 0;
    int max_span = 18;
    int lookback = 2;
    int64_t q_hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    inline bool choose(int64_t seen, int64_t emitted, bool &deficit_hit) const {
        deficit_hit = false;
        if (lookback > 0 && count >= lookback && emitted < q_hist[(count - lookback) & 7]) {
            deficit_hit = true;
            return true;
        }
        return seen == 1 || count + 1 == max_span || seen % 576 == 0;
    }

    inline void record(int64_t need) {
        q_hist[count & 7] = need;
        ++count;
    }

    inline void reset_span() { count = 0; }
};

CACC_INLINE int32_t div_round_3_4(int32_t val) {
    return (val >= 0) ? ((val * 3 + 2) >> 2) : -(((-val) * 3 + 2) >> 2);
}

// Baseline static bounded rank (used only when ablation bit 0 is cleared).
CACC_INLINE int64_t rank_static(int64_t d, int64_t old_val, int64_t maximum) {
    const int64_t m = min64(old_val, maximum - old_val);
    const int64_t a = d >= 0 ? d : -d;
    if (a <= m) return d < 0 ? 2 * a - 2 : 2 * a - 1;
    return m + a - 1;
}

CACC_INLINE int64_t unrank_static(int64_t r, int64_t old_val, int64_t maximum) {
    const int64_t m = min64(old_val, maximum - old_val);
    if (r < 2 * m) return (r & 1) ? ((r + 1) >> 1) : -((r >> 1) + 1);
    const int64_t a = r - m + 1;
    return old_val > maximum - old_val ? -a : a;
}

// Unified Activity-Gated Punctured-Domain Momentum Bijection (AG-PBR).
CACC_INLINE int32_t rank_agpbr(
    int32_t old_val, int32_t x, int32_t maximum, int32_t step, int32_t ps) {
    const int32_t y = x - (x > old_val);
    int32_t x_hat = old_val + step;
    if (x_hat < 0) x_hat = 0;
    else if (x_hat > maximum) x_hat = maximum;

    const bool is_zero = (x_hat == old_val);
    const int32_t y_hat = is_zero
        ? ((ps > 0) ? ((old_val < maximum) ? old_val : (maximum - 1)) : ((old_val > 0) ? (old_val - 1) : 0))
        : (x_hat - (x_hat > old_val));
    const int32_t tie_sign = is_zero ? -ps : ps;

    const int32_t e = y - y_hat;
    if (e == 0) return 0;
    const int32_t rem = (maximum - 1) - y_hat;
    const int32_t near = y_hat < rem ? y_hat : rem;
    const int32_t mag = e >= 0 ? e : -e;
    if (CACC_LIKELY(mag <= near)) {
        return (mag << 1) - 1 + (((e ^ tie_sign) < 0) ? 1 : 0);
    }
    return mag + near;
}

CACC_INLINE int32_t unrank_agpbr(
    int32_t old_val, int32_t rank, int32_t maximum, int32_t step, int32_t ps) {
    int32_t x_hat = old_val + step;
    if (x_hat < 0) x_hat = 0;
    else if (x_hat > maximum) x_hat = maximum;

    const bool is_zero = (x_hat == old_val);
    const int32_t y_hat = is_zero
        ? ((ps > 0) ? ((old_val < maximum) ? old_val : (maximum - 1)) : ((old_val > 0) ? (old_val - 1) : 0))
        : (x_hat - (x_hat > old_val));
    const int32_t tie_sign = is_zero ? -ps : ps;

    int32_t y;
    if (rank == 0) {
        y = y_hat;
    } else {
        const int32_t rem = (maximum - 1) - y_hat;
        const int32_t near = y_hat < rem ? y_hat : rem;
        if (CACC_LIKELY(rank <= (near << 1))) {
            const int32_t mag = (rank + 1) >> 1;
            y = y_hat + ((rank & 1) ? tie_sign : -tie_sign) * mag;
        } else {
            y = y_hat + (rank - near) * ((y_hat > ((maximum - 1) >> 1)) ? -1 : 1);
        }
    }
    return y + (y >= old_val);
}

// Compact 10-byte per-channel state with embedded W=4 OSTAS 4-bit vote counters.
struct alignas(2) ChannelState {
    uint16_t prior;
    uint16_t rank_off;
    int16_t prev_delta;
    uint8_t run_meta;
    uint8_t ema;
    uint16_t ostas_votes;
};
static_assert(sizeof(ChannelState) == 10, "ChannelState must be 10 bytes");

struct CodecState {
    int c;
    int bits;
    int feature_mask;
    uint32_t models[16 + 20 * 7];
    uint32_t sub_models[15];
    uint16_t gates[128];
    std::vector<ChannelState> ch;

    CodecState(int c_, int bits_, int feature_mask_)
        : c(c_), bits(bits_), feature_mask(feature_mask_), ch(size_t(c_)) {
        reset_counts();
        for (int j = 0; j < c_; ++j) ch[size_t(j)] = ChannelState{0, 0, 0, 0, 128, 0x8888U};
    }

    void reset_counts() {
        const int nr = rank_rows_for_bits(bits);
        for (int i = 0; i < nr; ++i) models[i] = kModel8Init;
        for (int i = 0; i < 15; ++i) sub_models[i] = kModel8Init;
        for (int i = 0; i < 128; ++i) gates[i] = uint16_t(1U | (1U << 8));
    }

    size_t state_bytes() const {
        const int planes = (bits + 1) / 2;
        const int sub_rows = (feature_mask & 8) ? (planes >= 3 ? (planes - 2) * 3 : 0) : 0;
        const int gate_rows = (feature_mask & 2) ? 128 : 32;
        return size_t(rank_rows_for_bits(bits)) * sizeof(uint32_t)
             + size_t(sub_rows) * sizeof(uint32_t)
             + size_t(gate_rows) * sizeof(uint16_t)
             + ch.size() * sizeof(ChannelState);
    }
};

CACC_INLINE int gate_context(
    uint8_t run_val, uint16_t old_val, uint16_t max_u, int p_act, uint8_t ema, bool use_tier) {
    static constexpr uint8_t kRun[33] = {
        0,1,2,3, 4,4,4,4, 5,5,5,5,5,5,5,5,
        6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6, 7
    };
    const int bnd = (uint32_t(old_val - 1U) >= uint32_t(max_u - 1U)) ? 16 : 0;
    const int tier = use_tier ? ((ema >> 6) << 5) : 0;
    return (int(kRun[run_val]) << 1) + p_act + bnd + tier;
}

CACC_INLINE void update_ostas(ChannelState *chs, int j, int32_t dj, int32_t pd, bool refresh) {
    const int32_t tp = div_round_3_4(pd);
    const int32_t te = dj - tp;
    const int32_t t_abs = te >= 0 ? te : -te;
    const int32_t t3 = t_abs * 3;
    const int32_t ad = dj >= 0 ? dj : -dj;
    const int32_t pen = (ad > t_abs ? ad : t_abs) + 2;

    const int max_k = j < 4 ? j : 4;
    ChannelState &cj = chs[j];
    const uint16_t a4 = cj.ostas_votes;
    uint16_t new_a4 = a4;
    for (int k = 0; k < max_k; ++k) {
        const int32_t dk = chs[j - 1 - k].prev_delta;
        const int32_t sk = (dk == 0) ? pen : (dj >= dk ? (dj - dk) : (dk - dj));
        const int32_t diff = t3 - (sk << 2);
        const int shift = k << 2;
        int32_t v = int32_t((a4 >> shift) & 0xFU);
        if (diff > 0) {
            if (v < 15) ++v;
        } else if (diff < 0) {
            if (v > 0) --v;
        }
        new_a4 = uint16_t((new_a4 & ~(0xFU << shift)) | (uint16_t(v) << shift));
    }
    cj.ostas_votes = new_a4;
    if (refresh) {
        int best_k = 0;
        int best_v = int(new_a4 & 0xFU);
        for (int k = 1; k < max_k; ++k) {
            const int v = int((new_a4 >> (k << 2)) & 0xFU);
            if (v > best_v) {
                best_v = v;
                best_k = k;
            }
        }
        if (best_v >= 11) {
            cj.run_meta |= 0x80U;
            cj.rank_off = uint16_t((cj.rank_off & 0x3FFFU) | (uint16_t(best_k) << 14));
        } else {
            cj.run_meta &= 0x7FU;
        }
    }
}

template <int Bits, bool Learning>
CACC_INLINE int encode_frame(
    const float *row, int c, CodecState &st, RangeWriter &writer, bool do_refresh) {
    constexpr int32_t maximum = int32_t(1) << Bits;
    constexpr double inv_max = 1.0 / double(maximum);
    constexpr int planes = (Bits + 1) / 2;
    const bool use_agpbr = (st.feature_mask & 1) != 0;
    const bool use_tier  = (st.feature_mask & 2) != 0;
    const bool use_ostas = (st.feature_mask & 4) != 0;
    const bool use_sub   = (st.feature_mask & 8) != 0;

    ChannelState *chs = st.ch.data();
    uint32_t *models = st.models;
    uint32_t *sub_models = st.sub_models;
    uint16_t *gates = st.gates;
    int prev_active = 0;
    int64_t prev_rank = 0;

    for (int j = 0; j < c; ++j) {
        const float value = row[j];
        if (CACC_UNLIKELY(!std::isfinite(value) || value < 0.0f || value > 1.0f ||
                          (value == 0.0f && std::signbit(value)))) {
            return -40;
        }
        const int32_t level = int32_t(double(value) * double(maximum));
        if (CACC_UNLIKELY(float(double(level) * inv_max) != value)) return -41;

        ChannelState &cs = chs[j];
        const uint16_t old_u = cs.prior;
        const uint8_t rm = cs.run_meta;
        const uint16_t ro = cs.rank_off;
        const int32_t delta = level - int32_t(old_u);
        const int active = (delta != 0);

        const int gc = gate_context(rm & 0x3FU, old_u, uint16_t(maximum), prev_active, cs.ema, use_tier);
        if (!writer.bit(active, gate_prob8(gates[gc]))) return -4;
        while (writer.range < 0x01000000U) {
            writer.range <<= 8;
            if (!writer.shift()) return -4;
        }
        gate_update8(gates[gc], active);

        int32_t rank = 0;
        if (active) {
            const int32_t pd = cs.prev_delta;
            if (use_agpbr) {
                const int32_t ps = (rm & 0x40U) ? -1 : 1;
                const int32_t spat_d =
                    (use_ostas && (rm & 0x80U)) ? int32_t(chs[j - 1 - int(ro >> 14)].prev_delta) : 0;
                const int32_t step = (spat_d != 0) ? spat_d : ((pd >= 2 || pd <= -2) ? div_round_3_4(pd) : 0);
                rank = rank_agpbr(int32_t(old_u), level, maximum, step, ps);
            } else {
                rank = int32_t(rank_static(delta, old_u, maximum));
            }

            int64_t prefix = 0;
            int msb_ctx = -1;
            const int64_t temporal = ro & 0x3FFFU;
            const int64_t neighbor = prev_rank;
            for (int p = planes - 1; p >= 0; --p) {
                if (p >= 1 && prefix) {
                    if (use_sub && msb_ctx >= 0) {
                        const int symbol = (rank >> (2 * p)) & 3;
                        const uint32_t mrow = sub_models[msb_ctx];
                        if (!model8_write(writer, mrow, symbol)) return -4;
                        sub_models[msb_ctx] = model8_update(mrow, symbol);
                        prefix |= int64_t(symbol) << (2 * p);
                        msb_ctx = -1;
                        continue;
                    }
                    const int nbits = 2 * p;
                    const uint32_t literal = uint32_t((rank >> 2) & ((int32_t(1) << nbits) - 1));
                    const uint32_t unit = writer.range >> nbits;
                    writer.low += uint64_t(unit) * literal;
                    writer.range = unit;
                    while (writer.range < 0x01000000U) {
                        writer.range <<= 8;
                        if (!writer.shift()) return -4;
                    }
                    prefix |= int64_t(literal) << 2;
                    p = 1;
                    continue;
                }
                const int ctx = rank_context_row(p, prefix != 0, neighbor, temporal);
                const int symbol = (rank >> (2 * p)) & 3;
                const uint32_t mrow = models[ctx];
                if (!model8_write(writer, mrow, symbol)) return -4;
                models[ctx] = model8_update(mrow, symbol);
                if (use_sub && prefix == 0 && symbol != 0 && p >= 2) {
                    msb_ctx = (p - 2) * 3 + (symbol - 1);
                }
                prefix |= int64_t(symbol) << (2 * p);
            }

            if constexpr (Learning) {
                if (use_ostas && j > 0) update_ostas(chs, j, delta, pd, do_refresh);
            }
            cs.prior = uint16_t(level);
            cs.prev_delta = int16_t(delta);
            cs.run_meta = uint8_t((cs.run_meta & 0x80U) | ((delta < 0) ? 0x40U : 0U));
            cs.ema = uint8_t(cs.ema - (cs.ema >> 4) + 15);
            cs.rank_off = uint16_t((cs.rank_off & 0xC000U) | uint16_t(rank));
        } else {
            cs.prev_delta = 0;
            const uint8_t r = rm & 0x3FU;
            cs.run_meta = uint8_t((rm & 0xC0U) | (r < 32 ? (r + 1) : 32));
            cs.ema = uint8_t(cs.ema - (cs.ema >> 4));
            cs.rank_off = uint16_t(ro & 0xC000U);
        }
        prev_active = active;
        prev_rank = rank;
    }
    return 0;
}

template <int Bits, bool Learning>
CACC_INLINE int decode_frame(
    const uint8_t *data, int64_t size, int c, CodecState &st,
    float *out_row, uint32_t &range, uint32_t &code, int64_t &cursor, bool do_refresh) {
    auto normalize = [&]() {
        while (range < 0x01000000U) {
            if (cursor >= size) return false;
            range <<= 8;
            code = (code << 8) | data[cursor++];
        }
        return true;
    };
    constexpr int32_t maximum = int32_t(1) << Bits;
    constexpr int planes = (Bits + 1) / 2;
    constexpr double inv_max = 1.0 / double(maximum);
    const bool use_agpbr = (st.feature_mask & 1) != 0;
    const bool use_tier  = (st.feature_mask & 2) != 0;
    const bool use_ostas = (st.feature_mask & 4) != 0;
    const bool use_sub   = (st.feature_mask & 8) != 0;

    ChannelState *chs = st.ch.data();
    uint32_t *models = st.models;
    uint32_t *sub_models = st.sub_models;
    uint16_t *gates = st.gates;
    int prev_active = 0;
    int64_t prev_rank = 0;

    for (int j = 0; j < c; ++j) {
        ChannelState &cs = chs[j];
        const uint16_t old_u = cs.prior;
        const uint8_t rm = cs.run_meta;
        const uint16_t ro = cs.rank_off;

        const int gc = gate_context(rm & 0x3FU, old_u, uint16_t(maximum), prev_active, cs.ema, use_tier);
        const uint32_t gcut = (range >> 16) * gate_prob8(gates[gc]);
        const int active = code >= gcut;
        if (active) {
            code -= gcut;
            range -= gcut;
        } else {
            range = gcut;
        }
        if (!normalize()) return -6;
        gate_update8(gates[gc], active);

        int32_t rank = 0;
        int32_t level = int32_t(old_u);
        if (active) {
            int msb_ctx = -1;
            const int64_t temporal = ro & 0x3FFFU;
            const int64_t neighbor = prev_rank;
            for (int p = planes - 1; p >= 0; --p) {
                if (p >= 1 && rank) {
                    if (use_sub && msb_ctx >= 0) {
                        const uint32_t row = sub_models[msb_ctx];
                        const uint32_t tot = row >> 24;
                        const uint32_t unit = uint32_t((uint64_t(range) * kRecip256[tot]) >> 32);
                        const uint32_t c0 = row & 0xFFU;
                        const uint32_t c1 = (row >> 8) & 0xFFU;
                        const uint32_t c2 = (row >> 16) & 0xFFU;
                        if (code >= unit * tot) return -6;
                        const int symbol = int(code >= unit * c0) + int(code >= unit * c1) + int(code >= unit * c2);
                        const uint64_t pair = (uint64_t(row) << 8) >> (symbol << 3);
                        const uint32_t cum = uint32_t(pair & 0xFFU);
                        const uint32_t freq = uint32_t((pair >> 8) & 0xFFU) - cum;
                        code -= unit * cum;
                        range = unit * freq;
                        if (!normalize()) return -6;
                        sub_models[msb_ctx] = model8_update(row, symbol);
                        rank |= int32_t(symbol) << (2 * p);
                        msb_ctx = -1;
                        continue;
                    }
                    // Strictly division-free shift-and-subtract bypass decoding.
                    const int nbits = 2 * p;
                    const uint32_t unit = range >> nbits;
                    if (code >= (unit << nbits)) return -6;
                    uint32_t literal = 0;
                    for (int b = nbits - 1; b >= 0; --b) {
                        const uint32_t step = unit << b;
                        const uint32_t bit = uint32_t(code >= step);
                        code -= bit ? step : 0U;
                        literal |= bit << b;
                    }
                    range = unit;
                    if (!normalize()) return -6;
                    rank |= int32_t(literal) << 2;
                    p = 1;
                    continue;
                }
                const int ctx = rank_context_row(p, rank != 0, neighbor, temporal);
                const uint32_t row = models[ctx];
                const uint32_t tot = row >> 24;
                const uint32_t unit = uint32_t((uint64_t(range) * kRecip256[tot]) >> 32);
                const uint32_t c0 = row & 0xFFU;
                const uint32_t c1 = (row >> 8) & 0xFFU;
                const uint32_t c2 = (row >> 16) & 0xFFU;
                if (code >= unit * tot) return -6;
                uint32_t cum = 0, freq = 0;
                int symbol = 0;
                if (p <= 1) {
                    symbol = int(code >= unit * c0) + int(code >= unit * c1) + int(code >= unit * c2);
                    const uint64_t pair = (uint64_t(row) << 8) >> (symbol << 3);
                    cum = uint32_t(pair & 0xFFU);
                    freq = uint32_t((pair >> 8) & 0xFFU) - cum;
                } else {
                    if (code < unit * c0) { symbol = 0; cum = 0; freq = c0; }
                    else if (code < unit * c1) { symbol = 1; cum = c0; freq = c1 - c0; }
                    else if (code < unit * c2) { symbol = 2; cum = c1; freq = c2 - c1; }
                    else { symbol = 3; cum = c2; freq = tot - c2; }
                }
                code -= unit * cum;
                range = unit * freq;
                if (!normalize()) return -6;
                models[ctx] = model8_update(row, symbol);
                if (use_sub && rank == 0 && symbol != 0 && p >= 2) {
                    msb_ctx = (p - 2) * 3 + (symbol - 1);
                }
                rank |= int32_t(symbol) << (2 * p);
            }
            if (rank >= maximum) return -5;

            const int32_t pd = cs.prev_delta;
            if (use_agpbr) {
                const int32_t ps = (rm & 0x40U) ? -1 : 1;
                const int32_t spat_d =
                    (use_ostas && (rm & 0x80U)) ? int32_t(chs[j - 1 - int(ro >> 14)].prev_delta) : 0;
                const int32_t step = (spat_d != 0) ? spat_d : ((pd >= 2 || pd <= -2) ? div_round_3_4(pd) : 0);
                level = unrank_agpbr(int32_t(old_u), rank, maximum, step, ps);
            } else {
                level = int32_t(old_u) + int32_t(unrank_static(rank, old_u, maximum));
            }
            if (level < 0 || level > maximum) return -5;
            const int32_t delta = level - int32_t(old_u);
            if constexpr (Learning) {
                if (use_ostas && j > 0) update_ostas(chs, j, delta, pd, do_refresh);
            }
            cs.prior = uint16_t(level);
            cs.prev_delta = int16_t(delta);
            cs.run_meta = uint8_t((cs.run_meta & 0x80U) | ((delta < 0) ? 0x40U : 0U));
            cs.ema = uint8_t(cs.ema - (cs.ema >> 4) + 15);
            cs.rank_off = uint16_t((cs.rank_off & 0xC000U) | uint16_t(rank));
        } else {
            cs.prev_delta = 0;
            const uint8_t r = rm & 0x3FU;
            cs.run_meta = uint8_t((rm & 0xC0U) | (r < 32 ? (r + 1) : 32));
            cs.ema = uint8_t(cs.ema - (cs.ema >> 4));
            cs.rank_off = uint16_t(ro & 0xC000U);
        }
        prev_active = active;
        prev_rank = rank;
        out_row[j] = float(double(level) * inv_max);
    }
    return 0;
}

template <int Bits>
static int64_t encode_impl(
    const float *x, int64_t n, int c, int feature_mask, int max_span, int lookback, int carry_counts,
    uint8_t *out, int64_t capacity, int64_t *stat) {
    if (n <= 0 || n >= (int64_t(1) << 27) || c <= 0 || c > 1024 || max_span < 1) return -100;
    try {
        CodecState st(c, Bits, feature_mask);
        int64_t at = 0;
        uint32_t seq = 0;
        SpanTerminator term;
        term.max_span = max_span;
        term.lookback = lookback;
        RangeWriter writer{out, capacity, 0, 0, 1, 0xFFFFFFFFU, 0};

        auto close_span = [&]() {
            for (int k = 0; k < 5; ++k) {
                if (!writer.shift()) return false;
            }
            const int64_t size = writer.pos;
            if (at + size + 4 > capacity) return false;
            put_le(out + at + size, span_crc(out + at, size, seq, term.count), 4);
            at += size + 4;
            ++seq;
            term.reset_span();
            if (!carry_counts) st.reset_counts();
            writer = RangeWriter{out + at, capacity - at, 0, 0, 1, 0xFFFFFFFFU, 0};
            return true;
        };

        for (int64_t t = 0; t < n; ++t) {
            if (!writer.bit(0, kContinueProb)) return -101;
            while (writer.range < 0x01000000U) {
                writer.range <<= 8;
                if (!writer.shift()) return -101;
            }

            const bool learn = ((feature_mask & 4) != 0) && (t >= 2) && ((t < 64 && (t & 3) == 0) || (t & 31) == 0);
            int rc;
            if (learn) {
                const bool refresh = (t >= 16) && ((t & 15) == 0);
                rc = encode_frame<Bits, true>(x + t * c, c, st, writer, refresh);
            } else {
                rc = encode_frame<Bits, false>(x + t * c, c, st, writer, false);
            }
            if (rc < 0) return -102;

            bool deficit_hit = false;
            const bool flush = term.choose(t + 1, writer.pos, deficit_hit);
            if (!writer.bit(flush, kNoCloseProb)) return -107;
            while (writer.range < 0x01000000U) {
                writer.range <<= 8;
                if (!writer.shift()) return -107;
            }
            const int64_t shifts = writer.pos + int64_t(writer.cache_size) - 1;
            term.record(shifts + 5);
            if (stat) {
                stat[4 * t + 0] = writer.pos;
                stat[4 * t + 1] = shifts + 5;
                stat[4 * t + 2] = flush ? 1 : 0;
                stat[4 * t + 3] = deficit_hit ? 1 : 0;
            }
            if (flush && !close_span()) return -103;
        }

        if (!writer.bit(1, kContinueProb)) return -104;
        while (writer.range < 0x01000000U) {
            writer.range <<= 8;
            if (!writer.shift()) return -104;
        }
        if (!close_span()) return -105;
        return at;
    } catch (...) {
        return -106;
    }
}

template <int Bits>
static int64_t decode_impl(
    const uint8_t *data, int64_t size, int c, int feature_mask, int max_span, int carry_counts,
    float *out, int64_t frame_capacity) {
    if (size < 9 || c <= 0 || c > 1024 || max_span < 1) return -200;
    try {
        CodecState st(c, Bits, feature_mask);
        int64_t cursor = 0, begin = 0, seen = 0;
        uint32_t seq = 0, range = 0xFFFFFFFFU, code = 0;
        int count = 0;

        auto initialize = [&]() {
            range = 0xFFFFFFFFU;
            code = 0;
            count = 0;
            begin = cursor;
            if (cursor + 5 > size) return false;
            for (int k = 0; k < 5; ++k) code = (code << 8) | data[cursor++];
            return true;
        };
        auto normalize = [&]() {
            while (range < 0x01000000U) {
                if (cursor >= size) return false;
                range <<= 8;
                code = (code << 8) | data[cursor++];
            }
            return true;
        };
        auto close_span = [&]() {
            if (cursor + 4 > size) return false;
            const uint32_t expected_crc =
                uint32_t(data[cursor]) | (uint32_t(data[cursor + 1]) << 8) |
                (uint32_t(data[cursor + 2]) << 16) | (uint32_t(data[cursor + 3]) << 24);
            if (span_crc(data + begin, cursor - begin, seq, count) != expected_crc) return false;
            cursor += 4;
            ++seq;
            if (!carry_counts) st.reset_counts();
            return true;
        };

        if (!initialize()) return -201;
        while (true) {
            const uint32_t cut = (range >> 16) * kContinueProb;
            const bool stop = code >= cut;
            if (stop) {
                code -= cut;
                range -= cut;
            } else {
                range = cut;
            }
            if (!normalize()) return -202;
            if (stop) {
                if (!close_span() || cursor != size) return -203;
                return seen;
            }
            if (seen >= frame_capacity) return -204;

            const int64_t t = seen;
            const bool learn = ((feature_mask & 4) != 0) && (t >= 2) && ((t < 64 && (t & 3) == 0) || (t & 31) == 0);
            int rc;
            if (learn) {
                const bool refresh = (t >= 16) && ((t & 15) == 0);
                rc = decode_frame<Bits, true>(data, size, c, st, out + seen * c, range, code, cursor, refresh);
            } else {
                rc = decode_frame<Bits, false>(data, size, c, st, out + seen * c, range, code, cursor, false);
            }
            if (rc < 0) return -205;

            ++seen;
            ++count;
            const uint32_t close_cut = (range >> 16) * kNoCloseProb;
            const bool flush = code >= close_cut;
            if (flush) {
                code -= close_cut;
                range -= close_cut;
            } else {
                range = close_cut;
            }
            if (!normalize()) return -208;
            if ((seen == 1 || count == max_span || seen % 576 == 0) && !flush) return -209;
            if (flush) {
                if (!close_span() || !initialize()) return -206;
            }
        }
    } catch (...) {
        return -207;
    }
}

} // namespace cacc

CACC_API int64_t cacc_encode(
    const float *x, int64_t n, int c, int bits, int feature_mask, int max_span, int lookback, int carry_counts,
    uint8_t *out, int64_t capacity, int64_t *stat) {
#define CACC_CASE(B) case B: return cacc::encode_impl<B>(x, n, c, feature_mask, max_span, lookback, carry_counts, out, capacity, stat);
    switch (bits) { CACC_CASE(8) CACC_CASE(10) CACC_CASE(12) CACC_CASE(14) }
    return -100;
#undef CACC_CASE
}

CACC_API int64_t cacc_decode(
    const uint8_t *data, int64_t size, int c, int bits, int feature_mask, int max_span, int carry_counts,
    float *out, int64_t frame_capacity) {
#define CACC_CASE(B) case B: return cacc::decode_impl<B>(data, size, c, feature_mask, max_span, carry_counts, out, frame_capacity);
    switch (bits) { CACC_CASE(8) CACC_CASE(10) CACC_CASE(12) CACC_CASE(14) }
    return -200;
#undef CACC_CASE
}

CACC_API int64_t cacc_state_bytes(int c, int bits, int feature_mask) {
    if (c <= 0 || c > 1024) return -1;
    if (bits != 8 && bits != 10 && bits != 12 && bits != 14) return -1;
    cacc::CodecState st(c, bits, feature_mask);
    return int64_t(st.state_bytes());
}
