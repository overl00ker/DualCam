#include "bayer_mono.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

constexpr int kBlackLevel16 = 3840;
constexpr int kWhiteLevel16 = 1023 << 6;
constexpr int kSaturated16 = 1020 << 6;
constexpr float kScale8 = 255.0f / float(kWhiteLevel16 - kBlackLevel16);

void monoRow(const uint16_t* raw, uchar* out, int width, float k0, float k1)
{
    int x = 0;
#if defined(__ARM_NEON)
    const uint16x8_t black = vdupq_n_u16(kBlackLevel16), sat = vdupq_n_u16(kSaturated16);
    const float kk[4] = {k0, k1, k0, k1};
    const float32x4_t k = vld1q_f32(kk), half = vdupq_n_f32(0.5f);
    for (; x + 16 <= width; x += 16) {
        const uint16x8_t ra = vld1q_u16(raw + x), rb = vld1q_u16(raw + x + 8);
        const uint8x16_t clipped = vcombine_u8(vmovn_u16(vcgeq_u16(ra, sat)), vmovn_u16(vcgeq_u16(rb, sat)));
        const uint16x8_t a = vqsubq_u16(ra, black);
        const uint16x8_t b = vqsubq_u16(rb, black);
        const uint16x4_t p[4] = {vget_low_u16(a), vget_high_u16(a), vget_low_u16(b), vget_high_u16(b)};
        uint32x4_t r[4];
        for (int i = 0; i < 4; ++i)
            r[i] = vcvtq_u32_f32(vmlaq_f32(half, vcvtq_f32_u32(vmovl_u16(p[i])), k));
        const uint16x8_t lo = vcombine_u16(vqmovn_u32(r[0]), vqmovn_u32(r[1]));
        const uint16x8_t hi = vcombine_u16(vqmovn_u32(r[2]), vqmovn_u32(r[3]));
        vst1q_u8(out + x, vorrq_u8(vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi)), clipped));
    }
#endif
    for (; x < width; ++x) {
        const float v = float(std::max(int(raw[x]) - kBlackLevel16, 0)) * ((x & 1) ? k1 : k0) + 0.5f;
        out[x] = raw[x] >= kSaturated16 ? uchar(255) : uchar(std::min(v, 255.0f));
    }
}

void signalRow(const uint16_t* raw, float* v, uchar* sat, int width, float k0, float k1)
{
    int x = 0;
#if defined(__ARM_NEON)
    const float kk[4] = {k0, k1, k0, k1};
    const float32x4_t k = vld1q_f32(kk);
    const int32x4_t black = vdupq_n_s32(kBlackLevel16);
    const uint16x8_t satLevel = vdupq_n_u16(kSaturated16);
    for (; x + 8 <= width; x += 8) {
        const uint16x8_t r = vld1q_u16(raw + x);
        vst1_u8(sat + x, vmovn_u16(vcgeq_u16(r, satLevel)));
        const int32x4_t lo = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r))), black);
        const int32x4_t hi = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(r))), black);
        vst1q_f32(v + x, vmulq_f32(vcvtq_f32_s32(lo), k));
        vst1q_f32(v + x + 4, vmulq_f32(vcvtq_f32_s32(hi), k));
    }
#endif
    for (; x < width; ++x) {
        v[x] = float(int(raw[x]) - kBlackLevel16) * ((x & 1) ? k1 : k0);
        sat[x] = raw[x] >= kSaturated16 ? uchar(255) : uchar(0);
    }
}

void reflectEnds(float* row, int width, int r)
{
    for (int i = 1; i <= r; ++i) {
        row[-i] = row[i];
        row[width - 1 + i] = row[width - 1 - i];
    }
}

int reflectIndex(int i, int n)
{
    return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
}

void orRows(const uchar* const* sats, int n, uchar* satv, int width)
{
    int x = 0;
#if defined(__ARM_NEON)
    for (; x + 16 <= width; x += 16) {
        uint8x16_t s = vld1q_u8(sats[0] + x);
        for (int i = 1; i < n; ++i) s = vorrq_u8(s, vld1q_u8(sats[i] + x));
        vst1q_u8(satv + x, s);
    }
#endif
    for (; x < width; ++x) {
        uchar s = 0;
        for (int i = 0; i < n; ++i) s |= sats[i][x];
        satv[x] = s;
    }
}

uchar toU8(float v)
{
    return uchar(std::clamp(int(std::lrint(v)), 0, 255));
}

#if defined(__ARM_NEON)
uint8x8_t toU8(float32x4_t lo, float32x4_t hi)
{
    return vqmovn_u16(vcombine_u16(vqmovun_s32(vcvtnq_s32_f32(lo)), vqmovun_s32(vcvtnq_s32_f32(hi))));
}
#endif

void lumaRow3(const float* const* rows, const uchar* const* sats, float* gv, uchar* satv, uchar* out, int width)
{
    int x = -1;
    const int end = width + 1;
#if defined(__ARM_NEON)
    const float32x4_t quarter = vdupq_n_f32(0.25f);
    for (; x + 4 <= end; x += 4) {
        const float32x4_t a = vld1q_f32(rows[0] + x), b = vld1q_f32(rows[1] + x), c = vld1q_f32(rows[2] + x);
        vst1q_f32(gv + x, vmulq_f32(vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, b)), quarter));
    }
#endif
    for (; x < end; ++x) gv[x] = (rows[0][x] + rows[2][x] + (rows[1][x] + rows[1][x])) * 0.25f;
    orRows(sats, 3, satv, width);

    x = 0;
#if defined(__ARM_NEON)
    for (; x + 8 <= width; x += 8) {
        float32x4_t l[2];
        for (int h = 0; h < 2; ++h) {
            const float* g = gv + x + 4 * h;
            const float32x4_t a = vld1q_f32(g - 1), b = vld1q_f32(g), c = vld1q_f32(g + 1);
            l[h] = vmulq_f32(vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, b)), quarter);
        }
        const uint8x8_t sat = vorr_u8(vorr_u8(vld1_u8(satv + x - 1), vld1_u8(satv + x)), vld1_u8(satv + x + 1));
        vst1_u8(out + x, vorr_u8(toU8(l[0], l[1]), sat));
    }
#endif
    for (; x < width; ++x) {
        const float l = (gv[x - 1] + gv[x + 1] + (gv[x] + gv[x])) * 0.25f;
        out[x] = (satv[x - 1] | satv[x] | satv[x + 1]) ? uchar(255) : toU8(l);
    }
}

void lumaRow5(const float* const* rows, const uchar* const* sats, float* gv, float* wv, uchar* satv,
              uchar* out, int width)
{
    int x = -2;
    const int end = width + 2;
#if defined(__ARM_NEON)
    const float32x4_t four = vdupq_n_f32(4.0f), six = vdupq_n_f32(6.0f);
    const float32x4_t sixteenth = vdupq_n_f32(1.0f / 16.0f), eighth = vdupq_n_f32(1.0f / 8.0f);
    for (; x + 4 <= end; x += 4) {
        const float32x4_t s2 = vaddq_f32(vld1q_f32(rows[0] + x), vld1q_f32(rows[4] + x));
        const float32x4_t s1 = vaddq_f32(vld1q_f32(rows[1] + x), vld1q_f32(rows[3] + x));
        const float32x4_t e = vaddq_f32(s2, vmulq_f32(vld1q_f32(rows[2] + x), six));
        vst1q_f32(gv + x, vmulq_f32(vaddq_f32(e, vmulq_f32(s1, four)), sixteenth));
        vst1q_f32(wv + x, vmulq_f32(e, eighth));
    }
#endif
    for (; x < end; ++x) {
        const float s2 = rows[0][x] + rows[4][x], s1 = rows[1][x] + rows[3][x];
        const float e = s2 + rows[2][x] * 6.0f;
        gv[x] = (e + s1 * 4.0f) * (1.0f / 16.0f);
        wv[x] = e * (1.0f / 8.0f);
    }
    orRows(sats, 5, satv, width);

    const float* m = rows[2];
    x = 0;
#if defined(__ARM_NEON)
    for (; x + 8 <= width; x += 8) {
        float32x4_t l[2];
        for (int h = 0; h < 2; ++h) {
            const int i = x + 4 * h;
            const float32x4_t ge = vaddq_f32(vaddq_f32(vld1q_f32(gv + i - 2), vld1q_f32(gv + i + 2)),
                                             vmulq_f32(vld1q_f32(gv + i), six));
            const float32x4_t go = vaddq_f32(vld1q_f32(gv + i - 1), vld1q_f32(gv + i + 1));
            const float32x4_t gh = vmulq_f32(vaddq_f32(ge, vmulq_f32(go, four)), sixteenth);
            const float32x4_t we = vaddq_f32(vaddq_f32(vld1q_f32(wv + i - 2), vld1q_f32(wv + i + 2)),
                                             vmulq_f32(vld1q_f32(wv + i), six));
            l[h] = vsubq_f32(vaddq_f32(vld1q_f32(m + i), gh), vmulq_f32(we, eighth));
        }
        uint8x8_t sat = vld1_u8(satv + x - 2);
        for (int d = -1; d <= 2; ++d) sat = vorr_u8(sat, vld1_u8(satv + x + d));
        vst1_u8(out + x, vorr_u8(toU8(l[0], l[1]), sat));
    }
#endif
    for (; x < width; ++x) {
        const float ge = gv[x - 2] + gv[x + 2] + gv[x] * 6.0f, go = gv[x - 1] + gv[x + 1];
        const float gh = (ge + go * 4.0f) * (1.0f / 16.0f);
        const float we = wv[x - 2] + wv[x + 2] + wv[x] * 6.0f;
        const float l = m[x] + gh - we * (1.0f / 8.0f);
        const uchar sat = satv[x - 2] | satv[x - 1] | satv[x] | satv[x + 1] | satv[x + 2];
        out[x] = sat ? uchar(255) : toU8(l);
    }
}

void addCells(const uint16_t* r0, const uint16_t* r1, int width, BayerStats& s)
{
    for (int x = 0; x + 1 < width; x += 2) {
        const int v[4] = {r0[x], r0[x + 1], r1[x], r1[x + 1]};
        float p[4];
        bool use = true;
        for (int i = 0; i < 4; ++i) {
            p[i] = float(v[i] - kBlackLevel16) * kScale8;
            use = use && v[i] < kSaturated16 && p[i] >= 0.5f && p[i] < 250.0f;
        }
        if (!use) continue;
        for (int i = 0; i < 4; ++i) s.sum[size_t(i)] += p[i];
        s.cells += 1.0;
    }
    s.allCells += double(width / 2);
}

}

void BayerMono::convert(const uchar* data, size_t stride, int width, int height,
                        const std::array<float, 4>& gains, int radius, cv::Mat& out, BayerStats* stats)
{
    out.create(height, width, CV_8UC1);
    if (stats) *stats = BayerStats();
    int r = std::clamp(radius, 0, 2);
    while (r > 0 && (width < 2 * r + 1 || height < 2 * r + 1)) --r;

    for (auto& row : m_raw) row.resize(size_t(width));
    auto readRow = [&](int y) -> const uint16_t* {
        uint16_t* row = m_raw[size_t(y & 1)].data();
        std::memcpy(row, data + size_t(y) * stride, size_t(width) * 2);
        if (stats && (y & 1)) addCells(m_raw[0].data(), row, width, *stats);
        return row;
    };

    if (r == 0) {
        for (int y = 0; y < height; ++y) {
            const int pos = (y & 1) * 2;
            monoRow(readRow(y), out.ptr<uchar>(y), width, gains[pos] * kScale8, gains[pos + 1] * kScale8);
        }
        return;
    }

    const int taps = 2 * r + 1;
    const size_t padded = size_t(width + 2 * r);
    for (int i = 0; i < taps; ++i) {
        m_signal[size_t(i)].resize(padded);
        m_sat[size_t(i)].assign(padded, 0);
    }
    m_gv.resize(padded);
    m_wv.resize(padded);
    m_satv.assign(padded, 0);

    int next = 0;
    const float* rows[5];
    const uchar* sats[5];
    for (int y = 0; y < height; ++y) {
        for (const int last = std::min(height - 1, y + r); next <= last; ++next) {
            const size_t slot = size_t(next % taps);
            const int pos = (next & 1) * 2;
            float* v = m_signal[slot].data() + r;
            signalRow(readRow(next), v, m_sat[slot].data() + r, width, gains[pos] * kScale8,
                      gains[pos + 1] * kScale8);
            reflectEnds(v, width, r);
        }
        for (int d = -r; d <= r; ++d) {
            const size_t slot = size_t(reflectIndex(y + d, height) % taps);
            rows[d + r] = m_signal[slot].data() + r;
            sats[d + r] = m_sat[slot].data() + r;
        }
        if (r == 1)
            lumaRow3(rows, sats, m_gv.data() + r, m_satv.data() + r, out.ptr<uchar>(y), width);
        else
            lumaRow5(rows, sats, m_gv.data() + r, m_wv.data() + r, m_satv.data() + r, out.ptr<uchar>(y), width);
    }
}
