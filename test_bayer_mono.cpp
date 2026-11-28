#include "bayer_mono.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kBlack = 3840, kWhite = 1023 << 6, kSat = 1020 << 6;
constexpr double kScale = 255.0 / (kWhite - kBlack);

struct Raw {
    int w, h;
    size_t stride;
    std::vector<uint16_t> data;
    uint16_t& at(int x, int y) { return data[size_t(y) * stride / 2 + size_t(x)]; }
    const uchar* bytes() const { return reinterpret_cast<const uchar*>(data.data()); }
};

Raw makeRaw(int w, int h)
{
    Raw r{w, h, size_t(w + 16) * 2, {}};
    r.data.assign(r.stride / 2 * size_t(h), 0);
    return r;
}

int fails = 0;
void check(bool ok, const std::string& what)
{
    if (!ok) {
        ++fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

std::vector<double> kernel(int r)
{
    const int n = 2 * r + 1;
    std::vector<double> g(static_cast<size_t>(n)), w(static_cast<size_t>(n), 0.0);
    for (int k = 0; k < n; ++k) {
        double c = 1.0;
        for (int i = 0; i < k; ++i) c = c * (n - 1 - i) / (i + 1);
        g[size_t(k)] = c / std::pow(4.0, r);
    }
    for (int k = 0; k < n; ++k)
        if ((k - r) % 2 == 0) w[size_t(k)] = 2.0 * g[size_t(k)];
    std::vector<double> h(static_cast<size_t>(n * n));
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
            h[size_t(y * n + x)] = (x == r && y == r ? 1.0 : 0.0) + g[size_t(y)] * g[size_t(x)] - w[size_t(y)] * w[size_t(x)];
    return h;
}

int reflect(int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; }

cv::Mat reference(Raw& raw, const std::array<float, 4>& gains, int r)
{
    cv::Mat out(raw.h, raw.w, CV_8UC1);
    if (r == 0) {
        for (int y = 0; y < raw.h; ++y)
            for (int x = 0; x < raw.w; ++x) {
                const int v = raw.at(x, y);
                const double s = std::max(v - kBlack, 0) * gains[size_t((y & 1) * 2 + (x & 1))] * kScale;
                out.at<uchar>(y, x) = v >= kSat ? 255 : uchar(std::min(255.0, std::floor(s + 0.5)));
            }
        return out;
    }
    const std::vector<double> h = kernel(r);
    const int n = 2 * r + 1;
    for (int y = 0; y < raw.h; ++y)
        for (int x = 0; x < raw.w; ++x) {
            double s = 0.0;
            bool sat = false;
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    const int yy = reflect(y + dy, raw.h), xx = reflect(x + dx, raw.w);
                    const int v = raw.at(xx, yy);
                    sat = sat || v >= kSat;
                    s += h[size_t((dy + r) * n + dx + r)] * (v - kBlack) * gains[size_t((yy & 1) * 2 + (xx & 1))] * kScale;
                }
            out.at<uchar>(y, x) = sat ? 255 : uchar(std::clamp(int(std::lrint(s)), 0, 255));
        }
    return out;
}

int maxDiff(const cv::Mat& a, const cv::Mat& b)
{
    cv::Mat d;
    cv::absdiff(a, b, d);
    double m = 0.0;
    cv::minMaxLoc(d, nullptr, &m);
    return int(m);
}

void testUniformColour()
{
    std::mt19937 rng(1);
    for (int r = 1; r <= 2; ++r)
        for (int trial = 0; trial < 20; ++trial) {
            Raw raw = makeRaw(37 + trial, 23 + trial % 5);
            std::uniform_int_distribution<int> level(kBlack, 1019 << 6);
            std::uniform_real_distribution<float> gain(0.3f, 3.0f);
            const int c[4] = {level(rng), level(rng), level(rng), level(rng)};
            const std::array<float, 4> g{gain(rng), gain(rng), gain(rng), gain(rng)};
            for (int y = 0; y < raw.h; ++y)
                for (int x = 0; x < raw.w; ++x) raw.at(x, y) = uint16_t(c[(y & 1) * 2 + (x & 1)]);
            double expect = 0.0;
            for (int p = 0; p < 4; ++p) expect += (c[p] - kBlack) * g[size_t(p)] * kScale / 4.0;
            BayerMono mono;
            cv::Mat out;
            mono.convert(raw.bytes(), raw.stride, raw.w, raw.h, g, r, out);
            double lo = 0.0, hi = 0.0;
            cv::minMaxLoc(out, &lo, &hi);
            const double want = std::min(255.0, expect);
            check(hi - lo <= 1.0 && std::abs(lo - want) <= 1.0,
                  "uniform colour r=" + std::to_string(r) + ": min " + std::to_string(lo) + " max "
                      + std::to_string(hi) + " want " + std::to_string(want));
        }
}

void testAgainstReference()
{
    std::mt19937 rng(2);
    for (int r = 0; r <= 2; ++r)
        for (int trial = 0; trial < 6; ++trial) {
            Raw raw = makeRaw(64 + 13 * trial, 31 + 7 * trial);
            std::uniform_int_distribution<int> v(0, 65535);
            for (int y = 0; y < raw.h; ++y)
                for (int x = 0; x < raw.w; ++x) {
                    int s = v(rng);
                    s = std::min(s, kSat + 2000);
                    if (s >= kSat && (rng() % 50)) s = kBlack + int(rng() % 40000);
                    raw.at(x, y) = uint16_t(s);
                }
            const std::array<float, 4> g{1.1f, 0.9f, 1.05f, 2.2f};
            BayerMono mono;
            cv::Mat out;
            mono.convert(raw.bytes(), raw.stride, raw.w, raw.h, g, r, out);
            const int d = maxDiff(out, reference(raw, g, r));
            check(d <= 1, "reference r=" + std::to_string(r) + " size " + std::to_string(raw.w) + "x"
                              + std::to_string(raw.h) + ": max diff " + std::to_string(d));
        }
}

void testSaturationWindow()
{
    for (int r = 1; r <= 2; ++r) {
        Raw raw = makeRaw(40, 30);
        for (int y = 0; y < raw.h; ++y)
            for (int x = 0; x < raw.w; ++x) raw.at(x, y) = uint16_t(kBlack + 6400);
        raw.at(20, 15) = uint16_t(kSat);
        BayerMono mono;
        cv::Mat out;
        mono.convert(raw.bytes(), raw.stride, raw.w, raw.h, {1, 1, 1, 1}, r, out);
        bool ok = true;
        for (int y = 0; y < raw.h; ++y)
            for (int x = 0; x < raw.w; ++x) {
                const bool inside = std::abs(x - 20) <= r && std::abs(y - 15) <= r;
                ok = ok && ((out.at<uchar>(y, x) == 255) == inside);
            }
        check(ok, "saturation flags the (2r+1)^2 window, r=" + std::to_string(r));
    }
}

void testStats()
{
    Raw raw = makeRaw(8, 4);
    const int c[4] = {kBlack + 640, kBlack + 1280, kBlack + 1920, kBlack + 2560};
    for (int y = 0; y < raw.h; ++y)
        for (int x = 0; x < raw.w; ++x) raw.at(x, y) = uint16_t(c[(y & 1) * 2 + (x & 1)]);
    raw.at(0, 0) = uint16_t(kSat);
    for (int r = 0; r <= 2; ++r) {
        BayerMono mono;
        cv::Mat out;
        BayerStats st;
        mono.convert(raw.bytes(), raw.stride, raw.w, raw.h, {2, 2, 2, 2}, r, out, &st);
        bool ok = st.cells == 7.0 && st.allCells == 8.0;
        for (int p = 0; p < 4; ++p) ok = ok && std::abs(st.sum[size_t(p)] / 7.0 - (c[p] - kBlack) * kScale) < 1e-3;
        check(ok, "Balance statistics before the gains, r=" + std::to_string(r));
    }
}

void bench()
{
    Raw raw = makeRaw(1456, 1088);
    std::mt19937 rng(3);
    for (auto& v : raw.data) v = uint16_t(kBlack + rng() % 30000);
    BayerMono mono;
    cv::Mat out;
    for (int r = 0; r <= 2; ++r) {
        std::vector<double> ms;
        for (int i = 0; i < 200; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            mono.convert(raw.bytes(), raw.stride, raw.w, raw.h, {1.1f, 1.0f, 1.0f, 2.0f}, r, out);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::nth_element(ms.begin(), ms.begin() + 100, ms.end());
        std::printf("radius %d: %.2f ms per 1456x1088 frame (median of 200, source in cache)\n", r, ms[100]);
    }
}

}

int main(int argc, char** argv)
{
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return 0;
    }
    testUniformColour();
    testAgainstReference();
    testSaturationWindow();
    testStats();
    if (fails) return 1;
    std::puts("OK");
    return 0;
}
