#include "physics_metrics.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;

static void check(const char* what, double value, double expected, double tolerance)
{
    const bool ok = std::abs(value - expected) <= tolerance;
    std::printf("%-28s %10.4f  expected %10.4f ± %.4f  %s\n", what, value, expected, tolerance, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

static cv::Mat scene(int w, int h, double dx = 0.0, double dy = 0.0)
{
    cv::RNG rng(12345);
    struct Wave { double kx, ky, phase, amp; };
    std::vector<Wave> waves;
    for (int i = 0; i < 24; ++i) {
        const double lambda = rng.uniform(14.0, 60.0);
        const double angle = rng.uniform(0.0, CV_PI);
        waves.push_back({2.0 * CV_PI / lambda * std::cos(angle), 2.0 * CV_PI / lambda * std::sin(angle),
                         rng.uniform(0.0, 2.0 * CV_PI), rng.uniform(3.0, 9.0)});
    }
    cv::Mat out(h, w, CV_32F);
    for (int y = 0; y < h; ++y) {
        float* p = out.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            double v = 125.0;
            for (const Wave& wv : waves) v += wv.amp * std::cos(wv.kx * (x + dx) + wv.ky * (y + dy) + wv.phase);
            p[x] = float(v);
        }
    }
    return out;
}

static cv::Mat blurred(const cv::Mat& src, double sigma)
{
    if (sigma <= 0.0) return src.clone();
    cv::Mat out;
    cv::GaussianBlur(src, out, cv::Size(0, 0), sigma);
    return out;
}

static cv::Mat to8u(const cv::Mat& f, double noise, int seed)
{
    cv::Mat n(f.size(), CV_32F);
    cv::RNG rng(seed);
    rng.fill(n, cv::RNG::NORMAL, 0.0, noise);
    cv::Mat out;
    cv::Mat(f + n).convertTo(out, CV_8U);
    return out;
}

int main()
{
    const int w = 640, h = 480;
    const cv::Mat I = scene(w, h);

    {
        std::printf("radiometric: k_true = 1.05, k = 1.00\n");
        const double kTrue = 1.05;
        const cv::Mat c1 = to8u(I, 0.0, 1);
        const cv::Mat c2 = to8u(I / kTrue, 0.0, 2);
        const ResidualFit f = fitResidual(c1, c2, cv::Mat(), 1.0, 255);
        check("dk", f.dk, kTrue - 1.0, 0.002);
        check("|dr|", std::hypot(f.drx, f.dry), 0.0, 0.05);
        check("dSigma2", f.dSigma2, 0.0, 0.05);
    }
    {
        std::printf("geometric: CAM2 shifted by (0.3, -0.2) px\n");
        const cv::Mat c1 = to8u(I, 0.0, 3);
        const cv::Mat c2 = to8u(scene(w, h, 0.3, -0.2), 0.0, 4);
        const ResidualFit f = fitResidual(c1, c2, cv::Mat(), 1.0, 255);
        check("drx", f.drx, 0.3, 0.015);
        check("dry", f.dry, -0.2, 0.015);
        check("dk", f.dk, 0.0, 0.005);
    }
    {
        std::printf("defocus: sigma1 = 1.3 px, sigma2 = 1.0 px\n");
        const cv::Mat c1 = to8u(blurred(I, 1.3), 0.0, 5);
        const cv::Mat c2 = to8u(blurred(I, 1.0), 0.0, 6);
        const ResidualFit f = fitResidual(c1, c2, cv::Mat(), 1.0, 255);
        check("dSigma2", f.dSigma2, 1.3 * 1.3 - 1.0, 0.04);
        check("|dr|", std::hypot(f.drx, f.dry), 0.0, 0.05);
    }
    {
        std::printf("noise only: sigma = 2 DN per channel\n");
        const cv::Mat c1 = to8u(I, 2.0, 7);
        const cv::Mat c2 = to8u(I, 2.0, 8);
        const ResidualFit f = fitResidual(c1, c2, cv::Mat(), 1.0, 255);
        check("residual rms", f.rmsResidual, std::sqrt(2.0 * (4.0 + 1.0 / 12.0)), 0.05);
        check("dk", f.dk, 0.0, 0.01);
    }
    {
        std::printf("all together: dk 0.02, dr (0.25, 0.1), sigma 1.2/1.0, noise 1 DN\n");
        const double kTrue = 1.02;
        const cv::Mat c1 = to8u(blurred(I, 1.2), 1.0, 9);
        const cv::Mat c2 = to8u(blurred(scene(w, h, 0.25, 0.1), 1.0) / kTrue, 1.0, 10);
        const ResidualFit f = fitResidual(c1, c2, cv::Mat(), 1.0, 255);
        check("dk", f.dk, kTrue - 1.0, 0.003);
        check("drx", f.drx, 0.25, 0.02);
        check("dry", f.dry, 0.1, 0.02);
        check("dSigma2", f.dSigma2, 1.2 * 1.2 - 1.0, 0.08);
    }
    std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}
