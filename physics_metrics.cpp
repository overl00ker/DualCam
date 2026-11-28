#include "physics_metrics.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>

ResidualFit fitResidual(const cv::Mat& cam1, const cv::Mat& cam2, const cv::Mat& valid, double k, int clip)
{
    ResidualFit fit;
    if (cam1.empty() || cam1.type() != CV_8UC1 || cam2.type() != CV_8UC1 || cam1.size() != cam2.size()
        || cam1.rows < 16 || cam1.cols < 16)
        return fit;

    constexpr double kSmooth = 1.0;
    const int reach = int(std::ceil(3.0 * kSmooth)) + 1;
    cv::Mat bad = (cam1 >= clip) | (cam2 >= clip);
    if (!valid.empty() && valid.size() == cam1.size() && valid.type() == CV_8UC1) bad |= (valid == 0);
    cv::dilate(bad, bad, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * reach + 1, 2 * reach + 1)));

    cv::Mat a, b;
    cam1.convertTo(a, CV_32F);
    cam2.convertTo(b, CV_32F);
    cv::Mat as, bs;
    cv::GaussianBlur(a, as, cv::Size(0, 0), kSmooth, kSmooth, cv::BORDER_REFLECT);
    cv::GaussianBlur(b, bs, cv::Size(0, 0), kSmooth, kSmooth, cv::BORDER_REFLECT);
    const cv::Mat m = 0.5 * (as + k * bs);

    double S[5][5] = {};
    double Sd[5] = {};
    double Sr[5] = {};
    double Srr = 0.0, s1 = 0.0, s11 = 0.0, s2 = 0.0, s22 = 0.0, sg = 0.0;
    long long n = 0;
    for (int y = reach; y < cam1.rows - reach; ++y) {
        const float* m0 = m.ptr<float>(y - 1);
        const float* mc = m.ptr<float>(y);
        const float* m1 = m.ptr<float>(y + 1);
        const float* pa = as.ptr<float>(y);
        const float* pb = bs.ptr<float>(y);
        const uchar* ra = cam1.ptr<uchar>(y);
        const uchar* rb = cam2.ptr<uchar>(y);
        const uchar* pbad = bad.ptr<uchar>(y);
        for (int x = reach; x < cam1.cols - reach; ++x) {
            if (pbad[x]) continue;
            const double X[5] = {1.0, double(pb[x]), 0.5 * (double(mc[x + 1]) - mc[x - 1]),
                                 0.5 * (double(m1[x]) - m0[x]),
                                 double(mc[x - 1]) + mc[x + 1] + m0[x] + m1[x] - 4.0 * mc[x]};
            const double d = double(pa[x]) - k * pb[x];
            const double raw = double(ra[x]) - k * rb[x];
            for (int i = 0; i < 5; ++i) {
                Sd[i] += X[i] * d;
                Sr[i] += X[i] * raw;
                for (int j = i; j < 5; ++j) S[i][j] += X[i] * X[j];
            }
            Srr += raw * raw;
            s1 += ra[x];
            s11 += double(ra[x]) * ra[x];
            s2 += rb[x];
            s22 += double(rb[x]) * rb[x];
            sg += X[2] * X[2] + X[3] * X[3];
            ++n;
        }
    }
    if (n < 100) return fit;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < i; ++j) S[i][j] = S[j][i];

    double scale[5];
    for (int i = 0; i < 5; ++i) scale[i] = S[i][i] > 0.0 ? std::sqrt(S[i][i] / n) : 1.0;
    cv::Mat M(5, 5, CV_64F), rhs(5, 1, CV_64F), beta;
    for (int i = 0; i < 5; ++i) {
        rhs.at<double>(i) = Sd[i] / (n * scale[i]);
        for (int j = 0; j < 5; ++j) M.at<double>(i, j) = S[i][j] / (n * scale[i] * scale[j]);
    }
    if (!cv::solve(M, rhs, beta, cv::DECOMP_SVD)) return fit;
    double B[5];
    for (int i = 0; i < 5; ++i) B[i] = beta.at<double>(i) / scale[i];

    double quad = 0.0, lin = 0.0;
    for (int i = 0; i < 5; ++i) {
        lin += B[i] * Sr[i];
        for (int j = 0; j < 5; ++j) quad += B[i] * B[j] * S[i][j];
    }

    fit.valid = true;
    fit.pixels = n;
    fit.offset = B[0];
    fit.dk = B[1];
    fit.drx = -B[2];
    fit.dry = -B[3];
    fit.dSigma2 = 2.0 * B[4];
    fit.rmsTotal = std::sqrt(Srr / n);
    fit.rmsOffset = std::abs(B[0]);
    fit.rmsRadiometric = std::abs(B[1]) * std::sqrt(S[1][1] / n);
    fit.rmsGeometric = std::sqrt(std::max(0.0, (B[2] * B[2] * S[2][2] + 2.0 * B[2] * B[3] * S[2][3]
                                                + B[3] * B[3] * S[3][3]) / n));
    fit.rmsDefocus = std::abs(B[4]) * std::sqrt(S[4][4] / n);
    fit.rmsResidual = std::sqrt(std::max(0.0, (Srr - 2.0 * lin + quad) / n));
    fit.mean1 = s1 / n;
    fit.mean2 = s2 / n;
    fit.meanSq1 = s11 / n;
    fit.meanSq2 = s22 / n;
    fit.rmsGradient = std::sqrt(sg / n);
    fit.rmsLaplacian = std::sqrt(S[4][4] / n);
    return fit;
}
