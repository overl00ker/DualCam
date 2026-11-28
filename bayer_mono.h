#ifndef BAYER_MONO_H
#define BAYER_MONO_H

#include <opencv2/core.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

struct BayerStats {
    std::array<double, 4> sum{};
    double cells = 0.0;
    double allCells = 0.0;
};

class BayerMono {
public:
    void convert(const uchar* data, size_t stride, int width, int height,
                 const std::array<float, 4>& gains, int radius, cv::Mat& out,
                 BayerStats* stats = nullptr);

private:
    std::array<std::vector<uint16_t>, 2> m_raw;
    std::array<std::vector<float>, 5> m_signal;
    std::array<std::vector<uchar>, 5> m_sat;
    std::vector<float> m_gv, m_wv;
    std::vector<uchar> m_satv;
};

#endif
