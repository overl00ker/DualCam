#ifndef GST_CAPTURE_H
#define GST_CAPTURE_H

#include "bayer_mono.h"

#include <opencv2/core.hpp>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

typedef struct _GstElement GstElement;

class GstCapture {
public:
    GstCapture() = default;
    ~GstCapture();
    GstCapture(const GstCapture&) = delete;
    GstCapture& operator=(const GstCapture&) = delete;

    bool open(const std::string& pipeline, std::string* error = nullptr);
    void close();
    bool isOpened() const { return m_pipeline != nullptr; }

    bool read(cv::Mat& out, int64_t& ptsNs, int timeoutMs, BayerStats* stats = nullptr);

    void setBayerGains(const std::array<float, 4>& gains);
    void setLumaRadius(int radius) { m_lumaRadius = radius; }

    std::string takeError();

private:
    GstElement* m_pipeline = nullptr;
    GstElement* m_sink = nullptr;
    std::mutex m_gainMutex;
    std::array<float, 4> m_bayerGains{1.0f, 1.0f, 1.0f, 1.0f};
    std::atomic<int> m_lumaRadius{2};
    BayerMono m_mono;
};

#endif
