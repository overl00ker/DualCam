#include "gst_capture.h"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>

namespace {

GstPadProbeReturn acceptVideoMeta(GstPad*, GstPadProbeInfo* info, gpointer)
{
    GstQuery* query = GST_PAD_PROBE_INFO_QUERY(info);
    if (GST_QUERY_TYPE(query) != GST_QUERY_ALLOCATION) return GST_PAD_PROBE_OK;
    gst_query_add_allocation_meta(query, GST_VIDEO_META_API_TYPE, nullptr);
    return GST_PAD_PROBE_HANDLED;
}

bool readBayer(GstSample* sample, const std::array<float, 4>& gains, int radius, BayerMono& mono,
               cv::Mat& out, BayerStats* stats)
{
    const GstStructure* st = gst_caps_get_structure(gst_sample_get_caps(sample), 0);
    const char* format = gst_structure_get_string(st, "format");
    int width = 0, height = 0;
    if (!format || !g_str_has_suffix(format, "16le") || !gst_structure_get_int(st, "width", &width)
        || !gst_structure_get_int(st, "height", &height) || width < 2 || height < 2)
        return false;
    GstBuffer* buf = gst_sample_get_buffer(sample);
    GstMapInfo map;
    if (!buf || !gst_buffer_map(buf, &map, GST_MAP_READ)) return false;
    const GstVideoMeta* meta = gst_buffer_get_video_meta(buf);
    const size_t stride = meta && meta->stride[0] > 0 ? size_t(meta->stride[0]) : map.size / size_t(height);
    const bool ok = stride >= size_t(width) * 2 && stride * size_t(height) <= map.size;
    if (ok) mono.convert(map.data, stride, width, height, gains, radius, out, stats);
    gst_buffer_unmap(buf, &map);
    return ok;
}

std::string busError(GstElement* pipeline)
{
    GstBus* bus = gst_element_get_bus(pipeline);
    GstMessage* msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
    std::string text;
    if (msg) {
        GError* err = nullptr;
        gst_message_parse_error(msg, &err, nullptr);
        if (err) text = err->message;
        g_clear_error(&err);
        gst_message_unref(msg);
    }
    gst_object_unref(bus);
    return text;
}

}

GstCapture::~GstCapture()
{
    close();
}

bool GstCapture::open(const std::string& pipeline, std::string* error)
{
    close();
    GError* err = nullptr;
    if (!gst_init_check(nullptr, nullptr, &err)) {
        if (error) *error = err ? err->message : "gst_init failed";
        g_clear_error(&err);
        return false;
    }
    GstElement* pipe = gst_parse_launch(pipeline.c_str(), &err);
    if (!pipe || err) {
        if (error) *error = err ? err->message : "gst_parse_launch failed";
        g_clear_error(&err);
        if (pipe) gst_object_unref(pipe);
        return false;
    }
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
    if (!sink || !GST_IS_APP_SINK(sink)) {
        if (error) *error = "pipeline has no appsink named \"sink\"";
        if (sink) gst_object_unref(sink);
        gst_object_unref(pipe);
        return false;
    }
    GstPad* pad = gst_element_get_static_pad(sink, "sink");
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM, acceptVideoMeta, nullptr, nullptr);
    gst_object_unref(pad);

    if (gst_element_set_state(pipe, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE
        || gst_element_get_state(pipe, nullptr, nullptr, 5 * GST_SECOND) == GST_STATE_CHANGE_FAILURE) {
        if (error) {
            *error = busError(pipe);
            if (error->empty()) *error = "pipeline failed to start";
        }
        gst_element_set_state(pipe, GST_STATE_NULL);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        return false;
    }
    m_pipeline = pipe;
    m_sink = sink;
    return true;
}

void GstCapture::setBayerGains(const std::array<float, 4>& gains)
{
    std::lock_guard<std::mutex> lock(m_gainMutex);
    m_bayerGains = gains;
}

std::string GstCapture::takeError()
{
    return m_pipeline ? busError(m_pipeline) : std::string();
}

void GstCapture::close()
{
    if (!m_pipeline) return;
    gst_element_set_state(m_pipeline, GST_STATE_NULL);
    gst_object_unref(m_sink);
    gst_object_unref(m_pipeline);
    m_sink = nullptr;
    m_pipeline = nullptr;
}

bool GstCapture::read(cv::Mat& out, int64_t& ptsNs, int timeoutMs, BayerStats* stats)
{
    ptsNs = -1;
    if (!m_sink) return false;
    GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(m_sink), GstClockTime(timeoutMs) * GST_MSECOND);
    if (!sample) return false;

    bool ok = false;
    GstBuffer* buf = gst_sample_get_buffer(sample);
    GstVideoInfo info;
    GstVideoFrame frame;
    if (gst_structure_has_name(gst_caps_get_structure(gst_sample_get_caps(sample), 0), "video/x-bayer")) {
        std::array<float, 4> gains;
        {
            std::lock_guard<std::mutex> lock(m_gainMutex);
            gains = m_bayerGains;
        }
        ok = readBayer(sample, gains, m_lumaRadius.load(), m_mono, out, stats);
    } else if (buf && gst_video_info_from_caps(&info, gst_sample_get_caps(sample))
               && GST_VIDEO_INFO_FORMAT(&info) == GST_VIDEO_FORMAT_BGR
               && gst_video_frame_map(&frame, &info, buf, GST_MAP_READ)) {
        const cv::Mat plane(GST_VIDEO_FRAME_HEIGHT(&frame), GST_VIDEO_FRAME_WIDTH(&frame), CV_8UC3,
                            GST_VIDEO_FRAME_PLANE_DATA(&frame, 0), size_t(GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0)));
        plane.copyTo(out);
        gst_video_frame_unmap(&frame);
        ok = true;
    }
    if (buf && GST_BUFFER_PTS_IS_VALID(buf)) ptsNs = int64_t(GST_BUFFER_PTS(buf));
    gst_sample_unref(sample);
    return ok;
}
