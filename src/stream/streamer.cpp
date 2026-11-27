#include "inner/stream/streamer.h"
#include <cerrno>
#include <cstdio>
extern "C" {   /* FFmpeg 是 C 库，头文件无 C++ 保护，必须包 extern "C" 否则符号被 mangle 链接失败 */
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libavutil/time.h>
#include <libswscale/swscale.h>
}

#define KEYFRAME_INTERVAL_US 1000000   /* 按时间强制 IDR（1 秒），不随帧率变化 */

int64_t Streamer::now_us()
{
    return av_gettime_relative();   // 单调时钟微秒
}

int Streamer::init()
{
    avformat_network_init();

    /* 找编码器：默认 libx264（CPU 软编）；换 ffmpeg-rockchip 后传 "h264_rkmpp" 即硬编 */
    const AVCodec* codec = avcodec_find_encoder_by_name(encoder_.c_str());
    if (!codec) {
        printf("Encoder not found: %s\n", encoder_.c_str());
        return -1;
    }

    /* RTSP 输出上下文（推流模式：ANNOUNCE/RECORD 到 MediaMTX） */
    if (avformat_alloc_output_context2(&oc_, nullptr, "rtsp", url_.c_str()) < 0 || !oc_) {
        printf("Failed to alloc RTSP output: %s\n", url_.c_str());
        return -1;
    }

    /* 编码器上下文：time_base 用微秒，PTS 直接传采集时刻偏移，天然支持变帧率 */
    cc_ = avcodec_alloc_context3(codec);
    if (!cc_) return -1;
    cc_->width = width_;
    cc_->height = height_;
    cc_->time_base = {1, 1000000};
    cc_->framerate = {25, 1};   // 仅码率控制提示，实际节奏由 PTS 决定
    cc_->pix_fmt = AV_PIX_FMT_YUV420P;
    if (codec->pix_fmts) cc_->pix_fmt = codec->pix_fmts[0];   // 跟随编码器首选格式（libx264 首项即 yuv420p）
    if (oc_->oformat->flags & AVFMT_GLOBALHEADER)
        cc_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;   // RTSP 的 SDP 需要 extradata
    if (encoder_ == "libx264") {
        av_opt_set(cc_->priv_data, "preset", "ultrafast", 0);
        av_opt_set(cc_->priv_data, "tune", "zerolatency", 0);
    }
    if (avcodec_open2(cc_, codec, nullptr) < 0) {
        printf("Failed to open encoder: %s\n", encoder_.c_str());
        return -1;
    }

    /* 建流并写头部（此处会连 MediaMTX，连不上直接报错返回） */
    st_ = avformat_new_stream(oc_, nullptr);
    if (!st_) return -1;
    st_->time_base = cc_->time_base;
    if (avcodec_parameters_from_context(st_->codecpar, cc_) < 0) return -1;
    st_->codecpar->codec_tag = 0;
    if (avformat_write_header(oc_, nullptr) < 0) {
        printf("Failed to connect %s (is mediamtx up?)\n", url_.c_str());
        return -1;
    }
    opened_ = true;

    /* 每帧复用的 AVFrame + 输出包 + BGR->编码格式转换器 */
    frame_ = av_frame_alloc();
    pkt_ = av_packet_alloc();
    if (!frame_ || !pkt_) return -1;
    frame_->format = cc_->pix_fmt;
    frame_->width = width_;
    frame_->height = height_;
    if (av_frame_get_buffer(frame_, 0) < 0) return -1;
    sws_ = sws_getContext(width_, height_, AV_PIX_FMT_BGR24,
                          width_, height_, cc_->pix_fmt,
                          SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!sws_) return -1;
    return 0;
}

bool Streamer::push(const cv::Mat& bgr, int64_t pts_us)
{
    if (!cc_ || bgr.empty() || bgr.cols != width_ || bgr.rows != height_ || bgr.type() != CV_8UC3) return false;
    if (last_pts_us_ < 0) first_pts_us_ = pts_us;

    /* PTS = 采集时刻相对首帧的偏移；推理耗时只增加延迟，不影响播放速率 */
    int64_t pts = pts_us - first_pts_us_;
    if (pts <= last_pts_us_) pts = last_pts_us_ + 1;   // 同一微秒打点时保单调
    last_pts_us_ = pts;

    if (av_frame_make_writable(frame_) < 0) return false;
    const uint8_t* src[4] = {bgr.data, nullptr, nullptr, nullptr};
    int src_stride[4] = {(int)bgr.step, 0, 0, 0};
    sws_scale(sws_, src, src_stride, 0, height_, frame_->data, frame_->linesize);

    frame_->pts = pts;
    /* 按时间强制 IDR：帧率怎么变，关键帧间隔都固定 1 秒（等价旧命令的 -g 25 @25fps） */
    if (pts - last_key_us_ >= KEYFRAME_INTERVAL_US) {
        frame_->pict_type = AV_PICTURE_TYPE_I;
        last_key_us_ = pts;
    } else {
        frame_->pict_type = AV_PICTURE_TYPE_NONE;
    }
    return encode_write(frame_) == 0;
}

/* frame=nullptr 表示冲刷编码器 */
int Streamer::encode_write(AVFrame* frame)
{
    int ret = avcodec_send_frame(cc_, frame);
    if (ret < 0) return ret;
    while ((ret = avcodec_receive_packet(cc_, pkt_)) == 0) {
        av_packet_rescale_ts(pkt_, cc_->time_base, st_->time_base);
        pkt_->stream_index = st_->index;
        int wret = av_write_frame(oc_, pkt_);   // 单流直播无需交织队列，直接写出
        av_packet_unref(pkt_);
        if (wret < 0) {
            static bool warned = false;
            if (!warned) { printf("RTSP write failed: %d\n", wret); warned = true; }
            return wret;
        }
    }
    return (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) ? 0 : ret;
}

void Streamer::close()
{
    if (oc_ && opened_) {
        if (cc_) encode_write(nullptr);   // 冲刷剩余包
        av_write_trailer(oc_);
    }
    if (oc_) {
        if (!(oc_->oformat->flags & AVFMT_NOFILE) && oc_->pb) avio_closep(&oc_->pb);
        avformat_free_context(oc_);
        oc_ = nullptr;
        st_ = nullptr;
    }
    if (cc_) { avcodec_free_context(&cc_); }
    if (frame_) { av_frame_free(&frame_); }
    if (pkt_) { av_packet_free(&pkt_); }
    if (sws_) { sws_freeContext(sws_); sws_ = nullptr; }
}

Streamer::~Streamer()
{
    close();
}
