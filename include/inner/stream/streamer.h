#ifndef __STREAMER_H__
#define __STREAMER_H__

#include <cstdint>
#include <string>
#include <opencv2/opencv.hpp>

/* 前置声明，头文件不引入 ffmpeg 头 */
struct AVFormatContext;
struct AVCodecContext;
struct AVStream;
struct AVFrame;
struct AVPacket;
struct SwsContext;

/* 进程内 H.264 编码 + RTSP 推流。
   PTS 由调用方按采集时刻传入（微秒，单调时钟），帧率随推理速度自适应，
   不再像 ffmpeg 管道那样按固定 -r 凭空生成时间戳。 */
class Streamer {
public:
    Streamer(const std::string& url, int width, int height, const std::string& encoder = "libx264")
    : url_(url), encoder_(encoder), width_(width), height_(height) {}
    ~Streamer();

    Streamer(const Streamer&) = delete; //禁止Streamer b = a; 或 Streamer b(a);
    Streamer& operator=(const Streamer&) = delete; //禁止 b = a;

    int init();
    bool push(const cv::Mat& bgr, int64_t pts_us);   // pts_us 用 Streamer::now_us() 在采集后立刻打点
    void close();

    static int64_t now_us();   // 单调时钟微秒（不受系统时间调整影响）

private:
    /* 成员函数 */
    int encode_write(AVFrame* frame);   // frame=nullptr 表示冲刷编码器

    /* 成员变量 */
    std::string url_;
    std::string encoder_;
    int width_;
    int height_;
    AVFormatContext* oc_ = nullptr;
    AVCodecContext* cc_ = nullptr;
    AVStream* st_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVPacket* pkt_ = nullptr;
    SwsContext* sws_ = nullptr;
    int64_t first_pts_us_ = 0;
    int64_t last_pts_us_ = -1;      // 已送出的最大 PTS（相对首帧），<0 表示还没发过帧
    int64_t last_key_us_ = -1000000; // 上次强制 IDR 的 PTS，保证首帧就是关键帧
    bool opened_ = false;           // write_header 成功后才允许 flush/trailer
};

#endif // __STREAMER_H__
