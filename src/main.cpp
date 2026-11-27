#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include "inner/detect/yolo.h"
#include "inner/stream/streamer.h"
#include "inner/detect/coco_classes.h"

#define MODEL_PATH "../model/yolov8.rknn"   /* 相对 bin/ 运行目录 */
#define RTSP_URL   "rtsp://127.0.0.1:8554/live"

static volatile sig_atomic_t g_stop = 0;
static void on_stop(int) { g_stop = 1; }

int main()
{
    setenv("OPENCV_LOG_LEVEL", "ERROR", 0);   /* 压掉 GStreamer 后端的无害 WARN */
    /* 自己拉一个 MediaMTX 当 RTSP 服务器；绑不上 8554（已在跑）它会自行退出，不打架 */
    if (fork() == 0) {
        execlp("mediamtx", "mediamtx", "../mediamtx.yml", (char*)NULL);
        perror("mediamtx");
        _exit(127);
    }
    /* shortcut: 靠模型加载耗时兜住 mediamtx 监听竞态, 若改成秒开需等 8554 就绪再推流 */
    /* 创建 yolo 对象并初始化 */
    Yolo yolo(MODEL_PATH);
    if (yolo.init() != 0) {
        return -1;
    }
    /* 打开 USB 相机 */
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        printf("Failed to open camera 0\n");
        return -1;
    }
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);     // 驱动缓冲压到 1 帧，尽量取最新
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    int w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    /* 进程内 H.264 编码 + RTSP 推流给本机 MediaMTX。
       PTS 按采集时刻打点，帧率随推理速率自适应（VFR）；
       VLC 拉 rtsp://<板子IP>:8554/live；换 ffmpeg-rockchip 后把 libx264 换成 h264_rkmpp 即硬编 */
    Streamer streamer(RTSP_URL, w, h);
    if (streamer.init() != 0) {
        return -1;
    }
    signal(SIGINT, on_stop);
    signal(SIGPIPE, SIG_IGN);    // MediaMTX 挂掉后写套接字得 EPIPE，不要 SIGPIPE 打死进程

    cv::Mat frame;
    std::vector<Detection> detections;
    int frames = 0, dropped = 0;
    double t0 = (double)cv::getTickCount();
    while (!g_stop && cap.read(frame)) {
        int64_t pts_us = Streamer::now_us();   // 采集完立刻打点，推理耗时只加延迟不改播放速率
        /* 推理 */
        if (yolo.infer(frame, detections) != 0) break;
        /* 画框 */
        for (const auto& d : detections) {
            cv::Rect box((int)d.x, (int)d.y, (int)d.w, (int)d.h);
            cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 2);
            char label[64];
            snprintf(label, sizeof(label), "%s %.2f", coco_cls_name(d.class_id), d.score);
            cv::putText(frame, label, {box.x, box.y - 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }
        /* 推流 */
        if (!streamer.push(frame, pts_us)) ++dropped;
        if (++frames % 30 == 0) {
            double fps = 30.0 * cv::getTickFrequency() / ((double)cv::getTickCount() - t0);
            printf("FPS: %.1f, detections: %d, dropped: %d\n", fps, (int)detections.size(), dropped);
            t0 = (double)cv::getTickCount();
        }
    }
    streamer.close();
    return 0;
}
