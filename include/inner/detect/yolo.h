#ifndef __YOLO_H__
#define __YOLO_H__

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "rknn_api.h"

struct Detection {
    float x;
    float y;
    float w;
    float h;
    int class_id;
    float score;
};

class Yolo {
public:
    Yolo(const std::string& model_path, float confidence_threshold = 0.25, float nms_threshold = 0.45)
    : model_path_(model_path), confidence_threshold_(confidence_threshold), nms_threshold_(nms_threshold) {}
    ~Yolo();

    Yolo(const Yolo&) = delete; //禁止Yolo b = a; 或 Yolo b(a);
    Yolo& operator=(const Yolo&) = delete; //禁止 b = a;

    int init();
    int infer(const cv::Mat& image, std::vector<Detection>& detections);

private:
    /* 成员函数 */
    void letterbox_params(const cv::Mat& bgr, float& scale, int& pad_h, int& pad_w, int& new_w, int& new_h);
    void preprocess_cpu(const cv::Mat& bgr, cv::Mat& out, int new_w, int new_h, int pad_w, int pad_h);   // RGA 不可用时的兜底
    int preprocess_rga(const cv::Mat& bgr, int new_w, int new_h, int pad_w, int pad_h);         // 硬件直写输入内存
    void write_input_mem(const cv::Mat& rgb);   // CPU 兜底结果拷入零拷贝输入内存
    int postprocess(const std::vector<rknn_output>& outputs, float scale, int pad_h, int pad_w, std::vector<Detection>& results);
    void nms(std::vector<Detection>& dets);

    /* 成员变量 */
    std::string model_path_;
    float confidence_threshold_;
    float nms_threshold_;
    rknn_context ctx_ = 0;   // 推理句柄
    int input_w_ = 0;
    int input_h_ = 0;
    int n_output_ = 0;
    std::vector<rknn_tensor_attr> output_tensor_attrs_;
    rknn_tensor_attr input_attr_ = {};      // 输入张量属性（w_stride/size_with_stride 用）
    rknn_tensor_mem* input_mem_ = nullptr;  // 零拷贝输入缓冲，RGA 直写
    bool use_rga_ = false;                  // RGA 预处理可用标志（失败后固定走 CPU）
    int lb_new_w_ = -1, lb_new_h_ = -1;     // 当前 letterbox 参数（变化时重填灰边）
    int lb_pad_w_ = -1, lb_pad_h_ = -1;
};

#endif // __YOLO_H__