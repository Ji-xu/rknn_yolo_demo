#include <cmath>
#include <cstring>
#include "im2d.h"
#include "inner/detect/yolo.h"

Yolo::~Yolo() {
    if (input_mem_) {
        rknn_destroy_mem(ctx_, input_mem_);
        input_mem_ = nullptr;
    }
    if (ctx_) {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
}

/* 加载模型并查询输入信息 */
int Yolo::init(){
    //读取模型文件
    FILE* model_file = fopen(model_path_.c_str(), "rb");
    if (!model_file) {
        printf("Failed to open model file: %s\n", model_path_.c_str());
        return -1;
    }
    fseek(model_file, 0, SEEK_END);
    size_t model_size = ftell(model_file);
    fseek(model_file, 0, SEEK_SET);
    std::vector<char> model_data(model_size);
    fread(model_data.data(), 1, model_size, model_file);
    fclose(model_file);
    //初始化RKNN上下文
    int ret = rknn_init(&ctx_, model_data.data(), model_size, 0, nullptr);
    if (ret != RKNN_SUCC) {
        printf("Failed to initialize RKNN context: %d\n", ret);
        return -1;
    }
    /* 查询输入输出数量 */
    rknn_input_output_num input_output_num;
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &input_output_num, sizeof(input_output_num));
    if (ret != RKNN_SUCC) {
        printf("Failed to query input number: %d\n", ret);
        return -1;
    }
    printf("Input number: %d, Output number: %d\n", input_output_num.n_input, input_output_num.n_output);
    /* 查询输入张量属性 */
    input_attr_ = {};
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_));
    if (ret != RKNN_SUCC) {
        printf("Failed to query input tensor attribute: %d\n", ret);
        return -1;
    }
    /* dims = [n, h, w, c]（NHWC） */
    input_h_ = input_attr_.dims[1];
    input_w_ = input_attr_.dims[2];
    /* 查询输出张量属性 */
    n_output_ = input_output_num.n_output;
    output_tensor_attrs_.resize(n_output_);
    for (int i = 0; i < n_output_; ++i) {
        output_tensor_attrs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_tensor_attrs_[i], sizeof(output_tensor_attrs_[i]));
        if (ret != RKNN_SUCC) {
            printf("Failed to query output tensor attribute %d: %d\n", i, ret);
            return -1;
        }
    }

    /* 零拷贝输入：分配输入张量内存并绑定，预处理结果由 RGA 直写，CPU 不再逐帧拷入 */
    uint32_t mem_size = input_attr_.size_with_stride ? input_attr_.size_with_stride : input_attr_.size;
    input_mem_ = rknn_create_mem(ctx_, mem_size);
    if (!input_mem_) {
        printf("Failed to create input mem\n");
        return -1;
    }
    /* pass_through=0：缓冲内容按 type/fmt 由驱动转换进模型（与原 inputs_set 语义一致）；
       h_stride 声明我方缓冲行数为 input_h_（紧凑排列） */
    input_attr_.pass_through = 0;
    input_attr_.type = RKNN_TENSOR_UINT8;
    input_attr_.fmt = RKNN_TENSOR_NHWC;
    input_attr_.h_stride = input_h_;
    ret = rknn_set_io_mem(ctx_, input_mem_, &input_attr_);
    if (ret != RKNN_SUCC) {
        printf("Failed to set io mem: %d\n", ret);
        return -1;
    }
    use_rga_ = true;
    printf("Input zero-copy ready: %dx%d, w_stride=%u, size_with_stride=%u\n",
           input_w_, input_h_, input_attr_.w_stride, input_attr_.size_with_stride);
    return 0;
}


int Yolo::infer(const cv::Mat& image, std::vector<Detection>& detections){
    detections.clear();
    /* Letterbox 参数（供预处理与后处理坐标还原共用） */
    float scale;
    int pad_h, pad_w, new_w, new_h;
    letterbox_params(image, scale, pad_h, pad_w, new_w, new_h);
    /* 预处理：RGA 一次硬件调用完成缩放 + BGR→RGB + letterbox 放置，直写输入内存。
       RGA 异常（格式不支持等）则永久降级 CPU 路径 */
    if (use_rga_ && preprocess_rga(image, new_w, new_h, pad_w, pad_h) != 0) {
        printf("RGA preprocess failed, fallback to CPU\n");
        use_rga_ = false;
    }
    if (!use_rga_) {
        cv::Mat preprocess_image;
        preprocess_cpu(image, preprocess_image, new_w, new_h, pad_w, pad_h);
        write_input_mem(preprocess_image);
    }
    /* 执行推理（输入已通过 set_io_mem 绑定，无需 inputs_set） */
    int ret = rknn_run(ctx_, nullptr);
    if (ret != RKNN_SUCC) {
        printf("Failed to run inference: %d\n", ret);
        return -1;
    }
    /* 后处理 */
    std::vector<rknn_output> outputs(n_output_);
    for (int i = 0; i < n_output_; ++i) {
        outputs[i].want_float = 1;   // 拿反量化后的 float，postprocess 直接用
    }
    ret = rknn_outputs_get(ctx_, n_output_, outputs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        printf("Failed to get outputs: %d\n", ret);
        return -1;
    }
    ret = postprocess(outputs, scale, pad_h, pad_w, detections);
    /* 释放输出 */
    rknn_outputs_release(ctx_, n_output_, outputs.data());

    return ret;
}


/* Letterbox：等比缩放尺寸与居中 padding，公式与旧版一致（后处理还原坐标依赖） */
void Yolo::letterbox_params(const cv::Mat& bgr, float& scale, int& pad_h, int& pad_w, int& new_w, int& new_h){
    scale = std::min(input_w_ / (float)bgr.cols, input_h_ / (float)bgr.rows);
    new_w = cvRound(bgr.cols * scale);
    new_h = cvRound(bgr.rows * scale);
    pad_w = (input_w_ - new_w) / 2;
    pad_h = (input_h_ - new_h) / 2;
}


/* CPU 兜底：resize + 灰边(114) + BGR→RGB（即原 preprocess 路径） */
void Yolo::preprocess_cpu(const cv::Mat& bgr, cv::Mat& out, int new_w, int new_h, int pad_w, int pad_h){
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h));
    cv::copyMakeBorder(resized, out,
                       pad_h, input_h_ - new_h - pad_h,
                       pad_w, input_w_ - new_w - pad_w,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    cv::cvtColor(out, out, cv::COLOR_BGR2RGB);
}


/* RGA 预处理：improcess 一次完成 缩放 + BGR→RGB + 放置到输入内存 (pad_w, pad_h) 处，
   灰边区域由初始化时的 memset(114) 保留；letterbox 参数变化时重填灰边。
   源是普通堆内存（wrapbuffer_virtualaddr），目标是 dma-buf（wrapbuffer_fd）。 */
int Yolo::preprocess_rga(const cv::Mat& bgr, int new_w, int new_h, int pad_w, int pad_h){
    if (new_w != lb_new_w_ || new_h != lb_new_h_ || pad_w != lb_pad_w_ || pad_h != lb_pad_h_) {
        memset(input_mem_->virt_addr, 114, input_mem_->size);   // RGB(114,114,114)：三通道同值，memset 即可
        rknn_mem_sync(ctx_, input_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
        lb_new_w_ = new_w; lb_new_h_ = new_h; lb_pad_w_ = pad_w; lb_pad_h_ = pad_h;
    }
    int wstride = input_attr_.w_stride ? (int)input_attr_.w_stride : input_w_;
    rga_buffer_t src = wrapbuffer_virtualaddr((void*)bgr.data, bgr.cols, bgr.rows, RK_FORMAT_BGR_888,
                                              (int)(bgr.step / 3), bgr.rows);
    rga_buffer_t dst = wrapbuffer_fd(input_mem_->fd, input_w_, input_h_, RK_FORMAT_RGB_888,
                                     wstride, input_h_);
    rga_buffer_t pat;
    memset(&pat, 0, sizeof(pat));
    im_rect srect = {0, 0, bgr.cols, bgr.rows};
    im_rect drect = {pad_w, pad_h, new_w, new_h};
    im_rect prect = {0, 0, 0, 0};
    IM_STATUS st = improcess(src, dst, pat, srect, drect, prect, IM_SYNC);
    if (st != IM_STATUS_SUCCESS) {
        printf("improcess failed: %d\n", (int)st);
        return -1;
    }
    return 0;
}


/* CPU 兜底结果写入零拷贝输入内存（w_stride 有填充时逐行拷） */
void Yolo::write_input_mem(const cv::Mat& rgb){
    int wstride = input_attr_.w_stride ? (int)input_attr_.w_stride : input_w_;
    uint8_t* dst = (uint8_t*)input_mem_->virt_addr;
    size_t row_bytes = (size_t)input_w_ * 3;
    if (wstride == input_w_ && rgb.isContinuous()) {
        memcpy(dst, rgb.data, row_bytes * input_h_);
    } else {
        for (int y = 0; y < input_h_; ++y)
            memcpy(dst + (size_t)y * wstride * 3, rgb.data + (size_t)y * row_bytes, row_bytes);
    }
    rknn_mem_sync(ctx_, input_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
}


int Yolo::postprocess(const std::vector<rknn_output>& outputs, float scale, int pad_h, int pad_w, std::vector<Detection>& results){
    /* 该模型检测头没拼成 [1,84,8400]，输出是 3 尺度 × (DFL 框 64ch, 类别 80ch, 辅助 1ch)
       自己做 DFL 解码：4 组×bins 加权求和得 (l,t,r,b)（单位 grid），锚点是格心 (x+0.5, y+0.5) */
    for (int o = 0; o + 2 < n_output_; o += 3) {
        const rknn_tensor_attr& battr = output_tensor_attrs_[o];
        const rknn_tensor_attr& cattr = output_tensor_attrs_[o + 1];   // o+2 辅助输出，用不上
        int bc = battr.dims[1], cc = cattr.dims[1];   // 输出 dims = [n, c, h, w]，buf 是 CHW
        int g = battr.dims[2];                       // 格子边长 80/40/20
        int bins = bc / 4, stride = input_w_ / g;
        const float* box = (const float*)outputs[o].buf;
        const float* cls = (const float*)outputs[o + 1].buf;
        auto b_at = [&](int c, int y, int x) { return box[(c * g + y) * g + x]; };
        auto c_at = [&](int c, int y, int x) { return cls[(c * g + y) * g + x]; };

        for (int y = 0; y < g; ++y) {
            for (int x = 0; x < g; ++x) {
                /* 类别概率（模型里已过 sigmoid），取最大 */
                int best = 0;
                float best_score = c_at(0, y, x);
                for (int c = 1; c < cc; ++c) {
                    float v = c_at(c, y, x);
                    if (v > best_score) { best_score = v; best = c; }
                }
                if (best_score < confidence_threshold_) continue;
                /* DFL：每组 bins 个 logits，softmax 后按 0..bins-1 加权求和 */
                float dist[4];
                for (int k = 0; k < 4; ++k) {
                    float m = b_at(k * bins, y, x), sum = 0.f, acc = 0.f;
                    for (int b = 1; b < bins; ++b) m = std::max(m, b_at(k * bins + b, y, x));
                    for (int b = 0; b < bins; ++b) {
                        float e = std::exp(b_at(k * bins + b, y, x) - m);
                        sum += e;
                        acc += e * b;
                    }
                    dist[k] = acc / sum;
                }
                /* (l,t,r,b) → 输入图 xyxy → 去 letterbox 映射回原图；x,y 存左上角（与 iou 约定一致） */
                float cx = (x + 0.5f + (dist[2] - dist[0]) / 2) * stride;
                float cy = (y + 0.5f + (dist[3] - dist[1]) / 2) * stride;
                float w = (dist[0] + dist[2]) * stride / scale, h = (dist[1] + dist[3]) * stride / scale;
                results.push_back({
                    (cx - pad_w) / scale - w / 2,
                    (cy - pad_h) / scale - h / 2,
                    w, h, best, best_score
                });
            }
        }
    }
    nms(results);
    return 0;
}


/* IoU：约定 x,y 为左上角，须与 postprocess 解码一致 */
static float iou(const Detection& a, const Detection& b) {
    cv::Rect2f ra(a.x, a.y, a.w, a.h), rb(b.x, b.y, b.w, b.h);
    cv::Rect2f inter = ra & rb;
    return inter.area() / (ra.area() + rb.area() - inter.area());
}

void Yolo::nms(std::vector<Detection>& dets){
    /* 按 score 降序，逐个保留：与已保留的同类框 IoU 超阈值的丢弃 */
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });
    std::vector<Detection> keep;
    for (const auto& det : dets) {
        bool dup = false;
        for (const auto& k : keep)
            if (k.class_id == det.class_id && iou(k, det) > nms_threshold_) { dup = true; break; }
        if (!dup) keep.push_back(det);
    }
    dets = std::move(keep);
}
