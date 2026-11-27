# 多目标检测技术实现方案

> 版本:v0.1(2026-11-08)
> 范围:**多目标检测 + 目标 ID 不变** —— 一帧图像内的多目标定位与分类(YOLO + RKNN),并为每个目标维护**跨帧不变的 track_id**。
> 关系:本模块向单目标跟踪模块提供**带 ID 的目标框**;单目标跟踪负责锁定单一目标跟随(不跟丢、不换目标、抗遮挡/抗相似目标干扰),见 docs/single_object_tracking.md。两模块解耦,接口见 §4。

---

## 1. 目标与边界

**做**:

- 输入一帧 BGR 图像,输出 N 个目标:`{x, y, w, h, class_id, score, track_id}`(左上角 + 宽高,原图坐标系);
- **目标 ID 不变**:同一物理目标跨帧保持同一 track_id(IDSW 趋 0),遮挡/漏检后回接原 ID,不因帧间中断而换 ID;
- 帧率自适应:推理速率随算力/模型变化,全链路(含推流 PTS)自动跟随,不写死帧率;
- 产品级:可配置、可观测、可恢复、可换模型。

**不做**:

- 单目标持续跟随(锁定一个目标的「不跟丢、不换目标」体验与状态机)—— 归单目标跟踪方案;
- 目标行为分析、告警 —— 上层业务。

---

## 2. 现状与差距

现有 `src/yolo.cpp` / `include/inner/yolo.h` 已实现完整检测链路(已验证),作为基线:

| 环节 | 现状 | 差距 |
|---|---|---|
| 模型加载 | `fread` 全量 + `rknn_init`(src/yolo.cpp:12) | 可用;缺模型版本/输入输出摘要打印 |
| 预处理 | `cv::resize + copyMakeBorder + cvtColor` 三次 CPU 拷贝(src/yolo.cpp:106) | 720p 约 8~12ms,CPU 浪费;RGA 闲置 |
| 输入设置 | `rknn_inputs_set`(驱动内拷贝)(src/yolo.cpp:77) | 可零拷贝(`rknn_create_mem` + `rknn_set_io_mem`,头文件已具备) |
| 推理 | 同步 `rknn_run`(src/yolo.cpp:83) | 未绑 NPU 核;推理与后处理未流水重叠 |
| 输出 | `want_float=1` 全量 float(src/yolo.cpp:91) | 带宽与耗时偏大;可 int8 直出自反量化 |
| 后处理 | 自研 DFL 解码 + 类内贪心 NMS(src/yolo.cpp:126/186) | 可用;NMS O(n²) 在目标多时可优化 |
| 接口 | `Yolo` 类直接被 main 调用 | 缺 `IDetector` 抽象,换模型要改 main |
| 跨帧 ID | 无 —— 每帧独立输出检测框,无帧间关联 | **目标 ID 不能保持不变**:同一目标帧间无 ID/ID 跳变;缺帧间关联与 ID 生命周期管理(§3.7) |
| 参数 | 阈值构造函数默认值,路径宏硬编码(src/main.cpp:10) | 缺配置文件 |

---

## 3. 技术方案

### 3.1 模型

- 主力模型:YOLOv8n(det),输入 640×640,INT8 量化(现有 `model/yolov8.rknn` 即此路线,输出为 3 尺度 × (DFL 64ch + cls 80ch + 辅助 1ch),自研 DFL 解码保留不动);
- 换模型原则:**解码逻辑隔离在 `YoloRknn::postprocess` 内**,接口层只认 `Detection` 列表;换 YOLOv5/v11/自定义头只改解码器,不动框架;
- 精度基线:固化一个评测集(产品场景图片 200~500 张 + 标注),换模型/量化参数时回归对比,防止精度回退。

### 3.2 接口设计

```cpp
struct Detection {          // 单帧检测结果（不含 ID）
    float x, y, w, h;       // 左上角 + 宽高，原图坐标（现约定不变）
    int   class_id;
    float score;
};

struct TrackDetection : public Detection {   // 关联后输出（ID 稳定）
    int track_id;           // 跨帧不变的目标 ID
    int state;              // NEW / CONFIRMED / LOST
};

struct DetectorConfig {
    std::string model_path;
    float conf_threshold = 0.25f;
    float nms_threshold  = 0.45f;
    int   npu_core = 0;     // 0=ALL/AUTO, 1/2/4=指定核
};

class IDetector {
public:
    virtual ~IDetector() = default;
    virtual int init(const DetectorConfig& cfg) = 0;
    virtual int infer(const cv::Mat& bgr, std::vector<Detection>& dets) = 0;
    virtual int input_size() const = 0;   // 模型输入边长，供跟踪模块算尺度先验
};
```

`YoloRknn : public IDetector` 由现 `Yolo` 平移改名而来,DFL 解码/NMS 代码原样保留。

**两层结构**:`IDetector`(单帧检测,无 ID)+ `IAssociator`(帧间关联与 ID 管理,§3.7)—— 目标 ID 稳定由关联层负责,检测层保持纯单帧,换模型不影响 ID 逻辑。

### 3.3 预处理:RGA 硬件加速(重点优化)

现状三次 CPU 内存操作改为 RGA 硬件一次完成(硬件已链 `librga.so`,`include/import/im2d.hpp` 就位):

```
① rknn_create_mem 申请输入张量物理内存，memset 114（letterbox 灰边）
② improcess(src BGR → 目标子区域 RGB):
   - resize(等比缩放 new_w×new_h)
   - cvtcolor BGR→RGB
   一次硬件调用完成（im2d 的 improcess 支持缩放+色彩转换合并）
③ 用 wrapbuffer 指到输入内存 (pad_h, pad_w) 偏移处放置结果
④ rknn_set_io_mem 绑定为输入 —— 零拷贝，CPU 不碰像素
```

- 收益:预处理 8~12ms → 1~2ms;整帧 CPU 拷贝清零;
- 兜底:保留现 `cv::resize` 路径作为参考实现(`#if` 或配置项 `preproc: rga|cpu`),RGA 异常(对齐限制、奇数尺寸)时回退;
- 注意:RGA 对 16 倍宽对齐有要求,720p/640 输入均满足;新分辨率上板先验证。

### 3.4 推理:NPU 核绑定 + 流水重叠

1. **核绑定**:`rknn_set_core_mask(ctx, RKNN_NPU_CORE_AUTO)`(或按配置指定核)。多路检测时按核拆分,单路用 AUTO;
2. **流水重叠**(P2):第 N 帧推理与第 N−1 帧后处理并行 —— 双输入缓冲(`rknn_create_mem` ×2)轮换,推理线程 `rknn_run` 时,后处理线程吃上一帧输出;
3. **同步推理为默认路径**:流水重叠只在单帧耗时 > 33ms 时启用(实测决定),避免过早复杂化。

### 3.5 后处理优化

| 项 | 现状 | 优化 | 优先级 |
|---|---|---|---|
| 输出反量化 | `want_float=1` 驱动转 float | `want_float=0` int8 直出,按 `rknn_tensor_attr.scale/zp` 自反量化(仅 DFL 加权需要 float,范围小) | P1 |
| DFL 解码 | 逐格 softmax(保留) | 向量化(NEON)仅当实测占比 > 30% | P2 |
| NMS | 类内贪心 O(n²) | 换 `cv::dnn::NMSBoxes`(SIMD);输出按 score 预排序 | P1 |
| 早剪枝 | conf 门限已提前裁剪(src/yolo.cpp:149) | 保持 | — |

### 3.6 流水线与帧率自适应

```
[capture 线程] --Frame(带 pts_us)--> [detect 线程] --dets--> [track 线程] --...--> [推流]
   采集即打点                              有界队列深度 2，满丢最旧
```

- 检测级队列:深度 2、**丢最旧**策略 —— 实时流保最新帧,检测慢只掉检测帧率,不积压延迟;
- 与现有 `Streamer` 的 VFR 时间戳机制天然配合:检测 15fps、跟踪 30fps 时,推流帧率 = 跟踪/渲染帧率,时间戳真实;
- 指标输出:`fps_detect / latency_p50/p95(采集→检测完成) / queue_drops / n_dets`。

### 3.7 帧间关联与 ID 管理(目标 ID 不变的核心)

「目标 ID 不变」= 同一物理目标跨帧携带同一 track_id,量化指标 IDSW(身份切换次数)趋 0。
检测层只出单帧框,ID 稳定由关联层维护:

**关联流程**(逐帧):

1. **运动预测**:每条轨迹 Kalman 常速度模型 `[cx, cy, w, h, vx, vy, vw, vh]` 预测当前位置;
2. **代价矩阵**:预测框 × 当前检测框,代价 = w₁·(1−IoU) + w₂·马氏距离 + w₃·外观特征值距离,仅同类别可关联;
3. **匹配**:匈牙利/贪心分配(代价 < 阈值),双向唯一;
4. **ID 生命周期**:
   - 匹配成功 → 沿用原 track_id,轨迹状态 CONFIRMED;
   - 未匹配检测 → 新轨迹(NEW),连续 K 帧(2~3)命中才 CONFIRMED 对外可见(防噪声 ID);
   - 未匹配轨迹 → LOST,保留 N 帧(≈1s)期间 Kalman 外推,等待回接原 ID;
   - LOST 超时 → REMOVED,ID 回收。

**ID 稳定机制**(降 IDSW 的关键):

| 场景 | 对策 |
|---|---|
| 遮挡后重现 | LOST 轨迹保留窗口 + 回接门控(外观特征值优先),回接原 ID 而非开新 ID |
| 相似目标交叉 | 双门控:马氏距离(运动)+ 外观特征值距离;交叉期只信运动先验,拒绝邻近相似目标 |
| 检测闪烁/漏检 | Kalman 外推占位,漏检帧 ID 不断 |
| 外观漂移 | 外观特征逐帧 EMA 更新,锚定特征(首次确认帧)兜底比对 |

**外观特征值**:每条轨迹提取 HSV 直方图(如 32×32 bin,归一化)作轻量身份特征,距离度量 Bhattacharyya;免训练、开销小(≤0.1ms/目标),与单目标跟踪的像素块特征值匹配同源(见 single_object_tracking.md §4)。

```cpp
class IAssociator {
public:
    virtual void update(const std::vector<Detection>& dets,
                        std::vector<TrackDetection>& out) = 0;   // 每帧调用一次
};
```

---

## 4. 与跟踪模块的接口约定

- 检测每完成一帧,输出 `std::vector<TrackDetection>`(**带稳定 track_id**)+ 同帧 `Frame`(含 pts_us 与图像引用);
- 单目标跟踪模块(`ITracker`)消费 dets + frame:初始化目标取指定 track_id 的检测框,重锚定/重捕获按 ID 匹配目标;
- 跟踪模块可反向**请求按需检测**(LOST 重捕获、周期重锚定):`IDetector::infer` 允许跟踪线程调用(独立检测请求),与常规定帧率检测互不影响;
- 线程安全:检测线程与跟踪线程各持有 `IDetector` 调用权;实现上约定 `infer()` 由单一 detect 线程执行,跟踪侧检测请求经该线程队列转交(RKNN context 非多线程安全)。`IAssociator` 与检测同线程执行。

---

## 5. 性能预算(RK3588,yolov8n INT8 640×640,720p 输入)

| 阶段 | 现状(CPU) | 目标(优化后) |
|---|---|---|
| 采集+打点 | ~2ms | ~2ms |
| 预处理 | 8~12ms | **1~2ms**(RGA) |
| NPU 推理 | 25~40ms | 25~40ms(不变) |
| 后处理 | 5~8ms | 2~4ms(int8 直出 + NMSBoxes) |
| 帧间关联(ID 管理) | — | 0.5~1ms(≤50 目标) |
| 单帧合计 | 40~60ms(15~25fps) | **31~49ms(20~30fps)** |

预算是估计值,以板上实测为准;每个优化项合并前后各测一轮,数据记入本文档附录。

---

## 6. 工程化(检测部分)

- **配置**:`model.path / conf / nms / npu_core / preproc(rga|cpu)`,接入统一配置文件(见总纲 docs/development.md §4);
- **日志**:启动打印模型输入输出属性、量化方式、SDK 版本(`rknn_query`),失败路径全部带原因;
- **恢复**:推理连续失败 N 帧 → 销毁重建 RKNN 上下文,再失败退出由守护拉起;相机断开 → 指数退避重开(总纲 §4.3);
- **指标**:
  - 检测质量:mAP/召回(评测集 200~500 张标注图);
  - **ID 稳定**:IDSW(身份切换次数,目标趋 0)、IDF1(≥ 90%)、MOTA;评测视频含遮挡/交叉/漏检场景;
- **测试**:
  - 单测:DFL 解码正确性(构造张量→比对黄金框)、NMS 边界(同类/异类/重叠)、关联匹配(合成轨迹→ID 保持)、ID 生命周期迟滞;
  - 回归:评测集 mAP/召回 + IDSW/IDF1 对比基线,回退不合入;
  - 长稳:24h 连续推理,内存/FD 稳定。

---

## 7. 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| D1 | `IDetector` 抽象 + `YoloRknn` 平移 + 配置接入 | 行为等价现 demo,评测集基线入库 |
| D2 | RGA 预处理 + 零拷贝输入 + NMSBoxes | 预处理 ≤2ms,精度不回退 |
| D3 | int8 直出 + 核绑定 + 指标/恢复 | 单帧合计达标,24h 长稳通过 |
| D4 | `IAssociator` 帧间关联 + ID 生命周期 + 稳定机制 | 评测视频 IDSW→0,IDF1 ≥ 90%,MOTA 不回退 |

---

*参数与预算以板上实测修订;接口变更须同步 docs/single_object_tracking.md §2。*
