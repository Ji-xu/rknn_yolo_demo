# 产品级 YOLO 推理与目标跟踪框架 — 开发总纲

> 版本:v0.2(2026-11-08)
> 本文是总纲与公共部分;技术实现方案按模块拆分为两份独立文档:

| 文档 | 范围 | 关系 |
|---|---|---|
| **docs/multi_object_detection.md** | 多目标检测:一帧内多目标定位与分类(YOLO + RKNN)+ **目标 ID 不变**(跨帧 track_id 稳定) | 向跟踪提供带 ID 的目标框、按需重检测 |
| **docs/single_object_tracking.md** | 单目标跟踪:锁定一个目标跨帧跟随(**不跟丢、不换目标、抗遮挡/抗相似目标干扰**,像素块特征值匹配模式) | 消费检测框初始化/重锚定,逐帧独立运行 |

> 定位说明:**多目标检测负责目标 ID 不变** —— 同一目标跨帧 track_id 稳定(IDSW 趋 0);**单目标跟踪负责锁定一个目标** —— 不跟丢、不换目标、抗遮挡/抗相似目标干扰,跟踪模式支持像素块特征值匹配。

---

## 1. 现状分析(公共结论)

### 1.1 已有资产(保留复用)

| 模块 | 文件 | 状态 |
|---|---|---|
| YOLO 检测 | `src/yolo.cpp`, `include/inner/yolo.h` | 可用,DFL 解码/NMS 保留迁入 `YoloRknn` |
| RTSP 推流 | `src/streamer.cpp`, `include/inner/streamer.h` | 可用,VFR 时间戳自适应(2026-11 完成) |
| 主循环 | `src/main.cpp` | 演示级,需流水线化 |
| 构建/环境 | `CMakeLists.txt`, `mediamtx.yml`, `lib/`(rknnrt/rga) | 可用 |

### 1.2 公共短板(总纲负责)

1. **单线程串行**:采集/推理/画框/推流耦合(`src/main.cpp:84`),帧率、延迟互相牵制;
2. **无配置体系**:模型路径、相机、阈值、推流地址全部硬编码;
3. **无日志/指标**:printf 打 FPS,无分级日志、延迟分位数、质量指标;
4. **故障恢复缺失**:相机拔插、RTSP 写失败、MediaMTX 子进程(`src/main.cpp:20` fork 后无人管)、NPU 异常均无恢复;
5. **无测试/评估工具**:调参靠肉眼,无回放与指标回归;
6. **无部署物**:无 systemd、无版本信息、配置与代码不分离。

模块自身的技术短板(预处理 CPU 拷贝、零拷贝、跟踪缺失等)分别记在两份模块文档 §2。

---

## 2. 系统架构

```
[capture 线程] ──Frame(pts_us)─► [detect 线程] ──dets(带 track_id)─► [track 线程] ─► [render+stream 线程]
   采集打点                  RKNN 推理 + 帧间关联(ID 稳定)  单目标跟随(逐帧)     叠加绘制 → RTSP
                                          ▲                  │
                                          └── 检测请求队列 ◄──┘（重锚定/重捕获）
```

- **帧率解耦**:跟踪逐帧(≈30fps),检测按需/低频,推流帧率 = 渲染帧率;
- **时间戳同源**:`pts_us` 采集打点全程携带,跟踪时钟与推流 PTS 一致(现有 Streamer VFR 机制直接受益);
- **背压**:有界队列深度 2~3,满丢最旧;跟踪线程不丢帧(轨迹连续性要求)。

### 2.1 目录结构(目标态)

```
include/inner/
├── core/      # frame.h detection.h config.h log.h metrics.h
├── detect/    # detector.h(IDetector) yolo_rknn.h
├── track/     # tracker.h(ITracker) block_matcher.h kalman.h
└── stream/    # streamer.h(现 inner/streamer.h 迁入)
src/           # 与 include 对应
config/        # 运行配置(示例见 §4.1)
test/          # 单测
tools/         # replay / eval_track
```

迁移原则:`Yolo`→`YoloRknn`、`Streamer` 只挪位置不改行为,一步一编译。

---

## 3. 需要新增的东西(汇总索引)

| # | 新增项 | 优先级 | 归属 |
|---|---|---|---|
| 1 | `IDetector` 抽象 + `YoloRknn` 迁移 | P0 | 检测 §3.2 |
| 2 | RGA 预处理 + 零拷贝输入(`rknn_create_mem/set_io_mem`) | P1 | 检测 §3.3 |
| 3 | int8 直出 + NMSBoxes + NPU 核绑定 | P1 | 检测 §3.5/3.4 |
| 4 | `IAssociator` 帧间关联 + ID 生命周期(目标 ID 不变) | P0 | 检测 §3.7 |
| 5 | `ITracker` + 像素块特征值匹配 + Kalman + 状态机 | P0 | 跟踪 §3/4/5 |
| 6 | 单目标稳定机制(不跟丢/不换目标/抗遮挡/抗相似目标) | P0 | 跟踪 §6 |
| 7 | 多线程流水线 + 背压丢帧 | P0 | 总纲 §2 |
| 8 | 配置文件 + 分级日志 + 指标 | P1 | 总纲 §4 |
| 9 | 故障恢复(相机/RTSP/MediaMTX/NPU) | P1 | 总纲 §4.3 |
| 10 | 回放/评估工具 + 单测 + 24h 压测 | P2 | 各文档 §10/§6 + 总纲 §5 |
| 11 | 部署(systemd、版本管理) | P2 | 总纲 §4.4 |

---

## 4. 公共工程化

### 4.1 配置(单一 YAML)

```yaml
camera:  { device: 0, width: 1280, height: 720, fourcc: MJPG }
model:   { path: ../model/yolov8.rknn, conf: 0.25, nms: 0.45, npu_core: 0, preproc: rga }
tracker: { mode: HYBRID, ... }        # 详见 single_object_tracking.md §9
stream:  { url: rtsp://127.0.0.1:8554/live, encoder: libx264 }
log:     { level: info, metrics_interval_s: 5 }
```

### 4.2 日志与指标

- 分级日志(ERROR/WARN/INFO/DEBUG),替换 printf;
- 定时指标:`fps_capture/fps_infer/fps_track, latency_p50/p95, queue_drops, track_quality, cpu/mem`。

### 4.3 故障恢复

| 故障 | 目标行为 |
|---|---|
| 相机断开 | 指数退避重开;期间跟踪按 Kalman 续帧,恢复后重锚定 |
| RTSP 写失败 | Streamer 状态机重建编码器+连接,退避重试 |
| MediaMTX 挂掉 | 改由 systemd 管理(§4.4),不再进程内 fork |
| NPU/推理异常 | 连续失败 N 帧重建 RKNN 上下文,再失败退出由守护拉起 |

### 4.4 部署

- systemd unit(自动重启、journald 日志);MediaMTX 独立 unit;
- 二进制 + model + config 三件套打包,git describe 版本号编入二进制。

---

## 5. 测试与验收(总览)

- **单测**:Kalman、特征值匹配位移恢复、状态机迟滞、DFL 解码、NMS 边界、帧间关联匹配;
- **回放回归**:`tools/replay` + `tools/eval_track`,指标回退不合入;
- **压测**:24h soak(内存/FD/推流存活),上线前必过;
- 各模块具体指标与测试集:检测与 ID 稳定见 multi_object_detection.md §5/§6(IDSW/IDF1/MOTA),单目标跟踪见 single_object_tracking.md §10。

---

## 6. 路线图(合并视图)

| 里程碑 | 内容 | 依赖 |
|---|---|---|
| **M1 骨架** | core 类型/配置/日志;`IDetector`+`YoloRknn` 迁移;流水线跑通(行为等价现 demo) | — |
| **M2 检测优化** | RGA 预处理、零拷贝、int8 直出、核绑定、指标/恢复(D2+D3) | M1 |
| **M3 ID 稳定** | `IAssociator` 帧间关联 + ID 生命周期,目标 ID 不变(D4) | M1 |
| **M4 跟踪核心** | BlockMatcher 特征值匹配 + Kalman + 状态机,FEATURE_MATCH 模式可用(T1) | M1 |
| **M5 跟踪完整** | 门控/交叉拒绝/遮挡/重捕获/重锚定,HYBRID 达标(T2+T3) | M4, 检测按需接口(M1) |
| **M6 产品化** | 压测、部署、文档收尾、试点 | M2, M3, M5 |

检测优化(M2)、ID 稳定(M3)与跟踪核心(M4)可并行;像素块特征值匹配不依赖检测性能,是「推理提速前先保跟踪帧率」的路径。

---

## 7. 风险与待定(总纲级)

| 风险 | 对策 |
|---|---|
| 多目标关联目标数增大(>50)代价矩阵开销 | 分层关联 + 轨迹数上限;必要时外观特征降维 |
| x264 软编挤占 CPU | 尽早 ffmpeg-rockchip + h264_rkmpp(Streamer 只换构造参数) |
| 新依赖上板成本(yaml-cpp 等) | 配置解析先极简实现,接口不变后续替换 |
| RGA 对齐限制/新分辨率适配 | 保留 CPU 预处理兜底路径(检测 §3.3) |

**待定**:LOST/weak 等帧数参数按秒配置内部换算;小目标(<32px)是否禁用块匹配;多类别目标(人/车)规则差异。
