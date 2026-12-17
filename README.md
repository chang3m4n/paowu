# 基于事件相机与 YOLOv8 的高空抛物检测

高空抛物事件严重威胁城市居民生命财产安全，是社区治理和公共安全领域的重大难题。传统基于RGB视频的检测方法在高速运动、低光照、小目标等极端场景下存在检测断续、精度不足等局限。针对此问题，本项目提出并实现了一套基于事件相机与 YOLOv8 的高空抛物检测与预警系统，以 DAVIS **事件相机**为核心传感器，利用其高时间分辨率、高动态范围及低功耗特性，捕捉高速坠落物的运动信息。

项目使用 **YOLOv8l** 进行单类别 `object` 检测，以 RGB 模型作为对照，并结合 DeepSORT 展示运动轨迹。事件 VOC 数据按来源存放在 `data/annotations/event_real/` 与 `event_simulated/`，RGB VOC 数据在 `rgb_real/` 与 `rgb_simulated/`。转换、合并与划分步骤见 [数据工具说明](tools/README.md)。



## 技术流程

```mermaid
flowchart LR
    A[Unity / Blender 场景] --> B[RGB 模拟视频]
    B --> C[v2e 事件模拟]
    D[DAVIS 实拍 AEDAT4] --> E[事件帧与 APS 提取]
    C --> F[标注与 YOLO 数据准备]
    E --> F
    F --> G[YOLOv8l 检测]
    G --> H[DeepSORT 跟踪与可视化]
    B --> I[RGB 对照实验]
```



## 项目结构

| 目录 | 内容 |
| --- | --- |
| [train.py](train.py) | YOLOv8 训练、评估、跟踪启动入口，按 event/rgb 自动选择数据配置 |
| [tools/](tools/) | 统一数据预处理脚本与 DAVIS 事件预处理工具 |
| [data/](data/) | 数据说明与迁移清单；完整数据保存在本地子目录 |
| [runs/](runs/) | 实验结果 |
| [third_party/](third_party/) | 固定提交的 YOLOv8/DeepSORT 子模块，以及本地使用的 v2e 源码 |



## 快速开始

```bash
git clone https://github.com/chang3m4n/paowu.git
cd paowu
conda create -n paowu python=3.10
conda activate paowu
python -m pip install -e ./third_party/yolov8
python -m pip install -r requirements.txt
python tools/preprocess.py --help
python train.py --help
```

1. 准备四个 VOC 来源目录：event_real、event_simulated、rgb_real、rgb_simulated，各含 JPEGImages/ 与 Annotations/。
2. 将所需 `yolov8l.pt` 放入 `weights/`。历史训练的 `best.pt` 位于本地各实验组的 `train/weights/`。
3. 使用统一预处理脚本生成两组最终 YOLO 数据，之后分别训练：

```bash
python tools/preprocess.py --single-class
python train.py --dataset event epochs=100 batch=16 imgsz=640 optimizer=SGD cos_lr=False
python train.py --dataset rgb epochs=100 batch=16 imgsz=640 optimizer=SGD cos_lr=False
python train.py val --dataset event --split test --model experiments/event/runs/run_01/train/weights/best.pt
```

预处理流程见 [工具说明](tools/README.md)。



## 实验结果

| 实验记录 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: |
| 事件数据组 | 0.68086 | 0.60259 | 0.64130 | 0.25815 |
| RGB 对照组 | 0.69552 | 0.57110 | 0.58469 | 0.19968 |





