# 基于事件相机与 YOLOv8 的高空抛物检测

利用 DAVIS 事件相机与 RGB 视频模拟事件数据，研究高速运动物体的检测与跟踪。项目使用 **YOLOv8l** 进行单类别 `object` 检测，以 RGB 模型作为对照，并结合 DeepSORT 展示运动轨迹。

本仓库整理了正式实验代码入口、数据来源、实验配置、结果图表和项目报告。原 YOLOv3 实现与博主示例已移除；自建数据的 **VOC 标注格式仍然保留**。同用途的分批数据已合并，按图像与标注共同去重，训练/测试用途保持分离。

正式对照实验只有 **两组**：纯 RGB 数据实验，以及由 v2e 仿真事件与实拍事件共同组成的事件数据实验。事件 VOC 数据按来源存放在 `data/annotations/event_real/` 与 `event_simulated/`，RGB VOC 数据在 `rgb_real/` 与 `rgb_simulated/`。这些是实拍、仿真来源分组，不是最终训练/测试划分；当前尚未生成最终 YOLO 数据集。转换、合并与划分步骤见 [数据工具说明](tools/README.md)。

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

v2e 用于 **RGB 视频 → 模拟事件流**；实拍 AEDAT4 由独立预处理脚本读取。二者不是同一个转换步骤。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [train.py](train.py) | YOLOv8 训练、评估、跟踪启动入口，按 event/rgb 自动选择数据配置 |
| [tools/](tools/) | 统一数据预处理脚本与 DAVIS 事件预处理工具 |
| [data/](data/) | 数据说明与迁移清单；完整数据保存在本地子目录 |
| [experiments/](experiments/) | event/ 事件实验与 rgb/ 对照实验；事件实验下保留两份历史运行记录 |
| [local/reports/](local/reports/) | 结题报告、项目计划书、发明申请书与 v2e 实验步骤 |
| [third_party/](third_party/) | 固定提交的 YOLOv8/DeepSORT 子模块，以及本地使用的 v2e 源码 |
| local/assets/、weights/ | 本地素材、教学视频与预训练权重，不上传普通 Git |

## 快速开始

```bash
git clone --recurse-submodules https://github.com/chang3m4n/paowu.git
cd paowu
conda create -n paowu python=3.10
conda activate paowu
python -m pip install -e ./third_party/yolov8
python -m pip install -r requirements.txt
python tools/preprocess.py --help
python train.py --help
```

已克隆的仓库运行 `git submodule update --init --recursive` 补齐源码。本项目使用早期 Hydra 风格 YOLOv8 接口，不能直接用当前 PyPI 版 `ultralytics` 替代。

1. 准备四个 VOC 来源目录：event_real、event_simulated、rgb_real、rgb_simulated，各含 JPEGImages/ 与 Annotations/。
2. 将所需 `yolov8l.pt` 放入 `weights/`。历史训练的 `best.pt` 位于本地各实验组的 `train/weights/`。
3. 使用统一预处理脚本生成两组最终 YOLO 数据，之后分别训练：

```bash
python tools/preprocess.py --single-class
python train.py --dataset event epochs=100 batch=16 imgsz=640 optimizer=SGD cos_lr=False
python train.py --dataset rgb epochs=10 batch=16 imgsz=640 optimizer=SGD cos_lr=False
python train.py val --dataset event --split test --model experiments/event/runs/run_01/train/weights/best.pt
```

预处理读取 data/annotations/，将实拍和仿真分别合并到 event、rgb，输出 data/yolo/{event,rgb}/{train,val,test}/images 和 labels，生成 data.yaml 与测试用 test.yaml。默认 8:1:1、种子 0；相同图片不跨集合，原 VOC 数据不变。--single-class 明确统一原类别名为 object，不带此选项遇到其他类别会报错。参数与按视频分组的限制见 [工具说明](tools/README.md)。本次只编写脚本，未生成正式数据集或重跑训练。

## 已保存的实验结果

以下是原始 `results.csv` **最后一轮的验证指标**，不是独立测试集结果，也不保证对应 `best.pt`。

事件实验原来分存在两个结果文件夹，现归档为同一事件实验下的 `runs/run_01`、`runs/run_02`。两份记录均保留，不代表两组独立实验；哪份权重对应最终报告模型尚未确认。

| 实验记录 | 轮数 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [事件实验：历史记录 01](experiments/event/runs/run_01/train/results.csv) | 100 | 0.60422 | 0.55432 | 0.59774 | 0.25404 |
| [事件实验：历史记录 02](experiments/event/runs/run_02/train/results.csv) | 100 | 0.68086 | 0.60259 | 0.64130 | 0.25815 |
| [RGB 对照](experiments/rgb/train/results.csv) | 10 | 0.69552 | 0.57110 | 0.58469 | 0.19968 |

![事件实验历史记录 01 的 PR 曲线](experiments/event/runs/run_01/train/PR_curve.png)

报告观察到事件模型在高速运动序列中检测更连续，但两组模型训练轮数、数据条件不同，尚不能据此给出严格控制变量的性能优势结论。报告中的“mAP50-95 提升约 33.7%”采用了与 CSV 不同的 RGB 数值，本仓库以原始记录为准。

## 数据与报告

- [数据目录与获取方式](data/README.md)：真实事件、RGB 实拍、模拟视频和标注的来源与存放位置。
- [预处理说明](tools/README.md)：输入输出、类别统一、划分与训练命令；执行后 data/yolo/summary.json 记录各集合数量。
- [结题报告](local/reports/结题报告.docx)、[项目计划书](local/reports/挑战杯项目计划书.docx)、[发明申请书](local/reports/发明申请书.docx)、[v2e 实验步骤](local/reports/V2e%20视频转%20DVS%20事件流的实验步骤.docx)。

大体量图像、视频、压缩包和模型权重保存在本地，默认不推送到普通 Git。历史已提交的数据仍可能存在于 Git 历史中，本次没有重写历史。

## 代码来源

正式代码来源为结题报告附录的 [qcc-615/YOLOv8](https://github.com/qcc-615/YOLOv8)，本仓库固定到提交 `77746f4e99fdb22fe4c8863508faddf7b8199d79`。这是整理时核实的代码快照，原实验未记录精确提交号，不能声称该提交可逐位复现历史结果。

事件模拟使用 [SensorsINI/v2e](https://github.com/SensorsINI/v2e)。第三方代码保留各自来源和许可证声明。
