# 统一数据预处理

`preprocess.py` 一次完成 VOC→YOLO、同模态实拍/仿真合并、训练/验证/测试划分和 YAML 配置生成。

## 输入

项目实际目录名是 `data/annotations/`，其中四个来源各包含 JPEGImages/ 和 Annotations/：

```text
data/annotations/
├── event_real/
├── event_simulated/
├── rgb_real/
└── rgb_simulated/
```

如需使用 `data/annotation/` 这个名称，可通过 `--input data/annotation` 指定。

## 执行

在项目根目录运行：

```powershell
python tools/preprocess.py --single-class
```

默认划分比例 **8:1:1**、随机种子 **0**。`--single-class` 将类别名统一为类别 0 `object`；

其他输入、比例示例：

```powershell
python tools/preprocess.py --input data/annotations --output data/yolo --ratios 0.7 0.2 0.1 --seed 42 --single-class
```

## 输出

```text
data/yolo/
├── event/               # event_real + event_simulated
│   ├── train/images/    # 各 split 同级有 labels/，存放同名 TXT
│   ├── val/images/
│   ├── test/images/
│   ├── data.yaml        # 训练/验证配置
│   └── test.yaml        # 旧版评估器使用的独立测试配置
├── rgb/                 # rgb_real + rgb_simulated，结构同上
└── summary.json         # 参数、原类别数量与实际划分数量
```



## 训练

准备预训练权重 `weights/yolov8l.pt`（或使用 --model 指定实际路径），然后运行：

```powershell
python train.py --dataset event epochs=100
python train.py --dataset rgb epochs=10
```

train.py 默认训练事件数据，读取 data/yolo/event/data.yaml；--dataset rgb 切换到 data/yolo/rgb/data.yaml，--data 可覆盖路径。额外 Hydra 参数使用 key=value。

```powershell
python train.py val --dataset event --split test --model experiments/event/runs/run_01/train/weights/best.pt
python train.py --dataset rgb --dry-run
```
