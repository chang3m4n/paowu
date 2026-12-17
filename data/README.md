# 数据说明

正式实验分两组：**RGB 实拍数据实验**与**仿真＋实拍事件数据实验**。数据来自 DAVIS 实拍、Unity/Blender 场景录制及 RGB实拍视频。场景录制的仿真视频经过v2e转换得到事件帧，DAVIS实拍视频通过tools/aedat4_process.py脚本处理为事件帧后使用v2e渲染，使用VOTT分别进行标注，导出格式为Pascal VOC，使用tools/preprocess.py脚本进行格式转换和数据预处理，保存至data/yolo目录并生成data.yaml。



### **V2e 视频转 DVS 事件流的实验步骤**

**1. 环境配置与依赖安装**

（1）**创建虚拟环境**
 使用 Conda 创建独立的 Python 环境，并激活环境：

conda create -n v2e python=3.10 

conda activate v2e  

（2）**安装 v2e 及依赖包**
 克隆 v2e 代码仓库，进入v2e所在目录：

git clone https://github.com/SensorsINI/v2e 

cd v2e 

 

**2. 预处理与文件准备**

（1）**下载 SuperSloMo 模型**
 从 Google Drive 下载预训练模型SuperSloMo39.ckpt（链接：https://drive.google.com/file/d/1ETID_4xqLpRBrRo1aOT7Yphs3QqWR_fx/view），保存至项目根目录的input文件夹。

（2）**准备输入视频**
 将待转换的 RGB 视频复制至input文件夹。视频格式需为mp4、mov等

 

**3. 转换参数配置与执行**

（1）**核心参数说明**
 转换过程通过命令行参数控制，关键参数如下：

- -i：输入视频路径（如input/1.mp4）；
- --timestamp_resolution：DVS 事件时间戳精度（单位：秒），设为0.003表示 3 毫秒；
- --dvs_exposure：事件积累模式，采用duration 0.005表示每 5 毫秒生成一帧事件；
- --output_folder：输出文件夹路径（如output）；
- --pos_thres/--neg_thres：正负事件触发阈值（对数强度变化），均设为0.15；
- --sigma_thres：阈值的像素间高斯分布标准差，设为0.03；
- --cutoff_hz：光感受器低通滤波截止频率，设为 15 Hz；
- --dvs_aedat2：输出 AEDAT2.0 格式事件文件（如tennis.aedat）；
- --output_width/--output_height：输出事件流分辨率，设为 346×260（对应 DAVIS346 相机）；
- --overwrite：覆盖已有输出文件。

（2）**执行转换命令**
 在终端中进入 v2e 根目录，运行如下命令启动转换：

python v2e.py -i input/1.mp4 --overwrite --timestamp_resolution=0.003 --auto_timestamp_resolution=False --dvs_exposure duration 0.00 --output_folder=output --pos_thres=0.15 --neg_thres=0.15 --sigma_thres=0.03 --dvs_aedat2 tennis.aedat --output_width=346 --output_height=260 --cutoff_hz=15 



**4. 输出文件说明**

转换完成后，output文件夹将生成以下关键文件：

- tennis.aedat：AEDAT2.0 格式事件流文件，可用于 jAER 等工具分析；
- dvs-video.avi：可视化事件积累的视频；
- v2e-args.txt：记录本次转换的所有参数配置，用于实验复现；
- video_slomo.avi：经 SuperSloMo 插值后的慢动作视频，用于验证时间精度提升效果。

 

（步骤参考自 v2e 官方文档及开源仓库：https://github.com/SensorsINI/v2e）

 
