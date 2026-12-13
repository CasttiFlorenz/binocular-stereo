# 双目视觉标定与三维重建

基于 OpenCV、Fast-FoundationStereo、PySide6 和 Open3D 的桌面应用，支持双目标定、连续深度预览和单帧彩色点云重建。

## 环境要求

- Windows 10/11、Python 3.10。Fast-FoundationStereo 需支持 CUDA 的 NVIDIA 显卡。
- 输出左右拼接图像的 USB 双目相机；相机每眼采集尺寸须与标定图像一致。
- **仅使用 Fast-FoundationStereo 时需要其官方源码和权重**，不随本仓库分发。使用时请遵守上游的代码和模型许可。

## 快速开始

以下命令在 Windows CMD 中执行。先进入本项目根目录，再创建环境：

```cmd
conda create -n binocular-stereo python=3.10 -y
conda activate binocular-stereo
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

将官方模型仓库克隆到项目内部的默认位置：

```cmd
git clone https://github.com/NVlabs/Fast-FoundationStereo.git third_party\Fast-FoundationStereo
```

从[官方权重下载说明](https://github.com/NVlabs/Fast-FoundationStereo#readme)获取 `23-36-37` 的完整序列化权重，按以下结构放置：

```text
binocular-stereo/
├── app.py
├── stereo/
└── third_party/
    └── Fast-FoundationStereo/
        ├── core/foundation_stereo.py
        └── weights/23-36-37/model_best_bp2_serialize.pth
```

启动应用：

```cmd
python app.py
```

默认目录结构无需额外配置。若使用其他模型位置，将 `config.example.json` 复制为 `config.local.json`，替换其中的占位符：

| 占位符 | 替换内容 |
| --- | --- |
| `<FAST_FOUNDATION_STEREO_DIR>` | 官方源码仓库目录，须包含 `core/foundation_stereo.py` |
| `<FAST_FOUNDATION_STEREO_WEIGHTS>` | 完整序列化权重 `.pth` 的文件路径 |

JSON 路径请使用 `/` 或转义后的 `\\`；相对路径以本项目根目录为基准。也可设置 `FFS_REPO`、`FFS_WEIGHTS` 环境变量，优先级高于本地配置。`config.local.json`、外部源码和模型文件均被 Git 忽略。

## 使用流程

1. **导入图对**：选择左右图像目录，同名文件组成一对。`assets/left`、`assets/right` 提供示例标定图对。
2. **单目标定**：填写棋盘内角点行列数与实测格长，分别标定左右相机。示例默认 9×6、22.2 mm，使用自己的棋盘时须修改。
3. **双目标定**：联合标定，检查误差指标以及左右同名点是否接近同一水平线。
4. **拍照与实时深度**：选择深度算法、缩放比例和深度范围。Fast-FoundationStereo 可选推理后端，OpenCV SGBM 使用 CPU 和左右一致性检查，再打开摄像头。停止采集后可修改参数。
5. **深度与点云**：默认沿用第 04 步的算法，可单独切换后再输出点云。输出最后一帧有效深度或已保存原始图对的完整彩色点云，在右侧交互查看，也可单独打开窗口放大。

相机自动识别优先使用 USB 标识 `1BCF:0B15`，其次匹配唯一名为 `USB Camera` 的设备。其他硬件需适配 `stereo/ui/native_camera.py` 中的设备选择逻辑。

## 深度与推理设置

| 设置 | 说明 |
| --- | --- |
| 深度缩放比例 | `1/3`、`0.5`、`1`，默认 `1/3`；缩放时同步变换标定参数 |
| 深度范围 | 默认 0.3–3 m；允许设置 0.10–50 m，且下界须小于上界 |
| 迭代次数 | 8 次 |
| `auto` | 优先采用已验证且配置匹配的 compile，其次匹配的 TensorRT 引擎，否则普通 PyTorch |
| `compile` | 使用 `torch.compile`；首次编译及新进程加载缓存可能较慢 |
| `tensorrt` | 使用与本机 GPU、权重、尺寸及视差范围匹配的已验证引擎 |
| `torch` | 使用普通 PyTorch |

允许设置的深度边界不代表相机在整个范围内可靠测距。近距离导致视差超过图像宽度时，应用会拒绝启动；显存不足时会释放 GPU 推理进程并提示重新选择参数。连续深度的帧率与延迟取决于硬件、分辨率及后端；有效像素比例表示覆盖率，不代表测量准确率。

右目深度预览由左目结果重投影生成，遮挡区域保留空洞。点云导出使用全部有效点。主窗口最多预览 12 万个点，左键旋转、右键平移、滚轮缩放。点击“放大查看”通过 Open3D 加载完整点云，初始视角优先从配套标定恢复；左键旋转、Shift+左键平移、滚轮缩放，F/R 恢复正视角。

### 可选加速

```cmd
python -m pip install -r requirements-acceleration.txt --extra-index-url https://pypi.nvidia.com
```

安装后可在界面显式选择 `compile`；没有验证记录的新环境中，`auto` 会使用普通 PyTorch。TensorRT 需在目标机器上构建：

```cmd
python scripts\build_acceleration.py --pair "<RECTIFIED_PAIR_DIR>" --calibration "<CALIBRATION_NPZ>"
```

将 `<RECTIFIED_PAIR_DIR>` 替换为包含**原始标定尺寸、已校正** `left.png`、`right.png` 的目录，将 `<CALIBRATION_NPZ>` 替换为该原尺寸的标定文件。构建工具会进行输出对照，通过后才启用引擎。默认构建 `1/3` 分辨率、8 次迭代、0.3 m 最近距离的配置；其他尺寸和视差范围需要对应引擎。可用 `--optimization-level 0–5` 调整搜索强度，重建已有引擎时添加 `--force`。

## 文件与结果

- `captures/pair_XXXXXX/`：保存的**原始** `left.png`、`right.png`，可用“从原始左右图重建…”重新处理。
- `reconstructions/cloud_XXXXXXXX/`：点云 `cloud_m.ply`（米）、深度 `depth_mm.npy`（毫米）、视差 `disparity_px.npy`（像素），以及处理后的左右图、深度预览、标定与推理元数据。
- “打开已有点云…”直接读取历史 PLY，无需相机或重新推理；同目录的 `calibration.npz` 用于恢复相机视角。

重建目录中的左右图已经校正和缩放，不能当作原始采集图再次校正。`calibration.npz` 对应处理分辨率，`calibration_original.npz` 对应原始分辨率，两者不可混用。

## 项目结构

```text
app.py                         桌面入口
stereo/                        标定、推理、重建及界面
scripts/build_acceleration.py  TensorRT 引擎构建工具
assets/                        示例标定图像
config.example.json            可选路径配置模板
```

测试、性能实验和开发说明保存在本地 `dev/`，不进入发布仓库。外部依赖、运行输出和编译缓存也不提交。

课程项目参考：[Binocular Stereo](https://cslinzhang.github.io/home/CV/Projects/binocular-stereo.htm)。当前支持单帧点云重建，尚未实现多视角完整模型融合。
