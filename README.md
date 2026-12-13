# 双目视觉标定与三维重建

基于 OpenCV、Fast-FoundationStereo、PySide6 和 Open3D 的桌面应用，支持双目标定、连续深度预览、单帧点云和多视角物体重建。

程序支持 Fast-FoundationStereo 或传统 OpenCV SGBM 两种方法。SGBM 沿用双向匹配、边缘延拓与左右一致性检查，在本机 CPU 上运行，无需模型，不支持 SSH；两种算法共用原有标定、深度范围、分辨率、单帧导出和完整 Open3D 查看流程。点云重建和选择的算法保持一致，复用最后有效深度时保持该帧原算法及参数。

两种方法均可在第 04 页选择 1/3、1/2、1 深度倍率，设置同时用于实时深度、原始图对点云重建和多视角物体重建；SGBM 不再固定使用原分辨率。

## 环境要求

- 桌面端使用 Windows 10/11，项目基线为 Python 3.10。本机运行深度模型需要支持 CUDA 的 NVIDIA 显卡；SGBM 和远程推理不要求本机具备 CUDA 显卡。
- 输出左右拼接图像的 USB 双目相机；相机每眼采集尺寸须与标定图像一致。
- **选择 Fast-FoundationStereo 时，官方源码和权重均为必需依赖**，不随本仓库分发。仅使用 SGBM 时可跳过模型源码及权重准备；使用模型时请遵守上游许可。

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
4. **拍照与实时深度**：选择缩放比例、推理后端和深度范围，再打开摄像头。停止采集后可修改参数。
5. **深度与点云**：输出最后一帧有效深度或已保存原始图对的完整彩色点云，在右侧交互查看，也可单独打开窗口放大。
6. **引导拍摄**：可按 8/16/24 组固定角度拍摄，也可标注目标、开启预检并自动保存连续关键帧；支持录制原始同步双目视频，随后导入并筛选关键帧。完整步骤见[目标预检与视频采集指南](docs/guided-capture.md)。固定角度模式可选择翻面补拍底部，但需保留与原视角共同可见的侧面纹理。
7. **物体重建**。在 04 选择深度算法和范围，回到 07 设置体素大小并点击“配准并重建”。程序按各组保存的标定校正图像，使用 GrabCut 分割物体，通过 SIFT 特征、三维刚体配准、ICP 和位姿图优化融合点云，再用滚球法生成网格。若视角无法对齐，按提示回到 06 补拍。物体变形、镜面反光、低纹理或遮挡都可能导致错位或孔洞。

每次拍摄组保存在 `captures/scans/scan_*` 下，可在 06 继续已有拍摄。重拍会保留旧图对。每次成功重建都会新建 `model_*` 目录，保存米制彩色点云 `cloud_m.ply`、三角网格 `mesh_m.ply` 和各视角到首帧的变换 `poses.json`。

第 06 页可选 8 组（平视）、16 组（平视 + 35°）或 24 组（三层）计划，底部翻面另加 8 组。每组都包含左右两张图片。打开历史拍摄组会根据已有层数自动选择计划，切换计划不会删除照片。计划未拍齐时，第 07 页可勾选“仅使用已拍视角”，至少需要 3 组完整图对；这是软件允许的下限，不保证少量视角能重建完整物体。仅使用当前计划内已有的图对，视角之间仍需足够重叠和可匹配纹理。

相机等硬件需适配 `stereo/ui/native_camera.py` 中的设备选择逻辑。

## 深度与推理设置

| 设置 | 说明 |
| --- | --- |
| 深度缩放比例 | `1/3`、`0.5`、`1`，默认 `1/3`；缩放时同步变换标定参数 |
| 深度范围 | 默认 0.3–3 m；允许设置 0.10–50 m，且下界须小于上界 |
| 模型迭代次数 | Fast-FoundationStereo 固定 8 次；SGBM 不使用此参数 |
| `auto` | 优先采用已验证且配置匹配的 compile，其次匹配的 TensorRT 引擎，否则普通 PyTorch |
| `compile` | 使用 `torch.compile`；首次编译及新进程加载缓存可能较慢 |
| `tensorrt` | 使用与本机 GPU、权重、尺寸及视差范围匹配的已验证引擎 |
| `torch` | 使用普通 PyTorch |

允许设置的深度边界不代表相机在整个范围内可靠测距。近距离导致视差超过图像宽度时，应用会拒绝启动；显存不足时会释放 GPU 推理进程并提示重新选择参数。连续深度的帧率与延迟取决于硬件、分辨率及后端；有效像素比例表示覆盖率，不代表测量准确率。

右目深度预览由左目结果重投影生成，遮挡区域保留空洞。点云导出使用全部有效点。初始视角优先从配套标定恢复；左键旋转、Shift+左键平移、滚轮缩放，F/R 恢复正视角。

### 可选加速

```cmd
python -m pip install -r requirements-acceleration.txt --extra-index-url https://pypi.nvidia.com
```

安装后可在界面显式选择 `compile`；没有验证记录的新环境中，`auto` 会使用普通 PyTorch。在目标机器生成 auto 的验证记录：

```cmd
python scripts\prepare_compile.py --pair "<RECTIFIED_PAIR_DIR>" --calibration "<CALIBRATION_NPZ>"
```

工具分别运行普通与编译模型、对照视差，成功后生成被 Git 忽略的 `.torch_cache/compile_ready.json`。工具源码随仓库分发，缓存不分发。TensorRT 需在目标机器上构建：

```cmd
python scripts\build_acceleration.py --pair "<RECTIFIED_PAIR_DIR>" --calibration "<CALIBRATION_NPZ>"
```

将 `<RECTIFIED_PAIR_DIR>` 替换为包含**已校正** `left.png`、`right.png` 的目录，将 `<CALIBRATION_NPZ>` 替换为与图片尺寸匹配的标定文件。两个工具默认按输入图像的 `1/3` 分辨率、8 次迭代、0.3 m 最近距离准备；若输入已经是所需的 640×360 处理图，使用 `--scale 1`，避免重复缩小。`--near` 设置最近距离（米），必须与实时请求匹配。原尺寸图片与原尺寸标定也可用默认参数处理。

TensorRT 构建工具同样进行输出对照，通过后才启用引擎。其他尺寸和视差范围需要对应引擎。可用 `--optimization-level 0–5` 调整搜索强度，重建已有引擎时添加 `--force`。

## 可选远程 GPU 推理

拍照与实时深度部分可将“推理位置”从默认本机切换到远程服务器，独立选择推理后端。相机、Qt 和点云仍留在本地；服务器只运行 `python -m stereo.server --port 8765`，通过 SSH 隧道连接，无需 PySide6 或 Open3D。

服务器使用 `requirements-server.txt`。详细更新清单、模型路径配置、SSH 命令与操作步骤见 [远程部署指南](docs/remote-inference.md)。远程失败会提示错误，不会自动改用本机 GPU。

拍照与实时深度部分提供分项耗时诊断和实际 GPU/后端显示，用于区分模型、通信与本地处理成本。HTTP 往返包含服务端处理，“传输/协议余量”只是估算；各项存在包含关系，不能全部相加。服务端计时需要两端同步代码并重启服务。

## 文件与结果

- `captures/pair_XXXXXX/`：保存的**原始** `left.png`、`right.png`，可用“从原始左右图重建…”重新处理。
- `reconstructions/cloud_XXXXXXXX/`：点云 `cloud_m.ply`（米）、深度 `depth_mm.npy`（毫米）、视差 `disparity_px.npy`（像素），以及处理后的左右图、深度预览、标定与推理元数据。
- “打开已有点云…”直接读取历史 PLY，无需相机或重新推理；同目录的 `calibration.npz` 用于恢复相机视角。

重建目录中的左右图已经校正和缩放，不能当作原始采集图再次校正。`calibration.npz` 对应处理分辨率，`calibration_original.npz` 对应原始分辨率，两者不可混用。

停止采集后默认复用最后有效深度的独立快照，无需保存图片或重新连接推理服务。随后修改参数不会改变该历史帧的深度范围；深度与点云会注明原范围。主动选择“从原始左右图重建…”时才按当前设置重新处理，重新标定后旧标定的快照不可复用。

## 项目结构

```text
app.py                         桌面入口
stereo/                        标定、推理、重建及界面
stereo/server.py                无界面远程推理服务入口
scripts/build_acceleration.py  TensorRT 引擎构建工具
scripts/prepare_compile.py     编译模型并准备 auto 验证配置
docs/remote-inference.md        Linux 服务与本地 SSH 隧道指南
docs/guided-capture.md          目标标注、预检测与双目视频指南
assets/                        示例标定图像
config.example.json            可选路径配置模板
```

测试、性能实验和开发说明保存在本地 `dev/`，不进入发布仓库。外部依赖、运行输出和编译缓存也不提交。

课程项目参考：[Binocular Stereo](https://cslinzhang.github.io/home/CV/Projects/binocular-stereo.htm)。
