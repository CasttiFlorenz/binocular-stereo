# Linux GPU 服务器部署与本地相机连接

本地 Windows 运行 Qt、相机采集、校正、深度计算与 Open3D；服务器运行 Fast-FoundationStereo，接收无损图像并返回视差。服务器不运行 `app.py`，不需要 PySide6、Open3D 或显示器。

## 1. 更新服务器代码

在服务器已有克隆目录中执行：

```bash
cd "<SERVER_PROJECT_DIR>"
git pull --ff-only
```

`<SERVER_PROJECT_DIR>` 为服务器上包含 `app.py` 的项目根目录。

## 2. 检查推理环境

激活服务器原有的模型环境。已经可正常导入 CUDA PyTorch 的环境不必重建；新环境可按根目录 README 安装兼容的 CUDA PyTorch，再安装无界面依赖：

```bash
python -m pip install -r requirements-server.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

项目基线为 Python 3.10、PyTorch 2.6 / torchvision 0.21。先确认 CUDA 检查成功。服务器使用 `opencv-python-headless`，不需要安装桌面版 requirements.txt；若复用环境已有其他版本 OpenCV，应避免同时混装多个提供 `cv2` 的发行包。

## 3. 准备服务器自己的模型

默认源码位置是 `third_party/Fast-FoundationStereo`，权重位置是其中的 `weights/23-36-37/model_best_bp2_serialize.pth`。如果你已经按 README 配好，无需重新下载。

若目录不同，复制 `config.example.json` 为 `config.local.json`，把占位符替换成**服务器 Linux 路径**。不要把 Windows 的本地配置复制到服务器。源码和权重缺一不可。

可以先检查文件是否存在：

```bash
python -c "from stereo.fast_stereo import model_paths; r,w=model_paths(); print(r); print(w); print((r/'core/foundation_stereo.py').is_file(), w.is_file())"
```

## 4. 启动无界面服务

```bash
CUDA_VISIBLE_DEVICES=0 python -m stereo.server --port 8765
```

先用一张卡。`CUDA_VISIBLE_DEVICES=0` 表示选择第 0 张可见物理卡，可按需要替换。多张卡不会自动合并加速同一帧。

保持该终端运行；也可放在你已有的 tmux 会话中。服务仅监听服务器的 `127.0.0.1`，不需要开放公网推理端口。另开服务器终端检查：

```bash
curl http://127.0.0.1:8765/health
```

返回 `protocol: 1` 和 `status: ready` 表示协议服务已启动；不会提前加载模型，**不代表 GPU 或权重已验证**。首次推理才加载模型，首次 compile 可能耗时数分钟。

## 5. 本地 Windows 建立 SSH 隧道

在本地 CMD 中执行，而非远程 SSH 终端：

```cmd
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 -p <SSH_PORT> <SSH_USER>@<SSH_HOST>
```

将三个占位符替换为实际 SSH 端口、用户名和服务器地址。若你已在本机 SSH 配置中定义了 VS Code 使用的主机别名，可直接用同一别名：

```cmd
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 <SSH_ALIAS>
```

认证成功后没有新输出是正常现象，保持窗口打开。若本地 8765 已占用，可将第一个端口改为 8766：`-L 127.0.0.1:8766:127.0.0.1:8765`，界面地址相应改成 `http://127.0.0.1:8766`。

## 6. 本地 Qt 选择远程推理

在本地项目根目录运行 `python app.py`，进入：

| 设置 | 首次建议 |
| --- | --- |
| 推理位置 | 远程服务器（SSH 隧道） |
| 推理服务地址 | `http://127.0.0.1:8765` |
| 请求超时 | 300 秒，首次编译可调至 600 秒 |
| 推理后端 | 普通 PyTorch，先验证连通与正确性；之后尝试 compile |
| scale | 1/3，确认正常后再尝试 0.5 或 1 |
| 深度范围 | 先使用 0.3–3 m |

拍照与实时深度部分点“测试服务器连接”，完成本地标定后打开相机。指标中的“远程 · 后端名”表示使用服务器结果。相机必须留在本地连接；深度与点云部分沿用相同推理位置，已有有效深度时直接复用，不再请求服务器。

选择“本机”即可恢复原有使用方式，无需 SSH；远程连接失败不会静默切回本机 GPU。

## 加速与错误处理

在服务器生成 compile 的 auto 验证记录，可用正式部署工具：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/prepare_compile.py \
  --pair "<RECTIFIED_PAIR_DIR>" --calibration "<CALIBRATION_NPZ>" --scale 1 --near 0.3
```

以上 `--scale 1` 适用于已经导出的目标处理尺寸（如 640×360）图对及同目录匹配的 calibration.npz；原始尺寸已校正图对则使用 `--scale 0.3333333333333333`。目标有效分辨率、最近距离、权重和机器签名必须与实时请求匹配。完成后重启服务。这个部署工具提交 Git，生成的 `.torch_cache/compile_ready.json` 不提交、不跨机器复制。显式选择 compile 则不依赖此记录。

TensorRT 工具也支持 `--scale`、`--near`，可用相同的已校正处理图对构建匹配配置；它仍须在目标 GPU 上完成构建与输出校验，安装 Python 包本身不代表引擎已可用。

### 分项耗时诊断

拍照与实时深度部分的“分项诊断”显示本地校正/缩放、推理调用、请求打包、HTTP 完整往返、服务端处理、服务端推理调用、模型 GPU 段、模型加载、本地解包、深度/重投影、等待 Qt 提交与本轮预览提交，以及请求/响应数据量。鼠标悬停可查看每项口径。

这些项目有包含关系：后台处理合计约等于本地预处理 + 推理调用 + 本地后处理；HTTP 往返又包含服务端处理。不能把所有项目相加。服务器推理调用包含进程通信、冷启动和模型处理，不是纯 CUDA 内核运行时间。GPU 段使用 CUDA Event 测量模型调用区间，首次编译及 CPU 提交等待仍会影响它。

“传输/协议余量估算”是 HTTP 往返扣除服务器收到完整请求后至响应打包完毕的处理时长，仍包含协议、调度和代理等成本，不等于纯 SSH 网络时间。两端仅比较各自时钟测得的时长，无需同步机器时钟。Qt 预览提交计的是图像转换、设置预览与表格操作，不包含操作系统实际绘屏、曝光或 USB 驱动内部缓冲。

计时应观察稳定运行后的多帧；首帧有加载/编译开销。实际后端和 GPU 名称显示在指标中。选择远程时后端选项发送给服务器，而不是控制本机 GPU。显存错误提示会区分本机或服务器，原始错误保留在状态栏悬停详情。

新增服务端计时需要同步服务器上的 `stereo/server.py`、`stereo/fast_stereo.py` 并重启服务；推荐两端更新整个仓库。旧版服务器缺少的指标显示为 `—`，客户端不会把缺失指标误记为 0 ms。

- 远程的后端选择作用于服务器。没有验证记录的新服务器，auto 会使用普通 PyTorch；显式 compile 可直接尝试。Linux PyTorch 所需 Triton 按上游兼容版本安装，不安装 Windows 的 triton-windows。
- 本地的 Windows compile 缓存和 TensorRT 引擎不能复制给 Linux 3090 使用。TensorRT 必须在服务器按对应 GPU、权重、补边尺寸、视差范围与迭代重新构建；没有匹配引擎时返回明确错误。
- 服务器推理失败会销毁独立 GPU 进程，下次请求重新创建。服务繁忙时返回 HTTP 429，不排队推理。客户端超时或断线不会立即取消服务器已开始的一帧，重连前需等该帧结束。
- 本地仍只保留最新相机帧；每次完成一个请求才发送下一帧，避免发送队列累积。
- 图像以无损数组发送，返回 float32 视差，不使用 JPEG 或网络 pickle。网络传输会增加带宽和延迟；本机显示的处理时间包含网络往返，不是服务器 GPU 单独耗时。
- 当前一帧上传两张处理分辨率图像，下载一张视差；scale 越大，网络开销也越大。更强 GPU 不等于必然达到 15–30 FPS，需在实际网络下测量。

## 服务器改动清单

- [ ] 同步新版仓库，确认存在 `stereo/server.py`。
- [ ] 确认 CUDA PyTorch 正常，安装所缺的无界面依赖。
- [ ] 确认服务器自己的源码和权重路径，不使用 Windows 本地配置。
- [ ] 选择一张空闲 GPU，启动 `python -m stereo.server`。
- [ ] 在服务器通过 `/health` 检查服务。
- [ ] 在本地建立 SSH 隧道，Qt 测试连接并进行首帧推理。
- [ ] 连通后再比较 scale、compile 与 TensorRT 的实际效果和延迟。
