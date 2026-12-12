# 双目视觉实验

在项目目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## 实验流程

1. 导入左右目录。同名图片组成图对，默认读取仓库内 `assets/left` 和 `assets/right` 的 23 对棋盘格样本。用「上一对／下一对」浏览，左右画面上方会显示各自的文件名。
2. 填棋盘内角点长边 9、短边 6，实测格长暂填 22.2 mm，分别标定两侧。
3. 固定内参进行联合标定。检查基线和校正图中的水平参考线。
4. 在「拍照与实时深度」关闭占用相机的应用，再打开摄像头。程序按 USB 标识寻找同步模组，拍照无需先标定。输入为与 OBS 标定截图一致的 3840×1080 左右拼接帧。「拍照并保存左右图」将当前同一帧拆为全分辨率 PNG，存入编号递增的目录。勾选实时计算深度后显示深度图和实际输出帧率，停止后可导出最后一帧。也可选择原始拼接录像验证流程。
5. 在「深度与点云」用同尺寸的左右场景图生成单帧深度和点云，旋转预览并导出 PLY、毫米深度和标定参数。

如果 OBS 已经能稳定预览，可以在 OBS 的「工具 → WebSocket 服务器设置」启用本机服务，再点「拍照与实时深度 → 从 OBS 拍照」。首次填写 OBS 的来源名称、端口和密码。程序请求的是该来源的原尺寸 PNG，并从同一帧拆分保存左右照片。取景留在 OBS，此按钮用于拍照。

实时模式在校正后降为每眼 960×540，并转换重投影矩阵以保留毫米尺度。单帧重建使用原尺寸。PLY 坐标以米保存，实时导出的图像及深度为半分辨率，calibration.npz 内的标定参数针对原尺寸。

课程依据为第 17 章课件及 chapter-17-stereo 中的 stereoCalib.cpp、stereo.cpp 和 stereo3D.cpp。流程为单目标定、固定内参联合标定、立体校正、SGBM、Q 矩阵重投影。

## 代码目录

- `app.py` 负责启动程序。
- `stereo/ui/window.py` 管理窗口、共享状态和通用控件。`stereo/ui/pages/` 按导入、单目标定、双目标定、深度点云、连续深度拆分。
- `stereo/ui/workers.py` 负责后台任务和连续取流。
- `stereo/images.py` 负责图像读取和按编号配对。
- `stereo/calibration.py` 负责角点、内外参和立体校正。
- `stereo/reconstruction.py` 负责视差、深度、点云和文件导出。`stereo/core.py` 统一提供算法入口。
