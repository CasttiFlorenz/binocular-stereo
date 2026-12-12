# 双目视觉实验

在项目目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## 实验流程

顶部按流程切换页面，底部可用「上一步／下一步」。导入、单目标定和双目标定各自成功后才开放下一页。在采集页保存一对照片，或获得有效实时深度并停止采集后，即可打开点云页。重新导入或标定会使依赖旧结果的步骤重新锁定。

1. 导入左右目录。同名图片组成图对，默认读取仓库内 `assets/left` 和 `assets/right` 的 23 对棋盘格样本。用「上一对／下一对」浏览，左右画面上方会显示各自的文件名。
2. 填棋盘内角点长边 9、短边 6，实测格长暂填 22.2 mm，分别标定两侧。
3. 固定内参进行联合标定。检查基线和校正图中的水平参考线。
4. 在「拍照与实时深度」打开同步 USB 模组。上排显示左右原图，下排显示左右深度。可独立关闭某一路深度显示。保存的全分辨率图对写入 `captures/` 下的编号文件夹。
5. 在「深度与点云」点击「输出三维点云」。程序使用最近拍摄的左右图对，或最后一帧实时深度，并自动将彩色 PLY 和深度数据写入 `reconstructions/`。在视图里拖拽和缩放即可检查结果。

实时模式在校正后降为每眼 960×540，并转换重投影矩阵以保留毫米尺度。单帧重建使用原尺寸。PLY 坐标以米保存，实时导出的图像及深度为半分辨率，calibration.npz 内的标定参数针对原尺寸。

课程依据为第 17 章课件及 chapter-17-stereo 中的 stereoCalib.cpp、stereo.cpp 和 stereo3D.cpp。流程为单目标定、固定内参联合标定、立体校正、SGBM、Q 矩阵重投影。

## 代码目录

- `app.py` 负责启动程序。
- `stereo/ui/window.py` 管理窗口、共享状态和通用控件。`stereo/ui/pages/` 按导入、单目标定、双目标定、深度点云、连续深度拆分。
- `stereo/ui/workers.py` 负责后台任务和连续取流。
- `stereo/images.py` 负责图像读取和按编号配对。
- `stereo/calibration.py` 负责角点、内外参和立体校正。
- `stereo/reconstruction.py` 负责视差、深度、点云和文件导出。`stereo/core.py` 统一提供算法入口。
