"""将双目视差转换为深度、彩色预览和三维点云。"""

import cv2 as cv
import numpy as np

from .fast_stereo import SCALE, get_engine


def matcher(search, *, minimum=0):
    return cv.StereoSGBM_create(minDisparity=minimum, numDisparities=search, blockSize=5,
        P1=200, P2=800, uniquenessRatio=10, disp12MaxDiff=1,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)


def match_edges(engine, first, second):
    # SGBM skips a full search-width band even for small disparities.
    # Extend only that border, then validate correspondences in real pixels.
    count = engine.getNumDisparities()
    left = count if engine.getMinDisparity() >= 0 else 0
    padded = [cv.copyMakeBorder(im, 0, 0, left, count-left, cv.BORDER_REPLICATE)
              for im in (first, second)]
    return engine.compute(*padded)[:, left:left+first.shape[1]].astype(np.float32) / 16


class OpenCVStereo:
    """CPU SGBM with bidirectional consistency checking."""

    def __init__(self, search):
        self.forward = matcher(search)
        self.reverse = matcher(search, minimum=1-search)
        self.last_info = {"backend": "OpenCV SGBM", "num_disparities": search,
                          "consistency_px": 1.5}

    def compute(self, left, right, q, minimum):
        a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (left, right)]
        disparity = match_edges(self.forward, a, b)
        reverse = match_edges(self.reverse, b, a)
        rows, cols = np.nonzero((disparity > 0) & (disparity <= np.arange(a.shape[1])))
        d = disparity[rows, cols]
        back = reverse[rows, np.rint(cols - d).astype(np.int32)]
        keep = (back >= self.reverse.getMinDisparity()) & (back < 0) & (np.abs(d + back) <= 1.5)
        checked = np.full_like(disparity, -1)
        checked[rows[keep], cols[keep]] = d[keep]
        return checked


def depth_model(model, size):
    """按缩放后的像素中心同步变换 Q、相机内参与投影矩阵。"""
    original = tuple(int(v) for v in model["size"])
    size = tuple(int(v) for v in size)
    sx, sy = size[0] / original[0], size[1] / original[1]
    transform = np.diag([1 / sx, 1 / sy, 1 / sx, 1.0])
    transform[0, 3] = (1 / sx - 1) / 2
    transform[1, 3] = (1 / sy - 1) / 2
    projection = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    result = {k: v for k, v in model.items() if k != "maps"}
    result.update(q=model["q"] @ transform, size=size, source_size=original)
    for name in ("p_left", "p_right", "k_left", "k_right"):
        if name in model:
            result[name] = projection @ model[name]
    return result


def prepare_depth(rectified, model, scale=SCALE):
    """完整缩放左右图像，不进行空间分条或拼接。"""
    original = tuple(int(v) for v in model["size"])
    if any(image.shape[1::-1] != original for image in rectified):
        raise ValueError("请使用原标定尺寸的校正图。")
    if not 0 < scale <= 1:
        raise ValueError("深度缩放比例必须在 (0, 1] 内。")
    size = tuple(max(1, round(v * scale)) for v in original)
    images = [cv.resize(image, size, interpolation=cv.INTER_AREA) for image in rectified]
    return images, depth_model(model, size)


def reconstruct(rectified, model, minimum, maximum, *, engine=None, right_preview=False):
    left, right = rectified
    if not 0 < minimum < maximum:
        raise ValueError("深度范围必须满足 0 < 最近距离 < 最远距离。")
    if left.shape != right.shape or left.shape[1::-1] != tuple(model["size"]):
        raise ValueError("处理图尺寸必须与处理分辨率的标定参数一致。")
    disparity = (engine or get_engine()).compute(left, right, model["q"], minimum)
    xyz = cv.reprojectImageTo3D(disparity, model["q"])
    z = xyz[..., 2]
    valid = (
        (disparity <= np.arange(left.shape[1]))
        & (disparity > 0)
        & np.isfinite(xyz).all(axis=2)
        & (z >= minimum)
        & (z <= maximum)
    )
    right_color = None
    if right_preview:
        # 将左目深度投影至校正后的右目；冲突时保留最近深度，遮挡区域留空。
        right_z = np.full(z.shape, np.inf, dtype=np.float32)
        rows, cols = np.nonzero(valid)
        corresponding = np.rint(cols - disparity[rows, cols]).astype(np.int32)
        np.minimum.at(right_z, (rows, corresponding), z[rows, cols])
        right_color = color_depth(right_z, np.isfinite(right_z), minimum, maximum)
    depth = np.where(valid, z, np.nan).astype(np.float32)
    preview = color_depth(z, valid, minimum, maximum)
    result = disparity, depth, xyz, valid, preview
    return (result, right_color) if right_preview else result


def color_depth(z, valid, minimum, maximum):
    # 使用逆深度增强近处对比度，左右目共用相同的显示范围。
    inv = np.divide(1.0, z, out=np.zeros_like(z, dtype=np.float32), where=valid)
    scale = np.clip((inv - 1 / maximum) * 255 / (1 / minimum - 1 / maximum), 0, 255)
    preview = cv.applyColorMap(scale.astype(np.uint8), cv.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def export(folder, rectified, result):
    folder.mkdir(parents=True, exist_ok=False)
    disparity, depth, xyz, valid, preview = result
    left, right = rectified
    np.save(folder / "depth_mm.npy", depth)
    np.save(folder / "disparity_px.npy", disparity)
    points = xyz[valid] / 1000
    colors = left[valid, ::-1]
    cloud = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    cloud["xyz"], cloud["rgb"] = points, colors
    with (folder / "cloud_m.ply").open("wb") as file:
        file.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
                "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                "property uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
        )
        cloud.tofile(file)
    for name, image in (("left", left), ("right", right), ("depth", preview)):
        cv.imencode(".png", image)[1].tofile(folder / f"{name}.png")
