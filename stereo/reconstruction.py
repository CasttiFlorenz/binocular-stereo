"""Compute disparity, metric depth and color point clouds."""

import cv2 as cv
import numpy as np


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


def reconstruct(rectified, model, engine, minimum, maximum, *, reverse_engine=None, right_preview=False):
    left, right = rectified
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in rectified]
    disparity = match_edges(engine, *gray)
    xyz = cv.reprojectImageTo3D(disparity, model["q"])
    z = xyz[..., 2]
    valid = (disparity <= np.arange(left.shape[1])) & (disparity > 0) & np.isfinite(xyz).all(axis=2) & (z >= minimum) & (z <= maximum)
    right_color = None
    if reverse_engine is not None:
        reverse = match_edges(reverse_engine, gray[1], gray[0])
        rows, cols = np.nonzero(valid)
        corresponding = np.rint(cols - disparity[rows, cols]).astype(np.int32)
        in_bounds = (corresponding >= 0) & (corresponding < reverse.shape[1])
        reverse_disparity = reverse[rows, corresponding.clip(0, reverse.shape[1] - 1)]
        valid[rows, cols] = (
            in_bounds & (reverse_disparity >= reverse_engine.getMinDisparity())
            & (reverse_disparity < 0) & (np.abs(disparity[rows, cols] + reverse_disparity) <= 1.5)
        )
        if right_preview:
            right_disp = -reverse
            right_valid = (reverse >= reverse_engine.getMinDisparity()) & (right_disp > 0)
            rows_r, cols_r = np.nonzero(right_valid)
            left_cols = np.rint(cols_r + right_disp[rows_r, cols_r]).astype(np.int32)
            in_bounds = (left_cols >= 0) & (left_cols < disparity.shape[1])
            left_disp = disparity[rows_r, left_cols.clip(0, disparity.shape[1] - 1)]
            right_valid[rows_r, cols_r] = in_bounds & (
                np.abs(left_disp - right_disp[rows_r, cols_r]) <= 1.5
            )
            # Stereo rectification shares the Z axis. Q's depth depends on
            # disparity, so the right view uses the magnitude of its disparity.
            q = model["q"]
            with np.errstate(divide="ignore", invalid="ignore"):
                right_z = (q[2, 2] * right_disp + q[2, 3]) / (q[3, 2] * right_disp + q[3, 3])
            right_valid &= np.isfinite(right_z) & (right_z >= minimum) & (right_z <= maximum)
            right_color = color_depth(right_z, right_valid, minimum, maximum)
    depth = np.where(valid, z, np.nan).astype(np.float32)
    preview = color_depth(z, valid, minimum, maximum)
    result = disparity, depth, xyz, valid, preview
    return (result, right_color) if right_preview else result


def color_depth(z, valid, minimum, maximum):
    # Inverse range gives nearby objects more contrast, with identical limits for both eyes.
    inv = np.divide(1.0, z, out=np.zeros_like(z, dtype=np.float32), where=valid)
    scale = np.clip((inv - 1/maximum) * 255 / (1/minimum - 1/maximum), 0, 255)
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
        file.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
            "property uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
        cloud.tofile(file)
    for name, image in (("left", left), ("right", right), ("depth", preview)):
        cv.imencode(".png", image)[1].tofile(folder / f"{name}.png")
