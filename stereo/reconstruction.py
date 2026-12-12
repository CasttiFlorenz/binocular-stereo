"""Compute disparity, metric depth and color point clouds."""

import cv2 as cv
import numpy as np


def matcher(search, *, minimum=0):
    return cv.StereoSGBM_create(minDisparity=minimum, numDisparities=search, blockSize=5,
        P1=200, P2=800, uniquenessRatio=10, disp12MaxDiff=1,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)


def reconstruct(rectified, model, engine, minimum, maximum, *, reverse_engine=None):
    left, right = rectified
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in rectified]
    disparity = engine.compute(*gray).astype(np.float32) / 16
    xyz = cv.reprojectImageTo3D(disparity, model["q"])
    z = xyz[..., 2]
    valid = (disparity > 0) & np.isfinite(xyz).all(axis=2) & (z >= minimum) & (z <= maximum)
    if reverse_engine is not None:
        reverse = reverse_engine.compute(gray[1], gray[0]).astype(np.float32) / 16
        rows, cols = np.nonzero(valid)
        corresponding = np.rint(cols - disparity[rows, cols]).astype(np.int32)
        in_bounds = (corresponding >= 0) & (corresponding < reverse.shape[1])
        reverse_disparity = reverse[rows, corresponding.clip(0, reverse.shape[1] - 1)]
        valid[rows, cols] = (
            in_bounds & (reverse_disparity >= reverse_engine.getMinDisparity())
            & (reverse_disparity < 0) & (np.abs(disparity[rows, cols] + reverse_disparity) <= 1.5)
        )
    depth = np.where(valid, z, np.nan).astype(np.float32)
    scale = np.where(valid, np.clip((z-minimum)*255/(maximum-minimum), 0, 255), 0)
    preview = cv.applyColorMap(scale.astype(np.uint8), cv.COLORMAP_TURBO)
    preview[~valid] = 0
    return disparity, depth, xyz, valid, preview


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
