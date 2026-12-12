"""Calibration and reconstruction for horizontal stereo pairs."""
from pathlib import Path

import cv2 as cv
import numpy as np


def read(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取 {path}")
    return image


def pairs(left, right):
    def indexed(folder):
        files = {}
        for path in Path(folder).iterdir():
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                if path.stem in files:
                    raise ValueError(f"重复编号：{path.stem}")
                files[path.stem] = path
        return files

    a, b = indexed(left), indexed(right)
    if not a or a.keys() != b.keys():
        raise ValueError(f"左右文件名需一一对应。仅左：{sorted(a.keys()-b.keys())}；仅右：{sorted(b.keys()-a.keys())}")
    return [(a[key], b[key]) for key in sorted(a)]


def mono(dataset, pattern, square):
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * square
    results = []
    sample = None
    size = None
    for side in range(2):
        corners = {}
        for pair in dataset:
            path = pair[side]
            image = read(path)
            current = image.shape[1::-1]
            if size is not None and current != size:
                raise ValueError(f"图像尺寸不一致：{path.name}")
            size = current
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            ok, points = cv.findChessboardCornersSB(gray, pattern)
            if not ok:
                ok, points = cv.findChessboardCornersSB(
                    cv.equalizeHist(gray), pattern, cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY
                )
            if not ok:
                ok, points = cv.findChessboardCorners(
                    gray, pattern, cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
                )
                if ok:
                    points = cv.cornerSubPix(
                        gray, points, (5, 5), (-1, -1),
                        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.01),
                    )
            if ok:
                corners[path.stem] = points
                if side == 0 and sample is None:
                    sample = cv.drawChessboardCorners(image, pattern, points, ok)
        if len(corners) < 3:
            raise ValueError(f"{['左','右'][side]}相机仅检出 {len(corners)} 张完整棋盘格")
        rms, k, d, rotations, translations = cv.calibrateCamera(
            [board] * len(corners), list(corners.values()), size, None, None
        )
        diagnostics = {}
        for (name, measured), rotation, translation in zip(corners.items(), rotations, translations):
            projected, _ = cv.projectPoints(board, rotation, translation, k, d)
            errors = np.linalg.norm((projected - measured).reshape(-1, 2), axis=1)
            diagnostics[name] = (projected, float(np.sqrt(np.mean(errors**2))))
        results.append((rms, k, d, corners, diagnostics))
    return board, size, results, sample


def stereo(mono_result):
    board, size, (left, right), _ = mono_result
    names = sorted(left[3].keys() & right[3].keys())
    if len(names) < 3:
        raise ValueError("左右共同检出的棋盘格图对不足三对")
    lk, ld, rk, rd = (value.copy() for value in (*left[1:3], *right[1:3]))
    left_points = [left[3][name] for name in names]
    right_points = []
    for name, a in zip(names, left_points):
        b = right[3][name]
        # In this upright horizontal rig both eyes see the board facing
        # the same way. Different detectors can index it from opposite corners.
        if np.dot((a[-1] - a[0]).ravel(), (b[-1] - b[0]).ravel()) < 0:
            b = b[::-1].copy()
        right_points.append(b)
    rms, _, _, _, _, r, t, _, _ = cv.stereoCalibrate(
        [board] * len(names), left_points, right_points,
        lk, ld, rk, rd, size, flags=cv.CALIB_FIX_INTRINSIC,
    )
    r1, r2, p1, p2, q, roi1, roi2 = cv.stereoRectify(
        lk, ld, rk, rd, size, r, t, flags=cv.CALIB_ZERO_DISPARITY, alpha=0
    )
    a = cv.undistortPoints(np.concatenate(left_points), lk, ld, R=r1, P=p1)
    b = cv.undistortPoints(np.concatenate(right_points), rk, rd, R=r2, P=p2)
    maps = [cv.initUndistortRectifyMap(k, d, rotation, p, size, cv.CV_16SC2)
            for k, d, rotation, p in ((lk, ld, r1, p1), (rk, rd, r2, p2))]
    return dict(rms=rms, r=r, t=t, q=q, maps=maps, size=size, count=len(names),
                vertical=float(np.percentile(np.abs(a[..., 1]-b[..., 1]), 95)),
                k_left=lk, k_right=rk, d_left=ld, d_right=rd,
                r_left=r1, r_right=r2, p_left=p1, p_right=p2)


def rectify(images, model):
    if any(image.shape[1::-1] != model["size"] for image in images):
        raise ValueError("输入分辨率必须与标定图一致")
    return [cv.remap(image, *maps, cv.INTER_LINEAR)
            for image, maps in zip(images, model["maps"])]


def matcher(search):
    return cv.StereoSGBM_create(numDisparities=search, blockSize=5,
        P1=200, P2=800, uniquenessRatio=10, disp12MaxDiff=1,
        speckleWindowSize=100, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)


def reconstruct(rectified, model, engine, minimum, maximum):
    left, right = rectified
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in rectified]
    disparity = engine.compute(*gray).astype(np.float32) / 16
    xyz = cv.reprojectImageTo3D(disparity, model["q"])
    z = xyz[..., 2]
    valid = (disparity > 0) & np.isfinite(xyz).all(axis=2) & (z >= minimum) & (z <= maximum)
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
