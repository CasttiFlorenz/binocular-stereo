"""检测棋盘角点，执行单目、双目标定及图像校正。"""

import cv2 as cv
import numpy as np

from .images import read


def mono(dataset, pattern, square):
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[: pattern[0], : pattern[1]].T.reshape(-1, 2) * square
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
                        gray,
                        points,
                        (5, 5),
                        (-1, -1),
                        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.01),
                    )
            if ok:
                corners[path.stem] = points
                if side == 0 and sample is None:
                    sample = cv.drawChessboardCorners(image, pattern, points, ok)
        if len(corners) < 3:
            raise ValueError(f"{['左', '右'][side]}相机仅检出 {len(corners)} 张完整棋盘格")
        rms, k, d, rotations, translations = cv.calibrateCamera(
            [board] * len(corners), list(corners.values()), size, None, None
        )
        diagnostics = {}
        for (name, measured), rotation, translation in zip(
            corners.items(), rotations, translations
        ):
            projected, _ = cv.projectPoints(board, rotation, translation, k, d)
            # OpenCV can return N×2 or N×1×2. Pair points before subtracting.
            residuals = projected.reshape(-1, 2) - measured.reshape(-1, 2)
            errors = np.linalg.norm(residuals, axis=1)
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
        # 水平双目中的棋盘朝向一致，但不同检测器可能从相反角点开始编号。
        if np.dot((a[-1] - a[0]).ravel(), (b[-1] - b[0]).ravel()) < 0:
            b = b[::-1].copy()
        right_points.append(b)
    rms, _, _, _, _, r, t, _, _ = cv.stereoCalibrate(
        [board] * len(names),
        left_points,
        right_points,
        lk,
        ld,
        rk,
        rd,
        size,
        flags=cv.CALIB_FIX_INTRINSIC,
    )
    r1, r2, p1, p2, q, roi1, roi2 = cv.stereoRectify(
        lk, ld, rk, rd, size, r, t, flags=cv.CALIB_ZERO_DISPARITY, alpha=0
    )
    a = cv.undistortPoints(np.concatenate(left_points), lk, ld, R=r1, P=p1)
    b = cv.undistortPoints(np.concatenate(right_points), rk, rd, R=r2, P=p2)
    maps = [
        cv.initUndistortRectifyMap(k, d, rotation, p, size, cv.CV_16SC2)
        for k, d, rotation, p in ((lk, ld, r1, p1), (rk, rd, r2, p2))
    ]
    return dict(
        rms=rms,
        r=r,
        t=t,
        q=q,
        maps=maps,
        size=size,
        count=len(names),
        vertical=float(np.percentile(np.abs(a[..., 1] - b[..., 1]), 95)),
        k_left=lk,
        k_right=rk,
        d_left=ld,
        d_right=rd,
        r_left=r1,
        r_right=r2,
        p_left=p1,
        p_right=p2,
    )


def rectify(images, model):
    if any(image.shape[1::-1] != model["size"] for image in images):
        raise ValueError("输入分辨率必须与标定图一致")
    return [cv.remap(image, *maps, cv.INTER_LINEAR) for image, maps in zip(images, model["maps"])]
