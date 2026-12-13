"""使用 OpenCV SGBM 和左右一致性检查在本机 CPU 上计算视差。"""

from time import perf_counter

import cv2 as cv
import numpy as np

from .fast_stereo import disparity_limit


def matcher(search, *, minimum=0):
    """创建与双向匹配对应的 SGBM 匹配器。"""
    return cv.StereoSGBM_create(
        minDisparity=minimum,
        numDisparities=search,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=10,
        disp12MaxDiff=1,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def match_edges(engine, first, second):
    """延拓搜索边界后裁回原图，减少边缘整带被匹配器跳过的问题。"""
    count = engine.getNumDisparities()
    left = count if engine.getMinDisparity() >= 0 else 0
    padded = [
        cv.copyMakeBorder(image, 0, 0, left, count - left, cv.BORDER_REPLICATE)
        for image in (first, second)
    ]
    return engine.compute(*padded)[:, left : left + first.shape[1]].astype(np.float32) / 16


class OpenCVStereo:
    """执行双向 SGBM、边缘延拓和 1.5 像素一致性筛选。"""

    def __init__(self, search=None, scale=1 / 3):
        self.search = search
        self.scale = scale
        self.forward = matcher(search) if search is not None else None
        self.reverse = matcher(search, minimum=1 - search) if search is not None else None
        self.last_info = {}

    def compute(self, left, right, q, minimum):
        start = perf_counter()
        search = disparity_limit(q, minimum, left.shape[1])
        if search != self.search:
            self.forward = matcher(search)
            self.reverse = matcher(search, minimum=1 - search)
            self.search = search
        a, b = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in (left, right)]
        disparity = match_edges(self.forward, a, b)
        reverse = match_edges(self.reverse, b, a)
        rows, cols = np.nonzero((disparity > 0) & (disparity <= np.arange(a.shape[1])))
        d = disparity[rows, cols]
        back = reverse[rows, np.rint(cols - d).astype(np.int32)]
        keep = (back >= self.reverse.getMinDisparity()) & (back < 0) & (np.abs(d + back) <= 1.5)
        checked = np.full_like(disparity, -1)
        checked[rows[keep], cols[keep]] = d[keep]
        self.last_info = dict(
            method="OpenCV SGBM",
            backend="OpenCV SGBM",
            gpu="CPU",
            location="local",
            scale=self.scale,
            input_size=list(left.shape[1::-1]),
            num_disparities=search,
            consistency_px=1.5,
            processing_ms=(perf_counter() - start) * 1000,
        )
        return checked

    def close(self):
        self.forward = self.reverse = None
        self.search = None
