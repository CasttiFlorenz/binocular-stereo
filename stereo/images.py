"""Read images and pair files by stem."""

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
