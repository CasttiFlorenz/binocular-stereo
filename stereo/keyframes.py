"""目标质量检查、三维可接入性验证与关键帧深度缓存。"""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import multiview


def frame_signature(model, scale, depth_range):
    digest = hashlib.sha256()
    for key in (
        "size",
        "q",
        "k_left",
        "k_right",
        "d_left",
        "d_right",
        "p_left",
        "p_right",
        "r_left",
        "r_right",
    ):
        if key in model:
            digest.update(key.encode("ascii"))
            digest.update(np.asarray(model[key], dtype=np.float64).tobytes())
    digest.update(np.array([scale, *depth_range], np.float64).tobytes())
    return digest.hexdigest()


def save_frame_cache(path, model, scale, depth_range, images, result, mask, info):
    path = Path(path)
    np.savez_compressed(
        path / "keyframe.npz",
        left=images[0],
        right=images[1],
        **dict(zip(("disparity", "depth", "xyz", "valid", "preview"), result)),
        signature=np.array(frame_signature(model, scale, depth_range)),
        info=np.array(json.dumps(info)),
        algorithm=np.array("sgbm" if info.get("method") == "OpenCV SGBM" else "ffs"),
    )
    cv.imencode(".png", mask)[1].tofile(path / "target_mask.png")


def load_frame_cache(path, model, scale, depth_range, algorithm=None):
    file = Path(path) / "keyframe.npz"
    if not file.is_file():
        return None
    with np.load(file, allow_pickle=False) as data:
        if algorithm is not None and (
            "algorithm" not in data or str(data["algorithm"].item()) != algorithm
        ):
            return None
        if str(data["signature"].item()) != frame_signature(model, scale, depth_range):
            return None
        return [data["left"].copy(), data["right"].copy()], tuple(
            data[key].copy() for key in ("disparity", "depth", "xyz", "valid", "preview")
        )


def inspect_target(image, seed, sharpness=20.0):
    """在深度推理前检查目标分割和清晰度；通过仅表示可继续三维检查。"""
    mask = multiview.target_mask(image, seed)
    fraction = float((mask > 0).mean())
    report = dict(accepted=False, candidate=False, mask=mask, foreground_fraction=fraction)
    if not 0.015 < fraction < 0.85:
        return dict(report, reason="目标区域过小或包含过多背景，请重新标注。")
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    interior = cv.erode(mask, np.ones((5, 5), np.uint8)) > 0
    blur = float(cv.Laplacian(gray, cv.CV_64F)[interior].var()) if interior.any() else 0.0
    report["sharpness"] = blur
    if blur < sharpness:
        return dict(report, reason=f"目标清晰度不足（{blur:.1f}），请停稳或重新标注。")
    return dict(report, candidate=True)


class KeyframeSelector:
    """预检不修改参考；只有保存成功后才接纳该帧作为后续参考。"""

    def __init__(self):
        self.references = []

    def accept(self, view):
        self.references.append(view)
        self.references = self.references[-3:]

    def assess(self, images, result, seed, voxel=0.003, sharpness=20.0, *, inspection=None):
        report = inspect_target(images[0], seed, sharpness) if inspection is None else inspection
        if not report["candidate"]:
            return report
        try:
            view = multiview.object_view(images, result, voxel, report["mask"])
        except ValueError as error:
            return dict(report, reason=str(error))
        report.update(view=view, features=len(view[1]))
        if not self.references:
            return dict(report, accepted=True, reason="初始参考帧合格；尚无前帧可验证配准。")
        for reference in reversed(self.references):
            transform = multiview.align(view, reference, voxel)
            if transform is None:
                continue
            angle = np.degrees(np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1)))
            distance = float(np.linalg.norm(transform[:3, 3]))
            if angle < 4 and distance < 0.015:
                return dict(report, reason="与最近关键帧视角重复，请缓慢移动到新角度。")
            return dict(
                report,
                accepted=True,
                reason=f"三维配准通过，旋转 {angle:.1f}° / 位移 {distance * 1000:.0f} mm。",
            )
        return dict(report, reason="无法接入最近关键帧：纹理对应或三维配准未通过，请减小角度变化。")
