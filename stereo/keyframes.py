"""Evaluate target quality, verify 3D alignment, and cache keyframe depth."""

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
    """Check segmentation and sharpness before running depth inference and 3D registration."""
    mask = multiview.target_mask(image, seed)
    fraction = float((mask > 0).mean())
    report = dict(accepted=False, candidate=False, mask=mask, foreground_fraction=fraction)
    if not 0.015 < fraction < 0.85:
        return dict(
            report,
            reason="The mask is too small or includes too much background. Mark the target again.",
        )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    interior = cv.erode(mask, np.ones((5, 5), np.uint8)) > 0
    blur = float(cv.Laplacian(gray, cv.CV_64F)[interior].var()) if interior.any() else 0.0
    report["sharpness"] = blur
    if blur < sharpness:
        return dict(
            report, reason=f"Low sharpness ({blur:.1f}). Hold still or mark the target again."
        )
    return dict(report, candidate=True)


class KeyframeSelector:
    """Keep recent views and sparse scene anchors. Assessment alone never advances the sequence."""

    def __init__(self, scene=False, tolerance=None):
        self.scene = scene
        self.tolerance = tolerance
        self.references = {}
        self.count = 0

    def accept(self, view):
        self.references[self.count] = view
        self.count += 1
        indices = multiview.reference_indices(self.count, self.scene)
        self.references = {i: self.references[i] for i in indices}

    def assess(self, images, result, seed, voxel=0.003, sharpness=20.0, *, inspection=None):
        """Accept the first usable view as an anchor and require later views to align and add motion."""
        report = inspect_target(images[0], seed, sharpness) if inspection is None else inspection
        if not report["candidate"]:
            return report
        try:
            view = multiview.object_view(
                images, result, voxel, report["mask"], scene=self.scene, tracking_only=True
            )
        except ValueError as error:
            return dict(report, reason=str(error))
        report.update(view=view, features=len(view[1]))
        if not self.references:
            return dict(
                report,
                accepted=True,
                reason="First reference accepted. No previous view to compare.",
            )
        for index, reference in self.references.items():
            transform = multiview.align(view, reference, voxel, self.tolerance)
            if transform is None:
                continue
            angle = np.degrees(np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1)))
            distance = float(np.linalg.norm(transform[:3, 3]))
            if angle < 4 and distance < (0.10 if self.scene else 0.015):
                return dict(report, reason="View already captured. Move slowly to a new angle.")
            return dict(
                report,
                accepted=True,
                reference=index + 1,
                reason=f"Matched view {index + 1}. Rotation {angle:.1f} degrees, shift {distance * 1000:.0f} mm.",
            )
        return dict(
            report, reason="No 3D match. Return to an overlapping view or check the tolerance."
        )
