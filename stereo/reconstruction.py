"""Convert stereo disparity to metric depth, colored previews, and 3D coordinates."""

import cv2 as cv
import numpy as np

from .fast_stereo import SCALE, get_engine


def depth_model(model, size):
    """Transform Q, intrinsics, and projection matrices using the resized pixel centers."""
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
    """Resize both rectified images and return the corresponding camera model."""
    original = tuple(int(v) for v in model["size"])
    if any(image.shape[1::-1] != original for image in rectified):
        raise ValueError("Use rectified images at the original calibration size.")
    if not 0 < scale <= 1:
        raise ValueError("Depth scale must be greater than 0 and at most 1.")
    size = tuple(max(1, round(v * scale)) for v in original)
    images = [cv.resize(image, size, interpolation=cv.INTER_AREA) for image in rectified]
    return images, depth_model(model, size)


def reconstruct(rectified, model, minimum, maximum, *, engine=None, right_preview=False):
    """Reproject pixel disparities into millimeters. Invalid depths are NaN."""
    left, right = rectified
    if not 0 < minimum < maximum:
        raise ValueError("Depth limits must satisfy 0 < near < far.")
    if left.shape != right.shape or left.shape[1::-1] != tuple(model["size"]):
        raise ValueError("Image dimensions must match the scaled calibration.")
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
        # Keep the nearest sample at each right pixel and leave occluded pixels empty.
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
    # Use a shared inverse-depth scale to emphasize nearby surfaces in both previews.
    inv = np.divide(1.0, z, out=np.zeros_like(z, dtype=np.float32), where=valid)
    scale = np.clip((inv - 1 / maximum) * 255 / (1 / minimum - 1 / maximum), 0, 255)
    preview = cv.applyColorMap(scale.astype(np.uint8), cv.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def export(folder, rectified, result):
    """Write metric arrays and a binary PLY with XYZ in meters and left-camera RGB."""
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
