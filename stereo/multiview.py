"""Register segmented stereo views and fuse them into a colored point cloud and mesh."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2 as cv
import numpy as np

from . import core
from .images import save_capture


def record_view(folder, slot, pair, model, publish=True):
    save_model(folder, model)
    if any(im.shape[1::-1] != tuple(model["size"]) for im in pair):
        raise ValueError("Image size differs from calibration.")
    shot = save_capture(folder, pair)
    if publish:
        publish_view(folder, slot, shot)
    return shot


def publish_view(folder, slot, shot):
    """Update the slot only after all frame data is ready, preserving the old reference on failure."""
    folder, shot = Path(folder), Path(shot)
    if shot.resolve().parent != folder.resolve():
        raise ValueError("The pair folder must be inside the current scan.")
    marker = folder / f"view_{slot:02}.txt"
    temp = shot / "slot.tmp"
    temp.write_text(shot.name, encoding="ascii")
    temp.replace(marker)


def save_model(folder, model):
    """Save or verify the original camera calibration shared by captures and video."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    calibration = folder / "calibration.npz"
    keys = (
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
    )
    if calibration.exists():
        with np.load(calibration) as saved:
            if any(not np.allclose(saved[k], model[k]) for k in keys):
                raise ValueError("Calibration changed. Start a new scan.")
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            file = Path(tmp) / calibration.name
            np.savez(file, **{k: model[k] for k in keys})
            file.replace(calibration)


def view_paths(folder):
    views = {}
    for marker in sorted(folder.glob("view_*.txt")):
        suffix = marker.stem[5:]
        if not suffix.isdecimal():
            continue
        slot = int(suffix)
        if marker.exists():
            name = marker.read_text(encoding="ascii").strip()
            if not name.startswith("pair_") or not name[5:].isdecimal():
                raise ValueError(f"Invalid pair ID for view {slot + 1}.")
            path = folder / name
            if all((path / f"{eye}.png").is_file() for eye in ("left", "right")):
                views[slot] = path
    return dict(sorted(views.items()))


def read_model(folder):
    with np.load(folder / "calibration.npz") as data:
        model = dict(data)
    model["size"] = tuple(map(int, model["size"]))
    model["maps"] = [
        cv.initUndistortRectifyMap(
            model["k_" + side],
            model["d_" + side],
            model["r_" + side],
            model["p_" + side],
            model["size"],
            cv.CV_16SC2,
        )
        for side in ("left", "right")
    ]
    return model


def target_mask(image, seed=None):
    """Initialize GrabCut from foreground and background strokes or a central rectangle."""
    h, w = image.shape[:2]
    if seed is None:
        mask = np.zeros((h, w), np.uint8)
        cv.grabCut(
            image,
            mask,
            (w // 10, h // 10, w * 8 // 10, h * 8 // 10),
            None,
            None,
            4,
            cv.GC_INIT_WITH_RECT,
        )
    else:
        mask = cv.resize(seed, (w, h), interpolation=cv.INTER_NEAREST).astype(np.uint8)
        if not np.any(mask == cv.GC_FGD) or not np.any(mask == cv.GC_BGD):
            raise ValueError("Mark both the object and the background.")
        cv.grabCut(image, mask, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    return ((mask & 1) == 1).astype(np.uint8) * 255


def object_view(images, result, voxel, mask=None):
    """Extract a target cloud and SIFT descriptors with valid 3D locations in meters."""
    import open3d as o3d

    image = images[0]
    _, _, xyz, valid, _ = result
    h, w = valid.shape
    mask = (
        target_mask(image)
        if mask is None
        else cv.resize(mask, (w, h), interpolation=cv.INTER_NEAREST)
    )
    keep = valid & (mask > 0) & np.isfinite(xyz).all(axis=2)
    if keep.sum() < 200:
        raise ValueError(
            "Too few valid object points. Check the depth range and use a contrasting background."
        )
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz[keep] / 1000.0)
    cloud.colors = o3d.utility.Vector3dVector(image[keep, ::-1] / 255.0)
    cloud = cloud.voxel_down_sample(voxel)
    if len(cloud.points) < 60:
        raise ValueError("Too few points. Reduce the voxel size or move closer.")
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel * 5, 30))
    cloud.orient_normals_towards_camera_location(np.zeros(3))
    keys, features = cv.SIFT_create(nfeatures=2500).detectAndCompute(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), keep.astype(np.uint8) * 255
    )
    if len(keys) < 8:
        raise ValueError("Too little texture. Capture overlapping views with distinct features.")
    pixels = np.rint([key.pt for key in keys]).astype(int)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, w - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, h - 1)
    good = keep[pixels[:, 1], pixels[:, 0]]
    if good.sum() < 8:
        raise ValueError("Fewer than 8 target features have valid depth.")
    return cloud, xyz[pixels[good, 1], pixels[good, 0]] / 1000.0, features[good]


def align(source, target, voxel):
    """Return the source-to-target rigid transform, or None if RANSAC or ICP rejects it."""
    import open3d as o3d

    reg = o3d.pipelines.registration
    matches = cv.BFMatcher().knnMatch(source[2], target[2], k=2)
    pairs = [
        (a.queryIdx, a.trainIdx)
        for pair in matches
        if len(pair) == 2
        for a, b in [pair]
        if a.distance < 0.77 * b.distance
    ]
    if len(pairs) < 8:
        return None
    a, b = np.array(pairs).T
    src, dst = source[1][a], target[1][b]
    # 3D correspondences determine the rigid transform independently of capture order.
    points = []
    for coords in (src, dst):
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(coords)
        points.append(cloud)
    ids = np.arange(len(pairs))
    corr = o3d.utility.Vector2iVector(np.column_stack((ids, ids)))
    limit = max(0.006, voxel * 3)
    guess = reg.registration_ransac_based_on_correspondence(
        *points,
        corr,
        limit,
        reg.TransformationEstimationPointToPoint(False),
        3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.85)],
        reg.RANSACConvergenceCriteria(1500, 0.999),
    )

    def inliers(transform):
        residual = src @ transform[:3, :3].T + transform[:3, 3] - dst
        return np.linalg.norm(residual, axis=1) < limit

    accepted = inliers(guess.transformation)
    if accepted.sum() < max(6, len(pairs) * 0.3):
        return None
    if np.linalg.svd(src[accepted] - src[accepted].mean(0), compute_uv=False)[1] < limit:
        return None
    refined = reg.registration_icp(
        source[0],
        target[0],
        limit,
        guess.transformation,
        reg.TransformationEstimationPointToPlane(),
        reg.ICPConvergenceCriteria(max_iteration=20),
    )
    if refined.fitness < 0.18 or inliers(refined.transformation).sum() < 0.7 * accepted.sum():
        return None
    return refined.transformation


def fuse(views, voxel, progress, sequence=False):
    """Optimize poses relative to the first view, then merge and downsample clouds in meters."""
    import open3d as o3d

    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    slots = sorted(views)
    node_ids = {slot: index for index, slot in enumerate(slots)}
    edges = []
    for index, i in enumerate(slots):
        # Link the three previous keyframes and try to close the loop at the first view.
        candidates = slots[max(0, index - 3) : index] if sequence else slots[:index]
        if sequence and index > 3:
            candidates.insert(0, slots[0])
        for j in candidates:
            if not sequence:
                # Older scans use eight views per ring, with inverted views in ring 3.
                gap = min((i - j) % 8, (j - i) % 8)
                layers = i // 8, j // 8
                if layers != (3, 0) and (layers[0] - layers[1] > 1 or gap > 1):
                    continue
            progress(f"Aligning views {i + 1} and {j + 1}")
            transform = align(views[i], views[j], voxel)
            if transform is not None:
                edges.append((i, j, transform))
    poses = {slots[0]: np.eye(4)}
    tree = set()
    while len(poses) < len(slots):
        for i, j, transform in edges:
            if (i in poses) == (j in poses):
                continue
            if j in poses:
                poses[i] = poses[j] @ transform
            else:
                poses[j] = poses[i] @ np.linalg.inv(transform)
            tree.add((i, j))
            break
        else:
            missing = ", ".join(str(i + 1) for i in slots if i not in poses)
            raise ValueError(
                f"Could not align views {missing}. Capture overlapping angles with shared texture."
            )
    for slot in slots:
        graph.nodes.append(reg.PoseGraphNode(poses[slot]))
    for i, j, transform in edges:
        information = reg.get_information_matrix_from_point_clouds(
            views[i][0], views[j][0], max(voxel * 3, 0.006), transform
        )
        graph.edges.append(
            reg.PoseGraphEdge(node_ids[i], node_ids[j], transform, information, (i, j) not in tree)
        )
    progress("Optimizing camera poses and merging clouds...")
    reg.global_optimization(
        graph,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=voxel * 3, reference_node=0),
    )
    merged = o3d.geometry.PointCloud()
    for slot, node in zip(slots, graph.nodes):
        merged += views[slot][0].transform(node.pose)
    merged = merged.voxel_down_sample(voxel)
    merged, _ = merged.remove_statistical_outlier(16, 2.0)
    merged.normalize_normals()
    return merged, {str(i + 1): n.pose.tolist() for i, n in zip(slots, graph.nodes)}


def rebuild(folder, paths, model, engine, scale, depth_range, voxel, progress, use_cache=True):
    """Register at least three views and publish the cloud, mesh, and poses together."""
    if len(paths) < 3:
        raise ValueError("At least 3 overlapping stereo pairs are required.")
    import open3d as o3d

    from .keyframes import load_frame_cache

    views = {}
    for slot, path in paths.items():
        progress(f"Computing depth for view {len(views) + 1} of {len(paths)}")
        cached = (
            load_frame_cache(path, model, scale, depth_range, getattr(engine, "algorithm", None))
            if use_cache
            else None
        )
        if cached is None:
            raw = [core.read(path / name) for name in ("left.png", "right.png")]
            images, scaled = core.prepare_depth(core.rectify(raw, model), model, scale)
            result = core.reconstruct(images, scaled, *depth_range, engine=engine)
        else:
            images, result = cached
        mask_file = path / "target_mask.png"
        mask = cv.imread(str(mask_file), cv.IMREAD_GRAYSCALE) if mask_file.is_file() else None
        try:
            views[slot] = object_view(images, result, voxel, mask)
        except ValueError as error:
            raise ValueError(f"View {slot + 1}: {error}") from error
    cloud, poses = fuse(views, voxel, progress, sequence=(folder / "sequence.json").is_file())
    progress("Building a colored triangle mesh...")
    radii = o3d.utility.DoubleVector([voxel * n for n in (1.5, 3, 5)])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(cloud, radii)
    output = folder / f"model_{uuid4().hex[:8]}"
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        if not o3d.io.write_point_cloud(str(stage / "cloud_m.ply"), cloud):
            raise OSError("Could not save the point cloud.")
        if not len(mesh.triangles) or not o3d.io.write_triangle_mesh(
            str(stage / "mesh_m.ply"), mesh
        ):
            raise ValueError("Mesh generation failed. Check the mask and voxel size.")
        metadata = dict(
            poses=poses,
            voxel_m=voxel,
            scale=scale,
            depth_mm=depth_range,
            sources={str(i + 1): p.name for i, p in paths.items()},
        )
        (stage / "poses.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        stage.rename(output)
    return output, len(cloud.points), len(mesh.triangles)
