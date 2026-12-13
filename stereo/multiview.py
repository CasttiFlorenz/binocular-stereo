"""从多组同步双目图中提取物体，通过彩色特征和几何约束融合。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2 as cv
import numpy as np

from . import core
from .images import save_capture


def record_view(folder, slot, pair, model):
    folder.mkdir(parents=True, exist_ok=True)
    calibration = folder / "calibration.npz"
    keys = ("size", "q", "k_left", "k_right", "d_left", "d_right",
            "p_left", "p_right", "r_left", "r_right")
    if calibration.exists():
        with np.load(calibration) as saved:
            if any(not np.allclose(saved[k], model[k]) for k in keys):
                raise ValueError("标定已改变，请新建一组拍摄。")
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            file = Path(tmp) / calibration.name
            np.savez(file, **{k: model[k] for k in keys})
            file.replace(calibration)
    if any(im.shape[1::-1] != tuple(model["size"]) for im in pair):
        raise ValueError("图像尺寸与标定不符。")
    # 重拍时先保存完整图对，再切换该角度的引用，保留旧照片。
    shot = save_capture(folder, pair)
    marker = folder / f"view_{slot:02}.txt"
    temp = shot / "slot.tmp"
    temp.write_text(shot.name, encoding="ascii")
    temp.replace(marker)


def view_paths(folder):
    views = {}
    for slot in range(32):
        marker = folder / f"view_{slot:02}.txt"
        if marker.exists():
            name = marker.read_text(encoding="ascii").strip()
            if not name.startswith("pair_") or not name[5:].isdecimal():
                raise ValueError(f"视角 {slot + 1} 的图对编号无效。")
            path = folder / name
            if all((path / f"{eye}.png").is_file() for eye in ("left", "right")):
                views[slot] = path
    return views


def read_model(folder):
    with np.load(folder / "calibration.npz") as data:
        model = dict(data)
    model["size"] = tuple(map(int, model["size"]))
    model["maps"] = [
        cv.initUndistortRectifyMap(
            model["k_" + side], model["d_" + side], model["r_" + side],
            model["p_" + side], model["size"], cv.CV_16SC2
        ) for side in ("left", "right")
    ]
    return model


def object_view(images, result, voxel):
    import open3d as o3d

    image = images[0]
    _, _, xyz, valid, _ = result
    h, w = valid.shape
    # 引导框外是确定背景，使用颜色和深度共同筛选物体。
    mask = np.zeros((h, w), np.uint8)
    rect = (w // 10, h // 10, w * 8 // 10, h * 8 // 10)
    cv.grabCut(image, mask, rect, None, None, 4, cv.GC_INIT_WITH_RECT)
    keep = valid & ((mask & 1) == 1)
    if keep.sum() < 200:
        raise ValueError("物体有效点不足，请检查深度范围，并使用颜色对比明显的纯色背景。")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz[keep] / 1000.0)
    cloud.colors = o3d.utility.Vector3dVector(image[keep, ::-1] / 255.0)
    cloud = cloud.voxel_down_sample(voxel)
    if len(cloud.points) < 60:
        raise ValueError("可用点过少，请减小体素或靠近物体。")
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel * 5, 30))
    cloud.orient_normals_towards_camera_location(np.zeros(3))
    keys, features = cv.SIFT_create(nfeatures=2500).detectAndCompute(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), keep.astype(np.uint8) * 255
    )
    if len(keys) < 8:
        raise ValueError("可匹配纹理不足，请补拍有纹理的重叠区域。")
    pixels = np.rint([key.pt for key in keys]).astype(int)
    return cloud, xyz[pixels[:, 1], pixels[:, 0]] / 1000.0, features


def align(source, target, voxel):
    import open3d as o3d

    reg = o3d.pipelines.registration
    matches = cv.BFMatcher().knnMatch(source[2], target[2], k=2)
    pairs = [(a.queryIdx, a.trainIdx) for a, b in matches if a.distance < 0.77 * b.distance]
    if len(pairs) < 8:
        return None
    a, b = np.array(pairs).T
    src, dst = source[1][a], target[1][b]
    # 对应点的三维刚体变换不依赖拍摄顺序，也适用于翻面。
    points = []
    for coords in (src, dst):
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(coords)
        points.append(cloud)
    ids = np.arange(len(pairs))
    corr = o3d.utility.Vector2iVector(np.column_stack((ids, ids)))
    limit = max(0.006, voxel * 3)
    guess = reg.registration_ransac_based_on_correspondence(
        *points, corr, limit, reg.TransformationEstimationPointToPoint(False), 3,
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
        source[0], target[0], limit, guess.transformation,
        reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=20)
    )
    if refined.fitness < 0.18 or inliers(refined.transformation).sum() < 0.7 * accepted.sum():
        return None
    return refined.transformation


def fuse(views, voxel, progress):
    import open3d as o3d

    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    # 环内相邻、层间相邻及翻面与平视层之间建立候选边。
    slots = sorted(views)
    edges = []
    for i in slots:
        for j in slots:
            if j >= i:
                continue
            gap = min((i-j) % 8, (j-i) % 8)
            layers = i // 8, j // 8
            if layers != (3, 0) and (layers[0] - layers[1] > 1 or gap > 1):
                continue
            progress(f"配准视角 {i+1} / {j+1}")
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
            missing = "、".join(str(i+1) for i in slots if i not in poses)
            raise ValueError(f"视角 {missing} 未能对齐。请重拍并保留相邻侧面纹理，或取消底面补拍。")
    for slot in slots:
        graph.nodes.append(reg.PoseGraphNode(poses[slot]))
    for i, j, transform in edges:
        information = reg.get_information_matrix_from_point_clouds(
            views[i][0], views[j][0], max(voxel * 3, 0.006), transform
        )
        graph.edges.append(reg.PoseGraphEdge(
            slots.index(i), slots.index(j), transform, information, (i, j) not in tree
        ))
    progress("优化相机位姿并融合点云")
    reg.global_optimization(
        graph, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=voxel * 3, reference_node=0)
    )
    merged = o3d.geometry.PointCloud()
    for slot, node in zip(slots, graph.nodes):
        merged += views[slot][0].transform(node.pose)
    merged = merged.voxel_down_sample(voxel)
    merged, _ = merged.remove_statistical_outlier(16, 2.0)
    merged.normalize_normals()
    return merged, {str(i+1): n.pose.tolist() for i, n in zip(slots, graph.nodes)}


def rebuild(folder, paths, model, engine, scale, depth_range, voxel, progress):
    import open3d as o3d

    views = {}
    for slot, path in paths.items():
        progress(f"计算深度 {len(views)+1} / {len(paths)}")
        raw = [core.read(path / name) for name in ("left.png", "right.png")]
        images, scaled = core.prepare_depth(core.rectify(raw, model), model, scale)
        result = core.reconstruct(images, scaled, *depth_range, engine=engine)
        try:
            views[slot] = object_view(images, result, voxel)
        except ValueError as error:
            raise ValueError(f"视角 {slot+1}：{error}") from error
    cloud, poses = fuse(views, voxel, progress)
    progress("生成彩色三角网格")
    radii = o3d.utility.DoubleVector([voxel * n for n in (1.5, 3, 5)])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(cloud, radii)
    output = folder / f"model_{uuid4().hex[:8]}"
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        if not o3d.io.write_point_cloud(str(stage / "cloud_m.ply"), cloud):
            raise OSError("点云写入失败")
        if not len(mesh.triangles) or not o3d.io.write_triangle_mesh(str(stage / "mesh_m.ply"), mesh):
            raise ValueError("网格生成失败，请检查物体分割和体素大小。")
        metadata = dict(poses=poses, voxel_m=voxel, scale=scale, depth_mm=depth_range,
                        sources={str(i+1): p.name for i, p in paths.items()})
        (stage / "poses.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        stage.rename(output)
    return output, len(cloud.points), len(mesh.triangles)
