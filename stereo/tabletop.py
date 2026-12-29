"""Register stationary objects using a light rectangular mat on a darker flat surface."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class View:
    cloud: object
    pose: np.ndarray
    angle: float
    height: float


def mat_angle(gray, light, normal, rotation, intrinsic):
    """Vote for two perpendicular mat axes in the plane, modulo a quarter turn."""
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    votes = []
    inverse = np.linalg.inv(intrinsic).T
    if lines is not None:
        for line in lines[:, 0]:
            ends = line.reshape(2, 2)
            length = np.linalg.norm(ends[1] - ends[0])
            if length < gray.shape[1] * 0.05:
                continue
            u, v = ends.mean(0).astype(int)
            patch = light[max(v - 6, 0):v + 7, max(u - 6, 0):u + 7]
            if not 0.15 < patch.mean() < 0.85:
                continue
            rays = np.column_stack((ends, np.ones(2))) @ inverse
            denominator = rays @ normal
            if denominator.min() <= 0.05:
                continue
            points = (rays / denominator[:, None]) @ rotation.T
            dx, _, dz = points[1] - points[0]
            votes.append(length * np.exp(4j * np.arctan2(-dz, dx)))
    if not votes or abs(sum(votes)) < 0.45 * sum(map(abs, votes)):
        raise ValueError("Show more of the rectangular mat edges.")
    return np.angle(sum(votes)) / 4


def extract(image, result, intrinsic, previous=None, sharpness=0):
    """Remove the supporting plane and select the largest raised connected component."""
    import open3d as o3d

    xyz = result[2] / 1000.0
    valid = result[3] & np.isfinite(xyz).all(axis=2)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    light = (image.min(axis=2) > 155) & (np.ptp(image, axis=2) < 45)
    samples = xyz[valid & light]
    if len(samples) < max(500, valid.size * 0.025):
        raise ValueError("Show the light mat and include it in the depth range.")
    plane = o3d.geometry.PointCloud()
    plane.points = o3d.utility.Vector3dVector(samples[::max(1, len(samples) // 12000)])
    noise = np.clip(np.median(samples[:, 2]) * 0.012, 0.002, 0.012)
    eq, indices = plane.segment_plane(noise, 3, 400)
    if len(indices) < 0.4 * len(plane.points):
        raise ValueError("No stable support plane. Keep the mat flat.")
    if eq[3] > 0:
        eq = -eq
    normal = eq[:3]
    axis = np.cross(normal, [0, 0, 1])
    if np.linalg.norm(axis) < 0.1 or normal[1] < 0.1:
        raise ValueError("Keep the camera upright at an oblique angle.")
    axis /= np.linalg.norm(axis)
    rotation = np.array([axis, normal, np.cross(axis, normal)])
    height = -(xyz @ normal + eq[3])
    support = xyz[light & valid & (np.abs(height) < noise)]
    # Ignore distant scenery and disconnected clutter outside the mat footprint.
    low, high = np.percentile(support[:, 2], [3, 97])
    margin = max(high - low, low * 0.2)
    raised = valid & (height > noise * 0.8) & (xyz[:, :, 2] < high + margin * 0.25)
    # Split silhouettes from distant surfaces at abrupt depth changes.
    depth = xyz[:, :, 2]
    jumps = cv.dilate(depth, np.ones((3, 3), np.uint8)) - depth
    raised &= jumps < 6 * noise
    _, labels, stats, _ = cv.connectedComponentsWithStats(raised.astype(np.uint8))
    if len(stats) < 2 or stats[1:, 4].max() < max(300, valid.size * 0.01):
        raise ValueError("No distinct object above the mat.")
    label = next((
        int(k) for k in np.argsort(-stats[:, 4])
        if k and stats[k, 4] >= max(300, valid.size * 0.01)
        and stats[k, 0] > 1 and stats[k, 1] > 1
        and stats[k, 0] + stats[k, 2] < gray.shape[1] - 1
        and stats[k, 1] + stats[k, 3] < gray.shape[0] - 1
    ), None)
    if label is None:
        raise ValueError("Keep the entire object inside the image.")
    mask = (labels == label).astype(np.uint8) * 255
    interior = cv.erode(mask, np.ones((5, 5), np.uint8)) > 0
    blur = float(cv.Laplacian(gray, cv.CV_64F)[interior].var()) if interior.any() else 0
    if blur < sharpness:
        raise ValueError(f"Low sharpness ({blur:.1f}). Hold the camera steady.")
    size = float(np.percentile(height[mask > 0], 99))
    angle = mat_angle(gray, light, normal, rotation, intrinsic)
    if previous is not None:
        if not 0.75 < size / previous.height < 1.33:
            raise ValueError("Object height changed. Check the mat and depth range.")
        # Adjacent views must be less than 45 degrees apart to resolve the mat symmetry.
        angle += round((previous.angle - angle) / (np.pi / 2)) * (np.pi / 2)
    rotation = cv.Rodrigues(np.array([0., -angle, 0.]))[0] @ rotation
    points = xyz[mask > 0]
    center = np.median(points @ rotation.T, axis=0)
    center[1] = -eq[3]
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = -center
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(image[mask > 0, ::-1] / 255.)
    spacing = size / 60
    cloud = cloud.transform(pose).voxel_down_sample(spacing)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(spacing * 4, 24))
    cloud.orient_normals_towards_camera_location(pose[:3, 3])
    return View(cloud, pose, angle, size), mask, blur


def assess(images, result, intrinsic, previous, sharpness):
    report = dict(accepted=False, mask=np.zeros(images[0].shape[:2], np.uint8))
    try:
        view, mask, blur = extract(images[0], result, intrinsic, previous, sharpness)
    except ValueError as error:
        return dict(report, reason=str(error))
    report.update(mask=mask, view=view, sharpness=blur, foreground_fraction=float(mask.mean()/255))
    if previous is not None and abs(view.angle - previous.angle) < np.deg2rad(5):
        return dict(report, reason="Similar angle. Move farther around the object.")
    return dict(report, accepted=True, reason=f"Mat angle {np.degrees(view.angle):.1f} degrees.")

def register(views, tolerance, progress):
    """Refine plane-based poses with robust ICP and validate every adjacent edge."""
    import open3d as o3d

    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    ordered = list(views.values())
    for i, view in enumerate(ordered):
        graph.nodes.append(reg.PoseGraphNode(np.eye(4)))
        progress(f"Refining tabletop view {i + 1} of {len(ordered)}")
        connected = i == 0
        for j in range(i - 1, -1, -1):
            target = ordered[j]
            gap = i - j
            delta = abs(view.angle - target.angle)
            if gap > 3 and not (j < 3 and abs(delta - 2 * np.pi) < np.deg2rad(35)):
                continue
            transform = np.eye(4)
            for scale in (4, 2, 1):
                limit = tolerance * scale
                fit = reg.registration_icp(
                    view.cloud, target.cloud, limit, transform,
                    reg.TransformationEstimationPointToPlane(reg.TukeyLoss(limit)),
                    reg.ICPConvergenceCriteria(max_iteration=25),
                )
                transform = fit.transformation
            correction = np.linalg.norm(cv.Rodrigues(transform[:3, :3])[0])
            if (fit.fitness < (0.35 if gap <= 3 else 0.55)
                    or correction > np.deg2rad(30)
                    or np.linalg.norm(transform[:3, 3]) > view.height * 0.55):
                continue
            info = reg.get_information_matrix_from_point_clouds(
                view.cloud, target.cloud, tolerance, transform
            )
            graph.edges.append(reg.PoseGraphEdge(i, j, transform, info, connected))
            connected = True
        if not connected:
            raise ValueError(f"View {i + 1} lost overlap. Use smaller steps and keep mat edges visible.")
    reg.global_optimization(
        graph, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=tolerance * 2, reference_node=0),
    )
    # Return the same camera-to-first-camera convention as the other modes.
    origin = np.linalg.inv(graph.nodes[0].pose @ ordered[0].pose)
    return {
        str(slot + 1): (origin @ node.pose @ view.pose).tolist()
        for (slot, view), node in zip(views.items(), graph.nodes)
    }
