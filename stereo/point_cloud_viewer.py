"""Display full geometry in Open3D and restore the calibrated camera view."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def camera_intrinsics(model, viewport):
    """Map calibrated pixel centers to the viewer resolution."""
    if "p_left" in model:
        k = np.asarray(model["p_left"][:3, :3], dtype=float).copy()
    else:
        q = model["q"]
        k = np.array(
            [
                [q[2, 3] / q[0, 0], 0, -q[0, 3] / q[0, 0]],
                [0, q[2, 3] / q[1, 1], -q[1, 3] / q[1, 1]],
                [0, 0, 1],
            ],
            dtype=float,
        )
    width, height = (int(v) for v in model["size"])
    sx, sy = viewport[0] / width, viewport[1] / height
    k[0, 0] *= sx
    k[1, 1] *= sy
    k[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
    k[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
    return k


def show_cloud(cloud_path, calibration_path, position=(-1, -1)):
    if sys.platform == "win32":
        import ctypes

        # Match Qt's per-monitor DPI settings before GLFW creates the embedded window.
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        ctypes.windll.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    import open3d as o3d
    from open3d.visualization import gui, rendering

    model = {"size": (960, 640)}
    if calibration_path is not None:
        with np.load(calibration_path, allow_pickle=False) as stored:
            model = dict(stored)
    source_width, source_height = model["size"]
    scale = min(1280 / source_width, 800 / source_height, 1.0)
    width, height = round(source_width * scale), round(source_height * scale)
    is_mesh = bool(o3d.io.read_file_geometry_type(str(cloud_path)) & o3d.io.CONTAINS_TRIANGLES)
    if is_mesh:
        cloud = o3d.io.read_triangle_mesh(str(cloud_path))
        cloud.compute_vertex_normals()
    else:
        cloud = o3d.io.read_point_cloud(str(cloud_path))
    if cloud.is_empty():
        raise ValueError("The point cloud is empty.")
    application = gui.Application.instance
    application.initialize()
    windows_directory = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    font = Path(windows_directory) / "Fonts" / "msyh.ttc" if windows_directory else None
    if font is not None and font.is_file():
        description = gui.FontDescription(str(font))
        description.add_typeface_for_language(str(font), "zh")
        application.set_font(gui.Application.DEFAULT_FONT_ID, description)
    window = application.create_window(
        "3D Model" if is_mesh else "Point Cloud", width, height + 44, *position
    )
    # The viewer owns no unsaved data. Exit directly to avoid blocking on renderer teardown.
    window.set_on_close(lambda: os._exit(0))
    scene = gui.SceneWidget()
    scene.scene = rendering.Open3DScene(window.renderer)
    scene.scene.set_background(np.array([0.08, 0.09, 0.11, 1.0], dtype=np.float32))
    material = rendering.MaterialRecord()
    # Captured colors already include the lighting of the original scene.
    material.shader = "defaultUnlit"
    material.point_size = 2.0
    material.sRGB_color = True
    # Keep all valid points visible during interaction.
    scene.scene.add_geometry("cloud", cloud, material, False)
    bounds = cloud.get_axis_aligned_bounding_box()

    def reset_camera():
        view_size = (max(1, scene.frame.width), max(1, scene.frame.height))
        if "q" not in model and "p_left" not in model:
            scene.setup_camera(60.0, bounds, bounds.get_center())
            center = bounds.get_center()
            distance = max(float(np.linalg.norm(bounds.get_extent())), 0.1)
            scene.look_at(center, center + [0, 0, -distance], [0, -1, 0])
            scene.force_redraw()
            return
        k = camera_intrinsics(model, view_size)
        # Preserve the principal point offset and restore the left camera pose without moving the data.
        scene.setup_camera(k, np.eye(4), *view_size, bounds)
        scene.force_redraw()

    toolbar = gui.Horiz(12)
    reset = gui.Button("Reset view (F / R)")
    reset.set_on_clicked(reset_camera)
    toolbar.add_child(reset)
    if is_mesh:
        shading = gui.Combobox()
        shading.add_item("Original Color")
        shading.add_item("Shaded")
        shading.selected_index = 0

        def change_shading(_name, index):
            # Update only the material so the camera and geometry stay unchanged.
            material.shader = "defaultLit" if index == 1 else "defaultUnlit"
            scene.scene.modify_geometry_material("cloud", material)
            scene.force_redraw()

        shading.set_on_selection_changed(change_shading)
        toolbar.add_child(shading)
    count = f"Triangles: {len(cloud.triangles):,}" if is_mesh else f"Points: {len(cloud.points):,}"
    toolbar.add_child(gui.Label(count))
    toolbar.add_stretch()
    window.add_child(toolbar)
    window.add_child(scene)
    initialized = [False]

    def layout(_context):
        rect = window.content_rect
        bar_height = round(window.theme.font_size * 2.6)
        toolbar.frame = gui.Rect(0, 0, rect.width, bar_height)
        scene.frame = gui.Rect(0, bar_height, rect.width, max(1, rect.height - bar_height))
        if not initialized[0]:
            reset_camera()
            initialized[0] = True

    def key(event):
        if event.type == gui.KeyEvent.Type.DOWN and event.key in (gui.KeyName.F, gui.KeyName.R):
            reset_camera()
            return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    window.set_on_layout(layout)
    scene.set_on_key(key)
    application.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--window-x", type=int, default=-1)
    parser.add_argument("--window-y", type=int, default=-1)
    arguments = parser.parse_args()
    # Avoid waiting for the rendering thread during interpreter shutdown.
    try:
        show_cloud(arguments.cloud, arguments.calibration, (arguments.window_x, arguments.window_y))
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
