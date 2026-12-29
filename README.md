# Stereo Calibration and 3D Reconstruction

A Windows desktop application for calibrating a stereo camera, previewing metric depth, and reconstructing colored point clouds and triangle meshes. The numbered steps below follow the tabs in the application.

| Stereo matcher | Runs on | Requirements |
| --- | --- | --- |
| OpenCV SGBM | Local CPU | Desktop environment and calibration |
| Fast-FoundationStereo | Local NVIDIA GPU or remote Linux GPU | CUDA-enabled PyTorch, upstream source, and a pretrained checkpoint on the inference host |

## Quick start

Run these commands in Windows Command Prompt from the project root. The reference environment uses Python 3.10. For local GPU inference, install the CUDA build described [below](#fast-foundationstereo) before installing the desktop dependencies.

```cmd
conda create -n binocular-stereo python=3.10 -y
conda activate binocular-stereo
python -m pip install -r requirements.txt
python app.py
```

### Reconstruct the plush doll

To view the result without a camera or GPU inference, choose **07 · Reconstruction → Open model...** and select [mesh_m.ply](captures/scans/model_5c634c39/mesh_m.ply). Select **Colored mesh → Original Color** to see the captured colors, or **Fused cloud** to inspect the [points](captures/scans/model_5c634c39/cloud_m.ply).

![Tabletop reconstruction of the plush doll in Original Color](captures/scans/model_5c634c39/preview.png)

To rebuild the model, set up [Fast-FoundationStereo](#fast-foundationstereo) with the `23-36-37` checkpoint. [Download stereo.avi from GitHub Releases (244 MB)](https://github.com/CasttiFlorenz/binocular-stereo/releases/download/v1.0.0/stereo.avi) and save it in `captures/videos/video_5bedf59f/` alongside the included [calibration](captures/videos/video_5bedf59f/calibration.npz) and [timestamps](captures/videos/video_5bedf59f/video.json). Keep all three filenames unchanged.

1. **04 · Live Depth** — Select **Fast-FoundationStereo**, **Local**, **PyTorch**, **1/3 (Fast)** and **0.18–1.60 m**. Leave the camera closed. These settings produced 640 × 360 depth maps with 8 iterations and a maximum disparity of 384 px.
2. **06 · Guided Capture** — Choose **Stereo video** and **Tabletop Reconstruction**. Set **Match tolerance** to **3 mm**, **Min. sharpness** to **20**, **Keyframe limit** to **150** and **Sample interval** to **0.95 s**. Click **Import and filter video...** and select `captures/videos/video_5bedf59f/stereo.avi`. The app detects the object automatically.
3. **07 · Reconstruction** — Enable **Reuse cached keyframe depth**. Keep **Tabletop Reconstruction** and **3 mm** tolerance. Set **Fusion voxel** to **1 mm** and **Surface method** to **TSDF Fusion**, then click **Register and reconstruct**.

The reference run evaluated 145 of 721 frames and retained 45 keyframes. The mesh contains 43,807 vertices and 86,706 triangles. Counts may vary slightly between runs. See [poses.json](captures/scans/model_5c634c39/poses.json) for camera poses and reconstruction settings.

### Try calibration without a camera

1. **01 · Import pairs.** Load the 23 example pairs in [assets/left](assets/left) and [assets/right](assets/right). Each filename stem must occur once in each directory.
2. **02 · Calibrate each camera.** Use the sample board settings of 9 × 6 inner corners and a 22.2 mm square size. For a different board, enter its measured dimensions. The square size determines the scale of the reconstruction.
3. **03 · Calibrate the stereo rig.** Check the reprojection RMS and the 95th percentile of the vertical corner differences. After rectification, corresponding corners should appear at the same height on the horizontal guides.

Use calibration images from your own rig before measuring distances. The sample calibration only describes the cameras that produced those images.

### Capture and reconstruct

Live capture requires a synchronized USB stereo camera that outputs one side-by-side frame at twice the calibrated width of one eye. [Camera selection](stereo/ui/native_camera.py) checks USB ID `1bcf:0b15`, then looks for a single device named `USB Camera`.

4. **04 · Live depth.** Choose OpenCV SGBM for a CPU-only run. Start at 1/3 scale and 0.3–3 m. Both matchers support 1/3, 1/2, and full scale. The right preview reprojects left-camera depth, so occlusions can leave holes.
5. **05 · Point cloud.** Export the last valid depth frame, reconstruct a raw pair, or open an existing PLY. Viewing a PLY requires no camera.
6. **06 · Guided capture.** Save overlapping keyframes as you move around a rigid object, or record stereo video and select frames offline. See the [capture guide](docs/guided-capture.md).
7. **07 · Reconstruction.** Register at least three views and choose Ball Pivoting or TSDF Fusion. Inspect the fused cloud for misalignment before evaluating the mesh. Export either PLY or the complete result bundle.

## Fast-FoundationStereo

For remote inference, follow the [Linux server and SSH guide](docs/remote-inference.md). Only the host running the model needs the upstream source and checkpoint.

For local inference, activate the desktop environment and install the CUDA 12.4 build on a compatible system. Run the clone command from the project root.

```cmd
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
git clone https://github.com/NVlabs/Fast-FoundationStereo.git third_party/Fast-FoundationStereo
```

Follow the [upstream checkpoint instructions](https://github.com/NVlabs/Fast-FoundationStereo#readme) and use the full serialized model from a trusted source. The default layout is

```text
third_party/Fast-FoundationStereo/
├── core/foundation_stereo.py
└── weights/23-36-37/model_best_bp2_serialize.pth
```

For a custom installation, copy [config.example.json](config.example.json) to `config.local.json`. Replace `<FAST_FOUNDATION_STEREO_DIR>` with the upstream repository root and `<FAST_FOUNDATION_STEREO_WEIGHTS>` with the checkpoint file. Use forward slashes in JSON paths. Relative paths resolve from the project root. Environment variables `FFS_REPO` and `FFS_WEIGHTS` override the file.

The model runs eight refinement iterations. Automatic selection prefers a validated `torch.compile` profile, then a matching validated TensorRT engine, then eager PyTorch. See [backend preparation](docs/remote-inference.md#optional-acceleration) for local and remote builds.

## Data and units

| Directory | Contents |
| --- | --- |
| `captures/pair_*/` | Raw `left.png` and `right.png` |
| `reconstructions/cloud_*/` | Rectified images, calibration, `disparity_px.npy`, `depth_mm.npy`, depth preview, and `cloud_m.ply` |
| `captures/videos/video_*/` | Stereo video, camera calibration, and frame timestamps |
| `captures/scans/scan_*/model_*/` | `cloud_m.ply`, `mesh_m.ply`, and `poses.json` |

Depth arrays use millimeters and mark invalid pixels with NaN. PLY coordinates use meters. For raw pair input, use the original capture directory. Reapplying rectification to exported images distorts the geometry.

## Implementation

- [Calibration](stereo/calibration.py) estimates camera intrinsics and stereo extrinsics, then builds rectification maps.
- [Stereo matching](stereo/inference.py) selects [SGBM](stereo/sgbm.py) or [Fast-FoundationStereo](stereo/fast_stereo.py). [Reprojection](stereo/reconstruction.py) maps disparities into 3D using the calibrated Q matrix.
- [Keyframe selection](stereo/keyframes.py) checks foreground quality and local alignment. [Multiview reconstruction](stereo/multiview.py) optimizes camera poses and generates a mesh with Open3D.

This project follows the [Binocular Stereo assignment](https://cslinzhang.github.io/home/CV/Projects/binocular-stereo.htm). The external model and weights are distributed separately under their upstream terms.
