# Guided capture and object reconstruction

Use tab 06 to collect a sequence of overlapping stereo views of a rigid object. Tab 07 combines the accepted views into one model. Keep the object still, use diffuse lighting, and move the camera slowly enough to retain visible surface detail between views.

## Live keyframes

1. In tab 04, select the matcher, inference location, scale, and depth range. Include the entire object in the depth range.
2. In tab 06, create a scan, select live matching, and open the camera. Keep the object visible in both images.
3. Mark the target on the rectified left image. Paint green strokes inside the object and blue strokes on nearby background surfaces. GrabCut estimates the boundary from these samples.
4. Leave automatic saving enabled or disable it to save approved frames manually. Wait for the first accepted view before moving.
5. Move in small steps around the object. If matching fails, return toward the last accepted viewpoint until common features reappear. Stop capture and wait for pending writes before opening tab 07.

The first accepted frame establishes a reference. Each later frame must align with one of the last three saved views. A change below both 4 degrees and 15 mm is treated as a duplicate. The default limit is 80 keyframes per sequence, adjustable from 3 to 300.

The strokes stay at fixed image coordinates. If the object shifts substantially, mark it again. The sharpness threshold (default 20) measures Laplacian variance inside the mask. Its value depends on texture and image resolution. Passing a local check cannot guarantee full coverage or prevent drift.

## Record stereo video

Choose video mode in tab 06. Leave recording-only mode enabled to keep depth inference off during capture. Start with a short test clip and check the dropped-frame count before recording a full pass.

| Setting | Default | Effect |
| --- | --- | --- |
| Codec | MJPG | Lossy compression reduces storage. FFV1 preserves image samples at a higher storage cost. |
| Recording rate | 5 FPS | Limits how often a full-resolution frame enters the encoder. Adjustable from 1 to 30 FPS. |
| File limit | 512 MB | Stops recording near the threshold. Buffered writes can increase the final size. |
| Duration | 5 minutes | Includes time spent paused. |
| Import interval | 0.5 s | Controls offline candidate selection only. |

Start with the target centered and sharp. Pause when the target leaves the image. Resume at a viewpoint that overlaps the last recorded view. During a pause, the preview stays active and queued frames finish writing. Recording stops automatically if free disk space falls below 512 MB.

After stopping, wait for the save confirmation. Keep the three files in `captures/videos/video_*/` together.

- `stereo.avi` stores the left eye followed by the right eye in each frame. Two 1920 × 1080 images produce one 3840 × 1080 frame.
- `calibration.npz` describes the original per-eye resolution.
- `video.json` records capture times, frame counts, encoder drops, and the stop reason. Playback at the nominal frame rate can differ from elapsed capture time.

## Select frames offline

Close the camera, set the candidate interval, and import the video in tab 06. Mark the target on the first frame. The importer uses the adjacent calibration file when available and otherwise uses the active calibration. External AVI, MKV, or MP4 files must contain synchronized side-by-side images at the original resolution, without cropping or overlays.

The importer samples by capture timestamp when available and otherwise uses the container frame rate. It checks segmentation and sharpness before computing depth. Each accepted frame must also pass the live registration checks. The scan directory contains `video_selection.json` with the decision for each candidate. Cancellation takes effect between candidates and preserves saved frames.

## Register and inspect

Tab 07 requires at least three complete stereo pairs. More views are usually needed to cover a whole object. The initial depth settings come from tab 04. Cached results must match the calibration, scale, depth range, and algorithm. Disable cache reuse to choose independent settings or recompute after changing model weights.

SIFT descriptors identify candidate correspondences. RANSAC estimates a rigid transform from their 3D coordinates, and point-to-plane ICP refines it. The pose graph links nearby views and attempts loop closure against the first frame. Each pose in `poses.json` maps a view into the first camera's coordinate system.

The voxel size controls point density, registration tolerance, and the radii used for ball pivoting. Smaller voxels retain more detail and noise. The value does not specify measurement accuracy. Inspect `cloud_m.ply` for duplicated surfaces and background fragments before checking `mesh_m.ply` for gaps or unwanted triangles. If views fail to connect, capture intermediate angles with shared texture.
