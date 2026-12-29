# Guided capture and object reconstruction

Use tab 06 to collect a sequence of overlapping stereo views of a rigid object. Tab 07 combines the accepted views into one model. Keep the object still, use diffuse lighting, and move the camera slowly enough to retain visible surface detail between views.

## Live keyframes

1. In tab 04, select the matcher, inference location, scale, and depth range. Include the entire object in the depth range.
2. In tab 06, create a scan, select live matching, and open the camera. Keep the object visible in both images.
3. Mark the target on the rectified left image. Paint green strokes inside the object and blue strokes on nearby background surfaces. GrabCut estimates the boundary from these samples.
4. Leave automatic saving enabled or disable it to save approved frames manually. Wait for the first accepted view before moving.
5. Move in small steps around the object. If matching fails, return toward the last accepted viewpoint until common features reappear. Stop capture and wait for pending writes before opening tab 07.

## Tracking and registration

Tabs 06 and 07 share **Track using** and **Match tolerance**. Select a mode before marking the target or importing video. Reopening a scan restores its capture settings.

- **Object only** tracks features within the mask. Choose this for a turntable or a moving object. The default tolerance is 9 mm.
- **Static scene** uses all valid scene depths for alignment and only masked points for fusion. Move the camera around a stationary object. The default tolerance is 60 mm. Moving backgrounds can cause false matches.

The tolerance limits the 3D residual for RANSAC and ICP. Reduce it if surfaces appear duplicated. Increase it cautiously if nearby views fail to match. After the first frame, the selector checks the three latest views. Static scene mode can also recover against the first view and up to four older anchors spaced ten accepted views apart. Changes below both 4 degrees and 15 mm (100 mm for static scenes) count as duplicates.

The strokes stay at fixed image coordinates. If the object shifts substantially, mark it again. The sharpness threshold (default 20) measures Laplacian variance inside the mask. Its value depends on texture and image resolution. Passing a local check cannot guarantee full coverage or prevent drift.

## Tabletop Reconstruction

Select **Tabletop Reconstruction** in tab 06. Place one stationary object on a light rectangular sheet over a darker flat surface. Keep the camera upright at an oblique angle. Show the entire object and at least one long edge of the sheet.

- Include the closest surface and the mat in the depth range shared with tab 04. For an object about 30 cm away, try 0.18 to 1.60 m at one-third scale.
- Live capture and video import automatically separate the object from the plane. Move around it in steps of 5 to 15 degrees. Gaps above 45 degrees can cause incorrect rotations because the sheet axes repeat every quarter turn.
- Finish with overlapping views of the starting side. Tab 07 refines the initial poses with multi-scale ICP and attempts loop closure. Start with a 3 mm match tolerance and 1 mm fusion voxel for small objects.

Automatic segmentation can fail with clutter, a bright background, a cropped mat or a thin object. The underside remains unobserved.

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

Close the camera, set the candidate interval, and import the video in tab 06. For Object only and Static scene, mark the target on the first frame. The importer uses the adjacent calibration file when available and otherwise uses the active calibration. External AVI, MKV, or MP4 files must contain synchronized side-by-side images at the original resolution, without cropping or overlays.

The default limit is 80 keyframes (3–300). For static scenes and tabletop scans with known video length, the importer spreads the available slots across the clip. Raise the limit if adjacent views no longer overlap. The importer samples by capture timestamp when available and otherwise uses the container frame rate. It checks segmentation and sharpness before computing depth. Each accepted frame must also pass the live registration checks. The scan directory contains `video_selection.json` with the decision for each candidate. Cancellation takes effect between candidates and preserves saved frames.

## Register and inspect

Tab 07 requires at least three complete stereo pairs. More views are usually needed to cover a whole object. The initial depth settings come from tab 04. Cached results must match the calibration, scale, depth range, and algorithm. Disable cache reuse to choose independent settings or recompute after changing model weights.

In Object only and Static scene modes, SIFT descriptors identify candidate correspondences. RANSAC estimates a rigid transform from their 3D coordinates, and point-to-plane ICP refines it. The pose graph links nearby views and attempts loop closure against the first frame. Each pose in `poses.json` maps a view into the first camera's coordinate system.

The voxel size controls output point density and the radii used for ball pivoting. Smaller voxels retain more detail and noise. The value does not specify measurement accuracy. Inspect `cloud_m.ply` for duplicated surfaces and background fragments before checking `mesh_m.ply` for gaps or unwanted triangles. If views fail to connect, capture intermediate angles with shared texture.

## Surface methods

All three modes offer **Ball Pivoting** and **TSDF Fusion** in tab 07. Ball pivoting connects nearby oriented samples. TSDF fusion accumulates signed distances along camera rays, extracts the zero crossing with marching cubes, and colors the surface from nearby measurements. Tabletop TSDF retains the largest connected surface. The TSDF point cloud contains the mesh vertices. Increase the voxel size if the grid exceeds the memory limit.
