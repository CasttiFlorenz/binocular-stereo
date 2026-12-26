# Remote GPU inference over SSH

The Windows client captures and rectifies stereo images. A Linux service receives the resized image pair and returns a float32 disparity map. The client computes depth, renders previews, and performs multiview registration, fusion, and meshing. The server requires neither a camera nor a graphical session.

## Start the Linux service

Use the same project revision on both machines. From the project root on Linux, create an environment with a CUDA build compatible with the host driver. The following example uses CUDA 12.4.

```bash
conda create -n stereo python=3.10 -y
conda activate stereo
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-server.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Confirm that CUDA is available. The server requirements use headless OpenCV. Install the [model source and checkpoint](../README.md#fast-foundationstereo) on this host using Linux paths. To verify the configured paths and serve requests on GPU 0, run

```bash
python -c "from stereo.fast_stereo import model_paths; r,w=model_paths(); print((r/'core/foundation_stereo.py').is_file(), w.is_file())"
CUDA_VISIBLE_DEVICES=0 python -m stereo.server --port 8765
```

Keep the service running. From another Linux terminal, run `curl http://127.0.0.1:8765/health`. A response with `"protocol": 1` and `"status": "ready"` confirms the HTTP service is reachable. The first inference request loads the checkpoint and exercises the GPU.

## Connect the desktop client

Run the following in Windows Command Prompt after replacing the SSH port, user, and host placeholders. Keep the terminal open throughout the session.

```cmd
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 -p <SSH_PORT> <SSH_USER>@<SSH_HOST>
```

The first port is local. If it is unavailable, use `-L 127.0.0.1:18765:127.0.0.1:8765` and enter `http://127.0.0.1:18765` in the client. The server remains bound to loopback.

In tab 04, select Fast-FoundationStereo, choose the server location, and enter the forwarded URL. Test the connection, then run a calibrated pair with PyTorch at 1/3 scale. Check the reported backend and GPU. The backend selection applies to the server. A failed request leaves the remote setting in place.

## Optional acceleration

Run these commands on the inference host from the project root. They work for local GPU inference as well. Install the optional dependencies after CUDA PyTorch.

```sh
python -m pip install -r requirements-acceleration.txt --extra-index-url https://pypi.nvidia.com
```

Use a [single-frame export](../README.md#data-and-units) containing rectified `left.png`, `right.png`, and a matching `calibration.npz`. Replace `<PAIR_DIR>` with that directory on the inference host. The examples use images already at inference resolution and a near limit of 0.3 m.

| Backend | Preparation |
| --- | --- |
| PyTorch | Runs eagerly with the model checkpoint. |
| `torch.compile` | Select explicitly for an initial compile, or run the validation tool below to enable automatic selection. |
| TensorRT | Build and validate an engine on the target GPU for the chosen input shape and disparity range. |
| Automatic | Tries a validated compile profile first, then a matching validated engine, then eager PyTorch. |

Run the command for the desired backend.

```sh
python scripts/prepare_compile.py --pair "<PAIR_DIR>" --calibration "<PAIR_DIR>/calibration.npz" --scale 1 --near 0.3
```

```sh
python scripts/build_acceleration.py --pair "<PAIR_DIR>" --calibration "<PAIR_DIR>/calibration.npz" --scale 1 --near 0.3
```

For full-resolution rectified inputs, set `--scale` to the desired processing ratio. Match the near limit to the application because it affects the disparity search range. The TensorRT builder accepts `--optimization-level` from 0 to 5 and requires `--force` to replace an engine.

The tools compare predictions with eager PyTorch. Keep `.torch_cache/compile_ready.json` and `engines/` on the host that generated them. Restart the service after preparation. First-time compilation may take several minutes. The client timeout defaults to 300 seconds and can be increased to 600 seconds.

## Interpret timing and errors

Compare several frames after warm-up. The client keeps the latest camera frame and sends one request at a time. Larger image pairs increase both bandwidth and GPU memory requirements.

- **HTTP round trip** includes server processing. Subtracting server processing gives an estimate that still includes protocol overhead, scheduling, and tunneling.
- **Server inference** includes worker communication and any model initialization. The GPU interval uses CUDA events around the model call. These intervals overlap.
- **Qt submission** covers preview conversion and widget updates. Sensor exposure, driver buffering, and physical screen refresh fall outside that measurement.
- **HTTP 429** means another request is running. The server does not queue frames. A client timeout can leave the current inference running until it completes.
- **GPU memory exhaustion** ends the inference worker. Lower the scale or increase the near limit before retrying. The service starts a new worker on the next request.
