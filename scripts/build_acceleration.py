"""Export Fast-FoundationStereo and validate an FP16 TensorRT engine on the target GPU."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        type=Path,
        required=True,
        help="Directory containing rectified left.png and right.png",
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--scale",
        type=float,
        default=1 / 3,
        help="Input scale factor (use 1 for images already at inference size)",
    )
    parser.add_argument("--near", type=float, default=0.3, help="Minimum depth in meters")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--optimization-level",
        type=int,
        choices=range(6),
        default=0,
        help="TensorRT optimization level (0 to 5). Use 0 for the fastest build.",
    )
    args = parser.parse_args()
    if not 0 < args.scale <= 1 or not 0.1 <= args.near < 50:
        parser.error("Expected 0 < scale <= 1 and 0.1 <= near < 50 m.")
    os.environ["FFS_BACKEND"] = "torch"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".torch_cache" / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".torch_cache"))
    import numpy as np
    import tensorrt as trt
    import torch

    from stereo import core
    from stereo.acceleration import TensorRTRunner, artifact_paths, weight_hash
    from stereo.fast_stereo import ITERATIONS, disparity_limit, model_paths

    repo, weights = model_paths()
    calibration = args.calibration or args.pair / "calibration.npz"
    with np.load(calibration) as stored:
        original = dict(stored)
    images, model = core.prepare_depth(
        [core.read(args.pair / name) for name in ("left.png", "right.png")], original, args.scale
    )
    height, width = images[0].shape[:2]
    padded_height, padded_width = (height + 31) // 32 * 32, (width + 31) // 32 * 32
    search = disparity_limit(model["q"], args.near * 1000, width)
    plan, metadata_path = artifact_paths(weights, padded_width, padded_height, search, ITERATIONS)
    if plan.exists() and not args.force:
        raise FileExistsError(f"{plan} already exists. Pass --force to rebuild it.")
    plan.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        schema=1,
        weights_sha256=weight_hash(weights),
        weights=str(weights),
        width=padded_width,
        height=padded_height,
        max_disp=search,
        iterations=ITERATIONS,
        gpu=torch.cuda.get_device_name(0),
        tensorrt_version=trt.__version__,
        normalization="imagenet_rgb_0_255",
        precision="fp16",
        validated=False,
        scale=args.scale,
    )
    metadata["builder_optimization_level"] = args.optimization_level
    previous = {}
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    onnx_path = plan.with_suffix(".onnx")
    if (
        not onnx_path.exists()
        or args.force
        or previous.get("weights_sha256") != metadata["weights_sha256"]
    ):
        print("Exporting official checkpoint to ONNX...", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(repo / "scripts/make_single_onnx.py"),
                "--model_dir",
                str(weights),
                "--save_path",
                str(plan.parent),
                "--height",
                str(padded_height),
                "--width",
                str(padded_width),
                "--valid_iters",
                str(ITERATIONS),
                "--max_disp",
                str(search),
                "--onnx_name",
                plan.stem,
            ],
            check=True,
            cwd=repo,
        )

    print("Building TensorRT FP16 engine on this GPU; this can take several minutes...", flush=True)
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse(onnx_path.read_bytes()):
        raise RuntimeError(
            "\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors))
        )
    config = builder.create_builder_config()
    config.builder_optimization_level = args.optimization_level

    class Progress(trt.IProgressMonitor):
        def __init__(self):
            super().__init__()
            self.last_update = monotonic()

        def phase_start(self, phase_name, parent_phase, num_steps):
            pass

        def step_complete(self, phase_name, step):
            if monotonic() - self.last_update > 30:
                print(f"TensorRT: {phase_name}, step {step}", flush=True)
                self.last_update = monotonic()
            return True

        def phase_finish(self, phase_name):
            pass

    progress = Progress()
    config.progress_monitor = progress
    timing_path = plan.with_suffix(".timing")
    timing_cache = config.create_timing_cache(
        timing_path.read_bytes() if timing_path.exists() else b""
    )
    config.set_timing_cache(timing_cache, ignore_mismatch=False)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    # Keep softmax reductions in FP32 to limit rounding error.
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.type == trt.LayerType.SOFTMAX:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build failed. Engine disabled.")
    timing_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    temporary = plan.with_suffix(".partial")
    temporary.write_bytes(bytes(serialized))
    temporary.replace(plan)
    del serialized, onnx_parser, config, network, builder

    print("Validating disparity against the same PyTorch checkpoint...", flush=True)
    from stereo.fast_stereo import get_engine

    engine = get_engine()
    reference = engine.compute(*images, model["q"], args.near * 1000)
    tensors = [
        torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).unsqueeze(0).cuda().float()
        for image in images
    ]
    padder = engine.padder_type(tensors[0].shape, divis_by=32, force_square=False)
    left, right = padder.pad(*tensors)
    mean = left.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = left.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    runner = TensorRTRunner(
        plan,
        metadata_path,
        weights,
        padded_width,
        padded_height,
        search,
        ITERATIONS,
        require_validated=False,
    )
    output = runner((left - mean) / std, (right - mean) / std)
    candidate = padder.unpad(output.float())[0, 0].cpu().numpy().copy()
    overlap = (reference > 0) & (reference <= np.arange(width)[None, :])
    if not overlap.any() or not np.isfinite(candidate).all():
        raise RuntimeError("TensorRT returned nonfinite values. Engine disabled.")
    difference = np.abs(candidate[overlap] - reference[overlap])
    comparison = dict(
        median_abs_disparity_px=float(np.median(difference)),
        p95_abs_disparity_px=float(np.percentile(difference, 95)),
        fraction_over_2px=float(np.mean(difference > 2)),
        samples=int(overlap.sum()),
    )
    passed = (
        comparison["median_abs_disparity_px"] <= 0.25
        and comparison["p95_abs_disparity_px"] <= 1.0
        and comparison["fraction_over_2px"] <= 0.05
    )
    metadata.update(validated=passed, validation=comparison)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    if not passed:
        raise RuntimeError(
            "TensorRT error exceeds tolerance. Diagnostics saved and engine disabled."
        )
    print(f"Validated engine: {plan}", flush=True)


if __name__ == "__main__":
    main()
