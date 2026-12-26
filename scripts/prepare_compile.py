"""Validate compiled disparity predictions and save a profile for automatic backend selection."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_worker(backend, source, output):
    os.environ["FFS_BACKEND"] = backend
    import numpy as np

    from stereo.acceleration import weight_hash
    from stereo.fast_stereo import get_engine

    with np.load(source, allow_pickle=False) as stored:
        data = dict(stored)
    engine = get_engine()
    samples = []
    for index in range(5):
        start = perf_counter()
        disparity = engine.compute(data["left"], data["right"], data["q"], float(data["near"]))
        if index >= 2:
            samples.append((perf_counter() - start) * 1000)
    import torch

    info = dict(
        engine.last_info,
        median_ms=float(np.median(samples)),
        weights_sha256=weight_hash(engine.weights),
        torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    np.savez(output, disparity=disparity, info=np.array(json.dumps(info)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", type=Path, help="Directory containing rectified left.png and right.png"
    )
    parser.add_argument(
        "--calibration", type=Path, help="Calibration NPZ matching the rectified input size"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1 / 3,
        help="Input scale factor (use 1 for images already at inference size)",
    )
    parser.add_argument("--near", type=float, default=0.3, help="Minimum depth in meters")
    parser.add_argument("--worker", choices=["torch", "compile"], help=argparse.SUPPRESS)
    parser.add_argument("--input", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.input, args.output)
        return
    if args.pair is None or args.calibration is None:
        parser.error("Both --pair and --calibration are required.")
    if not 0 < args.scale <= 1 or not 0.1 <= args.near < 50:
        parser.error("Expected 0 < scale <= 1 and 0.1 <= near < 50 m.")
    import numpy as np

    from stereo import core
    from stereo.acceleration import compile_profile_path

    with np.load(args.calibration, allow_pickle=False) as stored:
        model = dict(stored)
    images, model = core.prepare_depth(
        [core.read(args.pair / name) for name in ("left.png", "right.png")], model, args.scale
    )
    target = compile_profile_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Run each backend separately to isolate CUDA state and avoid keeping two models in memory.
    with TemporaryDirectory(prefix="prepare-", dir=target.parent) as directory:
        directory = Path(directory)
        source = directory / "input.npz"
        np.savez(source, left=images[0], right=images[1], q=model["q"], near=args.near * 1000)
        results = {}
        for backend in ("torch", "compile"):
            print(
                f"Preparing {backend}. The first compilation may take several minutes.", flush=True
            )
            output = directory / f"{backend}.npz"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker",
                    backend,
                    "--input",
                    str(source),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            with np.load(output, allow_pickle=False) as stored:
                results[backend] = (
                    stored["disparity"].copy(),
                    json.loads(str(stored["info"].item())),
                )
        reference, reference_info = results["torch"]
        candidate, info = results["compile"]
        for key in (
            "weights_sha256",
            "input_size",
            "max_disp",
            "iterations",
            "gpu",
            "torch_version",
        ):
            if reference_info[key] != info[key]:
                raise ValueError(f"Backend configurations differ for {key}")
        if info.get("compiled_graphs", 0) < 1 or not np.isfinite(candidate).all():
            raise ValueError("Validation failed. Check compilation and output finiteness.")
        mask = (reference > 0) & (reference <= np.arange(reference.shape[1])[None, :])
        if not mask.any():
            raise ValueError("No valid disparities available for comparison. Profile disabled.")
        median, p95 = np.percentile(np.abs(reference[mask] - candidate[mask]), [50, 95])
        if median > 0.25 or p95 > 1:
            raise ValueError(
                f"Disparity error exceeds tolerance (median {median:.4f} px, P95 {p95:.4f} px)."
            )
        width, height = info["input_size"]
        profile = dict(
            validated=True,
            weights_sha256=info["weights_sha256"],
            torch_version=info["torch_version"],
            gpu=info["gpu"],
            signature=[
                (width + 31) // 32 * 32,
                (height + 31) // 32 * 32,
                info["max_disp"],
                info["iterations"],
            ],
            median_abs_disparity_px=float(median),
            p95_abs_disparity_px=float(p95),
            pytorch_median_ms=reference_info["median_ms"],
            compile_median_ms=info["median_ms"],
        )
        temporary = target.with_suffix(".partial")
        temporary.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        temporary.replace(target)
        print(json.dumps(profile, indent=2), flush=True)
        print(
            f"Saved {target}. Restart the service to enable compilation for matching requests.",
            flush=True,
        )


if __name__ == "__main__":
    main()
