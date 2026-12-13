"""在目标机器预编译模型并校验视差，生成 auto 使用的本机配置。"""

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
    parser.add_argument("--pair", type=Path, help="包含已校正 left.png、right.png 的目录")
    parser.add_argument("--calibration", type=Path, help="与输入图像尺寸匹配的 calibration.npz")
    parser.add_argument(
        "--scale", type=float, default=1 / 3, help="相对于输入图像的缩放比例；已处理的图像可使用 1"
    )
    parser.add_argument("--near", type=float, default=0.3, help="最近距离，单位米")
    parser.add_argument("--worker", choices=["torch", "compile"], help=argparse.SUPPRESS)
    parser.add_argument("--input", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.input, args.output)
        return
    if args.pair is None or args.calibration is None:
        parser.error("必须提供 --pair 和 --calibration。")
    if not 0 < args.scale <= 1 or not 0.1 <= args.near < 50:
        parser.error("要求 0 < scale ≤ 1 且 0.1 ≤ near < 50 m。")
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
    # 两种执行方式分别启动进程，避免共享 CUDA 状态或同时占用模型显存。
    with TemporaryDirectory(prefix="prepare-", dir=target.parent) as directory:
        directory = Path(directory)
        source = directory / "input.npz"
        np.savez(source, left=images[0], right=images[1], q=model["q"], near=args.near * 1000)
        results = {}
        for backend in ("torch", "compile"):
            print(f"正在准备 {backend}；首次编译可能需要数分钟。", flush=True)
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
                raise ValueError(f"两次执行配置不一致：{key}")
        if info.get("compiled_graphs", 0) < 1 or not np.isfinite(candidate).all():
            raise ValueError("未实际编译模型或输出存在非有限值，未启用配置。")
        mask = (reference > 0) & (reference <= np.arange(reference.shape[1])[None, :])
        if not mask.any():
            raise ValueError("没有可用于比较的有效视差，未启用配置。")
        median, p95 = np.percentile(np.abs(reference[mask] - candidate[mask]), [50, 95])
        if median > 0.25 or p95 > 1:
            raise ValueError(f"输出差异超限：中位数 {median:.4f}，P95 {p95:.4f} 像素。")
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
            f"已生成本机验证配置：{target}。请重启服务；仅匹配该签名的 auto 请求采用 compile。",
            flush=True,
        )


if __name__ == "__main__":
    main()
