"""Run Fast-FoundationStereo on full image pairs."""

import importlib
import json
import math
import os
import sys
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from .acceleration import TensorRTRunner, artifact_paths, compile_profile_path, weight_hash

SCALE = 1 / 3
ITERATIONS = 8
_engine = None
_engine_lock = Lock()


def model_paths():
    root = Path(__file__).resolve().parents[1]
    settings_path = root / "config.local.json"
    settings = {}
    if settings_path.is_file():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise ValueError("Cannot read config.local.json. Check the JSON syntax.") from error
        if not isinstance(settings, dict):
            raise ValueError("config.local.json must contain a JSON object.")
    repo = Path(
        os.environ.get("FFS_REPO")
        or settings.get("ffs_repo")
        or root / "third_party" / "Fast-FoundationStereo"
    ).expanduser()
    if not repo.is_absolute():
        repo = root / repo
    repo = repo.resolve()
    weights = Path(
        os.environ.get("FFS_WEIGHTS")
        or settings.get("ffs_weights")
        or repo / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"
    ).expanduser()
    if not weights.is_absolute():
        weights = root / weights
    weights = weights.resolve()
    return repo, weights


def disparity_limit(q, near, width):
    """Compute the disparity search range in pixels from Q and the near limit in millimeters."""
    denominator = near * q[3, 2] - q[2, 2]
    if near <= 0 or abs(denominator) < 1e-12:
        raise ValueError("Invalid minimum depth or Q matrix.")
    disparity = (q[2, 3] - near * q[3, 3]) / denominator
    if not np.isfinite(disparity) or disparity <= 0:
        raise ValueError("Expected positive disparity. Check camera order and calibration.")
    search = max(64, math.ceil((disparity + 16) / 32) * 32)
    if search >= width:
        raise ValueError("Disparity exceeds image width. Increase the near limit.")
    return search


def prepare_disparity_embeddings(network, search):
    """Extend the fixed sinusoidal encoding along the disparity axis without changing existing values."""
    import torch

    required = math.ceil(search / 16)
    for module in network.modules():
        if type(module).__name__ != "CostVolumeDisparityAttention":
            continue
        embedding = module.pos_embed0
        original = embedding.pe
        if original.shape[1] >= required:
            continue
        channels = original.shape[2]
        position = torch.arange(required, dtype=torch.float32, device=original.device)[:, None]
        frequency = (
            torch.arange(0, channels, 2, dtype=torch.float32, device=original.device)
            * (-math.log(10000.0) / channels)
        ).exp()[None]
        table = torch.zeros((1, required, channels), device=original.device, dtype=torch.float32)
        table[0, :, 0::2] = torch.sin(position * frequency)
        table[0, :, 1::2] = torch.cos(position * frequency[:, : channels // 2])
        table = table.to(original.dtype)
        table[:, : original.shape[1]] = original
        embedding.pe = table


class FastStereoEngine:
    def __init__(self):
        self.network = None
        self.lock = Lock()
        self.last_info = {}
        self.backend = os.environ.get("FFS_BACKEND", "auto").lower()
        if self.backend not in {"auto", "torch", "compile", "tensorrt"}:
            raise ValueError("Set FFS_BACKEND to auto, torch, compile, or tensorrt.")
        self.trt_runner = None
        self.trt_key = None

    def _load(self, signature):
        if self.network is not None:
            return
        repo, weights = model_paths()
        if not (repo / "core" / "foundation_stereo.py").is_file() or not weights.is_file():
            raise ValueError(
                f"Fast-FoundationStereo source or weights missing. Checked {repo} and {weights}. "
                "Set FFS_REPO and FFS_WEIGHTS."
            )
        profile = {}
        if self.backend == "auto" and compile_profile_path().is_file():
            try:
                profile = json.loads(compile_profile_path().read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        compiling = self.backend == "compile" or (
            self.backend == "auto"
            and profile.get("validated") is True
            and profile.get("signature") == list(signature)
        )
        cache = Path(__file__).resolve().parents[1] / ".torch_cache"
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache))
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
        if compiling:
            # PyTorch 2.6 treats any nonempty value, including "0", as disabling compilation.
            os.environ.pop("TORCH_COMPILE_DISABLE", None)
            os.environ.pop("TORCHDYNAMO_DISABLE", None)
            # Avoid Triton cache rename conflicts on Windows with PyTorch 2.6.
            os.environ["TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE"] = "0"
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        else:
            os.environ["TORCH_COMPILE_DISABLE"] = "1"
        try:
            import torch
        except ImportError as error:
            raise ValueError("Use a Python environment with CUDA-enabled PyTorch.") from error
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Check PyTorch and the GPU driver.")
        if self.backend == "auto" and compiling:
            compiling = (
                profile.get("weights_sha256") == weight_hash(weights)
                and profile.get("torch_version") == torch.__version__
                and profile.get("gpu") == torch.cuda.get_device_name(0)
            )
        # Import Dynamo explicitly so initialization does not depend on other packages.
        try:
            dynamo_config = importlib.import_module("torch._dynamo.config")
        except ImportError as error:
            raise RuntimeError(
                f"PyTorch {torch.__version__} could not load Dynamo. Check the installation against version 2.6.0."
            ) from error
        dynamo_config.disable = not compiling
        self.compiling = compiling
        sys.path.insert(0, str(repo))
        importlib.import_module("core.foundation_stereo")
        utilities = importlib.import_module("core.utils.utils")
        # The checkpoint contains a pickled model. Load only trusted weights.
        network = torch.load(weights, map_location="cpu", weights_only=False)
        if not isinstance(network, torch.nn.Module):
            raise ValueError("Select the full model_best_bp2_serialize.pth checkpoint.")
        network.args.valid_iters = ITERATIONS
        prepare_disparity_embeddings(network, signature[2])
        self.network = network.cuda().eval()
        if compiling:
            try:
                importlib.import_module("triton")
            except ImportError as error:
                raise ValueError(
                    "Triton is missing. Install requirements-acceleration.txt for torch.compile."
                ) from error
            if dynamo_config.disable:
                raise RuntimeError(
                    "An environment variable disables torch.compile. Enable it and restart the process."
                )
            self.forward = torch.compile(self.network.forward, dynamic=False, fullgraph=False)
        else:
            self.forward = self.network.forward
        self.padder_type = utilities.InputPadder
        self.repo, self.weights = repo, weights

    def compute(self, left, right, q, near):
        import cv2 as cv

        with self.lock:
            search = disparity_limit(q, near, left.shape[1])
            height, width = left.shape[:2]
            signature = ((width + 31) // 32 * 32, (height + 31) // 32 * 32, search, ITERATIONS)
            load_start = perf_counter()
            self._load(signature)
            load_ms = (perf_counter() - load_start) * 1000
            import torch

            self.network.args.max_disp = search
            prepare_disparity_embeddings(self.network, search)
            start = perf_counter()
            try:
                tensors = [
                    torch.from_numpy(cv.cvtColor(image, cv.COLOR_BGR2RGB).copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .cuda()
                    .float()
                    for image in (left, right)
                ]
                padder = self.padder_type(tensors[0].shape, divis_by=32, force_square=False)
                a, b = padder.pad(*tensors)
                padded_height, padded_width = a.shape[-2:]
                plan, metadata = artifact_paths(
                    self.weights, padded_width, padded_height, search, ITERATIONS
                )
                ready = False
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                if plan.is_file() and metadata.is_file():
                    try:
                        ready = (
                            json.loads(metadata.read_text(encoding="utf-8")).get("validated")
                            is True
                        )
                    except (ValueError, OSError):
                        pass
                # Prefer a validated compile profile over a matching TensorRT engine in auto mode.
                use_trt = self.backend == "tensorrt" or (
                    self.backend == "auto" and ready and not self.compiling
                )
                if use_trt:
                    if not plan.is_file() or not metadata.is_file():
                        raise ValueError(
                            "No matching TensorRT engine. Run scripts/build_acceleration.py first."
                        )
                    key = (str(plan), plan.stat().st_mtime_ns)
                    if self.trt_key != key:
                        self.trt_runner = TensorRTRunner(
                            plan,
                            metadata,
                            self.weights,
                            padded_width,
                            padded_height,
                            search,
                            ITERATIONS,
                        )
                        self.trt_key = key
                    mean = a.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
                    std = a.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
                    normalized_a, normalized_b = (a - mean) / std, (b - mean) / std
                    gpu_start.record()
                    predicted = self.trt_runner(normalized_a, normalized_b)
                    actual_backend = "tensorrt"
                else:
                    gpu_start.record()
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                        predicted = self.forward(
                            a, b, iters=ITERATIONS, test_mode=True, optimize_build_volume="pytorch1"
                        )
                    actual_backend = "torch.compile" if self.compiling else "pytorch"
                gpu_end.record()
                disparity = padder.unpad(predicted.float())[0, 0].cpu().numpy().copy()
                self.last_info = dict(
                    method="Fast-FoundationStereo",
                    scale=getattr(self, "scale", SCALE),
                    iterations=ITERATIONS,
                    max_disp=search,
                    weights=str(self.weights),
                    repo=str(self.repo),
                    input_size=list(left.shape[1::-1]),
                    tiling=False,
                    backend=actual_backend,
                    processing_ms=(perf_counter() - start) * 1000,
                    model_load_ms=load_ms,
                    model_gpu_ms=gpu_start.elapsed_time(gpu_end),
                    gpu=torch.cuda.get_device_name(0),
                )
                if actual_backend == "torch.compile":
                    self.last_info["compiled_graphs"] = int(
                        torch._dynamo.utils.counters["stats"]["unique_graphs"]
                    )
                return disparity
            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise
                self.network = None
                self.forward = None
                self.trt_runner = self.trt_key = None
                torch.cuda.empty_cache()
                raise RuntimeError(
                    "Fast-FoundationStereo ran out of memory during full-frame inference. "
                    "Free GPU memory or reduce the depth scale."
                ) from error


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FastStereoEngine()
        return _engine
