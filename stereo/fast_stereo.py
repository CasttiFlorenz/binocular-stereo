"""加载 Fast-FoundationStereo 模型并执行完整图像推理。"""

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
            raise ValueError("无法读取 config.local.json，请检查配置文件格式。") from error
        if not isinstance(settings, dict):
            raise ValueError("config.local.json 必须是 JSON 对象。")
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
    """根据处理分辨率的 Q 矩阵和毫米深度推导视差搜索范围。"""
    denominator = near * q[3, 2] - q[2, 2]
    if near <= 0 or abs(denominator) < 1e-12:
        raise ValueError("无效的深度下限或 Q 矩阵。")
    disparity = (q[2, 3] - near * q[3, 3]) / denominator
    if not np.isfinite(disparity) or disparity <= 0:
        raise ValueError("标定参数不支持正视差，请检查左右目顺序。")
    search = max(64, math.ceil((disparity + 16) / 32) * 32)
    if search >= width:
        raise ValueError("最近距离对应的视差超过画面宽度，请增大最近距离。")
    return search


def prepare_disparity_embeddings(network, search):
    """扩展视差轴的固定正弦编码，保留权重内已有前缀，不插值或修改学习参数。"""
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
            raise ValueError("FFS_BACKEND 必须为 auto、torch、compile 或 tensorrt。")
        self.trt_runner = None
        self.trt_key = None

    def _load(self, signature):
        if self.network is not None:
            return
        repo, weights = model_paths()
        if not (repo / "core" / "foundation_stereo.py").is_file() or not weights.is_file():
            raise ValueError(
                f"找不到 Fast-FoundationStereo 代码或权重：{repo}；{weights}。"
                "请设置 FFS_REPO、FFS_WEIGHTS。"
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
            # PyTorch 2.6 会把非空字符串（包括 "0"）视为禁用编译。
            os.environ.pop("TORCH_COMPILE_DISABLE", None)
            os.environ.pop("TORCHDYNAMO_DISABLE", None)
            # 避免 PyTorch 2.6 在 Windows 上重命名 Triton 缓存时发生冲突。
            os.environ["TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE"] = "0"
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        else:
            os.environ["TORCH_COMPILE_DISABLE"] = "1"
        try:
            import torch
        except ImportError as error:
            raise ValueError("请使用安装了 CUDA PyTorch 的 Python 环境启动。") from error
        if not torch.cuda.is_available():
            raise ValueError("当前环境无法使用 CUDA，请检查 PyTorch 和显卡驱动。")
        if self.backend == "auto" and compiling:
            compiling = (
                profile.get("weights_sha256") == weight_hash(weights)
                and profile.get("torch_version") == torch.__version__
                and profile.get("gpu") == torch.cuda.get_device_name(0)
            )
        # 显式导入子模块，避免依赖其他库预先把 Dynamo 挂载到 torch 命名空间。
        try:
            dynamo_config = importlib.import_module("torch._dynamo.config")
        except ImportError as error:
            raise RuntimeError(
                f"当前 PyTorch {torch.__version__} 无法加载 Dynamo，请检查服务器的 PyTorch 安装；项目基线为 2.6.0。"
            ) from error
        dynamo_config.disable = not compiling
        self.compiling = compiling
        sys.path.insert(0, str(repo))
        importlib.import_module("core.foundation_stereo")
        utilities = importlib.import_module("core.utils.utils")
        # 完整序列化权重包含模型对象，仅加载可信官方来源的文件。
        network = torch.load(weights, map_location="cpu", weights_only=False)
        if not isinstance(network, torch.nn.Module):
            raise ValueError("请选择官方 model_best_bp2_serialize.pth 完整模型权重。")
        network.args.valid_iters = ITERATIONS
        prepare_disparity_embeddings(network, signature[2])
        self.network = network.cuda().eval()
        if compiling:
            try:
                importlib.import_module("triton")
            except ImportError as error:
                raise ValueError(
                    "torch.compile 缺少 Triton；请安装 requirements-acceleration.txt。"
                ) from error
            if dynamo_config.disable:
                raise RuntimeError(
                    "torch.compile 仍被环境变量禁用，请在新进程中启动 compile 后端。"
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
                # 自动模式优先使用已通过验证的编译配置，再尝试匹配的 TensorRT 引擎。
                use_trt = self.backend == "tensorrt" or (
                    self.backend == "auto" and ready and not self.compiling
                )
                if use_trt:
                    if not plan.is_file() or not metadata.is_file():
                        raise ValueError(
                            "没有匹配的 TensorRT 引擎，请先运行 scripts/build_acceleration.py。"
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
                    "Fast-FoundationStereo 整帧推理显存不足。"
                    "请释放显存或降低分辨率；程序不会分条拼接。"
                ) from error


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FastStereoEngine()
        return _engine
