"""Validate TensorRT engine metadata and synchronize CUDA streams."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


def engine_directory():
    return Path(
        os.environ.get("FFS_ENGINE_DIR", str(Path(__file__).resolve().parents[1] / "engines"))
    ).resolve()


def compile_profile_path():
    return Path(__file__).resolve().parents[1] / ".torch_cache" / "compile_ready.json"


def artifact_paths(weights, width, height, search, iterations):
    stem = f"ffs_{Path(weights).parent.name}_w{width}_h{height}_d{search}_i{iterations}"
    directory = engine_directory()
    return directory / f"{stem}.plan", directory / f"{stem}.json"


@lru_cache(maxsize=8)
def _hash_file(path, size, modified):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_hash(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _hash_file(str(path), stat.st_size, stat.st_mtime_ns)


def validate_metadata(metadata, weights, width, height, search, iterations, gpu, trt_version):
    expected = dict(
        schema=1,
        weights_sha256=weight_hash(weights),
        width=width,
        height=height,
        max_disp=search,
        iterations=iterations,
        gpu=gpu,
        tensorrt_version=trt_version,
        normalization="imagenet_rgb_0_255",
        precision="fp16",
    )
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"TensorRT configuration mismatch for {key}. Rebuild the engine.")
    if metadata.get("validated") is not True:
        raise ValueError("Run the TensorRT build and validation script before using this engine.")


class TensorRTRunner:
    def __init__(
        self,
        path,
        metadata_path,
        weights,
        width,
        height,
        search,
        iterations,
        require_validated=True,
    ):
        import tensorrt as trt
        import torch

        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if not require_validated:
            metadata = dict(metadata, validated=True)
        validate_metadata(
            metadata,
            weights,
            width,
            height,
            search,
            iterations,
            torch.cuda.get_device_name(0),
            trt.__version__,
        )
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError("Could not load the TensorRT engine. Rebuild it on this device.")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create the TensorRT execution context.")
        self.trt = trt
        self.stream = torch.cuda.Stream()
        self.outputs = {}
        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if names != {"left_image", "right_image", "disparity"}:
            raise ValueError(f"Unexpected TensorRT input or output names: {names}")

    def __call__(self, left, right):
        import torch

        dtypes = {self.trt.DataType.FLOAT: torch.float32, self.trt.DataType.HALF: torch.float16}
        inputs = {}
        for name, tensor in (("left_image", left), ("right_image", right)):
            dtype = dtypes[self.engine.get_tensor_dtype(name)]
            inputs[name] = tensor.to(dtype=dtype).contiguous()
            expected = tuple(self.engine.get_tensor_shape(name))
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} dimensions differ: {tuple(tensor.shape)} != {expected}")
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise RuntimeError(f"Cannot set TensorRT input dimensions for {name}.")
            self.context.set_tensor_address(name, inputs[name].data_ptr())
        shape = tuple(self.context.get_tensor_shape("disparity"))
        dtype = dtypes[self.engine.get_tensor_dtype("disparity")]
        if "disparity" not in self.outputs:
            self.outputs["disparity"] = torch.empty(shape, dtype=dtype, device="cuda")
        output = self.outputs["disparity"]
        self.context.set_tensor_address("disparity", output.data_ptr())
        caller_stream = torch.cuda.current_stream()
        self.stream.wait_stream(caller_stream)
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed.")
        caller_stream.wait_stream(self.stream)
        # Keep input buffers alive until TensorRT finishes reading them.
        self._inputs = inputs
        return output
