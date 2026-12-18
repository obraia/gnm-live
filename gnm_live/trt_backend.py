"""TensorRT backend for the GNM prediction models.

Implements GNM's `InferenceBackend` on top of a folder with the checkpoint's original `metadata.json` and one
`<signature>.engine` per signature. `LandmarkModel` / `GMRModel.from_custom_dir(..., backend_cls=...)` then reuse all
of GNM's pre/post-processing (ROIs, decoding) and only the network execution changes.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Self

import numpy as np
import tensorrt as trt
from etils import epath
from polygraphy import cuda

from gnm.prediction.predictors.backends import base

_LOGGER = trt.Logger(trt.Logger.WARNING)


class _Engine:
  """A TensorRT engine with fixed GPU buffers (static shapes)."""

  def __init__(self, path: epath.Path):
    runtime = trt.Runtime(_LOGGER)
    self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if self.engine is None:
      raise RuntimeError(f'Could not load engine {path}')
    self.context = self.engine.create_execution_context()
    self.stream = cuda.Stream()
    self.inputs: dict[str, base.ArraySpec] = {}
    self.outputs: dict[str, base.ArraySpec] = {}
    self.device: dict[str, cuda.DeviceArray] = {}
    self.host_out: dict[str, np.ndarray] = {}
    for i in range(self.engine.num_io_tensors):
      name = self.engine.get_tensor_name(i)
      shape = tuple(self.engine.get_tensor_shape(name))
      dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
      if any(d < 0 for d in shape):
        raise ValueError(f'{path.name}: dynamic shape not supported for {name}: {shape}')
      spec = base.ArraySpec(shape=shape, dtype=dtype)
      self.device[name] = cuda.DeviceArray(shape=shape, dtype=dtype)
      self.context.set_tensor_address(name, self.device[name].ptr)
      if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        self.inputs[name] = spec
      else:
        self.outputs[name] = spec
        self.host_out[name] = np.empty(shape, dtype=dtype)

  def __call__(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    for name, spec in self.inputs.items():
      if name not in inputs:
        raise ValueError(f'Missing input: {name}')
      arr = np.ascontiguousarray(inputs[name], dtype=spec.dtype)
      if arr.shape != spec.shape:
        raise ValueError(f'Input {name}: shape {arr.shape}, expected {spec.shape}')
      self.device[name].copy_from(arr, stream=self.stream)
    if not self.context.execute_async_v3(self.stream.ptr):
      raise RuntimeError('TensorRT execution failed')
    for name in self.outputs:
      self.device[name].copy_to(self.host_out[name], stream=self.stream)
    self.stream.synchronize()
    return {name: arr.copy() for name, arr in self.host_out.items()}


class TensorRTBackend(base.InferenceBackend):
  """`InferenceBackend` that runs TensorRT engines (one per signature)."""

  def __init__(self, engines: dict[str, _Engine]):
    self._engines = engines
    self._lock = threading.Lock()

  @classmethod
  def from_path(cls, path: epath.PathLike, *, options: base.BackendOptions | None = None) -> Self:
    del options
    directory = epath.Path(path)
    files = sorted(directory.glob('*.engine'))
    if not files:
      raise FileNotFoundError(f'No .engine files in {directory}')
    return cls({f.stem: _Engine(f) for f in files})

  def _get(self, signature: str) -> _Engine:
    if signature not in self._engines:
      raise ValueError(f'Signature {signature!r} not available; found {sorted(self._engines)}')
    return self._engines[signature]

  def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]:
    with self._lock:
      return self._get(signature)(inputs)

  @property
  def signature_names(self) -> tuple[str, ...]:
    return tuple(self._engines)

  def get_input_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    return dict(self._get(signature).inputs)

  def get_output_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    return dict(self._get(signature).outputs)
