"""Builds a TensorRT engine from an ONNX file with the TensorRT Python API (no trtexec needed).

The network is strongly typed: FP32 ONNX files give FP32 engines (TF32 allowed) and the mixed FP16/FP32 files written
by to_fp16.py keep exactly the precision of each layer.

Usage: python build_engine.py <in.onnx> <out.engine> [--workspace-gb 8]
"""

import argparse
import sys
import time

import tensorrt as trt


def build(onnx_path: str, engine_path: str, workspace_gb: float = 8.0) -> None:
  logger = trt.Logger(trt.Logger.WARNING)
  builder = trt.Builder(logger)
  flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
  network = builder.create_network(flags)
  parser = trt.OnnxParser(network, logger)
  if not parser.parse_from_file(onnx_path):
    for i in range(parser.num_errors):
      print(parser.get_error(i), file=sys.stderr)
    raise SystemExit(f'Could not parse {onnx_path}')
  config = builder.create_builder_config()
  config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
  t = time.time()
  serialized = builder.build_serialized_network(network, config)
  if serialized is None:
    raise SystemExit(f'TensorRT could not build {onnx_path}')
  with open(engine_path, 'wb') as f:
    f.write(serialized)
  print(f'built {engine_path} in {time.time() - t:.0f} s')


if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('onnx')
  ap.add_argument('engine')
  ap.add_argument('--workspace-gb', type=float, default=8.0)
  a = ap.parse_args()
  build(a.onnx, a.engine, a.workspace_gb)
