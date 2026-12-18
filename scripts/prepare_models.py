#!/usr/bin/env python
"""Downloads the GNM checkpoints and builds the TensorRT engines used by GNM Live.

Steps, each skipped when its output already exists:
  1. download the released GNM checkpoints (GLR edge_xxs, GLR vit_large, GMR vit_large, OpenXR mapper)
  2. TFLite -> ONNX           (tools/tfl2onnx.py, tools/rename_io.py)
  3. ONNX FP32 -> mixed FP16  (tools/to_fp16.py)
  4. ONNX -> TensorRT engine  (tools/build_engine.py)

Engines are specific to the GPU and TensorRT version they were built with: rebuild them (--force) after changing
either. Usage:

  python scripts/prepare_models.py                     # every model, FP16 and FP32 (all presets)
  python scripts/prepare_models.py --precision fp16    # only what the light/balanced presets need
  python scripts/prepare_models.py --validate          # also compare each engine against the TFLite model
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from gnm_live import paths  # noqa: E402

TOOLS = REPO / 'tools'
# ops kept in FP32 in the FP16 engines (on top of the squares, heads and attention logits that to_fp16.py always keeps)
FP16_BLOCK = 'ReduceMean,Sqrt,Reciprocal,Softmax,Exp,Log,Div,Pow,Erf,Tanh'

# engine name -> (checkpoint, signature)
MODELS = {
    'glr_edge_xxs': ('landmarks/head/edge_xxs', 'serving_default'),
    'glr_vit_large': ('landmarks/head/vit_large', 'serving_default'),
    'gmr_vit_large_cam': ('gmr/head/vit_large', 'inference_with_camera_to_image'),
}


def run(*cmd: str | Path, env: dict | None = None) -> None:
  print('$', ' '.join(str(c) for c in cmd), flush=True)
  subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})})


def download() -> None:
  # pylint: disable=import-outside-toplevel
  import numpy as np
  from gnm.prediction.models import catalog
  from gnm.prediction.predictors import gmr, landmarks
  from gnm.shape import gnm_numpy
  from gnm.shape.conversion.openxr import openxr_conversion

  v4, head = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
  print(f'Checkpoint cache: {paths.checkpoint_cache()}  (~3.5 GB on first run)')
  for preset in (catalog.LandmarkModelPreset.EDGE_XXS, catalog.LandmarkModelPreset.VIT_LARGE):
    print(f'Downloading GLR {preset.name.lower()}…', flush=True)
    landmarks.LandmarkModel.from_remote(version=v4, variant=head, preset=preset)
  print('Downloading GMR vit_large…', flush=True)
  gmr.GMRModel.from_remote(version=v4, variant=head, preset=catalog.GMRModelPreset.VIT_LARGE)
  print('Downloading the GNM Head model and the OpenXR mapper…', flush=True)
  gnm_numpy.GNM.from_remote(version=v4, variant=head)
  conv = openxr_conversion.OpenXRConversion.from_remote(v4)
  conv.pca_to_openxr(np.zeros((1, 383), np.float32))


def subgraph_index(tflite: Path, signature: str) -> int:
  from tf2onnx.tflite.Model import Model  # pylint: disable=import-outside-toplevel
  model = Model.GetRootAsModel(bytearray(tflite.read_bytes()), 0)
  for i in range(model.SignatureDefsLength()):
    sd = model.SignatureDefs(i)
    if sd.SignatureKey().decode() == signature:
      return sd.SubgraphIndex()
  raise ValueError(f'{tflite} has no signature {signature!r}')


def to_onnx(name: str, checkpoint: str, signature: str, force: bool) -> Path:
  out = paths.ONNX / f'{name}.onnx'
  if out.exists() and not force:
    return out
  tflite = paths.checkpoint_cache() / 'v4_0' / checkpoint / 'model.tflite'
  sg = subgraph_index(tflite, signature)
  raw = paths.ONNX / f'{name}.raw.onnx'
  run(sys.executable, TOOLS / 'tfl2onnx.py', '--tflite', tflite, '--output', raw, '--opset', '18',
      env={'TFL_SUBGRAPH': str(sg)})
  run(sys.executable, TOOLS / 'rename_io.py', tflite, signature, sg, raw, out)
  raw.unlink()
  return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                               epilog=__doc__.split('\n', 2)[2])
  ap.add_argument('--precision', choices=('all', 'fp16', 'fp32'), default='all')
  ap.add_argument('--models', default=','.join(MODELS), help=f'comma-separated subset of {", ".join(MODELS)}')
  ap.add_argument('--force', action='store_true', help='rebuild ONNX files and engines that already exist')
  ap.add_argument('--keep-onnx', action='store_true', help='keep the intermediate ONNX files (~7 GB)')
  ap.add_argument('--validate', action='store_true', help='compare every engine against the TFLite model')
  ap.add_argument('--skip-download', action='store_true')
  a = ap.parse_args()

  t0 = time.time()
  paths.ONNX.mkdir(parents=True, exist_ok=True)
  paths.ENGINES.mkdir(parents=True, exist_ok=True)
  if not a.skip_download:
    download()

  suffixes = {'all': ('', '_fp16'), 'fp16': ('_fp16',), 'fp32': ('',)}[a.precision]
  for name in a.models.split(','):
    checkpoint, signature = MODELS[name]
    todo = [s for s in suffixes if a.force or not (paths.ENGINES / f'{name}{s}.engine').exists()]
    if not todo:
      print(f'[ok] {name}: engines already built')
      continue
    fp32 = to_onnx(name, checkpoint, signature, a.force)
    for suf in todo:
      onnx_path = fp32
      if suf == '_fp16':
        onnx_path = paths.ONNX / f'{name}_fp16.onnx'
        if a.force or not onnx_path.exists():
          run(sys.executable, TOOLS / 'to_fp16.py', fp32, onnx_path, FP16_BLOCK)
      engine = paths.ENGINES / f'{name}{suf}.engine'
      run(sys.executable, TOOLS / 'build_engine.py', onnx_path, engine)
      if a.validate:
        tflite = paths.checkpoint_cache() / 'v4_0' / checkpoint / 'model.tflite'
        run(sys.executable, TOOLS / 'validate.py', tflite, signature, '--engine', engine)
    if not a.keep_onnx:
      for f in paths.ONNX.glob(f'{name}*.onnx'):
        f.unlink()

  from gnm_live import models  # pylint: disable=import-outside-toplevel
  print(f'\nDone in {(time.time() - t0) / 60:.1f} min. Engines in {paths.ENGINES}')
  print('Presets available:', ', '.join(models.available_presets()) or 'none')


if __name__ == '__main__':
  main()
