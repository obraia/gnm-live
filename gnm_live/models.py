"""Loads the GNM prediction models with TensorRT engines, lazily and cached."""

from __future__ import annotations

import functools
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from gnm.prediction.predictors import gmr as gmr_module
from gnm.prediction.predictors import landmarks as landmarks_module

from . import paths, trt_backend

GMR_SIGNATURE = 'inference_with_camera_to_image'

# option name -> (checkpoint folder with metadata.json, engine name, signature)
LANDMARK_OPTIONS = {
    'edge_fp16': ('landmarks/head/edge_xxs', 'glr_edge_xxs_fp16', 'serving_default'),
    'edge_fp32': ('landmarks/head/edge_xxs', 'glr_edge_xxs', 'serving_default'),
    'large_fp16': ('landmarks/head/vit_large', 'glr_vit_large_fp16', 'serving_default'),
    'large_fp32': ('landmarks/head/vit_large', 'glr_vit_large', 'serving_default'),
}
GMR_OPTIONS = {
    'fp16': ('gmr/head/vit_large', 'gmr_vit_large_cam_fp16', GMR_SIGNATURE),
    'fp32': ('gmr/head/vit_large', 'gmr_vit_large_cam', GMR_SIGNATURE),
}


@dataclass(frozen=True)
class Preset:
  landmarks: str
  gmr: str
  fit_steps: int
  label: str


PRESETS = {
    'light': Preset(landmarks='edge_fp16', gmr='fp16', fit_steps=40, label='Light · edge FP16 · ~60 fps'),
    'balanced': Preset(landmarks='large_fp16', gmr='fp16', fit_steps=80, label='Balanced · ViT-L FP16 · ~28 fps'),
    'quality': Preset(landmarks='large_fp32', gmr='fp32', fit_steps=80, label='Quality · ViT-L FP32 · ~16 fps'),
}

_lock = threading.Lock()


def engine_path(engine: str) -> Path:
  return paths.ENGINES / f'{engine}.engine'


def available_presets() -> list[str]:
  """Presets whose engines were built (building only FP16 or only FP32 engines is allowed)."""
  return [k for k, p in PRESETS.items()
          if engine_path(LANDMARK_OPTIONS[p.landmarks][1]).exists() and engine_path(GMR_OPTIONS[p.gmr][1]).exists()]


def _model_dir(checkpoint: str, engine: str, signature: str) -> Path:
  """Folder with metadata.json + <signature>.engine, as symlinks to the checkpoint cache and the engine."""
  d = paths.MODEL_DIRS / engine
  d.mkdir(parents=True, exist_ok=True)
  links = {
      d / 'metadata.json': paths.checkpoint_cache() / 'v4_0' / checkpoint / 'metadata.json',
      d / f'{signature}.engine': engine_path(engine),
  }
  for link, target in links.items():
    if not target.exists():
      raise FileNotFoundError(f'Missing {target}. Run scripts/prepare_models.py first.')
    if link.is_symlink() or link.exists():
      if link.is_symlink() and os.readlink(link) == str(target):
        continue
      link.unlink()
    os.symlink(target, link)
  return d


@functools.cache
def _load_landmarks(option: str) -> landmarks_module.LandmarkModel:
  checkpoint, engine, signature = LANDMARK_OPTIONS[option]
  return landmarks_module.LandmarkModel.from_custom_dir(
      _model_dir(checkpoint, engine, signature),
      signature=signature,
      backend_cls=trt_backend.TensorRTBackend,
  )


@functools.cache
def _load_gmr(option: str) -> gmr_module.GMRModel:
  checkpoint, engine, signature = GMR_OPTIONS[option]
  return gmr_module.GMRModel.from_custom_dir(
      _model_dir(checkpoint, engine, signature),
      signature=signature,
      backend_cls=trt_backend.TensorRTBackend,
  )


def landmark_model(option: str) -> landmarks_module.LandmarkModel:
  if option not in LANDMARK_OPTIONS:
    raise ValueError(f'Unknown landmark model: {option}')
  with _lock:
    return _load_landmarks(option)


def gmr_model(option: str) -> gmr_module.GMRModel:
  if option not in GMR_OPTIONS:
    raise ValueError(f'Unknown GMR model: {option}')
  with _lock:
    return _load_gmr(option)
