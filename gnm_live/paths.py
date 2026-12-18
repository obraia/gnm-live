"""Filesystem locations used by GNM Live.

Every path can be overridden with an environment variable:

  GNM_LIVE_DATA             ONNX files, TensorRT engines and model folders  (default: <repo>/data)
  GNM_PREDICTION_CACHE_DIR  GNM checkpoint cache, as used by the GNM package (default: ~/.cache/gnm/prediction)
  GNM_LIVE_CERTS            cert.pem / key.pem for the HTTPS server         (default: <repo>/certs)
  GNM_LIVE_SAMPLES          folder searched for sample *.mp4 clips          (default: GNM's bundled sample videos)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('GNM_LIVE_DATA', REPO / 'data')).expanduser()
ONNX = DATA / 'onnx'
ENGINES = DATA / 'engines'
MODEL_DIRS = DATA / 'models'
CERTS = Path(os.environ.get('GNM_LIVE_CERTS', REPO / 'certs')).expanduser()
WEB_DIST = REPO / 'web' / 'dist'


def checkpoint_cache() -> Path:
  """Folder that holds the released GNM checkpoints (`<cache>/v4_0/...`)."""
  from gnm.prediction.models import checkpoint_staging  # pylint: disable=import-outside-toplevel
  return Path(str(checkpoint_staging.get_default_prediction_cache_dir()))


def sample_videos() -> list[Path]:
  """Sample clips shown in the UI. GNM ships a few short videos with its source tree."""
  if env := os.environ.get('GNM_LIVE_SAMPLES'):
    root = Path(env).expanduser()
  else:
    import gnm.prediction  # pylint: disable=import-outside-toplevel
    root = Path(gnm.prediction.__file__).resolve().parent / 'fitter' / 'sample_data' / 'video'
  return sorted(root.rglob('*.mp4')) if root.exists() else []
