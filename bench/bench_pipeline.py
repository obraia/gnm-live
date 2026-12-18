"""Runs the pipeline on a video file (no server, no browser) and reports per-stage timings.

Usage: python bench/bench_pipeline.py [--preset light] [--steps N] [--video path.mp4]
"""
import argparse
import sys
import time
from pathlib import Path

import mediapy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnm_live import paths, pipeline  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--preset', default='light')
ap.add_argument('--steps', type=int, help='fitting iterations (default: the preset default)')
ap.add_argument('--video', help='input video (default: the first GNM sample clip)')
a = ap.parse_args()

path = a.video or paths.sample_videos()[0]
frames = mediapy.read_video(path)
print(f'{path}: {len(frames)} frames, {frames.shape[2]}x{frames.shape[1]}')
s = pipeline.Session(pipeline.Settings(preset=a.preset, fit_steps=a.steps))
t = time.perf_counter()
s.warmup()
print(f'warm-up {time.perf_counter() - t:.1f} s')
rows = [s.process(np.asarray(f)) for f in frames]
ok = [r for r in rows if r.ok]
print(f'tracked {len(ok)}/{len(rows)} frames')
for k in ok[0].timings:
  v = np.array([r.timings[k] for r in ok[5:]])
  print(f'  {k:10s} median {np.median(v):7.2f} ms   p95 {np.percentile(v, 95):7.2f} ms')
print(f'  2D residual median {np.median([r.info["residual_px"] for r in ok]):.2f} px')
