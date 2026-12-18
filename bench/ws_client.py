"""Streams a video through the WebSocket API, one frame in flight, and reports end-to-end fps and latency.

Usage: python bench/ws_client.py [--url ws://127.0.0.1:8000/ws] [--preset light] [--video path.mp4]
"""
import argparse
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main(a):
  if a.video:
    path = a.video
  else:
    from gnm_live import paths  # pylint: disable=import-outside-toplevel
    path = paths.sample_videos()[0]
  cap = cv2.VideoCapture(str(path))
  frames = []
  while True:
    ok, f = cap.read()
    if not ok:
      break
    frames.append(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
  async with websockets.connect(a.url, max_size=None) as ws:
    await ws.recv()
    await ws.send(json.dumps({'type': 'config', 'preset': a.preset}))
    print('server config:', await ws.recv())
    lat, res, t0 = [], [], time.perf_counter()
    for i, jpg in enumerate(frames * a.loops):
      sent = time.perf_counter()
      await ws.send(struct.pack('<I', i) + jpg)
      msg = await ws.recv()
      n = struct.unpack_from('<I', msg)[0]
      head = json.loads(msg[4:4 + n])
      lat.append((time.perf_counter() - sent) * 1000)
      if head['ok']:
        res.append(head['info']['residual_px'])
    dt = time.perf_counter() - t0
  print(f'{a.preset}: {len(lat) / dt:.1f} fps, latency median {np.median(lat[5:]):.1f} ms '
        f'p95 {np.percentile(lat[5:], 95):.1f} ms, residual {np.median(res):.2f} px, tracked {len(res)}/{len(lat)}')


ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--url', default='ws://127.0.0.1:8000/ws')
ap.add_argument('--preset', default='light')
ap.add_argument('--video')
ap.add_argument('--loops', type=int, default=2)
asyncio.run(main(ap.parse_args()))
