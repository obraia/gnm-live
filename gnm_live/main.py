"""GNM Live server: FastAPI + WebSocket, also serving the built web client.

Usage:  python -m gnm_live.main [--host 127.0.0.1] [--port 8000] [--https-port 8443] [--presets light,quality]
  - HTTP on --host:--port. Browsers only allow camera access on localhost or over HTTPS.
  - HTTPS on 0.0.0.0:--https-port when certs/cert.pem and certs/key.pem exist (scripts/make_cert.sh),
    for phones and other devices on the local network.

WebSocket protocol (/ws):
  client -> text    {"type": "config", "preset": ..., "fit_steps": ..., "fov_deg": ..., "landmarks": ..., "gmr": ...}
            text    {"type": "reset"}
            binary  [u32 id][JPEG]
  server -> text    {"type": "config", ...}   (current state after every change)
            binary  [u32 n][JSON header (n bytes, space-padded to a multiple of 4)]
                    [vertices f16 (V*3), relative to `t`][landmarks f16 (729*2), px]   (only when ok)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import models, paths, pipeline

log = logging.getLogger('gnm.api')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')

# All GPU work (TensorRT + JAX) runs on a single thread: one frame at a time, no CUDA context contention.
GPU = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gpu')

async def on_gpu(fn, *args):
  return await asyncio.get_running_loop().run_in_executor(GPU, fn, *args)


@contextlib.asynccontextmanager
async def lifespan(_app):
  t = time.perf_counter()
  available = models.available_presets()
  if not available:
    raise SystemExit(f'No TensorRT engines found in {paths.ENGINES}. Run scripts/prepare_models.py first.')
  for name in os.environ.get('GNM_LIVE_WARM', ','.join(available)).split(','):
    if name in available:
      log.info('Warming up preset %s…', name)
      await on_gpu(pipeline.Session(pipeline.Settings(preset=name)).warmup, True)
  await on_gpu(pipeline.openxr_names)
  log.info('Models ready in %.1f s (presets: %s)', time.perf_counter() - t, ', '.join(available))
  yield


app = FastAPI(title='GNM Live', lifespan=lifespan)


@app.get('/api/config')
async def api_config():
  names = await on_gpu(pipeline.openxr_names)
  topo = await on_gpu(pipeline.mesh_topology)
  return {
      'presets': {k: {'label': p.label, 'landmarks': p.landmarks, 'gmr': p.gmr, 'fit_steps': p.fit_steps}
                  for k, p in models.PRESETS.items() if k in models.available_presets()},
      'landmark_options': list(models.LANDMARK_OPTIONS),
      'gmr_options': list(models.GMR_OPTIONS),
      'step_choices': list(pipeline.STEP_CHOICES),
      'openxr_names': names,
      'num_vertices': topo['num_vertices'],
      'num_triangles': int(len(topo['triangles'])),
      'mesh_groups': topo['groups'],
  }


@app.get('/api/topology')
async def api_topology():
  topo = await on_gpu(pipeline.mesh_topology)
  return Response(topo['triangles'].astype('<u4').tobytes(), media_type='application/octet-stream',
                  headers={'Cache-Control': 'max-age=86400'})


SAMPLES = paths.sample_videos()


@app.get('/api/samples')
async def api_samples():
  return [{'id': i, 'name': f'{p.parent.name}/{p.name}'} for i, p in enumerate(SAMPLES)]


@app.get('/api/samples/{index}')
async def api_sample(index: int):
  if not 0 <= index < len(SAMPLES):
    return JSONResponse({'error': 'not found'}, status_code=404)
  return FileResponse(SAMPLES[index], media_type='video/mp4')


@app.get('/api/edges')
async def api_edges():
  topo = await on_gpu(pipeline.mesh_topology)
  return Response(topo['edges'].astype('<u4').tobytes(), media_type='application/octet-stream',
                  headers={'Cache-Control': 'max-age=86400'})


@app.get('/api/aomask')
async def api_aomask():
  topo = await on_gpu(pipeline.mesh_topology)
  return Response(topo['ao_mask'].tobytes(), media_type='application/octet-stream',
                  headers={'Cache-Control': 'max-age=86400'})


@app.get('/api/health')
async def health():
  return JSONResponse({'ok': True})


def _decode(jpeg: bytes) -> np.ndarray | None:
  img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
  if img is None:
    return None
  return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _settings_msg(s: pipeline.Settings) -> str:
  lm, gm = s.resolve()
  return json.dumps({'type': 'config', 'preset': s.preset, 'landmarks': lm, 'gmr': gm, 'fit_steps': s.steps,
                     'fit_steps_override': s.fit_steps, 'fov_deg': s.fov_deg})


def _encode(frame_id: int, r: pipeline.FrameResult, w: int, h: int, extra: dict) -> bytes:
  head = {'id': frame_id, 'ok': r.ok, 'w': w, 'h': h, 'timings': r.timings, 'info': r.info} | extra
  if r.K is not None:
    head['K'] = r.K.round(3).tolist()
  payload = b''
  if r.ok:
    t = r.translation.astype(np.float32)
    head['t'] = t.tolist()
    head['rotations'] = np.round(r.rotations, 5).tolist()
    head['openxr'] = np.round(r.openxr, 4).tolist()
    payload = ((r.vertices - t).astype('<f2').tobytes() + r.landmarks.astype('<f2').tobytes())
  hb = json.dumps(head, separators=(',', ':')).encode()
  hb += b' ' * (-len(hb) % 4)
  return struct.pack('<I', len(hb)) + hb + payload


@app.websocket('/ws')
async def ws(sock: WebSocket):
  await sock.accept()
  session = pipeline.Session()
  latest: dict = {}
  wake = asyncio.Event()
  closed = False
  stats = {'received': 0, 'dropped': 0}
  await sock.send_text(_settings_msg(session.settings))

  async def worker():
    while not closed:
      await wake.wait()
      wake.clear()
      if 'frame' not in latest:
        continue
      frame_id, jpeg, t_recv = latest.pop('frame')
      t0 = time.perf_counter()
      img = await on_gpu(_decode, jpeg)
      if img is None:
        continue
      t_dec = time.perf_counter() - t0
      try:
        r = await on_gpu(session.process, img)
      except Exception as e:  # noqa: BLE001 - a bad frame must not end the session
        log.exception('Frame %d failed', frame_id)
        session.reset()
        r = pipeline.FrameResult(ok=False, info={'reason': f'error: {e}'})
      extra = {'decode_ms': round(t_dec * 1000, 2), 'server_ms': round((time.perf_counter() - t_recv) * 1000, 2),
               'dropped': stats['dropped'], 'jpeg_kb': round(len(jpeg) / 1024, 1)}
      try:
        await sock.send_bytes(_encode(frame_id, r, img.shape[1], img.shape[0], extra))
      except Exception:  # noqa: BLE001
        return

  task = asyncio.create_task(worker())
  try:
    while True:
      msg = await sock.receive()
      if msg['type'] == 'websocket.disconnect':
        break
      if msg.get('bytes') is not None:
        data = msg['bytes']
        if len(data) < 8:
          continue
        stats['received'] += 1
        if 'frame' in latest:
          stats['dropped'] += 1
        latest['frame'] = (struct.unpack_from('<I', data)[0], data[4:], time.perf_counter())
        wake.set()
      elif msg.get('text'):
        try:
          m = json.loads(msg['text'])
        except json.JSONDecodeError:
          continue
        if m.get('type') == 'config':
          prev = (session.settings.resolve(), session.settings.steps)
          session.update_settings(**{k: v for k, v in m.items() if k != 'type'})
          if (session.settings.resolve(), session.settings.steps) != prev:
            lm, gm = session.settings.resolve()
            await on_gpu(session.warmup)
          await sock.send_text(_settings_msg(session.settings))
        elif m.get('type') == 'reset':
          await on_gpu(session.reset)
  except WebSocketDisconnect:
    pass
  finally:
    closed = True
    wake.set()
    task.cancel()


if paths.WEB_DIST.exists():
  app.mount('/', StaticFiles(directory=paths.WEB_DIST, html=True), name='web')
else:
  log.warning('%s not found: build the web client with `npm run build` in web/', paths.WEB_DIST)


async def _serve(args: argparse.Namespace):
  ws_max = 8 * 1024 * 1024
  servers = [uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level='warning', ws_max_size=ws_max))]
  cert, key = paths.CERTS / 'cert.pem', paths.CERTS / 'key.pem'
  if args.https_port and cert.exists() and key.exists():
    servers.append(uvicorn.Server(uvicorn.Config(
        app, host=args.https_host, port=args.https_port, ssl_certfile=str(cert), ssl_keyfile=str(key),
        log_level='warning', ws_max_size=ws_max)))
    log.info('HTTPS on https://%s:%d', args.https_host, args.https_port)
  elif args.https_port:
    log.info('No certificate in %s: HTTPS disabled (see scripts/make_cert.sh)', paths.CERTS)
  log.info('HTTP on http://%s:%d', args.host, args.port)
  # only the first server runs the startup hook (models are global)
  for s in servers[1:]:
    s.config.lifespan = 'off'
  await asyncio.gather(*(s.serve() for s in servers))


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--host', default='127.0.0.1', help='HTTP bind address (default: 127.0.0.1)')
  ap.add_argument('--port', type=int, default=8000, help='HTTP port (default: 8000)')
  ap.add_argument('--https-host', default='0.0.0.0', help='HTTPS bind address (default: 0.0.0.0)')
  ap.add_argument('--https-port', type=int, default=8443, help='HTTPS port, 0 to disable (default: 8443)')
  ap.add_argument('--presets', help='comma-separated presets to warm up at startup (default: all built)')
  args = ap.parse_args()
  if args.presets:
    os.environ['GNM_LIVE_WARM'] = args.presets
  asyncio.run(_serve(args))


if __name__ == '__main__':
  main()
