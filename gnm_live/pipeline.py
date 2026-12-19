"""Per-frame pipeline: tracking -> GLR (729 landmarks) -> GMR -> real-time fitting (JAX) -> mesh + OpenXR.

One `Session` per client keeps the temporal state (ROI, previous frame parameters, running identity).
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from gnm.prediction import gnm_loader
from gnm.prediction.predictors.core import camera as pred_camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion

from . import fitter_rt, models

log = logging.getLogger('gnm.pipeline')

MAX_IDENTITY_RMS = 1.5
LOST_SIGMA = 0.03          # median normalized sigma above this = face lost
MIN_IN_FRAME = 0.5         # minimum fraction of landmarks inside the image
STEP_CHOICES = (0, 10, 20, 40, 80, 160)


@dataclass
class Settings:
  preset: str = 'light'                # 'light' | 'balanced' | 'quality'
  landmarks: str | None = None         # overrides the preset's landmark model
  gmr: str | None = None               # overrides the preset's GMR model
  fit_steps: int | None = None         # None = preset default; 0 = GMR only
  fov_deg: float = 60.0                # diagonal field of view assumed for the camera
  identity_frames: int = 30            # frames used to settle the identity (then it adapts slowly)
  eyelid_weight: float = float(os.environ.get('GNM_EYELID_WEIGHT', 4.0))   # extra weight for eyelid landmarks

  def resolve(self) -> tuple[str, str]:
    p = models.PRESETS.get(self.preset, models.PRESETS['light'])
    return self.landmarks or p.landmarks, self.gmr or p.gmr

  @property
  def steps(self) -> int:
    if self.fit_steps is not None:
      # fixed values: every step count is a separate JAX compilation
      return min(STEP_CHOICES, key=lambda c: abs(c - int(self.fit_steps)))
    return models.PRESETS.get(self.preset, models.PRESETS['light']).fit_steps


@functools.cache
def _gnm_np() -> gnm_numpy.GNM:
  return gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)


# material of each triangle, in priority order (a triangle can belong to more than one group)
MESH_MATERIALS = ('corneas', 'sclera_exteriors', 'pupils', 'irises', 'scleras', 'teeth', 'gums', 'tongue',
                  'mouth_sock', 'eye_interiors', 'eyes')   # 'eyes' last: the rest of the eyeball (limbus ring)
_HIDDEN_GROUPS: tuple[str, ...] = ()   # groups left out of the rendered mesh


@functools.cache
def mesh_topology() -> dict:
  """Triangles sorted by material (skin first) and the index range of each group, for the client."""
  g = _gnm_np()
  tris = np.asarray(g.triangles)
  n = len(tris)
  hidden = np.zeros(n, bool)
  for name in _HIDDEN_GROUPS:
    hidden[np.asarray(g.triangle_indices_for_group(name), dtype=np.int64)] = True
  label = np.full(n, len(MESH_MATERIALS), np.int32)     # default: skin
  for k in reversed(range(len(MESH_MATERIALS))):        # the highest priority writes last
    label[np.asarray(g.triangle_indices_for_group(MESH_MATERIALS[k]), dtype=np.int64)] = k
  names = ('skin',) + MESH_MATERIALS
  order_ids = [len(MESH_MATERIALS)] + list(range(len(MESH_MATERIALS)))
  parts, groups, start = [], [], 0
  for name, lid in zip(names, order_ids):
    sel = tris[(label == lid) & ~hidden]
    parts.append(sel)
    groups.append({'name': name, 'start': start * 3, 'count': len(sel) * 3})
    start += len(sel)
  # edges of the skin quad grid (without the triangle diagonals), for the "grid" mode
  quads = np.asarray(g.quads_group('skin'), dtype=np.int64)
  e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
  e = np.unique(np.sort(e, axis=1), axis=0).astype(np.uint32)
  # ambient occlusion mask: mouth (interior, teeth, tongue, lips) and eyes (eyeball, shell, orbits)
  ao_groups = ('teeth', 'gums', 'tongue', 'mouth_sock', 'upper_lip', 'lower_lip', 'upper_lip_region',
               'lower_lip_region', 'eyes', 'eye_exteriors', 'eye_interiors', 'left_orbital_region', 'right_orbital_region')
  ao_mask = np.zeros(g.num_vertices, np.uint8)
  for name in ao_groups:
    ao_mask[np.asarray(g.vertex_group_indices(name))] = 1
  return {'num_vertices': int(g.num_vertices), 'triangles': np.concatenate(parts).astype(np.uint32), 'groups': groups,
          'edges': e, 'ao_mask': ao_mask}


@functools.cache
def _openxr() -> openxr_conversion.OpenXRConversion:
  return openxr_conversion.OpenXRConversion(gnm_numpy.GNMMajorVersion.V4, num_threads=4)


@functools.cache
def openxr_names() -> list[str]:
  conv = _openxr()
  conv.pca_to_openxr(np.zeros((1, _gnm_np().expression_dim), np.float32))
  return list(conv.output_expression_names or [f'p{i}' for i in range(68)])


_FITTERS: dict[bytes, fitter_rt.RealtimeFitter] = {}


@functools.cache
def _eyelid_mask(idx_bytes: bytes) -> np.ndarray:
  """Landmarks whose vertex is within 13 mm of each eye centre (eyelid margins), in the template."""
  g = _gnm_np()
  idx = np.frombuffer(idx_bytes, dtype=np.int32)
  tmpl = np.asarray(g.template_vertex_positions)
  mask = np.zeros(len(idx), bool)
  for side in ('left', 'right'):
    orb = np.zeros(g.num_vertices, bool)
    orb[np.asarray(g.vertex_group_indices(f'{side}_orbital_region'))] = True
    center = tmpl[np.asarray(g.vertex_group_indices(f'{side}_eye'))].mean(0)
    near = np.linalg.norm(tmpl[idx, :2] - center[:2], axis=-1) < 0.013
    mask |= orb[idx] & near
  return mask


def _fitter(landmark_option: str) -> fitter_rt.RealtimeFitter:
  """One fitter per set of landmark indices (all GNM GLR models share it, so it compiles once)."""
  glr = models.landmark_model(landmark_option)
  idx = np.asarray(glr.decoder.metadata.landmark_indices, dtype=np.int32)
  key = idx.tobytes()
  if key not in _FITTERS:
    _FITTERS[key] = fitter_rt.RealtimeFitter(_gnm_np(), idx)
  return _FITTERS[key]


_EYES = None


def _eye_indices() -> tuple[int, int]:
  global _EYES
  if _EYES is None:
    names = list(_gnm_np().joint_names)
    _EYES = (names.index('left_eye'), names.index('right_eye'))
  return _EYES


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
  f = np.hypot(width, height) / (2.0 * np.tan(np.deg2rad(fov_deg) / 2.0))
  return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], np.float32)


def _nearest_rotvec(r: np.ndarray, ref: np.ndarray) -> np.ndarray:
  """Per joint, the axis-angle vector equivalent to `r` that is closest to `ref`.

  Near 180° the same rotation has two vectors, r and r * (1 - 2π/|r|), and the regressor can switch between
  them from one frame to the next (a head facing the camera is ~180° about x). The temporal term compares
  vectors, so it must see the previous rotation in the same form as the current one.
  """
  r = np.asarray(r, np.float32)
  n = np.linalg.norm(r, axis=-1, keepdims=True)
  alt = r * (1.0 - 2.0 * np.pi / np.maximum(n, 1e-8))
  closer = np.linalg.norm(alt - ref, axis=-1, keepdims=True) < np.linalg.norm(r - ref, axis=-1, keepdims=True)
  return np.where(closer & (n > 1e-8), alt, r).astype(np.float32)


@dataclass
class FrameResult:
  ok: bool
  vertices: np.ndarray | None = None      # (V, 3) metres, OpenCV camera (x right, y down, z forward)
  landmarks: np.ndarray | None = None     # (729, 2) px
  K: np.ndarray | None = None
  rotations: np.ndarray | None = None     # (J, 3) axis-angle
  translation: np.ndarray | None = None
  openxr: np.ndarray | None = None        # (68,)
  timings: dict = field(default_factory=dict)
  info: dict = field(default_factory=dict)


class Session:
  """Tracking state of one client. Not thread-safe: one frame at a time."""

  _gpu_lock = threading.Lock()   # a single GPU process serves every client

  def __init__(self, settings: Settings | None = None):
    self.settings = settings or Settings()
    self.out_r = None             # last rotations sent, kept across resets so the output form stays continuous
    self.reset()

  def reset(self):
    self.roi_points = None
    self.prev = None              # dict e, r, t of the previous frame
    self.identity = None
    self.identity_n = 0

  def update_settings(self, **kw):
    old = self.settings.resolve()
    st = self.settings
    if kw.get('preset') in models.PRESETS:
      st.preset = kw['preset']
    if 'landmarks' in kw:
      st.landmarks = kw['landmarks'] if kw['landmarks'] in models.LANDMARK_OPTIONS else None
    if 'gmr' in kw:
      st.gmr = kw['gmr'] if kw['gmr'] in models.GMR_OPTIONS else None
    if 'fit_steps' in kw:
      st.fit_steps = None if kw['fit_steps'] in (None, '') else int(kw['fit_steps'])
    if kw.get('fov_deg'):
      st.fov_deg = float(min(max(float(kw['fov_deg']), 20.0), 120.0))
    if st.resolve() != old:
      self.reset()

  def warmup(self, all_steps: bool = False):
    lm, gm = self.settings.resolve()
    models.landmark_model(lm), models.gmr_model(gm), _openxr(), mesh_topology()
    img = np.zeros((480, 640, 3), np.uint8)
    self.process(img)
    self.reset()
    f = _fitter(lm)
    z = {'e': np.zeros(383, np.float32), 'r': np.zeros((4, 3), np.float32), 't': np.array([0, 0, .6], np.float32),
         'i': np.zeros(253, np.float32)}
    n = len(f.idx)
    for steps in (STEP_CHOICES if all_steps else (self.settings.steps,)):
      if steps > 0:
        f.fit(steps=steps, init=z, target=np.full((n, 2), 300, np.float32), weight=np.ones(n, np.float32),
              scale=200.0, K=intrinsics(640, 480, 60), gmr=z, prev=z, identity=z['i'])

  # ------------------------------------------------------------------------------------------------------------
  def process(self, image: np.ndarray) -> FrameResult:
    with self._gpu_lock:
      return self._process(image)

  def _process(self, image: np.ndarray) -> FrameResult:
    t0 = time.perf_counter()
    T = {}
    s = self.settings
    lm_opt, gmr_opt = s.resolve()
    glr = models.landmark_model(lm_opt)
    gmr = models.gmr_model(gmr_opt)
    h, w = image.shape[:2]
    K = intrinsics(w, h, s.fov_deg)
    info = {'landmarks_model': lm_opt, 'gmr_model': gmr_opt, 'fit_steps': s.steps}

    # 1) ROI: from the previous frame, or iterative detection
    tracked = self.roi_points is not None
    if tracked:
      try:
        roi = glr.roi_from_points(self.roi_points, image_size=(w, h), clip_to_image=glr.crop_to_image)
      except ValueError:
        roi, tracked = None, False
    if not tracked:
      boxes = iterative_detector.IterativeDetector(model=glr).predict_from_image(image)
      if not boxes:
        self.reset()
        T['detect'] = time.perf_counter() - t0
        return FrameResult(ok=False, K=K, timings=_ms(T, t0), info=info | {'reason': 'no face'})
      roi = glr.roi_from_box(boxes[0])
    t1 = time.perf_counter(); T['detect'] = t1 - t0

    # 2) 729 landmarks
    pred = glr.predict_from_rois([image], [roi], refinement_steps=0)
    pts = np.asarray(pred.image_coordinates[0], np.float32)
    sig = np.asarray(pred.normalized_sigmas[0], np.float32).mean(-1)
    t2 = time.perf_counter(); T['landmarks'] = t2 - t1
    inside = np.isfinite(pts).all(-1) & (pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)
    med_sigma = float(np.median(sig[inside])) if inside.any() else float('inf')
    info.update(tracked=tracked, sigma=med_sigma, in_frame=float(inside.mean()))
    if inside.mean() < MIN_IN_FRAME or not med_sigma < LOST_SIGMA:
      self.reset()
      return FrameResult(ok=False, K=K, landmarks=pts, timings=_ms(T, t0), info=info | {'reason': 'tracking lost'})
    self.roi_points = pts[inside]

    # 3) GMR with the camera intrinsics
    groi = gmr.roi_from_points(pts[inside], image_size=(w, h))
    cam = pred_camera.PinholeIntrinsics(camera_to_image=K[None]).crop([groi])
    g = gmr.predict_from_rois([image], [groi], camera_to_image=cam)
    e_g = np.asarray(g.expression[0], np.float32)
    r_g = np.asarray(g.rotations[0], np.float32)
    t_g = np.asarray(g.translation[0], np.float32)
    ident = np.asarray(g.identity[0], np.float32)
    rms = float(np.sqrt(np.mean(ident ** 2)))
    if rms > MAX_IDENTITY_RMS:
      ident *= MAX_IDENTITY_RMS / rms
    # identity: running mean over the first frames, then a slow moving average
    self.identity_n += 1
    a = 1.0 / min(self.identity_n, s.identity_frames) if self.identity_n <= s.identity_frames else 0.01
    if self.identity is None:
      self.identity = ident
    elif s.steps == 0 or self.identity_n <= s.identity_frames:
      self.identity = (1 - a) * self.identity + a * ident
    t3 = time.perf_counter(); T['gmr'] = t3 - t2

    # 4) fitting, warm-started from the previous frame (or GMR only)
    gmr_p = {'e': e_g, 'r': r_g, 't': t_g, 'i': self.identity}
    prev = self.prev or gmr_p
    if self.prev:
      prev = prev | {'r': _nearest_rotvec(prev['r'], r_g)}
    init = {'e': 0.5 * (prev['e'] + e_g), 'r': r_g, 't': t_g, 'i': prev['i']} if self.prev else gmr_p
    weight = np.where(inside, 1.0 / (1.0 + (sig / max(med_sigma, 1e-6)) ** 2), 0.0).astype(np.float32)
    scale = float(np.max(np.ptp(pts[inside], axis=0)))
    fitter = _fitter(lm_opt)
    if s.eyelid_weight != 1.0:
      weight = weight * np.where(_eyelid_mask(fitter.idx.astype(np.int32).tobytes()), s.eyelid_weight, 1.0).astype(np.float32)
    if s.steps > 0:
      x, verts, hist, resid = fitter.fit(steps=s.steps, init=init, target=pts, weight=weight, scale=scale,
                                         K=K, gmr=gmr_p, prev=prev, identity=self.identity)
      info['fit_loss'] = [round(float(hist[0]), 5), round(float(hist[-1]), 5)]
      self.identity = (1 - a) * self.identity + a * x['i']
    else:
      x = gmr_p
      verts = np.asarray(fitter.evaluate(self.identity, e_g, r_g, t_g))
      proj = verts[fitter.idx] @ K.T
      resid = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - pts, axis=-1)
    self.prev = x
    info['residual_px'] = float(np.median(resid[inside]))
    t4 = time.perf_counter(); T['fit'] = t4 - t3

    # 5) OpenXR (68 blendshapes), using the eye rotations
    le, re = _eye_indices()
    xr = _openxr().pca_to_openxr(x['e'][None], left_eye_rotation=x['r'][None, le], right_eye_rotation=x['r'][None, re])[0]
    T['openxr'] = time.perf_counter() - t4

    # same rotation, but in the form closest to the last output: no 360-degree jumps in the stream or recordings
    rot = x['r'] if self.out_r is None else _nearest_rotvec(x['r'], self.out_r)
    self.out_r = rot

    return FrameResult(ok=True, vertices=verts, landmarks=pts, K=K, rotations=rot, translation=x['t'],
                       openxr=np.asarray(xr, np.float32), timings=_ms(T, t0), info=info)


def _ms(T: dict, t0: float) -> dict:
  out = {k: round(v * 1000, 2) for k, v in T.items()}
  out['total'] = round((time.perf_counter() - t0) * 1000, 2)
  return out
