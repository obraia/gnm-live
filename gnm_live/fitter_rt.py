"""Real-time fitting (JAX): refines the GMR regression against the 2D landmarks, starting from the previous frame.

To be fast, the optimization loop only evaluates the vertices that correspond to landmarks (729 of 17,821): the
identity/expression bases, pose correctives and skinning weights are sliced to those vertices. The full mesh is
evaluated once at the end. Everything runs in a single compiled call (`lax.scan`).

Parameters: expression `e`, joint rotations `r` (axis-angle), translation `t` and identity `i`.
Per-frame loss:
  landmarks:  weighted mean (GLR confidence) of Huber(|proj(v[idx]) - target| / face_size)
  GMR:        ||e - e_gmr||², ||r - r_gmr||²          (anchored to this frame's regression)
  temporal:   ||e - e_prev||², ||r - r_prev||², ||t - t_prev||²
  identity:   ||i - i_mean||²                         (identity is nearly fixed, only refined)
  prior:      ||e||²
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gnm.shape import gnm_common


@dataclass(frozen=True)
class FitWeights:
  gmr_expression: float = 0.01
  gmr_rotation: float = 0.2
  temporal_expression: float = 0.02
  temporal_rotation: float = 1.0
  temporal_translation: float = 100.0
  identity: float = 0.05
  expression_prior: float = 0.001
  huber_delta: float = 0.01


# Adam step size per group (units: coefficient, radian, metre, coefficient)
STEP = {'e': 0.05, 'r': 0.004, 't': 0.0015, 'i': 0.01}


class _Model:
  """GNM model (JAX) restricted to a subset of vertices."""

  def __init__(self, gnm_np, vertex_ids: np.ndarray | None):
    ids = np.arange(gnm_np.num_vertices) if vertex_ids is None else np.asarray(vertex_ids)
    f32 = lambda a: jnp.asarray(np.asarray(a, np.float32))
    self.template = f32(np.asarray(gnm_np.template_vertex_positions)[ids])
    self.id_basis = f32(np.asarray(gnm_np.vertex_identity_basis)[:, ids])
    self.exp_basis = f32(np.asarray(gnm_np.expression_basis)[:, ids])
    self.skin = f32(np.asarray(gnm_np.skinning_weights)[:, ids])
    reg = gnm_np.pose_correctives_regressor
    if reg is not None:
      cols = (ids[:, None] * 3 + np.arange(3)).ravel()
      self.reg = f32(np.asarray(reg)[:, cols])
    else:
      self.reg = None
    self.joint_template = f32(gnm_np.template_joint_positions)
    self.joint_id_basis = f32(gnm_np.joint_identity_basis)
    self.parents = tuple(int(p) for p in gnm_np.joint_parent_indices)
    self.n = len(ids)

  def __call__(self, i, e, r, t):
    bind = (self.template + jnp.einsum('k,kvc->vc', i, self.id_basis)
            + jnp.einsum('k,kvc->vc', e, self.exp_basis))
    joints = gnm_common.joint_positions_bind_pose(i[None], self.joint_template, self.joint_id_basis)
    if self.reg is not None:
      rot = gnm_common.axis_angle_to_rotation_matrix(r)
      feats = (rot - jnp.eye(3)).reshape(-1)
      bind = bind + (feats @ self.reg).reshape(self.n, 3)
    v = gnm_common.linear_blend_skinning(bind[None], joints, r[None], t[None], self.skin, self.parents)
    return v[0]


class RealtimeFitter:
  """Compiles one fitting function per number of steps (cached by `steps`)."""

  def __init__(self, gnm_np, landmark_indices: np.ndarray, weights: FitWeights | None = None):
    self.idx = np.asarray(landmark_indices, np.int32)
    self.sub = _Model(gnm_np, self.idx)
    self.full = _Model(gnm_np, None)
    self.w = weights or FitWeights()
    self._full_jit = jax.jit(self.full.__call__)

  def with_weights(self, **kw) -> 'RealtimeFitter':
    other = object.__new__(RealtimeFitter)
    other.__dict__.update(self.__dict__)
    other.w = replace(self.w, **kw)
    return other

  @staticmethod
  def project(points, K):
    p = points @ K.T
    return p[..., :2] / jnp.maximum(p[..., 2:3], 1e-6)

  @functools.lru_cache(maxsize=16)
  def _compiled(self, steps: int):
    w = self.w
    adam = optax.scale_by_adam()
    step_sizes = {k: jnp.float32(v) for k, v in STEP.items()}

    def loss_fn(x, target, weight, scale, K, gmr, prev, ident):
      v = self.sub(x['i'], x['e'], x['r'], x['t'])
      d = jnp.linalg.norm(self.project(v, K) - target, axis=-1) / scale
      hub = optax.huber_loss(d, delta=w.huber_delta) / w.huber_delta
      l_pts = jnp.sum(weight * hub) / jnp.maximum(jnp.sum(weight), 1e-6)
      reg = (w.gmr_expression * jnp.mean((x['e'] - gmr['e']) ** 2)
             + w.gmr_rotation * jnp.mean((x['r'] - gmr['r']) ** 2)
             + w.temporal_expression * jnp.mean((x['e'] - prev['e']) ** 2)
             + w.temporal_rotation * jnp.mean((x['r'] - prev['r']) ** 2)
             + w.temporal_translation * jnp.mean((x['t'] - prev['t']) ** 2)
             + w.identity * jnp.mean((x['i'] - ident) ** 2)
             + w.expression_prior * jnp.mean(x['e'] ** 2))
      return l_pts + reg, l_pts

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    sizes = self._sizes
    nv = self.full.n

    def unpack_params(flat):
      out, o = {}, 0
      for k, shape in sizes:
        n = int(np.prod(shape))
        out[k] = flat[o:o + n].reshape(shape)
        o += n
      return out, o

    np_ = self._nparams
    nl = len(self.idx)

    @jax.jit
    def run(flat):
      # a single input vector: init, gmr, prev, ident, target, weight, scale, K
      # (every host<->device transfer costs ~0.5 ms, so inputs and outputs are packed)
      init, o = unpack_params(flat)
      gmr, _ = unpack_params(flat[o:]); o += np_
      prev, _ = unpack_params(flat[o:]); o += np_
      ident = flat[o:o + sizes[3][1][0]]; o += sizes[3][1][0]
      target = flat[o:o + 2 * nl].reshape(nl, 2); o += 2 * nl
      weight = flat[o:o + nl]; o += nl
      scale = flat[o]; o += 1
      K = flat[o:o + 9].reshape(3, 3)
      state = adam.init(init)

      def step(carry, _):
        x, s = carry
        (_, l_pts), g = grad_fn(x, target, weight, scale, K, gmr, prev, ident)
        u, s = adam.update(g, s, x)
        x = {k: x[k] - step_sizes[k] * u[k] for k in x}
        return (x, s), l_pts

      (x, _), hist = jax.lax.scan(step, (init, state), None, length=steps)
      lm = self.sub(x['i'], x['e'], x['r'], x['t'])
      residual = jnp.linalg.norm(self.project(lm, K) - target, axis=-1)
      verts = self.full(x['i'], x['e'], x['r'], x['t'])
      # a single output vector
      return jnp.concatenate([x[k].reshape(-1) for k, _ in sizes] + [verts.reshape(-1), hist, residual])

    return run

  _sizes = (('e', (383,)), ('r', (4, 3)), ('t', (3,)), ('i', (253,)))
  _nparams = 383 + 12 + 3 + 253

  def _pack_params(self, d):
    return [np.asarray(d[k], np.float32).reshape(-1) for k, _ in self._sizes]

  def fit(self, *, steps: int, init: dict, target, weight, scale: float, K, gmr: dict, prev: dict, identity):
    """Returns (params, vertices (V,3), landmark-loss history, per-landmark residual in px) as NumPy."""
    flat = np.concatenate(self._pack_params(init) + self._pack_params(gmr) + self._pack_params(prev) + [
        np.asarray(identity, np.float32).reshape(-1), np.asarray(target, np.float32).reshape(-1),
        np.asarray(weight, np.float32).reshape(-1), np.array([scale], np.float32),
        np.asarray(K, np.float32).reshape(-1)])
    out = np.asarray(self._compiled(int(steps))(jnp.asarray(flat)))
    x, o = {}, 0
    for k, shape in self._sizes:
      n = int(np.prod(shape)); x[k] = out[o:o + n].reshape(shape); o += n
    nv = self.full.n * 3
    verts = out[o:o + nv].reshape(-1, 3); o += nv
    hist = out[o:o + steps]; o += steps
    residual = out[o:]
    return x, verts, hist, residual

  def evaluate(self, identity, expression, rotations, translation):
    j = lambda a: jnp.asarray(a, jnp.float32)
    return self._full_jit(j(identity), j(expression), j(rotations), j(translation))
