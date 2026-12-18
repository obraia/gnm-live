"""tf2onnx with fixes needed for the GNM TFLite models.

- TFL_GELU is decomposed into basic ops (TensorRT recognizes both patterns and fuses them back into a GELU):
    exact:  0.5 * x * (1 + erf(x / sqrt(2)))
    tanh:   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
- FULLY_CONNECTED keeps its bias (see TflFullyConnectedFixed).
- Weights stored outside the flatbuffer (large models) are read.
- TFL_SUBGRAPH=N converts only subgraph N (one signature of a multi-signature model).

Usage: python tfl2onnx.py --tflite m.tflite --output m.onnx --opset 18 [other tf2onnx args]
"""
import math
import sys

import numpy as np
from tf2onnx import convert
from tf2onnx.handler import tfl_op


@tfl_op(["TFL_GELU"])
class TflGelu:
  @classmethod
  def version_1(cls, ctx, node, **kwargs):
    approx = bool(node.get_attr_value("approximate", False))
    x = node.input[0]
    dtype = ctx.get_dtype(node.output[0])
    shape = ctx.get_shape(node.output[0])
    npdt = np.float32

    def const(name, v):
      return ctx.make_const(f"{node.name}/{name}", np.array(v, npdt)).output[0]

    if approx:
      x3 = ctx.make_node("Mul", [x, x]).output[0]
      x3 = ctx.make_node("Mul", [x3, x]).output[0]
      inner = ctx.make_node("Mul", [x3, const("c044715", 0.044715)]).output[0]
      inner = ctx.make_node("Add", [x, inner]).output[0]
      inner = ctx.make_node("Mul", [inner, const("csqrt2pi", math.sqrt(2 / math.pi))]).output[0]
      t = ctx.make_node("Tanh", [inner]).output[0]
    else:
      inner = ctx.make_node("Mul", [x, const("cinvsqrt2", 1 / math.sqrt(2))]).output[0]
      t = ctx.make_node("Erf", [inner]).output[0]
    one_plus = ctx.make_node("Add", [t, const("one", 1.0)]).output[0]
    half_x = ctx.make_node("Mul", [x, const("half", 0.5)]).output[0]
    ctx.remove_node(node.name)
    ctx.make_node("Mul", [half_x, one_plus], outputs=node.output, name=node.name,
                  shapes=[shape], dtypes=[dtype])


import os
from tf2onnx import utils as _utils
from tf2onnx import tflite_utils
from tf2onnx.tflite_handlers import tfl_math as _tfl_math


@tfl_op(["TFL_FULLY_CONNECTED"])
class TflFullyConnectedFixed:
  """FULLY_CONNECTED without losing the bias.

  The stock tf2onnx 1.17 handler inserts the bias Add after the node and rewires the consumers; when the output is a
  graph output (or for some consumers, such as Split) the rewiring fails and the Add is dropped. Here the node itself
  becomes the Add (keeping the output name) and the MatMul is a new node in front of it.
  """

  @classmethod
  def to_tf(cls, ctx, node, **kwargs):
    _tfl_math.separate_fused_activation_function(ctx, node)
    _utils.make_sure(node.attr["weights_format"].s == b"DEFAULT", "only DEFAULT weight format is supported")
    _utils.make_sure(node.attr["asymmetric_quantize_inputs"].i == 0, "asymmetric quantization is not supported")
    x, w = node.input[0], node.input[1]
    if node.attr["keep_num_dims"].i == 0 and ctx.get_rank(x) != 2:
      _utils.make_sure(ctx.get_rank(w) == 2, "FullyConnected weights must have rank 2")
      k = ctx.get_shape(w)[1]
      shape_const = ctx.make_const(_utils.make_name("fc_reshape_shape"), np.array([-1, k], np.int64))
      rs = ctx.make_node("Reshape", [x, shape_const.output[0]])
      rs.skip_conversion = True
      x = rs.output[0]
    wt = ctx.make_node("Transpose", [w], attr={"perm": [1, 0]})
    wt.skip_conversion = True
    for a in list(node.attr):
      del node.attr[a]
    if len(node.input) == 3:
      bias = node.input[2]
      mm = ctx.make_node("MatMul", [x, wt.output[0]], dtypes=[ctx.get_dtype(node.output[0])])
      mm.skip_conversion = True
      node.type = "Add"
      ctx.replace_inputs(node, [mm.output[0], bias])
      node.skip_conversion = True
    else:
      node.type = "MatMul"
      ctx.replace_inputs(node, [x, wt.output[0]])
      node.skip_conversion = True

from tf2onnx.tflite import Buffer as _buffer_mod

# Large TFLite models keep their weights outside the flatbuffer (Buffer.offset/size, from the start of the file).
# tf2onnx 1.17 only reads Buffer.data; these two methods also read by offset.
_orig_is_none = _buffer_mod.Buffer.DataIsNone
_orig_as_numpy = _buffer_mod.Buffer.DataAsNumpy


def _has_offset(self):
  return self.Offset() > 1 and self.Size() > 0


def _data_is_none(self):
  return False if _has_offset(self) else _orig_is_none(self)


def _data_as_numpy(self):
  if _has_offset(self):
    o, n = self.Offset(), self.Size()
    return np.frombuffer(bytes(self._tab.Bytes[o:o + n]), dtype=np.uint8)
  return _orig_as_numpy(self)


_buffer_mod.Buffer.DataIsNone = _data_is_none
_buffer_mod.Buffer.DataAsNumpy = _data_as_numpy

_SUBGRAPH = os.environ.get("TFL_SUBGRAPH")
if _SUBGRAPH is not None:
  # Convert only the requested subgraph (e.g. the model's 2nd signature); no control flow.
  tflite_utils.get_model_subgraphs = lambda model: [model.Subgraphs(int(_SUBGRAPH))]


if __name__ == "__main__":
  sys.exit(convert.main())
