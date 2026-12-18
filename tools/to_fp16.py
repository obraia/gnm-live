"""Converts an ONNX model to FP16 (inputs/outputs keep their original type).

Usage: python to_fp16.py <in.onnx> <out.onnx> [comma-separated op types kept in FP32]

Some parts are always kept in FP32 because they overflow or lose too much precision in FP16 (see below).
"""
import sys
import onnx
from onnx import TensorProto, helper
from onnxconverter_common import float16

src, dst = sys.argv[1:3]
block = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []
m = onnx.load(src)
# Squares (Mul with both inputs equal, used by normalizations) stay in FP32: in FP16 they overflow for activations > 256.
orig_casts = {n.name for n in m.graph.node if n.op_type == "Cast" and any(a.name == "to" and a.i == TensorProto.FLOAT for a in n.attribute)}
squares = [n.name for n in m.graph.node if n.op_type == "Mul" and len(n.input) == 2 and n.input[0] == n.input[1]]
print("squares kept in FP32:", len(squares))
# Heads (everything from the last normalization on) stay in FP32: they are cheap and do sensitive math
# (pixel coordinates, exp, divisions near poles).
nodes = list(m.graph.node)
last_norm = max(i for i, n in enumerate(nodes) if n.op_type == "ReduceMean")
head = [n.name for n in nodes[max(0, last_norm - 2):]]
print("head nodes kept in FP32:", len(head))
squares = squares + head
# Attention logits (MatMul -> [Mul/Add/Div] -> Softmax) stay in FP32: in FP16 they lose resolution and distort the softmax.
prod = {o: n for n in nodes for o in n.output}
attn = []
for n in nodes:
  if n.op_type != "Softmax": continue
  frontier = [n.input[0]]
  for _ in range(3):
    nxt = []
    for t in frontier:
      p_ = prod.get(t)
      if p_ is None: continue
      if p_.op_type == "MatMul": attn.append(p_.name)
      elif p_.op_type in ("Mul", "Add", "Div", "Sub", "Reshape", "Transpose"): nxt += [x for x in p_.input if x in prod]
    frontier = nxt
print("attention-logit MatMuls kept in FP32:", len(attn))
squares = squares + attn
m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=block, node_block_list=squares)
g = m16.graph
# Internal casts to float32 (e.g. image uint8 -> float) now produce float16; the converter leaves them alone.
n_cast = 0
for node in g.node:
  if node.op_type == "Cast" and node.name in orig_casts and node.name not in set(squares):
    for a in node.attribute:
      if a.name == "to" and a.i == TensorProto.FLOAT:
        a.i = TensorProto.FLOAT16; n_cast += 1
print("casts adjusted:", n_cast)
for out in g.output:
  if out.type.tensor_type.elem_type == TensorProto.FLOAT16:
    internal = out.name + "_fp16"
    for node in g.node:
      node.output[:] = [internal if o == out.name else o for o in node.output]
    g.node.append(helper.make_node("Cast", [internal], [out.name], to=TensorProto.FLOAT, name=out.name + "_cast_fp32"))
    out.type.tensor_type.elem_type = TensorProto.FLOAT

# Repair: the converter sometimes leaves ops with mixed FP16 and FP32 inputs at the boundary between blocked and
# converted parts. Infer the types and insert Casts to the type the op should use.
def fix_mixed(model, blocked):
  inf = onnx.shape_inference.infer_shapes(model)
  types = {vi.name: vi.type.tensor_type.elem_type for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
  types.update({i.name: i.data_type for i in model.graph.initializer})
  F, H = TensorProto.FLOAT, TensorProto.FLOAT16
  new_nodes, n_fix = [], 0
  skip = {"Cast", "Shape", "Reshape", "Expand", "Slice", "Gather", "ConstantOfShape", "Range", "Tile", "Unsqueeze", "Squeeze", "Split", "Pad", "Resize", "ReduceMean"}
  for node in model.graph.node:
    ins = [x for x in node.input if x]
    ftypes = {types.get(x) for x in ins} & {F, H}
    if node.op_type not in skip and len(ftypes) == 2:
      want = F if node.name in blocked else H
      for k, x in enumerate(node.input):
        if x and types.get(x) in (F, H) and types[x] != want:
          c = x + ("__to32" if want == F else "__to16")
          if c not in types:
            new_nodes.append(helper.make_node("Cast", [x], [c], to=want, name=c + "_cast"))
            types[c] = want
          node.input[k] = c; n_fix += 1
    new_nodes.append(node)
  del model.graph.node[:]
  model.graph.node.extend(new_nodes)
  return n_fix

blocked_names = set(squares)
for rnd in range(3):
  n = fix_mixed(m16, blocked_names)
  print(f"repair {rnd}: {n} inputs cast")
  if n == 0: break
onnx.save(m16, dst)
print("ok", dst, "blocked op types:", block)
