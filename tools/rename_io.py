"""Renames the ONNX inputs/outputs to the names of a TFLite signature.

Usage: python rename_io.py <model.tflite> <signature> <subgraph> <in.onnx> <out.onnx>
"""
import sys
import onnx
from tf2onnx.tflite.Model import Model
from ai_edge_litert.interpreter import Interpreter

tfl, sig, sg, src, dst = sys.argv[1:]
it = Interpreter(model_path=tfl)
spec = it._get_full_signature_list()[sig]
g = Model.GetRootAsModel(bytearray(open(tfl, "rb").read()), 0).Subgraphs(int(sg))
tname = lambda i: g.Tensors(i).Name().decode()
m = onnx.load(src)
cur = {n.name for n in list(m.graph.input) + list(m.graph.output)}
mapping = {}
for key, idx in list(spec["inputs"].items()) + list(spec["outputs"].items()):
  cands = [c for c in cur if c == tname(idx) or c.endswith(tname(idx)) or c.endswith(tname(idx) + ":0") or c.rstrip(":0123456789") == tname(idx).rstrip(":0123456789") and c.split(":")[-1] == tname(idx).split(":")[-1]]
  assert len(cands) == 1, (key, tname(idx), cands, cur)
  mapping[cands[0]] = key
print(mapping)
for v in list(m.graph.input) + list(m.graph.output):
  v.name = mapping.get(v.name, v.name)
for n in m.graph.node:
  n.input[:] = [mapping.get(x, x) for x in n.input]
  n.output[:] = [mapping.get(x, x) for x in n.output]
onnx.save(m, dst)
onnx.checker.check_model(dst)
