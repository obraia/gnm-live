"""Compares TFLite outputs (reference) with ONNX Runtime and/or a TensorRT engine.

Usage: python validate.py <model.tflite> <signature> [--onnx m.onnx] [--engine m.engine]
Inputs: GNM's sample photo resized + 3 random images; a realistic camera_to_image.
"""
import argparse, glob
import numpy as np
import mediapy
from ai_edge_litert.interpreter import Interpreter

ap = argparse.ArgumentParser()
ap.add_argument("tflite"); ap.add_argument("signature")
ap.add_argument("--onnx"); ap.add_argument("--engine")
a = ap.parse_args()

ref = Interpreter(model_path=a.tflite, num_threads=20).get_signature_runner(a.signature)
ind = ref.get_input_details()
img_key = [k for k, d in ind.items() if d["dtype"] == np.uint8][0]
H, W = ind[img_key]["shape"][1:3]
import gnm.prediction, pathlib
photo = mediapy.read_image(next(pathlib.Path(gnm.prediction.__file__).parent.rglob("single_image/image_01.jpg")))
rng = np.random.default_rng(0)
imgs = [mediapy.resize_image(photo, (H, W)).astype(np.uint8)] + [rng.integers(0, 256, (H, W, 3), dtype=np.uint8) for _ in range(3)]

def feeds(img):
  f = {img_key: img[None]}
  if "camera_to_image" in ind:
    f["camera_to_image"] = np.array([[[500., 0, W / 2], [0, 500., H / 2], [0, 0, 1]]], np.float32)
  return f

refs = [ref(**feeds(i)) for i in imgs]

def report(name, outs):
  for k in refs[0]:
    errs = [np.abs(o[k].reshape(r[k].shape) - r[k]) for r, o in zip(refs, outs)]
    scale = max(np.abs(r[k]).max() for r in refs)
    mx = max(e.max() for e in errs); mean = np.mean([e.mean() for e in errs])
    print(f"  {name:6s} {k:28s} max err {mx:.3e}  mean {mean:.3e}  (scale {scale:.3g}; photo: max {errs[0].max():.3e})")

if a.onnx:
  import onnxruntime as ort
  s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
  names = [o.name for o in s.get_outputs()]
  report("onnx", [dict(zip(names, s.run(None, feeds(i)))) for i in imgs])

if a.engine:
  import tensorrt as trt, ctypes
  from polygraphy.backend.trt import EngineFromBytes, TrtRunner
  with TrtRunner(EngineFromBytes(open(a.engine, "rb").read())) as r:
    report("trt", [{k: np.array(v, copy=True) for k, v in r.infer(feeds(i)).items()} for i in imgs])
