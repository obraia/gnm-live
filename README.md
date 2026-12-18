# GNM Live

Real-time 3D head tracking in the browser, powered by Google's [GNM](https://github.com/google/GNM) prediction models.

A Python server runs the GNM landmark (GLR) and mesh regression (GMR) networks with TensorRT, refines the result with a
fast GPU fit in JAX, and streams the GNM Head mesh and 68 OpenXR face blendshapes to a responsive web client. The client
works on desktop and mobile browsers, with the device camera, a video file or the GNM sample clips.

<p align="center">
  <img src="docs/media/demo.gif" alt="GNM Live tracking the four GNM sample clips with the Quality preset" width="100%">
  <br><sub>Quality preset on the four GNM sample clips (<a href="docs/media/demo.mp4">MP4</a>). Recorded with the app's
  <b>Record</b> button.</sub>
</p>

> **Unofficial project.** GNM Live is not affiliated with or endorsed by Google. It uses the GNM models and code
> released under the Apache 2.0 license.

## Features

- **Live mesh overlay**: the full GNM Head mesh (17,821 vertices) with eyes, teeth, tongue and a quad grid, drawn over
  the video with the estimated camera.
- **OpenXR blendshapes**: 68 face expression values per frame, grouped by face region.
- **Recording**: saves the composited video (MP4 or WebM) plus per-frame blendshapes, head rotation and translation as
  JSON and CSV.
- **Configurable quality**: three presets that trade speed for accuracy, with advanced overrides for the models,
  number of fitting iterations and camera field of view.
- **Responsive UI** for desktop and phones, with front/back camera switching, mirroring and a split view that compares
  the input with the overlay.
- **Rendering options**: solid, grid or hidden mesh, skin colour, opacity, and GPU ambient occlusion for the mouth and
  eyes.

| Quality preset | Split comparison and display options |
| :---: | :---: |
| ![Desktop layout with the Quality preset selected](docs/media/desktop.jpg) | ![Split view comparing the input and the overlay](docs/media/compare.jpg) |
| **OpenXR blendshapes, grouped by region** | **Phone layout** |
| ![Blendshapes panel](docs/media/blendshapes.jpg) | <img src="docs/media/mobile.jpg" alt="Phone layout" width="300"> |

<p align="center">
  <img src="docs/media/compare_meshonly.gif" alt="Split comparison and mesh-only view" width="560">
  <br><sub>Split comparison and mesh only, with the video hidden (<a href="docs/media/compare_meshonly.mp4">MP4</a>).</sub>
</p>

## How it works

```
 browser                               server (GPU)
 ───────                               ────────────
 camera / file ──JPEG over WebSocket──▶ face ROI (tracked from the previous frame, or detected)
                                        GLR: 729 dense 2D landmarks + confidences          TensorRT
                                        GMR: identity, expression, pose from the face crop  TensorRT
                                        fit: refine expression/pose/identity to landmarks   JAX
                                        OpenXR mapper: 68 blendshapes
 three.js renderer ◀── mesh (f16) ────  vertices, landmarks, camera, blendshapes
```

- The GNM TFLite checkpoints are converted once to TensorRT engines: TFLite → ONNX → FP16 (optional) → engine.
- The fit runs a fixed number of Adam iterations inside one compiled JAX call and only evaluates the 729 landmark
  vertices while iterating, so it costs a few milliseconds. It is warm-started from the previous frame and regularized
  towards the GMR prediction, which keeps the mesh stable over time.
- The server always processes the most recent frame and drops older ones, so latency stays low on slow networks.

## Requirements

- Linux x86-64 (native or WSL2) with an NVIDIA GPU and a recent driver. Tested on a 16 GB card: with all three presets
  loaded the server uses about 7 GB of GPU memory.
- Python 3.12 or newer.
- Node.js 20 or newer, to build the web client.
- About 30 GB of free disk space: ~14 GB for the Python environment, 3.5 GB of checkpoints, 5 GB of engines, and
  up to ~4 GB of intermediate ONNX files during the preparation.

CUDA and TensorRT are installed from pip; no system-wide CUDA toolkit is needed.

## Setup

```bash
git clone https://github.com/obraia/gnm-live.git
cd gnm-live

# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Download the GNM checkpoints and build the TensorRT engines (about 10 minutes plus the download)
python scripts/prepare_models.py

# 3. Build the web client
cd web && npm ci && npm run build && cd ..
```

`prepare_models.py` downloads about 3.5 GB of checkpoints to `~/.cache/gnm/prediction` (set
`GNM_PREDICTION_CACHE_DIR` to change it) and writes the engines to `data/engines`. Useful options:

| Option | Effect |
| --- | --- |
| `--precision fp16` | Build only the FP16 engines (Light and Balanced presets). Faster and uses less disk. |
| `--precision fp32` | Build only the FP32 engines (Quality preset). |
| `--validate` | Compare every engine with the original TFLite model on sample inputs. |
| `--force` | Rebuild everything, for example after changing GPU or TensorRT version. |

TensorRT engines are tied to the GPU model and TensorRT version they were built with.

## Running

```bash
source .venv/bin/activate
python -m gnm_live.main
```

Open <http://localhost:8000>. The server is ready when it logs `Models ready`; loading the engines and compiling the
fitting functions takes from a few seconds to a minute. Then choose **Use camera**, **Upload video** or **Try a sample**.

Browsers only grant camera access on `localhost` or over HTTPS. To use a phone or another computer on your network,
create a self-signed certificate and restart the server:

```bash
scripts/make_cert.sh          # covers localhost and this machine's IP addresses
python -m gnm_live.main       # now also serves https://<this-machine-ip>:8443
```

Open `https://<this-machine-ip>:8443` on the phone and accept the certificate warning once. Make sure the firewall
allows the port. Pass extra host names or addresses to `make_cert.sh` if the machine is reached through another name.

### Server options

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | HTTP bind address. Use `0.0.0.0` to expose plain HTTP on the network (no camera access there). |
| `--port` | `8000` | HTTP port. |
| `--https-host` | `0.0.0.0` | HTTPS bind address. |
| `--https-port` | `8443` | HTTPS port, used when `certs/cert.pem` and `certs/key.pem` exist. `0` disables HTTPS. |
| `--presets` | all built | Presets to load at startup, e.g. `light`. Others load on first use. |

Environment variables: `GNM_LIVE_DATA` (engines folder, default `data/`), `GNM_LIVE_CERTS` (certificate folder,
default `certs/`), `GNM_LIVE_SAMPLES` (folder with sample `.mp4` clips), `GNM_PREDICTION_CACHE_DIR` (GNM checkpoints).

### Development

`npm run dev` in `web/` starts Vite with hot reload on <http://localhost:5173> and proxies the API to the server on
port 8000.

## Presets

Measured on an RTX 4070 Ti SUPER with the GNM sample clips; server time is per frame, end to end over localhost.

| Preset | Landmarks | Regression | Fit iterations | Server time | 2D landmark error |
| --- | --- | --- | ---: | ---: | ---: |
| Light | GLR edge XXS, FP16 | GMR ViT-L, FP16 | 40 | ~15 ms | ~2.0 px |
| Balanced | GLR ViT-L, FP16 | GMR ViT-L, FP16 | 80 | ~33 ms | ~1.6 px |
| Quality | GLR ViT-L, FP32 | GMR ViT-L, FP32 | 80 | ~62 ms | ~1.6 px |

The landmark error is the median distance between the fitted mesh and the detected landmarks. With 0 fit iterations
(regression only) it is about 10 px. The FP16 engines keep normalizations, attention logits and output heads in FP32;
`--validate` reports their difference from the TFLite reference.

## Recording format

**Record** saves three files:

- `gnm-<time>.mp4` (or `.webm`): the canvas as shown, at its internal resolution.
- `gnm-<time>.json`: `blendshape_names` (68 OpenXR names) and, per frame, `time`, `tracked`, `blendshapes`,
  `head_rotation_axis_angle`, `neck_rotation_axis_angle` and `translation_m` (camera space, metres).
- `gnm-<time>.csv`: `time`, `tracked` and one column per blendshape.

For video files and samples, `time` is the media time of each frame (it keeps increasing when the clip loops); for
the camera it is the time since the recording started. See [docs/examples](docs/examples) for a 10-second recording of
sample clip 1 with the Quality preset.

## Project layout

```
gnm_live/     server: FastAPI app, per-frame pipeline, JAX fitter, TensorRT backend
web/          client: TypeScript + three.js (Vite)
scripts/      prepare_models.py (download + conversion), make_cert.sh
tools/        TFLite → ONNX → FP16 → TensorRT conversion and validation
bench/        pipeline and WebSocket benchmarks
```

## Benchmarks

```bash
python bench/bench_pipeline.py --preset quality        # per-stage timings, no server
python bench/ws_client.py --preset light               # end-to-end through the running server
```

## Acknowledgements and license

- [GNM](https://github.com/google/GNM) by Google provides the head model, the prediction models and the OpenXR mapper,
  under the Apache 2.0 license. Its prediction models were trained only on consented or synthetic data.
- The demo media in `docs/media` and `docs/examples` were made from the sample clips that ship with GNM: synthetic,
  AI-generated portrait videos by Google LLC (GNM Team), licensed under Apache 2.0.
- [three.js](https://threejs.org) renders the mesh.

GNM Live is released under the [Apache 2.0 license](LICENSE).
