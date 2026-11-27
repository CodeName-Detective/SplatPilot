# Installation

SplatPilot runs on Linux with an NVIDIA GPU. Rendering, the web simulator and the
reconstruction pipeline all need CUDA builds of PyTorch and two CUDA extensions;
reconstruction additionally needs `simple-knn`.

## Validated environment

| Component | Version used for every published result |
|---|---|
| OS | Ubuntu (x86_64) |
| GPU | NVIDIA A40 (48 GB), compute capability 8.6 |
| Python | 3.11.10 |
| PyTorch / torchvision | 2.4.1+cu124 / 0.19.1+cu124 |
| CUDA toolkit (for building extensions) | 12.4 |
| Host compiler | GCC 11 |
| gsplat (HUGSIM fork) | 1.2.0, `hyzhou404/HUGSIM_splat` @ `88f2a40c` |
| tiny-cuda-nn | 1.7, `NVlabs/tiny-cuda-nn` @ `48d6989c` |
| simple-knn | vendored in `hyzhou404/HUGSIM` (`submodules/simple-knn`) |
| NumPy / SciPy / OpenCV / Open3D | 1.26.4 / 1.14.1 / 4.10 / 0.18.0 |

Other GPUs with enough memory should work if you build the extensions for their
compute capability (`TORCH_CUDA_ARCH_LIST`); only the A40 was tested.

GPU memory: rendering one scene needs about 2–3 GB (up to ~7 GB with the
allocator cache after six-camera rendering). Training the 6-actor Scene 2 peaked
at 7.2 GB; scenes with many actors need more.

> The renderer requires **HUGSIM's fork of gsplat**. Upstream `gsplat` does not
> provide the semantic, depth and flow render modes that the HUGSIM+EMD
> rasterizer calls, and fails at the first render.

## 1. Create an environment

Any Python 3.11 environment works. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/CodeName-Detective/SplatPilot.git
cd SplatPilot
uv venv --seed --python 3.11 .venv
source .venv/bin/activate
```

or with conda: `conda create -n splatpilot python=3.11 && conda activate splatpilot`.

## 2. Install PyTorch and the CUDA extensions

```bash
export CUDA_HOME=/usr/local/cuda-12.4     # your CUDA 12.4 toolkit
export TORCH_CUDA_ARCH_LIST="8.6"         # compute capability of your GPU
export CC=gcc-11 CXX=g++-11               # a host compiler supported by CUDA 12.4
bash scripts/install_cuda_dependencies.sh
```

The script installs PyTorch 2.4.1 (CUDA 12.4 wheels), builds the gsplat fork and
tiny-cuda-nn at the pinned commits, clones HUGSIM into `./.deps/` to build its
vendored `simple-knn`, and finishes with an import check. Building the
extensions takes 10–30 minutes. Set `MAX_JOBS` to limit parallel compilation.

## 3. Install SplatPilot

```bash
python -m pip install -e ".[web,test,kitscenes]"
```

| Extra | Adds | Needed for |
|---|---|---|
| `web` | FastAPI, uvicorn, websockets | `splatpilot web` (browser simulator) |
| `test` | pytest, httpx | the unit test suite |
| `kitscenes` | Transformers, Hugging Face Hub, safetensors, Pillow, PyArrow | reconstructing scenes from raw KITScenes |
| `seamseg` | Pillow | only the experimental in-repository SeamSeg producer |

## 4. Check the installation

```bash
python -m pytest -q tests/unit            # CPU-only unit tests
splatpilot --help
```

If you have a renderer asset (see [scene-assets.md](scene-assets.md)):

```bash
splatpilot inspect path/to/renderer_asset
splatpilot render-video --asset path/to/renderer_asset --output check.mp4 --max-frames 5
```

## Pretrained models used by reconstruction

None are bundled.

- **SegFormer-B5 (Cityscapes)** for semantic maps is downloaded on first use into
  the standard Hugging Face cache (`HF_HOME`), pinned to one immutable revision.
  Its license is the NVIDIA Source Code License for SegFormer (research and
  evaluation only).
- **SeamSeg `seamseg_r50_vistas`** is needed only for clips without
  dataset-supplied SeamSeg predictions, and only if you opt into the
  experimental producer. You supply it yourself; it is under CC BY-NC-SA 4.0.

## Environment variables

| Variable | Meaning |
|---|---|
| `KITSCENES_ROOT` | raw KITScenes root used by `splatpilot build` (instead of `--source-root`) |
| `SPLATPILOT_ASSET_ROOTS` | extra directories (colon separated) searched by the web simulator for renderer assets |
| `SPLATPILOT_SEAMSEG_WEIGHTS` | path to the optional SeamSeg weights archive |
| `HF_HOME` / `HF_HUB_CACHE` | Hugging Face cache for the SegFormer weights |
| `CUDA_VISIBLE_DEVICES` | GPU selection (`splatpilot web --gpu N` sets it for you) |
