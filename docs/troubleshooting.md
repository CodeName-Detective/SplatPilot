# Troubleshooting

## Installation

**`rasterization() got an unexpected keyword argument 'smts'`** (or an unknown
`render_mode`): you have upstream `gsplat`. Install HUGSIM's fork, which
`scripts/install_cuda_dependencies.sh` pins:

```bash
python -m pip uninstall -y gsplat
python -m pip install --no-build-isolation \
  "gsplat @ git+https://github.com/hyzhou404/HUGSIM_splat.git@88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f"
```

**Extension builds fail with an unsupported compiler**: CUDA 12.4 supports GCC up
to 13. Set `CC`/`CXX` to a supported compiler, for example
`export CC=gcc-11 CXX=g++-11`.

**`nvcc` not found / wrong CUDA**: set `CUDA_HOME` to the CUDA 12.4 toolkit and
put `$CUDA_HOME/bin` first on `PATH`. The toolkit version must match the CUDA
version of the PyTorch wheels (cu124).

**Kernels fail with "no kernel image is available"**: the extensions were built
for a different GPU. Rebuild with `TORCH_CUDA_ARCH_LIST` (and
`TCNN_CUDA_ARCHITECTURES`) set to your GPU's compute capability.

**`ImportError: libnvrtc...` from tiny-cuda-nn**: make the CUDA runtime libraries
visible, for example
`export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH`. The pip package
`nvidia-cuda-nvrtc-cu12` installed with PyTorch also provides
`site-packages/nvidia/cuda_nvrtc/lib`.

## Rendering and assets

**`renderer asset missing required file` / `AssetValidationError`**: the asset is
incomplete or was modified. Re-download or re-export it.
`splatpilot inspect <asset>` shows which check fails.

**`HUGSIM rendering requires a CUDA-capable PyTorch runtime`**: PyTorch was
installed without CUDA, or no GPU is visible. Check
`python -c "import torch; print(torch.cuda.is_available())"` and
`CUDA_VISIBLE_DEVICES`.

**Out of GPU memory**: one scene needs about 2–3 GB to render and more in the
six-camera views. Use a free GPU (`--gpu N`) and keep one server per GPU.

## Web simulator

**The scene list is empty**: no `manifest.json` was found within three levels of
the asset roots. Check the roots printed at start-up, set
`SPLATPILOT_ASSET_ROOTS` or pass `--asset-root`, then press **Rescan**.

**Load seems to do nothing**: the first load in a fresh server also initializes
CUDA and can take several seconds. Press **Load** once and wait for the status
to change from `loading` to `ready`. Clicking again restarts the load.

**The scene stays still after loading**: by design it waits for the first
driving key (`W`/`A`/`S`/`D`). Click the view first so the page has keyboard focus.

**Page looks unstyled after an update**: force-reload the page
(Ctrl+Shift+R) to drop cached scripts and styles.

**Remote access**: the server binds to `127.0.0.1`. Use
`ssh -N -L 8765:127.0.0.1:8765 <user>@<server>` rather than binding to a public
interface. There is no authentication.

## Reconstruction

**`--source-root ... or KITSCENES_ROOT is required`**: pass the raw dataset root.

**`needs generated SeamSeg predictions`**: the clip has no dataset-supplied
`processed/seamseg_instances/`. Choose another clip, or opt into the
experimental producer (`--seamseg-source generate --seamseg-weights <file>`).

**The build is reported `blocked`**: an existing checkpoint or preparation is
invalid, or an action would overwrite valid state. The plan line says which.
Use `--force-stage <stage>` for an incomplete stage, or a new `--build-root`.

**SegFormer download fails offline**: pre-populate the Hugging Face cache
(`HF_HOME`) with `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` at the
pinned revision on a connected machine.

**Smeared or doubled vehicles in the result**: a moving vehicle was not extracted
as an actor, so the static world absorbed it. Try
`--actor-extraction-config improved`, or supply annotations with `--actors`.
Night scenes and scenes where the recording vehicle barely moves reconstruct
poorly whatever the actor quality.
