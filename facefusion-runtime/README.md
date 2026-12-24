# Enhanced FaceFusion runtime overlay

This folder contains the 21 enhanced runtime files that `facefusion_patches.py` embeds in
`_OVERLAY_PAYLOAD` (copied here as plain files for reference/review). They overlay the pinned
upstream **FaceFusion 3.10.1** runtime (commit `816ece1dace81bb70ba670e35f5cc997dfb490a0`).

Included changes:

- temporal consistency + identity lock (`facefusion/temporal.py`, face swapper modules)
- face enhancer restoration (`facefusion/restoration.py`, face enhancer modules)
- parser occlusion/region masks (`facefusion/face_masker.py`, choices/types)
- optional diffusion identity/restoration with runtime Hugging Face download (`facefusion/diffusion.py`, `facefusion/instantid.py`)
- inference engine dispatch (`facefusion/engines.py`) and supporting locales/choices/ini

Upstream file patches (NSFW toggle, robust downloads, ZeroGPU/FFmpeg 4.4 fixes) still live in
`facefusion_patches.py`. The supported way to install everything is to let `app.py` call
`apply_patch()` or run:

```bash
python facefusion_patches.py /path/to/facefusion-runtime
```

Do not copy this folder over a checkout manually unless you also apply the patches in
`facefusion_patches.py`.
