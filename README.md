---
title: FaceFusion — Optional NSFW Filter
emoji: 🎭
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
short_description: FaceFusion face swap with optional NSFW filter
suggested_hardware: cpu-basic
startup_duration_timeout: 30m
---

# 🎭 FaceFusion Space (optional NSFW filter + temporal & restoration upgrade)

A Hugging Face **Gradio Space** that wraps [FaceFusion](https://github.com/facefusion/facefusion)
(pinned to **3.10.1**, commit `816ece1dace81bb70ba670e35f5cc997dfb490a0`) with a simple UI for
**image and video face swapping**. The NSFW content filter can be switched on or off per job from
the UI (it is **ON by default**).

On startup the app downloads the pinned FaceFusion tarball, applies `facefusion_patches.py` and
runs `facefusion.py headless-run` per job. `facefusion_patches.py` now also installs an
**enhanced runtime overlay** (baked into the file, 21 files) that adds temporal consistency,
identity lock, face enhancer restoration ("plastic look" fix), parser based occlusion masks,
optional diffusion models and extension based inference engine dispatch — so all new options work
on top of the pinned 3.10.1 runtime.

> ⚠️ **Use only with your own media or media you have explicit permission to use.**
> No minors, no non-consensual intimate content, no fraud/impersonation. See
> [Acceptable use](#acceptable-use) below.

## Features

- 🖼️ **Image face swap** — source face image + target image → result image
- 🎬 **Video face swap** — source face image + target video → result video (audio restored)
- 🛡️ **Optional NSFW filter** — checkbox in the UI (`--nsfw-filter` / `--no-nsfw-filter`, default ON)
- 🎞️ **Temporal consistency** (default `0.35`) — optical flow + landmark/mask/result smoothing
  across video frames; removes frame-to-frame jitter
- 🔒 **Identity lock** (default `0.5`) — anchors the target identity embedding to the start of
  each face track to prevent identity drift
- ✨ **Face enhancer restoration** (active when a Face Enhancer is selected) — texture
  re-injection (`0.35`), LAB/Reinhard color match (`0.5`), mask feather (`20`) and native 2K/4K
  detail boost to avoid the waxy/plastic look and keep real skin detail
- 🎛️ Model (`inswapper_128` default + all 14 FaceFusion ONNX swapper models), pixel boost,
  face selector mode (`one` / `reference` / `many`), mask type (`box`, `box + occlusion`,
  `box + region`, all three), mouth/lip modes, detector threshold, tracker score, output
  quality/scale, video FPS limiter
- 🧠 **Diffusion models** — `diffusion_identity` / `diffusion_restoration` use the diffusion packages
  in `requirements.txt` and are downloaded lazily from the Hugging Face Hub at runtime (defaults:
  `stabilityai/stable-diffusion-xl-base-1.0` + `InstantX/InstantID`); no weights are baked into the
  Space. The first diffusion job pulls ~10 GB; GPU strongly recommended
- ⚡ Automatic model prefetch in the background at startup, automatic GPU (CUDA) detection
- 🇦🇿 Azerbaijani UI, bilingual documentation

## Files

| File | Purpose |
| --- | --- |
| `README.md` | Space config (YAML frontmatter) + this documentation |
| `app.py` | Gradio UI. On startup it downloads the pinned FaceFusion source into `/tmp`, applies the runtime patches and runs `facefusion.py headless-run` per job |
| `facefusion_patches.py` | Small, idempotent patches for the runtime FaceFusion copy (NSFW toggle, robust downloads, ZeroGPU/FFmpeg 4.4 fixes) **plus** the embedded enhanced overlay (temporal consistency, identity lock, enhancer restoration, parser occlusion, optional diffusion, engine dispatch) |
| `requirements.txt` | Python dependencies (Gradio itself comes from Spaces, pinned by `sdk_version`), including `torch`, `diffusers`, `pillow`, `transformers`, `accelerate` and `safetensors` for the diffusion models; optional TensorRT extra is a comment |
| `download_diffusion_models.py` | Optional offline helper: pre-downloads SDXL/InstantID/IP-Adapter/PuLID weights into a local folder and prints local env variables. Not needed for the default runtime download from Hugging Face Hub |
| `packages.txt` | System packages: `ffmpeg`, `curl`, `libglib2.0-0`, `libgomp1` |
| `.gitignore` | Ignores caches and local test artifacts |

## Correct defaults (how the new features should be used)

Every option below is exposed in the UI (accordion **⚙️ Detektor, landmarker, enhancer və tracker
parametrləri**) and passed explicitly to `facefusion.py headless-run` as a CLI flag. The values
below are the defaults this Space uses (they match the enhanced runtime defaults; the selector
mode is deliberately set to `one` for stability).

| Option | Default | CLI flag | What it does / when to change it |
| --- | --- | --- | --- |
| Face selector mode | **`one`** | `--face-selector-mode one` | Swaps one face per frame (first face after `large-small` ordering and optional gender/race/age filters). Most stable for single-face target images and videos. |
| Reference face distance | `0.40` | `--reference-face-distance 0.40` | Matching threshold used only in `reference` mode. Higher = looser/more forgiving (more stable), lower = stricter. |
| Face tracker score | `0.20` | `--face-tracker-score 0.20` | `0` disables the tracker; `> 0` recovers faces from neighbouring frames when a detection drops out (recommended for video). |
| Temporal consistency | **`0.35`** | `--face-swapper-temporal-consistency 0.35` | Optical flow (DIS, Farneback fallback) + EMA of landmarks, masks and swapped output; reduces flicker/tremor in video. `0` disables it. Lower it (e.g. `0.2`) for very fast motion; raise slightly for static talking-head clips. Harmless on single images. |
| Identity lock | **`0.50`** | `--face-swapper-identity-lock 0.50` | Blends each face's identity embedding with the anchor from the start of the track to stop identity drift. `0` disables it. |
| Face enhancer model | `none` (disabled) | `--face-enhancer-model <model>` | Off by default to keep CPU Spaces fast. Pick e.g. `gfpgan_1.4`, `gpen_bfr_512` or `codeformer` to enable restoration. |
| Face enhancer blend | `80` | `--face-enhancer-blend 80` | Percentage of the enhanced face blended into the result. |
| Face enhancer weight | `0.50` | `--face-enhancer-weight 0.50` | Weight input used by enhancers that support it. |
| Enhancer texture strength | **`0.35`** | `--face-enhancer-texture-strength 0.35` | Re-injects high-frequency detail from the original crop into the enhanced face (anti-"plastic look"); also enables native 2K/4K detail (boost capped at 4× and 2048 px). `0` disables. Only effective when a Face Enhancer is selected. |
| Enhancer color match | **`0.50`** | `--face-enhancer-color-match 0.50` | Matches lighting/color statistics of the enhanced face to the original face in LAB space (Reinhard style). `0` disables. |
| Enhancer mask feather | **`20`** | `--face-enhancer-mask-feather 20` | Softens the edge of the enhancement mask for seamless blending (0–100, step 5). `0` = hard edge. |
| NSFW content filter | **ON** | `--nsfw-filter` / `--no-nsfw-filter` | Optional per-job toggle (see below). |

> 💡 If the target is a low-resolution/old video, keep texture strength around `0.25–0.35`; for
> high-resolution (2K/4K) sources you can try `0.4–0.5`. Set color match to `0.5` for mixed
> lighting; lower it if the original face is heavily color-graded.

### Face selector modes: `one` vs `reference` vs `many`

- **`one` (default)** — chooses the single face per frame according to the selector order
  (`large-small`: largest face first) and filters. Best for the typical single-person target
  image or video. Combined with the face tracker (`0.20`) it is the most stable choice.
- **`reference`** — reads the face(s) in the target's reference frame (`--reference-frame-number`,
  default `0`) and swaps the faces in all frames that are similar to the reference face using
  `Reference Face Distance`. Use this for **multi-person videos** when you want to keep swapping
  the same person who appears in the first frame. If frame 0 has no detectable face, `reference`
  swaps nothing; fall back to `one`. For a single-face image it behaves like `one`; on multi-face
  images it may also match other similar-looking people.
- **`many`** — swaps **all** detected faces in every frame (useful for group shots).

### Face enhancer restoration (anti-"plastic look")

When a Face Enhancer is selected, the enhancer output is post-processed in this order:

1. **Color match** (`color_match`, default `0.5`) — LAB statistics transfer to match the
   surrounding/real face illumination.
2. **Texture re-injection** (`texture_strength`, default `0.35`) — adds the original face's
   high-frequency detail layer (pores, fine lines, hair strands) back into the enhanced crop and
   enables the native detail pathway (up to 4× boost, capped at 2048 px) so 2K/4K targets keep
   real detail instead of only upscaling the model output.
3. **Mask feather** (`mask_feather`, default `20`) — Gaussian feathering of the paste-back mask
   (`resolve_feather_radius`) for a seamless edge.

Set any value to `0` to disable that stage. The Face Enhancer is disabled by default
(`FACE_ENHANCER_MODEL=none`); the restoration defaults are pre-filled so selecting an enhancer
immediately fixes the over-smoothed "plastic" look without extra tuning.

## How the optional NSFW filter works

Upstream FaceFusion 3.10.1 always runs `content_analyser` on the target and aborts with error code 3
when NSFW content is detected. It also checks a CRC of `facefusion/content_analyser.py`
(`core.common_pre_check`).

`facefusion_patches.py` patches **only** these upstream files in the runtime copy of FaceFusion:

- `facefusion/program.py` — adds `--nsfw-filter` / `--no-nsfw-filter` (default: enabled)
- `facefusion/args.py` — stores the flag in FaceFusion's state
- `facefusion/workflows/to_image.py` and `facefusion/workflows/to_video.py` — skip
  `content_analyser.analyse_*` only when the flag is explicitly `False`

`facefusion/content_analyser.py` and the model files are **not** modified, so the upstream
integrity check keeps passing. Without `--no-nsfw-filter`, the behaviour is identical to upstream.

The same patch file also fixes a robustness issue in `facefusion/download.py`: upstream busy-waits
forever when `curl` exits early (e.g. after a transient network error) and skips a file when the
initial size probe fails. The patch adds bounded retries for both cases, so a network hiccup ends
in a clean error message instead of a hung job. It also includes the ZeroGPU `nvidia-smi` fix and
FFmpeg 4.4 compatibility (`-fps_mode` → `-vsync`, ffprobe `stream_side_data` fallback). The overlay
files it writes are disjoint from these patched upstream files, so both compose cleanly and are
idempotent.

- ✅ Checkbox checked (default) → `--nsfw-filter` is passed.
- ⬜ Checkbox unchecked → `--no-nsfw-filter` is passed and the content analyser is skipped.
- 🔒 Want to lock the filter ON for a public deployment? Set the Space variable
  `ALLOW_NSFW_TOGGLE=false`; the checkbox then becomes read-only and the filter is always enabled.

## Optional advanced features

### Diffusion identity / restoration models (runtime download)

`requirements.txt` installs `torch`, `diffusers`, `pillow`, `transformers`, `accelerate` and
`safetensors`, so the enhanced runtime can back `diffusion_identity` (face swapper) and
`diffusion_restoration` (face enhancer) with Diffusers pipelines. **No weights are baked locally or
in the Space repo by default.** They are downloaded lazily from the Hugging Face Hub when the first
diffusion job runs, into the Hugging Face cache (`HF_HOME`; the app sets it to
`<runtime-root>/huggingface` — `/data/facefusion-runtime/huggingface` when persistent `/data` is
mounted, otherwise `/tmp/facefusion-runtime/huggingface`).

The built-in defaults need **no Space variables**:

- `FACEFUSION_DIFFUSION_MODEL_PATH`: `stabilityai/stable-diffusion-xl-base-1.0` (`variant="fp16"`)
- `FACEFUSION_DIFFUSION_KIND`: `instantid`
- InstantID: `FACEFUSION_DIFFUSION_CONTROLNET_PATH=InstantX/InstantID` (subfolder `ControlNetModel`)
  and `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH=InstantX/InstantID` (`ip-adapter.bin`)
- IP-Adapter instead: set `FACEFUSION_DIFFUSION_KIND=ip_adapter`; adapter default is
  `h94/IP-Adapter` (`subfolder=sdxl_models`, `weight_name=ip-adapter_sdxl.safetensors`, image encoder
  `sdxl_models/image_encoder`); ControlNet is not needed in this mode.

The first diffusion job downloads ~6.6 GB (SDXL fp16) plus ~4 GB (InstantID) or ~4.2 GB
(IP-Adapter) from HF Hub and loads the pipeline, so expect several minutes of waiting before the
first diffusion result. Requirements: Space **network access** enabled, ~15 GB free disk (the
Space disk is ephemeral unless you use persistent storage), and `HF_TOKEN` only for gated/private
repos. `diffusion_restoration` uses just the SDXL base via image-to-image and needs no adapter.

Optional overrides (Space → Settings → Variables or local environment):

- Model references accept either a Hugging Face **repo ID** (`org/name`) or a **local path**
  (offline/special deployments): `FACEFUSION_DIFFUSION_MODEL_PATH`,
  `FACEFUSION_DIFFUSION_KIND` (`instantid`, `ip_adapter`, `pulid`, `supir`),
  `FACEFUSION_DIFFUSION_CONTROLNET_PATH`, `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH`.
- Repo layout overrides: `FACEFUSION_DIFFUSION_VARIANT` (default `auto`, which uses `fp16` for
  SDXL repos; set `none` to disable), `FACEFUSION_DIFFUSION_CONTROLNET_SUBFOLDER`,
  `FACEFUSION_DIFFUSION_IP_ADAPTER_SUBFOLDER`, `FACEFUSION_DIFFUSION_IP_ADAPTER_WEIGHT`,
  `FACEFUSION_DIFFUSION_IP_ADAPTER_IMAGE_ENCODER_FOLDER`.
- Sampling: `FACEFUSION_DIFFUSION_DEVICE` (`cuda`, `cuda:0`, `cpu`), `FACEFUSION_DIFFUSION_STEPS`
  (`25`), `FACEFUSION_DIFFUSION_GUIDANCE_SCALE` (`5.0`), `FACEFUSION_DIFFUSION_STRENGTH` (`0.45`),
  `FACEFUSION_DIFFUSION_SEED` (`0`), `FACEFUSION_DIFFUSION_SIZE` (`1024`),
  `FACEFUSION_DIFFUSION_PROMPT`, `FACEFUSION_DIFFUSION_NEGATIVE_PROMPT`;
  `FACEFUSION_DIFFUSION_TASK` is kept for compatibility.
- To keep downloads across restarts, set `HF_HOME` to a persistent path (e.g.
  `/data/huggingface`). `download_diffusion_models.py` is an optional offline helper that can
  pre-download weights into a folder and print the corresponding local environment variables; it is
  not required for the runtime download.

The `diffusion_identity` swapper uses the source face ArcFace embedding with the vendored InstantID
pipeline (IdentityNet ControlNet + `ip-adapter.bin`) when `kind=instantid`, or standard IP-Adapter
image-to-image when `kind=ip_adapter`. `ip-adapter` mode is a good fallback if InstantID stays close
to the target's original face. `diffusion_restoration` runs image-to-image on the face crop.
`kind=pulid` is accepted by the config loader for experiments, but the upstream PuLID-v1.1
checkpoint needs the separate PuLID code/EVA-CLIP/identity-encoder stack (not bundled); use
`instantid` or `ip_adapter` for a working setup.

`diffusion_identity` is appended to the swapper dropdown (pixel boost `1024x1024`) and
`diffusion_restoration` to the enhancer dropdown whenever the packages are installed and the model
reference is a valid HF repo ID or existing local path. The default ONNX models are unaffected. On
an L4 (24 GB) SDXL + InstantID loads in fp16 (~10 GB VRAM); per-frame diffusion costs seconds —
reserve it for images or very short clips. Free CPU Spaces: expect very slow inference and high RAM
use; the first diffusion job also downloads the weights.

### Inference engines / TensorRT

All bundled models are `.onnx` and run through ONNX Runtime (`CUDAExecutionProvider` when a CUDA
GPU is visible, otherwise CPU). Set `FACEFUSION_USE_TRT=1` to insert the ONNX Runtime
`TensorrtExecutionProvider` first when your `onnxruntime-gpu` build provides it. The enhanced
`engines.py` module additionally dispatches `.pt/.pth/.torchscript/.ts` models to a Torch engine
and `.engine/.trt/.plan` models to a native TensorRT engine when `torch`/`tensorrt` are installed
(only relevant if you swap in custom exported models).

## Deploy to Hugging Face Spaces

1. Create a new Space at <https://huggingface.co/new-space> with **SDK: Gradio**.
   Any hardware works; **CPU basic (free)** is fine for images, a GPU is recommended for video.
2. Upload/copy these files to the Space repository root:
   `README.md`, `app.py`, `facefusion_patches.py`, `requirements.txt`, `packages.txt`, `.gitignore`.
3. Commit. Spaces installs `packages.txt` + `requirements.txt`, then runs `app.py` on
   Python 3.12 with Gradio 5.50.0. Diffusion weights are not uploaded: they are downloaded from
   Hugging Face Hub at runtime on the first diffusion job (`download_diffusion_models.py` is only an
   optional offline helper).
4. On first start the app downloads the FaceFusion source (~1.5 MB), applies the patches + overlay,
   and starts prefetching `PREFETCH_MODELS` (default `inswapper_128`) and shared models in the
   background (~2 GB total across all models). The UI is usable immediately; the first job waits
   until models are ready (a few minutes on a fast Space network). Space logs show
   `[prefetch] Modellər hazırdır.` when everything is cached.
5. Make sure **network access** is enabled in the Space settings (Settings → Network access);
   the app needs GitHub and Hugging Face / GitHub release downloads for the source and models, and
   Hugging Face Hub access for the runtime diffusion downloads.

> ℹ️ Spaces disk is ephemeral. After a restart/factory rebuild the FaceFusion source and models are
> downloaded again. Use persistent storage or a Docker Space with baked models if you need faster
> cold starts.

### Environment variables (Space → Settings → Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `ALLOW_NSFW_TOGGLE` | `true` | Set to `false` to lock the NSFW filter ON (checkbox read-only) |
| `PREFETCH_MODELS` | `inswapper_128` | Comma-separated swapper models to prefetch at startup (e.g. `inswapper_128,hyperswap_1a_256`) |
| `FACEFUSION_FACE_ENHANCER_MODEL` | `none` | Default Face Enhancer model (`none`, `gfpgan_1.4`, `gpen_bfr_512`, `codeformer`, …) |
| `FACEFUSION_EXPRESSION_RESTORER_MODEL` | `none` | Default Expression Restorer model (`none` or `live_portrait`) |
| `FACEFUSION_FACE_SWAPPER_TEMPORAL_CONSISTENCY` | `0.35` | Default temporal consistency (0–1) |
| `FACEFUSION_FACE_SWAPPER_IDENTITY_LOCK` | `0.5` | Default identity lock (0–1) |
| `FACEFUSION_FACE_ENHANCER_TEXTURE_STRENGTH` | `0.35` | Default enhancer texture strength (0–1) |
| `FACEFUSION_FACE_ENHANCER_COLOR_MATCH` | `0.5` | Default enhancer color match (0–1) |
| `FACEFUSION_FACE_ENHANCER_MASK_FEATHER` | `20` | Default enhancer mask feather (0–100, step 5) |
| `FACEFUSION_FACE_DETECTOR_MODEL` | `yolo_face` | Default detector (`yolo_face`, `retinaface`, `scrfd`, `yunet`, `many`) |
| `FACEFUSION_FACE_DETECTOR_SIZE` | `640x640` | Default detector size |
| `FACEFUSION_FACE_DETECTOR_SCORE` | `0.40` | Default detector confidence threshold |
| `FACEFUSION_FACE_DETECTOR_ANGLES` | `0,90,180,270` | Default detector angles (comma separated) |
| `FACEFUSION_FACE_LANDMARKER_MODEL` | `2dfan4` | Default landmarker (`2dfan4`, `peppa_wutz`, `hrffa`, `many`) |
| `FACEFUSION_FACE_TRACKER_SCORE` | `0.20` | Default face tracker score (0–0.5; 0 disables) |
| `FACEFUSION_REFERENCE_FACE_DISTANCE` | `0.40` | Default reference face distance |
| `FACEFUSION_DIFFUSION_MODEL_PATH` | `stabilityai/stable-diffusion-xl-base-1.0` | HF repo ID or local path of the SDXL base; downloaded lazily at runtime into `HF_HOME` |
| `FACEFUSION_DIFFUSION_KIND` | `instantid` | `instantid`, `ip_adapter`, `pulid` (experimental) or `supir` |
| `FACEFUSION_DIFFUSION_CONTROLNET_PATH` | `InstantX/InstantID` for `instantid` | HF repo ID or local InstantID `ControlNetModel` directory |
| `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH` | `InstantX/InstantID` for `instantid`; `h94/IP-Adapter` for `ip_adapter` | HF repo ID or local `ip-adapter.bin` / IP-Adapter folder or file |
| `FACEFUSION_DIFFUSION_VARIANT` | `auto` (`fp16` for SDXL repos) | Model variant; set `none` for repos without fp16 safetensors |
| `FACEFUSION_DIFFUSION_CONTROLNET_SUBFOLDER` / `IP_ADAPTER_SUBFOLDER` / `IP_ADAPTER_WEIGHT` / `IP_ADAPTER_IMAGE_ENCODER_FOLDER` | repo defaults (`ControlNetModel`, `sdxl_models`, `ip-adapter_sdxl.safetensors`, `image_encoder`) | Override repo layout for custom/custom-adapter repos |
| `FACEFUSION_DIFFUSION_DEVICE` | auto | `cuda`, `cuda:0`, `cpu`, … (auto-detected if unset) |
| `FACEFUSION_DIFFUSION_STEPS` / `GUIDANCE_SCALE` / `STRENGTH` / `SEED` / `SIZE` | `25` / `5.0` / `0.45` / `0` / `1024` | Diffusion sampling parameters (prefix `FACEFUSION_DIFFUSION_`) |
| `FACEFUSION_DIFFUSION_PROMPT` / `NEGATIVE_PROMPT` | built-in natural-skin prompt | Override the text guidance for diffusion identity/restoration |
| `HF_HOME` | `<runtime-root>/huggingface` | Hugging Face download cache; set to `/data/huggingface` to keep diffusion weights across restarts (app sets it only if unset) |
| `FACEFUSION_USE_TRT` | `0` | Set to `1` to put ONNX Runtime `TensorrtExecutionProvider` first |
| `MAX_VIDEO_SECONDS` | `8` CPU / `300` GPU | Rejects longer target videos before processing |
| `JOB_TIMEOUT_SECONDS` | `1800` CPU / `3600` GPU | Hard timeout for a single FaceFusion run |
| `PREFETCH_TIMEOUT_SECONDS` | `1200` | Hard timeout for each background model-prefetch run |
| `EXECUTION_THREAD_COUNT` | `min(8, CPU count)` (GPU: `min(8, max(4, CPU count))`) | FaceFusion `--execution-thread-count` (1–32) |
| `FACEFUSION_WORKFLOW_STRATEGY` | `disk` | `disk` or `memory` workflow strategy |
| `FACEFUSION_LOG_LEVEL` | `info` | `error`, `warn`, `info` or `debug` |
| `FACEFUSION_DIR` | `<tmp>/facefusion-runtime/facefusion` | Override where FaceFusion is extracted |
| `FACEFUSION_RUNTIME_DIR` | `<tmp>/facefusion-runtime` | Parent directory for the runtime copy |
| `FACEFUSION_WORK_DIR` | `<tmp>/facefusion-work` | Temporary per-job directories |
| `FACEFUSION_OUTPUT_DIR` | `<tmp>/facefusion-outputs` | Finished results served to the UI |

## Performance notes (CPU vs GPU)

- **CPU basic (2 vCPU, 16 GB RAM, free)** — image face swap works, usually tens of seconds per image
  including Python/ONNX startup. Video is slow: keep clips short and/or reduce **Çıxış FPS** (10 or
  5 FPS) to process fewer frames; `MAX_VIDEO_SECONDS` defaults to 8 s on CPU. Face Enhancer adds
  extra time; temporal consistency (DIS optical flow) is tuned to be cheap, but on CPU you can set
  it lower (`0.2`) if needed. Peak disk usage is ~2 GB of models in `/tmp`.
- **GPU** — the app auto-detects `CUDAExecutionProvider` (only if `onnxruntime-gpu` is installed
  and an NVIDIA device is visible). `requirements.txt` already ships
  `onnxruntime-gpu[cuda,cudnn]==1.26.0`. To use a GPU Space, change hardware to a GPU flavor
  (e.g. L4 / A10G) and restart/rebuild. Check the log line at startup / status line in the UI for
  `GPU (CUDA)`. On CPU-only Spaces the same requirements fall back to `CPUExecutionProvider`.
- All **14 ONNX swapper models** are offered in the dropdown; the prefetch list only downloads
  `PREFETCH_MODELS` (default `inswapper_128`) plus shared models, and any other model is downloaded
  on first use. Models have their own licenses (e.g. `inswapper_128` is marked *Non-Commercial* by
  upstream); check them before commercial use.
- The **Face Enhancer** is disabled by default. Select one in the accordion if you want it; its
  restoration sliders (texture `0.35`, color match `0.5`, mask feather `20`) are already set to the
  recommended anti-plastic defaults.

## Local run (optional)

```bash
# Ubuntu/Debian
sudo apt-get install -y ffmpeg curl libglib2.0-0 libgomp1

python3.12 -m venv .venv && source .venv/bin/activate
pip install "gradio==5.50.0" -r requirements.txt
python app.py
```

For the optional diffusion models no local download is required: the default configuration pulls
`stabilityai/stable-diffusion-xl-base-1.0` and `InstantX/InstantID` from Hugging Face Hub on the
first diffusion job. To use IP-Adapter instead (or a local copy), override the variables:

```bash
# standard IP-Adapter SDXL (downloaded from h94/IP-Adapter on first use)
export FACEFUSION_DIFFUSION_KIND=ip_adapter

# or point at local paths / pre-downloaded weights (optional)
# python download_diffusion_models.py --output-dir /path/to/facefusion-diffusion
# export FACEFUSION_DIFFUSION_MODEL_PATH=/path/to/facefusion-diffusion/sdxl-base-1.0
# export FACEFUSION_DIFFUSION_KIND=instantid
# export FACEFUSION_DIFFUSION_CONTROLNET_PATH=/path/to/facefusion-diffusion/instantid/ControlNetModel
# export FACEFUSION_DIFFUSION_IP_ADAPTER_PATH=/path/to/facefusion-diffusion/instantid/ip-adapter.bin
```

The app sets `HF_HOME=<runtime-root>/huggingface` by default; set `HF_HOME=/data/huggingface` (or
another persistent path) to keep downloaded weights across restarts.

The app listens on `0.0.0.0:7860` (override with `PORT`). It works with network access; missing
`ffmpeg`/`ffprobe`/`curl` are reported in the UI status message.

## Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `❌ FaceFusion hazırlana bilmədi: ...` | Source download failed (no network / GitHub blocked) or patch mismatch. Check Space network access and restart. |
| Job hangs on the first run | Models are still downloading/prefetching (~2 GB). Wait for the Space logs line `[prefetch] Modellər hazırdır.` |
| `no source face detected` | The source image has no clearly visible frontal face. Use a sharper, front-facing photo. |
| `FaceFusion uğursuz oldu (çıxış kodu 1)` while NSFW filter is ON | The target may have been blocked by the content analyser, or no face was found / unsupported media. If you own the content and it is lawful, untick the filter and retry. |
| `reference` mode does nothing on a video | The reference frame (default frame 0) has no clearly detectable face. Use `one` (default) for single-face videos or change `--reference-frame-number`. |
| Video flickers between frames | Keep **Temporal Consistency** at `0.35` (or raise slightly) and **Face Tracker Score** > 0 (`0.20`). Lower temporal consistency if fast motion causes ghosting. |
| Enhanced face looks waxy/plastic | Keep a Face Enhancer selected; keep **Texture Strength** around `0.35` (higher for high-res sources), **Color Match** `0.5`, **Mask Feather** `20`. Setting all three to 0 reproduces the old behaviour. |
| First diffusion job waits several minutes | Normal on first use: SDXL fp16 (~6.6 GB) + InstantID/IP-Adapter (~4 GB) are downloading from HF Hub into `HF_HOME` and loading. Watch Space logs; subsequent jobs reuse the cache (set `HF_HOME=/data/huggingface` to persist it). |
| Diffusion model missing from dropdown | `requirements.txt` installs `torch`, `diffusers`, `pillow`, `transformers`, `accelerate`, `huggingface_hub`; check `FACEFUSION_DIFFUSION_MODEL_PATH` is unset (default repo ID) or set to a valid HF repo ID / existing local path. See the diffusion section. |
| Diffusion job fails with `diffusion backend unavailable` | Check `FACEFUSION_DIFFUSION_KIND` and matching references: `instantid` needs `FACEFUSION_DIFFUSION_CONTROLNET_PATH` + `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH`; `ip_adapter` needs `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH`; each value must be a valid HF repo ID or existing local path. |
| HF Hub download error (`max retries`, `connection`, `401/403`) | Enable Space network access, free disk (~15 GB), and set `HF_TOKEN` only if you override to a gated/private repo. Public defaults need no token. |
| CUDA out of memory with diffusion | Close other jobs and use one diffusion face at a time; SDXL + InstantID uses ~10 GB VRAM. Lower `FACEFUSION_DIFFUSION_SIZE` (e.g. `768`) or use `FACEFUSION_DIFFUSION_DEVICE=cpu` (very slow) / the ONNX models. |
| `Video ... saniyədir, maksimum icazə verilən uzunluq ...` | Video exceeds `MAX_VIDEO_SECONDS`. Trim it or raise the variable. |
| Build fails in `packages.txt` | Check the package names for the current Spaces base image; `ffmpeg`, `curl`, `libglib2.0-0`, `libgomp1` are correct for current Ubuntu-based images. |
| GPU not used | `onnxruntime-gpu` is not available or no NVIDIA device is visible; see the GPU section. |

## Acceptable use

This Space is a technical demo of an open-source face manipulation tool. By using it you agree that:

- You will **only** upload media of yourself or people who gave you **explicit consent**.
- You will **never** process imagery of **minors** or create **non-consensual intimate** content.
- You will **not** use it for fraud, impersonation, harassment, defamation, or to mislead anyone
  about a real person's words/actions.
- Disabling the NSFW filter does **not** change these rules. You are solely responsible for what
  you upload and produce and for complying with the laws of your jurisdiction.
- You will respect FaceFusion's **OpenRAIL-AS** license and the licenses of the individual models.

If you deploy a public Space, set `ALLOW_NSFW_TOGGLE=false` if you want to enforce the filter, and
consider adding authentication or a content policy.

## Credits and licenses

- [FaceFusion](https://github.com/facefusion/facefusion) by Henry Ruhs — OpenRAIL-AS license.
- `inswapper_128` (InsightFace) and other models are distributed by the FaceFusion project under
  their respective licenses; several are non-commercial.
- This Space's UI/patch code is provided as-is for integration purposes.

---

## 🇦🇿 Azərbaycanca qısa təlimat

**Nə edir?** FaceFusion 3.10.1 əsasında şəkil və videoda üz dəyişdirmə edən Gradio Space.
Startup zamanı FaceFusion kodu yüklənir, `facefusion_patches.py` tətbiq edilir; bu fayl həm NSFW
açarı/FFmpeg uyğunluğu yamalarını, həm də **yeniləşdirilmiş FaceFusion modullarını** (temporal
consistency, identity lock, face enhancer bərpası, parser occlusion maskaları, opsional diffuziya
və engine dispatch) əhatə edən overlay-i özündə saxlayır. UI əsasən azərbaycancadır.

**Düzgün default dəyərlər (yeniliklərdən istifadə qaydası):**

| Parametr | Default | İzah |
| --- | --- | --- |
| Üz seçimi (`face selector`) | **`one`** | Kadrda bir (ən böyük/uyğun) üzü dəyişir — tək üzlü şəkil və videolar üçün ən stabil seçim. |
| `reference` rejimi | — | Çoxüzlu videoda **0-cı kadrda** görünən şəxsi kadrlar boyu saxlamaq üçün; `Reference Face Distance` (0.40) uyğunluq həddini tənzimləyir. 0-cı kadrda üz yoxdursa işləmir — `one` seçin. |
| `many` rejimi | — | Kadrdakı bütün üzləri dəyişir (qrup şəkilləri). |
| Face Tracker Score | `0.20` | `>0` qonşu kadrlardan itmiş üzü bərpa edir (video üçün tövsiyə olunur); `0` söndürür. |
| Temporal Consistency | **`0.35`** | Optik axın + landmark/mask/nəticə hamarlanması ilə kadrlar arası titrəməni azaldır. `0` söndürür; sürətli hərəkətdə `0.2`-yə endirin. Şəkillərə zərərsizdir. |
| Identity Lock | **`0.50`** | Üz trekinin başlanğıcındakı identity embedding-ə bağlayır, identity drift-i azaldır. `0` söndürür. |
| Face Enhancer modeli | `none` (söndürülüb) | Sürət üçün default söndürülüb; `gfpgan_1.4`, `gpen_bfr_512` və ya `codeformer` seçin. |
| Enhancer Texture Strength | **`0.35`** | Təkmilləşdirilmiş üzə orijinal dəri teksturasını qaytarır, «plastik görünüş»ü aradan qaldırır; 2K/4K detalları qoruyur (boost ≤4×, maks. 2048 px). `0` söndürür. |
| Enhancer Color Match | **`0.50`** | İşıq/rəng statistikasını orijinal üzlə uyğunlaşdırır (LAB/Reinhard). `0` söndürür. |
| Enhancer Mask Feather | **`20`** | Təkmilləşdirmə maskasının kənarını yumşaldır (0–100, addım 5). `0` sərt kənar. |
| NSFW filtri | **Aktiv** | Checkbox ilə iş üçün söndürülə bilər (`--no-nsfw-filter`). |

> 💡 Restorasiya parametrləri yalnız Face Enhancer seçildikdə işləyir və artıq tövsiyə olunan
> default-larla (0.35 / 0.5 / 20) hazırdır. Aşağı keyfiyyətli köhnə videolarda texture strength-i
> `0.25–0.35` saxlayın; 2K/4K mənbələrdə `0.4–0.5` yoxlaya bilərsiniz.

**NSFW filtri:** Standart olaraq **aktivdir**. İstəsəniz hər iş üçün checkbox-u söndürə bilərsiniz
(checkbox söndürüldükdə FaceFusion-a `--no-nsfw-filter` ötürülür və kontent analizatoru işləmir).
Filtri həmişə aktiv saxlamaq istəyirsinizsə, Space dəyişənlərinə `ALLOW_NSFW_TOGGLE=false` əlavə edin.

**Quraşdırma:**

1. Hugging Face-də yeni **Gradio** Space yaradın.
2. `README.md`, `app.py`, `facefusion_patches.py`, `requirements.txt`, `packages.txt`, `.gitignore`
   fayllarını Space repozitoriyasına yükləyin (əlavə fayl lazım deyil — overlay
   `facefusion_patches.py` içindədir). Diffuziya çəkilərini endirmək üçün
   `download_diffusion_models.py` köməkçisini də əlavə edə bilərsiniz.
3. Space-in **network access** ayarı aktiv olsun.
4. İlk işə düşmədə FaceFusion kodu (~1.5 MB) yüklənir və `PREFETCH_MODELS` (default
   `inswapper_128`) + ortaq modellər (~2 GB) fonda endirilir; ilk sorğu modellər hazır olana qədər
   gözləyə bilər. Loglarda `[prefetch] Modellər hazırdır.` yazısını görəndə hər şey hazırdır.
5. Bütün 14 ONNX face-swapper modeli UI-dadır; seçilən model ilk istifadədə avtomatik endirilir.
   `PREFETCH_MODELS=inswapper_128,hyperswap_1a_256` ilə ilkin endirilən modelləri artırmaq olar.

**Diffuziya modelləri (`diffusion_identity` / `diffusion_restoration`):** `requirements.txt` artıq
`torch`, `diffusers`, `pillow`, `transformers`, `accelerate` və `safetensors` quraşdırır; buna görə
modellər yalnız **lokal çəkilər konfiqurasiya edildikdə** UI-da görünür:

1. Çəkiləri lokal qovluğa endirin (Space-də persistent `/data` varsa `/data/facefusion-diffusion`):
   ```bash
   python download_diffusion_models.py --output-dir /path/to/facefusion-diffusion
   ```
   PowerShell-də skript `$env:...` sətirlərini də çap edir. Qovluq strukturu:
   `sdxl-base-1.0/` (SDXL fp16 əsas), `instantid/ControlNetModel/` + `instantid/ip-adapter.bin`,
   `ip-adapter/sdxl_models/ip-adapter_sdxl.safetensors` + `image_encoder/`, `pulid/pulid_v1.1.safetensors`.
2. Space → Settings → Variables (və ya lokal mühit) dəyişənlərini təyin edin:
   ```bash
   FACEFUSION_DIFFUSION_MODEL_PATH=/path/to/facefusion-diffusion/sdxl-base-1.0
   FACEFUSION_DIFFUSION_KIND=instantid
   FACEFUSION_DIFFUSION_CONTROLNET_PATH=/path/to/facefusion-diffusion/instantid/ControlNetModel
   FACEFUSION_DIFFUSION_IP_ADAPTER_PATH=/path/to/facefusion-diffusion/instantid/ip-adapter.bin
   ```
   Standart IP-Adapter SDXL üçün `FACEFUSION_DIFFUSION_KIND=ip_adapter` və
   `FACEFUSION_DIFFUSION_IP_ADAPTER_PATH=/path/to/facefusion-diffusion/ip-adapter` (qovluq və ya
   `.safetensors` faylı) kifayətdir; ControlNet lazım deyil. `diffusion_restoration` eyni
   `FACEFUSION_DIFFUSION_MODEL_PATH`-i image-to-image üçün istifadə edir, adapter çəkisi tələb etmir.
3. Əlavə parametrlər: `FACEFUSION_DIFFUSION_DEVICE`, `FACEFUSION_DIFFUSION_STEPS` (25),
   `FACEFUSION_DIFFUSION_GUIDANCE_SCALE` (5.0), `FACEFUSION_DIFFUSION_STRENGTH` (0.45),
   `FACEFUSION_DIFFUSION_SEED` (0), `FACEFUSION_DIFFUSION_SIZE` (1024),
   `FACEFUSION_DIFFUSION_PROMPT`, `FACEFUSION_DIFFUSION_NEGATIVE_PROMPT`.

`instantid` rejimi mənbə üzün ArcFace embedding-ini InstantID pipeline (IdentityNet ControlNet +
`ip-adapter.bin`) ilə istifadə edir; `ip_adapter` rejimi standart SDXL IP-Adapter image-to-image-dir.
`kind=pulid` konfiqurasiya səviyyəsində qəbul edilir, lakin PuLID-v1.1 üçün ayrıca PuLID kodu /
EVA-CLIP / identity-encoder stack lazımdır (paketə daxil deyil) — işlək qurulum üçün `instantid` və ya
`ip_adapter` seçin. `FACEFUSION_DIFFUSION_MODEL_PATH` mövcud deyilsə, modellər dropdown-da görünmür
və default ONNX modelləri dəyişməz işləyir. L4-də (24 GB) SDXL + InstantID fp16 yüklənir; ilk iş
pipeline yükləməsi üçün əlavə ~6–7 GB və bir neçə saniyə, hər kadr üçün isə bir neçə saniyə çəkir —
şəkillər və ya çox qısa kliplər üçün nəzərdə tutulub.

**Engine / TensorRT:** Bütün standart modellər `.onnx`-dur və ONNX Runtime ilə işləyir (CUDA varsa
`CUDAExecutionProvider`, yoxdursa CPU). `FACEFUSION_USE_TRT=1` ONNX Runtime-un TensorRT provayderini
önə qoyur. Əlavə olaraq `.pt/.pth/.torchscript/.ts` faylları Torch engine-ə, `.engine/.trt/.plan`
faylları isə native TensorRT engine-ə yönləndirilir (`torch`/`tensorrt` quraşdırılıbsa).

**Vacib qaydalar:** Yalnız **özünüzə məxsus** və ya **açıq razılıq aldığınız** şəxslərin
şəkil/videolarını yükləyin. **Yetkinlik yaşına çatmayanlar**, **razılığı olmayan intim kontent**,
dələduzluq və ya başqasını təqlid etmək qəti qadağandır. NSFW filtrini söndürmək bu qaydaları
dəyişmir — məsuliyyət tamamilə istifadəçinin üzərindədir. FaceFusion-un OpenRAIL-AS lisenziyasına
və modellərin öz lisenziyalarına əməl edin.

**CPU-da video yavaşdır:** Video üçün `MAX_VIDEO_SECONDS` (CPU-da default 8 san, GPU-da 300 san)
və **Çıxış FPS** (10 və ya 5) parametrlərindən istifadə edin. Grantlı Space üçün
`requirements.txt` artıq `onnxruntime-gpu[cuda,cudnn]==1.26.0` saxlayır; Space-i GPU avadanlığına
(L4 / A10G) keçirib yenidən başladın, loglarda `GPU (CUDA)` görünməlidir.
