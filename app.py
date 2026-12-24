
"""FaceFusion Space - Gradio front-end for FaceFusion with an optional NSFW filter.

The Space downloads a pinned FaceFusion release (3.10.1) at startup, applies
`facefusion_patches.py` (adds `--nsfw-filter/--no-nsfw-filter` and makes model
downloads retry instead of hanging) and runs `facefusion.py headless-run` as a
subprocess for every job.

Features in this version:
- Dedicated GPU (NVIDIA L4 / CUDA) optimization with safe fallback to CPU or ZeroGPU.
- Automatic `nvidia/*/lib` LD_LIBRARY_PATH injection for onnxruntime-gpu / cuDNN.
- Real-time unbuffered subprocess log streaming (handles tqdm `\\r` progress lines).
- Detailed progress reporting for tarball download, extraction, model downloads,
  frame extraction/analysis/processing/merging — including `%`, remaining `%`, and ETA.
- Live log panel in both Image and Video Gradio tabs.
- Enhanced FaceFusion runtime overlay applied from `facefusion_patches.py`:
  temporal consistency (0.35) and identity lock (0.5) for the face swapper,
  face enhancer restoration to avoid the "plastic look" (texture 0.35, color
  match 0.5, mask feather 20), parser occlusion masks, extension based engine
  dispatch and optional diffusion identity/restoration models.
"""

from __future__ import annotations

import collections
import importlib.util
import os
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid
import zlib
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Generator, Optional, Tuple

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")


def _inject_nvidia_lib_paths() -> None:
    """Prepend pip-installed nvidia/*/lib directories to LD_LIBRARY_PATH for CUDA/cuDNN."""
    lib_dirs = []
    for entry in sys.path:
        if not entry:
            continue
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for lib_dir in nvidia_root.glob("*/lib"):
            if lib_dir.is_dir():
                lib_dirs.append(str(lib_dir))
    if not lib_dirs:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    existing = [p for p in current.split(os.pathsep) if p]
    merged = []
    for p in [*lib_dirs, *existing]:
        if p not in merged:
            merged.append(p)
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(merged)


_inject_nvidia_lib_paths()

import gradio as gr  # noqa: E402  (must be imported after the env vars above)

# On a dedicated NVIDIA L4 Space `spaces` is usually not needed (or not in ZeroGPU mode).
# Keep it optional so the same file works seamlessly on both dedicated L4 and ZeroGPU.
try:
    import spaces  # noqa: E402
    _HAS_SPACES = True
except Exception:  # noqa: BLE001
    spaces = None  # type: ignore[assignment]
    _HAS_SPACES = False

IS_ZEROGPU = _HAS_SPACES and os.environ.get("SPACES_ZERO_GPU", "").strip().lower() in ("1", "true", "yes")


def gpu_decorator(duration: int = 300) -> Callable:
    """Apply @spaces.GPU only when actually running on Hugging Face ZeroGPU."""
    if IS_ZEROGPU and spaces is not None:
        return spaces.GPU(duration=duration)

    def _identity(fn: Callable) -> Callable:
        return fn

    return _identity


from facefusion_patches import apply_patch  # noqa: E402

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

FACEFUSION_VERSION = "3.10.1"
FACEFUSION_COMMIT = "816ece1dace81bb70ba670e35f5cc997dfb490a0"
FACEFUSION_TARBALL_URL = f"https://codeload.github.com/facefusion/facefusion/tar.gz/{FACEFUSION_COMMIT}"

APP_DIR = Path(__file__).resolve().parent
_TEMP_ROOT = Path(tempfile.gettempdir())
# On Spaces with persistent storage (`/data` mounted, paid option) the FaceFusion
# source and downloaded models survive restarts; otherwise /tmp is ephemeral.
_PERSISTENT_ROOT = Path("/data")
_DEFAULT_RUNTIME_ROOT = (
    _PERSISTENT_ROOT / "facefusion-runtime"
    if _PERSISTENT_ROOT.is_dir() and os.access(str(_PERSISTENT_ROOT), os.W_OK)
    else _TEMP_ROOT / "facefusion-runtime"
)
RUNTIME_ROOT = Path(os.environ.get("FACEFUSION_RUNTIME_DIR", str(_DEFAULT_RUNTIME_ROOT)))
FACEFUSION_DIR = Path(os.environ.get("FACEFUSION_DIR", str(RUNTIME_ROOT / "facefusion")))
WORK_ROOT = Path(os.environ.get("FACEFUSION_WORK_DIR", str(_TEMP_ROOT / "facefusion-work")))
OUTPUT_DIR = Path(os.environ.get("FACEFUSION_OUTPUT_DIR", str(_TEMP_ROOT / "facefusion-outputs")))
PYTHON = os.environ.get("FACEFUSION_PYTHON", sys.executable)

ALLOW_NSFW_TOGGLE = os.environ.get("ALLOW_NSFW_TOGGLE", "true").strip().lower() not in ("0", "false", "no", "off")
FACEFUSION_LOG_LEVEL = os.environ.get("FACEFUSION_LOG_LEVEL", "info").strip().lower() or "info"
if FACEFUSION_LOG_LEVEL not in ("error", "warn", "info", "debug"):
    FACEFUSION_LOG_LEVEL = "info"
WORKFLOW_STRATEGY = os.environ.get("FACEFUSION_WORKFLOW_STRATEGY", "disk").strip().lower()
if WORKFLOW_STRATEGY not in ("disk", "memory"):
    WORKFLOW_STRATEGY = "disk"

SOURCE_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TARGET_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TARGET_VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}

DEFAULT_MODEL = "inswapper_128"

# Every face-swapper model shipped with FaceFusion 3.10.1, in the same order
# as the upstream `FaceSwapperModel` literal. Sizes (MB) are the actual
# downloads of the .onnx files, including the extra converter model where one
# is required (`extras`).
MODEL_META: Dict[str, Dict[str, Any]] = {
    "alphaface_256": {
        "vendor": "AlphaFace",
        "license": "Non-Commercial",
        "size_mb": 555.6,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "AlphaFace modeli (2026).",
    },
    "blendswap_256": {
        "vendor": "mapooon",
        "license": "Non-Commercial",
        "size_mb": 1661.4,
        "extras": [],
        "boosts": ["256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "Ən böyük fayl (~1.66 GB) — ilk endirmə uzun çəkə bilər.",
    },
    "ghost_1_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 537.0,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever GHOST modeli (1/3).",
    },
    "ghost_2_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 760.8,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever GHOST modeli (2/3).",
    },
    "ghost_3_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 877.6,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever GHOST modeli (3/3).",
    },
    "hififace_unofficial_256": {
        "vendor": "GuijiAI",
        "license": "Unknown",
        "size_mb": 225.9,
        "extras": ["crossface_hififace.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "HiFiFace (rəsmi olmayan port).",
    },
    "hyperswap_1a_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion hyperswap modeli (1a/3).",
    },
    "hyperswap_1b_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion hyperswap modeli (1b/3).",
    },
    "hyperswap_1c_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion hyperswap modeli (1c/3).",
    },
    "inswapper_128": {
        "vendor": "InsightFace",
        "license": "Non-Commercial",
        "size_mb": 555.3,
        "extras": [],
        "boosts": ["128x128", "256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "InsightFace inSwapper — sürətli, standart seçim.",
    },
    "inswapper_128_fp16": {
        "vendor": "InsightFace",
        "license": "Non-Commercial",
        "size_mb": 277.7,
        "extras": [],
        "boosts": ["128x128", "256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "inswapper_128-in fp16 versiyası — L4 GPU-da həm sürətli, həm az VRAM istifadə edir.",
    },
    "simswap_256": {
        "vendor": "neuralchen",
        "license": "Non-Commercial",
        "size_mb": 242.5,
        "extras": ["crossface_simswap.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "SimSwap 256 modeli.",
    },
    "simswap_unofficial_512": {
        "vendor": "neuralchen",
        "license": "Non-Commercial",
        "size_mb": 261.3,
        "extras": ["crossface_simswap.onnx"],
        "boosts": ["512x512", "768x768", "1024x1024"],
        "note": "SimSwap 512 (rəsmi olmayan) modeli.",
    },
    "uniface_256": {
        "vendor": "xc-csc101",
        "license": "Unknown",
        "size_mb": 407.0,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "UniFace modeli.",
    },
}
MODEL_ORDER = list(MODEL_META.keys())

DIFFUSION_SWAPPER_MODEL = "diffusion_identity"
DIFFUSION_ENHANCER_MODEL = "diffusion_restoration"
# Hugging Face Hub repo used by default; weights are downloaded lazily at runtime
# (first diffusion job) into the Hugging Face cache. Override with a local path
# or another repo ID through FACEFUSION_DIFFUSION_MODEL_PATH.
DEFAULT_DIFFUSION_MODEL_PATH = "stabilityai/stable-diffusion-xl-base-1.0"
DIFFUSION_PACKAGES = ("torch", "diffusers", "PIL", "transformers", "accelerate", "huggingface_hub")


def _is_hf_repo_id(value: str) -> bool:
    value = value.strip()
    if not value or "\\" in value or value.startswith(("/", "./", "../", "~")):
        return False
    if re.match(r"^[A-Za-z]:", value):
        return False
    parts = value.split("/")
    if len(parts) != 2:
        return False
    return all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part) is not None for part in parts)


def _diffusion_model_ref() -> str:
    raw_path = os.environ.get("FACEFUSION_DIFFUSION_MODEL_PATH", "").strip()
    return raw_path or DEFAULT_DIFFUSION_MODEL_PATH


def _diffusion_ready() -> bool:
    """True when diffusion packages are installed and a local path or HF repo ID is configured."""
    model_ref = _diffusion_model_ref()
    if not (Path(model_ref).exists() or _is_hf_repo_id(model_ref)):
        return False
    try:
        for package_name in DIFFUSION_PACKAGES:
            if importlib.util.find_spec(package_name) is None:
                return False
    except (ImportError, ValueError):
        return False
    return True


DIFFUSION_AVAILABLE = _diffusion_ready()

# Diffusion models are exposed when the requirements packages are installed and the
# model reference is a Hugging Face repo ID or an existing local path. Weights are
# fetched at runtime (lazy) on the first diffusion job; nothing is pre-downloaded.
if DIFFUSION_AVAILABLE:
    MODEL_META[DIFFUSION_SWAPPER_MODEL] = {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 0.0,
        "extras": [],
        "boosts": ["1024x1024"],
        "note": "Diffuziya identity modeli (InstantID/IP-Adapter; runtime HF Hub-dan endirilir, torch + diffusers tələb edir).",
        "diffusion": True,
    }

MODEL_ORDER = list(MODEL_META.keys())
MODEL_FILES: Dict[str, list] = {
    model: [f"{model}.onnx", *meta["extras"]] for model, meta in MODEL_META.items()
}
MODEL_BOOSTS: Dict[str, list] = {model: meta["boosts"] for model, meta in MODEL_META.items()}
MODEL_DEFAULT_BOOST: Dict[str, str] = {
    model: ("256x256" if "256x256" in meta["boosts"] else meta["boosts"][0])
    for model, meta in MODEL_META.items()
}


def _format_model_size(model: str) -> str:
    meta = MODEL_META[model]
    if meta.get("diffusion"):
        return "runtime HF (~6.6 GB SDXL + adapter)"
    return f"~{_format_size(meta['size_mb'])}"

PREFETCH_MODELS = [
    model.strip()
    for model in os.environ.get("PREFETCH_MODELS", DEFAULT_MODEL).split(",")
    if model.strip() in MODEL_META
] or [DEFAULT_MODEL]

DEFAULT_SELECTOR_MODE = "one"
SELECTOR_MODES = ["one", "reference", "many"]
SELECTOR_MODE_INFO = (
    "one (standart): kadrda bir üzü (large-small sırası ilə ən böyük/uyğun) dəyişir — "
    "tək üzlü şəkil və videolar üçün ən stabil seçimdir. "
    "reference: hədəf istinad kadrındakı (standart 0-cı kadr) üzlə oxşar üzləri dəyişir — "
    "çoxüzlu videoda eyni şəxsi kadrlar boyu saxlamaq üçün (reference face distance). "
    "many: kadrdakı bütün üzləri dəyişir."
)

MASK_TYPES: Dict[str, list] = {
    "box": ["box"],
    "box + occlusion": ["box", "occlusion"],
    "box + region": ["box", "region"],
    "box + occlusion + region": ["box", "occlusion", "region"],
}
MASK_INFO = (
    "box: ən sürətli; occlusion: saç/əl kimi maneələri nəzərə alır; "
    "region: face parser ilə üz regionlarını (dəri, qaş, göz, burun, ağız, dodaq və s.) əvəz edir."
)

MOUTH_MODES: Dict[str, Dict[str, Any]] = {
    "full": {
        "label": "Tam üz — ağız və dodaqlar da dəyişdirilir (standart)",
        "short": "tam",
        "regions": None,
    },
    "keep": {
        "label": "Ağız və dodaqları dəyişmə — hədəf şəxsin ağız/dodaqları qalsın",
        "short": "ağız/dodaq hədəfdə",
        "regions": ["skin", "left-eyebrow", "right-eyebrow", "left-eye", "right-eye", "glasses", "nose"],
    },
    "only": {
        "label": "Yalnız ağız və dodaqları dəyişdir",
        "short": "yalnız ağız/dodaq",
        "regions": ["mouth", "upper-lip", "lower-lip"],
    },
}
MOUTH_MODE_CHOICES = [(mode["label"], key) for key, mode in MOUTH_MODES.items()]
DEFAULT_MOUTH_MODE = "full"
MOUTH_INFO = (
    "Ağız və dodaqların dəyişdirilib-dəyişdirilməyəcəyini seçin. "
    "«Ağız/dodaq» seçimləri face parser region maskından istifadə edir."
)

VIDEO_FPS_CHOICES = ["Orijinal", "30", "24", "15", "10", "5"]

# --------------------------------------------------------------------------
# FaceFusion pipeline defaults
# --------------------------------------------------------------------------

DETECTOR_ANGLE_VALUES = ["0", "90", "180", "270"]

FACE_DETECTOR_MODELS = ["yolo_face", "retinaface", "scrfd", "yunet", "many"]
FACE_DETECTOR_SIZES: Dict[str, list] = {
    "yolo_face": ["640x640"],
    "yunet": ["640x640"],
    "many": ["640x640"],
    "retinaface": ["160x160", "320x320", "480x480", "512x512", "640x640"],
    "scrfd": ["160x160", "320x320", "480x480", "512x512", "640x640"],
}
FACE_LANDMARKER_MODELS = ["2dfan4", "peppa_wutz", "hrffa", "many"]
FACE_ENHANCER_MODELS = [
    "codeformer",
    "gfpgan_1.2",
    "gfpgan_1.3",
    "gfpgan_1.4",
    "gpen_bfr_256",
    "gpen_bfr_512",
    "gpen_bfr_1024",
    "gpen_bfr_2048",
    "restoreformer_plus_plus",
]
if DIFFUSION_AVAILABLE:
    FACE_ENHANCER_MODELS.append(DIFFUSION_ENHANCER_MODEL)
EXPRESSION_RESTORER_MODELS = ["live_portrait"]

DISABLED_MODEL = "none"
FACE_OCCLUDER_MODEL = "xseg_2"
FACE_PARSER_MODEL = "bisenet_resnet_34"
DEFAULT_FACE_ENHANCER_BLEND = 80
DEFAULT_FACE_ENHANCER_WEIGHT = 0.5
DEFAULT_EXPRESSION_RESTORER_FACTOR = 80


def _env_choice(name: str, default: str, choices: list) -> str:
    value = os.environ.get(name, default).strip()
    return value if value in choices else default


def _clamp_step(value: Any, minimum: float, maximum: float, step: float = 0.05) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = minimum
    number = max(minimum, min(maximum, number))
    return round(round((number - minimum) / step) * step + minimum, 2)


def _clamp_int_step(value: Any, minimum: int, maximum: int, step: int = 5) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(minimum)
    number = max(float(minimum), min(float(maximum), number))
    return int(round(round((number - minimum) / step) * step + minimum))


def _env_score(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        return _clamp_step(float(raw), minimum, maximum)
    except (TypeError, ValueError):
        return _clamp_step(default, minimum, maximum)


def _env_int_score(name: str, default: int, minimum: int, maximum: int, step: int = 5) -> int:
    raw = os.environ.get(name, str(default))
    try:
        return _clamp_int_step(float(raw), minimum, maximum, step)
    except (TypeError, ValueError):
        return _clamp_int_step(default, minimum, maximum, step)


def _env_angles(name: str, default: list) -> list:
    raw = os.environ.get(name)
    if raw is None:
        return list(default)
    angles = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    angles = [angle for angle in angles if angle in DETECTOR_ANGLE_VALUES]
    return angles or list(default)


DEFAULT_FACE_DETECTOR_MODEL = _env_choice("FACEFUSION_FACE_DETECTOR_MODEL", "yolo_face", FACE_DETECTOR_MODELS)
_default_detector_sizes = FACE_DETECTOR_SIZES[DEFAULT_FACE_DETECTOR_MODEL]
_env_detector_size = os.environ.get("FACEFUSION_FACE_DETECTOR_SIZE", "640x640").strip()
DEFAULT_FACE_DETECTOR_SIZE = (
    _env_detector_size if _env_detector_size in _default_detector_sizes else _default_detector_sizes[-1]
)
DEFAULT_FACE_DETECTOR_SCORE = _env_score("FACEFUSION_FACE_DETECTOR_SCORE", 0.40, 0.0, 1.0)
DEFAULT_FACE_DETECTOR_ANGLES = _env_angles(
    "FACEFUSION_FACE_DETECTOR_ANGLES", ["0", "90", "180", "270"]
)
DEFAULT_FACE_LANDMARKER_MODEL = _env_choice(
    "FACEFUSION_FACE_LANDMARKER_MODEL", "2dfan4", FACE_LANDMARKER_MODELS
)
DEFAULT_FACE_TRACKER_SCORE = _env_score("FACEFUSION_FACE_TRACKER_SCORE", 0.20, 0.0, 0.5)
DEFAULT_REFERENCE_FACE_DISTANCE = _env_score("FACEFUSION_REFERENCE_FACE_DISTANCE", 0.40, 0.0, 1.0)
DEFAULT_FACE_ENHANCER_MODEL = _env_choice(
    "FACEFUSION_FACE_ENHANCER_MODEL", DISABLED_MODEL, [DISABLED_MODEL, *FACE_ENHANCER_MODELS]
)
DEFAULT_EXPRESSION_RESTORER_MODEL = _env_choice(
    "FACEFUSION_EXPRESSION_RESTORER_MODEL", DISABLED_MODEL, [DISABLED_MODEL, *EXPRESSION_RESTORER_MODELS]
)
DEFAULT_FACE_SWAPPER_TEMPORAL_CONSISTENCY = _env_score(
    "FACEFUSION_FACE_SWAPPER_TEMPORAL_CONSISTENCY", 0.35, 0.0, 1.0
)
DEFAULT_FACE_SWAPPER_IDENTITY_LOCK = _env_score(
    "FACEFUSION_FACE_SWAPPER_IDENTITY_LOCK", 0.5, 0.0, 1.0
)
DEFAULT_FACE_ENHANCER_TEXTURE_STRENGTH = _env_score(
    "FACEFUSION_FACE_ENHANCER_TEXTURE_STRENGTH", 0.35, 0.0, 1.0
)
DEFAULT_FACE_ENHANCER_COLOR_MATCH = _env_score(
    "FACEFUSION_FACE_ENHANCER_COLOR_MATCH", 0.5, 0.0, 1.0
)
DEFAULT_FACE_ENHANCER_MASK_FEATHER = _env_int_score(
    "FACEFUSION_FACE_ENHANCER_MASK_FEATHER", 20, 0, 100, 5
)


def _safe_print(message: str) -> None:
    """Print a log line immediately without ever crashing on a non-UTF-8 console."""
    try:
        print(message, flush=True)
    except Exception:  # noqa: BLE001
        try:
            print(message.encode("ascii", "replace").decode("ascii"), flush=True)
        except Exception:  # noqa: BLE001
            pass


def _probe_gpu_name() -> Optional[str]:
    """Return GPU name & VRAM from nvidia-smi if available."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            line = result.stdout.strip().splitlines()[0].strip()
            if "insufficient permissions" not in line.lower():
                return line
    except Exception:  # noqa: BLE001
        pass
    return None


def detect_execution_providers() -> list:
    """Return FaceFusion execution providers usable on this machine (L4 CUDA preferred)."""
    try:
        import onnxruntime  # noqa: PLC0415

        try:
            if hasattr(onnxruntime, "preload_dlls"):
                onnxruntime.preload_dlls(cuda=True, cudnn=True)
        except Exception:  # noqa: BLE001
            pass
        available = set(onnxruntime.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        _safe_print(f"[gpu] onnxruntime yoxlanıla bilmədi: {exc}")
        available = set()

    has_nvidia_device = (
        shutil.which("nvidia-smi") is not None
        or Path("/dev/nvidia0").exists()
        or Path("/proc/driver/nvidia").exists()
    )
    use_trt = os.environ.get("FACEFUSION_USE_TRT", "0").strip().lower() in ("1", "true", "yes")

    _safe_print(f"[gpu] Mövcud ORT provayderləri: {sorted(available)} | NVIDIA cihazı: {has_nvidia_device}")
    if "CUDAExecutionProvider" in available and has_nvidia_device:
        providers = ["cuda", "cpu"]
        if use_trt and "TensorrtExecutionProvider" in available:
            providers.insert(0, "tensorrt")
        return providers
    return ["cpu"]


EXECUTION_PROVIDERS = detect_execution_providers()
IS_GPU = EXECUTION_PROVIDERS[0] in ("cuda", "tensorrt")
GPU_NAME = _probe_gpu_name() if IS_GPU else None

# Optimal defaults tuned for NVIDIA L4 (24 GB VRAM)
_DEFAULT_THREADS = min(8, max(4, os.cpu_count() or 4)) if IS_GPU else min(8, os.cpu_count() or 2)
EXECUTION_THREAD_COUNT = max(1, min(32, int(os.environ.get("EXECUTION_THREAD_COUNT", str(_DEFAULT_THREADS)))))
JOB_TIMEOUT_SECONDS = int(os.environ.get("JOB_TIMEOUT_SECONDS", "3600" if IS_GPU else "1800"))
PREFETCH_TIMEOUT_SECONDS = int(os.environ.get("PREFETCH_TIMEOUT_SECONDS", "1200"))
MAX_VIDEO_SECONDS = float(os.environ.get("MAX_VIDEO_SECONDS", "300" if IS_GPU else "8"))

# Serialises every FaceFusion subprocess (model prefetch + user jobs) to avoid L4 VRAM OOM.
RUN_LOCK = threading.Lock()

# --------------------------------------------------------------------------
# Logging & progress helpers
# --------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Matches tqdm bars such as:
#   Downloading:  42%|████▏     | 233M/555M [00:12<00:16, 19.5MB/s]
#   Processing:   12%|█▏        | 36/300 [00:08<00:59, 4.42frame/s]
TQDM_PROGRESS_RE = re.compile(
    r"(?:^(?P<prefix>[^|:]{0,60}?)\s*:\s*)?"
    r"(?P<pct>\d{1,3})%\s*\|[^|]*\|\s*"
    r"(?P<detail>[^\r\n]+)"
)
GENERIC_PCT_RE = re.compile(r"(?P<pct>\d{1,3})%")

_STAGE_LABELS = [
    ("download", "Model yüklənir"),
    ("extract", "Extract edilir"),
    ("analys", "Analiz edilir"),
    ("process", "Emal edilir"),
    ("merg", "Birləşdirilir"),
    ("creat", "Video yaradılır"),
    ("restor", "Bərpa edilir"),
    ("enhanc", "Təkmilləşdirilir"),
    ("validat", "Yoxlanılır"),
]

_PREFETCH_LOG_LOCK = threading.Lock()
_PREFETCH_LOG_LINES: Deque[str] = collections.deque(maxlen=80)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}s {m}d {s}san"
    if m:
        return f"{m}d {s}san"
    return f"{s}san"


def _format_size(size_mb: float) -> str:
    if size_mb >= 1000:
        return f"{size_mb / 1000:.2f} GB"
    return f"{size_mb:.0f} MB"


def _detect_stage(text: str, current_stage: str = "İşləyir") -> str:
    lowered = text.lower()
    for key, label in _STAGE_LABELS:
        if key in lowered:
            return label
    return current_stage


def _record_prefetch_log(line: str, print_console: bool = True) -> None:
    if print_console:
        _safe_print(line)
    with _PREFETCH_LOG_LOCK:
        if _PREFETCH_LOG_LINES and _is_progress_update(line) and _is_progress_update(_PREFETCH_LOG_LINES[-1]):
            _PREFETCH_LOG_LINES[-1] = line
        else:
            _PREFETCH_LOG_LINES.append(line)


def _get_prefetch_log_text() -> str:
    with _PREFETCH_LOG_LOCK:
        return "\n".join(_PREFETCH_LOG_LINES)


def _is_progress_update(line: str) -> bool:
    return bool(TQDM_PROGRESS_RE.search(line) or "qalan:" in line)


def _parse_progress_line(line: str, current_stage: str) -> Tuple[Optional[int], str, str]:
    """Return (percent_or_none, detected_stage, formatted_line)."""
    stage = _detect_stage(line, current_stage)
    match = TQDM_PROGRESS_RE.search(line)
    if match:
        pct = max(0, min(100, int(match.group("pct"))))
        rem = 100 - pct
        prefix = (match.group("prefix") or "").strip()
        detail = match.group("detail").strip()
        stage = _detect_stage(prefix, stage) if prefix else stage
        prefix_text = f"{prefix} — " if prefix else ""
        formatted = f"[{stage}] {prefix_text}{pct}% (qalan: {rem}%) | {detail}"
        return pct, stage, formatted
    return None, stage, line


def clean_log(text: str, max_lines: int = 40, max_chars: int = 4000) -> str:
    """Clean ANSI escapes while preserving meaningful progress/status lines."""
    text = ANSI_RE.sub("", text or "")
    lines = []
    for raw_line in re.split(r"[\r\n]+", text):
        line = raw_line.strip()
        if not line:
            continue
        if set(line) <= set("|= -_"):
            continue
        # Deduplicate consecutive tqdm updates in the final summary log
        if lines and TQDM_PROGRESS_RE.search(line) and TQDM_PROGRESS_RE.search(lines[-1]):
            lines[-1] = line
        else:
            lines.append(line)
    lines = lines[-max_lines:]
    result = "\n".join(lines)
    if len(result) > max_chars:
        result = result[-max_chars:]
    return result


class _LogBuffer:
    """Keeps recent log lines with in-place replacement for consecutive progress updates."""

    def __init__(self, maxlen: int = 120) -> None:
        self._lines: Deque[str] = collections.deque(maxlen=maxlen)
        self._last_was_progress = False
        self._last_stage = ""

    def append(self, line: str, is_progress: bool = False, stage: str = "") -> None:
        if is_progress and self._last_was_progress and self._lines and stage == self._last_stage:
            self._lines[-1] = line
        else:
            self._lines.append(line)
        self._last_was_progress = is_progress
        self._last_stage = stage

    def text(self) -> str:
        return "\n".join(self._lines)


# --------------------------------------------------------------------------
# FaceFusion setup
# --------------------------------------------------------------------------

_SETUP_LOCK = threading.Lock()
_SETUP_READY = False
_SETUP_MESSAGE = "FaceFusion hələ hazırlanmayıb."
_PREFETCH_DONE = threading.Event()
_PREFETCH_MESSAGE = "Modellər hələ yüklənməyib."
_PREFETCH_STARTED = False


def _download_file(url: str, destination: Path, timeout: int = 180, label: str = "Fayl") -> None:
    """Download a file with live MB, %, remaining %, speed, and ETA logs."""
    request = urllib.request.Request(url, headers={"User-Agent": "facefusion-space/1.0"})
    started = time.time()
    last_log_pct = -10
    last_log_time = 0.0
    downloaded = 0

    with urllib.request.urlopen(request, timeout=timeout) as response, open(destination, "wb") as handle:
        total_header = response.headers.get("Content-Length")
        total = int(total_header) if total_header and total_header.isdigit() else 0
        chunk_size = 1024 * 256

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            elapsed = max(0.001, now - started)
            speed_mb = (downloaded / (1024 * 1024)) / elapsed

            if total > 0:
                pct = min(100, int((downloaded * 100) / total))
                rem_pct = 100 - pct
                remaining_bytes = max(0, total - downloaded)
                eta = remaining_bytes / (downloaded / elapsed) if downloaded > 0 else 0
                if pct - last_log_pct >= 5 or now - last_log_time >= 2.0 or downloaded == total:
                    _safe_print(
                        f"[setup] {label} endirilir: {pct}% (qalan: {rem_pct}%) | "
                        f"{downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB | "
                        f"{speed_mb:.2f} MB/s | ETA: {_format_duration(eta)}"
                    )
                    last_log_pct = pct
                    last_log_time = now
            elif now - last_log_time >= 2.0:
                _safe_print(
                    f"[setup] {label} endirilir: {downloaded / (1024 * 1024):.1f} MB | {speed_mb:.2f} MB/s"
                )
                last_log_time = now

    _safe_print(
        f"[setup] {label} endirildi: 100% ({downloaded / (1024 * 1024):.2f} MB, {_format_duration(time.time() - started)})"
    )


def _extract_archive(archive: Path, extract_dir: Path, label: str = "Arxiv") -> None:
    """Extract a tar.gz archive member-by-member with progress % and remaining %."""
    started = time.time()
    last_log_pct = -10
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        total = max(1, len(members))
        _safe_print(f"[setup] {label} extract edilir: toplam {len(members)} element")
        for idx, member in enumerate(members, start=1):
            try:
                tar.extract(member, extract_dir, filter="data")
            except TypeError:  # Python < 3.12
                tar.extract(member, extract_dir)
            pct = int((idx * 100) / total)
            if pct - last_log_pct >= 10 or idx == total:
                rem = 100 - pct
                _safe_print(f"[setup] {label} extract: {pct}% (qalan: {rem}%) | {idx}/{len(members)} element")
                last_log_pct = pct
    _safe_print(f"[setup] {label} extract tamamlandı ({_format_duration(time.time() - started)})")


_VISION_PATCH_MARKER = "# --- FFmpeg 4.4.2 / OpenCV fallback patch (app.py) ---"

_VISION_PATCH_BLOCK = """

# --- FFmpeg 4.4.2 / OpenCV fallback patch (app.py) ---
def _cv2_probe_meta(video_path):
    meta = {"fps": 0.0, "width": 0, "height": 0, "frames": 0, "duration": 0.0}
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            meta["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            meta["frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if meta["fps"] > 0 and meta["frames"] > 0:
                meta["duration"] = meta["frames"] / meta["fps"]
        cap.release()
    except Exception:
        pass
    return meta


def _ffprobe_simple_fps(video_path):
    import subprocess
    for entry in ("stream=avg_frame_rate", "stream=r_frame_rate"):
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entry, "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
                capture_output=True, text=True, timeout=20,
            )
            raw = (r.stdout or "").strip().splitlines()
            if r.returncode == 0 and raw:
                val = raw[0].strip()
                if "/" in val:
                    n, d = val.split("/", 1)
                    if float(d) > 0 and float(n) > 0:
                        return float(n) / float(d)
                elif val and val != "N/A" and float(val) > 0:
                    return float(val)
        except Exception:
            pass
    return 0.0


def _ffprobe_simple_res(video_path):
    import subprocess
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "default=noprint_wrappers=1", str(video_path)],
            capture_output=True, text=True, timeout=20,
        )
        w, h = 0, 0
        for line in (r.stdout or "").splitlines():
            if line.startswith("width="):
                w = int(line.split("=", 1)[1].strip() or 0)
            elif line.startswith("height="):
                h = int(line.split("=", 1)[1].strip() or 0)
        if w > 0 and h > 0:
            return (w, h)
    except Exception:
        pass
    return (0, 0)


if "detect_video_fps" in globals():
    _ff_orig_detect_video_fps = detect_video_fps
    def detect_video_fps(video_path):
        try:
            res = _ff_orig_detect_video_fps(video_path)
        except Exception:
            res = 0.0
        if res and res > 0:
            return res
        fps = _ffprobe_simple_fps(video_path)
        if fps and fps > 0:
            return fps
        meta = _cv2_probe_meta(video_path)
        if meta["fps"] > 0:
            return meta["fps"]
        return 30.0


if "detect_video_resolution" in globals():
    _ff_orig_detect_video_resolution = detect_video_resolution
    def detect_video_resolution(video_path):
        try:
            res = _ff_orig_detect_video_resolution(video_path)
        except Exception:
            res = None
        if res and isinstance(res, tuple) and len(res) == 2 and res[0] and res[1] and res[0] > 0 and res[1] > 0:
            return res
        rw = _ffprobe_simple_res(video_path)
        if rw[0] > 0 and rw[1] > 0:
            return rw
        meta = _cv2_probe_meta(video_path)
        if meta["width"] > 0 and meta["height"] > 0:
            return (meta["width"], meta["height"])
        return res or (0, 0)


if "count_video_frame_total" in globals():
    _ff_orig_count_video_frame_total = count_video_frame_total
    def count_video_frame_total(video_path):
        try:
            res = _ff_orig_count_video_frame_total(video_path)
        except Exception:
            res = 0
        if res and res > 0:
            return res
        meta = _cv2_probe_meta(video_path)
        if meta["frames"] > 0:
            return meta["frames"]
        return res or 0


if "detect_video_duration" in globals():
    _ff_orig_detect_video_duration = detect_video_duration
    def detect_video_duration(video_path):
        try:
            res = _ff_orig_detect_video_duration(video_path)
        except Exception:
            res = 0.0
        if res and res > 0:
            return res
        meta = _cv2_probe_meta(video_path)
        if meta["duration"] > 0:
            return meta["duration"]
        return res or 0.0
"""


def _patch_vision_zero_fps(ff_dir: Path) -> None:
    """Patch FaceFusion vision.py for FFmpeg 4.4.2 compatibility and zero-fps guard."""
    vision_path = ff_dir / "facefusion" / "vision.py"
    if not vision_path.is_file():
        return
    try:
        content = vision_path.read_text(encoding="utf-8")
        changed = False
        target = "return math.floor(frame_number * fps / video_fps + 0.5)"
        replacement = (
            "return math.floor(frame_number * fps / "
            "(video_fps if video_fps and video_fps > 0 else (fps if fps and fps > 0 else 30.0)) + 0.5)"
        )
        if target in content and replacement not in content:
            content = content.replace(target, replacement)
            changed = True
        if _VISION_PATCH_MARKER not in content:
            content = content + _VISION_PATCH_BLOCK
            changed = True
        if changed:
            vision_path.write_text(content, encoding="utf-8")
            _safe_print("[setup] patched: facefusion/vision.py (ffmpeg 4.4.2 + cv2 fallback + zero-fps guard)")
    except Exception as exc:  # noqa: BLE001
        _safe_print(f"[setup] vision.py patch skipped: {exc}")


def ensure_facefusion() -> Path:
    """Download (once), extract and patch the pinned FaceFusion checkout."""
    global _SETUP_READY, _SETUP_MESSAGE

    with _SETUP_LOCK:
        if _SETUP_READY and (FACEFUSION_DIR / "facefusion.py").is_file():
            return FACEFUSION_DIR

        try:
            RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            if not (
                (FACEFUSION_DIR / "facefusion.py").is_file()
                and (FACEFUSION_DIR / "facefusion" / "program.py").is_file()
            ):
                _safe_print(f"[setup] FaceFusion {FACEFUSION_VERSION} ({FACEFUSION_COMMIT[:7]}) hazırlanır...")
                temp_dir = Path(tempfile.mkdtemp(prefix="src-", dir=str(RUNTIME_ROOT)))
                try:
                    archive = temp_dir / "facefusion.tar.gz"
                    _download_file(FACEFUSION_TARBALL_URL, archive, label=f"FaceFusion {FACEFUSION_VERSION}")
                    extract_dir = temp_dir / "extract"
                    extract_dir.mkdir()
                    _extract_archive(archive, extract_dir, label=f"FaceFusion {FACEFUSION_VERSION}")
                    roots = [path for path in extract_dir.iterdir() if path.is_dir()]
                    if not roots:
                        raise RuntimeError("FaceFusion arxivi boşdur.")
                    if FACEFUSION_DIR.exists():
                        shutil.rmtree(FACEFUSION_DIR, ignore_errors=True)
                    FACEFUSION_DIR.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(roots[0]), str(FACEFUSION_DIR))
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)

            for line in apply_patch(FACEFUSION_DIR):
                _safe_print(f"[setup] {line}")
            _patch_vision_zero_fps(FACEFUSION_DIR)

            (FACEFUSION_DIR / ".assets" / "models").mkdir(parents=True, exist_ok=True)
            _SETUP_READY = True
            _SETUP_MESSAGE = f"FaceFusion {FACEFUSION_VERSION} hazırdır."
            _safe_print(f"[setup] {_SETUP_MESSAGE}")
            return FACEFUSION_DIR
        except Exception as exc:  # noqa: BLE001
            _SETUP_READY = False
            _SETUP_MESSAGE = f"FaceFusion hazırlana bilmədi: {type(exc).__name__}: {exc}"
            _safe_print(f"[setup] {_SETUP_MESSAGE}")
            raise RuntimeError(_SETUP_MESSAGE) from exc


# --------------------------------------------------------------------------
# Real-time subprocess execution
# --------------------------------------------------------------------------

def _kill_process(process: subprocess.Popen) -> None:
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        else:
            process.kill()
    except Exception:  # noqa: BLE001
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass


def run_facefusion(
    cmd: list,
    timeout: int,
    on_event: Optional[Callable[[Optional[int], str, str, bool], None]] = None,
    log_prefix: str = "[facefusion]",
) -> Tuple[int, str]:
    """Run a FaceFusion command with unbuffered live streaming (supports `\\r` tqdm lines).

    `on_event(percent_or_none, stage, formatted_line, is_progress)` is called for every
    new output line in real time.
    """
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(RUNTIME_ROOT / "huggingface"))
    env.setdefault("OMP_NUM_THREADS", "1")
    env["PYTHONUNBUFFERED"] = "1"
    env["GRADIO_ANALYTICS_ENABLED"] = "False"
    env["TQDM_MININTERVAL"] = "0.5"
    env["FORCE_COLOR"] = "0"
    env["NO_COLOR"] = "1"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(FACEFUSION_DIR) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

    popen_kwargs: Dict[str, Any] = {
        "cwd": str(FACEFUSION_DIR),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "bufsize": 0,
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(cmd, **popen_kwargs)
    started = time.time()
    timed_out = False
    raw_history: Deque[str] = collections.deque(maxlen=300)
    current_stage = "Başladılır"
    last_console_pct = -5
    last_console_stage = ""
    last_console_time = 0.0

    def _emit_line(raw_line: str) -> None:
        nonlocal current_stage, last_console_pct, last_console_stage, last_console_time
        cleaned = ANSI_RE.sub("", raw_line).strip()
        if not cleaned or set(cleaned) <= set("|= -_"):
            return
        pct, stage, formatted = _parse_progress_line(cleaned, current_stage)
        current_stage = stage
        is_prog = pct is not None

        if raw_history and is_prog and TQDM_PROGRESS_RE.search(raw_history[-1]):
            raw_history[-1] = formatted
        else:
            raw_history.append(formatted)

        now = time.time()
        should_print = (
            not is_prog
            or stage != last_console_stage
            or pct == 100
            or (pct is not None and pct - last_console_pct >= 5)
            or (now - last_console_time >= 3.0)
        )
        if should_print:
            _safe_print(f"{log_prefix} {formatted}")
            last_console_time = now
            last_console_stage = stage
            if pct is not None:
                last_console_pct = pct

        if on_event is not None:
            try:
                on_event(pct, stage, formatted, is_prog)
            except Exception:  # noqa: BLE001
                pass

    def _watchdog() -> None:
        nonlocal timed_out
        while process.poll() is None:
            if time.time() - started > timeout:
                timed_out = True
                _safe_print(f"{log_prefix} [timeout] {timeout}s limiti keçdi, proses dayandırılır...")
                _kill_process(process)
                return
            time.sleep(0.5)

    watchdog_thread = threading.Thread(target=_watchdog, daemon=True)
    watchdog_thread.start()

    try:
        assert process.stdout is not None
        fd = process.stdout.fileno()
        buf = b""
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while True:
                # Split on earliest \r or \n so tqdm carriage returns stream immediately
                idx_r = buf.find(b"\r")
                idx_n = buf.find(b"\n")
                if idx_r == -1 and idx_n == -1:
                    break
                if idx_r == -1:
                    idx = idx_n
                elif idx_n == -1:
                    idx = idx_r
                else:
                    idx = min(idx_r, idx_n)
                part = buf[:idx]
                # Consume \r\n as a single newline
                if buf[idx : idx + 2] == b"\r\n":
                    buf = buf[idx + 2 :]
                else:
                    buf = buf[idx + 1 :]
                if part:
                    _emit_line(part.decode("utf-8", errors="replace"))
        if buf:
            _emit_line(buf.decode("utf-8", errors="replace"))
    finally:
        try:
            process.stdout and process.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        rc = process.wait(timeout=15) if not timed_out else 124
        watchdog_thread.join(timeout=2)

    if timed_out:
        raw_history.append(f"[timeout after {timeout}s]")
        return 124, "\n".join(raw_history)
    return rc, "\n".join(raw_history)


# --------------------------------------------------------------------------
# Model prefetch (runs once in the background at startup)
# --------------------------------------------------------------------------

def _write_blank_png(path: Path, width: int = 64, height: int = 64) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _models_dir() -> Path:
    return FACEFUSION_DIR / ".assets" / "models"


def is_model_cached(model: str) -> bool:
    """True when every .onnx file needed by the model is already on disk."""
    if MODEL_META.get(model, {}).get("diffusion"):
        # Diffusion weights are pulled from the Hugging Face Hub lazily at runtime.
        return False
    models_dir = _models_dir()
    for filename in MODEL_FILES.get(model, []):
        path = models_dir / filename
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def model_choice_label(model: str) -> str:
    meta = MODEL_META[model]
    return f"{model} — {_format_model_size(model)} · {meta['vendor']} · {meta['license']}"


def model_choices() -> list:
    return [(model_choice_label(model), model) for model in MODEL_ORDER]


def model_info_markdown(model: str) -> str:
    meta = MODEL_META.get(model)
    if not meta:
        return ""
    if meta.get("diffusion"):
        status = "⬇️ Runtime zamanı HF Hub-dan endirilir — ilk diffusion işində avtomatik yüklənəcək."
    elif is_model_cached(model):
        status = "✅ Hazırdır — bu Space-də artıq endirilib."
    else:
        status = f"⬇️ Hələ endirilməyib — ilk istifadədə avtomatik endiriləcək ({_format_model_size(model)})."
    size_text = (
        "runtime HF endirməsi (~6.6 GB SDXL + adapter)"
        if meta.get("diffusion")
        else f"~{_format_size(meta['size_mb'])}"
    )
    return (
        f"**Seçilmiş model:** `{model}` — {meta['note']}\n\n"
        f"- **Vendor:** {meta['vendor']} · **Lisenziya:** {meta['license']} · **Ölçü:** {size_text}\n"
        f"- **Vəziyyət:** {status}\n"
        f"- **Pixel boost variantları:** {', '.join(MODEL_BOOSTS[model])}"
    )


def build_model_table() -> str:
    onnx_model_count = len([model for model in MODEL_ORDER if not MODEL_META[model].get("diffusion")])
    model_count_note = (
        f" və əlavə `{DIFFUSION_SWAPPER_MODEL}` diffuziya modeli"
        if DIFFUSION_AVAILABLE
        else ""
    )
    lines = [
        f"FaceFusion 3.10.1-in bütün **{onnx_model_count}** ONNX face-swapper modeli{model_count_note}. "
        "Siyahıdan istənilən modeli seçə bilərsiniz; ilk istifadədə həmin model avtomatik endirilir.\n",
        "| Model | Ölçü | Vendor | Lisenziya | Qeyd |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model in MODEL_ORDER:
        meta = MODEL_META[model]
        default_mark = " *(standart)*" if model == DEFAULT_MODEL else ""
        lines.append(
            f"| `{model}`{default_mark} | {_format_model_size(model)} | {meta['vendor']} | "
            f"{meta['license']} | {meta['note']} |"
        )
    prefetch_list = ", ".join(f"`{model}`" for model in PREFETCH_MODELS)
    lines.append(
        "\nOrtaq modellər (detektor, landmarker, tanıyıcı, face parser, NSFW analizatoru və s.) bir dəfə endirilir və "
        f"bütün face-swapper modelləri üçün istifadə olunur. Space işə salınanda yalnız {prefetch_list} və ortaq modellər "
        "fonda endirilir; qalan modellər seçilib istifadə olunan an endirilir. Persistent storage yoxdursa, Space diski "
        "müvəqqətidir — restartdan sonra endirmə yenidən başlayır.\n\n"
        "⚠️ `Non-Commercial` və `Unknown` lisenziyalı modellər kommersiya məqsədilə istifadə üçün uyğun olmaya bilər; "
        "hər modelin lisenziyasını yoxlayın."
    )
    return "\n".join(lines)


def prefetch_models() -> None:
    """Download shared models plus the model(s) listed in PREFETCH_MODELS with live logs."""
    global _PREFETCH_MESSAGE
    workdir = WORK_ROOT / "prefetch"
    try:
        ensure_facefusion()
        shutil.rmtree(workdir, ignore_errors=True)
        input_dir = workdir / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        blank = input_dir / "blank.png"
        _write_blank_png(blank)

        for model in PREFETCH_MODELS:
            if is_model_cached(model):
                _record_prefetch_log(f"[prefetch] {model} artıq mövcuddur")
                continue

            jobs_dir = workdir / f"jobs-{model}"
            temp_dir = workdir / f"temp-{model}"
            output_path = workdir / f"out-{model}.png"
            prefetch_processors = ["face_swapper"]
            if DEFAULT_EXPRESSION_RESTORER_MODEL != DISABLED_MODEL:
                prefetch_processors.append("expression_restorer")
            if DEFAULT_FACE_ENHANCER_MODEL != DISABLED_MODEL:
                prefetch_processors.append("face_enhancer")
            cmd = [
                PYTHON, "facefusion.py", "headless-run",
                "--temp-path", str(temp_dir),
                "--jobs-path", str(jobs_dir),
                "--processors", *prefetch_processors,
                "-s", str(blank),
                "-t", str(blank),
                "-o", str(output_path),
                "--face-swapper-model", model,
                "--face-swapper-pixel-boost", MODEL_DEFAULT_BOOST[model],
                "--face-detector-model", DEFAULT_FACE_DETECTOR_MODEL,
                "--face-detector-size", DEFAULT_FACE_DETECTOR_SIZE,
                "--face-detector-score", f"{DEFAULT_FACE_DETECTOR_SCORE:.2f}",
                "--face-detector-angles", *DEFAULT_FACE_DETECTOR_ANGLES,
                "--face-landmarker-model", DEFAULT_FACE_LANDMARKER_MODEL,
                "--face-tracker-score", f"{DEFAULT_FACE_TRACKER_SCORE:.2f}",
                "--reference-face-distance", f"{DEFAULT_REFERENCE_FACE_DISTANCE:.2f}",
                "--face-occluder-model", FACE_OCCLUDER_MODEL,
                "--face-parser-model", FACE_PARSER_MODEL,
                "--execution-providers", *EXECUTION_PROVIDERS,
                "--execution-thread-count", "1",
                "--workflow-strategy", "memory",
                "--no-nsfw-filter",
                "--log-level", FACEFUSION_LOG_LEVEL,
            ]
            if DEFAULT_FACE_ENHANCER_MODEL != DISABLED_MODEL:
                cmd += [
                    "--face-enhancer-model", DEFAULT_FACE_ENHANCER_MODEL,
                    "--face-enhancer-blend", str(DEFAULT_FACE_ENHANCER_BLEND),
                    "--face-enhancer-weight", f"{DEFAULT_FACE_ENHANCER_WEIGHT:.2f}",
                ]
            if DEFAULT_EXPRESSION_RESTORER_MODEL != DISABLED_MODEL:
                cmd += [
                    "--expression-restorer-model", DEFAULT_EXPRESSION_RESTORER_MODEL,
                    "--expression-restorer-factor", str(DEFAULT_EXPRESSION_RESTORER_FACTOR),
                ]

            def _on_prefetch_event(pct: Optional[int], stage: str, formatted: str, is_prog: bool) -> None:
                _record_prefetch_log(f"[prefetch] {formatted}", print_console=False)

            rc = 1
            last_log = ""
            for attempt in (1, 2):
                shutil.rmtree(temp_dir, ignore_errors=True)
                shutil.rmtree(jobs_dir, ignore_errors=True)
                output_path.unlink(missing_ok=True)
                _record_prefetch_log(f"[prefetch] {model} endirilir... (cəhd {attempt}/2)")
                with RUN_LOCK:
                    rc, raw_log = run_facefusion(
                        cmd,
                        timeout=PREFETCH_TIMEOUT_SECONDS,
                        on_event=_on_prefetch_event,
                        log_prefix="[prefetch]",
                    )
                last_log = clean_log(raw_log, 10, 800)
                if is_model_cached(model):
                    break
                _record_prefetch_log(f"[prefetch] {model} cəhdi alınmadı (kod {rc}): {last_log}")
                if attempt == 1:
                    time.sleep(3)

            if not is_model_cached(model):
                raise RuntimeError(f"{model} endirilə bilmədi (kod {rc}): {last_log}")
            _record_prefetch_log(f"[prefetch] {model} hazırdır")

        _PREFETCH_MESSAGE = "Modellər hazırdır."
        _record_prefetch_log(f"[prefetch] {_PREFETCH_MESSAGE}")
    except Exception as exc:  # noqa: BLE001
        _PREFETCH_MESSAGE = f"Model ön-yükləməsi alınmadı: {exc}"
        _record_prefetch_log(f"[prefetch] {_PREFETCH_MESSAGE}")
    finally:
        _PREFETCH_DONE.set()
        shutil.rmtree(workdir, ignore_errors=True)


def start_prefetch() -> None:
    global _PREFETCH_STARTED
    if _PREFETCH_STARTED:
        return
    _PREFETCH_STARTED = True
    threading.Thread(target=prefetch_models, name="facefusion-prefetch", daemon=True).start()


# --------------------------------------------------------------------------
# Job execution
# --------------------------------------------------------------------------

class FriendlyError(Exception):
    """An error whose message can be shown directly to the user."""


def _parse_fps_ratio(raw: str) -> Optional[float]:
    raw = (raw or "").strip()
    if not raw or raw in ("0/0", "N/A"):
        return None
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den <= 0 or num <= 0:
                return None
            return num / den
        val = float(raw)
        return val if val > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _probe_video_fps_ffprobe(path: Path) -> Optional[float]:
    if shutil.which("ffprobe") is None:
        return None
    for entry in ("stream=avg_frame_rate", "stream=r_frame_rate"):
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", entry,
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                fps = _parse_fps_ratio(result.stdout.strip().splitlines()[0])
                if fps and 1.0 <= fps <= 240.0:
                    return fps
        except Exception:  # noqa: BLE001
            pass
    return None


def _probe_video_fps_cv2(path: Path) -> Optional[float]:
    try:
        import cv2  # noqa: PLC0415

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return None
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            return fps if (fps > 0.0 and fps == fps) else None
        finally:
            cap.release()
    except Exception:  # noqa: BLE001
        return None


def _probe_video_info(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"codec": None, "pix_fmt": None, "width": 0, "height": 0}
    if shutil.which("ffprobe") is None:
        return info
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,width,height",
                "-of", "default=noprint_wrappers=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            for raw in result.stdout.splitlines():
                if "=" in raw:
                    k, v = raw.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k == "codec_name":
                        info["codec"] = v
                    elif k == "pix_fmt":
                        info["pix_fmt"] = v
                    elif k in ("width", "height"):
                        try:
                            info[k] = int(v)
                        except ValueError:
                            info[k] = 0
    except Exception:  # noqa: BLE001
        pass
    return info


def _probe_ffmpeg_version() -> str:
    try:
        res = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0][:80]
    except Exception:  # noqa: BLE001
        pass
    return "naməlum"


def _normalize_video_if_needed(target_path: Path, output_mp4: Path, log_fn: Callable[[str], None]) -> Path:
    """Inspect video metadata and fix bad/0 FPS, 0x0 dims, or incompatible codec/pix_fmt."""
    cv_fps = _probe_video_fps_cv2(target_path)
    ff_fps = _probe_video_fps_ffprobe(target_path)
    info = _probe_video_info(target_path)
    codec, pix_fmt = info["codec"], info["pix_fmt"]
    width, height = info["width"], info["height"]
    ff_ver = _probe_ffmpeg_version()

    log_fn(
        f"[job] Video info: {width}x{height} | cv2_fps={cv_fps} | ff_fps={ff_fps} | "
        f"codec={codec} | pix_fmt={pix_fmt} | {ff_ver}"
    )

    dims_ok = width > 0 and height > 0
    fps_ok = (cv_fps is not None and cv_fps > 0) and (ff_fps is not None and ff_fps > 0)
    codec_ok = (codec == "h264") and (pix_fmt == "yuv420p")
    if dims_ok and fps_ok and codec_ok:
        return target_path

    safe_fps = ff_fps if (ff_fps and 1.0 <= ff_fps <= 120.0) else (cv_fps if (cv_fps and 1.0 <= cv_fps <= 120.0) else 30.0)
    log_fn(
        f"[job] Video normallaşdırılır → {safe_fps:.2f} FPS H.264/yuv420p MP4..."
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(target_path),
        "-vf", f"fps={safe_fps:.3f}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode == 0 and output_mp4.is_file() and output_mp4.stat().st_size > 0:
        log_fn("[job] Video FPS uğurla normallaşdırıldı.")
        return output_mp4
    err_tail = (res.stderr or "").strip()[-300:]
    log_fn(f"[job] Xəbərdarlıq: FFmpeg normallaşdırması alınmadı (kod {res.returncode}): {err_tail}")
    return target_path


def _probe_video_duration(path: Path) -> Optional[float]:
    if shutil.which("ffprobe") is None:
        return None
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        value = result.stdout.strip().splitlines()[0].strip()
        return float(value)
    except Exception:  # noqa: BLE001
        return None


def _cleanup_old_outputs(max_age_seconds: int = 2 * 60 * 60) -> None:
    try:
        now = time.time()
        for path in OUTPUT_DIR.glob("*"):
            if path.is_file() and now - path.stat().st_mtime > max_age_seconds:
                path.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def _explain_failure(returncode: int, log: str, nsfw_enabled: bool) -> str:
    lowered = log.lower()
    lines = []

    if returncode == 124:
        lines.append(
            f"⏱️ Emal {JOB_TIMEOUT_SECONDS} saniyədən çox çəkdi və dayandırıldı. "
            "Daha qısa video, aşağı FPS və ya kiçik şəkil yoxlayın (JOB_TIMEOUT_SECONDS)."
        )
    else:
        lines.append(f"FaceFusion uğursuz oldu (çıxış kodu {returncode}).")

    if "no source face detected" in lowered:
        lines.append("🙂 Mənbə şəkildə üz aşkar edilmədi. Aydın, önə baxan üz şəkli yükləyin.")
    if "loading model" in lowered and "failed" in lowered:
        lines.append("📦 Model faylı yüklənə bilmədi. Space-i yenidən başladın və ya logları yoxlayın.")
    if "downloading" in lowered or "curl" in lowered or "resolve" in lowered:
        lines.append("🌐 Model endirməsi ilə bağlı problem ola bilər (şəbəkə girişi / müvəqqəti xəta).")
    if "out of memory" in lowered or "cuda out of memory" in lowered:
        lines.append("💾 GPU yaddaşı (VRAM) doldu. `EXECUTION_THREAD_COUNT`-u azaldın və ya daha yüngül model seçin.")
    if "diffusion" in lowered and ("unavailable" in lowered or "not installed" in lowered):
        lines.append(
            "🧠 Diffuziya modeli runtime zamanı HF Hub-dan endirilir (defolt: `stabilityai/stable-diffusion-xl-base-1.0`). "
            "`FACEFUSION_DIFFUSION_MODEL_PATH`, `FACEFUSION_DIFFUSION_CONTROLNET_PATH` və "
            "`FACEFUSION_DIFFUSION_IP_ADAPTER_PATH` repo ID və ya mövcud lokal yol ola bilər; "
            "`FACEFUSION_DIFFUSION_KIND` `instantid` və ya `ip_adapter` olmalıdır. Şəbəkə girişini və boş disk sahəsini yoxlayın."
        )
    if "huggingface" in lowered or "connection" in lowered or "max retries" in lowered or "timed out" in lowered:
        lines.append(
            "🌐 HF Hub-dan endirmə alınmadı. Space-in network access ayarı aktiv olsun, diskdə ~15 GB boş yer olsun; "
            "gated repo üçün `HF_TOKEN` lazımdır. İlk diffusion işi çəkiləri endirdiyi üçün bir neçə dəqiqə çəkə bilər."
        )
    if nsfw_enabled:
        lines.append(
            "🛡️ NSFW filtri aktiv idi. Hədəf kontent pornografiya kimi qiymətləndirilibsə, emal bloklanır. "
            "Kontent sizə aiddirsə və qanunidirsə, filtri söndürüb yenidən yoxlaya bilərsiniz."
        )
    lines.append(
        "Digər ehtimallar: hədəfdə üz tapılmadı, dəstəklənməyən fayl formatı və ya yaddaş limiti. "
        "Canlı log bölməsinə baxın."
    )
    return "\n\n".join(lines)


def _normalize_pipeline_options(options: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(options)

    detector_model = normalized.get("detector_model")
    if detector_model not in FACE_DETECTOR_MODELS:
        detector_model = DEFAULT_FACE_DETECTOR_MODEL
    detector_sizes = FACE_DETECTOR_SIZES[detector_model]
    detector_size = normalized.get("detector_size")
    if detector_size not in detector_sizes:
        detector_size = (
            DEFAULT_FACE_DETECTOR_SIZE if DEFAULT_FACE_DETECTOR_SIZE in detector_sizes else detector_sizes[-1]
        )

    angles = [
        str(angle)
        for angle in (normalized.get("detector_angles") or [])
        if str(angle) in DETECTOR_ANGLE_VALUES
    ]
    if not angles:
        angles = ["0"]

    landmarker_model = normalized.get("landmarker_model")
    if landmarker_model not in FACE_LANDMARKER_MODELS:
        landmarker_model = DEFAULT_FACE_LANDMARKER_MODEL

    enhancer_model = normalized.get("face_enhancer_model")
    if enhancer_model not in FACE_ENHANCER_MODELS:
        enhancer_model = DISABLED_MODEL

    expression_model = normalized.get("expression_restorer_model")
    if expression_model not in EXPRESSION_RESTORER_MODELS:
        expression_model = DISABLED_MODEL

    selector_mode = normalized.get("selector_mode")
    if selector_mode not in SELECTOR_MODES:
        selector_mode = DEFAULT_SELECTOR_MODE

    normalized.update(
        {
            "selector_mode": selector_mode,
            "detector_model": detector_model,
            "detector_size": detector_size,
            "detector_score": _clamp_step(
                normalized.get("detector_score", DEFAULT_FACE_DETECTOR_SCORE), 0.0, 1.0
            ),
            "detector_angles": angles,
            "tracker_score": _clamp_step(
                normalized.get("tracker_score", DEFAULT_FACE_TRACKER_SCORE), 0.0, 0.5
            ),
            "landmarker_model": landmarker_model,
            "face_enhancer_model": enhancer_model,
            "expression_restorer_model": expression_model,
            "reference_face_distance": _clamp_step(
                normalized.get("reference_face_distance", DEFAULT_REFERENCE_FACE_DISTANCE), 0.0, 1.0
            ),
            "face_swapper_temporal_consistency": _clamp_step(
                normalized.get(
                    "face_swapper_temporal_consistency", DEFAULT_FACE_SWAPPER_TEMPORAL_CONSISTENCY
                ),
                0.0,
                1.0,
            ),
            "face_swapper_identity_lock": _clamp_step(
                normalized.get("face_swapper_identity_lock", DEFAULT_FACE_SWAPPER_IDENTITY_LOCK),
                0.0,
                1.0,
            ),
            "face_enhancer_texture_strength": _clamp_step(
                normalized.get(
                    "face_enhancer_texture_strength", DEFAULT_FACE_ENHANCER_TEXTURE_STRENGTH
                ),
                0.0,
                1.0,
            ),
            "face_enhancer_color_match": _clamp_step(
                normalized.get("face_enhancer_color_match", DEFAULT_FACE_ENHANCER_COLOR_MATCH),
                0.0,
                1.0,
            ),
            "face_enhancer_mask_feather": _clamp_int_step(
                normalized.get("face_enhancer_mask_feather", DEFAULT_FACE_ENHANCER_MASK_FEATHER),
                0,
                100,
                5,
            ),
        }
    )
    return normalized


def _build_job_command(
    kind: str,
    source_path: Path,
    target_path: Path,
    output_path: Path,
    options: Dict[str, Any],
    temp_path: Path,
    jobs_path: Path,
    nsfw_enabled: bool,
) -> list:
    options = _normalize_pipeline_options(options)
    mask_types = list(MASK_TYPES[options["mask_mode"]])
    mouth_mode = options.get("mouth_mode", DEFAULT_MOUTH_MODE)
    mouth_regions = MOUTH_MODES[mouth_mode]["regions"]
    if mouth_regions and "region" not in mask_types:
        mask_types.append("region")

    processors = ["face_swapper"]
    if options["expression_restorer_model"] != DISABLED_MODEL:
        processors.append("expression_restorer")
    if options["face_enhancer_model"] != DISABLED_MODEL:
        processors.append("face_enhancer")

    cmd = [
        PYTHON, "facefusion.py", "headless-run",
        "--temp-path", str(temp_path),
        "--jobs-path", str(jobs_path),
        "--processors", *processors,
        "-s", str(source_path),
        "-t", str(target_path),
        "-o", str(output_path),
        "--face-detector-model", options["detector_model"],
        "--face-detector-size", options["detector_size"],
        "--face-detector-score", f"{options['detector_score']:.2f}",
        "--face-detector-angles", *options["detector_angles"],
        "--face-landmarker-model", options["landmarker_model"],
        "--face-tracker-score", f"{options['tracker_score']:.2f}",
        "--face-selector-mode", options["selector_mode"],
        "--reference-face-distance", f"{options['reference_face_distance']:.2f}",
        "--face-swapper-model", options["model"],
        "--face-swapper-pixel-boost", options["pixel_boost"],
        "--face-swapper-temporal-consistency", f"{options['face_swapper_temporal_consistency']:.2f}",
        "--face-swapper-identity-lock", f"{options['face_swapper_identity_lock']:.2f}",
        "--face-mask-types", *mask_types,
        "--face-occluder-model", FACE_OCCLUDER_MODEL,
        "--face-parser-model", FACE_PARSER_MODEL,
        "--execution-providers", *EXECUTION_PROVIDERS,
        "--execution-thread-count", str(EXECUTION_THREAD_COUNT),
        "--workflow-strategy", WORKFLOW_STRATEGY,
        "--log-level", FACEFUSION_LOG_LEVEL,
        "--nsfw-filter" if nsfw_enabled else "--no-nsfw-filter",
    ]
    if options["face_enhancer_model"] != DISABLED_MODEL:
        cmd += [
            "--face-enhancer-model", options["face_enhancer_model"],
            "--face-enhancer-blend", str(DEFAULT_FACE_ENHANCER_BLEND),
            "--face-enhancer-weight", f"{DEFAULT_FACE_ENHANCER_WEIGHT:.2f}",
            "--face-enhancer-texture-strength", f"{options['face_enhancer_texture_strength']:.2f}",
            "--face-enhancer-color-match", f"{options['face_enhancer_color_match']:.2f}",
            "--face-enhancer-mask-feather", str(int(options["face_enhancer_mask_feather"])),
        ]
    if options["expression_restorer_model"] != DISABLED_MODEL:
        cmd += [
            "--expression-restorer-model", options["expression_restorer_model"],
            "--expression-restorer-factor", str(DEFAULT_EXPRESSION_RESTORER_FACTOR),
        ]
    if mouth_regions:
        cmd += ["--face-mask-regions", *mouth_regions]
    if kind == "image":
        cmd += [
            "--output-image-quality", str(int(options["image_quality"])),
            "--output-image-scale", f"{float(options['image_scale']):.2f}",
        ]
    else:
        # Use libx264 on CPU for final encoding to avoid NVENC VRAM conflicts on L4
        cmd += [
            "--output-video-encoder", "libx264",
            "--output-video-preset", "veryfast",
            "--output-video-quality", str(int(options["video_quality"])),
            "--output-audio-encoder", "aac",
        ]
        if options.get("video_fps"):
            cmd += ["--output-video-fps", str(int(options["video_fps"]))]
    return cmd


def _stage_progress_fraction(stage: str, pct: Optional[int]) -> float:
    """Map subprocess stage + percent into a smooth overall 0..1 progress fraction."""
    if pct is None:
        return 0.25
    frac = max(0.0, min(1.0, pct / 100.0))
    if "yüklənir" in stage or "extract" in stage.lower():
        return 0.10 + 0.15 * frac
    if "analiz" in stage.lower():
        return 0.25 + 0.10 * frac
    if "emal" in stage.lower() or "təkmilləşdir" in stage.lower() or "bərpa" in stage.lower():
        return 0.35 + 0.50 * frac
    if "birləş" in stage.lower() or "yaradılır" in stage.lower():
        return 0.85 + 0.12 * frac
    return 0.20 + 0.72 * frac


def _run_job_stream(
    kind: str,
    source_file: str,
    target_file: str,
    options: Dict[str, Any],
    nsfw_enabled: bool,
    progress: Optional[Any] = None,
) -> Generator[Tuple[Optional[str], str, str], None, None]:
    """Run a FaceFusion job and yield live (output_path, status_markdown, log_text)."""
    log_buf = _LogBuffer(maxlen=120)
    events: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    result_holder: Dict[str, Any] = {}

    def report(fraction: float, desc: str) -> None:
        if progress is not None:
            try:
                progress(max(0.0, min(1.0, fraction)), desc=desc)
            except Exception:  # noqa: BLE001
                pass

    def _emit_status(status: str, line: str, frac: Optional[float] = None, is_prog: bool = False, stage: str = "") -> None:
        log_buf.append(line, is_progress=is_prog, stage=stage)
        if frac is not None:
            report(frac, status)
        events.put(("update", (status, log_buf.text())))

    def _worker() -> None:
        workdir: Optional[Path] = None
        try:
            _emit_status("⏳ FaceFusion hazırlanır...", "[job] FaceFusion mühiti yoxlanılır...", 0.03)
            ensure_facefusion()

            source_path = Path(source_file)
            target_path = Path(target_file)
            if not source_path.is_file():
                raise FriendlyError("Mənbə şəkli tapılmadı.")
            if not target_path.is_file():
                raise FriendlyError("Hədəf fayl tapılmadı.")

            model = options.get("model")
            if model not in MODEL_META:
                raise FriendlyError(f"Naməlum model: `{model}`. Mövcud modellər: {', '.join(MODEL_ORDER)}.")
            if options.get("mask_mode", "box") not in MASK_TYPES:
                raise FriendlyError(f"Naməlum mask tipi: `{options.get('mask_mode')}`.")
            if options.get("mouth_mode", DEFAULT_MOUTH_MODE) not in MOUTH_MODES:
                raise FriendlyError(f"Naməlum ağız/dodaq seçimi: `{options.get('mouth_mode')}`.")
            opts = dict(options)
            if opts.get("pixel_boost") not in MODEL_BOOSTS[model]:
                opts["pixel_boost"] = MODEL_DEFAULT_BOOST[model]
            opts = _normalize_pipeline_options(opts)

            for binary in ("ffmpeg", "ffprobe", "curl"):
                if shutil.which(binary) is None:
                    raise FriendlyError(
                        f"`{binary}` tapılmadı. Space-in `packages.txt` faylında ffmpeg və curl olduğundan əmin olun."
                    )

            source_ext = source_path.suffix.lower()
            target_ext = target_path.suffix.lower()
            if source_ext not in SOURCE_IMAGE_EXTENSIONS:
                raise FriendlyError(
                    f"Mənbə şəklin formatı dəstəklənmir ({source_ext or 'uzantısız'}). JPG, PNG, WEBP və ya BMP yükləyin."
                )

            if kind == "image":
                if target_ext not in TARGET_IMAGE_EXTENSIONS:
                    raise FriendlyError(
                        f"Hədəf şəklin formatı dəstəklənmir ({target_ext or 'uzantısız'}). JPG, PNG, WEBP və ya BMP yükləyin."
                    )
            else:
                if target_ext not in TARGET_VIDEO_EXTENSIONS:
                    raise FriendlyError(
                        f"Hədəf videonun formatı dəstəklənmir ({target_ext or 'uzantısız'}). "
                        "MP4, MOV, MKV, WEBM, M4V və ya AVI yükləyin."
                    )
                duration = _probe_video_duration(target_path)
                if duration is not None and duration > MAX_VIDEO_SECONDS:
                    raise FriendlyError(
                        f"Video {duration:.1f} saniyədir, maksimum icazə verilən uzunluq {MAX_VIDEO_SECONDS:.0f} saniyədir. "
                        "Videonu qısaldıb yenidən yükləyin (limit `MAX_VIDEO_SECONDS` dəyişəni ilə artırıla bilər)."
                    )
                if duration is not None:
                    _emit_status(
                        f"🎬 Video uzunluğu: {duration:.1f} san",
                        f"[job] Hədəf video uzunluğu: {duration:.1f} san",
                        0.06,
                    )

            job_id = uuid.uuid4().hex[:12]
            workdir = WORK_ROOT / job_id
            input_dir = workdir / "input"
            output_dir = workdir / "output"
            temp_dir = workdir / "temp"
            jobs_dir = workdir / "jobs"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            source_copy = input_dir / f"source{source_ext}"
            target_copy = input_dir / f"target{target_ext}"
            shutil.copyfile(source_path, source_copy)
            shutil.copyfile(target_path, target_copy)
            if kind == "video":
                normalized_mp4 = input_dir / "target_cfr.mp4"
                target_copy = _normalize_video_if_needed(
                    target_copy,
                    normalized_mp4,
                    lambda msg: _emit_status("🛠️ Video FPS düzəldilir...", msg, 0.07),
                )
                target_ext = target_copy.suffix.lower()
            output_path = output_dir / f"result{target_ext}"

            cmd = _build_job_command(kind, source_copy, target_copy, output_path, opts, temp_dir, jobs_dir, nsfw_enabled)

            if _PREFETCH_STARTED and not _PREFETCH_DONE.is_set():
                _emit_status(
                    "⬇️ İlkin modellər endirilir, gözləyin...",
                    "[job] İlkin model yükləməsinin tamamlanması gözlənilir...",
                    0.08,
                )
                while not _PREFETCH_DONE.is_set():
                    prefetch_tail = _get_prefetch_log_text().splitlines()
                    if prefetch_tail:
                        last_pf = prefetch_tail[-1]
                        _emit_status(f"⬇️ Ön-yükləmə: {last_pf}", last_pf, 0.10, is_prog=True, stage="prefetch")
                    _PREFETCH_DONE.wait(timeout=1.0)

            device_info = GPU_NAME or ("CUDA GPU" if IS_GPU else "CPU")
            if not is_model_cached(model):
                size_text = _format_size(MODEL_META[model]["size_mb"])
                _emit_status(
                    f"⬇️ `{model}` modeli ilk dəfə endirilir (~{size_text})...",
                    f"[job {job_id}] `{model}` endirilir (~{size_text}) | Cihaz: {device_info} | Thread: {EXECUTION_THREAD_COUNT}",
                    0.12,
                )
            else:
                _emit_status(
                    f"🚀 Model yüklənir və emal başlayır ({device_info})...",
                    f"[job {job_id}] Başladı | Model: {model} | Cihaz: {device_info} | Provayder: {EXECUTION_PROVIDERS} | Thread: {EXECUTION_THREAD_COUNT}",
                    0.15,
                )

            started_at = time.time()

            def _on_subproc_event(pct: Optional[int], stage: str, formatted: str, is_prog: bool) -> None:
                if pct is not None:
                    rem = 100 - pct
                    status = f"⚙️ **{stage}:** {pct}% (qalan: {rem}%)"
                    frac = _stage_progress_fraction(stage, pct)
                else:
                    status = f"⚙️ **{stage}...**"
                    frac = None
                _emit_status(status, formatted, frac=frac, is_prog=is_prog, stage=stage)

            with RUN_LOCK:
                returncode, raw_log = run_facefusion(
                    cmd,
                    JOB_TIMEOUT_SECONDS,
                    on_event=_on_subproc_event,
                    log_prefix=f"[job {job_id}]",
                )
            elapsed = time.time() - started_at

            if returncode != 0 or not output_path.is_file():
                cleaned = clean_log(raw_log)
                raise FriendlyError(_explain_failure(returncode, cleaned, nsfw_enabled))

            _emit_status("📦 Nəticə hazırlanır...", f"[job {job_id}] Tamamlandı ({elapsed:.1f} san). Fayl hazırlanır...", 0.98)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            _cleanup_old_outputs()
            final_path = OUTPUT_DIR / f"{kind}-{job_id}{target_ext}"
            shutil.move(str(output_path), str(final_path))
            result_holder["output_path"] = str(final_path)
            result_holder["elapsed"] = elapsed
            result_holder["options"] = opts
        except FriendlyError as exc:
            result_holder["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            result_holder["error"] = f"Gözlənilməz xəta: {type(exc).__name__}: {exc}"
        finally:
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)
            events.put(("done", None))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    last_status = "⏳ Başladılır..."
    last_log = ""
    last_yield_time = 0.0

    while True:
        try:
            event_type, payload = events.get(timeout=0.35)
        except queue.Empty:
            continue

        if event_type == "done":
            break

        last_status, last_log = payload
        now = time.time()
        if now - last_yield_time >= 0.25:
            yield None, last_status, last_log
            last_yield_time = now

    worker.join(timeout=5)
    final_log = log_buf.text()

    if "error" in result_holder:
        yield None, f"❌ {result_holder['error']}", final_log
        return

    report(1.0, "Hazırdır!")
    opts = result_holder["options"]
    success_msg = _success_message(
        result_holder["elapsed"],
        opts["model"],
        opts["pixel_boost"],
        opts["mouth_mode"],
        opts["face_enhancer_model"],
        opts["expression_restorer_model"],
        opts["tracker_score"],
    )
    yield result_holder["output_path"], success_msg, final_log


# --------------------------------------------------------------------------
# Gradio handlers
# --------------------------------------------------------------------------

def on_model_change(model: str) -> Tuple[Any, str]:
    if model not in MODEL_META:
        return gr.update(), ""
    boosts = MODEL_BOOSTS[model]
    return (
        gr.update(choices=boosts, value=MODEL_DEFAULT_BOOST[model]),
        model_info_markdown(model),
    )


def on_detector_model_change(detector_model: str) -> Any:
    sizes = FACE_DETECTOR_SIZES.get(detector_model) or ["640x640"]
    value = DEFAULT_FACE_DETECTOR_SIZE if DEFAULT_FACE_DETECTOR_SIZE in sizes else sizes[-1]
    return gr.update(choices=sizes, value=value)


def build_pipeline_controls() -> Dict[str, Any]:
    with gr.Row():
        detector_model = gr.Dropdown(
            choices=FACE_DETECTOR_MODELS,
            value=DEFAULT_FACE_DETECTOR_MODEL,
            label="Face Detector Model",
            info="yolo_face sürətli və video üçün stabildir; retinaface/scrfd daha dəqiq, yunet yüngüldür; many hamısını işlədir.",
        )
        detector_size = gr.Dropdown(
            choices=FACE_DETECTOR_SIZES[DEFAULT_FACE_DETECTOR_MODEL],
            value=DEFAULT_FACE_DETECTOR_SIZE,
            label="Face Detector Size",
            info="Detektor giriş ölçüsü (default: 640x640).",
        )
        detector_score = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_DETECTOR_SCORE,
            step=0.05,
            label="Face Detector Score",
            info="Aşağı hədd = daha çox üz tapılır (videoda itib-gəlməni azaldır).",
        )
    with gr.Row():
        detector_angles = gr.Dropdown(
            choices=DETECTOR_ANGLE_VALUES,
            value=list(DEFAULT_FACE_DETECTOR_ANGLES),
            multiselect=True,
            label="Detector Bucaqları (angles)",
            info="0 = düz üz. 90/180/270 əyilmiş/çevrilmiş kadrlarda üzü tapır, amma hər bucaq deteksiyanı ayrıca işlədir (yavaşladır).",
        )
        tracker_score = gr.Slider(
            0.0,
            0.5,
            value=DEFAULT_FACE_TRACKER_SCORE,
            step=0.05,
            label="Face Tracker Score",
            info="0 = tracker söndürülür. >0 qonşu kadrlardan itmiş üzü bərpa edir (video üçün tövsiyə olunur).",
        )
        reference_distance = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_REFERENCE_FACE_DISTANCE,
            step=0.05,
            label="Reference Face Distance",
            info="reference seçim rejimində uyğunluq həddi. Böyük dəyər = daha stabil, kiçik = daha ciddi.",
        )
    with gr.Row():
        landmarker_model = gr.Dropdown(
            choices=FACE_LANDMARKER_MODELS,
            value=DEFAULT_FACE_LANDMARKER_MODEL,
            label="Face Landmarker Model",
            info="2dfan4 standartdır; peppa_wutz/hrffa alternativdir; many hamısını işlədir.",
        )
        enhancer_model = gr.Dropdown(
            choices=[(f"{DISABLED_MODEL} — aktiv deyil", DISABLED_MODEL)]
            + [(model, model) for model in FACE_ENHANCER_MODELS],
            value=DEFAULT_FACE_ENHANCER_MODEL,
            label="Face Enhancer Model",
            info="Seçilərsə face_enhancer processoru işə düşür (L4-də rahat işləyir, daha keyfiyyətli).",
        )
        expression_model = gr.Dropdown(
            choices=[(f"{DISABLED_MODEL} — aktiv deyil", DISABLED_MODEL)]
            + [(model, model) for model in EXPRESSION_RESTORER_MODELS],
            value=DEFAULT_EXPRESSION_RESTORER_MODEL,
            label="Expression Restorer Model",
            info="Seçilərsə expression_restorer processoru hədəfin mimikasını qoruyur.",
        )
    with gr.Row():
        temporal_consistency = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_SWAPPER_TEMPORAL_CONSISTENCY,
            step=0.05,
            label="Face Swapper — Temporal Consistency",
            info="Kadrlar arası titrəməni azaldır (optik axın + landmark/mask/çıxış stabilləşdirməsi). 0.35 standart; 0 = söndürülür. Videoda tövsiyə olunur.",
        )
        identity_lock = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_SWAPPER_IDENTITY_LOCK,
            step=0.05,
            label="Face Swapper — Identity Lock",
            info="Üz trekinin əvvəlindəki identity embedding-ə bağlayır (identity drift-i azaldır). 0.5 standart; 0 = söndürülür.",
        )
    with gr.Row():
        texture_strength = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_ENHANCER_TEXTURE_STRENGTH,
            step=0.05,
            label="Face Enhancer — Texture Strength",
            info="Təkmilləşdirilmiş üzə orijinal dəri teksturasını qaytarır, «plastik görünüş»ü azaldır (2K/4K/8K detalları qorunur). 0.35 standart; yalnız Face Enhancer seçildikdə tətbiq olunur.",
        )
        color_match = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_ENHANCER_COLOR_MATCH,
            step=0.05,
            label="Face Enhancer — Color Match",
            info="Təkmilləşdirilmiş üzün işıq/rəng statistikasını orijinal üzlə uyğunlaşdırır. 0.5 standart; 0 = söndürülür.",
        )
        mask_feather = gr.Slider(
            0,
            100,
            value=DEFAULT_FACE_ENHANCER_MASK_FEATHER,
            step=5,
            label="Face Enhancer — Mask Feather",
            info="Təkmilləşdirmə maskasının kənarını yumşaldır, kadrla tikişsiz birləşmə verir. 20 standart; 0 = sərt kənar.",
        )
    return {
        "detector_model": detector_model,
        "detector_size": detector_size,
        "detector_score": detector_score,
        "detector_angles": detector_angles,
        "tracker_score": tracker_score,
        "reference_distance": reference_distance,
        "landmarker_model": landmarker_model,
        "enhancer_model": enhancer_model,
        "expression_model": expression_model,
        "temporal_consistency": temporal_consistency,
        "identity_lock": identity_lock,
        "texture_strength": texture_strength,
        "color_match": color_match,
        "mask_feather": mask_feather,
    }


def _effective_nsfw(value: Any) -> bool:
    if not ALLOW_NSFW_TOGGLE:
        return True
    return bool(value)


def _success_message(
    elapsed: float,
    model: str,
    pixel_boost: str,
    mouth_mode: str,
    face_enhancer_model: str = DISABLED_MODEL,
    expression_restorer_model: str = DISABLED_MODEL,
    tracker_score: float = 0.0,
) -> str:
    mouth_short = MOUTH_MODES.get(mouth_mode, MOUTH_MODES[DEFAULT_MOUTH_MODE])["short"]
    extras = [f"tracker score: {_clamp_step(tracker_score, 0.0, 0.5):.2f}"]
    if face_enhancer_model and face_enhancer_model != DISABLED_MODEL:
        extras.append(f"enhancer: `{face_enhancer_model}`")
    if expression_restorer_model and expression_restorer_model != DISABLED_MODEL:
        extras.append(f"expression: `{expression_restorer_model}`")
    return (
        f"✅ Hazırdır — {elapsed:.1f} saniyə. Model: `{model}`, pixel boost: `{pixel_boost}`, "
        f"ağız/dodaq: {mouth_short}, " + ", ".join(extras) + "."
    )


def _pipeline_options(
    detector_model: str,
    detector_size: str,
    detector_score: float,
    detector_angles: Any,
    tracker_score: float,
    landmarker_model: str,
    face_enhancer_model: str,
    expression_restorer_model: str,
    reference_face_distance: float,
    temporal_consistency: float,
    identity_lock: float,
    enhancer_texture_strength: float,
    enhancer_color_match: float,
    enhancer_mask_feather: float,
) -> Dict[str, Any]:
    return {
        "detector_model": detector_model,
        "detector_size": detector_size,
        "detector_score": detector_score,
        "detector_angles": detector_angles or ["0"],
        "tracker_score": tracker_score,
        "landmarker_model": landmarker_model,
        "face_enhancer_model": face_enhancer_model or DISABLED_MODEL,
        "expression_restorer_model": expression_restorer_model or DISABLED_MODEL,
        "reference_face_distance": reference_face_distance,
        "face_swapper_temporal_consistency": temporal_consistency,
        "face_swapper_identity_lock": identity_lock,
        "face_enhancer_texture_strength": enhancer_texture_strength,
        "face_enhancer_color_match": enhancer_color_match,
        "face_enhancer_mask_feather": enhancer_mask_feather,
    }


@gpu_decorator(duration=120)
def handle_image(
    source_file: Optional[str],
    target_file: Optional[str],
    model: str,
    pixel_boost: str,
    selector_mode: str,
    mask_mode: str,
    mouth_mode: str,
    detector_model: str,
    detector_size: str,
    detector_score: float,
    detector_angles: Any,
    tracker_score: float,
    landmarker_model: str,
    face_enhancer_model: str,
    expression_restorer_model: str,
    reference_face_distance: float,
    temporal_consistency: float,
    identity_lock: float,
    enhancer_texture_strength: float,
    enhancer_color_match: float,
    enhancer_mask_feather: float,
    image_quality: float,
    image_scale: float,
    nsfw_filter: bool,
    progress: gr.Progress = gr.Progress(),
) -> Generator[Tuple[Optional[str], str, str], None, None]:
    if not source_file:
        yield None, "❌ Əvvəlcə mənbə üz şəkli yükləyin.", ""
        return
    if not target_file:
        yield None, "❌ Əvvəlcə hədəf şəkil yükləyin.", ""
        return

    options = {
        "model": model,
        "pixel_boost": pixel_boost,
        "selector_mode": selector_mode,
        "mask_mode": mask_mode,
        "mouth_mode": mouth_mode,
        **_pipeline_options(
            detector_model,
            detector_size,
            detector_score,
            detector_angles,
            tracker_score,
            landmarker_model,
            face_enhancer_model,
            expression_restorer_model,
            reference_face_distance,
            temporal_consistency,
            identity_lock,
            enhancer_texture_strength,
            enhancer_color_match,
            enhancer_mask_feather,
        ),
        "image_quality": image_quality,
        "image_scale": image_scale,
    }
    yield from _run_job_stream("image", source_file, target_file, options, _effective_nsfw(nsfw_filter), progress)


@gpu_decorator(duration=300)
def handle_video(
    source_file: Optional[str],
    target_file: Optional[str],
    model: str,
    pixel_boost: str,
    selector_mode: str,
    mask_mode: str,
    mouth_mode: str,
    detector_model: str,
    detector_size: str,
    detector_score: float,
    detector_angles: Any,
    tracker_score: float,
    landmarker_model: str,
    face_enhancer_model: str,
    expression_restorer_model: str,
    reference_face_distance: float,
    temporal_consistency: float,
    identity_lock: float,
    enhancer_texture_strength: float,
    enhancer_color_match: float,
    enhancer_mask_feather: float,
    video_quality: float,
    fps_choice: str,
    nsfw_filter: bool,
    progress: gr.Progress = gr.Progress(),
) -> Generator[Tuple[Optional[str], str, str], None, None]:
    if not source_file:
        yield None, "❌ Əvvəlcə mənbə üz şəkli yükləyin.", ""
        return
    if not target_file:
        yield None, "❌ Əvvəlcə hədəf video yükləyin.", ""
        return

    video_fps = None if fps_choice == "Orijinal" else int(fps_choice)
    options = {
        "model": model,
        "pixel_boost": pixel_boost,
        "selector_mode": selector_mode,
        "mask_mode": mask_mode,
        "mouth_mode": mouth_mode,
        **_pipeline_options(
            detector_model,
            detector_size,
            detector_score,
            detector_angles,
            tracker_score,
            landmarker_model,
            face_enhancer_model,
            expression_restorer_model,
            reference_face_distance,
            temporal_consistency,
            identity_lock,
            enhancer_texture_strength,
            enhancer_color_match,
            enhancer_mask_feather,
        ),
        "video_quality": video_quality,
        "video_fps": video_fps,
    }
    yield from _run_job_stream("video", source_file, target_file, options, _effective_nsfw(nsfw_filter), progress)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

USAGE_RULES = """
- Yalnız **özünüzə məxsus** və ya **açıq razılıq aldığınız** şəxslərin media fayllarını yükləyin.
- **Yetkinlik yaşına çatmayan şəxslərin** təsvirləri ilə heç bir emal qadağandır.
- **Razılığı olmayan** intim/NSFW kontent və ya başqasını aldadmaq, təqlid etmək, zərər vermək məqsədi ilə istifadə qadağandır.
- NSFW filtrini söndürmək yalnız qanuni və razılıqlı kontent üçün nəzərdə tutulub; məsuliyyət tamamilə istifadəçinin üzərindədir.
- Yüklədiyiniz fayllar emal üçün müvəqqəti qovluqda saxlanılır və emaldan sonra silinir; nəticələr də müəyyən müddətdən sonra təmizlənir.
- FaceFusion və istifadə olunan modellərin öz lisenziyaları (OpenRAIL-AS, bəzi modellər üçün Non-Commercial) var; kommersiya istifadəsindən əvvəl lisenziyaları yoxlayın.
"""

NSFW_LABEL = "🛡️ NSFW filtri aktivdir (tövsiyə olunur)"
NSFW_INFO = (
    "Söndürsəniz FaceFusion-un kontent analizatoru işləməyəcək. "
    "Yalnız 18+ və razılıqlı, qanuni kontent üçün söndürün."
)


def build_demo() -> gr.Blocks:
    nsfw_value = True
    nsfw_interactive = ALLOW_NSFW_TOGGLE
    nsfw_info = NSFW_INFO if ALLOW_NSFW_TOGGLE else "Bu Space-də NSFW filtri həmişə aktivdir."

    if _SETUP_READY:
        prefetch_text = ", ".join(f"`{model}`" for model in PREFETCH_MODELS)
        setup_banner = (
            f"🟢 {_SETUP_MESSAGE} İlkin olaraq {prefetch_text} və ortaq modellər fonda endirilir; "
            "digər modellər seçilib istifadə edilən an avtomatik endirilir."
        )
    else:
        setup_banner = f"🔴 {_SETUP_MESSAGE}"

    if IS_GPU:
        device_label = f"GPU ({GPU_NAME or 'CUDA'})"
    else:
        device_label = "CPU"
    info_line = (
        f"**Cihaz:** {device_label} · **Provayder:** `{', '.join(EXECUTION_PROVIDERS)}` · "
        f"**Maks. video:** {MAX_VIDEO_SECONDS:.0f} san · **Thread:** {EXECUTION_THREAD_COUNT} · "
        f"**Log:** `{FACEFUSION_LOG_LEVEL}` · **FaceFusion:** {FACEFUSION_VERSION}"
    )

    with gr.Blocks(title="FaceFusion Space (L4 Ready)", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎭 FaceFusion — üz dəyişdirmə\nŞəkil və ya videoda üzü əvəz edin. Real-vaxt loglar və qalan faiz göstəricisi aktivdir.")
        gr.Markdown(setup_banner)
        gr.Markdown(info_line)

        with gr.Accordion("⚠️ İstifadə qaydaları və məsuliyyət (mütləq oxuyun)", open=False):
            gr.Markdown(USAGE_RULES)

        with gr.Accordion(f"📋 Bütün modellər — ölçü və lisenziyalar ({len(MODEL_ORDER)} model)", open=False):
            gr.Markdown(build_model_table())

        with gr.Tabs():
            with gr.Tab("🖼️ Şəkil"):
                with gr.Row():
                    img_source = gr.Image(
                        label="Mənbə üz (source) — kimin üzü götürülür",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=320,
                    )
                    img_target = gr.Image(
                        label="Hədəf şəkil (target) — üzün əvəz olunacağı şəkil",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=320,
                    )
                with gr.Row():
                    with gr.Column():
                        img_model = gr.Dropdown(
                            choices=model_choices(),
                            value=DEFAULT_MODEL,
                            label=f"Model (bütün {len(MODEL_ORDER)} FaceFusion modeli)",
                            info="İlk istifadədə seçilmiş model avtomatik endirilir.",
                        )
                        img_boost = gr.Dropdown(
                            choices=MODEL_BOOSTS[DEFAULT_MODEL],
                            value=MODEL_DEFAULT_BOOST[DEFAULT_MODEL],
                            label="Pixel boost",
                            info="Böyük dəyər = daha yüksək keyfiyyət, daha yavaş emal.",
                        )
                    with gr.Column():
                        img_selector = gr.Dropdown(
                            choices=SELECTOR_MODES,
                            value=DEFAULT_SELECTOR_MODE,
                            label="Üz seçimi (face selector)",
                            info=SELECTOR_MODE_INFO,
                        )
                        img_mask = gr.Dropdown(
                            choices=list(MASK_TYPES.keys()),
                            value="box",
                            label="Mask tipi",
                            info=MASK_INFO,
                        )
                    with gr.Column():
                        img_mouth = gr.Dropdown(
                            choices=MOUTH_MODE_CHOICES,
                            value=DEFAULT_MOUTH_MODE,
                            label="Ağız və dodaqlar",
                            info=MOUTH_INFO,
                        )
                        img_quality = gr.Slider(0, 100, value=90, step=1, label="Çıxış keyfiyyəti")
                        img_scale = gr.Slider(0.25, 2.0, value=1.0, step=0.25, label="Çıxış ölçüsü (scale)")
                img_model_info = gr.Markdown(model_info_markdown(DEFAULT_MODEL))
                with gr.Accordion("⚙️ Detektor, landmarker, enhancer və tracker parametrləri", open=True):
                    img_pipe = build_pipeline_controls()
                img_nsfw = gr.Checkbox(
                    value=nsfw_value,
                    label=NSFW_LABEL,
                    info=nsfw_info,
                    interactive=nsfw_interactive,
                )
                img_button = gr.Button("Şəkli dəyişdir", variant="primary")
                with gr.Row():
                    img_output = gr.Image(label="Nəticə", type="filepath", height=420, interactive=False)
                    with gr.Column():
                        img_status = gr.Markdown("Hələ heç nə emal olunmayıb.")
                        img_logs = gr.Textbox(
                            label="Canlı proses logları (yükləmə, extract, faiz)",
                            lines=12,
                            max_lines=20,
                            interactive=False,
                            autoscroll=True,
                        )

            with gr.Tab("🎬 Video"):
                with gr.Row():
                    vid_source = gr.Image(
                        label="Mənbə üz (source) — kimin üzü götürülür",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=320,
                    )
                    vid_target = gr.Video(label="Hədəf video (target)", sources=["upload"], height=320)
                with gr.Row():
                    with gr.Column():
                        vid_model = gr.Dropdown(
                            choices=model_choices(),
                            value=DEFAULT_MODEL,
                            label=f"Model (bütün {len(MODEL_ORDER)} FaceFusion modeli)",
                            info="İlk istifadədə seçilmiş model avtomatik endirilir.",
                        )
                        vid_boost = gr.Dropdown(
                            choices=MODEL_BOOSTS[DEFAULT_MODEL],
                            value=MODEL_DEFAULT_BOOST[DEFAULT_MODEL],
                            label="Pixel boost",
                            info="Böyük dəyər = daha yüksək keyfiyyət, daha yavaş emal.",
                        )
                    with gr.Column():
                        vid_selector = gr.Dropdown(
                            choices=SELECTOR_MODES,
                            value=DEFAULT_SELECTOR_MODE,
                            label="Üz seçimi (face selector)",
                            info=SELECTOR_MODE_INFO,
                        )
                        vid_mask = gr.Dropdown(
                            choices=list(MASK_TYPES.keys()),
                            value="box",
                            label="Mask tipi",
                            info=MASK_INFO,
                        )
                    with gr.Column():
                        vid_mouth = gr.Dropdown(
                            choices=MOUTH_MODE_CHOICES,
                            value=DEFAULT_MOUTH_MODE,
                            label="Ağız və dodaqlar",
                            info=MOUTH_INFO,
                        )
                        vid_quality = gr.Slider(0, 100, value=80, step=1, label="Video keyfiyyəti")
                        vid_fps = gr.Dropdown(
                            choices=VIDEO_FPS_CHOICES,
                            value="Orijinal",
                            label="Çıxış FPS",
                            info="L4 GPU-da Orijinal və ya 24/30 FPS rahat işləyir.",
                        )
                vid_model_info = gr.Markdown(model_info_markdown(DEFAULT_MODEL))
                with gr.Accordion("⚙️ Detektor, landmarker, enhancer və tracker parametrləri", open=True):
                    vid_pipe = build_pipeline_controls()
                vid_nsfw = gr.Checkbox(
                    value=nsfw_value,
                    label=NSFW_LABEL,
                    info=nsfw_info,
                    interactive=nsfw_interactive,
                )
                vid_button = gr.Button("Videonu dəyişdir", variant="primary")
                with gr.Row():
                    vid_output = gr.Video(label="Nəticə", interactive=False)
                    with gr.Column():
                        vid_status = gr.Markdown(
                            f"Hələ heç nə emal olunmayıb. Qeyd: video maksimum {MAX_VIDEO_SECONDS:.0f} saniyə ola bilər."
                        )
                        vid_logs = gr.Textbox(
                            label="Canlı proses logları (yükləmə, extract, faiz)",
                            lines=12,
                            max_lines=20,
                            interactive=False,
                            autoscroll=True,
                        )

        img_model.change(fn=on_model_change, inputs=[img_model], outputs=[img_boost, img_model_info])
        vid_model.change(fn=on_model_change, inputs=[vid_model], outputs=[vid_boost, vid_model_info])
        img_pipe["detector_model"].change(
            fn=on_detector_model_change,
            inputs=[img_pipe["detector_model"]],
            outputs=[img_pipe["detector_size"]],
        )
        vid_pipe["detector_model"].change(
            fn=on_detector_model_change,
            inputs=[vid_pipe["detector_model"]],
            outputs=[vid_pipe["detector_size"]],
        )

        img_button.click(
            fn=handle_image,
            inputs=[
                img_source, img_target, img_model, img_boost, img_selector, img_mask, img_mouth,
                img_pipe["detector_model"], img_pipe["detector_size"], img_pipe["detector_score"],
                img_pipe["detector_angles"], img_pipe["tracker_score"], img_pipe["landmarker_model"],
                img_pipe["enhancer_model"], img_pipe["expression_model"], img_pipe["reference_distance"],
                img_pipe["temporal_consistency"], img_pipe["identity_lock"],
                img_pipe["texture_strength"], img_pipe["color_match"], img_pipe["mask_feather"],
                img_quality, img_scale, img_nsfw,
            ],
            outputs=[img_output, img_status, img_logs],
        )
        vid_button.click(
            fn=handle_video,
            inputs=[
                vid_source, vid_target, vid_model, vid_boost, vid_selector, vid_mask, vid_mouth,
                vid_pipe["detector_model"], vid_pipe["detector_size"], vid_pipe["detector_score"],
                vid_pipe["detector_angles"], vid_pipe["tracker_score"], vid_pipe["landmarker_model"],
                vid_pipe["enhancer_model"], vid_pipe["expression_model"], vid_pipe["reference_distance"],
                vid_pipe["temporal_consistency"], vid_pipe["identity_lock"],
                vid_pipe["texture_strength"], vid_pipe["color_match"], vid_pipe["mask_feather"],
                vid_quality, vid_fps, vid_nsfw,
            ],
            outputs=[vid_output, vid_status, vid_logs],
        )

    return demo


# --------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------

try:
    ensure_facefusion()
    start_prefetch()
except Exception as startup_exc:  # noqa: BLE001
    _safe_print(f"[startup] {startup_exc}")

demo = build_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=32)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        allowed_paths=[str(OUTPUT_DIR), str(WORK_ROOT)],
        show_error=True,
    )