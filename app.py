"""FaceFusion 中文工作台。启动时不加载模型，首次提交任务时准备运行环境。"""
from __future__ import annotations

import argparse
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
import traceback
import urllib.request
import uuid
import zlib
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Generator, Optional, Tuple

from segments import (
    MAX_SECONDS,
    Paused,
    VideoError,
    check_duration,
    probe,
    process_video,
)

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

DATA_ROOT = Path(os.environ.get(
    "FACEFUSION_DATA_DIR",
    Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "facefusion-zh"
)).expanduser().resolve()


def _directory(env, default):
    return Path(os.environ.get(env, default)).expanduser().resolve()


os.environ.setdefault("GRADIO_TEMP_DIR", str(DATA_ROOT / "uploads"))
RUNTIME_ROOT = _directory("FACEFUSION_RUNTIME_DIR", DATA_ROOT / "runtime")
FACEFUSION_DIR = _directory("FACEFUSION_DIR", RUNTIME_ROOT / "facefusion")
WORK_ROOT = _directory("FACEFUSION_WORK_DIR", DATA_ROOT / "work")
OUTPUT_DIR = _directory("FACEFUSION_OUTPUT_DIR", DATA_ROOT / "outputs")
JOBS_DIR = _directory("FACEFUSION_JOBS_DIR", DATA_ROOT / "jobs")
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
        "note": "AlphaFace 256 模型。",
    },
    "blendswap_256": {
        "vendor": "mapooon",
        "license": "Non-Commercial",
        "size_mb": 1661.4,
        "extras": [],
        "boosts": ["256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "模型约 1.66 GB，首次下载可能耗时较长。",
    },
    "ghost_1_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 537.0,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever 的 GHOST 第一版。",
    },
    "ghost_2_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 760.8,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever 的 GHOST 第二版。",
    },
    "ghost_3_256": {
        "vendor": "ai-forever",
        "license": "Apache-2.0",
        "size_mb": 877.6,
        "extras": ["crossface_ghost.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "ai-forever 的 GHOST 第三版。",
    },
    "hififace_unofficial_256": {
        "vendor": "GuijiAI",
        "license": "Unknown",
        "size_mb": 225.9,
        "extras": ["crossface_hififace.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "HiFiFace 非官方移植版。",
    },
    "hyperswap_1a_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion 的 HyperSwap 1a。",
    },
    "hyperswap_1b_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion 的 HyperSwap 1b。",
    },
    "hyperswap_1c_256": {
        "vendor": "FaceFusion",
        "license": "ResearchRAIL",
        "size_mb": 402.7,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "FaceFusion 的 HyperSwap 1c。",
    },
    "inswapper_128": {
        "vendor": "InsightFace",
        "license": "Non-Commercial",
        "size_mb": 555.3,
        "extras": [],
        "boosts": ["128x128", "256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "InsightFace 的轻量模型，适合作为起点。",
    },
    "inswapper_128_fp16": {
        "vendor": "InsightFace",
        "license": "Non-Commercial",
        "size_mb": 277.7,
        "extras": [],
        "boosts": ["128x128", "256x256", "384x384", "512x512", "768x768", "1024x1024"],
        "note": "半精度版本，在兼容的显卡上可减少显存占用。",
    },
    "simswap_256": {
        "vendor": "neuralchen",
        "license": "Non-Commercial",
        "size_mb": 242.5,
        "extras": ["crossface_simswap.onnx"],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "SimSwap 256 模型。",
    },
    "simswap_unofficial_512": {
        "vendor": "neuralchen",
        "license": "Non-Commercial",
        "size_mb": 261.3,
        "extras": ["crossface_simswap.onnx"],
        "boosts": ["512x512", "768x768", "1024x1024"],
        "note": "SimSwap 512 非官方版本。",
    },
    "uniface_256": {
        "vendor": "xc-csc101",
        "license": "Unknown",
        "size_mb": 407.0,
        "extras": [],
        "boosts": ["256x256", "512x512", "768x768", "1024x1024"],
        "note": "UniFace 模型。",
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
        "note": "扩散模型使用 InstantID 或 IP-Adapter，首次运行时从 Hugging Face 下载权重。",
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
        return "按需下载，约 6.6 GB 另加适配器"
    return f"~{_format_size(meta['size_mb'])}"

PREFETCH_MODELS = [
    model.strip()
    for model in os.environ.get("PREFETCH_MODELS", DEFAULT_MODEL).split(",")
    if model.strip() in MODEL_META
] or [DEFAULT_MODEL]

DEFAULT_SELECTOR_MODE = "one"
SELECTOR_MODES = ["one", "reference", "many"]
MASK_TYPES: Dict[str, list] = {
    "box": ["box"],
    "box + occlusion": ["box", "occlusion"],
    "box + region": ["box", "region"],
    "box + occlusion + region": ["box", "occlusion", "region"],
}
MOUTH_MODES: Dict[str, Dict[str, Any]] = {
    "full": {
        "label": "整张脸",
        "regions": None,
    },
    "keep": {
        "label": "保留目标嘴部",
        "regions": ["skin", "left-eyebrow", "right-eyebrow", "left-eye", "right-eye", "glasses", "nose"],
    },
    "only": {
        "label": "仅替换嘴部",
        "regions": ["mouth", "upper-lip", "lower-lip"],
    },
}
MOUTH_MODE_CHOICES = [(mode["label"], key) for key, mode in MOUTH_MODES.items()]
DEFAULT_MOUTH_MODE = "full"
VIDEO_FPS_CHOICES = [("跟随原片", "auto"), *[(str(n), str(n)) for n in (60, 30, 25, 24, 15, 10, 5)]]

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
            if "CUDAExecutionProvider" in onnxruntime.get_available_providers() and hasattr(onnxruntime, "preload_dlls"):
                onnxruntime.preload_dlls(cuda=True, cudnn=True)
        except Exception:  # noqa: BLE001
            pass
        available = set(onnxruntime.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        _safe_print(f"[gpu] 无法检测 ONNX Runtime: {exc}")
        available = set()

    has_nvidia_device = (
        shutil.which("nvidia-smi") is not None
        or Path("/dev/nvidia0").exists()
        or Path("/proc/driver/nvidia").exists()
    )
    use_trt = os.environ.get("FACEFUSION_USE_TRT", "0").strip().lower() in ("1", "true", "yes")

    _safe_print(f"[gpu] 运行后端: {sorted(available)} | NVIDIA 设备: {has_nvidia_device}")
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
JOB_TIMEOUT_SECONDS = int(os.environ.get("JOB_TIMEOUT_SECONDS", "21600"))
PREFETCH_TIMEOUT_SECONDS = int(os.environ.get("PREFETCH_TIMEOUT_SECONDS", "1200"))
MAX_VIDEO_SECONDS = min(MAX_SECONDS, float(os.environ.get("MAX_VIDEO_SECONDS", MAX_SECONDS)))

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
    ("download", "下载模型"), ("extract", "提取视频帧"), ("analys", "分析素材"),
    ("process", "处理画面"), ("merg", "合成片段"), ("creat", "生成视频"),
    ("restor", "还原细节"), ("enhanc", "增强画面"), ("validat", "校验文件"),
]


_PREFETCH_LOG_LOCK = threading.Lock()
_PREFETCH_LOG_LINES: Deque[str] = collections.deque(maxlen=80)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h} 小时 {m} 分 {s} 秒"
    if m:
        return f"{m} 分 {s} 秒"
    return f"{s} 秒"


def _format_size(size_mb: float) -> str:
    if size_mb >= 1000:
        return f"{size_mb / 1000:.2f} GB"
    return f"{size_mb:.0f} MB"


def _detect_stage(text: str, current_stage: str = "运行中") -> str:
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


def _is_progress_update(line: str) -> bool:
    return bool(TQDM_PROGRESS_RE.search(line) or "剩余:" in line)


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
        formatted = f"[{stage}] {prefix_text}{pct}% (剩余: {rem}%) | {detail}"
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
_SETUP_MESSAGE = "首次使用时会准备 FaceFusion。"
_PREFETCH_DONE = threading.Event()
_PREFETCH_MESSAGE = "尚未下载模型。"
_PREFETCH_STARTED = False


def _download_file(url: str, destination: Path, timeout: int = 180, label: str = "文件") -> None:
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
                        f"[setup] {label} 正在下载: {pct}% (剩余: {rem_pct}%) | "
                        f"{downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB | "
                        f"{speed_mb:.2f} MB/s | ETA: {_format_duration(eta)}"
                    )
                    last_log_pct = pct
                    last_log_time = now
            elif now - last_log_time >= 2.0:
                _safe_print(
                    f"[setup] {label} 正在下载: {downloaded / (1024 * 1024):.1f} MB | {speed_mb:.2f} MB/s"
                )
                last_log_time = now

    _safe_print(
        f"[setup] {label} 下载完成: 100% ({downloaded / (1024 * 1024):.2f} MB, {_format_duration(time.time() - started)})"
    )


def _extract_archive(archive: Path, extract_dir: Path, label: str = "压缩包") -> None:
    """Extract a tar.gz archive member-by-member with progress % and remaining %."""
    started = time.time()
    last_log_pct = -10
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        total = max(1, len(members))
        _safe_print(f"[setup] {label} 正在解压，共 {len(members)} 项")
        for idx, member in enumerate(members, start=1):
            try:
                tar.extract(member, extract_dir, filter="data")
            except TypeError:  # Python < 3.12
                tar.extract(member, extract_dir)
            pct = int((idx * 100) / total)
            if pct - last_log_pct >= 10 or idx == total:
                rem = 100 - pct
                _safe_print(f"[setup] {label} 解压进度： {pct}% (剩余: {rem}%) | {idx}/{len(members)} 项")
                last_log_pct = pct
    _safe_print(f"[setup] {label} 解压完成 ({_format_duration(time.time() - started)})")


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
                _safe_print(f"[setup] FaceFusion {FACEFUSION_VERSION} ({FACEFUSION_COMMIT[:7]}) 正在准备...")
                temp_dir = Path(tempfile.mkdtemp(prefix="src-", dir=str(RUNTIME_ROOT)))
                try:
                    archive = temp_dir / "facefusion.tar.gz"
                    _download_file(FACEFUSION_TARBALL_URL, archive, label=f"FaceFusion {FACEFUSION_VERSION}")
                    extract_dir = temp_dir / "extract"
                    extract_dir.mkdir()
                    _extract_archive(archive, extract_dir, label=f"FaceFusion {FACEFUSION_VERSION}")
                    roots = [path for path in extract_dir.iterdir() if path.is_dir()]
                    if not roots:
                        raise RuntimeError("FaceFusion 压缩包为空。")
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
            _SETUP_MESSAGE = f"FaceFusion {FACEFUSION_VERSION} 已就绪。"
            _safe_print(f"[setup] {_SETUP_MESSAGE}")
            return FACEFUSION_DIR
        except Exception as exc:  # noqa: BLE001
            _SETUP_READY = False
            _SETUP_MESSAGE = f"FaceFusion 准备失败: {type(exc).__name__}: {exc}"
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
    reference_path: Optional[Path] = None,
) -> Tuple[int, str]:
    """Run a FaceFusion command with unbuffered live streaming (supports `\\r` tqdm lines).

    `on_event(percent_or_none, stage, formatted_line, is_progress)` is called for every
    new output line in real time.
    """
    env = os.environ.copy()
    env.pop("FF_ZH_REFERENCE_VIDEO", None)
    if reference_path:
        env["FF_ZH_REFERENCE_VIDEO"] = str(reference_path)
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
    current_stage = "正在启动"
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
                _safe_print(f"{log_prefix} [timeout] {timeout}s 已超时，进程正在停止...")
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


def model_info_markdown(model: str) -> str:
    info = MODEL_META[model]
    cached = "本地已有" if is_model_cached(model) else "首次使用时下载"
    return f"{info['note']}　{_format_model_size(model)} · {cached}"


def build_model_table() -> str:
    titles = {"Unknown": "未注明", "Non-Commercial": "仅限非商业用途"}
    rows = ["| 模型 | 作者 | 预计下载量 | 许可 | 说明 |", "|---|---|---|---|---|"]
    for model, meta in MODEL_META.items():
        license_name = titles.get(meta["license"], meta["license"])
        rows.append(f"| {model} | {meta['vendor']} | {_format_model_size(model)} | {license_name} | {meta['note']} |")
    return "\n".join(rows)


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
                _record_prefetch_log(f"[prefetch] {model} 已缓存")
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
                _record_prefetch_log(f"[prefetch] {model} 正在下载... (第 {attempt} 次尝试，共 2 次)")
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
                _record_prefetch_log(f"[prefetch] {model} 尝试失败（退出码 {rc}): {last_log}")
                if attempt == 1:
                    time.sleep(3)

            if not is_model_cached(model):
                raise RuntimeError(f"{model} 下载失败（退出码 {rc}): {last_log}")
            _record_prefetch_log(f"[prefetch] {model} 已就绪")

        _PREFETCH_MESSAGE = "模型已就绪。"
        _record_prefetch_log(f"[prefetch] {_PREFETCH_MESSAGE}")
    except Exception as exc:  # noqa: BLE001
        _PREFETCH_MESSAGE = f"预加载失败: {exc}"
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
            "--output-audio-volume", "0",
        ]
        # The segmenter already set the exact rational frame rate.
    return cmd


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
            choices=[("全部模型" if m == "many" else m, m) for m in FACE_DETECTOR_MODELS],
            value=DEFAULT_FACE_DETECTOR_MODEL,
            label="人脸检测模型",
            info="默认模型速度较快，选择全部模型会增加耗时。",
        )
        detector_size = gr.Dropdown(
            choices=FACE_DETECTOR_SIZES[DEFAULT_FACE_DETECTOR_MODEL],
            value=DEFAULT_FACE_DETECTOR_SIZE,
            label="检测分辨率",
            info="仅用于人脸检测，不改变成片尺寸。",
        )
        detector_score = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_DETECTOR_SCORE,
            step=0.05,
            label="人脸检测阈值",
            info="降低阈值可以减少漏检，也可能增加误检。",
        )
    with gr.Row():
        detector_angles = gr.Dropdown(
            choices=DETECTOR_ANGLE_VALUES,
            value=list(DEFAULT_FACE_DETECTOR_ANGLES),
            multiselect=True,
            label="检测角度",
            info="正脸选 0°。角度越多，检测耗时越长。",
        )
        tracker_score = gr.Slider(
            0.0,
            0.5,
            value=DEFAULT_FACE_TRACKER_SCORE,
            step=0.05,
            label="人脸跟踪阈值",
            info="用于找回相邻帧中短暂丢失的人脸，设为 0 关闭。",
        )
        reference_distance = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_REFERENCE_FACE_DISTANCE,
            step=0.05,
            label="参考脸距离",
            info="仅在参考脸模式下有效。数值越小，匹配越严格。",
        )
    with gr.Row():
        landmarker_model = gr.Dropdown(
            choices=[("全部模型" if m == "many" else m, m) for m in FACE_LANDMARKER_MODELS],
            value=DEFAULT_FACE_LANDMARKER_MODEL,
            label="人脸关键点模型",
            info="用于定位眼睛、鼻子和嘴部等特征。",
        )
        enhancer_model = gr.Dropdown(
            choices=[("关闭", DISABLED_MODEL)]
            + [(model, model) for model in FACE_ENHANCER_MODELS],
            value=DEFAULT_FACE_ENHANCER_MODEL,
            label="人脸增强模型",
            info="开启后对处理区域进行细节修复。",
        )
        expression_model = gr.Dropdown(
            choices=[("关闭", DISABLED_MODEL)]
            + [(model, model) for model in EXPRESSION_RESTORER_MODELS],
            value=DEFAULT_EXPRESSION_RESTORER_MODEL,
            label="表情还原模型",
            info="开启后尝试保留目标人物的表情。",
        )
    with gr.Row():
        temporal_consistency = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_SWAPPER_TEMPORAL_CONSISTENCY,
            step=0.05,
            label="帧间稳定强度",
            info="减轻视频中的轮廓抖动，设为 0 关闭。",
        )
        identity_lock = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_SWAPPER_IDENTITY_LOCK,
            step=0.05,
            label="身份锁定强度",
            info="减少同一片段内的身份漂移，设为 0 关闭。",
        )
    with gr.Row():
        texture_strength = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_ENHANCER_TEXTURE_STRENGTH,
            step=0.05,
            label="纹理保留强度",
            info="启用人脸增强时，保留皮肤的原始纹理。",
        )
        color_match = gr.Slider(
            0.0,
            1.0,
            value=DEFAULT_FACE_ENHANCER_COLOR_MATCH,
            step=0.05,
            label="色彩匹配强度",
            info="启用人脸增强时，让亮度和颜色更接近原片。",
        )
        mask_feather = gr.Slider(
            0,
            100,
            value=DEFAULT_FACE_ENHANCER_MASK_FEATHER,
            step=5,
            label="蒙版羽化宽度",
            info="启用人脸增强时，柔化边缘。设为 0 保留硬边。",
        )
    return {
        "detector_model": detector_model,
        "detector_size": detector_size,
        "detector_score": detector_score,
        "detector_angles": detector_angles,
        "tracker_score": tracker_score,
        "reference_face_distance": reference_distance,
        "landmarker_model": landmarker_model,
        "face_enhancer_model": enhancer_model,
        "expression_restorer_model": expression_model,
        "face_swapper_temporal_consistency": temporal_consistency,
        "face_swapper_identity_lock": identity_lock,
        "face_enhancer_texture_strength": texture_strength,
        "face_enhancer_color_match": color_match,
        "face_enhancer_mask_feather": mask_feather,
    }


def _effective_nsfw(value: Any) -> bool:
    if not ALLOW_NSFW_TOGGLE:
        return True
    return bool(value)


# A browser session can only pause its own active video.
_PAUSES: dict[str, threading.Event] = {}
_PAUSE_LOCK = threading.Lock()


def request_pause(request: gr.Request) -> str:
    with _PAUSE_LOCK:
        flag = _PAUSES.get(request.session_hash)
        if flag is None:
            return "当前页面没有正在处理的视频任务。"
        flag.set()
    return "已请求暂停。正在处理的片段会先完成并保存，合并阶段会继续到结束。"


def _failure(code: int, log: str) -> str:
    message = log.lower()
    if code == 124:
        return f"单段运行超过 {JOB_TIMEOUT_SECONDS} 秒。可提高 JOB_TIMEOUT_SECONDS 后重启续跑。"
    if code == 3:
        return "内容检查未通过，任务已停止。"
    if "no space left" in message:
        return "磁盘空间不足，腾出空间后重新提交可续跑。"
    if any(word in message for word in ("out of memory", "cudnn_status_alloc_failed", "bad_alloc")):
        return "内存或显存不足，请减少并发线程，或降低处理分辨率。"
    if any(word in message for word in ("download", "connection", "http error")):
        return "模型下载未完成，请检查网络和磁盘空间，然后重试。"
    if "face" in message and ("not detected" in message or "no face" in message):
        return "未检测到可用的人脸，请检查素材和检测设置。"
    return f"处理失败，退出码 {code}。可在启动程序的终端查看原始诊断信息。"


def _render(kind, source, target, output, work, options, enabled, notify, index=1, total=1):
    command = _build_job_command(kind, source, target, output, options, work / "temp",
                                 work / "jobs", enabled)
    prefix = f"第 {index}/{total} 段 · " if kind == "video" else ""
    reference = None
    if kind == "video" and options["selector_mode"] == "reference":
        reference = target.with_name("000000.mp4")
    previous = None

    def update(pct, stage, _line, _is_progress):
        nonlocal previous
        if pct is not None and (stage, pct) != previous:
            previous = (stage, pct)
            notify(f"{prefix}{stage} · {pct}%", stage)

    rc, log = run_facefusion(command, JOB_TIMEOUT_SECONDS, on_event=update,
                             log_prefix=f"[{kind} {index}/{total}]", reference_path=reference)
    if rc or not output.is_file() or output.stat().st_size == 0:
        raise FriendlyError(prefix + _failure(rc, clean_log(log)))


def _process(kind, source, target, options, enabled, seconds, notify, stop):
    if not source or not target:
        raise FriendlyError("请先选择源人脸照片和目标素材。")
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_file() or not target.is_file():
        raise FriendlyError("找不到上传的素材，请重新选择文件。")
    if source.suffix.lower() not in SOURCE_IMAGE_EXTENSIONS:
        raise FriendlyError("源照片格式不支持，请选择 JPG、PNG、WebP、BMP 或 TIFF 图片。")
    extensions = TARGET_VIDEO_EXTENSIONS if kind == "video" else TARGET_IMAGE_EXTENSIONS
    if target.suffix.lower() not in extensions:
        raise FriendlyError("目标文件格式不支持，可用格式为 " + "、".join(sorted(extensions)))
    for binary in ("ffmpeg", "ffprobe", "curl"):
        if not shutil.which(binary):
            raise FriendlyError(f"缺少 {binary}，请按安装说明补齐系统组件。")
    model = options["model"]
    if model not in MODEL_META or options["mask_mode"] not in MASK_TYPES or options["mouth_mode"] not in MOUTH_MODES:
        raise FriendlyError("模型或蒙版参数无效，请重新选择。")
    if options["pixel_boost"] not in MODEL_BOOSTS[model]:
        options["pixel_boost"] = MODEL_DEFAULT_BOOST[model]
    options = _normalize_pipeline_options(options)
    if kind == "video":
        check_duration(probe(target).seconds, MAX_VIDEO_SECONDS)
    notify("正在准备处理环境，首次使用需要联网下载运行文件…")
    try:
        ensure_facefusion()
    except RuntimeError as error:
        raise FriendlyError("运行环境准备失败，请检查 GitHub 连接、磁盘空间和终端日志。") from error
    if _PREFETCH_STARTED and not _PREFETCH_DONE.is_set():
        notify("正在等待模型预加载…")
        _PREFETCH_DONE.wait()
    if not is_model_cached(model):
        notify(f"首次处理时将下载 {model} 和所需的共享模型。")
    if kind == "image":
        with tempfile.TemporaryDirectory(dir=WORK_ROOT) as tmp:
            work = Path(tmp)
            output = work / "result.png"
            _render("image", source, target, output, work, options, enabled, notify)
            saved = OUTPUT_DIR / f"image-{uuid.uuid4().hex}.png"
            shutil.move(output, saved)
            return saved
    if seconds not in (60, 120, 300, 600):
        raise FriendlyError("请从列表中选择分段长度。")

    def render(clip, output, work, index, total):
        _render("video", source, clip, output, work, options, enabled, notify, index, total)

    settings = {
        "pipeline": options, "content_filter": enabled, "runtime": FACEFUSION_COMMIT,
        "strategy": WORKFLOW_STRATEGY, "diffusion_model": _diffusion_model_ref(),
        "diffusion_kind": os.environ.get("FACEFUSION_DIFFUSION_KIND", ""),
    }
    return process_video(
        source=source, video=target, jobs=JOBS_DIR, outputs=OUTPUT_DIR, settings=settings,
        seconds=seconds, output_fps=options.get("video_fps"), limit=MAX_VIDEO_SECONDS,
        emit=notify, stop=stop.is_set, render=render,
    )


def _run_job_stream(kind: str, source, target, options: dict, enabled: bool, seconds: int,
                    session: str) -> Generator[tuple[Optional[str], str, str], None, None]:
    messages = queue.SimpleQueue()
    log = _LogBuffer(maxlen=30)
    pause = threading.Event()

    def notify(line, stage=""):
        messages.put(("progress", line, stage))

    def worker():
        started = time.monotonic()
        try:
            with RUN_LOCK:
                if kind == "video":
                    with _PAUSE_LOCK:
                        _PAUSES[session] = pause
                try:
                    output = _process(kind, source, target, options, enabled, seconds, notify, pause)
                finally:
                    if kind == "video":
                        with _PAUSE_LOCK:
                            _PAUSES.pop(session, None)
            elapsed = _format_duration(time.monotonic() - started)
            _safe_print(f"[任务完成] {output}")
            messages.put(("success", f"已完成 · 本次用时 {elapsed}", str(output)))
        except Paused as error:
            messages.put(("paused", str(error), None))
        except (VideoError, FriendlyError) as error:
            messages.put(("error", str(error), None))
        except Exception as error:
            traceback.print_exc()
            detail = ("磁盘空间不足，请清理磁盘后重试。" if isinstance(error, OSError) and error.errno == 28
                      else "处理遇到异常，请查看终端日志。已保存的断点可以继续使用。")
            messages.put(("error", detail, None))

    yield None, "正在排队…", ""
    threading.Thread(target=worker, name="facefusion-job", daemon=True).start()
    while True:
        event, line, value = messages.get()
        if event == "progress":
            log.append(line, is_progress=bool(value), stage=value)
            if messages.empty():
                yield None, line, log.text()
        else:
            line = ("任务停止 · " if event == "error" else "") + line
            log.append(line)
            if value:
                log.append(f"已保存到 {value}")
            yield value, line, log.text()
            return


def _handler(kind: str, fields: list[str]):
    def submit(request: gr.Request, source, target, enabled, *values):
        options = dict(zip(fields, values, strict=True))
        seconds = int(options.pop("segment_seconds", 300))
        if kind == "video":
            fps = options.pop("fps")
            options["video_fps"] = None if fps == "auto" else int(fps)
        yield from _run_job_stream(kind, source, target, options, _effective_nsfw(enabled),
                                   seconds, request.session_hash)

    return gpu_decorator(duration=300 if kind == "video" else 120)(submit)


USAGE_RULES = """
请仅使用本人拥有或当事人明确授权的素材。禁止处理涉及未成年人的图像或视频，
禁止未经同意的私密内容、冒充他人、欺骗或伤害他人。请遵守当地法律和各模型的许可条款。

本地会保存上传缓存、未完成任务的分段和输出文件。合并成功后会删除本次任务的中间视频，
保留成片与校验记录。文件位置和清理方法见项目说明。
"""

# Gradio 5.50.0 has no Blocks locale option. Use the same changeLocale
# export as its own settings dialog. The bundle name is pinned and tested.
CHINESE_JS = """
async () => {
    document.documentElement.lang = "zh-CN";
    const module = new URL("./assets/init-CYI6iZYC.js", document.baseURI);
    const {e: changeLocale} = await import(module.href);
    changeLocale("zh-CN");
}
"""
CSS = """
.gradio-container {box-sizing:border-box !important; width:100% !important; min-width:0 !important; max-width:min(1300px, 100vw) !important; margin: 0 auto; padding: 12px 24px 22px !important;}
.gradio-container, .gradio-container * {font-family: "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;}
.gradio-container footer {display:none !important}
#banner {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;
         padding:4px 0 15px; border-bottom:1px solid var(--border-color-primary)}
#banner h1 {font-size:26px; font-weight:750; line-height:1.45; letter-spacing:-.02em; margin:0}
#banner h1 span {color:#087e75}
#banner small {font-size:13px; color:var(--body-text-color-subdued); line-height:1.8}
#device {border:1px solid #087e755e; border-radius:30px; background:#14b8a611;
         color:var(--body-text-color); padding:6px 14px; font-size:13px}
#device:before {content:""; display:inline-block; background:#087e75; width:8px; height:8px;
                border-radius:50%; margin-right:8px}
.run {min-height:46px !important; font-weight:650 !important}
.hint {line-height:1.65; color:var(--body-text-color-subdued); font-size:13px}
@media(max-width:650px){.gradio-container .block, .gradio-container .form, .gradio-container .column {min-width:0!important; max-width:100%} .gradio-container{padding:10px 12px 24px !important} #banner h1{font-size:22px}}
"""


def _input_image(label):
    return gr.Image(label=label, type="filepath", sources=["upload"], format="png",
                    height=205, min_width=195, show_label=True, show_share_button=False)


def _tab(kind: str):
    video = kind == "video"
    fields = {}
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=270):
            gr.Markdown("### 1　选择素材")
            with gr.Row():
                source = _input_image("源人脸照片")
                if video:
                    target = gr.File(label="目标视频", type="filepath", file_count="single", min_width=195,
                                     file_types=sorted(TARGET_VIDEO_EXTENSIONS), height=205)
                else:
                    target = _input_image("目标图片")
            gr.Markdown("### 2　设置输出")
            with gr.Row():
                fields["model"] = gr.Dropdown(min_width=140, choices=MODEL_ORDER, value=DEFAULT_MODEL, label="换脸模型")
                fields["pixel_boost"] = gr.Dropdown(min_width=140, choices=MODEL_BOOSTS[DEFAULT_MODEL],
                    value=MODEL_DEFAULT_BOOST[DEFAULT_MODEL], label="人脸处理分辨率")
            info = gr.Markdown(model_info_markdown(DEFAULT_MODEL), elem_classes=["hint"])
            fields["model"].change(on_model_change, fields["model"], [fields["pixel_boost"], info],
                                   queue=False, show_progress="hidden", api_name=False)
            if video:
                with gr.Row():
                    fields["segment_seconds"] = gr.Dropdown(
                        choices=[(f"{n} 分钟", n * 60) for n in (1, 2, 5, 10)],
                        value=300, label="每段长度", min_width=125)
                    fields["fps"] = gr.Dropdown(choices=VIDEO_FPS_CHOICES, value="auto",
                                                label="输出帧率", min_width=125)
                    fields["video_quality"] = gr.Slider(0, 100, value=80, step=1,
                                                         label="视频质量", min_width=140)
            else:
                with gr.Row():
                    fields["image_quality"] = gr.Slider(0, 100, value=90, step=1, label="图片质量")
                    fields["image_scale"] = gr.Slider(.25, 2, value=1, step=.25, label="图片缩放倍数")
            with gr.Accordion("人脸选择与局部蒙版", open=False):
                fields["selector_mode"] = gr.Radio(
                    [("最大人脸", "one"), ("匹配参考脸", "reference"), ("全部人脸", "many")],
                    value=DEFAULT_SELECTOR_MODE, label="处理对象",
                    info="参考模式固定使用全片首帧的人脸。" if video else "参考模式匹配与选中人脸相似的对象。")
                fields["mask_mode"] = gr.Dropdown(
                    choices=list(zip(["矩形", "矩形与遮挡", "矩形与面部区域", "矩形、遮挡与面部区域"], MASK_TYPES)),
                    value="box", label="蒙版类型", info="遮挡蒙版可减少手和头发遮住面部时的穿帮。")
                fields["mouth_mode"] = gr.Radio(MOUTH_MODE_CHOICES, value=DEFAULT_MOUTH_MODE,
                                                 label="嘴部处理方式")
            with gr.Accordion("高级设置 · 检测、跟踪与人脸增强", open=False):
                fields.update(build_pipeline_controls())
                fields["detector_model"].change(on_detector_model_change, fields["detector_model"],
                    fields["detector_size"], queue=False, show_progress="hidden", api_name=False)
            enabled = gr.Checkbox(value=True, interactive=ALLOW_NSFW_TOGGLE, label="启用敏感内容过滤（推荐）",
                                  info="请仅处理获得明确授权的成年人素材。" if ALLOW_NSFW_TOGGLE
                                  else "当前环境已强制开启内容过滤。")
        with gr.Column(scale=2, min_width=270):
            gr.Markdown("### 3　处理与导出")
            if video:
                limit = "2 小时" if MAX_VIDEO_SECONDS == 7200 else _format_duration(MAX_VIDEO_SECONDS)
                gr.Markdown(f"最长 **{limit}**，自动分段并合并为 MP4。"
                            "中断后重新选择相同文件并保持参数一致，即可从已保存的片段继续。")
            else:
                gr.Markdown("输出为 PNG 图片。首次使用新模型时需要联网下载权重。")
            with gr.Row():
                start = gr.Button("开始处理 / 续跑" if video else "开始处理图片",
                                  variant="primary", elem_classes=["run"], scale=2, min_width=155)
                if video:
                    pause = gr.Button("暂停任务", scale=1, min_width=100)
            status = gr.Textbox(label="任务状态", value="等待提交", interactive=False, lines=1, max_lines=3)
            if video:
                pause.click(request_pause, inputs=None, outputs=status, queue=False,
                            show_progress="hidden", api_name=False)
                output = gr.Video(label="成片预览与下载", interactive=False, height=250,
                                  show_share_button=False, show_download_button=True)
            else:
                output = gr.Image(label="图片预览与下载", type="filepath", interactive=False,
                                  height=300, show_share_button=False)
            log = gr.Textbox(label="运行记录", interactive=False, lines=7, max_lines=10,
                              placeholder="处理时会在这里显示进度。", autoscroll=True)
        start.click(_handler(kind, list(fields)), inputs=[source, target, enabled, *fields.values()],
                    outputs=[output, status, log], concurrency_id="renderer", concurrency_limit=1,
                    show_progress="hidden", api_name=False)


def build_demo() -> gr.Blocks:
    import html
    device = html.escape(GPU_NAME or ("NVIDIA · CUDA" if IS_GPU else "CPU"))
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="slate", neutral_hue="slate",
                           font=["Noto Sans CJK SC", "sans-serif"], font_mono=["monospace"]).set(
        button_primary_background_fill="#087e75", button_primary_background_fill_hover="#05665f",
        block_label_text_color="#0f766e", block_label_background_fill="#e2f5f0",
        body_text_color_subdued="#52657a", color_accent="#087e75",
        body_background_fill="#f4f7fa", block_background_fill="#ffffff",
        body_background_fill_dark="#0f172a", block_background_fill_dark="#1e293b",
    )
    with gr.Blocks(title="FaceFusion 中文工作台", theme=theme,
                   js=CHINESE_JS, css=CSS, analytics_enabled=False) as demo:
        gr.HTML(f"""<header id="banner"><div><h1><span>FaceFusion</span> 中文工作台</h1>
        <small>本地处理　·　自动保存断点　·　保留原片音轨</small></div>
        <div id="device">{device}　/　{EXECUTION_THREAD_COUNT} 线程</div></header>""")
        with gr.Tabs():
            with gr.Tab("视频处理"):
                _tab("video")
            with gr.Tab("图片处理"):
                _tab("image")
            with gr.Tab("模型与使用说明"):
                gr.Markdown(USAGE_RULES)
                gr.Markdown("### 模型列表")
                gr.Markdown(build_model_table())
                gr.Markdown("首次使用时按需下载模型。模型名称、作者和许可专名保留原文，请在使用前确认授权范围。")
    return demo


def main():
    parser = argparse.ArgumentParser(description="启动 FaceFusion 中文工作台")
    parser.add_argument("--prefetch", action="store_true", help="启动时在后台预加载默认模型")
    args = parser.parse_args()
    os.umask(0o077)
    DATA_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.prefetch:
        start_prefetch()
    demo = build_demo()
    demo.queue(max_size=8).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")), share=False, show_api=False,
        allowed_paths=[str(OUTPUT_DIR)], blocked_paths=[str(JOBS_DIR), str(RUNTIME_ROOT), str(WORK_ROOT)],
        enable_monitoring=False, show_error=False, ssr_mode=False,
    )


if __name__ == "__main__":
    main()
