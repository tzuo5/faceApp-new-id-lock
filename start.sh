#!/usr/bin/env bash
# Ubuntu Desktop, Python 3.12. Keep CPU and NVIDIA wheels in different venvs.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
mode=${1:-auto}
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$mode" == auto ]]; then
    mode=cpu
    if command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
        mode=cuda
    fi
fi
case "$mode" in
    cpu) requirements=requirements-cpu.txt ;;
    cuda) requirements=requirements.txt ;;
    diffusion) requirements=requirements-diffusion.txt ;;
    *) echo '用法：bash start.sh [auto|cpu|cuda|diffusion] [--check|--prefetch]' >&2; exit 2 ;;
esac
for program in ffmpeg ffprobe curl; do
    if ! command -v "$program" >/dev/null; then
        echo "缺少 $program。请先安装 ffmpeg、curl、libglib2.0-0 和 libgomp1。" >&2
        exit 1
    fi
done
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep ' libx264 ' >/dev/null; then
    echo "FFmpeg 缺少 libx264 编码器。" >&2
    exit 1
fi
envdir=".venv-$mode"
python="$envdir/bin/python"
if [[ ! -x "$python" ]]; then
    if command -v python3.12 >/dev/null; then
        python3.12 -m venv "$envdir"
    elif command -v uv >/dev/null; then
        uv venv --python 3.12 --seed "$envdir"
    else
        echo '需要 Python 3.12 及 venv，或安装 uv 以自动准备 Python 3.12。' >&2
        exit 1
    fi
fi
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "请选择 Python 3.12 环境"'
constraints="constraints/$mode.txt"
digest=$(sha256sum requirements*.txt "$constraints" | sha256sum)
if [[ ! -f "$envdir/.installed" ]] || [[ "$(cat "$envdir/.installed")" != "$digest" ]]; then
    echo "正在安装 $mode 版依赖，首次使用需要联网。"
    "$python" -m pip install --only-binary=:all: -c "$constraints" -r "$requirements"
    "$python" -m pip check
    printf '%s\n' "$digest" > "$envdir/.installed"
fi
"$python" - "$mode" <<'PY'
import sys
from importlib.metadata import distributions
import cv2, gradio, numpy, onnx, onnxruntime, scipy
packages = {d.name.lower().replace("_", "-") for d in distributions()}
if {"onnxruntime", "onnxruntime-gpu"} <= packages:
    raise SystemExit("检测到两个 ONNX Runtime，请重新创建对应的独立虚拟环境。")
if sys.argv[1] == "diffusion":
    import torch, diffusers, transformers, accelerate, safetensors
print("依赖加载完成。可用的运行后端", onnxruntime.get_available_providers())
PY
if [[ "$mode" != cpu ]] && ! nvidia-smi -L >/dev/null 2>&1; then
    echo "未检测到可用的 NVIDIA 驱动，请检查 nvidia-smi，或使用 bash start.sh cpu。" >&2
    exit 1
fi
if [[ "$#" -gt 0 && "$1" == --check ]]; then
    "$python" -m pip check
    "$python" -m unittest discover -s tests -v
    exit
fi
exec "$python" app.py "$@"
