#!/usr/bin/env python3
#!/usr/bin/env python3
r"""Optionally pre-download the FaceFusion diffusion weights into a local folder.

By default the Space downloads these repos from the Hugging Face Hub lazily at
runtime (when the first diffusion model is used), so running this helper is NOT
required. It is only useful for offline/baked deployments.

The Space already installs torch, diffusers, transformers, accelerate, pillow and
safetensors from requirements.txt. This helper fetches the model files and
prints environment variables that can point FaceFusion at the local copies.

Layout produced under ``--output-dir``::

    sdxl-base-1.0/   SDXL base (fp16 safetensors variant + configs/tokenizers)
    instantid/       InstantID ControlNetModel + ip-adapter.bin
    ip-adapter/      IP-Adapter SDXL + CLIP image encoder
    pulid/           optional PuLID v1.1 checkpoint

Example (PowerShell)::

    python download_diffusion_models.py --output-dir D:\models\facefusion-diffusion

Then set the printed variables in Space -> Settings -> Variables (or in your
local environment) and restart the Space.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List


REPOSITORIES: Dict[str, tuple[str, List[str]]] = {
    "sdxl-base-1.0": (
        "stabilityai/stable-diffusion-xl-base-1.0",
        [
            "model_index.json",
            "scheduler/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.fp16.safetensors",
            "tokenizer/*",
            "tokenizer_2/*",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    ),
    "instantid": (
        "InstantX/InstantID",
        [
            "ControlNetModel/config.json",
            "ControlNetModel/diffusion_pytorch_model.safetensors",
            "ip-adapter.bin",
        ],
    ),
    "ip-adapter": (
        "h94/IP-Adapter",
        [
            "sdxl_models/ip-adapter_sdxl.safetensors",
            "sdxl_models/image_encoder/config.json",
            "sdxl_models/image_encoder/model.safetensors",
        ],
    ),
    "pulid": (
        "guozinan/PuLID",
        [
            "pulid_v1.1.safetensors",
        ],
    ),
}


def default_output_dir() -> Path:
    configured = os.environ.get("FACEFUSION_DIFFUSION_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser()
    data_root = Path("/data")
    if data_root.is_dir() and os.access(str(data_root), os.W_OK):
        return data_root / "facefusion-diffusion"
    return Path(__file__).resolve().parent / "models" / "diffusion"


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def download_repository(repo_id: str, target_dir: Path, allow_patterns: List[str]) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - only on incomplete environments
        raise SystemExit("huggingface_hub is missing; install requirements.txt first") from exc

    print(f"[diffusion] downloading {repo_id} -> {target_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        max_workers=4,
    )
    total_bytes = sum(path.stat().st_size for path in target_dir.rglob("*") if path.is_file())
    print(f"[diffusion] {repo_id}: {human_size(total_bytes)} on disk", flush=True)
    return total_bytes


def print_environment(root: Path, include_pulid: bool) -> None:
    model_path = root / "sdxl-base-1.0"
    controlnet_path = root / "instantid" / "ControlNetModel"
    instantid_adapter = root / "instantid" / "ip-adapter.bin"
    ip_adapter_dir = root / "ip-adapter"
    pulid_file = root / "pulid" / "pulid_v1.1.safetensors"
    print("\nEnvironment variables (Space -> Settings -> Variables):", flush=True)
    print(f"FACEFUSION_DIFFUSION_MODEL_PATH={model_path}", flush=True)
    print("FACEFUSION_DIFFUSION_KIND=instantid", flush=True)
    print(f"FACEFUSION_DIFFUSION_CONTROLNET_PATH={controlnet_path}", flush=True)
    print(f"FACEFUSION_DIFFUSION_IP_ADAPTER_PATH={instantid_adapter}", flush=True)
    print("\nPowerShell:", flush=True)
    print(f'$env:FACEFUSION_DIFFUSION_MODEL_PATH="{model_path}"', flush=True)
    print('$env:FACEFUSION_DIFFUSION_KIND="instantid"', flush=True)
    print(f'$env:FACEFUSION_DIFFUSION_CONTROLNET_PATH="{controlnet_path}"', flush=True)
    print(f'$env:FACEFUSION_DIFFUSION_IP_ADAPTER_PATH="{instantid_adapter}"', flush=True)
    print("\nbash:", flush=True)
    print(f'export FACEFUSION_DIFFUSION_MODEL_PATH="{model_path}"', flush=True)
    print('export FACEFUSION_DIFFUSION_KIND="instantid"', flush=True)
    print(f'export FACEFUSION_DIFFUSION_CONTROLNET_PATH="{controlnet_path}"', flush=True)
    print(f'export FACEFUSION_DIFFUSION_IP_ADAPTER_PATH="{instantid_adapter}"', flush=True)
    print("\nAlternative IP-Adapter mode (standard SDXL IP-Adapter, no ControlNet):", flush=True)
    print('FACEFUSION_DIFFUSION_KIND=ip_adapter', flush=True)
    print(f"FACEFUSION_DIFFUSION_IP_ADAPTER_PATH={ip_adapter_dir}", flush=True)
    if include_pulid:
        print("\nPuLID weights (optional, experimental; not required for InstantID/IP-Adapter):", flush=True)
        print(f"FACEFUSION_DIFFUSION_KIND=pulid (experimental)", flush=True)
        print(f"FACEFUSION_DIFFUSION_IP_ADAPTER_PATH={pulid_file}", flush=True)
    print("\nRestart the Space after saving the variables. The first diffusion job loads the pipeline lazily,", flush=True)
    print("so expect a longer startup for that job; keep diffusion for images or short clips.", flush=True)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir(), help="where to store the diffusion weights")
    parser.add_argument("--skip-pulid", action="store_true", help="do not download the optional PuLID checkpoint")
    parser.add_argument("--only", action="append", choices=sorted(REPOSITORIES), help="download only the selected repository (repeatable)")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    include_pulid = not args.skip_pulid
    selected = list(REPOSITORIES) if not args.only else list(dict.fromkeys(args.only))
    if not include_pulid and "pulid" in selected and not args.only:
        selected.remove("pulid")

    total_bytes = 0
    try:
        for name in selected:
            if name == "pulid" and not include_pulid:
                print("[diffusion] skipping PuLID (--skip-pulid)", flush=True)
                continue
            repo_id, allow_patterns = REPOSITORIES[name]
            total_bytes += download_repository(repo_id, root / name, allow_patterns)
    except Exception as exc:  # noqa: BLE001 - CLI entry point
        print(f"ERROR: diffusion download failed: {exc}", file=sys.stderr)
        return 1

    print(f"\n[diffusion] done: {human_size(total_bytes)} downloaded into {root}", flush=True)
    print_environment(root, include_pulid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
