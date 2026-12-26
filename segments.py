"""Linux 上的可恢复视频任务。渲染回调只处理一段无声的恒帧率视频。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

CACHE_VERSION = 1
MAX_SECONDS = 7200


class VideoError(RuntimeError):
    """可直接展示给用户的错误。"""


class Paused(VideoError):
    pass


@dataclass(frozen=True)
class Media:
    seconds: float
    fps: Fraction
    frames: int
    width: int
    height: int
    audio_offset: float | None
    audio_seconds: float | None


def _number(value, fallback=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else fallback
    except (TypeError, ValueError):
        return fallback


def _command(args, *, timeout=21600, progress=None):
    # Keep raw tool diagnostics on the server. Only Chinese messages go to the UI.
    try:
        if not progress:
            return subprocess.run(
                args, capture_output=True, check=True, timeout=timeout, text=True, errors="replace"
            ).stdout
        with subprocess.Popen(args, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
            try:
                for line in proc.stdout:
                    if line.startswith("out_time_us="):
                        progress(_number(line.split("=", 1)[1]) / 1_000_000)
                if proc.wait():
                    raise VideoError("视频预处理失败，请检查磁盘空间、编码支持和输入文件。")
            finally:
                if proc.poll() is None:
                    proc.kill()
    except FileNotFoundError as exc:
        raise VideoError(f"找不到 {args[0]}，请先安装 FFmpeg。") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoError("视频工具运行超时，请检查输入文件和存储设备。") from exc
    except subprocess.CalledProcessError as exc:
        print((exc.stderr or "")[-2000:], flush=True)
        raise VideoError("视频读取或封装失败，请检查格式、文件完整性和磁盘空间。") from exc


def probe(path: Path) -> Media:
    info = json.loads(
        _command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,avg_frame_rate,r_frame_rate,duration,nb_frames,width,height,start_time:"
                "stream_disposition=attached_pic:format=duration,start_time",
                "-of",
                "json",
                str(path),
            ],
            timeout=180,
        )
    )
    streams = info.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise VideoError("文件中没有可用的视频轨道。")
    container = info.get("format", {})
    start = _number(video.get("start_time"), _number(container.get("start_time")))
    seconds = _number(video.get("duration")) or _number(container.get("duration"))
    if seconds <= 0:
        raise VideoError("无法确认视频时长，请先重新封装原片。")
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(video.get(field, "0/1")).limit_denominator(1001)
            if 1 <= rate <= 240:
                break
        except (ValueError, TypeError, ZeroDivisionError):
            pass
    else:
        raise VideoError("无法识别视频帧率，支持每秒 1 至 240 帧。")
    return Media(
        seconds,
        rate,
        int(_number(video.get("nb_frames"))),
        video["width"],
        video["height"],
        _number(audio.get("start_time"), start) - start if audio else None,
        _number(audio.get("duration")) if audio else None,
    )


def check_duration(seconds: float, limit=MAX_SECONDS):
    if not math.isfinite(seconds) or seconds <= 0:
        raise VideoError("视频时长无效。")
    if seconds > limit:
        raise VideoError(f"视频长 {seconds:.2f} 秒，超过上限 {limit:g} 秒。")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(path: Path, state: dict):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(state, out, ensure_ascii=False, sort_keys=True, indent=2)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _load(path: Path, key: str) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if (
            isinstance(state, dict)
            and state.get("key") == key
            and isinstance(state.get("done"), dict)
            and isinstance(state.get("inputs"), list)
        ):
            return state
    except (FileNotFoundError, ValueError):
        pass
    return {"key": key, "inputs": [], "done": {}}


@contextmanager
def _lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (folder / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise VideoError("同一任务已在运行，请等待它完成或暂停。") from exc
        yield


def _record(path: Path, frames: int):
    return {"sha256": file_hash(path), "size": path.stat().st_size, "frames": frames}


def _valid(path: Path, record) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("frames"), int)
        and record["frames"] > 0
        and path.is_file()
        and path.stat().st_size == record.get("size")
        and file_hash(path) == record.get("sha256")
    )


def _split(video: Path, directory: Path, media: Media, fps: Fraction, seconds: int, emit, stop):
    # All boundaries are on a single CFR frame grid. No seek-to-keyframe cuts,
    # independent audio encodes or per-segment timestamp rounding.
    frames = math.ceil(seconds * fps)
    folder = directory / "input"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    previous = -1

    def report(time):
        nonlocal previous
        if stop():
            raise Paused("已停止预处理。下次会重新分段，已完成的处理结果仍会保留。")
        value = min(99, max(0, int(100 * time / media.seconds)))
        if value != previous:
            emit(f"正在统一帧率并分段 · {value}%")
            previous = value

    _command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-progress",
            "pipe:1",
            "-i",
            str(video),
            "-map",
            "0:V:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"setpts=PTS-STARTPTS,fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-force_key_frames",
            f"expr:gte(n,n_forced*{frames})",
            "-f",
            "segment",
            "-segment_format",
            "mp4",
            "-reset_timestamps",
            "1",
            "-segment_time",
            f"{float(frames / fps):.9f}",
            "-segment_time_delta",
            f"{0.5 / float(fps):.9f}",
            str(folder / "%06d.mp4"),
        ],
        progress=report,
    )
    clips = sorted(folder.glob("*.mp4"))
    records = []
    for index, path in enumerate(clips):
        if stop():
            raise Paused("预处理已暂停。下次提交会重新检查分段。")
        part = probe(path)
        if part.frames <= 0 or (index < len(clips) - 1 and part.frames != frames):
            raise VideoError("视频分段帧数异常，未开始处理。")
        records.append(_record(path, part.frames))
    total = sum(rec["frames"] for rec in records)
    if not total or abs(float(total / fps) - media.seconds) > max(0.1, 1.5 / float(fps)):
        raise VideoError("分段总时长与原视频不符，请检查原片时间戳。")
    return records


def _verify(path, frames, fps, audio=False):
    result = probe(path)
    if result.frames != frames or abs(result.seconds - float(frames / fps)) > max(
        0.01, 0.5 / float(fps)
    ):
        raise VideoError(f"帧数或时长校验失败，预期 {frames} 帧，实际 {result.frames} 帧。")
    if audio and (not result.audio_seconds or abs(result.audio_seconds - result.seconds) > 0.1):
        raise VideoError("音轨缺失或音画时长差超过 0.1 秒，已保留断点。")
    return result


def _merge(video: Path, folder: Path, media: Media, fps: Fraction, records: list, target: Path):
    entries = folder / "concat.txt"
    entries.write_text(
        "".join(
            f"file 'done/{i:06d}.mp4'\nduration {float(r['frames'] / fps):.9f}\n"
            for i, r in enumerate(records)
        ),
        encoding="ascii",
    )
    frames = sum(rec["frames"] for rec in records)
    seconds = float(frames / fps)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        str(entries),
    ]
    if media.audio_offset is not None:
        # Decode the first original audio stream once. Preserve its offset to
        # the first video frame, pad short tracks, and trim excess audio only.
        filters = (
            f"asetpts=PTS-STARTPTS+({media.audio_offset:.9f})/TB,"
            f"aresample=async=1:first_pts=0,apad,atrim=duration={seconds:.9f}"
        )
        cmd += [
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            filters,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += ["-c:v", "copy", "-movflags", "+faststart", "-map_metadata", "-1", str(target)]
    _command(cmd)
    _verify(target, frames, fps, media.audio_offset is not None)
    return _record(target, frames)


Renderer = Callable[[Path, Path, Path, int, int], None]


def process_video(
    *,
    source: Path,
    video: Path,
    jobs: Path,
    outputs: Path,
    settings: dict,
    render: Renderer,
    seconds: int = 300,
    output_fps: int | None = None,
    limit: float = MAX_SECONDS,
    emit: Callable[[str], None] = print,
    stop: Callable[[], bool] = lambda: False,
) -> Path:
    """Render and verify each part before publishing it. No filenames are trusted from JSON."""
    media = probe(video)
    check_duration(media.seconds, limit)
    if not isinstance(seconds, int) or not 1 <= seconds <= MAX_SECONDS:
        raise VideoError("分段长度无效。")
    fps = Fraction(output_fps) if output_fps else media.fps
    if not 1 <= fps <= 240:
        raise VideoError("输出帧率无效。")
    emit("正在核对源照片、视频和处理参数…")
    identity = [CACHE_VERSION, file_hash(source), file_hash(video), settings, seconds, str(fps)]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    folder = jobs.resolve() / key
    outputs.mkdir(mode=0o700, parents=True, exist_ok=True)
    final = outputs.resolve() / f"video-{key[:24]}.mp4"
    partial = final.with_name(f".{key}.partial.mp4")
    manifest = folder / "progress.json"
    working = folder / "working"
    done = folder / "done"
    with _lock(folder):
        state = _load(manifest, key)
        shutil.rmtree(working, ignore_errors=True)
        partial.unlink(missing_ok=True)
        if _valid(final, state.get("result")):
            for directory in (done, folder / "input"):
                shutil.rmtree(directory, ignore_errors=True)
            emit("已核验之前完成的成片，无需重新处理。")
            return final
        records = state["inputs"]
        if not records or not all(
            _valid(folder / "input" / f"{i:06d}.mp4", r) for i, r in enumerate(records)
        ):
            records = _split(video, folder, media, fps, seconds, emit, stop)
            if records != state["inputs"]:
                state["done"] = {}
            state["inputs"] = records
            state.pop("result", None)
            _save(manifest, state)
        total = len(records)
        emit(f"任务 {key[:12]} · 共 {total} 段 · {float(fps):.3f} 帧/秒")
        done.mkdir(exist_ok=True)
        try:
            for i, original in enumerate(records):
                if stop():
                    raise Paused(f"已暂停，前 {i} 段已保存。再次提交相同素材及参数即可继续。")
                name = f"{i:06d}.mp4"
                output = done / name
                checkpoint = state["done"].get(name)
                if _valid(output, checkpoint) and checkpoint["frames"] == original["frames"]:
                    emit(f"第 {i + 1}/{total} 段 · 已核验，跳过")
                    continue
                emit(f"第 {i + 1}/{total} 段 · 正在处理")
                working.mkdir()
                # A child of a killed server may still be exiting. Never reuse
                # its FFmpeg/FaceFusion scratch paths on the next attempt.
                scratch = Path(tempfile.mkdtemp(dir=working))
                candidate = scratch / "result.mp4"
                render(folder / "input" / name, candidate, scratch, i + 1, total)
                _verify(candidate, original["frames"], fps)
                os.replace(candidate, output)
                state["done"][name] = _record(output, original["frames"])
                _save(manifest, state)
                shutil.rmtree(working)
                emit(f"第 {i + 1}/{total} 段 · 断点已保存")
            if stop():
                raise Paused("所有片段已保存，再次提交即可合并。")
            emit("正在合并视频、恢复原片音轨并核对时长…")
            result = _merge(video, folder, media, fps, records, partial)
            os.replace(partial, final)
            state["result"] = result
            _save(manifest, state)
            for directory in (done, folder / "input"):
                shutil.rmtree(directory, ignore_errors=True)
            return final
        finally:
            shutil.rmtree(working, ignore_errors=True)
            partial.unlink(missing_ok=True)
