"""FFmpeg integration tests. No face model or personal media is needed."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from segments import Paused, VideoError, check_duration, probe, process_video


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-y", *map(str, args)], check=True)


class VideoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "原片 1.mp4"
        self.source = self.root / "source.png"
        self.source.write_bytes(b"sample for hashing")
        self.calls, self.events = [], []
        self.args = dict(
            source=self.source,
            video=self.video,
            jobs=self.root / "jobs",
            outputs=self.root / "outputs",
            seconds=1,
            settings={"quality": 80},
            render=self.render,
            emit=self.events.append,
        )

    def generate(self, seconds=3.4, fps="30000/1001", audio=True, delay=0):
        args = ["-f", "lavfi", "-i", f"testsrc2=size=64x48:rate={fps}"]
        if audio:
            args += [
                "-itsoffset",
                str(delay),
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-c:a",
                "aac",
                "-b:a",
                "24k",
            ]
        ffmpeg(
            *args, "-t", seconds, "-threads", "2", "-c:v", "libx264", "-preset", "ultrafast", self.video
        )

    def render(self, src, dst, work, index, count):
        self.calls.append(index)
        shutil.copyfile(src, dst)

    def run_job(self, **kw):
        return process_video(**{**self.args, **kw})

    def test_boundary(self):
        check_duration(7200)
        for invalid in [7200.001, 0, -1, float("nan")]:
            with self.assertRaises(VideoError):
                check_duration(invalid)

    def test_pause_corruption_resume_and_cache(self):
        self.generate()
        with self.assertRaises(Paused):
            self.run_job(stop=lambda: len(self.calls) == 2)
        self.assertEqual(self.calls, [1, 2])
        folder = next((self.root / "jobs").iterdir())
        broken = folder / "done" / "000000.mp4"
        broken.write_bytes(b"A" * broken.stat().st_size)
        path = self.run_job()
        self.assertEqual(self.calls, [1, 2, 1, 3, 4])
        self.assertEqual(probe(path).frames, probe(self.video).frames)
        self.assertLess(abs(probe(path).seconds - probe(path).audio_seconds), 0.1)
        self.assertFalse((folder / "input").exists())
        self.assertEqual(self.run_job(), path)
        self.assertEqual(len(self.calls), 5)
        self.assertNotEqual(self.run_job(settings={"quality": 70}), path)
        self.source.write_bytes(b"changed source")
        self.assertNotEqual(self.run_job(), path)
        self.assertEqual(len(self.calls), 13)

    def test_partial_merge_is_not_published(self):
        self.generate(2.75, "24", False)
        with patch("segments._merge", side_effect=RuntimeError("interrupted merge")):
            with self.assertRaises(RuntimeError):
                self.run_job(output_fps=10)
        self.assertEqual(list((self.root / "outputs").iterdir()), [])
        out = self.run_job(output_fps=10)
        self.assertEqual(self.calls, [1, 2, 3])
        self.assertIsNone(probe(out).audio_offset)
        self.assertEqual(probe(out).frames, 28)

    def test_same_job_lock_and_truncated_clip(self):
        self.generate(2, "12", audio=False)

        def broken(src, dst, *_):
            with self.assertRaisesRegex(VideoError, "已在运行"):
                self.run_job()
            ffmpeg("-i", src, "-frames:v", "2", dst)

        with self.assertRaisesRegex(VideoError, "帧数"):
            self.run_job(render=broken)
        self.assertFalse(any((self.root / "jobs").glob("*/working")))
        self.run_job()
        self.assertEqual(self.calls, [1, 2])

    def test_restart_after_abrupt_process_exit(self):
        self.generate(3, "24", audio=False)
        # Deliberately leave a partial MP4 behind without executing finally.
        code = """
import os, shutil, sys
from pathlib import Path
from segments import process_video
root, photo, target = map(Path, sys.argv[1:])

def render(src, dst, work, index, count):
    if index == 2:
        dst.write_bytes(b'partial data')
        os._exit(77)
    shutil.copyfile(src, dst)

process_video(source=photo, video=target, jobs=root / 'jobs', outputs=root / 'outputs',
              settings={'quality': 80}, render=render, seconds=1)
"""
        child = subprocess.run(
            [sys.executable, "-c", code, str(self.root), str(self.source), str(self.video)],
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(child.returncode, 77, child.stderr)
        manifest = next((self.root / "jobs").glob("*/progress.json"))
        self.assertEqual(len(json.loads(manifest.read_text())["done"]), 1)
        self.assertEqual(probe(self.run_job()).frames, 72)
        self.assertEqual(self.calls, [2, 3])

    def test_delayed_audio_and_vfr(self):
        self.generate(4, "24", delay=0.4)
        initial = self.video.with_name("initial.mp4")
        self.video.rename(initial)
        ffmpeg(
            "-i",
            initial,
            "-vf",
            "select='if(lt(t,2),1,mod(n,2))'",
            "-vsync",
            "vfr",
            "-c:a",
            "copy",
            self.video,
        )
        result = probe(self.run_job(output_fps=24))
        self.assertAlmostEqual(result.audio_seconds, result.seconds, delta=0.1)
        self.assertAlmostEqual(result.seconds, 4, delta=0.1)

    @unittest.skipUnless(os.getenv("TEST_2H") == "1", "set TEST_2H=1 for full 2 h fixture")
    def test_two_hours_resume(self):
        self.generate(7200, "24")
        self.assertEqual(probe(self.video).frames, 172800)

        def interrupt(src, dst, work, index, total):
            self.assertEqual(total, 24)
            if index == 8:
                dst.write_bytes(b"interrupted")
                raise RuntimeError("simulated interruption")
            self.render(src, dst, work, index, total)

        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.run_job(seconds=300, render=interrupt)
        manifest = next((self.root / "jobs").glob("*/progress.json"))
        self.assertEqual(len(json.loads(manifest.read_text())["done"]), 7)
        result = probe(self.run_job(seconds=300))
        self.assertEqual(self.calls, list(range(1, 25)))
        self.assertEqual(result.frames, 172800)
        self.assertAlmostEqual(result.seconds, 7200, delta=1 / 24)
        self.assertAlmostEqual(result.audio_seconds, result.seconds, delta=0.1)
        print("2h:", result, "reused", sum("跳过" in e for e in self.events))


if __name__ == "__main__":
    unittest.main()
