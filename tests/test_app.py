"""Offline UI and worker checks. The fixture renderer never loads a face model."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app
import facefusion_patches
from segments import probe


class WebUITest(unittest.TestCase):
    def test_localized_controls_and_pinned_widget_translation(self):
        demo = app.build_demo()
        widgets = demo.get_config_file()["components"]
        labels = [c["props"]["label"] for c in widgets if c["props"].get("label")]
        self.assertIn("目标视频", labels)
        self.assertIn("每段长度", labels)
        self.assertIn("人脸检测模型", labels)
        self.assertIn("目标图片", labels)
        self.assertFalse([s for s in labels if s.isascii()], labels)
        assets = Path(app.gr.__file__).resolve().parent / "templates/frontend/assets"
        module = assets / "init-CYI6iZYC.js"
        self.assertTrue(module.is_file(), "Gradio 版本变更时请重新验证中文控件")
        self.assertIn("Fo as e", module.read_text())
        self.assertTrue(list(assets.glob("zh-CN-*.js")))

    def test_original_filter_defaults_and_overrides(self):
        with patch.object(app, "ALLOW_NSFW_TOGGLE", False):
            self.assertTrue(app._effective_nsfw(False))
        self.assertTrue(app._effective_nsfw(True))

    def test_reference_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            facefusion_patches.apply_overlay(Path(tmp))
            workflow = Path(tmp) / "facefusion/workflows/core.py"
            self.assertIn("FF_ZH_REFERENCE_VIDEO", workflow.read_text())

    def test_input_validation(self):
        result = list(app._run_job_stream("image", None, None, {}, True, 300, "test"))
        self.assertIn("请先选择", result[-1][1])
        self.assertIsNone(result[-1][0])

    def test_browser_callback_pause_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source.png", root / "target.mp4"
            app._write_blank_png(source)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x48:rate=2",
                    "-t",
                    "63",
                    "-c:v",
                    "libx264",
                    str(target),
                ],
                check=True,
            )
            request = SimpleNamespace(session_hash="first-session")
            other = SimpleNamespace(session_hash="other-session")
            calls = []

            def renderer(cmd, timeout, on_event, log_prefix, reference_path):
                src = Path(cmd[cmd.index("-t") + 1])
                dst = Path(cmd[cmd.index("-o") + 1])
                self.assertIn("--nsfw-filter", cmd)
                self.assertEqual(cmd[cmd.index("--output-audio-volume") + 1], "0")
                self.assertEqual(reference_path.name, "000000.mp4")
                self.assertTrue(reference_path.is_file())
                self.assertNotIn("--output-video-fps", cmd)
                calls.append(src.name)
                if len(calls) == 1:
                    self.assertIn("没有", app.request_pause(other))
                    self.assertIn("已请求暂停", app.request_pause(request))
                on_event(55, "处理画面", "", True)
                shutil.copyfile(src, dst)
                return 0, ""

            opts = dict(
                model=app.DEFAULT_MODEL,
                pixel_boost="256x256",
                mask_mode="box",
                mouth_mode="full",
                selector_mode="reference",
                video_quality=80,
                fps="auto",
                segment_seconds=60,
            )
            handler = app._handler("video", list(opts))

            def run():
                return list(handler(request, str(source), str(target), True, *opts.values()))[-1]

            with patch.multiple(
                app,
                JOBS_DIR=root / "jobs",
                OUTPUT_DIR=root / "out",
                ensure_facefusion=lambda: None,
                run_facefusion=renderer,
            ):
                first = run()
                self.assertIn("已暂停", first[1])
                self.assertIsNone(first[0])
                self.assertNotIn(request.session_hash, app._PAUSES)
                result = run()
                self.assertIn("已完成", result[1])
                self.assertIn("已核验，跳过", result[2])
                self.assertEqual(probe(Path(result[0])).frames, 126)
                self.assertEqual(calls, ["000000.mp4", "000001.mp4"])


if __name__ == "__main__":
    unittest.main()
