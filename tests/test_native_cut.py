import unittest
from unittest.mock import patch
from video_agent.tools.video_editing.adapter import VideoEditingAdapter, ToolError, pinned_contract
from video_agent.tools.video_editing.locate import VideoEditingSkill


class NativeCutTests(unittest.TestCase):
    def adapter(self, report):
        with patch.object(VideoEditingAdapter, "doctor", return_value=report):
            return VideoEditingAdapter(VideoEditingSkill(["unused"], None, {}), contract=pinned_contract(),
                                       ffmpeg_skill_dir=".", native_cut_only=True)

    def test_no_whole_catalog_for_a_single_operation(self):
        import os
        report = {"engine": {"ready": True, "root": os.path.realpath("."), "native_cut": {"precision": ["frame"]}},
                  "supported_operations": ["CUT"]}
        adapter = self.adapter(report)
        self.assertTrue(adapter.supports("video-editing/cut"))
        self.assertFalse(adapter.supports("video-editing/trim"))
        self.assertFalse(adapter.supports("video-editing/concat"))
        for params in ({"precision": "smart"}, {"accurate": None}, {"accurate": False}, {"accurate": 1}):
            with self.subTest(params=params), self.assertRaisesRegex(ToolError, "native CUT requires frame precision"):
                adapter.build_request("video-editing/cut", params, {})

    def test_explicit_engine_takes_precedence_over_environment(self):
        from pathlib import Path
        from tests.tmp_dirs import tmp_dir
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill

        root = Path(tmp_dir(self, "explicit_engine_"))
        (root / "scripts").mkdir()
        (root / "scripts" / "probe.py").touch()
        native = root / "binary-only"
        native.mkdir()
        with patch("video_agent.tools.ffmpeg_skill.locate.FfmpegSkill.catalog_check"):
            env = {"VIDEO_AGENT_FFMPEG_SKILL_DIR": str(root)}
            self.assertEqual(locate_ffmpeg_skill(env=env).root, root.resolve())
            self.assertIsNone(locate_ffmpeg_skill(str(native), env=env))

    def test_doctor_alone_is_insufficient(self):
        with self.assertRaises(ToolError):
            self.adapter({"ok": True, "engine": {"ready": True}})


class BinaryEngineIntegration(unittest.TestCase):
    def test_agent_cut_without_scripts(self):
        import json
        import os
        from pathlib import Path
        import subprocess

        from tests.tmp_dirs import tmp_dir
        from video_agent.models import Operation
        from video_agent.service import Service

        if not os.getenv("TEST_NATIVE_ENGINE"):
            self.skipTest("requires a native ffmpeg-skill binary and a compatible editor")
        engine = Path(os.environ["TEST_NATIVE_ENGINE"])
        self.assertFalse((engine / "scripts").exists())
        root = Path(tmp_dir(self, "native_agent_"))
        ws = root / "edit"
        ws.mkdir()
        source = root / "source.mp4"
        out = ws / "out.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25:duration=4",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
                        "-c:v", "libx264", "-c:a", "aac", str(source)], check=True, timeout=60)
        legacy = root / "legacy"
        (legacy / "scripts").mkdir(parents=True)
        (legacy / "scripts" / "probe.py").touch()
        with patch.dict(os.environ, {"VIDEO_AGENT_FFMPEG_SKILL_DIR": str(legacy)}):
            service = Service(workspace=str(ws), video_editing_dir=os.environ["VIDEO_AGENT_VIDEO_EDITING_DIR"],
                              ffmpeg_skill_dir=str(engine))
            router = service.adapter([str(root)])
            caps = service.caps.resolve()
        for name in ("ffmpeg-skill", "video-editing"):
            self.assertEqual(caps[name].status, "DEGRADED", caps[name].detail)
        op = Operation(tool="video-editing/cut", inputs=["x"], outputs=["y"],
                       args=dict(input="x", output="y", keep=[[2.4, 3.4], [0.4, 1.4]], precision="frame"))
        self.assertTrue(router.supports(op.tool))
        self.assertFalse(router.supports("video-editing/trim"))
        result = router.run(op, {"x": str(source), "y": str(out)})
        self.assertTrue(result.ok, result.data)
        info = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                        "stream=codec_type,nb_read_frames,duration", "-of", "json", str(out)], timeout=60)
        streams = json.loads(info)["streams"]
        self.assertCountEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(next(s["nb_read_frames"] for s in streams if s["codec_type"] == "video"), "50")
        for stream in streams:
            self.assertAlmostEqual(float(stream["duration"]), 2, delta=0.04)
