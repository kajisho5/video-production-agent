"""ADR-185: QA's `nle_layers` compares an element layer's length with the programme's *picture*, not with the whole file. motion-graphics-skill 1.1.0 (its
ADR-36) gives every layer the programme's video stream frame count and states it in the manifest (`programme {frames, r_frame_rate, video_duration}`, each
layer's `frames`); `programme.duration` stays the container's length, which an audio stream longer than the picture makes longer. Before ADR-185 a layer was
compared with `programme.duration` and such a programme's layers were FAIL by more than 0.05 s. The fake classes run on the fake motion-graphics-skill (its
`audio_outlasts_picture*` modes); `VideoLengthRealTests` runs the same on the real Skills and skips without them (VIDEO_AGENT_FFMPEG_SKILL_DIR,
VIDEO_AGENT_MOTION_GRAPHICS_DIR)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import PipelineCaps, clear_modes, fake_media, pipeline_service, plan_and_render  # noqa: E402

from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.qa.checks import _graphics_layer_length  # noqa: E402
from video_agent.service import Service  # noqa: E402

ASK = {"delivery.preset": "nle-layers", "motion.lower_third": "Ann Lee", "motion.title": "Opening", "motion.title.end": 3, "delivery.timeline": "none", "delivery.nle": "none"}


class LayerLengthRuleTests(unittest.TestCase):
    """The comparison itself, on manifest rows as 1.0.0 and 1.1.0 write them (numbers from motion-graphics-skill ADR-36: a 119-frame 3.971 s picture under a
    4.000 s AAC tone)."""

    PROG_1_1 = {"duration": 4.0, "frames": 119, "r_frame_rate": "30000/1001", "video_duration": 3.970633}

    def test_frames_stated_on_both_sides_are_compared(self):
        self.assertEqual(_graphics_layer_length({"duration": 3.971, "frames": 119}, self.PROG_1_1), "")
        self.assertEqual(_graphics_layer_length({"duration": 3.971, "frames": 118}, self.PROG_1_1), "118 frames, the programme's picture 119 frames")

    def test_video_duration_without_frame_counts(self):
        prog = {"duration": 4.0, "video_duration": 3.970633}
        self.assertEqual(_graphics_layer_length({"duration": 3.971}, prog), "")
        self.assertIn("the programme's picture 3.970633 s", _graphics_layer_length({"duration": 3.9}, prog))
        # a layer without `frames` against a programme with them: its length against the picture's
        self.assertEqual(_graphics_layer_length({"duration": 3.971}, self.PROG_1_1), "")

    def test_an_older_manifest_is_compared_with_the_whole_file_as_before(self):
        self.assertEqual(_graphics_layer_length({"duration": 3.98}, {"duration": 4.0}), "")
        self.assertEqual(_graphics_layer_length({"duration": 3.971}, {"duration": 4.0}), "")
        self.assertEqual(_graphics_layer_length({"duration": 3.8}, {"duration": 4.0}), "3.8 s, the programme 4.0 s")
        self.assertEqual(_graphics_layer_length({}, {"duration": 4.0}), "")
        self.assertEqual(_graphics_layer_length({"duration": "3.8"}, {"duration": 4.0}), "", "a length that is not a number is not compared, as before")
        self.assertEqual(_graphics_layer_length({"duration": 3.8, "frames": True}, {"duration": 4.0, "frames": True}), "3.8 s, the programme 4.0 s")


class AudioOutlastsPictureFakeTests(unittest.TestCase):
    """The render through the fake motion-graphics-skill, its manifest read back by QA (fake only: the fake writes no media)."""

    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.media = fake_media(self.tmp, "talk.mp4")
        self.svc = pipeline_service(self.tmp, caps=PipelineCaps())

    def tearDown(self):
        clear_modes()

    def qa(self, mode):
        os.environ["FAKE_MG_MODE"] = mode
        out = plan_and_render(self.svc, [self.media], ASK, profile="generic", name=mode)["out"]
        self.assertEqual(out["execution"]["status"], "COMPLETED", out["execution"])
        art = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        man = json.loads(Path(art["path"]).read_text(encoding="utf-8"))
        return {i["name"]: i for i in art["qa"]["items"]}, man

    def test_a_1_1_manifest_whose_audio_outlasts_the_picture_passes(self):
        items, man = self.qa("audio_outlasts_picture")
        prog = man["programme"]
        self.assertGreater(prog["duration"] - prog["video_duration"], 0.05, "the fixture: the whole file is longer than the picture by more than the tolerance")
        self.assertTrue(all(x["frames"] == prog["frames"] for x in man["layers"]))
        self.assertEqual(items["nle_layers"]["status"], "PASS", items["nle_layers"])
        self.assertEqual(items["nle_layers_composite"]["status"], "PASS")

    def test_a_layer_a_frame_short_of_the_picture_fails(self):
        items, man = self.qa("audio_outlasts_picture_frame_short")
        self.assertEqual(items["nle_layers"]["status"], "FAIL", items["nle_layers"])
        self.assertIn(f"{man['layers'][0]['frames']} frames, the programme's picture {man['programme']['frames']} frames", items["nle_layers"]["observed"])

    def test_a_1_0_manifest_is_compared_with_the_whole_file_as_before(self):
        items, _man = self.qa("audio_outlasts_picture_1_0")
        self.assertEqual(items["nle_layers"]["status"], "FAIL", items["nle_layers"])
        self.assertIn("the programme", items["nle_layers"]["observed"])


def _dir(var, probe):
    d = os.environ.get(var)
    return d if d and (Path(d) / probe).exists() else None


def _probe(path):
    pr = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,r_frame_rate,nb_read_frames,duration:format=duration", "-of", "json", path],
                        capture_output=True, text=True, check=True)
    return json.loads(pr.stdout)


class VideoLengthRealTests(unittest.TestCase):
    """On the real motion-graphics-skill (1.1.0 or later: it states `programme.frames`) and ffmpeg-skill: a 30 fps picture of 3.9 s (117 frames) under a 4.1 s tone.
    The composite keeps the longer audio; every layer has the picture's 117 frames; QA's `nle_layers` and `nle_layers_frames` PASS."""

    @classmethod
    def setUpClass(cls):
        cls.ff = _dir("VIDEO_AGENT_FFMPEG_SKILL_DIR", "scripts/background.py")
        cls.mg = _dir("VIDEO_AGENT_MOTION_GRAPHICS_DIR", "src/motion_graphics/layerexport.py")
        if not (cls.ff and cls.mg and shutil.which("ffmpeg")):
            raise unittest.SkipTest("needs ffmpeg, an ffmpeg-skill (VIDEO_AGENT_FFMPEG_SKILL_DIR) and a motion-graphics-skill with layer export (VIDEO_AGENT_MOTION_GRAPHICS_DIR)")
        if "def frame_alignment" not in (Path(cls.mg) / "src/motion_graphics/layerexport.py").read_text(encoding="utf-8"):
            raise unittest.SkipTest("needs motion-graphics-skill 1.1.0 or later (frame_alignment, ADR-36)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_glayers_len_"))
        (Path(cls.tmp) / "src").mkdir()

    def test_layers_of_a_picture_shorter_than_its_audio_pass(self):
        src = str(Path(self.tmp) / "src" / "talk.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=3.9", "-f", "lavfi", "-i", "sine=frequency=440:duration=4.1",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", src], check=True)
        svc = Service(workspace=str(Path(self.tmp) / "ws"))
        ir = svc.plan([src], "generic", request_text="レイヤー別で", user_requirements={"motion.lower_third": "Ann Lee", "motion.lower_third.start": 0.5, "motion.lower_third.end": 3.5,
                                                                                        "motion.title": "Opening", "motion.title.end": 2, "delivery.timeline": "none", "delivery.nle": "none"})
        self.assertEqual(svc.validate(ir).errors, [])
        path = str(Path(svc.workspace) / "plans" / "len.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        lay = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        man = json.loads(Path(lay["path"]).read_text(encoding="utf-8"))
        prog = man["programme"]
        comp = _probe(str(Path(lay["path"]).parent.parent / prog["file"]))
        qa = {i["name"]: i for i in lay["qa"]["items"]}
        print(f"programme: duration {prog['duration']} s, video_duration {prog.get('video_duration')} s, frames {prog.get('frames')} at {prog.get('r_frame_rate')}; "
              f"composite streams {[(s['codec_type'], s.get('nb_read_frames'), s.get('duration')) for s in comp['streams']]}; layers "
              + ", ".join(f"{x['id']} {x.get('frames')} frames {x.get('duration')} s" for x in man["layers"]) + "; QA " + ", ".join(f"{k} {v['status']}" for k, v in qa.items()))
        self.assertGreater(float(prog["duration"]) - float(prog["video_duration"]), 0.05, "the fixture: the audio outlasts the picture")
        self.assertEqual({x["frames"] for x in man["layers"]}, {prog["frames"]})
        self.assertEqual((qa["nle_layers"]["status"], qa["nle_layers_composite"]["status"], qa["nle_layers_frames"]["status"]), ("PASS", "PASS", "PASS"), qa)


if __name__ == "__main__":
    unittest.main()
