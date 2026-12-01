"""ADR-181 / ADR-182 (roadmap step 20): relative revisions ("もっと速く", "色を落ち着かせて") and references ("さっきの", "2つ前の", v1, a job id)
resolved against the plan versions and renders; the unresolvable is a question; a revision back to a rendered version reuses its render. Fake engine +
fake Skills (tests/pipeline_harness.py)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from video_agent.agent import relative as rel  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402


class WordsTests(unittest.TestCase):
    def test_speed_steps_are_bounded_and_recorded(self):
        r = rel.resolve("もっと速く", {"edit.concat": True, "edit.concat.transition": "fade", "edit.concat.transition_duration": 1.0}, 1, [])
        self.assertEqual(r.set, {"edit.concat.transition_duration": 0.8})
        self.assertEqual(r.carry, {"edit.concat": True, "edit.concat.transition": "fade"})
        self.assertEqual(r.changes[0]["step"], "duration x 0.8")
        r = rel.resolve("slower", {"edit.speed": 2.0}, 1, [])
        self.assertEqual(r.set, {"edit.speed": 1.6})
        r = rel.resolve("かなり速く", {"edit.speed": 3.0}, 1, [])   # 3.0 / 0.64 = 4.69 -> clamped at the range's 4.0
        self.assertEqual(r.set, {"edit.speed": 4.0})
        r = rel.resolve("もっとゆっくり", {"edit.speed": 1.25}, 1, [])   # back at 1.0: the speed change leaves the plan
        self.assertEqual((r.set, r.unset), ({}, ["edit.speed"]))
        r = rel.resolve("ちょっと速く", {"edit.concat": True, "edit.concat.transition": "fade"}, 1, [])   # the 0.5 s default, half a step
        self.assertEqual(r.set["edit.concat.transition_duration"], round(0.5 * 0.8 ** 0.5, 3))

    def test_colour_brightness_and_size(self):
        r = rel.resolve("色を落ち着かせて", {}, 1, [])
        self.assertEqual(r.set, {"color.saturation": 0.85})
        self.assertTrue(r.changes[0]["from_default"])
        r = rel.resolve("もっと鮮やかに、明るく", {"color.saturation": 1.9}, 1, [])
        self.assertEqual(r.set, {"color.saturation": 2.0, "color.exposure": 0.25})   # clamped at the contract's max
        r = rel.resolve("more muted", {"color.saturation": 1.15}, 1, [])
        self.assertEqual(r.unset, ["color.saturation"])
        r = rel.resolve("文字を大きく", {"motion.text": "x", "motion.text.font_size": 50}, 1, [])
        self.assertEqual(r.set, {"motion.text.font_size": 60})

    def test_not_a_relative_word(self):
        for text in ("音を大きく", "声を小さく", "名前のテロップ", "早く直して", "lower the music", "その上に字幕"):
            r = rel.resolve(text, {"motion.text.font_size": 40}, 2, [])
            self.assertFalse(r.matched, (text, r.changes, r.questions))

    def test_unresolvable_is_a_question(self):
        for text, part in (("もっと速く", "no duration"), ("bigger", "no font size"), ("右に寄せて", "relative position"),
                           ("戻して", "back to which"), ("5つ前のに戻して", "does not have"), ("v3に戻して", "current version")):
            r = rel.resolve(text, {}, 3, [])
            self.assertTrue(r.questions and part in r.questions[0]["question"], (text, r.questions))


class ReferenceTests(unittest.TestCase):
    RUNS = [{"job_id": "job_aaaaaaaaaa", "status": "COMPLETED", "plan_version": 1, "plan_hash": "h1"},
            {"job_id": "job_bbbbbbbbbb", "status": "FAILED", "plan_version": 2, "plan_hash": "h2"}]

    def test_references_to_versions(self):
        cases = {"さっきのに戻して": 1, "2つ前のに戻して": 2, "1つ前に戻して": 3, "最初のに戻して": 1, "元に戻して": 1, "v2に戻して": 2, "バージョン3に戻して": 3,
                 "go back to the previous one": 1, "revert to version 2": 2, "job_aaaaaaaaaa に戻して": 1, "二つ前の版に戻して": 2}
        for text, v in cases.items():
            r = rel.resolve(text, {}, 4, self.RUNS, version_requirements=lambda k: {})
            self.assertEqual(r.revert_to, v, (text, r.questions, r.reference))
        r = rel.resolve("さっきのに戻して", {}, 4, [], version_requirements=lambda k: {})   # nothing rendered: the version just before
        self.assertEqual(r.revert_to, 3)
        self.assertIn("just before", r.reference["why"])
        r = rel.resolve("job_cccccccccc に戻して", {}, 4, self.RUNS)
        self.assertIn("no render", r.questions[0]["question"])

    def test_relative_words_after_a_revert_apply_to_the_reverted_values(self):
        r = rel.resolve("最初のに戻して、もっと速く", {"edit.speed": 2.0}, 3, [], version_requirements=lambda k: {"edit.speed": 1.25})
        self.assertEqual((r.revert_to, r.set), (1, {"edit.speed": 1.5625}))


class RevisionTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = tempfile.mkdtemp()
        self.inputs = [fake_media(self.tmp, "a.mp4"), fake_media(self.tmp, "b.mp4")]
        self.svc = pipeline_service(self.tmp)
        ir = self.svc.plan(self.inputs, "youtube", user_requirements={"edit.concat": True, "edit.concat.transition": "dissolve"}, params={"language": "ja"})
        self.path = str(Path(self.tmp) / "p.project.json")
        save_ir(ir, self.path)

    def tearDown(self):
        clear_modes()

    def test_three_rounds_and_the_render_of_v1_reused(self):
        v1 = self.svc.render(load_ir(self.path), self.path, approve=["all"])
        self.assertEqual(v1["status"], "COMPLETED")
        a = self.svc.revise(load_ir(self.path), self.path, feedback="もっと速く")
        b = self.svc.revise(load_ir(self.path), self.path, feedback="色を落ち着かせて")
        self.assertEqual((a["version"], b["version"]), (2, 3))
        self.assertTrue(any("transition" in line for line in a["diff"]["summary"]) or a["diff"]["summary"])
        c = self.svc.revise(load_ir(self.path), self.path, feedback="さっきのに戻して")
        self.assertEqual(c["relative"]["reference"]["version"], 1)
        self.assertEqual(c["render_reuse"]["job_id"], v1["job"]["id"])
        doc = load_ir(self.path).doc
        self.assertEqual(doc["request"]["args"]["requirements"], {"edit.concat": True, "edit.concat.transition": "dissolve"})
        self.assertEqual(doc["revision"]["history"][-1]["render_reuse"]["plan_version"], 1)
        self.assertEqual(rel.content_hash(doc), rel.content_hash(json.loads(Path(self.path.replace(".json", ".v1.json")).read_text(encoding="utf-8"))))
        fb = doc["revision"]["feedback"]
        self.assertEqual([f["relative"]["rule"] for f in fb], [rel.RULE] * 3)
        out = self.svc.render(load_ir(self.path), self.path, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["resume"]["resumed_from"], v1["job"]["id"])
        self.assertEqual(out["resume"]["render_reuse"]["plan_version"], 1)
        self.assertEqual(len(out["execution"]["skipped"]), 5)   # every operation with an output: v1's files, each checked intact

    def test_a_reverted_plan_with_a_changed_output_reruns_it(self):
        v1 = self.svc.render(load_ir(self.path), self.path, approve=["all"])
        self.svc.revise(load_ir(self.path), self.path, feedback="もっと速く")
        self.svc.revise(load_ir(self.path), self.path, feedback="1つ前のに戻して")
        job = json.loads((Path(self.tmp) / "ws" / "jobs" / v1["job"]["id"] / "job.json").read_text(encoding="utf-8"))
        first = sorted(job["completed_ops"].values(), key=lambda x: x["output"])[0]["output"]
        Path(first).write_bytes(b"changed since")
        out = self.svc.render(load_ir(self.path), self.path, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED")
        self.assertLess(len(out["execution"]["skipped"]), 5)

    def test_revert_without_a_render_names_none_and_a_question_writes_nothing(self):
        self.svc.revise(load_ir(self.path), self.path, feedback="もっと速く")
        out = self.svc.revise(load_ir(self.path), self.path, feedback="さっきのに戻して")
        self.assertTrue(out["created"])
        self.assertNotIn("render_reuse", out)
        before = Path(self.path).read_text(encoding="utf-8")
        q = self.svc.revise(load_ir(self.path), self.path, feedback="タイトルを上に移動して")
        self.assertEqual((q["created"], q["status"]), (False, "needs_answers"))
        self.assertEqual(Path(self.path).read_text(encoding="utf-8"), before)

    def test_explicit_set_wins_and_plain_feedback_is_unchanged(self):
        out = self.svc.revise(load_ir(self.path), self.path, feedback="faster", user_requirements={"edit.concat.transition_duration": 0.3})
        self.assertEqual(load_ir(self.path).doc["request"]["args"]["requirements"]["edit.concat.transition_duration"], 0.3)
        self.assertEqual(out["relative"]["set"], {"edit.concat.transition_duration": 0.4})
        out = self.svc.revise(load_ir(self.path), self.path, feedback="thanks, looks good")
        self.assertFalse(out["created"])
        self.assertNotIn("relative", load_ir(self.path).doc["revision"]["feedback"][-1])

    def test_a_word_without_a_target_is_not_asked_when_keys_are_given(self):
        out = self.svc.revise(load_ir(self.path), self.path, feedback="smaller", user_requirements={"color.saturation": 0.9})
        self.assertTrue(out["created"])
        self.assertEqual(out["relative"]["not_applied"], [{"phrase": "smaller", "axis": "size"}])
        q = self.svc.revise(load_ir(self.path), self.path, feedback="5つ前のに戻して", user_requirements={"color.saturation": 0.8})
        self.assertEqual(q["status"], "needs_answers")   # a reference is still asked about

    def test_cli_prints_the_resolution_and_the_questions(self):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
        ws = str(Path(self.tmp) / "ws2")
        p = subprocess.run([sys.executable, "-m", "video_agent.cli", "--workspace", ws, "revise", self.path, "--feedback", "右に寄せて"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 5, p.stderr)
        self.assertIn("relative position", p.stdout)


if __name__ == "__main__":
    unittest.main()
