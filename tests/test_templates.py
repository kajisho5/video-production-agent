"""Pipeline templates (ADR-170, roadmap step 16).

Fake engine for the unit classes (no media is decoded); `TemplateRealTests` runs the real ffmpeg-skill on generated media and skips without it."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from tmp_dirs import tmp_dir  # noqa: E402
from video_agent.agent import templates as T  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill  # noqa: E402

REQS = {"audio.normalize": True, "audio.loudness.target_lufs": -16, "edit.trim_leading_silence": True}


def approved_doc(**over):
    doc = {"project": {"profile": {"name": "generic"}}, "request": {"args": {"requirements": dict(REQS)}},
           "plan": {"status": "APPROVED", "version": 1, "inputs": ["asset_aaaaaaaaaa"], "steps": [
               {"id": "s1", "order": 1, "skill": "loudness_normalization", "tool": "ffmpeg-skill/loudness", "params": {}},
               {"id": "s2", "order": 2, "skill": "delivery_export", "tool": "ffmpeg-skill/export", "params": {"target": "web"}}]},
           "decisions": [{"id": "d1", "subject": "audio.loudness", "approval": "CONFIRM", "status": "APPROVED"},
                         {"id": "d2", "subject": "delivery.web", "approval": "AUTO", "status": "PROPOSED"}],
           "provenance": {"plan_hash": "h"}}
    doc.update(over)
    return doc


class ExtractTests(unittest.TestCase):
    def test_keys_steps_and_floors_without_media(self):
        t = T.extract(approved_doc(), "talk", "conference-talk")
        self.assertEqual(t["requirements"], REQS)
        self.assertEqual(t["params"], {})
        self.assertEqual(t["steps"], ["loudness_normalization|ffmpeg-skill/loudness", "delivery_export|ffmpeg-skill/export|web"])
        self.assertEqual(t["approval_floors"], {"audio.loudness": "CONFIRM"})
        self.assertEqual(t["source"]["inputs"], 1)

    def test_a_path_is_always_a_required_parameter_and_never_saved(self):
        doc = approved_doc()
        doc["request"]["args"]["requirements"] = {**REQS, "slides.deck": "/home/me/talk-A/deck.pdf", "motion.title": "Talk A"}
        t = T.extract(doc, "talk", "conference-talk", param_keys=["motion.title=title"])
        self.assertEqual(t["requirements"]["slides.deck"], {"$param": "slides_deck"})
        self.assertEqual(t["params"]["slides_deck"], {"key": "slides.deck", "type": "path", "required": True})
        self.assertEqual(t["params"]["title"], {"key": "motion.title", "type": "string", "required": False, "default": "Talk A"})
        self.assertNotIn("talk-A", json.dumps(t))

    def test_a_path_inside_a_value_makes_the_whole_value_a_parameter_without_default(self):
        doc = approved_doc()
        doc["request"]["args"]["requirements"] = {**REQS, "edit.image_insert": [{"image": "C:\\media\\a.png", "at": 3}]}
        t = T.extract(doc, "talk")
        self.assertEqual(t["params"]["edit_image_insert"]["type"], "json")
        self.assertNotIn("default", t["params"]["edit_image_insert"])
        self.assertNotIn("a.png", json.dumps(t))

    def test_text_that_is_not_a_path_stays_a_literal(self):
        for v in ("Q&A / Panel", "9:16", "youtube", "1920x1080", "Keynote 2026"):
            self.assertFalse(T.has_path(v), v)
        for v in ("/x/y", "./a", "../a", "~/a", "D:\\a", "deck.pdf", "file:///x", {"a": ["b.mp4"]}):
            self.assertTrue(T.has_path(v), v)

    def test_only_an_approved_plan_and_a_known_purpose_and_param(self):
        with self.assertRaisesRegex(T.TemplateError, "only an approved plan"):
            T.extract(approved_doc(), "t", plan_state="REVIEW")
        with self.assertRaisesRegex(T.TemplateError, "purpose"):
            T.extract(approved_doc(), "t", "wedding")
        with self.assertRaisesRegex(T.TemplateError, "no such requirement key"):
            T.extract(approved_doc(), "t", param_keys=["edit.fit"])
        with self.assertRaisesRegex(T.TemplateError, "never set by a template"):
            T.extract(approved_doc(), "t", floors={"x": "BLOCK"})
        with self.assertRaisesRegex(T.TemplateError, "name"):
            T.extract(approved_doc(), "../t")

    def test_extra_floor_and_the_wildcard_for_ids(self):
        d = approved_doc()
        d["decisions"].append({"id": "d3", "subject": "video.trim.asset_0123456789", "approval": "CONFIRM", "status": "APPROVED"})
        t = T.extract(d, "t", floors={"delivery.*": "CONFIRM"})
        self.assertEqual(t["approval_floors"], {"audio.loudness": "CONFIRM", "delivery.*": "CONFIRM", "video.trim.*": "CONFIRM"})

    def test_steps_diff(self):
        self.assertTrue(T.diff_steps(["a", "b"], ["a", "b"])["match"])
        d = T.diff_steps(["a", "b"], ["b", "a"])
        self.assertEqual((d["match"], d["reordered"]), (False, True))
        d = T.diff_steps(["a", "b"], ["a", "c"])
        self.assertEqual((d["missing"], d["extra"], d["reordered"]), (["b"], ["c"], False))


class ParamTests(unittest.TestCase):
    def tpl(self, tmp):
        doc = approved_doc()
        doc["request"]["args"]["requirements"] = {**REQS, "slides.deck": "/x/deck.pdf", "motion.title": "A"}
        return T.extract(doc, "talk", param_keys=["motion.title=title"])

    def test_resolution_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "deck.pdf"
            deck.write_bytes(b"%PDF")
            t = self.tpl(tmp)
            v = T.resolve_params(t, {"slides_deck": str(deck)})
            self.assertEqual(v, {"slides_deck": str(deck), "title": "A"})
            self.assertEqual(T.requirements_for(t, v)["motion.title"], "A")
            with self.assertRaisesRegex(T.TemplateError, r"needs parameter\(s\) slides_deck \(path, for slides.deck\)"):
                T.resolve_params(t, {})
            with self.assertRaisesRegex(T.TemplateError, "no parameter nope"):
                T.resolve_params(t, {"slides_deck": str(deck), "nope": 1})
            with self.assertRaisesRegex(T.TemplateError, "must be a string"):
                T.resolve_params(t, {"slides_deck": str(deck), "title": 3})
            with self.assertRaisesRegex(T.TemplateError, "not found"):
                T.resolve_params(t, {"slides_deck": str(Path(tmp) / "gone.pdf")})

    def test_a_hand_edit_that_puts_a_path_back_is_refused(self):
        t = T.extract(approved_doc(), "talk")
        t["requirements"]["slides.deck"] = "/home/me/deck.pdf"
        with self.assertRaisesRegex(T.TemplateError, "holds a media path"):
            T.check_structure(t)
        t = T.extract(approved_doc(), "talk")
        t["params"]["x"] = {"key": "k", "type": "path", "required": True}
        with self.assertRaisesRegex(T.TemplateError, "no requirement uses it"):
            T.check_structure(t)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.a = fake_media(self.tmp, "talk_a.mp4", duration=12.0, silences=[])
        self.b = fake_media(self.tmp, "talk_b.mp4", duration=20.0, silences=[])
        self.svc = pipeline_service(self.tmp)
        os.environ.pop(T.ENV_DIR, None)

    def approved_plan(self, reqs=None):
        ir = self.svc.plan([self.a], "youtube", user_requirements=reqs or {"audio.normalize": True, "audio.loudness.target_lufs": -16})
        path = str(Path(self.svc.workspace) / "plans" / "a.project.json")
        save_ir(ir, path)
        ir = load_ir(path)
        self.svc.approve(ir, path, ["all"])
        return load_ir(path), path

    def save(self, name="talk", **kw):
        ir, _ = self.approved_plan()
        tpl = T.extract(ir.doc, name, "conference-talk", plan_state=ir.refresh_plan_status(), **kw)
        T.validate(self.svc, tpl)
        return T.save(self.svc.workspace, tpl)

    def plan_with(self, name, media=None, params=None, explicit=None):
        prep = T.prepare(self.svc, name, params or {}, explicit or {}, "generic", [media or self.b])
        ir = self.svc.plan([media or self.b], prep["profile"], user_requirements=prep["requirements"])
        T.finish(ir, prep["record"])
        return ir

    def test_a_second_talk_has_the_templates_steps(self):
        ir_a, _ = self.approved_plan()
        steps_a = T.steps_of(ir_a.doc)
        out = self.save()
        self.assertEqual(out["template"]["steps"], steps_a)
        ir_b = self.plan_with("talk")
        self.assertEqual(T.steps_of(ir_b.doc), steps_a)
        prov = ir_b.doc["provenance"]["template"]
        self.assertTrue(prov["steps"]["match"])
        self.assertEqual((prov["name"], prov["revision"]), ("talk", 1))
        self.assertTrue(any(l.startswith("Template talk rev 1") for l in ir_b.doc["plan"]["summary"]))
        self.assertEqual(self.svc.validate(ir_b).errors, [])
        self.assertEqual(ir_b.doc["request"]["args"]["requirements"]["audio.loudness.target_lufs"], -16)

    def test_floors_raise_approval_and_survive_a_revision(self):
        self.save(floors={"delivery.*": "CONFIRM"})
        ir = self.plan_with("talk")
        deliveries = [d for d in ir.doc["decisions"] if d["subject"].startswith("delivery.")]
        self.assertTrue(deliveries and all(d["approval"] == "CONFIRM" for d in deliveries))
        self.assertEqual(ir.doc["plan"]["status"], "REVIEW")
        self.assertEqual({r["from"] for r in ir.doc["provenance"]["template"]["floors_raised"]}, {"AUTO"})
        path = str(Path(self.svc.workspace) / "plans" / "b.project.json")
        save_ir(ir, path)
        ir = load_ir(path)
        T.delete(self.svc.workspace, "talk")   # the plan's recorded floors apply, not the store's
        self.svc.revise(ir, path, feedback="again", user_requirements={"audio.loudness.target_lufs": -18})
        ir2 = load_ir(path)
        self.assertEqual(ir2.version, 2)
        self.assertTrue(all(d["approval"] == "CONFIRM" for d in ir2.doc["decisions"] if d["subject"].startswith("delivery.")))
        self.assertTrue(ir2.doc["provenance"]["template"]["floors_raised"])

    def test_a_floor_never_lowers_and_never_touches_a_block(self):
        self.save(floors={"audio.loudness": "CONFIRM"})
        ir = self.plan_with("talk", explicit={"audio.loudness.approval": "CONFIRM"})
        loud = next(d for d in ir.doc["decisions"] if d["subject"] == "audio.loudness")
        self.assertEqual(loud["approval"], "CONFIRM")
        self.assertFalse(ir.doc["provenance"]["template"]["floors_raised"], "already CONFIRM: nothing raised")
        rec = {"name": "x", "revision": 1, "purpose": "other", "floors": {"audio.loudness": "CONFIRM"}, "steps": []}
        loud["approval"] = "BLOCK"
        T.apply_record(ir, rec)
        self.assertEqual(loud["approval"], "BLOCK")

    def test_set_wins_over_the_template_and_is_recorded(self):
        self.save()
        ir = self.plan_with("talk", explicit={"audio.loudness.target_lufs": -14})
        self.assertEqual(ir.doc["request"]["args"]["requirements"]["audio.loudness.target_lufs"], -14)
        self.assertEqual(ir.doc["provenance"]["template"]["overridden"], ["audio.loudness.target_lufs"])

    def test_a_parameter_a_skill_has_dropped_is_refused_with_the_reason(self):
        self.save()
        p = Path(T.store_dir(self.svc.workspace)) / "talk.json"
        doc = json.loads(p.read_text())
        doc["requirements"]["motion.title.font_size_removed"] = 30
        p.write_text(json.dumps(doc))
        with self.assertRaises(T.TemplateError) as cm:
            T.prepare(self.svc, "talk", {}, {}, "generic", [self.b])
        msg = str(cm.exception)
        self.assertIn("no longer fits the current contracts", msg)
        self.assertIn("requirement motion.title.font_size_removed", msg)
        self.assertIn("not a real key", msg)
        with self.assertRaisesRegex(T.TemplateError, "no longer fits"):
            T.validate(self.svc, T.load(self.svc.workspace, "talk"))

    def test_a_dropped_skill_or_profile_is_refused(self):
        self.save()
        p = Path(T.store_dir(self.svc.workspace)) / "talk.json"
        doc = json.loads(p.read_text())
        doc["steps"].append("vanished_skill|vanished/tool")
        doc["profile"] = "no-such-profile"
        p.write_text(json.dumps(doc))
        with self.assertRaises(T.TemplateError) as cm:
            T.prepare(self.svc, "talk", {}, {}, "generic", [self.b])
        self.assertIn("step skill 'vanished_skill' is no longer a skill here", str(cm.exception))
        self.assertIn("profile 'no-such-profile'", str(cm.exception))

    def test_a_value_the_gate_refuses_names_its_parameter(self):
        ir, _ = self.approved_plan({"audio.normalize": True, "audio.loudness.target_lufs": -16})
        tpl = T.extract(ir.doc, "talk", param_keys=["audio.loudness.target_lufs=lufs"], plan_state="APPROVED")
        T.save(self.svc.workspace, tpl)
        self.assertEqual(self.plan_with("talk", params={"lufs": -18}).doc["request"]["args"]["requirements"]["audio.loudness.target_lufs"], -18)
        with self.assertRaisesRegex(T.TemplateError, r"requirement audio.loudness.target_lufs \(parameter lufs\): .*-70"):
            T.prepare(self.svc, "talk", {"lufs": 5}, {}, "generic", [self.b])

    def test_profile_and_store_rules(self):
        self.save()
        with self.assertRaisesRegex(T.TemplateError, "is for profile 'youtube'"):
            T.prepare(self.svc, "talk", {}, {}, "conference", [self.b])
        with self.assertRaisesRegex(T.TemplateError, "already exists"):
            ir, _ = self.approved_plan()
            T.save(self.svc.workspace, T.extract(ir.doc, "talk", plan_state="APPROVED"))
        ir, _ = self.approved_plan()
        out = T.save(self.svc.workspace, T.extract(ir.doc, "talk", plan_state="APPROVED"), replace=True)
        self.assertEqual(out["revision"], 2)
        self.assertEqual([t["name"] for t in T.listing(self.svc.workspace)], ["talk"])
        with self.assertRaisesRegex(T.TemplateError, "no template named 'nope'"):
            T.load(self.svc.workspace, "nope")
        self.assertEqual(T.delete(self.svc.workspace, "talk")["deleted"], "talk")

    def test_a_different_number_of_inputs_is_reported(self):
        self.save()
        prep = T.prepare(self.svc, "talk", {}, {}, "generic", [self.a, self.b])
        self.assertEqual(prep["record"]["inputs_differ"], {"saved": 1, "now": 2})


def _make(path, seconds, hz, rate=25):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency={hz}:duration={seconds}", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", path], check=True)


@unittest.skipUnless(shutil.which("ffmpeg") and locate_ffmpeg_skill(), "needs ffmpeg and ffmpeg-skill")
class TemplateRealTests(unittest.TestCase):
    """Done when (roadmap step 16): a template saved from one talk plans a second talk with the same steps; a template naming a key a contract
    has dropped is refused with the reason. Real ffmpeg-skill, real media, the CLI as a person runs it."""

    def cli(self, *argv):
        from video_agent import cli
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(["--workspace", self.ws, *argv])
        return code, out.getvalue(), err.getvalue()

    def test_save_from_one_talk_and_plan_another(self):
        tmp = os.path.realpath(tmp_dir(self, prefix="va_tpl_"))
        self.ws = str(Path(tmp) / "ws")
        a, b = str(Path(tmp) / "talk_a.mp4"), str(Path(tmp) / "talk_b.mp4")
        _make(a, 6, 300)
        _make(b, 9, 520)
        pa, pb = str(Path(tmp) / "a.project.json"), str(Path(tmp) / "b.project.json")
        set_args = ["--set", "audio.normalize=true", "--set", "audio.loudness.target_lufs=-14", "--set", "edit.trim_leading_silence=true", "--set", "audio.loudness.approval=CONFIRM"]
        self.assertEqual(self.cli("plan", a, "--profile", "youtube", *set_args, "-o", pa)[0], 0)
        self.assertEqual(self.cli("template", "save", pa, "--name", "talk", "--purpose", "conference-talk", "--floor", "delivery.*=CONFIRM")[0], 2, "an unapproved plan is not saved")
        self.assertEqual(self.cli("approve", pa, "--decision", "all")[0], 0)
        code, out, err = self.cli("--json", "template", "save", pa, "--name", "talk", "--purpose", "conference-talk", "--floor", "delivery.*=CONFIRM")
        self.assertEqual(code, 0, err)
        saved = json.loads(out)["template"]
        self.assertNotIn(tmp, json.dumps(saved), "no media path in the template")
        self.assertEqual(self.cli("template", "check", "talk")[0], 0)
        # the second talk: another file, another length, the same steps
        code, out, err = self.cli("--json", "plan", b, "--template", "talk", "-o", pb)
        self.assertEqual(code, 0, err)
        steps_a, steps_b = T.steps_of(load_ir(pa).doc), T.steps_of(load_ir(pb).doc)
        print("template steps:", steps_b)
        self.assertEqual(steps_b, steps_a)
        self.assertEqual(steps_b, saved["steps"])
        doc_b = load_ir(pb).doc
        self.assertTrue(doc_b["provenance"]["template"]["steps"]["match"])
        self.assertEqual(doc_b["plan"]["status"], "REVIEW", "the floor on delivery.* asks a person")
        self.assertTrue(all(d["approval"] == "CONFIRM" for d in doc_b["decisions"] if d["subject"].startswith("delivery.")))
        self.assertEqual(self.cli("approve", pb, "--decision", "all")[0], 0)
        code, out, err = self.cli("--json", "render", pb)
        self.assertEqual(code, 0, out[-600:] + err)
        # a template naming a key a contract has dropped: refused with the reason, nothing planned
        tp = Path(self.ws) / "templates" / "talk.json"
        doc = json.loads(tp.read_text())
        doc["requirements"]["motion.title.dropped_param"] = 1
        tp.write_text(json.dumps(doc))
        pc = str(Path(tmp) / "c.project.json")
        code, out, err = self.cli("plan", b, "--template", "talk", "-o", pc)
        self.assertEqual(code, 2)
        self.assertIn("motion.title.dropped_param", err)
        self.assertIn("not a real key", err)
        self.assertFalse(Path(pc).exists())


if __name__ == "__main__":
    unittest.main()
