"""ADR-171 (roadmap step 27, emphasis captions): remotion-ffmpeg-skill 0.21.0's Emphasis composition (`pipeline --words / --emphasis / --emphasis-auto`) as a part of
`edit.youtube_pass`, and as `--set remotion.comp=Emphasis` on its own. Fake remotion checkout + fake transcription + fake engine: nothing renders (the real render
is tests/test_integration.py::EmphasisRealTests)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from test_remotion import MODES, RfCaps, fake_checkout, project, rf_adapter, rf_capabilities  # noqa: E402

from video_agent.agent import youtube_pass as ytp  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.agent.remotion import parse_remotion_requirements  # noqa: E402
from video_agent.models import Operation, Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import _check_requirement_keys  # noqa: E402
from video_agent.tools.base import ToolError  # noqa: E402
from video_agent.tools.remotion.adapter import PINNED_CONTRACT_PATH, pinned_contract  # noqa: E402

# a 16 s talk: 3 s of silence, then speech to 13.7 s (the fake engine's default silences), the words said at these times on the source's timeline
SEGMENTS = [[3.2, 6.0, "I paid 300 dollars to Tokyo"], [6.5, 9.5, "last week and saved 20 percent"]]
WORDS = [[3.2, 3.4, "I"], [3.4, 3.8, " paid"], [3.8, 4.4, " 300"], [4.4, 4.9, " dollars"], [4.9, 5.1, " to"], [5.1, 5.8, " Tokyo"],
         [6.5, 6.8, " last"], [6.8, 7.3, " week"], [7.3, 7.5, " and"], [7.5, 8.0, " saved"], [8.0, 8.6, " 20"], [8.6, 9.4, " percent"]]


def reqs(d, prov="USER"):
    return [Requirement(key=k, value=v, provenance=prov, source="cli") for k, v in d.items()]


class _Base(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self._env = {k: os.environ.get(k) for k in MODES}
        for k in MODES:
            os.environ.pop(k, None)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.log = str(Path(self.tmp) / "rf_calls.log")
        os.environ["FAKE_RF_CALLS"] = self.log
        os.environ["FAKE_RF_PIN"] = str(PINNED_CONTRACT_PATH)

    def tearDown(self):
        clear_modes()
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def service(self):
        svc = pipeline_service(self.tmp, caps=RfCaps(rf_capabilities(self.tmp)))
        svc._adapter.register(rf_adapter(self.tmp))
        svc.adapter([])
        return svc

    def media(self, words=True):
        return fake_media(self.tmp, duration=16.0, segments=SEGMENTS, **({"words": WORDS} if words else {}))


class RequirementTests(_Base):
    def test_vocabulary_and_refusals(self):
        p = project(self.tmp)
        words = Path(self.tmp) / "w.json"
        words.write_text("[]", encoding="utf-8")
        got = parse_remotion_requirements({"remotion.comp": "Emphasis", "remotion.project": p, "remotion.words": "transcript", "remotion.emphasis_auto": "names, numbers"})
        self.assertEqual(got, {"comp": "Emphasis", "project": p, "words_source": "transcript", "emphasis_auto": "names,numbers"})
        got = parse_remotion_requirements({"remotion.comp": "Emphasis", "remotion.project": p, "remotion.words": str(words), "remotion.emphasis": ["300", {"text": "Tokyo", "style": "box"}]})
        self.assertEqual((got["words"], got["emphasis_data"]), (str(words), ["300", {"text": "Tokyo", "style": "box"}]))
        for bad, why in (({"remotion.comp": "Emphasis"}, "needs the word timings"),
                         ({"remotion.comp": "Emphasis", "remotion.words": "transcript"}, "needs the words to emphasise"),
                         ({"remotion.comp": "Emphasis", "remotion.words": "transcript", "remotion.emphasis_auto": "verbs"}, "numbers and / or names"),
                         ({"remotion.comp": "Emphasis", "remotion.words": "/nope.json", "remotion.emphasis_auto": "numbers"}, "existing file"),
                         ({"remotion.comp": "Emphasis", "remotion.words": "transcript", "remotion.emphasis": [{"text": "x", "style": "glow"}]}, "style"),
                         ({"remotion.comp": "Captioned", "remotion.words": "transcript"}, "belong to remotion.comp=Emphasis"),
                         ({"remotion.comp": "Captioned", "remotion.emphasis_auto": "numbers"}, "belong to remotion.comp=Emphasis")):
            with self.subTest(bad=bad):
                with self.assertRaises(EditRequirementError) as cm:
                    parse_remotion_requirements(dict(bad, **{"remotion.project": p}))
                self.assertIn(why, str(cm.exception))
        _check_requirement_keys({"remotion.comp": "Emphasis", "remotion.project": p, "remotion.words": "transcript", "remotion.emphasis_auto": "numbers"})


class AdapterTests(_Base):
    def setUp(self):
        super().setUp()
        self.ad = rf_adapter(self.tmp)
        self.src = fake_media(self.tmp, duration=10.0)
        self.proj = project(self.tmp)
        self.out = str(Path(self.tmp) / "ws" / "ops" / "m" / "talk_Emphasis.mp4")
        self.paths = {"in": self.src, "proj": self.proj, "out": self.out}
        self.wd = [{"text": "I", "start": 0.2, "end": 0.4}, {"text": " paid", "start": 0.4, "end": 0.8}, {"text": " 300", "start": 0.8, "end": 1.4}]

    def paths_for(self, comp):
        return dict(self.paths, out=str(Path(self.out).parent / f"talk_{comp}.mp4"))

    def op(self, **kw):
        a = {"input": "in", "project": "proj", "comp": "Emphasis", "output": "out"}
        a.update(kw)
        return Operation(id="o", tool="remotion-ffmpeg-skill/pipeline", args=a, inputs=["in"], outputs=["out"], kind="transform")

    def test_argv_and_the_files_the_agent_writes_only_when_it_runs(self):
        op = self.op(words_data=self.wd, emphasis_data=["300", {"text": "paid", "at": 0.5, "style": "pop"}], emphasis_auto="numbers,names")
        b = self.ad.build(op, self.paths)
        w, e = str(Path(self.out).parent / "emphasis.words.json"), str(Path(self.out).parent / "emphasis.words-to-emphasise.json")
        self.assertIn(f"--words={w}", b["argv"]); self.assertIn(f"--emphasis={e}", b["argv"]); self.assertIn("--emphasis-auto=numbers,names", b["argv"])
        self.assertIn("--comp=Emphasis", b["argv"])
        self.assertEqual(sorted(b["inline_files"]), sorted([w, e]))
        self.assertEqual(json.loads(b["inline_files"][w])[2], {"text": " 300", "start": 0.8, "end": 1.4}, "the engine's own spacing is kept")
        self.assertFalse(os.path.exists(w), "building writes nothing")
        self.ad.preview(op, self.paths)
        self.assertFalse(os.path.exists(w), "a preview writes nothing")
        r = self.ad.run(op, self.paths)
        self.assertTrue(r.ok, r.data)
        self.assertTrue(os.path.isfile(w) and os.path.isfile(e))
        [argv] = [json.loads(x)[1:] for x in Path(self.log).read_text(encoding="utf-8").splitlines() if json.loads(x)[0] == "pipeline"]
        self.assertTrue(f"--words={w}" in argv and "--emphasis-auto=numbers,names" in argv, argv)

    def test_the_users_files_by_path(self):
        wf = Path(self.tmp) / "motion" / "w.json"
        wf.write_text(json.dumps(self.wd), encoding="utf-8")
        b = self.ad.build(self.op(words="wf", emphasis_auto="names"), dict(self.paths, wf=str(wf)))
        self.assertIn(f"--words={wf}", b["argv"]); self.assertEqual(b["inline_files"], {})

    def test_refused_before_a_process(self):
        for kw, why in (({"emphasis_auto": "numbers"}, "exactly one of words"),
                        ({"words_data": self.wd}, "words to emphasise"),
                        ({"words_data": self.wd, "emphasis_auto": "verbs"}, "numbers"),
                        ({"words_data": self.wd, "emphasis_auto": "numbers", "emphasis": "x", "emphasis_data": ["a"]}, "not both"),
                        ({"words_data": [{"text": "a", "start": 1.0, "end": 0.5}], "emphasis_auto": "numbers"}, "ending after it starts"),
                        ({"words_data": [{"text": "a", "start": 1.0, "end": 1.5}, {"text": "b", "start": 0.2, "end": 0.4}], "emphasis_auto": "numbers"}, "in time order"),
                        ({"words_data": self.wd, "emphasis_data": [{"text": "a", "style": "glow"}]}, "style"),
                        ({"words_data": self.wd, "emphasis_data": [""]}, "empty"),
                        ({"words_data": self.wd, "emphasis_auto": "numbers", "comp": "Captioned"}, "only the Emphasis composition")):
            with self.subTest(kw=kw):
                with self.assertRaises(ToolError) as cm:
                    self.ad.build(self.op(**kw), self.paths_for(kw.get("comp", "Emphasis")))
                self.assertIn(why, str(cm.exception))
        self.assertFalse(Path(self.log).exists() and '"pipeline"' in Path(self.log).read_text(encoding="utf-8"), "nothing refused reached a process")

    def test_an_older_skill_without_the_options_is_refused_by_name(self):
        old = pinned_contract()
        for t in old["tools"]:
            if t["name"] == "pipeline":
                for k in ("words", "emphasis", "emphasis_auto"):
                    t["inputSchema"]["properties"].pop(k)
        self.ad.contract = old
        with self.assertRaises(ToolError) as cm:
            self.ad.build(self.op(words_data=self.wd, emphasis_auto="numbers"), self.paths)
        self.assertIn("0.21 and later", str(cm.exception))
        self.assertTrue(self.ad.build(self.op(comp="Captioned"), self.paths_for("Captioned"))["argv"], "the compositions of the older Skill are not affected")


class ExpandTests(unittest.TestCase):
    def test_the_pass_derives_emphasis_only_with_the_users_project(self):
        got = {r.key: r for r in ytp.expand(reqs({"edit.youtube_pass": True, "remotion.project": "/p"}), "")}
        self.assertEqual({k: v.value for k, v in got.items() if k.startswith("remotion.")}, {"remotion.comp": "Emphasis", "remotion.words": "transcript", "remotion.emphasis_auto": "numbers,names"})
        self.assertTrue(all(r.source.startswith("edit.youtube_pass: ") for k, r in got.items() if k.startswith("remotion.")))
        none = {r.key for r in ytp.expand(reqs({"edit.youtube_pass": True}), "")}
        self.assertFalse([k for k in none if k.startswith("remotion.")], "no project, no render: the agent never makes one")
        off = {r.key for r in ytp.expand(reqs({"edit.youtube_pass": True, "remotion.project": "/p", "edit.youtube_pass.emphasis": False}), "")}
        self.assertFalse([k for k in off if k.startswith("remotion.")])
        names = {r.key: r.value for r in ytp.expand(reqs({"edit.youtube_pass": True, "remotion.project": "/p", "edit.youtube_pass.emphasis": "names"}), "")}
        self.assertEqual(names["remotion.emphasis_auto"], "names")
        mine = {r.key for r in ytp.expand(reqs({"edit.youtube_pass": True, "remotion.project": "/p", "remotion.comp": "Titled"}), "")}
        self.assertNotIn("remotion.words", mine, "the user's composition wins")
        # a pass an AI read from the brief draws nothing on Remotion: a render is the user's own word
        ai = {r.key for r in ytp.expand(reqs({"edit.youtube_pass": True}, prov="AI_GENERATED") + reqs({"remotion.project": "/p"}), "")}
        self.assertFalse([k for k in ai if k.startswith("remotion.")])
        with self.assertRaises(ytp.YoutubePassError):
            ytp.expand(reqs({"edit.youtube_pass": True, "edit.youtube_pass.emphasis": "verbs"}), "")

    def test_wants_emphasis_asks_for_the_words_before_requirements_exist(self):
        self.assertTrue(ytp.wants_emphasis({"edit.youtube_pass": True, "remotion.project": "/p"}))
        self.assertTrue(ytp.wants_emphasis({"remotion.project": "/p"}, "YouTube風の編集で"))
        self.assertFalse(ytp.wants_emphasis({"edit.youtube_pass": True}))
        self.assertFalse(ytp.wants_emphasis({"remotion.project": "/p"}))
        self.assertFalse(ytp.wants_emphasis({"edit.youtube_pass": True, "remotion.project": "/p", "edit.youtube_pass.emphasis": False}))
        self.assertFalse(ytp.wants_emphasis({"edit.youtube_pass": True, "remotion.project": "/p", "remotion.comp": "Captioned"}))


class PlanTests(_Base):
    def plan(self, req=None, words=True, installed=True, text=""):
        svc = self.service()
        ir = svc.plan([self.media(words)], "youtube", request_text=text, user_requirements=dict({"remotion.project": project(self.tmp, installed)}, **(req or {})))
        return svc, ir

    def parts(self, ir):
        return {p["part"]: p for p in next(x for x in ir.doc["decisions"] if x["subject"] == "edit.youtube_pass")["params"]["parts"]}

    def test_the_pass_plans_the_emphasis_on_the_delivered_timeline(self):
        svc, ir = self.plan({"edit.youtube_pass": True})
        d = ir.doc
        self.assertEqual((d["plan"]["status"], svc.validate(ir).errors), ("REVIEW", []), d["plan"]["summary"])   # the render waits for the user's CONFIRM
        part = self.parts(ir)["emphasis_captions"]
        self.assertEqual(part["status"], "planned"); self.assertIn("CONFIRM", part["reason"])
        self.assertEqual(part["keys"], ["remotion.comp", "remotion.words", "remotion.emphasis_auto"])
        [dec] = [x for x in d["decisions"] if x["subject"] == "video.measured_motion"]
        self.assertEqual((dec["type"], dec["approval"]), ("TRANSFORM", "CONFIRM"))
        trim = next(op for op in d["video"]["operations"] if op["type"] == "video.trim")
        shift = trim["keep"][0][0]
        self.assertGreater(shift, 2.0, "the leading silence is cut")
        op = next(o for o in d["video"]["operations"] if o["type"] == "video.measured_motion")
        self.assertEqual((op["comp"], op["emphasis_auto"]), ("Emphasis", "numbers,names"))
        self.assertEqual(len(op["words_data"]), len(WORDS))
        self.assertEqual([w["text"] for w in op["words_data"]], [w[2] for w in WORDS], "the engine's own spacing")
        for got, want in zip(op["words_data"], WORDS):   # the words are where they are said on the trimmed picture
            self.assertAlmostEqual(got["start"], want[0] - shift, delta=0.002); self.assertAlmostEqual(got["end"], want[1] - shift, delta=0.002)
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "measured_motion")
        self.assertEqual((step["params"]["comp"], step["params"]["words_data"], step["params"]["emphasis_auto"]), ("Emphasis", f"{len(WORDS)} word(s)", "numbers,names"))
        # the decision lists the emphasis planned and the zoom and the effects as not planned with their reasons
        self.assertEqual({k: v["status"] for k, v in self.parts(ir).items()},
                         {"jump_cut": "planned", "punch_in": "not_planned", "emphasis_captions": "planned", "sound_effects": "not_asked", "end_screen_free": "nothing_to_guard"})

    def test_render_hands_the_agents_words_to_the_skill(self):
        svc, ir = self.plan({"edit.youtube_pass": True})
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p)
        self.assertNotEqual(out["status"], "COMPLETED")
        self.assertFalse(Path(self.log).exists() and '"pipeline"' in Path(self.log).read_text(encoding="utf-8"), "nothing is drawn before the approval")
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        [argv] = [json.loads(x)[1:] for x in Path(self.log).read_text(encoding="utf-8").splitlines() if json.loads(x)[0] == "pipeline"]
        self.assertIn("--comp=Emphasis", argv); self.assertIn("--emphasis-auto=numbers,names", argv)
        wf = next(a.split("=", 1)[1] for a in argv if a.startswith("--words="))
        written = json.loads(Path(wf).read_text(encoding="utf-8"))
        self.assertEqual(written, next(o for o in load_ir(p).doc["video"]["operations"] if o["type"] == "video.measured_motion")["words_data"])

    def test_without_the_project_or_with_the_switch_off_it_says_so(self):
        svc = self.service()
        ir = svc.plan([self.media()], "youtube", user_requirements={"edit.youtube_pass": True})
        part = self.parts(ir)["emphasis_captions"]
        self.assertEqual(part["status"], "not_planned"); self.assertIn("remotion.project", part["reason"])
        self.assertFalse([s for s in ir.doc["plan"]["steps"] if s["skill"] == "measured_motion"])
        _, off = self.plan({"edit.youtube_pass": True, "edit.youtube_pass.emphasis": False})
        self.assertEqual(self.parts(off)["emphasis_captions"]["status"], "not_asked")
        self.assertFalse([s for s in off.doc["plan"]["steps"] if s["skill"] == "measured_motion"])

    def test_no_word_times_blocks_never_guesses(self):
        _, ir = self.plan({"edit.youtube_pass": True}, words=False)
        [blk] = [x for x in ir.doc["decisions"] if x["subject"] == "video.measured_motion"]
        self.assertEqual(blk["type"], "BLOCK"); self.assertIn("never guessed", blk["reason"])
        self.assertFalse([s for s in ir.doc["plan"]["steps"] if s["skill"] == "measured_motion"])

    def test_a_project_that_is_not_installed_blocks(self):
        _, ir = self.plan({"edit.youtube_pass": True}, installed=False)
        [blk] = [x for x in ir.doc["decisions"] if x["subject"] == "video.measured_motion"]
        self.assertEqual(blk["type"], "BLOCK"); self.assertIn("npm install", blk["reason"])
        self.assertEqual(self.parts(ir)["emphasis_captions"]["status"], "blocked")

    def test_on_its_own_the_composition_takes_the_transcript_or_a_file(self):
        svc = self.service()
        ir = svc.plan([self.media()], "generic", user_requirements={"remotion.comp": "Emphasis", "remotion.project": project(self.tmp), "remotion.words": "transcript",
                                                                    "remotion.emphasis": ["Tokyo", {"text": "300", "style": "box"}]})
        self.assertEqual(svc.validate(ir).errors, [])
        op = next(o for o in ir.doc["video"]["operations"] if o["type"] == "video.measured_motion")
        self.assertEqual(op["emphasis_data"], ["Tokyo", {"text": "300", "style": "box"}])
        self.assertEqual(len(op["words_data"]), len(WORDS))


if __name__ == "__main__":
    unittest.main()
