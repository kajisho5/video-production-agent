"""ADR-150 / ADR-151 / ADR-152 / ADR-153 (roadmap steps 18 and 19): the motion brief slots and a production with no source media.

The slots (agent/motion_brief.py): read from a brief in Japanese and English, checked against what the renderers' pinned contracts publish, an
unknown style / a missing duration / a kit named without its file as a question back. The production (agent/blank.py, Service.plan_blank): no input file,
the copy and the slots → one CONFIRM `video.blank_scene` and one step, made by hyperframes-skill (a style template stretched to the length and the copy,
then scene and render) or by remotion-ffmpeg-skill's `pipeline --blank`, and probed by the agent against the plan. Against fake checkouts
(tests/fake_hyperframes.py, tests/fake_remotion.py) and the fake media engine; the real engines are in tests/test_integration.py (BlankRealSkillTests).
No Node, Chromium or ffmpeg here."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_adapter import FakeAdapter, _read_fake  # noqa: E402
from fake_ai_provider import FakeAIProvider  # noqa: E402
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from test_html_layer import HfCaps, fake_checkout as hf_checkout, hf_adapter, hf_capabilities  # noqa: E402
from test_remotion import RfCaps, rf_adapter, rf_capabilities  # noqa: E402

from video_agent.agent import blank as blank_task  # noqa: E402
from video_agent.agent import motion_brief  # noqa: E402
from video_agent.agent.brief import parse_brief_blank  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.mcp_server import tool_argv  # noqa: E402
from video_agent.models import Operation  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import BRIEF_REQUIREMENT_KEYS, Service, _check_requirement_keys  # noqa: E402
from video_agent.tools.hyperframes.retime import card_bounds, loop_segments, retime_request  # noqa: E402
from video_agent.tools.hyperframes import PINNED_CONTRACT_PATH as HF_PIN  # noqa: E402
from video_agent.tools.remotion.adapter import PINNED_CONTRACT_PATH as RF_PIN, chapters_of, srt_of  # noqa: E402

MODES = ("FAKE_HF_MODE", "FAKE_HF_READY", "FAKE_HF_CALLS", "FAKE_HF_PIN", "VIDEO_AGENT_HYPERFRAMES_DIR", "FAKE_RF_MODE", "FAKE_RF_READY", "FAKE_RF_CALLS", "FAKE_RF_PIN",
         "VIDEO_AGENT_REMOTION_DIR")
DONE_WHEN = "ネオンで、120BPM、15秒、縦型"


def slots(text):
    cands, unmapped, qs = parse_brief_blank(text)
    return {c["key"]: c["value"] for c in cands}, unmapped, qs


class BlankEngine(FakeAdapter):
    """The fake media engine, probing what the fake renderers wrote (a self-describing file with its size, codec, pixel format and audio)."""

    def run(self, op, paths, timeout=None, dry_run=False, attempt=1):
        r = super().run(op, paths, timeout, dry_run, attempt)
        if op.tool.endswith("/probe") and r.ok:
            meta = _read_fake(op.args["inputs"][0])
            if meta and "width" in meta:
                r.data["video"].update(width=meta["width"], height=meta["height"], codec=meta["codec"], pix_fmt=meta["pix_fmt"])
                r.data["audio"] = {"codec": "aac", "channels": 2, "sample_rate": 48000} if meta.get("audio") else None
        return r


class BlankCaps(HfCaps):
    def __init__(self, hf, rf=None, **kw):
        super().__init__(hf, **kw)
        self.rf = rf or {}

    def resolve(self, refresh=False):
        out = super().resolve(refresh)
        out.update(self.rf)
        return out


def blank_service(tmp, hf=True, rf=False, engine=None):
    svc = pipeline_service(tmp, caps=BlankCaps(hf_capabilities(tmp) if hf else {}, rf_capabilities(tmp) if rf else {}), engine=engine or BlankEngine(), transcription=False)
    if hf:
        svc._adapter.register(hf_adapter(tmp))
    if rf:
        svc._adapter.register(rf_adapter(tmp))
    svc.adapter([])
    return svc


def write_copy(tmp, text="NEON NIGHT\tLive at 120 BPM\nDRIVE FAST\tno footage needed\nSEE YOU\n", name="lines.txt"):
    p = Path(tmp) / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


class SlotReadingTests(unittest.TestCase):
    """Step 19: every stated value goes to its slot; what is not stated is asked."""

    def test_done_when_sentence(self):
        got, unmapped, qs = slots(DONE_WHEN)
        self.assertEqual(got, {"motion.style": "neon", "motion.bpm": 120, "motion.duration": 15, "aspect": "9:16"})
        self.assertEqual((unmapped, qs), ([], []))

    def test_english_and_square_loop_alpha(self):
        got, _, qs = slots("A 10-second minimal title, 90 bpm, square, seamless loop, with alpha")
        self.assertEqual(got, {"motion.duration": 10, "motion.style": "minimal", "motion.bpm": 90, "aspect": "1:1", "loop": True, "alpha": True})
        self.assertEqual(qs, [])

    def test_unstated_duration_is_not_invented(self):
        got, _, qs = slots("ネオンで、縦型")
        self.assertNotIn("motion.duration", got)
        q = motion_brief.questions_for(got, True, True)
        self.assertEqual([x["slot"] for x in q], ["motion.duration"])

    def test_missing_style_and_copy_are_questions_too(self):
        q = motion_brief.questions_for({"motion.duration": 10}, True, False)
        self.assertEqual([x["slot"] for x in q], ["motion.style", "copy"])
        self.assertEqual(q[0]["choices"], list(motion_brief.hyperframes_styles()))

    def test_unknown_style_is_a_question_with_the_published_choices(self):
        got, _, qs = slots("レトロ風で15秒")
        self.assertNotIn("motion.style", got)
        self.assertEqual([q["slot"] for q in qs], ["motion.style"])
        self.assertEqual(qs[0]["choices"], list(motion_brief.union("styles")))

    def test_several_lengths_are_a_question(self):
        got, unmapped, qs = slots("15秒か30秒で")
        self.assertNotIn("motion.duration", got)
        self.assertEqual(qs[0]["slot"], "motion.duration")
        self.assertIn("not guessed", unmapped[0]["reason"])

    def test_kit_and_font_need_a_file_the_brief_cannot_give(self):
        _, _, qs = slots("ブランドキットとフォントを使って")
        self.assertEqual(sorted(q["slot"] for q in qs), ["brand.kit", "font"])
        self.assertTrue(all("--set" in q["answer_with"] for q in qs))
        self.assertFalse({"brand.kit", "font"} & set(motion_brief.BRIEF_SLOT_KEYS))

    def test_values_come_from_the_contracts(self):
        self.assertEqual(motion_brief.hyperframes_styles(), ("swiss", "minimal", "neon", "glitch", "corporate", "wafu"))
        self.assertEqual(motion_brief.remotion_styles(), ("swiss", "minimal", "neon", "glitch", "wafu", "corporate"))
        self.assertEqual(motion_brief.remotion_aspects(), ("16:9", "9:16", "1:1", "4:5", "4:3"))
        self.assertEqual(motion_brief.ASPECT_SIZES["9:16"], (1080, 1920))
        self.assertEqual(motion_brief.ASPECT_SIZES["1:1"], (1080, 1080))

    def test_values_outside_the_contract_are_refused(self):
        for bad, why in (({"motion.style": "news"}, "one of swiss"), ({"motion.duration": 0}, "from 1 to 600"), ({"motion.duration": "x"}, "number of seconds"),
                         ({"motion.bpm": 30}, "from 60 to 180"), ({"aspect": "21:9"}, "aspect must be one of"), ({"loop": "maybe"}, "switch"), ({"alpha": 2}, "switch"),
                         ({"brand.kit": "/nope/kit.json"}, "not found"), ({"font": "/nope/f.otf"}, "not found")):
            with self.assertRaises(EditRequirementError, msg=str(bad)) as cm:
                _check_requirement_keys(bad, blank=True)
            self.assertIn(why, str(cm.exception))

    def test_aspect_is_narrowed_to_the_engine(self):
        motion_brief.parse_slots({"aspect": "4:5"}, "remotion")
        with self.assertRaises(EditRequirementError):
            motion_brief.parse_slots({"aspect": "4:5"}, "hyperframes")
        with self.assertRaises(EditRequirementError):
            motion_brief.parse_style({"motion.style": "news"}, "hyperframes")

    def test_slots_are_refused_with_footage_and_motion_style_keeps_its_meaning(self):
        for k, v in (("motion.duration", 15), ("motion.bpm", 120), ("aspect", "9:16"), ("loop", True), ("alpha", True)):
            with self.assertRaises(EditRequirementError) as cm:
                _check_requirement_keys({k: v})
            self.assertIn("no source media", str(cm.exception))
        _check_requirement_keys({"motion.style": "news"})   # motion-graphics-skill's preset (ADR-102), unchanged with footage
        with self.assertRaises(EditRequirementError):
            _check_requirement_keys({"motion.style": "news"}, blank=True)   # not a preset hyperframes-skill / remotion-ffmpeg-skill publish
        with self.assertRaises(EditRequirementError):
            _check_requirement_keys({"aspectx": 1}, blank=True)

    def test_a_media_brief_is_unchanged(self):
        self.assertFalse({"motion.duration", "motion.bpm", "aspect", "loop", "alpha", "brand.kit", "font"} & BRIEF_REQUIREMENT_KEYS)
        rec = Service(workspace=tempfile.mkdtemp()).extract_brief("60 s vertical, captions")
        self.assertEqual({a["key"] for a in rec["accepted"]}, {"edit.fit", "subtitle"})
        self.assertNotIn("questions", rec)

    def test_extract_blank_brief_validates_and_returns_questions(self):
        svc = Service(workspace=tempfile.mkdtemp())
        rec = svc.extract_brief("ニュース風で10秒、縦型", blank=True)
        self.assertEqual({a["key"]: a["value"] for a in rec["accepted"]}, {"motion.duration": 10, "aspect": "9:16"})
        self.assertEqual([r["key"] for r in rec["refused"]], ["motion.style"])
        self.assertEqual([q["slot"] for q in rec["questions"]], ["motion.style"])
        self.assertIn("swiss", rec["questions"][0]["question"])

    def test_an_ai_reading_is_checked_like_the_rules(self):
        ai = FakeAIProvider(brief_requirements=[{"key": "motion.style", "value": "retro", "phrase": "retro", "confidence": 0.9},
                                                {"key": "motion.duration", "value": 12, "phrase": "12 s", "confidence": 0.9},
                                                {"key": "edit.fit", "value": "9:16", "phrase": "retro", "confidence": 0.9}])
        svc = Service(workspace=tempfile.mkdtemp())
        svc.provider = ai
        rec = svc.extract_brief("retro 12 s", blank=True)
        self.assertEqual(rec["method"], "ai")
        self.assertEqual({a["key"]: a["value"] for a in rec["accepted"]}, {"motion.duration": 12})
        self.assertEqual(sorted(r["key"] for r in rec["refused"]), ["edit.fit", "motion.style"])   # edit.fit is not an allowed slot of this brief
        self.assertEqual([q["slot"] for q in rec["questions"]], ["motion.style"])
        self.assertEqual(sorted(ai.requests[0].context["allowed_keys"]), sorted(motion_brief.BRIEF_SLOT_KEYS))


class CopyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_text_lines_and_tab_subtitles(self):
        cards = blank_task.read_copy(write_copy(self.tmp, "A\tsub a\n\nB\n"))
        self.assertEqual(cards, [{"title": "A", "subtitle": "sub a"}, {"title": "B"}])

    def test_csv_with_and_without_header(self):
        self.assertEqual(blank_task.read_copy(write_copy(self.tmp, "title,subtitle\nA,s\nB,\n", "a.csv")), [{"title": "A", "subtitle": "s"}, {"title": "B"}])
        self.assertEqual(blank_task.read_copy(write_copy(self.tmp, "A,s\n\"B, C\"\n", "b.csv")), [{"title": "A", "subtitle": "s"}, {"title": "B, C"}])
        self.assertEqual(blank_task.read_copy(write_copy(self.tmp, "タイトル,サブタイトル\nこんにちは,よろしく\n", "c.csv")), [{"title": "こんにちは", "subtitle": "よろしく"}])

    def test_refusals(self):
        for text, name, why in (("", "e.txt", "no text"), ("x" * 41, "l.txt", "at most 40"), ("a\t" + "y" * 61, "s.txt", "at most 40"), ("\n".join("l%d" % i for i in range(31)), "m.txt", "at most 30")):
            with self.assertRaises(EditRequirementError, msg=name) as cm:
                blank_task.read_copy(write_copy(self.tmp, text, name))
            self.assertIn(why, str(cm.exception))
        with self.assertRaises(EditRequirementError):
            blank_task.read_copy(str(Path(self.tmp) / "nope.txt"))

    def test_cjk_is_noticed(self):
        self.assertTrue(blank_task.has_cjk([{"title": "夜のドライブ"}]))
        self.assertFalse(blank_task.has_cjk([{"title": "Night drive"}]))


class RetimeTests(unittest.TestCase):
    def template(self):
        return {"scene_version": 1, "id": "style-neon", "width": 1080, "height": 1920, "duration": 4, "fps": 30, "beat": {"bpm": 120},
                "layers": [{"type": "pattern", "id": "stripes", "start": 0, "duration": 4, "speed": 0.5}, {"type": "shape", "id": "frame", "start": 0, "duration": 4},
                           {"type": "text", "id": "title", "start": 0.5, "duration": 3.5, "text": "T", "transition_in": {"type": "words", "duration": 0.4, "stagger": 0.5}},
                           {"type": "text", "id": "subtitle", "start": 2, "duration": 2, "text": "S", "transition_in": {"type": "fade", "duration": 0.5}}]}

    def test_bounds_lie_on_the_beat_grid(self):
        b = card_bounds(15, 3, 120)
        self.assertEqual(b, [0.0, 5.0, 10.0, 15.0])
        self.assertEqual(card_bounds(10, 3, 100)[0:1] + [card_bounds(10, 3, 100)[-1]], [0.0, 10.0])
        for x in card_bounds(10, 3, 100)[1:-1]:
            self.assertAlmostEqual(x / 0.6, round(x / 0.6), places=4)
        with self.assertRaises(ValueError):
            card_bounds(3, 5, 120)

    def test_the_request_is_stretched_and_the_copy_copied(self):
        out = retime_request(self.template(), 15, [{"title": "A", "subtitle": "a"}, {"title": "B", "subtitle": "b"}, {"title": "C"}], 120)
        self.assertEqual(out["duration"], 15)
        by = {l["id"]: l for l in out["layers"]}
        self.assertEqual((by["stripes"]["duration"], by["frame"]["duration"]), (15.0, 15.0))   # they ran to the template's end, now to the new end
        self.assertEqual([k for k in by if k.startswith("title")], ["title_1", "title_2", "title_3"])
        self.assertNotIn("subtitle_3", by)   # a card with no subtitle has no subtitle layer
        self.assertEqual((by["title_2"]["start"], by["title_2"]["duration"], by["title_2"]["text"]), (5.5, 4.5, "B"))
        self.assertEqual((by["subtitle_2"]["start"], by["subtitle_2"]["duration"]), (7.0, 3.0))
        self.assertEqual(self.template()["duration"], 4)   # the template's own request is not edited in place

    def test_one_card_keeps_the_template_ids_and_music_is_an_audio_layer(self):
        out = retime_request(self.template(), 8, [{"title": "A", "subtitle": "a"}], 120, music="/m/bgm.wav", music_seconds=30.0)
        ids = [l["id"] for l in out["layers"]]
        self.assertEqual(ids, ["stripes", "frame", "title", "subtitle", "music"])
        audio = out["layers"][-1]
        self.assertEqual((audio["type"], audio["start"], audio["duration"], audio["src"]), ("audio", 0, 8, "/m/bgm.wav"))

    def test_an_unfit_template_or_card_is_refused_with_the_reason(self):
        bad = self.template()
        bad["layers"] = [l for l in bad["layers"] if l["id"] != "title"]
        with self.assertRaises(ValueError):
            retime_request(bad, 8, [{"title": "A"}])
        with self.assertRaises(ValueError):
            retime_request(self.template(), 4, [{"title": str(i)} for i in range(5)], 120)

    def test_loop_segments_are_whole_pattern_cycles_after_the_intro(self):
        out = retime_request(self.template(), 8, [{"title": "NEON NIGHT", "subtitle": "x"}], 120)
        seg = loop_segments(out, 120)
        self.assertAlmostEqual(seg["in"] + seg["loop"] + seg["out"], 8.0, places=6)
        self.assertAlmostEqual(seg["loop"] % 2.0, 0.0, places=6)   # the stripes' cycle is 1 / speed = 2 s
        self.assertGreaterEqual(seg["in"], 2.5)                    # every layer has started and entered
        with self.assertRaises(ValueError):
            loop_segments(retime_request(self.template(), 4, [{"title": "A", "subtitle": "x"}], 120), 120)


class HyperframesBlankTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        for k in MODES:
            os.environ.pop(k, None)
        os.environ["FAKE_HF_PIN"], os.environ["FAKE_RF_PIN"] = str(HF_PIN), str(RF_PIN)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in MODES])

    def reqs(self, **extra):
        return dict({"motion.duration": 15, "motion.style": "neon", "motion.bpm": 120, "aspect": "9:16"}, **extra)

    def plan(self, svc=None, copy=None, **kw):
        svc = svc or blank_service(self.tmp)
        ir = svc.plan_blank("", self.reqs(**kw.pop("reqs", {})), copy=copy or write_copy(self.tmp), **kw)
        return svc, ir

    def render(self, svc, ir, name="blank"):
        path = str(Path(svc.workspace) / "plans" / f"{name}.blank.project.json")
        save_ir(ir, path)
        return path, svc.render(load_ir(path), path, approve=["all"])

    def test_plan_is_one_confirm_step_with_no_input(self):
        svc, ir = self.plan()
        d = ir.doc
        self.assertEqual(d["project"]["kind"], "blank")
        self.assertEqual([s["skill"] for s in d["plan"]["steps"]], ["html_scene_render"])
        self.assertEqual(d["plan"]["steps"][0]["tool"], "hyperframes-skill/render")
        dec = next(x for x in d["decisions"] if x["subject"] == "video.blank_scene")
        self.assertEqual((dec["type"], dec["approval"], dec["risk"]), ("TRANSFORM", "CONFIRM", "MEDIUM"))
        self.assertEqual(d["assets"], {})
        spec = d["execution"]["blank"]
        self.assertEqual((spec["width"], spec["height"], spec["duration"], spec["codec"], spec["engine"]), (1080, 1920, 15.0, "h264", "hyperframes"))
        self.assertEqual(spec["template"], "style-neon")
        self.assertEqual(spec["values"], {"title": "NEON NIGHT", "aspect": "portrait", "subtitle": "Live at 120 BPM", "bpm": 120})
        self.assertEqual(len(spec["cards"]), 3)
        self.assertTrue(svc.validate(ir).ok, svc.validate(ir).errors)
        self.assertIn("15 s, 9:16 (1080x1920)", d["plan"]["summary"][0])

    def test_nothing_is_rendered_before_the_approval(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        svc, ir = self.plan()
        path = str(Path(svc.workspace) / "plans" / "b.blank.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path)
        self.assertEqual(out["status"], "WAITING_FOR_APPROVAL")
        self.assertFalse(calls.exists() and "render" in calls.read_text(encoding="utf-8"))

    def test_render_makes_the_clip_and_the_agent_probes_it(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        svc, ir = self.plan()
        path, out = self.render(svc, ir)
        self.assertEqual(out["status"], "COMPLETED", out)
        rec = out["blank"]
        self.assertTrue(rec["probe"]["matches_plan"], rec["probe"])
        self.assertEqual((rec["probe"]["video"]["width"], rec["probe"]["video"]["height"], rec["probe"]["facts"]["duration"]), (1080, 1920, 15))
        art = out["artifacts"][0]
        self.assertEqual((art["type"], art["stage"], art["qa_status"], art["logical_name"]), ("MASTER", "candidate", "PASS", "blank_scene"))
        tools = [json.loads(l)[0] for l in calls.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([t for t in tools if t in ("template", "scene", "render")], ["template", "scene", "render"])
        render_argv = [json.loads(l) for l in calls.read_text(encoding="utf-8").splitlines() if json.loads(l)[0] == "render"][0]
        self.assertIn("--codec=h264", render_argv)
        self.assertNotIn("--segments", render_argv)
        saved = load_ir(path).doc["execution"]["blank_result"]
        self.assertEqual(saved["skill_result"]["beat_lock"]["bpm"], 120)
        self.assertEqual(saved["skill_result"]["cards"], 3)
        request = json.loads(Path(saved["output"]).parent.joinpath("blank_scene.request.json").read_text(encoding="utf-8"))
        self.assertEqual((request["duration"], request["width"], request["height"]), (15, 1080, 1920))
        self.assertEqual([l["id"] for l in request["layers"] if l["type"] == "text"], ["title_1", "subtitle_1", "title_2", "subtitle_2", "title_3"])

    def test_the_probe_can_disagree_with_the_plan(self):
        class Short(BlankEngine):
            def run(self, op, paths, timeout=None, dry_run=False, attempt=1):
                r = super().run(op, paths, timeout, dry_run, attempt)
                if op.tool.endswith("/probe") and r.ok and _read_fake(op.args["inputs"][0]).get("width"):
                    r.data["duration"] = 9.0
                    r.data["video"]["width"] = 1920
                return r
        svc = blank_service(self.tmp, engine=Short())
        svc, ir = self.plan(svc)
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "REVIEW")
        why = out["blank"]["probe"]["problems"]
        self.assertTrue(any("size 1920x1920" in w or "1920x" in w for w in why) and any("9.000 s is not the planned 15 s" in w for w in why), why)
        art = out["artifacts"][0]
        self.assertEqual((art["stage"], art["qa_status"]), ("working", "FAIL"))

    def test_alpha_is_prores_with_a_transparent_stage(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        svc, ir = self.plan(reqs={"alpha": True})
        spec = ir.doc["execution"]["blank"]
        self.assertEqual((spec["codec"], spec["alpha"], spec["values"]["background"]), ("prores", True, "transparent"))
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertTrue(out["blank"]["output"].endswith(".mov"))
        self.assertEqual(out["blank"]["probe"]["video"]["pix_fmt"], "yuva444p12le")

    def test_alpha_without_an_alpha_plane_is_refused_by_the_agent(self):
        os.environ["FAKE_HF_MODE"] = "noalpha"
        svc, ir = self.plan(reqs={"alpha": True})
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "FAILED")
        self.assertIn("alpha was asked for", json.dumps(out["blank"]["error"]))

    def test_music_is_an_audio_layer_and_must_be_long_enough(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        music = fake_media(self.tmp, "bgm.wav", duration=30.0, video=False)
        svc, ir = self.plan(music=music)
        self.assertEqual(len(ir.doc["assets"]), 1)
        self.assertEqual(ir.doc["execution"]["blank"]["music_seconds"], 30.0)
        self.assertTrue(ir.doc["analysis"]["observations"])
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertTrue(out["blank"]["probe"]["matches_plan"])
        short = fake_media(self.tmp, "short.wav", duration=5.0, video=False)
        with self.assertRaises(EditRequirementError) as cm:
            self.plan(music=short)
        self.assertIn("at least as long", str(cm.exception))

    def test_loop_asks_for_segments_and_the_seam_is_measured(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        svc, ir = self.plan(copy=write_copy(self.tmp, "NEON NIGHT\tx\n", "one.txt"), reqs={"loop": True, "motion.duration": 8})
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "COMPLETED", out)
        argv = [json.loads(l) for l in calls.read_text(encoding="utf-8").splitlines() if json.loads(l)[0] == "render"][0]
        self.assertIn("--segments", argv)
        os.environ["FAKE_HF_MODE"] = "seam"
        svc2, ir2 = self.plan(blank_service(self.tmp), copy=write_copy(self.tmp, "NEON NIGHT\tx\n", "one.txt"), reqs={"loop": True, "motion.duration": 8})
        _, out2 = self.render(svc2, ir2, "seam")
        self.assertEqual(out2["status"], "FAILED")
        self.assertIn("loop seam is not clean", json.dumps(out2["blank"]["error"]))

    def test_the_skills_refusal_is_the_reason(self):
        os.environ["FAKE_HF_MODE"] = "scenefail"
        svc, ir = self.plan()
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "FAILED")
        self.assertIn("starts inside the loop segment", json.dumps(out["blank"]["error"]))
        self.assertEqual(out["error"]["error_class"], "engine")   # the Skill refused what the agent made of the template: ADR-140 maps INVALID_ARGS there

    def test_kit_and_font_go_to_the_template(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_HF_CALLS"] = str(calls)
        kit, font = Path(self.tmp) / "src" / "kit.json", Path(self.tmp) / "src" / "f.otf"
        kit.parent.mkdir(parents=True, exist_ok=True)
        kit.write_text("{}", encoding="utf-8")
        font.write_bytes(b"x")
        svc, ir = self.plan(reqs={"brand.kit": str(kit), "font": str(font)})
        _, out = self.render(svc, ir)
        self.assertEqual(out["status"], "COMPLETED", out)
        targv = [json.loads(l) for l in calls.read_text(encoding="utf-8").splitlines() if json.loads(l)[0] == "template"][0]
        self.assertIn(f"--kit={kit}", targv)
        self.assertIn(f"--font={font}", targv)

    def test_cjk_copy_without_a_font_is_warned(self):
        svc, ir = self.plan(copy=write_copy(self.tmp, "夜のドライブ\tネオンの街\n", "ja.txt"))
        self.assertTrue(any("Japanese" in w for w in ir.doc["analysis"]["warnings"]))

    def test_questions_instead_of_guesses(self):
        svc = blank_service(self.tmp)
        with self.assertRaises(blank_task.NeedsAnswers) as cm:
            svc.plan_blank("ネオンで、縦型", {}, copy=write_copy(self.tmp))
        self.assertEqual([q["slot"] for q in cm.exception.questions], ["motion.duration"])
        with self.assertRaises(blank_task.NeedsAnswers) as cm:
            svc.plan_blank("レトロ風で15秒", {}, copy=write_copy(self.tmp))
        self.assertEqual([q["slot"] for q in cm.exception.questions], ["motion.style"])   # asked once, with the contracts' choices
        self.assertEqual(cm.exception.questions[0]["choices"], list(motion_brief.hyperframes_styles()))
        with self.assertRaises(blank_task.NeedsAnswers) as cm:
            svc.plan_blank("15秒、ネオンで", {})
        self.assertEqual([q["slot"] for q in cm.exception.questions], ["copy"])
        with self.assertRaises(blank_task.NeedsAnswers) as cm:
            svc.plan_blank("ネオンで15秒、ブランドキットで", {}, copy=write_copy(self.tmp))
        self.assertEqual([q["slot"] for q in cm.exception.questions], ["brand.kit"])
        self.assertFalse((Path(svc.workspace) / "plans").exists() and list((Path(svc.workspace) / "plans").glob("*")))   # nothing was written

    def test_an_answer_in_set_closes_the_question(self):
        svc = blank_service(self.tmp)
        ir = svc.plan_blank("レトロ風で15秒、縦型", {"motion.style": "swiss"}, copy=write_copy(self.tmp))
        self.assertEqual(ir.doc["execution"]["blank"]["style"], "swiss")

    def test_the_brief_is_the_request_text_and_explicit_set_wins(self):
        svc = blank_service(self.tmp)
        ir = svc.plan_blank(DONE_WHEN, {"motion.duration": 20}, copy=write_copy(self.tmp))
        spec = ir.doc["execution"]["blank"]
        self.assertEqual((spec["duration"], spec["style"], spec["bpm"], spec["aspect"]), (20.0, "neon", 120, "9:16"))
        brief = ir.doc["request"]["args"]["brief"]
        self.assertEqual([o["key"] for o in brief["overridden"]], ["motion.duration"])
        self.assertEqual(next(r for r in ir.doc["requirements"] if r["key"] == "motion.style")["provenance"], "USER")

    def test_an_ai_reading_makes_the_decision_confirm_and_is_never_the_users_word(self):
        ai = FakeAIProvider(brief_requirements=[{"key": "motion.duration", "value": 12, "phrase": "12 s", "confidence": 0.9}, {"key": "motion.style", "value": "wafu", "phrase": "wafu", "confidence": 0.9}])
        svc = blank_service(self.tmp)
        svc.provider = ai
        ir = svc.plan_blank("", {}, copy=write_copy(self.tmp), brief="wafu 12 s")
        self.assertEqual(next(r for r in ir.doc["requirements"] if r["key"] == "motion.style")["provenance"], "AI_GENERATED")
        self.assertEqual(next(x for x in ir.doc["decisions"] if x["subject"] == "video.blank_scene")["approval"], "CONFIRM")

    def test_without_hyperframes_the_plan_is_blocked_and_names_it(self):
        svc = blank_service(self.tmp, hf=False)
        _, ir = self.plan(svc)
        self.assertEqual(ir.doc["plan"]["steps"][0]["tool"], None)
        blocks = [x for x in ir.doc["decisions"] if x["approval"] == "BLOCK"]
        self.assertTrue(blocks and "hyperframes-skill" in blocks[0]["reason"])
        h = svc.handoffs(ir)
        self.assertEqual(h[0]["provided_by"], ["hyperframes-skill"])
        self.assertEqual(h[0]["contract"]["tool"], "hyperframes-skill/render")
        self.assertEqual(h[0]["contract"]["args"]["codec"], "h264")
        _, out = self.render(svc, ir)
        self.assertIn(out["status"], ("FAILED", "BLOCKED"))   # nothing ran: validation names the step with no tool, like every handed-off step
        self.assertNotIn("blank", out)

    def test_an_old_skill_without_style_templates_is_blocked(self):
        svc = blank_service(self.tmp)
        ad = svc.adapter([]).adapter_for("hyperframes-skill/render")
        ad.version = "0.14.0"
        _, ir = self.plan(svc)
        self.assertIsNone(ir.doc["plan"]["steps"][0]["tool"])
        self.assertIn("no style templates", [x for x in ir.doc["decisions"] if x["approval"] == "BLOCK"][0]["reason"])

    def test_dry_run_and_preflight_and_validate(self):
        svc, ir = self.plan()
        dr = svc.dry_run(ir)
        self.assertEqual(dr["operations"][0]["tool"], "hyperframes-skill/render")
        self.assertEqual([c.split()[1] for c in dr["operations"][0]["command"]], ["template", "scene", "render"])
        pf = svc.preflight(ir)
        self.assertTrue(pf["ok"], pf)
        self.assertEqual(pf["estimates"]["frames"], 450)
        bad = load_ir_copy(ir)
        bad.doc["execution"]["blank"]["width"] = 1081
        self.assertTrue(any("not the size of aspect" in e for e in svc.validate(bad).errors))
        bad = load_ir_copy(ir)
        bad.doc["execution"]["blank"]["music"] = "/etc/passwd"
        self.assertTrue(any("outside the allowed input roots" in e for e in svc.validate(bad).errors))

    def test_a_blank_plan_is_not_revised(self):
        svc, ir = self.plan()
        path = str(Path(svc.workspace) / "plans" / "r.blank.project.json")
        save_ir(ir, path)
        with self.assertRaises(ValueError):
            svc.revise(load_ir(path), path, feedback="faster")

    def test_the_old_job_switch_points_to_the_new_path(self):
        with self.assertRaises(EditRequirementError) as cm:
            _check_requirement_keys({"job.html_scene_render": True})
        self.assertIn("a clip from nothing is implemented", str(cm.exception))
        self.assertIn("plan with no input file", str(cm.exception))

    def test_mcp_plan_with_no_inputs(self):
        argv = tool_argv("plan", {"copy": "/x/lines.txt", "request": DONE_WHEN, "name": "pv", "ai_brief": False, "set": {"loop": True}}, self.tmp)
        self.assertEqual(argv[0], "plan")
        self.assertIn("--copy=/x/lines.txt", argv)
        self.assertEqual(argv[argv.index("--") + 1:], [])
        with self.assertRaises(ValueError):
            tool_argv("plan", {"copy": "/x/lines.txt", "request": DONE_WHEN}, self.tmp)   # a name is needed: the plan's path must be known before it is written
        with self.assertRaises(ValueError):
            tool_argv("plan", {"inputs": ["/a.mp4"], "copy": "/x/lines.txt"}, self.tmp)
        self.assertIn("--blank", tool_argv("brief", {"text": DONE_WHEN, "blank": True}, self.tmp))


def load_ir_copy(ir):
    from video_agent.project import ProjectIR
    return ProjectIR(json.loads(json.dumps(ir.doc)))


class RemotionBlankTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        for k in MODES:
            os.environ.pop(k, None)
        os.environ["FAKE_HF_PIN"], os.environ["FAKE_RF_PIN"] = str(HF_PIN), str(RF_PIN)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in MODES])
        self.project = Path(self.tmp) / "motion" / "proj"
        (self.project / "node_modules" / "remotion").mkdir(parents=True)
        (self.project / "package.json").write_text("{}", encoding="utf-8")
        (self.project / "node_modules" / "remotion" / "package.json").write_text("{}", encoding="utf-8")

    def plan(self, svc, **req):
        reqs = dict({"motion.duration": 6, "aspect": "9:16", "remotion.comp": "Captioned", "remotion.project": str(self.project)}, **req)
        return svc.plan_blank("", reqs, copy=write_copy(self.tmp, "ONE\tuno\nTWO\tdos\nTHREE\n"))

    def test_remotion_plans_a_blank_pipeline_when_the_user_names_its_project(self):
        svc = blank_service(self.tmp, hf=False, rf=True)
        ir = self.plan(svc)
        spec = ir.doc["execution"]["blank"]
        self.assertEqual((spec["engine"], spec["comp"], spec["size"], spec["codec"]), ("remotion", "Captioned", "1080x1920", "h264"))
        self.assertEqual(ir.doc["plan"]["steps"][0]["skill"], "measured_motion")
        self.assertEqual(ir.doc["plan"]["steps"][0]["tool"], "remotion-ffmpeg-skill/pipeline")
        self.assertNotIn("style", spec and {k: v for k, v in spec.items() if v is not None and k == "template"})
        self.assertTrue(svc.validate(ir).ok, svc.validate(ir).errors)

    def test_render_runs_pipeline_blank_and_the_agent_probes_the_file(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_RF_CALLS"] = str(calls)
        svc = blank_service(self.tmp, hf=False, rf=True)
        ir = self.plan(svc, **{"motion.style": "neon"})
        path = str(Path(svc.workspace) / "plans" / "rm.blank.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        argv = json.loads(calls.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(argv[0], "pipeline")
        for a in ("--blank=6", "--size=1080x1920", "--comp=Captioned", "--style=neon"):
            self.assertIn(a, argv)
        self.assertFalse([a for a in argv[1:] if not a.startswith("--")], "no input file is given")
        cues = Path([a for a in argv if a.startswith("--captions=")][0].split("=", 1)[1]).read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:02,000\nONE\nuno", cues)
        self.assertEqual((out["blank"]["probe"]["video"]["width"], out["blank"]["probe"]["video"]["height"], out["blank"]["probe"]["facts"]["duration"]), (1080, 1920, 6))
        self.assertEqual(out["artifacts"][0]["qa_status"], "PASS")

    def test_titled_takes_chapters(self):
        calls = Path(self.tmp) / "calls.jsonl"
        os.environ["FAKE_RF_CALLS"] = str(calls)
        svc = blank_service(self.tmp, hf=False, rf=True)
        ir = self.plan(svc, **{"remotion.comp": "Titled"})
        path = str(Path(svc.workspace) / "plans" / "rt.blank.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        argv = json.loads(calls.read_text(encoding="utf-8").splitlines()[-1])
        chapters = Path([a for a in argv if a.startswith("--chapters=")][0].split("=", 1)[1]).read_text(encoding="utf-8")
        self.assertEqual(chapters, "0:00 ONE\n0:02 TWO\n0:04 THREE\n")

    def test_refusals_say_why(self):
        svc = blank_service(self.tmp, hf=False, rf=True)
        for extra, why in (({"remotion.comp": "BeatMontage"}, "must be one of Captioned, Titled"), ({"alpha": True}, "alpha"), ({"loop": True}, "loop"),
                           ({"motion.bpm": 120}, "measured from its music"), ({"remotion.captions": str(self.project / "package.json")}, "come from the copy"), ({"aspect": "21:9"}, "aspect must be one of")):
            with self.assertRaises(EditRequirementError, msg=str(extra)) as cm:
                self.plan(svc, **extra)
            self.assertIn(why, str(cm.exception))
        with self.assertRaises(EditRequirementError):
            svc.plan_blank("", {"motion.duration": 6, "remotion.comp": "Captioned", "remotion.project": "/no/project"}, copy=write_copy(self.tmp))

    def test_remotion_aspects_hyperframes_does_not_have(self):
        svc = blank_service(self.tmp, hf=False, rf=True)
        ir = self.plan(svc, aspect="4:5")
        self.assertEqual(ir.doc["execution"]["blank"]["size"], "1080x1350")

    def test_cue_files(self):
        cards = [{"title": "A", "subtitle": "a"}, {"title": "B"}]
        self.assertEqual(srt_of(cards, 4), "1\n00:00:00,000 --> 00:00:02,000\nA\na\n\n2\n00:00:02,000 --> 00:00:04,000\nB\n")
        self.assertEqual(chapters_of(cards, 4), "0:00 A\n0:02 B\n")

    def test_adapter_refuses_what_it_does_not_send(self):
        ad = rf_adapter(self.tmp)
        ws = ad.workspace
        base = {"comp": "Captioned", "project": str(self.project), "duration": 5, "size": "1080x1920", "cards": [{"title": "A"}]}
        for blank, why in (({**base, "comp": "Jumpcut"}, "cannot draw from nothing"), ({**base, "size": "1081x1920"}, "even sides"), ({**base, "duration": 0}, "1-600"),
                           ({**base, "cards": []}, "non-empty"), ({**base, "style": "retro"}, "is not one of the contract"), ({**base, "beats": True}, "give the music"),
                           ({**base, "extra": 1}, "unknown blank argument")):
            op = Operation(tool="remotion-ffmpeg-skill/pipeline", args={"blank": blank, "output": os.path.join(ws, "o", "blank_scene.mp4")}, inputs=[], outputs=["x"], id="op")
            r = ad.run(op, {})
            self.assertFalse(r.ok, blank)
            self.assertIn(why, r.stderr_tail)


class HyperframesAdapterBlankTests(unittest.TestCase):
    def setUp(self):
        for k in MODES:
            os.environ.pop(k, None)
        os.environ["FAKE_HF_PIN"], os.environ["FAKE_RF_PIN"] = str(HF_PIN), str(RF_PIN)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in MODES])
        self.ad = hf_adapter(self.tmp)
        self.out = os.path.join(self.ad.workspace, "o", "blank_scene.mp4")

    def op(self, **blank):
        b = {"template": "style-neon", "values": {"title": "A", "aspect": "portrait"}, "duration": 8, "cards": [{"title": "A", "subtitle": "a"}], "codec": "h264", "width": 1080, "height": 1920}
        b.update(blank)
        return Operation(tool="hyperframes-skill/render", args={"blank": b, "output": self.out}, inputs=[], outputs=["x"], id="op")

    def test_commands_are_argv_lists_of_template_scene_render(self):
        cmds = self.ad.preview(self.op(), {})
        self.assertEqual([c.split()[1] for c in cmds], ["template", "scene", "render"])
        self.assertIn("--codec=h264", cmds[2])
        self.assertNotIn("shell", " ".join(cmds))
        self.assertTrue(self.ad.run(self.op(), {}).ok)

    def test_refusals_before_any_process(self):
        for blank, why in (({"template": "title-card"}, "style templates"), ({"duration": 700}, "1-600"), ({"cards": []}, "non-empty"), ({"codec": "gif"}, "codec must be"),
                           ({"alpha": True}, "h264 has no alpha"), ({"loop": True, "music": "/x/a.wav"}, "cannot play through"), ({"bpm": 10}, "20-400"),
                           ({"kit": "/etc/passwd"}, "outside the allowed input roots"), ({"font": "/nope/f.otf"}, "outside the allowed"), ({"mystery": 1}, "unknown blank argument")):
            r = self.ad.run(self.op(**blank), {})
            self.assertFalse(r.ok, blank)
            self.assertIn(why, r.stderr_tail)

    def test_the_result_is_admitted_only_when_it_is_about_this_request(self):
        r = self.ad.run(self.op(width=1920), {})
        self.assertFalse(r.ok)
        self.assertIn("planned 1920x1920", r.stderr_tail)
        os.environ["FAKE_HF_MODE"] = "unverified"
        self.assertFalse(self.ad.run(self.op(), {}).ok)
        os.environ["FAKE_HF_MODE"] = "elsewhere"
        r = self.ad.run(self.op(), {})
        self.assertFalse(r.ok)
        self.assertIn("is not the planned", r.stderr_tail)

    def test_blank_problems_say_what_is_missing(self):
        self.assertEqual(self.ad.blank_problems(), [])
        self.ad.version = "0.13.0"
        self.assertIn("no style templates", self.ad.blank_problems()[0])


def _real_hf():
    from video_agent.tools.hyperframes import locate_hyperframes
    d = os.environ.get("VIDEO_AGENT_HYPERFRAMES_DIR")
    return locate_hyperframes(explicit=d) if d else None


@unittest.skipUnless(_real_hf() is not None and shutil.which("node"), "needs a hyperframes-skill checkout (VIDEO_AGENT_HYPERFRAMES_DIR) and Node")
class BlankRealSkillTests(unittest.TestCase):
    """The real hyperframes-skill (and, when VIDEO_AGENT_REMOTION_DIR + VIDEO_AGENT_REMOTION_PROJECT name an installed one, the real remotion-ffmpeg-skill):
    the numbers this repository holds about the style templates against the live `template --list`, and -- where the doctor finds a headless Chromium and
    ffmpeg-skill is there to probe -- a plan with no input file rendered and probed against 1080x1920."""

    @classmethod
    def setUpClass(cls):
        from video_agent.tools.hyperframes import HyperframesAdapter
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_blank_"))
        cls.ws = str(Path(cls.tmp) / "ws")
        os.makedirs(cls.ws)
        cls.ad = HyperframesAdapter(_real_hf(), workspace=cls.ws, allowed_inputs=[cls.tmp])
        cls.doc = cls.ad.doctor()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_the_live_skill_can_make_a_blank_production(self):
        self.assertEqual(self.ad.blank_problems(), [])

    def test_style_names_and_limits_are_the_live_templates(self):
        import subprocess
        out = subprocess.run(["node", str(_real_hf().root / "bin" / "hyperframes-skill.mjs"), "template", "--list", "--json"], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-300:])
        tpls = {t["name"]: t for t in json.loads(out.stdout)["templates"]}
        styles = sorted(n[len("style-"):] for n in tpls if n.startswith("style-"))
        self.assertEqual(sorted(motion_brief.hyperframes_styles()), styles)   # the contract's description and `--list` agree
        for n in styles:
            v = tpls[f"style-{n}"]["values"]
            self.assertEqual(sorted(v["aspect"]["options"]), sorted(blank_task.ASPECT_NAMES.values()), n)
            self.assertEqual((v["aspect"]["options"]["portrait"]["width"], v["aspect"]["options"]["portrait"]["height"]), motion_brief.ASPECT_SIZES["9:16"], n)
            self.assertEqual((v["aspect"]["options"]["square"]["width"], v["aspect"]["options"]["square"]["height"]), motion_brief.ASPECT_SIZES["1:1"], n)
            self.assertEqual((v["bpm"]["min"], v["bpm"]["max"]), motion_brief.BPM_RANGE, n)
            self.assertEqual((v["title"]["max_length"], v["subtitle"]["max_length"]), (blank_task.TITLE_MAX, blank_task.SUBTITLE_MAX), n)
            self.assertEqual({"title", "subtitle"} <= set(v), True)

    def _service(self):
        if self.doc["status"] != "ok":
            self.skipTest("hyperframes-skill's doctor: render is not usable here (" + "; ".join(self.doc.get("problems") or [])[:200] + ")")
        svc = Service(workspace=str(Path(self.tmp) / "plan_ws"))
        caps = svc.caps.resolve()
        if getattr(caps.get("hyperframes-skill:RENDER"), "status", None) != "AVAILABLE" or getattr(caps.get("ffmpeg-skill"), "status", None) != "AVAILABLE":
            self.skipTest("hyperframes-skill render or ffmpeg-skill (the probe) unavailable to the Service")
        return svc

    def test_plan_render_and_probe_a_vertical_neon_clip(self):
        svc = self._service()
        copy = write_copy(self.tmp, "NEON NIGHT\tLive at 120 BPM\nDRIVE FAST\n")
        ir = svc.plan_blank(DONE_WHEN.replace("15秒", "6秒"), {}, copy=copy)
        self.assertEqual((ir.doc["execution"]["blank"]["width"], ir.doc["execution"]["blank"]["height"], ir.doc["execution"]["blank"]["duration"]), (1080, 1920, 6.0))
        self.assertEqual(svc.validate(ir).errors, [])
        p = str(Path(self.tmp) / "plan.blank.project.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", json.dumps(out.get("blank"), default=str)[:1500])
        pr = out["blank"]["probe"]
        self.assertTrue(pr["matches_plan"], pr)
        self.assertEqual((pr["video"]["width"], pr["video"]["height"], pr["video"]["codec"], pr["video"]["nb_frames"]), (1080, 1920, "h264", 180))
        self.assertEqual(round(pr["facts"]["duration"], 3), 6.0)


@unittest.skipUnless(os.environ.get("VIDEO_AGENT_REMOTION_DIR") and os.environ.get("VIDEO_AGENT_REMOTION_PROJECT") and shutil.which("node"),
                     "needs a remotion-ffmpeg-skill checkout (VIDEO_AGENT_REMOTION_DIR) and an installed Remotion project (VIDEO_AGENT_REMOTION_PROJECT)")
class BlankRemotionRealSkillTests(unittest.TestCase):
    """The real remotion-ffmpeg-skill `pipeline --blank`: a Captioned composition drawn from the copy alone, probed against 1080x1920 and 5 s."""

    def test_captioned_from_nothing(self):
        tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_blank_rm_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        svc = Service(workspace=str(Path(tmp) / "ws"))
        if getattr(svc.caps.resolve().get("remotion-ffmpeg-skill:PIPELINE"), "status", None) != "AVAILABLE":
            self.skipTest("remotion-ffmpeg-skill's pipeline is not available to the Service")
        ir = svc.plan_blank("", {"motion.duration": 5, "aspect": "9:16", "motion.style": "neon", "remotion.comp": "Captioned", "remotion.project": os.environ["VIDEO_AGENT_REMOTION_PROJECT"]},
                            copy=write_copy(tmp, "ONE\tuno\nTWO\tdos\n"))
        p = str(Path(tmp) / "plan.blank.project.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", json.dumps(out.get("blank"), default=str)[:1500])
        pr = out["blank"]["probe"]
        self.assertTrue(pr["matches_plan"], pr)
        self.assertEqual((pr["video"]["width"], pr["video"]["height"], pr["video"]["nb_frames"]), (1080, 1920, 150))


if __name__ == "__main__":
    unittest.main()
