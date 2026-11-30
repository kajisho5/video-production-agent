"""ADR-161 (roadmap step 27): the opt-in YouTube editing pass. Planned parts come from existing Skill steps (the silence trims, the end-screen area kept free
with graphics); the parts whose Skill step is not in the pins are listed with the missing step and never faked. Fake engine + fakes only."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import PipelineCaps, clear_modes, fake_media, pipeline_service, plan_and_render  # noqa: E402
from test_unit import make_service  # noqa: E402
from video_agent.agent import youtube_pass as ytp  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.service import _check_requirement_keys  # noqa: E402


def reqs(d, prov="USER"):
    return [Requirement(key=k, value=v, provenance=prov, source="cli") for k, v in d.items()]


class ExpandTests(unittest.TestCase):
    def test_off_by_default_and_refinements_need_the_pass(self):
        self.assertEqual(ytp.expand(reqs({}), "please normalise the loudness"), [])
        self.assertEqual(ytp.expand(reqs({"edit.trim_leading_silence": True}), ""), [])
        for bad in ({"edit.youtube_pass.sfx": True}, {"edit.youtube_pass.end_screen": False}):
            with self.assertRaises(ytp.YoutubePassError) as cm:
                ytp.expand(reqs(bad), "")
            self.assertIn("ambiguous", str(cm.exception))
        for bad, msg in (({"edit.youtube_pass": "maybe"}, "true or false"), ({"edit.youtube_pass": True, "edit.youtube_pass.end_screen": "hide"}, "refuse or report")):
            with self.assertRaises(ytp.YoutubePassError) as cm:
                ytp.expand(reqs(bad), "")
            self.assertIn(msg, str(cm.exception))
        _check_requirement_keys({"edit.youtube_pass": True, "edit.youtube_pass.sfx": True, "edit.youtube_pass.end_screen": "report", "edit.youtube_pass.filler": True})

    def test_the_pass_derives_the_trims_and_the_users_keys_win(self):
        got = {r.key: r for r in ytp.expand(reqs({"edit.youtube_pass": True}), "")}
        self.assertEqual({k: v.value for k, v in got.items()}, {"edit.trim_leading_silence": True, "edit.trim_trailing_silence": True})
        self.assertTrue(all(r.source.startswith("edit.youtube_pass: ") and r.provenance == "USER" for r in got.values()))
        mine = {r.key: r for r in ytp.expand(reqs({"edit.youtube_pass": True, "edit.trim_leading_silence": False}), "")}
        self.assertEqual(list(mine), ["edit.trim_trailing_silence"])
        # a pass an AI read from the brief derives AI_GENERATED requirements, never the user's word
        ai = ytp.expand(reqs({"edit.youtube_pass": True}, prov="AI_GENERATED"), "")
        self.assertEqual({r.provenance for r in ai}, {"AI_GENERATED"})

    def test_phrases_turn_it_on_and_sound_effects_only_when_asked(self):
        on = {r.key: r.value for r in ytp.expand(reqs({}), "YouTube風の編集でお願いします")}
        self.assertIs(on[ytp.KEY], True); self.assertNotIn(ytp.SFX_KEY, on)
        sfx = {r.key: r.value for r in ytp.expand(reqs({}), "YouTube風の編集で、効果音も入れて")}
        self.assertIs(sfx[ytp.SFX_KEY], True)
        self.assertNotIn(ytp.SFX_KEY, {r.key for r in ytp.expand(reqs({}), "効果音を足したい")}, "sound effects alone do not switch the pass on")


class PlanTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = tempfile.mkdtemp()
        self.a = fake_media(self.tmp, "a.mp4")

    def _decision(self, ir):
        return next(x for x in ir.doc["decisions"] if x["subject"] == "edit.youtube_pass")

    def test_every_part_is_listed_with_its_reason_and_nothing_is_faked(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.a], "youtube", user_requirements={"edit.youtube_pass": True})
        self.assertEqual((ir.doc["plan"]["status"], svc.validate(ir).errors), ("APPROVED", []))
        dec = self._decision(ir)
        parts = {p["part"]: p for p in dec["params"]["parts"]}
        self.assertEqual(list(parts), ["jump_cut", "punch_in", "emphasis_captions", "sound_effects", "end_screen_free"])
        self.assertEqual({k: v["status"] for k, v in parts.items()},
                         {"jump_cut": "planned", "punch_in": "not_planned", "emphasis_captions": "not_planned", "sound_effects": "not_asked", "end_screen_free": "nothing_to_guard"})
        self.assertIn("which cannot run here", parts["punch_in"]["reason"]); self.assertIn("remotion.project", parts["emphasis_captions"]["reason"])   # ADR-179: no detection-skill here
        self.assertIn("detection-skill faces", parts["punch_in"]["reason"])
        self.assertIn("none planned", parts["sound_effects"]["reason"])
        self.assertEqual((dec["type"], dec["approval"]), ("KEEP", "AUTO"))
        for p in parts.values():
            self.assertIn(p["reason"], dec["reason"])
        # the derived trims are recorded in the plan's requirements with the pass and the reason as their source
        recorded = {r["key"]: r for r in ir.doc["requirements"]}
        for k in ("edit.trim_leading_silence", "edit.trim_trailing_silence"):
            self.assertEqual(recorded[k]["value"], True); self.assertTrue(recorded[k]["source"].startswith("edit.youtube_pass: "), recorded[k])
        # no tool of a part that is not planned
        tools = [s["tool"] for s in ir.doc["plan"]["steps"]]
        self.assertFalse([t for t in tools if t.startswith("sound-design/") or t.startswith("remotion") or t.endswith("/punch_in")], tools)

    def test_a_request_without_sound_effects_plans_none_and_with_them_says_what_is_missing(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.a], "youtube", request_text="YouTube風の編集でお願いします")
        part = next(p for p in self._decision(ir)["params"]["parts"] if p["part"] == "sound_effects")
        self.assertEqual(part["status"], "not_asked")
        ir2 = svc.plan([self.a], "youtube", request_text="YouTube風の編集で効果音も入れて")
        part2 = next(p for p in self._decision(ir2)["params"]["parts"] if p["part"] == "sound_effects")
        self.assertEqual((part2["status"], part2.get("asked")), ("not_planned", True))
        self.assertIn("edit.youtube_pass.sfx_library", part2["reason"]); self.assertIn("licence", part2["reason"])   # ADR-177: what it needs is named
        self.assertNotIn("handoffs", part2, "the cue sheet and the mux are steps now (ADR-177), not handoffs")
        self.assertFalse([s for s in ir2.doc["plan"]["steps"] if s["tool"].startswith("sound-design/")])

    def test_without_the_pass_nothing_changes(self):
        svc = make_service(self.tmp)
        a = svc.plan([self.a], "youtube")
        self.assertFalse([x for x in a.doc["decisions"] if x["subject"] == "edit.youtube_pass"])

    def test_with_graphics_the_end_screen_area_is_reserved_and_the_users_own_wins(self):
        svc = pipeline_service(self.tmp, caps=PipelineCaps())
        r = plan_and_render(svc, [self.a], {"edit.youtube_pass": True, "motion.text": "LIVE"}, name="yp1")
        d = r["ir"].doc
        self.assertEqual((d["plan"]["status"], r["validation"].errors), ("APPROVED", []), d["plan"]["summary"])
        self.assertEqual(d["graphics"]["operations"][0]["options"], {"reserved_regions": {"end_screen": {}, "on_overlap": "refuse"}})
        end = next(p for p in self._decision(r["ir"])["params"]["parts"] if p["part"] == "end_screen_free")
        self.assertEqual(end["status"], "planned"); self.assertNotIn("nothing is drawn", end["reason"])
        mine = svc.plan([self.a], "youtube", user_requirements={"edit.youtube_pass": True, "motion.text": "LIVE", "motion.reserved_regions": {"end_screen": {"duration": 8}}}, params={"language": "ja"})
        self.assertEqual(mine.doc["graphics"]["operations"][0]["options"], {"reserved_regions": {"end_screen": {"duration": 8.0}}})
        self.assertEqual(next(p for p in self._decision(mine)["params"]["parts"] if p["part"] == "end_screen_free")["status"], "user_set")
        off = svc.plan([self.a], "youtube", user_requirements={"edit.youtube_pass": True, "edit.youtube_pass.end_screen": False, "motion.text": "LIVE"}, params={"language": "ja"})
        self.assertNotIn("reserved_regions", off.doc["graphics"]["operations"][0].get("options", {}))


if __name__ == "__main__":
    unittest.main()
