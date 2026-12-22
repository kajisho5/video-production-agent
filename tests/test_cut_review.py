"""Self-review at cut boundaries (ADR-144, roadmap step 15): after a render, every cut of the delivered file is measured (the words either side, the nearest
shot boundary, frames, qc-skill's level and planned-cut checks), judged by the AI provider, and the cut points it rejects (and the agent can fix) are moved
by a plan revision whose CONFIRM decisions a person approves, then the plan is rendered again; at most three rounds. Fake engine + fake Skills + a fake brain
that judges by rule; no media is decoded and no model is called."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from video_agent.agent import cut_review as cr  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.providers import AIProvider, AIRequest, AIResponse, AIUsage  # noqa: E402

# 10 s of speech with one long word (regulatory, 2.2-2.9) a trim can cut into, and a silence from 4.6 to 6.0 for a trim to start in
ROWS = [(0.4, 0.9, "Thanks"), (1.0, 1.2, "for"), (1.3, 1.9, "joining"), (2.2, 2.9, "regulatory"), (3.2, 3.6, "updates"), (3.7, 4.0, "are"), (4.1, 4.6, "next"),
        (6.0, 6.4, "Now"), (6.5, 7.0, "questions"), (7.1, 7.4, "please")]
SEGMENTS = [[0.4, 2.9, "Thanks for joining regulatory"], [3.2, 4.6, "updates are next"], [6.0, 7.4, "Now questions please"]]
SHOT_EDGES = (4.5, 5.0, 5.3, 5.6)   # 4.5 is inside the word "next"


def words(rows=ROWS):
    return [{"index": i, "start": a, "end": b, "text": t} for i, (a, b, t) in enumerate(rows)]


def obs(kind, asset, data, oid=None):
    return {"id": oid or f"obs_{kind}", "kind": kind, "asset_id": asset, "source": "x/y@1", "data": data, "provenance": "OBSERVED"}


def transcript_obs(asset="A"):
    segs, i = [], 0
    for n, (s, e, text) in enumerate(SEGMENTS, 1):
        k = len(text.split())
        segs.append({"id": f"seg_{n:04d}", "start": s, "end": e, "text": text, "words": [{"start": a, "end": b, "text": t} for a, b, t in ROWS[i:i + k]]})
        i += k
    return obs("transcript", asset, {"segments": segs, "language": "en"})


def shot_obs(asset="A", edges=SHOT_EDGES, dur=10.0):
    pts = [0.0] + list(edges) + [dur]
    return obs("shot_table", asset, {"shots": [{"start": pts[i], "end": pts[i + 1]} for i in range(len(pts) - 1)]}, "obs_shots")


class FakeDoc:
    """The pieces of an IR the boundary arithmetic reads: one asset of 10 s, a trim keep, no other edit."""
    @staticmethod
    def make(keep, dur=10.0, extra_ops=()):
        return {"assets": {"A": {"technical": {"duration": dur, "video": {"codec": "h264"}}, "path": "/x/a.mp4"}},
                "video": {"operations": [{"type": "video.trim", "asset": "A", "keep": keep, "decision_ids": []}, *extra_ops]}, "audio": {"operations": []}, "decisions": []}


class BoundaryTests(unittest.TestCase):
    def test_head_gap_and_tail_with_their_delivered_times(self):
        bds, skipped = cr.boundaries(FakeDoc.make([[2.0, 5.0], [6.0, 8.0]]))
        self.assertEqual([(b["id"], b["kind"], b["delivered"]) for b in bds], [("cb_001", "head", 0.0), ("cb_002", "gap", 3.0), ("cb_003", "tail", 5.0)])
        gap = bds[1]
        self.assertEqual((gap["out"]["t"], gap["in"]["t"]), (5.0, 6.0))
        self.assertEqual(skipped, [])

    def test_a_whole_source_has_no_cut(self):
        self.assertEqual(cr.boundaries(FakeDoc.make([[0.0, 10.0]])), ([], []))

    def test_a_speed_change_and_a_still_before_move_the_delivered_times(self):
        doc = FakeDoc.make([[2.0, 5.0], [6.0, 8.0]], extra_ops=[{"type": "video.speed", "asset": "A", "factor": 2.0}, {"type": "video.image_insert", "asset": "A", "position": "before", "duration": 1.5}])
        bds, _ = cr.boundaries(doc)
        self.assertEqual([b["delivered"] for b in bds], [1.5, 1.5 + 3.0 / 2.0, 1.5 + 5.0 / 2.0])

    def test_a_timeline_moved_by_something_else_is_not_reviewed_and_says_so(self):
        bds, skipped = cr.boundaries(FakeDoc.make([[2.0, 5.0]], extra_ops=[{"type": "video.reverse", "asset": "A"}]))
        self.assertEqual(bds, [])
        self.assertIn("video.reverse", skipped[0]["why"])

    def test_a_point_an_earlier_round_moved_keeps_its_first_position_as_base(self):
        doc = FakeDoc.make([[2.05, 5.0]])
        nudge = {"asset": "A", "role": "in", "base": 2.45, "from": 2.45, "to": 2.05, "kind": "word_gap", "fault": "mid_word", "boundary": "cb_001", "round": 1, "rule": cr.NUDGE_RULE}
        doc["decisions"] = [{"subject": "cut.nudge", "type": "TRANSFORM", "status": "APPROVED", "params": {"nudge": nudge}}]
        bds, _ = cr.boundaries(doc)
        self.assertEqual(bds[0]["in"], {"asset": "A", "t": 2.05, "base": 2.45})


class FactTests(unittest.TestCase):
    def setUp(self):
        self.b = {"id": "cb_001", "subject": "A", "kind": "head", "delivered": 0.0, "out": None, "in": {"asset": "A", "t": 2.45}}

    def test_a_cut_point_inside_a_word_is_a_measured_fact_with_the_words_around(self):
        f = cr.facts(self.b, [transcript_obs(), shot_obs()])
        (p,) = f["points"]
        self.assertEqual(p["inside_word"], {"index": 3, "text": "regulatory", "start": 2.2, "end": 2.9, "into_s": 0.25})
        self.assertEqual((p["words_before"], p["words_after"]), ("Thanks for joining", "updates are next Now questions"))   # the word the point is inside is neither before nor after: inside_word names it
        self.assertEqual(p["nearest_shot_boundary"], {"t": 4.5, "distance_s": 2.05})
        self.assertEqual(f["measured"], {"words": True, "shots": True})
        self.assertEqual(sorted(f["observations"]), ["obs_shots", "obs_transcript"])

    def test_a_cut_between_words_is_not_inside_one_and_missing_measurements_are_absent_not_fine(self):
        self.b["in"]["t"] = 5.0
        (p,) = cr.facts(self.b, [transcript_obs()])["points"]
        self.assertIsNone(p["inside_word"])
        f = cr.facts(self.b, [])
        self.assertNotIn("inside_word", f["points"][0])
        self.assertEqual(f["measured"], {"words": False, "shots": False})

    def test_word_edges_are_not_inside(self):
        w = words()
        self.assertIsNone(cr.inside_word(w, 2.2))
        self.assertIsNone(cr.inside_word(w, 2.9))
        self.assertIsNone(cr.inside_word(w, 2.2005))
        self.assertEqual(cr.inside_word(w, 2.5)["text"], "regulatory")


class VerdictTests(unittest.TestCase):
    IDS = ["cb_001", "cb_002"]

    @staticmethod
    def rec(**p):
        return {"intent": "cut_review", "statement": "s", "confidence": 0.7, "evidence": ["cb_001"], "params": p}

    def test_ok_and_reject_with_a_fault(self):
        got, dropped = cr.parse_verdicts({"recommendations": [self.rec(boundary="cb_001", verdict="ok", reason="clean"),
                                                              self.rec(boundary="cb_002", verdict="reject", fault="mid_word", reason="  cut in 'regulatory' ")]}, self.IDS)
        self.assertEqual(dropped, [])
        self.assertEqual(got["cb_001"], {"verdict": "ok", "reason": "clean", "confidence": 0.7})
        self.assertEqual((got["cb_002"]["verdict"], got["cb_002"]["fault"], got["cb_002"]["reason"]), ("reject", "mid_word", "cut in 'regulatory'"))

    def test_everything_else_is_dropped_with_the_reason(self):
        bad = [self.rec(boundary="cb_009", verdict="ok"), self.rec(boundary="cb_001", verdict="maybe"), self.rec(boundary="cb_001", verdict="reject"),
               self.rec(boundary="cb_001", verdict="reject", fault="ugly"), self.rec(boundary="cb_001", verdict="ok", fault="mid_word"),
               self.rec(boundary="cb_001", verdict="reject", fault="mid_word", seconds=2.0), {"intent": "silence_cleanup", "params": {}}, "x"]
        got, dropped = cr.parse_verdicts({"recommendations": bad}, self.IDS)
        self.assertEqual(got, {})
        self.assertEqual(len(dropped), len(bad))
        self.assertIn("never a time", dropped[5])

    def test_a_second_verdict_for_a_boundary_does_not_replace_the_first(self):
        got, dropped = cr.parse_verdicts({"recommendations": [self.rec(boundary="cb_001", verdict="ok"), self.rec(boundary="cb_001", verdict="reject", fault="mid_word")]}, self.IDS)
        self.assertEqual(got["cb_001"]["verdict"], "ok")
        self.assertIn("second verdict", dropped[0])

    def test_no_list_is_no_verdicts(self):
        self.assertEqual(cr.parse_verdicts({}, self.IDS)[0], {})
        self.assertEqual(cr.parse_verdicts(None, self.IDS)[0], {})


class FixTests(unittest.TestCase):
    def setUp(self):
        self.obs = [transcript_obs(), shot_obs()]
        self.dur = {"A": 10.0}
        self.head = {"id": "cb_001", "subject": "A", "kind": "head", "delivered": 0.0, "out": None, "in": {"asset": "A", "t": 2.45}}

    def test_mid_word_goes_to_the_middle_of_the_nearest_silence(self):
        nudges, unfix = cr.plan_nudges([{"boundary": self.head, "fault": "mid_word"}], self.obs, {}, self.dur, 1)
        self.assertEqual(unfix, [])
        (n,) = nudges
        self.assertEqual((n["asset"], n["role"], n["base"], n["from"], n["to"], n["kind"], n["rule"], n["round"]), ("A", "in", 2.45, 2.45, 2.05, "word_gap", cr.NUDGE_RULE, 1))
        self.assertIsNone(cr.check_nudge_shape(n))

    def test_the_next_round_takes_the_next_nearest_position_not_one_already_tried(self):
        nudges, _ = cr.plan_nudges([{"boundary": self.head, "fault": "mid_word"}], self.obs, {"A|in|2.45": [2.45, 2.05]}, self.dur, 2)
        self.assertEqual(nudges[0]["to"], 3.05)
        none, unfix = cr.plan_nudges([{"boundary": self.head, "fault": "mid_word"}], self.obs, {"A|in|2.45": [2.45, 2.05, 3.05]}, self.dur, 3)
        self.assertEqual(none, [])
        self.assertIn("not already tried", unfix[0]["why"])

    def test_a_rejection_the_measurement_does_not_confirm_is_not_fixed(self):
        b = dict(self.head, **{"in": {"asset": "A", "t": 5.0}})
        nudges, unfix = cr.plan_nudges([{"boundary": b, "fault": "mid_word"}], self.obs, {}, self.dur, 1)
        self.assertEqual(nudges, [])
        self.assertIn("does not confirm mid_word", unfix[0]["why"])

    def test_no_transcript_no_word_fix(self):
        nudges, unfix = cr.plan_nudges([{"boundary": self.head, "fault": "mid_word"}], [shot_obs()], {}, self.dur, 1)
        self.assertEqual(nudges, [])
        self.assertIn("no transcript with word timings", unfix[0]["why"])

    def test_framing_goes_to_the_nearest_shot_boundary_outside_a_word(self):
        b = dict(self.head, **{"in": {"asset": "A", "t": 4.8}})
        nudges, _ = cr.plan_nudges([{"boundary": b, "fault": "jump_in_framing"}], self.obs, {}, self.dur, 1)
        self.assertEqual((nudges[0]["to"], nudges[0]["kind"]), (5.0, "shot_boundary"))   # 4.5 is nearer to 4.8 than 5.3, but it is inside "next"
        self.assertEqual(cr.candidates("shot_boundary", 4.8, words(), list(SHOT_EDGES), 10.0), [5.0, 5.3, 5.6])
        self.assertEqual(cr.candidates("shot_boundary", 4.8, words(), None, 10.0), [])

    def test_a_loudness_jump_has_no_fix(self):
        nudges, unfix = cr.plan_nudges([{"boundary": self.head, "fault": "loudness_jump"}], self.obs, {}, self.dur, 1)
        self.assertEqual(nudges, [])
        self.assertIn("no fix the agent can make", unfix[0]["why"])

    def test_only_the_points_of_a_rejected_cut_with_the_fault_move(self):
        gap = {"id": "cb_002", "subject": "A", "kind": "gap", "delivered": 3.0, "out": {"asset": "A", "t": 2.5}, "in": {"asset": "A", "t": 5.0}}
        nudges, _ = cr.plan_nudges([{"boundary": gap, "fault": "mid_word"}], self.obs, {}, self.dur, 1)
        self.assertEqual([(n["role"], n["to"]) for n in nudges], [("out", 2.05)], "the in point is between words: nothing to move")

    def test_nudges_merge_by_point_and_the_later_round_wins(self):
        a = {"asset": "A", "role": "in", "base": 2.45, "from": 2.45, "to": 2.05, "round": 1}
        b = {"asset": "A", "role": "in", "base": 2.45, "from": 2.05, "to": 3.05, "round": 2}
        c = {"asset": "A", "role": "out", "base": 9.0, "from": 9.0, "to": 8.9, "round": 2}
        got = cr.merge_nudges([a], [b, c])
        self.assertEqual([(n["role"], n["to"]) for n in got], [("in", 3.05), ("out", 8.9)])
        self.assertEqual(cr.tried_positions([a, b]), {"A|in|2.45": [2.45, 2.05, 3.05]})

    def test_shape_checks(self):
        ok = {"asset": "A", "role": "in", "base": 2.45, "from": 2.45, "to": 2.05, "kind": "word_gap", "fault": "mid_word", "boundary": "cb_001", "round": 1, "rule": cr.NUDGE_RULE}
        self.assertIsNone(cr.check_nudge_shape(ok))
        for k, v in (("role", "middle"), ("kind", "x"), ("fault", "ugly"), ("rule", "other@1"), ("round", 4), ("to", 3.2), ("to", 2.45), ("base", float("nan"))):
            self.assertIsNotNone(cr.check_nudge_shape(dict(ok, **{k: v})), (k, v))
        self.assertIsNotNone(cr.check_nudge_shape(dict(ok, seconds=1)))
        self.assertIsNotNone(cr.check_nudge_shape("x"))


class ApplyTests(unittest.TestCase):
    N = {"asset": "A", "role": "in", "base": 2.45, "to": 2.05}

    def test_an_edge_moves_and_removed_is_the_complement(self):
        keep, applied, problems = cr.apply_nudges([[2.45, 9.0]], [self.N], 10.0)
        self.assertEqual((keep, applied, problems), ([[2.05, 9.0]], [self.N], []))
        self.assertEqual(cr.complement(keep, 10.0), [[0.0, 2.05], [9.0, 10.0]])

    def test_a_base_that_is_not_an_edge_is_not_applied(self):
        keep, applied, problems = cr.apply_nudges([[2.0, 9.0]], [self.N], 10.0)
        self.assertEqual((keep, applied), ([[2.0, 9.0]], []))
        self.assertIn("no kept range has its start at 2.450s", problems[0])

    def test_ranges_that_would_overlap_or_vanish_are_left_alone_as_a_set(self):
        keep, applied, problems = cr.apply_nudges([[1.0, 2.0], [2.45, 3.0]], [dict(self.N, to=1.9)], 10.0)
        self.assertEqual((keep, applied), ([[1.0, 2.0], [2.45, 3.0]], []))
        self.assertIn("overlap", problems[-1])
        keep, applied, _ = cr.apply_nudges([[2.45, 2.6]], [dict(self.N, role="out", base=2.6, to=2.46)], 10.0)
        self.assertEqual(applied, [])


class _Brain(AIProvider):
    """Judges every boundary by rule: reject `mid_word` when a cut point is inside a word; with `framing`, always reject `jump_in_framing`; with `level`, reject
    `loudness_jump` where qc measured a level over its limit; `always` rejects every boundary with that fault (not confirmed by anything)."""
    name = "fake"
    model = "fake-brain-1"

    def __init__(self, framing=False, level=False, always=None):
        self.framing, self.level, self.always, self.requests = framing, level, always, []

    def available(self):
        return True

    def complete(self, request: AIRequest, timeout=None) -> AIResponse:
        self.requests.append(request)
        recs = []
        for b in request.inputs.get("boundaries") or []:   # the plan's own recommendation request has none: nothing to say
            verdict, fault, reason = "ok", None, "clean"
            inside = [p["inside_word"] for p in b["points"] if p.get("inside_word")]
            lvl = (b["qc"] or {}).get("level") or {}
            if self.always:
                verdict, fault, reason = "reject", self.always, "the brain does not like it"
            elif inside:
                verdict, fault, reason = "reject", "mid_word", f"the cut is inside '{inside[0]['text']}'"
            elif self.framing:
                verdict, fault, reason = "reject", "jump_in_framing", "the framing jumps"
            elif self.level and lvl.get("measured") and lvl.get("within_limit") is False:
                verdict, fault, reason = "reject", "loudness_jump", lvl.get("finding") or "the level jumps"
            p = {"boundary": b["id"], "verdict": verdict, "reason": reason, **({"fault": fault} if fault else {})}
            recs.append({"intent": "cut_review", "statement": reason, "confidence": 0.8, "evidence": [b["id"]], "params": p})
        return AIResponse(task_type=request.task_type, result={"recommendations": recs}, confidence=0.8, provider=self.name, model=self.model, evidence=[], reasoning="",
                          usage=AIUsage(input_tokens=1, output_tokens=1), latency_s=0.0, metadata={})


class Scenario:
    """A planned and rendered-on-demand talk on the fake engine: one 10 s clip with the words above, an explicit trim, and a shot table in the plan."""

    def __init__(self, trim, brain, shots=True, reqs=None, profile="youtube"):
        clear_modes()
        os.environ.pop("FAKE_QC_SEAM_LEVELS", None)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.src = fake_media(self.tmp, "talk.mp4", duration=10.0, segments=SEGMENTS, words=[list(r) for r in ROWS], silences=[])
        self.svc = pipeline_service(self.tmp)
        self.svc.provider = brain
        ir = self.svc.plan([self.src], profile, user_requirements=dict({"edit.trim": trim}, **(reqs or {})), params={"language": "en", "word_timestamps": True}, kinds=["transcript"])
        self.path = str(Path(self.svc.workspace) / "plans" / "p.project.json")
        asset = next(iter(ir.doc["assets"]))
        if shots:
            ir.doc["analysis"]["observations"].append(shot_obs(asset))
        save_ir(ir, self.path)
        self.asset = asset

    def ir(self):
        return load_ir(self.path)

    def review(self, **kw):
        return self.svc.self_review(self.ir(), self.path, **kw)

    def approve_all(self):
        return self.svc.approve(self.ir(), self.path, ["all"], who="the user")

    def nudges(self, ir=None):
        return [d for d in (ir or self.ir()).doc["decisions"] if d["subject"] == "cut.nudge"]

    def trim_keep(self, ir=None):
        return next(o for o in (ir or self.ir()).doc["video"]["operations"] if o["type"] == "video.trim")["keep"]


class ReviewPipelineTests(unittest.TestCase):
    def test_a_cut_in_the_middle_of_a_word_is_moved_in_round_one(self):
        sc = Scenario("2.45-9.0", _Brain())
        first = sc.review()
        self.assertEqual(first["status"], "WAITING_FOR_APPROVAL", first)
        ir = sc.ir()
        self.assertEqual(ir.version, 2)
        (d,) = sc.nudges(ir)
        self.assertEqual((d["type"], d["approval"], d["status"], d["provenance"]), ("TRANSFORM", "CONFIRM", "PROPOSED", "AI_GENERATED"))
        n = d["params"]["nudge"]
        self.assertEqual((n["role"], n["base"], n["to"], n["fault"], n["kind"], n["round"]), ("in", 2.45, 2.05, "mid_word", "word_gap", 1))
        self.assertIn("2.450s to 2.050s", d["decision"])
        self.assertTrue(any(e.startswith("obs_") for e in d["evidence"]), "the transcript the gap was found in is evidence")
        self.assertEqual(sc.trim_keep(ir), [[2.05, 9.0]], "the plan carries the moved edge; nothing is rendered until a person approves")
        self.assertEqual(sc.review()["status"], "WAITING_FOR_APPROVAL", "asking again before the approval changes nothing")
        self.assertEqual(sc.ir().version, 2)
        sc.approve_all()
        done = sc.review()
        self.assertEqual(done["status"], "CLEAN", done)
        self.assertEqual((done["rounds"], done["looks"]), (1, 2))
        rec = sc.ir().doc["execution"]["self_review"]
        self.assertEqual(rec["status"], "CLEAN")
        look0, look1 = rec["looks"]
        self.assertEqual([b.get("fault") for b in look0["boundaries"] if b.get("verdict") == "reject"], ["mid_word"])
        self.assertEqual([b["verdict"] for b in look1["boundaries"]], ["ok", "ok"])
        self.assertEqual(rec["rounds"][0]["nudges"][0]["to"], 2.05)
        self.assertEqual(sc.svc.validate(sc.ir()).errors, [])
        calls = sc.ir().doc["provenance"]["ai_calls"]
        self.assertEqual(len(calls), 3, "the plan's own call and one audited call per look")
        self.assertTrue(all(c["ok"] and c["task_type"] == "production_recommendation" for c in calls))
        self.assertEqual(sc.review()["status"], "CLEAN", "a finished review is not run again")

    def test_a_clean_edit_takes_zero_revisions(self):
        sc = Scenario("4.8-9.0", _Brain())
        out = sc.review()
        self.assertEqual(out["status"], "CLEAN", out)
        self.assertEqual((out["rounds"], out["looks"], sc.ir().version), (0, 1, 1))
        self.assertEqual(sc.nudges(), [])
        self.assertIn("no revision was needed", out["reason"])

    def test_a_fault_that_cannot_be_fixed_stops_after_three_rounds_with_the_reason(self):
        sc = Scenario("4.8-9.0", _Brain(framing=True))
        seen = []
        for round_no in range(1, 4):
            out = sc.review()
            self.assertEqual(out["status"], "WAITING_FOR_APPROVAL", (round_no, out))
            seen.append([n["params"]["nudge"]["to"] for n in sc.nudges() if n["status"] != "REJECTED"])
            sc.approve_all()
        final = sc.review()
        self.assertEqual(final["status"], "STOPPED", final)
        self.assertIn("still rejected after round 3", final["reason"])
        self.assertEqual((final["rounds"], final["looks"], sc.ir().version), (3, 4, 4))
        self.assertEqual(seen, [[5.0], [5.3], [5.6]], "each round the next-nearest shot boundary, none tried twice")
        self.assertEqual([b["id"] for b in final["still_rejected"]], ["cb_001", "cb_002"])
        self.assertTrue(all(b["fault"] == "jump_in_framing" for b in final["still_rejected"]))
        text = "\n".join(final["lines"])
        self.assertIn("cb_001", text)
        self.assertIn("status: STOPPED", text)
        self.assertEqual(sc.ir().doc["execution"]["self_review"]["status"], "STOPPED")
        self.assertEqual(sc.review()["status"], "STOPPED", "what stays rejected stays reported")

    def test_a_rejection_the_agent_cannot_confirm_stops_at_once(self):
        sc = Scenario("4.8-9.0", _Brain(always="mid_word"))
        out = sc.review()
        self.assertEqual(out["status"], "STOPPED", out)
        self.assertEqual((out["rounds"], sc.ir().version), (0, 1))
        self.assertIn("does not confirm mid_word", out["reason"])
        self.assertEqual({b["stays"] for b in out["still_rejected"]}, {"the measurement does not confirm mid_word at this cut"} | {b["stays"] for b in out["still_rejected"]})

    def test_a_loudness_jump_is_reported_not_moved(self):
        sc = Scenario("4.8-9.0", _Brain(always="loudness_jump"))
        out = sc.review()
        self.assertEqual((out["status"], out["rounds"]), ("STOPPED", 0))
        self.assertIn("no fix the agent can make", out["reason"])

    def test_the_ai_gets_the_facts_the_frames_and_the_edit_view(self):
        brain = _Brain()
        sc = Scenario("2.45-9.0", brain)
        sc.review()
        req = next(r for r in brain.requests if "cut_review" in r.context)
        (head, tail) = req.inputs["boundaries"]
        self.assertEqual((head["kind"], tail["kind"]), ("head", "tail"))
        self.assertEqual(head["points"][0]["inside_word"]["text"], "regulatory")
        self.assertEqual([f["side"] for f in head["frames"]], ["after"], "a head has only the picture after it")
        self.assertEqual([f["side"] for f in tail["frames"]], ["before"])
        self.assertTrue(all(f["sha256"] and (Path(sc.svc.workspace) / f["file"]).is_file() for b in (head, tail) for f in b["frames"]))
        self.assertEqual(req.context["cut_review"]["rule"], cr.RULE_VERSION)
        self.assertIn("never give seconds", req.context["cut_review"]["instructions"].lower())
        self.assertIn("edit_view", req.context)
        self.assertEqual(req.context["edit_view"]["view"]["schema"], "video-agent/edit-view@1")
        self.assertEqual(head["qc"], {"level": None, "cut": None}, "no seam at the edge of a file: qc was not asked")

    def _claude(self, env):
        """The Claude provider with a client that answers ok for every boundary it was sent, on a real review."""
        from types import SimpleNamespace as NS
        from video_agent.providers.claude import AnthropicProvider
        calls = []

        def create(**kw):
            calls.append(kw)
            content = kw["messages"][0]["content"]
            body = json.loads(content if isinstance(content, str) else content[0]["text"])
            recs = [{"intent": "cut_review", "asset_id": "", "statement": "clean", "confidence": 0.8, "evidence": [b["id"]],
                     "params": {"boundary": b["id"], "verdict": "ok", "fault": None, "reason": "clean"}} for b in body["inputs"].get("boundaries") or []]
            text = json.dumps({"recommendations": recs, "confidence": 0.8, "evidence": [], "reasoning": ""})
            return NS(content=[NS(type="text", text=text)], stop_reason="end_turn", stop_details=None, model="m", usage=None)
        sc = Scenario("4.8-9.0", AnthropicProvider(client=NS(beta=NS(messages=NS(create=create))), env=env))
        out = sc.review()
        self.assertEqual(out["status"], "CLEAN", out)
        return sc, out, calls[-1]

    def test_claude_reviews_with_its_own_rules_and_no_picture_leaves_by_default(self):
        """ADR-186: the review has its own system prompt and answer shape; frames stay on this machine unless the user opts in."""
        from video_agent.providers.claude import REVIEW_SYSTEM_PROMPT
        sc, out, kw = self._claude({})
        self.assertEqual(kw["system"][0]["text"], REVIEW_SYSTEM_PROMPT)
        self.assertIsInstance(kw["messages"][0]["content"], str, "text only: no image block")
        self.assertNotIn(sc.tmp, kw["messages"][0]["content"])
        params = kw["output_config"]["format"]["schema"]["properties"]["recommendations"]["items"]["properties"]["params"]["properties"]
        self.assertEqual(params["verdict"]["enum"], ["ok", "reject"])
        self.assertEqual(sorted(params["boundary"]["enum"]), sorted(b["id"] for b in sc.ir().doc["execution"]["self_review"]["looks"][0]["boundaries"]))
        self.assertEqual(sc.ir().doc["execution"]["self_review"]["looks"][0]["ai"]["images_sent"], 0)
        self.assertIn("not shown the pictures", out["lines"][0])

    def test_claude_gets_the_frames_when_the_user_opts_in(self):
        import base64
        sc, out, kw = self._claude({"VIDEO_AGENT_AI_IMAGES": "1"})
        look = sc.ir().doc["execution"]["self_review"]["looks"][0]
        frames = [(b["id"], f) for b in look["boundaries"] for f in b["frames"]]
        blocks = kw["messages"][0]["content"]
        images = [b for b in blocks if b["type"] == "image"]
        self.assertEqual((len(images), look["ai"]["images_sent"]), (len(frames), len(frames)))
        self.assertTrue(frames)
        self.assertEqual(base64.b64decode(images[0]["source"]["data"]), (Path(sc.svc.workspace) / frames[0][1]["file"]).read_bytes())
        self.assertIn(f"boundary {frames[0][0]}, {frames[0][1]['side']} the cut", blocks[1]["text"])
        self.assertNotIn(sc.tmp, json.dumps([b for b in blocks if b["type"] == "text"]), "labels carry no path")
        self.assertIn("sent to the model", out["lines"][0])

    def test_a_frame_that_cannot_be_sent_is_named(self):
        from video_agent.providers import claude
        tmp = Path(tempfile.mkdtemp())
        (tmp / "a.png").write_bytes(b"x" * 10)
        (tmp / "b.webp").write_bytes(b"x")
        blocks, sent = claude.image_blocks([{"label": n, "path": str(tmp / n)} for n in ("a.png", "b.webp", "gone.png")])
        self.assertEqual(sent, 1)
        self.assertEqual([b["type"] for b in blocks], ["text", "image", "text", "text"])
        self.assertIn("not a PNG or JPEG", blocks[2]["text"])
        self.assertIn("could not be read", blocks[3]["text"])
        limit, claude.MAX_IMAGE_BYTES_TOTAL = claude.MAX_IMAGE_BYTES_TOTAL, 15
        try:
            blocks, sent = claude.image_blocks([{"label": "1", "path": str(tmp / "a.png")}, {"label": "2", "path": str(tmp / "a.png")}])
        finally:
            claude.MAX_IMAGE_BYTES_TOTAL = limit
        self.assertEqual((sent, blocks[-1]["text"]), (1, "2: not attached (over the request's image limit)"))

    def test_without_a_provider_the_facts_are_recorded_and_nothing_is_judged(self):
        from video_agent.providers import NullProvider
        sc = Scenario("2.45-9.0", NullProvider())
        out = sc.review()
        self.assertEqual(out["status"], "NOT_JUDGED", out)
        self.assertEqual(sc.ir().version, 1)
        look = sc.ir().doc["execution"]["self_review"]["looks"][0]
        self.assertEqual(len(look["boundaries"]), 2)
        self.assertEqual(look["boundaries"][0]["points"][0]["inside_word"]["text"], "regulatory")
        self.assertNotIn("verdict", look["boundaries"][0])

    def test_the_chat_model_answers_the_brief_and_the_review_goes_on(self):
        from video_agent.providers.host import HostProvider
        sc = Scenario("4.8-9.0", HostProvider())
        out = sc.review()
        self.assertEqual(out["status"], "WAITING_FOR_AI", out)
        brief = out["brief"]
        self.assertEqual([b["id"] for b in brief["inputs"]["boundaries"]], ["cb_001", "cb_002"])
        recs = [{"intent": "cut_review", "statement": "fine", "confidence": 0.9, "evidence": [b["id"]], "params": {"boundary": b["id"], "verdict": "ok", "reason": "clean"}}
                for b in brief["inputs"]["boundaries"]]
        done = sc.review(ai_recommendations=recs, ai_model="the-chat-model")
        self.assertEqual(done["status"], "CLEAN", done)
        self.assertEqual(sc.ir().doc["execution"]["self_review"]["looks"][0]["ai"]["model"], "the-chat-model")

    def test_a_plan_whose_timeline_is_moved_is_not_reviewable(self):
        sc = Scenario("2.45-9.0", _Brain(), reqs={"edit.reverse": True})
        out = sc.review()
        self.assertEqual(out["status"], "NOT_REVIEWABLE", out)
        self.assertIn("video.reverse", out["reason"])

    def test_the_rounds_and_limit_are_fixed_when_the_review_starts(self):
        sc = Scenario("4.8-9.0", _Brain())
        sc.review(rounds=2, level_limit=3.5)
        rec = sc.ir().doc["execution"]["self_review"]
        self.assertEqual((rec["max_rounds"], rec["level_limit_db"]), (2, 3.5))
        with self.assertRaises(ValueError):
            sc.review(rounds=3)
        self.assertEqual(cr.MAX_ROUNDS, 3)
        sc2 = Scenario("4.8-9.0", _Brain())
        sc2.review(rounds=9)
        self.assertEqual(sc2.ir().doc["execution"]["self_review"]["max_rounds"], 3, "never more than three")

    def test_a_rejected_nudge_is_only_that_nudge_and_the_review_can_go_on(self):
        sc = Scenario("2.45-9.0", _Brain())
        sc.review()
        (d,) = sc.nudges()
        self.assertEqual(d["params"]["suppress_key"], "in@2.450")
        sc.svc.reject(sc.ir(), sc.path, [d["id"]], reason="keep my trim")
        sc.svc.revise(sc.ir(), sc.path)
        live = [x for x in sc.nudges() if x["status"] != "REJECTED"]
        self.assertEqual(live, [])
        self.assertEqual(sc.trim_keep(), [[2.45, 9.0]])

    def test_validation_reads_the_position_again(self):
        sc = Scenario("2.45-9.0", _Brain())
        sc.review()
        ir = sc.ir()
        self.assertEqual(cr.check_cut_nudges(ir.doc), [])
        doc = copy.deepcopy(ir.doc)
        next(d for d in doc["decisions"] if d["subject"] == "cut.nudge")["params"]["nudge"]["to"] = 2.2
        self.assertTrue(any("is not a position cut_nudge@1 allows" in e for e in cr.check_cut_nudges(doc)))
        doc = copy.deepcopy(ir.doc)
        next(o for o in doc["video"]["operations"] if o["type"] == "video.trim")["keep"] = [[2.45, 9.0]]
        self.assertTrue(any("has no start at 2.050s" in e for e in cr.check_cut_nudges(doc)))

    def test_a_nudge_not_in_the_recorded_observations_is_refused_at_planning(self):
        sc = Scenario("2.45-9.0", _Brain())
        sc.review()
        ir = sc.ir()
        ir.doc["request"]["args"]["review"]["nudges"][0]["to"] = 2.2   # a position the rule does not allow
        save_ir(ir, sc.path)
        sc.svc.revise(sc.ir(), sc.path, feedback="again")
        keeps = [d for d in sc.ir().doc["decisions"] if d["subject"] == "cut.nudge" and d["type"] == "KEEP"]
        self.assertTrue(keeps)
        self.assertIn("is not a position cut_nudge@1 allows", keeps[0]["reason"])
        self.assertEqual(sc.trim_keep(), [[2.45, 9.0]])


class QcPipelineTests(unittest.TestCase):
    """A join of two clips: the level either side (qc-skill loop-seam) and the planned cut (qc-skill cuts_match_expected) are measured on the delivered file."""

    def setUp(self):
        clear_modes()
        for k in ("FAKE_QC_SEAM_LEVELS", "FAKE_QC_CUT_MISMATCH"):
            os.environ.pop(k, None)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.a = fake_media(self.tmp, "a.mp4", duration=6.0, silences=[])
        self.b = fake_media(self.tmp, "b.mp4", duration=6.0, silences=[])
        self.svc = pipeline_service(self.tmp)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("FAKE_QC_SEAM_LEVELS", "FAKE_QC_CUT_MISMATCH")])

    def go(self, brain):
        self.svc.provider = brain
        ir = self.svc.plan([self.a, self.b], "youtube", user_requirements={"edit.concat": True}, params={"language": "en"})
        path = str(Path(self.svc.workspace) / "plans" / "p.project.json")
        save_ir(ir, path)
        return self.svc.self_review(load_ir(path), path), load_ir(path)

    def test_a_level_jump_at_the_join_is_measured_and_reported_not_moved(self):
        os.environ["FAKE_QC_SEAM_LEVELS"] = json.dumps({"6.0": 12.0})
        brain = _Brain(level=True)
        out, ir = self.go(brain)
        join = next(b for r in brain.requests if "cut_review" in r.context for b in r.inputs["boundaries"] if b["kind"] == "join")
        self.assertEqual(join["delivered_s"], 6.0)
        self.assertEqual(join["qc"]["level"]["measured"], True)
        self.assertFalse(join["qc"]["level"]["within_limit"])
        self.assertEqual(join["qc"]["level"]["limit_db"], 6.0)
        self.assertEqual(join["qc"]["cut"]["matches_plan"], True)
        self.assertEqual(out["status"], "STOPPED", out)
        self.assertIn("loudness_jump", out["reason"])
        self.assertEqual(ir.version, 1)

    def test_a_planned_cut_the_picture_does_not_show_is_a_fact_for_the_brain(self):
        os.environ["FAKE_QC_CUT_MISMATCH"] = "6.0"
        brain = _Brain()
        self.go(brain)
        join = next(b for r in brain.requests if "cut_review" in r.context for b in r.inputs["boundaries"] if b["kind"] == "join")
        self.assertFalse(join["qc"]["cut"]["matches_plan"])
        self.assertIn("planned 6.000s", join["qc"]["cut"]["finding"])
        self.assertTrue(join["qc"]["level"]["within_limit"])


if __name__ == "__main__":
    unittest.main()
