"""ADR-179 / ADR-180 (roadmap step 27, punch-in on the speaker): the YouTube pass zooms every second segment between the plan's cuts on the face box detection-skill measured,
as one multi-range `video.punch_in` (one video-editing PUNCH_IN call per range, chained). Fakes only: the fake `detection` process serves the face boxes the fake media say
are on screen (tests/fake_detection.py), the fake transcription serves the speech (its pauses become the plan's cut points), the fake engine and the fake video-editing run
the steps. The real YuNet / PUNCH_IN measurement is tests/test_integration.py::SpeakerPunchInRealTests."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from test_face_redaction import MODES, DetCaps, calls, det_adapter, det_capabilities  # noqa: E402

from video_agent.agent import punch_in_pass as spi  # noqa: E402
from video_agent.agent import youtube_pass as ytp  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import _check_requirement_keys  # noqa: E402

FACE = [{"start": 0.0, "end": 16.0, "box": [500.0, 200.0, 200.0, 240.0]}]
OTHER = [{"start": 0.0, "end": 16.0, "box": [100.0, 300.0, 120.0, 150.0]}]
# 16 s: four stretches of speech, three pauses of 2.5 s between them (each a removable pause: a cut point in the plan)
SEGS = [[0.5, 2.5, "one"], [5.0, 7.0, "two"], [9.5, 11.5, "three"], [14.0, 15.9, "four"]]
SILENCES = [[0.0, 0.5], [2.5, 5.0], [7.0, 9.5], [11.5, 14.0], [15.9, None]]


def reqs(d, prov="USER"):
    return [Requirement(key=k, value=v, provenance=prov, source="cli") for k, v in d.items()]


class _Base(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self._env = {k: os.environ.get(k) for k in MODES}
        for k in MODES:
            os.environ.pop(k, None)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.log = str(Path(self.tmp) / "det_calls.log")
        os.environ["FAKE_DET_CALLS"] = self.log

    def tearDown(self):
        clear_modes()
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def service(self, detection=True):
        caps = DetCaps(det_capabilities(lambda: det_adapter(self.tmp)) if detection else {})
        svc = pipeline_service(self.tmp, caps=caps, transcription=True)
        if detection:
            svc._adapter.register(det_adapter(self.tmp))
            svc.adapter([])
        return svc

    def media(self, faces=FACE, segs=SEGS, silences=SILENCES):
        return fake_media(self.tmp, duration=16.0, segments=segs, silences=silences, faces=faces)

    def plan(self, svc, media, requirements=None, **kw):
        reqs_ = {"edit.youtube_pass": True, **(requirements or {})}
        ir = svc.plan([media], "youtube", user_requirements=reqs_, kinds=["transcript"], params={"language": "en"}, **kw)
        return ir, ir.doc

    @staticmethod
    def part(d):
        return next(p for x in d["decisions"] if x["subject"] == "edit.youtube_pass" for p in x["params"]["parts"] if p["part"] == "punch_in")

    @staticmethod
    def pi(d):
        return next((o for o in d["video"]["operations"] if o["type"] == "video.punch_in"), None)

    def det_calls(self, cmd):
        return [c for c in calls(self.log) if c and c[0] == cmd]


class RequirementTests(unittest.TestCase):
    def test_values_and_refusals(self):
        m = {r.key: r for r in reqs({"edit.youtube_pass": True, "edit.youtube_pass.punch_in.scale": 1.5, "edit.youtube_pass.punch_in.every": "3"})}
        self.assertEqual((spi.scale_of(m), spi.every_of(m)), (1.5, 3))
        self.assertEqual((spi.scale_of({}), spi.every_of({})), (spi.SCALE_DEFAULT, spi.EVERY_DEFAULT))
        for key, bad, msg in (("scale", 1, "above 1"), ("scale", 4.5, "above 1 and at most 4"), ("scale", "wide", "must be a number"), ("scale", True, "above 1"),
                              ("every", 1, "from 2 to 8"), ("every", 9, "from 2 to 8"), ("every", 2.5, "whole number"), ("every", "x", "whole number")):
            with self.assertRaises(ytp.YoutubePassError, msg=f"{key}={bad!r}") as cm:
                ytp.expand(reqs({"edit.youtube_pass": True, f"edit.youtube_pass.punch_in.{key}": bad}), "")
            self.assertIn(msg, str(cm.exception))
        with self.assertRaises(ytp.YoutubePassError) as cm:
            ytp.expand(reqs({"edit.youtube_pass": True, "edit.youtube_pass.punch_in": "sometimes"}), "")
        self.assertIn("true or false", str(cm.exception))
        with self.assertRaises(ytp.YoutubePassError) as cm:
            ytp.expand(reqs({"edit.youtube_pass": True, "edit.youtube_pass.punch_in": False, "edit.youtube_pass.punch_in.scale": 1.3}), "")
        self.assertIn("switches off", str(cm.exception))
        for bad in ({"edit.youtube_pass.punch_in": True}, {"edit.youtube_pass.punch_in.scale": 1.3}, {"edit.youtube_pass.punch_in.every": 3}):
            with self.assertRaises(ytp.YoutubePassError) as cm:
                ytp.expand(reqs(bad), "")
            self.assertIn("ambiguous", str(cm.exception))
        _check_requirement_keys({"edit.youtube_pass": True, "edit.youtube_pass.punch_in": False})
        _check_requirement_keys({"edit.youtube_pass": True, "edit.youtube_pass.punch_in.scale": 1.3, "edit.youtube_pass.punch_in.every": 2})

    def test_wants(self):
        self.assertTrue(spi.wants({"edit.youtube_pass": True}))
        self.assertTrue(spi.wants({}, "YouTube風の編集で"))
        self.assertFalse(spi.wants({}, "normalise the loudness"))
        self.assertFalse(spi.wants({"edit.youtube_pass": True, "edit.youtube_pass.punch_in": False}))
        self.assertFalse(spi.wants({"edit.youtube_pass": True, "edit.punch_in": "2-4"}), "the user's own zoom is theirs")


class GeometryTests(unittest.TestCase):
    """The pure part: segments between the cuts, the source pieces they play, the speaker's box."""

    def test_segments_and_pieces(self):
        ops = [{"type": "video.trim", "asset": "a", "keep": [[1.0, 3.0], [5.0, 8.0], [10.0, 11.0]]}]
        segs, kept = spi.picture_segments(ops, "a", 12.0)
        self.assertEqual(segs, [(0.0, 2.0), (2.0, 5.0), (5.0, 6.0)])
        self.assertEqual(spi.source_pieces(1.0, 3.0, kept), [(2.0, 3.0), (5.0, 6.0)], "a span across a cut plays two pieces of the source")
        self.assertEqual(spi.picture_segments([], "a", 12.0)[0], [(0.0, 12.0)], "no trim: one segment")

    def test_the_box_is_the_union_of_the_samples_and_two_faces_at_one_sample_refuse(self):
        a = {"id": "t1", "boxes": [{"t": 1.0, "box": [100.2, 50.0, 40.0, 60.0]}, {"t": 2.0, "box": [110.0, 52.0, 40.0, 60.0]}, {"t": 9.0, "box": [900.0, 50.0, 40.0, 60.0]}]}
        box, why = spi.speaker_box([a], [(0.5, 2.5)], (1280, 720))
        self.assertEqual((box, why), ({"x": 100, "y": 50, "width": 50, "height": 62}, None))
        b = {"id": "t2", "boxes": [{"t": 2.0, "box": [600.0, 300.0, 40.0, 60.0]}]}
        box, why = spi.speaker_box([a, b], [(0.5, 2.5)], (1280, 720))
        self.assertIsNone(box)
        self.assertIn("two faces are on screen", why)
        box, why = spi.speaker_box([a, b], [(3.0, 4.0)], (1280, 720))
        self.assertEqual((box, why[:18]), (None, "no face was sample"))
        c = {"id": "t3", "boxes": [{"t": 1.0, "box": [1270.0, 710.0, 40.0, 60.0]}]}
        self.assertEqual(spi.speaker_box([c], [(0.5, 1.5)], (1280, 720))[0], {"x": 1270, "y": 710, "width": 10, "height": 10}, "a box at the edge is kept inside the frame")

    def test_the_multi_range_ir_form_is_checked(self):
        ok = {"type": "video.punch_in", "asset": "a", "scale": 1.25, "temporal_scope": {"start": 0, "end": 10.0},
              "ranges": [{"start": 1.0, "end": 3.0, "subject": {"x": 1, "y": 2, "width": 30, "height": 40}}, {"start": 3.0, "end": 5.0, "subject": {"x": 1, "y": 2, "width": 30, "height": 40}}]}
        self.assertEqual(spi.ir_problems(ok), [])
        bad = dict(ok, scale=1.0, start=1.0)
        self.assertEqual(len(spi.ir_problems(bad)), 2)
        over = dict(ok, ranges=[ok["ranges"][1], ok["ranges"][0]])
        self.assertIn("time order", " ".join(spi.ir_problems(over)))
        late = dict(ok, ranges=[{"start": 8.0, "end": 11.0, "subject": {"x": 1, "y": 2, "width": 30, "height": 40}}])
        self.assertIn("never clamped", " ".join(spi.ir_problems(late)))
        for r in ({"start": 3.0, "end": 2.0, "subject": {"x": 1, "y": 2, "width": 30, "height": 40}}, {"start": 1.0, "end": 2.0, "subject": {"x": 1.5, "y": 2, "width": 30, "height": 40}},
                  {"start": 1.0, "end": 2.0}):
            self.assertTrue(spi.ir_problems(dict(ok, ranges=[r])), r)
        self.assertTrue(spi.ir_problems(dict(ok, ranges=[])))


class PlanTests(_Base):
    def test_every_second_segment_is_zoomed_on_the_measured_face_and_renders_chained(self):
        svc = self.service()
        ir, d = self.plan(svc, self.media())
        self.assertEqual(svc.validate(ir).errors, [])
        keep = next(o for o in d["video"]["operations"] if o["type"] == "video.trim")["keep"]
        self.assertEqual(len(keep), 4, keep)   # the three pauses are cut points
        lens = [round(e - s, 3) for s, e in keep]
        starts = [0.0]
        for ln in lens:
            starts.append(round(starts[-1] + ln, 3))
        op = self.pi(d)
        self.assertEqual([[r["start"], r["end"]] for r in op["ranges"]], [[starts[1], starts[2]], [starts[3], starts[4]]], "the second and the fourth segment")
        self.assertEqual({json.dumps(r["subject"], sort_keys=True) for r in op["ranges"]}, {json.dumps({"x": 500, "y": 200, "width": 200, "height": 240}, sort_keys=True)})
        self.assertEqual((op["scale"], op["input"], op["output"]), (1.25, f"{op['asset']}_trim", f"{op['asset']}_punch_in"))
        self.assertNotIn("start", op)
        steps = [s for s in d["plan"]["steps"] if s["skill"] == "video_punch_in"]
        self.assertEqual([(s["tool"], s["params"]["start"], s["params"]["end"]) for s in steps], [("video-editing/punch_in", r["start"], r["end"]) for r in op["ranges"]])
        self.assertEqual((steps[1]["inputs"], steps[1]["depends_on"]), (steps[0]["outputs"], [steps[0]["id"]]), "each zoom is made on the picture the one before left")
        self.assertEqual(steps[-1]["outputs"], [op["output"]])
        dec = next(x for x in d["decisions"] if x["subject"] == "video.punch_in")
        self.assertEqual((dec["type"], dec["approval"], dec["status"]), ("TRANSFORM", "CONFIRM", "PROPOSED"))
        part = self.part(d)
        self.assertEqual((part["status"], part["ranges"], part["segments"], part["skipped"]), ("planned", [[r["start"], r["end"]] for r in op["ranges"]], 4, []))
        self.assertIn("2 of the plan's 4 segments", part["reason"])
        ypd = next(x for x in d["decisions"] if x["subject"] == "edit.youtube_pass")
        self.assertIn("planned jump_cut, punch_in", ypd["decision"]); self.assertIn(part["reason"], ypd["reason"])
        self.assertEqual(len(self.det_calls("faces")), 1)
        self.assertEqual(next(a for a in self.det_calls("faces")[0] if a.startswith("--every=")), "--every=1", "sampled every second")
        # the render: two PUNCH_IN calls, the second on the first's result; nothing before the approval
        p = str(Path(self.tmp) / "ws" / "pi.project.json"); save_ir(ir, p)
        self.assertNotEqual(svc.render(load_ir(p), p)["status"], "COMPLETED", "a CONFIRM decision is not run unapproved")
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", json.dumps(out)[:1500])
        prov = json.loads((Path(svc.workspace) / "jobs" / out["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
        rows = [e for e in prov["operations"] if e["tool"] == "video-editing/punch_in"]
        self.assertEqual(len(rows), 2)
        self.assertEqual([{k: r["args"][k] for k in ("start", "end", "scale", "subject")} for r in rows],
                         [{"start": g["start"], "end": g["end"], "scale": 1.25, "subject": g["subject"]} for g in op["ranges"]])
        self.assertEqual(rows[1]["args"]["input"], rows[0]["args"]["output"])
        self.assertNotEqual(rows[0]["args"]["output"], rows[1]["args"]["output"])

    def test_scale_and_every_are_the_users(self):
        svc = self.service()
        ir, d = self.plan(svc, self.media(), {"edit.youtube_pass.punch_in.scale": 2, "edit.youtube_pass.punch_in.every": 3})
        self.assertEqual(svc.validate(ir).errors, [])
        op = self.pi(d)
        self.assertEqual((op["scale"], len(op["ranges"])), (2.0, 1), "every third: the third of four segments")
        self.assertEqual(self.part(d)["segments"], 4)

    def test_two_faces_on_screen_skip_the_segment_and_say_so(self):
        svc = self.service()
        ir, d = self.plan(svc, self.media(faces=FACE + OTHER))
        self.assertEqual(svc.validate(ir).errors, [])
        self.assertIsNone(self.pi(d))
        self.assertFalse([s for s in d["plan"]["steps"] if s["skill"] == "video_punch_in"])
        part = self.part(d)
        self.assertEqual((part["status"], part["ranges"], len(part["skipped"])), ("not_planned", [], 2))
        self.assertTrue(all("two faces are on screen" in x["why"] for x in part["skipped"]))
        self.assertIn("not planned", next(x for x in d["decisions"] if x["subject"] == "edit.youtube_pass")["decision"])
        self.assertTrue(any("No punch-in at the cuts" in s for s in d["plan"]["summary"]) if isinstance(d["plan"]["summary"], list) else "No punch-in at the cuts" in d["plan"]["summary"])

    def test_a_segment_with_no_face_sample_is_skipped_and_the_other_is_zoomed(self):
        svc = self.service()
        faces = [{"start": 10.0, "end": 16.0, "box": [500.0, 200.0, 200.0, 240.0]}]   # the face is on screen only in the last segments
        ir, d = self.plan(svc, self.media(faces=faces))
        self.assertEqual(svc.validate(ir).errors, [])
        part = self.part(d)
        self.assertEqual(part["status"], "planned")
        self.assertEqual(len(part["ranges"]), 1)
        self.assertEqual([x["why"] for x in part["skipped"]], ["no face was sampled inside it"])
        self.assertIn("skipped:", part["reason"])

    def test_no_cut_point_no_zoom(self):
        svc = self.service()
        ir, d = self.plan(svc, self.media(segs=[[0.5, 15.5, "one long take"]], silences=[[0.0, 0.5], [15.9, None]]))
        part = self.part(d)
        self.assertEqual((part["status"], part["segments"], part["ranges"]), ("not_planned", 1, []))
        self.assertIn("no cut point", part["reason"])
        self.assertIsNone(self.pi(d))

    def test_without_detection_skill_the_part_says_what_it_needs_and_nothing_is_measured(self):
        svc = self.service(detection=False)
        ir, d = self.plan(svc, self.media())
        self.assertEqual((ir.doc["plan"]["status"], svc.validate(ir).errors), ("REVIEW", []))
        part = self.part(d)
        self.assertEqual(part["status"], "not_planned")
        self.assertIn("cannot run here", part["reason"]); self.assertIn("detection", part["reason"])
        self.assertFalse([o for o in d["analysis"]["observations"] if o["kind"] == "face_tracks"])
        self.assertIsNone(self.pi(d))
        self.assertFalse([x for x in d["decisions"] if x["type"] == "BLOCK"], "a missing face tool blocks nothing: the zoom is one part among five")

    def test_switched_off_measures_nothing(self):
        svc = self.service()
        ir, d = self.plan(svc, self.media(), {"edit.youtube_pass.punch_in": False})
        part = self.part(d)
        self.assertEqual((part["status"], part["reason"]), ("not_asked", "edit.youtube_pass.punch_in=false"))
        self.assertEqual(self.det_calls("faces"), [], "no face measurement is made for a part that is not asked")
        self.assertIsNone(self.pi(d))

    def test_the_users_own_zoom_is_kept_and_none_is_added(self):
        svc = self.service()
        box = {"x": 600, "y": 200, "width": 160, "height": 160}
        ir, d = self.plan(svc, self.media(), {"edit.punch_in": "2-4.5", "edit.punch_in.scale": 2, "edit.punch_in.subject": box})
        self.assertEqual(svc.validate(ir).errors, [])
        op = self.pi(d)
        self.assertEqual(({k: op[k] for k in ("start", "end", "scale", "subject")}, "ranges" in op), ({"start": 2.0, "end": 4.5, "scale": 2.0, "subject": box}, False))
        self.assertEqual(self.part(d)["status"], "user_set")
        self.assertEqual(self.det_calls("faces"), [])

    def test_several_inputs_are_not_zoomed_by_guessing(self):
        svc = self.service()
        a, b = self.media(), fake_media(self.tmp, "b.mp4", duration=16.0, segments=SEGS, silences=SILENCES, faces=FACE)
        ir = svc.plan([a, b], "youtube", user_requirements={"edit.youtube_pass": True, "edit.concat": True}, kinds=["transcript"], params={"language": "en"})
        d = ir.doc
        self.assertEqual(svc.validate(ir).errors, [])
        self.assertIsNone(self.pi(d))
        part = self.part(d)
        self.assertEqual(part["status"], "not_planned")
        self.assertIn("several inputs", part["reason"])
        self.assertFalse([s for s in d["plan"]["steps"] if s["skill"] == "video_punch_in"])

    def test_an_input_without_a_picture_has_nothing_to_zoom(self):
        svc = self.service()
        audio = fake_media(self.tmp, "voice.wav", duration=16.0, video=False, segments=SEGS, silences=SILENCES)
        ir = svc.plan([audio], "youtube", user_requirements={"edit.youtube_pass": True}, kinds=["transcript"], params={"language": "en"})
        part = self.part(ir.doc)
        self.assertEqual(part["status"], "not_planned")
        self.assertIn("no input has a picture", part["reason"])


if __name__ == "__main__":
    unittest.main()
