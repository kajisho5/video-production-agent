"""ADR-160 (roadmap step 35): retake candidates are computed by video-editing-skill `propose`, presented here with their quoted words and approved one
by one. Fake engine + fake video-editing-skill (tests/test_integration.py::RetakesRealTests runs the real Skill)."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_adapter import FakeAdapter  # noqa: E402
from test_unit import FakeCaps, fake_media, make_service  # noqa: E402
from video_agent.agent import retakes as rt  # noqa: E402
from video_agent.agent.editing import EditRequirementError, parse_edit_requirements  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402

FAKE_VE = str(Path(__file__).resolve().parent / "fake_video_editing.py")
WORDS = [("so", 7.0, 7.4), ("so", 7.5, 7.9), ("we", 8.0, 8.3), ("start", 8.4, 8.9), ("here", 9.0, 9.4), ("here", 9.5, 10.0), ("today", 10.1, 10.6)]   # inside the fake clip's kept speech (2.85-13.85 s)


def reqs(d):
    return requirement_map([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in d.items()])


class RetakeCandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.a = fake_media(self.tmp, "a.mp4")
        self.b = fake_media(self.tmp, "b.mp4")
        Path(self.b).write_bytes(b"\x01" * 64)
        self.tr = str(Path(self.a).parent / "a.words.json")
        Path(self.tr).write_text(json.dumps({"words": [{"word": w, "start": s, "end": e} for w, s, e in WORDS]}), encoding="utf-8")
        os.environ.pop("FAKE_VE_MODE", None)

    def _svc(self):
        from video_agent.tools import ToolRouter
        from video_agent.tools.video_editing import VideoEditingAdapter, VideoEditingSkill
        ad = VideoEditingAdapter(VideoEditingSkill([sys.executable, FAKE_VE], None, {}), workspace=self.tmp, allowed_inputs=[str(Path(self.a).parent)], ffmpeg_skill_dir=self.tmp)
        return make_service(self.tmp, caps=FakeCaps(extra=["video-editing", "encoder:aac"]), adapter=ToolRouter([FakeAdapter(), ad]))

    def _render(self, svc, ir, name):
        p = str(Path(self.tmp) / f"{name}.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
        return out, prov

    def test_presentation_quotes_the_words_the_skill_found(self):
        svc = self._svc()
        res = svc.retakes(self.a, transcript=self.tr, silence={"min_seconds": 0.6})
        self.assertEqual([(p["id"], p.get("text", "")) for p in res["document"]["proposals"]], [("p1", "so"), ("p2", "here"), ("p3", "")])
        self.assertEqual(len(res["lines"]), 3)
        self.assertIn(rt.NOTHING_SAID, res["lines"][0]); self.assertIn("silent for 2.0 s", res["lines"][0])   # in time order: the silence at 4 s first
        self.assertIn('"so"', res["lines"][1]); self.assertIn("said twice", res["lines"][1]); self.assertIn("7.00-", res["lines"][1])
        self.assertIn('"here"', res["lines"][2])
        self.assertIn("edit.retakes=", res["next"]); self.assertIn(res["path"], res["next"])
        self.assertTrue(Path(res["path"]).is_file())
        self.assertFalse(res["document"]["applied"])

    def test_nothing_is_computed_here(self):
        # the module has no detection: it only reads the Skill's document (a document with a changed span is the Skill's, whatever it says)
        src = Path(rt.__file__).read_text(encoding="utf-8")
        for word in ("silencedetect", "levenshtein", "difflib", "re.findall", "ffmpeg"):
            self.assertNotIn(word, src)

    def test_requirement_vocabulary_and_refusals(self):
        res = self._svc().retakes(self.a, transcript=self.tr)
        got = parse_edit_requirements(reqs({"edit.retakes": res["path"]}))["video.retake"]["params"]
        self.assertEqual([c["id"] for c in got["candidates"]], ["p1", "p2"])
        self.assertEqual(got["candidates"][0]["text"], "so")
        only = parse_edit_requirements(reqs({"edit.retakes": res["path"], "edit.retakes.only": "p2"}))["video.retake"]["params"]
        self.assertEqual([c["id"] for c in only["candidates"]], ["p2"])
        for bad, msg in (({"edit.retakes": res["path"], "edit.retakes.only": "p9"}, "p9"), ({"edit.retakes.only": "p1"}, "ambiguous"), ({"edit.retakes": "x/../y.json"}, "path"),
                         ({"edit.retakes": str(Path(self.tmp) / "nope.json")}, "cannot read"), ({"edit.retakes": self.tr}, "not a proposals document"),
                         ({"edit.retakes": res["path"], "edit.retakes.only": "p1,p1"}, "distinct")):
            with self.assertRaises(EditRequirementError, msg=str(bad)) as cm:
                parse_edit_requirements(reqs(bad))
            self.assertIn(msg, str(cm.exception))
        applied = json.loads(Path(res["path"]).read_text(encoding="utf-8")); applied["applied"] = True
        Path(res["path"]).write_text(json.dumps(applied), encoding="utf-8")
        with self.assertRaises(EditRequirementError) as cm:
            parse_edit_requirements(reqs({"edit.retakes": res["path"]}))
        self.assertIn("applied", str(cm.exception))

    def test_each_candidate_is_a_confirm_decision_and_the_approved_ones_are_cut(self):
        svc = self._svc()
        res = svc.retakes(self.a, transcript=self.tr, silence={"min_seconds": 0.6})
        ir = svc.plan([self.a], "generic", user_requirements={"edit.retakes": res["path"]})
        d = ir.doc
        decs = [x for x in d["decisions"] if x["subject"] == "video.retake"]
        self.assertEqual([x["params"]["candidate"] for x in decs], ["p3", "p1", "p2"], "in time order")
        for x in decs:
            self.assertEqual((x["type"], x["approval"]), ("TRANSFORM", "CONFIRM"))
            self.assertEqual(x["status"], "PROPOSED")
        self.assertIn(rt.NOTHING_SAID, decs[0]["decision"]); self.assertIn('"so"', decs[1]["decision"]); self.assertIn('"here"', decs[2]["decision"])
        self.assertIn("not computed here", decs[1]["reason"])
        self.assertEqual(sorted(x["id"] for x in ir.pending_confirmations()), sorted(x["id"] for x in decs), "every candidate waits for the user")
        trim = next(op for op in d["video"]["operations"] if op["type"] == "video.trim")
        self.assertEqual([(r["start"], r["end"]) for r in trim["condense"]], [(4.0, 6.0), (7.0, 7.5), (9.0, 9.5)])
        self.assertTrue(all(x["id"] in trim["decision_ids"] for x in decs))
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "video_condense")
        self.assertEqual(step["tool"], "video-editing/condense")
        # nothing renders until each candidate has an answer
        p = str(Path(self.tmp) / "plan.json"); save_ir(ir, p)
        r = svc.render(load_ir(p), p)
        self.assertEqual(r["status"], "WAITING_FOR_APPROVAL")
        self.assertEqual(sorted(x["id"] for x in r["pending"]), sorted(x["id"] for x in decs))

    def test_approve_records_who_and_when_and_the_cut_is_exactly_the_approved(self):
        svc = self._svc()
        res = svc.retakes(self.a, transcript=self.tr, silence={"min_seconds": 0.6})
        ir = svc.plan([self.a], "generic", user_requirements={"edit.retakes": res["path"]})
        p = str(Path(self.tmp) / "plan.json"); save_ir(ir, p)
        ids = {x["params"]["candidate"]: x["id"] for x in ir.doc["decisions"] if x["subject"] == "video.retake"}
        out = svc.approve(ir, p, list(ids.values()), who="editor@example", reason="yes to all three")
        self.assertTrue(out["renderable"], out)
        reviews = ir.doc["execution"]["reviews"]
        for cid, did in ids.items():
            self.assertEqual(reviews[did]["by"], "editor@example"); self.assertEqual(reviews[did]["action"], "APPROVED"); self.assertTrue(reviews[did]["at"])
        r = svc.render(load_ir(p), p)
        self.assertEqual(r["execution"]["status"], "COMPLETED", r["execution"])
        prov = json.loads((Path(self.tmp) / "jobs" / r["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
        row = next(e for e in prov["operations"] if e["tool"] == "video-editing/condense")
        self.assertEqual(sorted((s["start"], s["end"], s["label"]) for s in row["args"]["segments"] if s["label"] != "keep"),
                         [(4.0, 6.0, "silence"), (7.0, 7.5, "retake"), (9.0, 9.5, "retake")])
        self.assertEqual((row["args"]["default"], row["args"]["rules"]["retake"], row["args"]["rules"]["keep"]), ("cut", "cut", "keep"))

    def test_a_rejected_candidate_stays_in_the_picture(self):
        svc = self._svc()
        res = svc.retakes(self.a, transcript=self.tr)
        ir = svc.plan([self.a], "generic", user_requirements={"edit.retakes": res["path"]})
        p = str(Path(self.tmp) / "plan.json"); save_ir(ir, p)
        ids = {x["params"]["candidate"]: x["id"] for x in ir.doc["decisions"] if x["subject"] == "video.retake"}
        svc.approve(ir, p, [ids["p1"]], who="editor@example")
        svc.reject(ir, p, [ids["p2"]], reason="that repeat is deliberate", who="editor@example")
        with self.assertRaises(ValueError) as cm:   # a plan that cites a rejected decision is not approved
            svc.approve(ir, p, [ids["p1"]], who="editor@example")
        self.assertIn("revise", str(cm.exception))
        rev = svc.revise(ir, p, user_requirements=None)
        self.assertTrue(rev["created"], rev)
        ir2 = load_ir(p)
        live = [x for x in ir2.doc["decisions"] if x["subject"] == "video.retake" and x["status"] != "REJECTED"]
        self.assertEqual([x["params"]["candidate"] for x in live], ["p1"])
        trim = next(op for op in ir2.doc["video"]["operations"] if op["type"] == "video.trim")
        self.assertEqual([(r["start"], r["end"]) for r in trim["condense"]], [(7.0, 7.5)], "the rejected candidate is not cut")
        self.assertTrue(any(x["params"]["candidate"] == "p2" and x["status"] == "REJECTED" for x in ir2.doc["decisions"] if x["subject"] == "video.retake"))

    def test_other_files_candidates_and_a_late_span_are_blocked(self):
        svc = self._svc()
        res = svc.retakes(self.a, silence={"min_seconds": 0.6})
        ir = svc.plan([self.b], "generic", user_requirements={"edit.retakes": res["path"]})
        blk = [x for x in ir.doc["decisions"] if x["subject"] == "video.retake"]
        self.assertEqual((len(blk), blk[0]["approval"]), (1, "BLOCK")); self.assertIn("not a video input", blk[0]["reason"])
        doc = json.loads(Path(res["path"]).read_text(encoding="utf-8")); doc["proposals"][0]["end"] = {"seconds": "900.000000"}
        late = str(Path(self.tmp) / "late.proposals.json"); Path(late).write_text(json.dumps(doc), encoding="utf-8")
        ir2 = svc.plan([self.a], "generic", user_requirements={"edit.retakes": late})
        b2 = next(x for x in ir2.doc["decisions"] if x["subject"] == "video.retake")
        self.assertEqual(b2["approval"], "BLOCK"); self.assertIn("never clamped", b2["reason"])

    def test_retakes_and_condense_together_merge_their_spans(self):
        svc = self._svc()
        res = svc.retakes(self.a, transcript=self.tr, silence={"min_seconds": 0.6})
        ir = svc.plan([self.a], "generic", user_requirements={"edit.retakes": res["path"], "edit.retakes.only": "p1", "edit.condense": res["path"], "edit.condense.approve": "p3"})
        trim = next(op for op in ir.doc["video"]["operations"] if op["type"] == "video.trim")
        self.assertEqual(sorted((r["start"], r["end"]) for r in trim["condense"]), [(4.0, 6.0), (7.0, 7.5)])

    def test_cli_prints_the_quoted_words_and_cuts_nothing(self):
        from video_agent import cli
        svc = self._svc()
        import io
        from contextlib import redirect_stdout
        args = cli.build_parser().parse_args(["retakes", self.a, "--transcript", self.tr, "--silence"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = args.fn(args, svc)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Nothing is cut yet", out); self.assertIn('"so"', out)
        self.assertRegex(out, r"--set edit\.retakes=")


class McpRetakesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_declared_class_and_argv(self):
        from video_agent import mcp_server, mcp_permissions
        self.assertEqual(mcp_permissions.TOOL_CLASSES["retakes"], mcp_permissions.WRITE)
        self.assertIn("retakes", [t["name"] for t in mcp_server.TOOLS])
        argv = mcp_server.tool_argv("retakes", {"input": "/v/a.mp4", "transcript": "/v/a.json", "silence": True}, self.tmp)
        self.assertEqual(argv[0], "retakes"); self.assertIn("--silence", argv); self.assertIn("--transcript=/v/a.json", argv)
        with self.assertRaises(ValueError):
            mcp_server.tool_argv("retakes", {"input": "/v/a.mp4"}, self.tmp)


if __name__ == "__main__":
    unittest.main()
