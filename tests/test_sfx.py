"""ADR-177 (roadmap step 27, sound effects): the YouTube pass's cue sheet (sound-design-skill `sfx-cues`, now an operation of the agent's adapter) and the effects
mixed into the picture (audio-production MIX_AT reading the cue sheet when the step runs, then `audio_mux`). Fake sound-design / audio-production processes and the
fake engine: nothing is mixed here (the real chain is tests/test_integration.py::SfxRealTests)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import AUDIO_PRODUCTION_CAPS, clear_modes, fake_media, pipeline_service  # noqa: E402
from test_bgm import MODES, SdCaps, calls, sd_adapter, sd_capabilities  # noqa: E402

from video_agent.agent import sfx as sfx_task  # noqa: E402
from video_agent.agent import youtube_pass as ytp  # noqa: E402
from video_agent.execution.compiler import compile_ir  # noqa: E402
from video_agent.models import Operation, Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.tools.audio_production import AudioProductionAdapter  # noqa: E402
from video_agent.tools.base import ToolError  # noqa: E402

# a 16 s talk: 3 s of silence, then speech; the numbers 300 and 20 are said at 3.8 s and 8.0 s on the source's timeline
SEGMENTS = [[3.2, 6.0, "I paid 300 dollars to Tokyo"], [6.5, 9.5, "last week and saved 20 percent"]]
WORDS = [[3.2, 3.4, "I"], [3.4, 3.8, " paid"], [3.8, 4.4, " 300"], [4.4, 4.9, " dollars"], [4.9, 5.1, " to"], [5.1, 5.8, " Tokyo"],
         [6.5, 6.8, " last"], [6.8, 7.3, " week"], [7.3, 7.5, " and"], [7.5, 8.0, " saved"], [8.0, 8.6, " 20"], [8.6, 9.4, " percent"]]
CAPS = AUDIO_PRODUCTION_CAPS + [f"audio-production:{t}" for t in ("MIX_AT",)]


def effects_library(tmp: str, tags=("pop", "whoosh"), name: str = "fx") -> str:
    lib = Path(tmp) / name
    lib.mkdir(parents=True, exist_ok=True)
    files = {}
    for t in tags:
        files[f"{t}.wav"] = {"licence": "CC0-1.0", "kind": "sfx", "tags": [t]}
        (lib / f"{t}.wav").write_bytes(b"RIFF" + t.encode())
    (lib / "sound-library.json").write_text(json.dumps({"schema": "sound-design/library@1", "files": files}), encoding="utf-8")
    return str(lib)


class _Base(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self._env = {k: os.environ.get(k) for k in MODES + ("FAKE_AP_MODE",)}
        for k in self._env:
            os.environ.pop(k, None)
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.log = str(Path(self.tmp) / "sd_calls.log")
        os.environ["FAKE_SD_CALLS"] = self.log

    def tearDown(self):
        clear_modes()
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def service(self):
        ws = str(Path(self.tmp) / "ws")
        os.makedirs(ws, exist_ok=True)
        roots = [str(Path(self.tmp) / "src"), str(Path(self.tmp) / "fx"), ws]

        def adapter():
            from test_bgm import SoundDesignAdapter, fake_skill
            return SoundDesignAdapter(fake_skill(), workspace=ws, allowed_inputs=roots, ffmpeg_skill_dir=self.tmp)
        svc = pipeline_service(self.tmp, caps=SdCaps(sd_capabilities(adapter), extra=CAPS), allowed=roots[:2])
        svc._adapter.register(adapter())
        svc.adapter([])
        return svc

    def media(self, words=True):
        return fake_media(self.tmp, duration=16.0, segments=SEGMENTS, **({"words": WORDS} if words else {}))

    def plan(self, req=None, text="", words=True, svc=None):
        svc = svc or self.service()
        lib = effects_library(self.tmp)
        r = {"edit.youtube_pass": True, "edit.youtube_pass.sfx": True, "edit.youtube_pass.sfx_library": lib}
        r.update(req or {})
        return svc, svc.plan([self.media(words)], "youtube", request_text=text, user_requirements=r)

    def parts(self, ir):
        return {p["part"]: p for p in next(x for x in ir.doc["decisions"] if x["subject"] == "edit.youtube_pass")["params"]["parts"]}


class RequirementTests(_Base):
    def test_the_library_needs_the_pass_the_words_and_a_sound_design_library(self):
        lib = effects_library(self.tmp)
        got = {r.key: r.value for r in ytp.expand([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in
                                                    {"edit.youtube_pass": True, ytp.SFX_LIBRARY_KEY: lib}.items()], "効果音も")}
        self.assertIs(got[ytp.SFX_KEY], True, "the words turn the sound effects on, the key names the library")
        for bad, why in (({"edit.youtube_pass.sfx_library": lib}, "ambiguous"),
                         ({"edit.youtube_pass": True, "edit.youtube_pass.sfx_library": lib}, "sound effects are not asked"),
                         ({"edit.youtube_pass": True, "edit.youtube_pass.sfx": True, "edit.youtube_pass.sfx_library": "/nope"}, "existing folder"),
                         ({"edit.youtube_pass": True, "edit.youtube_pass.sfx": True, "edit.youtube_pass.sfx_library": self.tmp}, "not a sound-design library")):
            with self.assertRaises(ytp.YoutubePassError) as cm:
                ytp.expand([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in bad.items()], "")
            self.assertIn(why, str(cm.exception))

    def test_wants_sfx_asks_for_the_words_before_requirements_exist(self):
        self.assertTrue(ytp.wants_sfx({"edit.youtube_pass": True, "edit.youtube_pass.sfx": True, ytp.SFX_LIBRARY_KEY: "/x"}))
        self.assertTrue(ytp.wants_sfx({ytp.SFX_LIBRARY_KEY: "/x"}, "YouTube風の編集で効果音も"))
        self.assertFalse(ytp.wants_sfx({ytp.SFX_LIBRARY_KEY: "/x"}, "YouTube風の編集で"), "no 効果音 in the request: none")
        self.assertFalse(ytp.wants_sfx({"edit.youtube_pass": True, "edit.youtube_pass.sfx": True}), "no library: nothing to ask the transcript for")

    def test_events_are_the_joins_of_the_kept_ranges_and_the_numbers_of_the_transcript(self):
        from types import SimpleNamespace
        obs = [SimpleNamespace(kind="transcript", asset_id="a", data={"segments": [{"start": 0, "end": 12, "text": "x", "words": [
            {"start": 1.0, "end": 1.4, "text": "I"}, {"start": 2.0, "end": 2.5, "text": " 300"}, {"start": 7.0, "end": 7.5, "text": " 20"}, {"start": 7.6, "end": 8.0, "text": "more"}]}]})]
        analysis = SimpleNamespace(observations=obs)
        ops = [{"type": "video.trim", "asset": "a", "keep": [[0.0, 4.0], [6.0, 10.0], [11.0, 12.0]]}]
        ev = sfx_task.events_of(ops, "a", ["a"], {"a": 12.0}, analysis)
        self.assertEqual(ev["cuts"], [4.0, 8.0], "the joins on the delivered timeline: 4 s, then 4 + 4 s")
        self.assertEqual(ev["emphasis"], [2.0, 5.0], "a word in removed material is dropped; 7.0 s is 5.0 s after the 2 s cut")
        self.assertEqual(sfx_task.chunks_of([4.0, 8.0], [2.0, 5.0]), [{"cuts": [4.0, 8.0], "emphasis": [2.0, 5.0]}])
        many = sfx_task.chunks_of([float(i) for i in range(0, 20, 4)], [float(i) for i in range(1, 20, 4)])
        self.assertEqual([len(c["cuts"]) + len(c["emphasis"]) for c in many], [7, 3])
        self.assertEqual(sorted(t for c in many for k in ("cuts", "emphasis") for t in c[k]), sorted([float(i) for i in range(0, 20, 4)] + [float(i) for i in range(1, 20, 4)]),
                         "no event is chosen away")


class PlanTests(_Base):
    def test_the_pass_plans_the_cue_sheet_the_mix_and_the_mux(self):
        svc, ir = self.plan()
        d = ir.doc
        self.assertEqual(svc.validate(ir).errors, [], d["plan"]["summary"])
        part = self.parts(ir)["sound_effects"]
        self.assertEqual((part["status"], part["keys"]), ("planned", ["edit.youtube_pass.sfx_library"]))
        [dec] = [x for x in d["decisions"] if x["subject"] == "video.sfx"]
        self.assertEqual((dec["type"], dec["approval"]), ("TRANSFORM", "CONFIRM"), "the library's licences are declared, not cleared")
        trim = next(op for op in d["video"]["operations"] if op["type"] == "video.trim")
        shift = trim["keep"][0][0]
        op = next(o for o in d["video"]["operations"] if o["type"] == "video.sfx")
        self.assertEqual(op["chunks"][0]["cuts"], [], "the jump cut at the ends makes no cut point")
        self.assertEqual(len(op["chunks"]), 1)
        for got, want in zip(op["chunks"][0]["emphasis"], (3.8, 8.0)):   # the start of each number, on the trimmed picture
            self.assertAlmostEqual(got, want - shift, delta=0.002)
        steps = [s for s in d["plan"]["steps"] if s["skill"] in ("audio_extract", "sfx_cues", "audio_mix_at") or s["id"].startswith("step_sfx_mux")]
        self.assertEqual([(s["skill"], s["tool"]) for s in steps], [("audio_extract", "ffmpeg-skill/audio"), ("sfx_cues", "sound-design/sfx-cues"), ("audio_mix_at", "audio-production/run"),
                                                                    ("audio_mux", "ffmpeg-skill/audio")])
        order = [s["skill"] for s in d["plan"]["steps"]]
        self.assertLess(order.index("audio_extract"), order.index("sfx_cues")); self.assertLess(order.index("sfx_cues"), order.index("audio_mix_at"))

    def test_a_request_without_sound_effect_words_plans_none(self):
        svc = self.service()
        ir = svc.plan([self.media()], "youtube", request_text="YouTube風の編集でお願いします")
        self.assertEqual(self.parts(ir)["sound_effects"]["status"], "not_asked")
        self.assertFalse([s for s in ir.doc["plan"]["steps"] if s["skill"] in ("sfx_cues", "audio_mix_at") or s["tool"].startswith("sound-design/")])
        # a library without the words is an ambiguous request: refused, nothing is planned from it
        with self.assertRaises(Exception) as cm:
            svc.plan([self.media()], "youtube", request_text="YouTube風の編集でお願いします", user_requirements={"edit.youtube_pass.sfx_library": effects_library(self.tmp)})
        self.assertIn("ambiguous", str(cm.exception))

    def test_the_words_without_a_library_say_what_is_needed(self):
        svc = self.service()
        ir = svc.plan([self.media()], "youtube", request_text="YouTube風の編集で効果音も入れて")
        part = self.parts(ir)["sound_effects"]
        self.assertEqual((part["status"], part.get("asked")), ("not_planned", True))
        self.assertIn("sfx_library", part["reason"])
        self.assertFalse([s for s in ir.doc["plan"]["steps"] if s["tool"].startswith("sound-design/")])

    def test_no_transcript_words_no_number_no_step_and_it_says_so(self):
        svc, ir = self.plan(words=False)
        self.assertFalse([o for o in ir.doc["video"]["operations"] if o["type"] == "video.sfx"])
        self.assertFalse([s for s in ir.doc["plan"]["steps"] if s["skill"] in ("sfx_cues", "audio_mix_at")])
        self.assertTrue([x for x in ir.doc["plan"]["summary"] if "No sound effect" in x] if isinstance(ir.doc["plan"]["summary"], list) else "No sound effect" in str(ir.doc["plan"]["summary"]))

    def test_without_sound_design_the_step_is_blocked_by_name(self):
        svc = pipeline_service(self.tmp, caps=SdCaps({}, extra=CAPS))
        svc, ir = self.plan(svc=svc)
        blocked = [x for x in ir.doc["decisions"] if x["type"] == "BLOCK"]
        self.assertTrue([x for x in blocked if "sfx_cues" in json.dumps(x)], [x["decision"] for x in blocked])


class CompileAndRenderTests(_Base):
    def test_the_operations_and_the_cue_sheet_reaches_the_mix(self):
        svc, ir = self.plan()
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        names = [(o.tool, o.args.get("operation") or "") for o in ops if o.tool in ("sound-design/sfx-cues", "audio-production/run") or o.args.get("replace") or any(x.endswith("_sfx_audio") for x in o.outputs)]
        self.assertEqual(names, [("ffmpeg-skill/audio", ""), ("sound-design/sfx-cues", ""), ("audio-production/run", "MIX_AT"), ("ffmpeg-skill/audio", "")])
        extract = next(o for o in ops if any(x.endswith("_sfx_audio") for x in o.outputs))
        self.assertEqual(sorted(extract.args), ["input", "output"], "the picture's own sound, whole: no channel, no mono")
        cues = next(o for o in ops if o.tool == "sound-design/sfx-cues")
        self.assertEqual((cues.args["cuts"], len(cues.args["emphasis"])), ([], 2))
        mix = next(o for o in ops if o.args.get("operation") == "MIX_AT")
        self.assertEqual((mix.args["cue_sheet"], mix.inputs[1], mix.args["input"]), (cues.outputs[0], cues.outputs[0], extract.outputs[0]), "the sheet is read when the step runs")
        mux = next(o for o in ops if o.args.get("replace"))
        self.assertEqual(mux.args["replace"], mix.outputs[0])

    def test_render_runs_the_cue_sheet_then_the_mix_then_the_mux(self):
        svc, ir = self.plan()
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p)
        self.assertNotEqual(out["status"], "COMPLETED", "the CONFIRM waits for the user")
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        [argv] = [c[1:] for c in calls(self.log) if c[0] == "sfx-cues"]
        self.assertTrue(any(a.startswith("--emphasis=") for a in argv)); self.assertFalse(any(a.startswith("--cuts=") for a in argv), "no cut point, no --cuts")
        self.assertTrue(any(a.startswith("--library=") and os.path.basename(a.split("=", 1)[1]) == "fx" for a in argv))


class AdapterTests(_Base):
    def sd(self):
        ws = str(Path(self.tmp) / "ws"); os.makedirs(ws, exist_ok=True)
        (Path(self.tmp) / "src").mkdir(exist_ok=True)
        from test_bgm import SoundDesignAdapter, fake_skill
        return SoundDesignAdapter(fake_skill(), workspace=ws, allowed_inputs=[str(Path(self.tmp) / "src"), str(Path(self.tmp) / "fx"), ws], ffmpeg_skill_dir=self.tmp), ws

    def run_cues(self, args, mode=None):
        ad, ws = self.sd()
        if mode:
            os.environ["FAKE_SD_MODE"] = mode
        lib = effects_library(self.tmp)
        paths = {"lib": lib, "sheet": str(Path(ws) / "ops" / "sfx" / "cues.json")}
        return ad.run(Operation(id="o", tool="sound-design/sfx-cues", args=dict({"library": "lib", "output": "sheet"}, **args), inputs=["lib"], outputs=["sheet"], kind="transform"), paths), ws

    def test_the_cue_sheet_is_admitted_and_its_effect_files_are_copied_beside_it(self):
        r, ws = self.run_cues({"cuts": [4.0], "emphasis": [2.0, 2.1, 9.0]})
        self.assertTrue(r.ok, r.stderr_tail)
        sheet = json.loads(Path(r.output).read_text(encoding="utf-8"))
        self.assertEqual([c["time"] for c in sheet["cues"]], [2.0, 4.0, 9.0], "2.1 s is within the spacing of 2.0 s: dropped, never moved")
        self.assertEqual([d["time"] for d in r.data["cue_sheet"]["dropped"]], [2.1])
        self.assertEqual(sorted(os.listdir(Path(r.output).parent / "files")), ["pop.wav", "whoosh.wav"])
        self.assertEqual(r.data["sources"]["pop"]["licence"]["licence"], "CC0-1.0", "the licence as declared is recorded")

    def test_refusals_by_name(self):
        r, _ = self.run_cues({"cuts": [], "emphasis": []})
        self.assertFalse(r.ok); self.assertIn("at least one cut or emphasis time", r.stderr_tail)
        r, _ = self.run_cues({"emphasis": [-1]})
        self.assertFalse(r.ok); self.assertIn("emphasis must be", r.stderr_tail)
        r, _ = self.run_cues({"emphasis": [1.0]}, mode="fail:INPUT_NOT_FOUND")
        self.assertEqual((r.ok, r.data["error"]["code"], r.data["error"]["recovery_class"]), (False, "INPUT_NOT_FOUND", "INPUT_MISSING"))
        r, _ = self.run_cues({"emphasis": [1.0]}, mode="no_licence")
        self.assertFalse(r.ok); self.assertIn("no usable declared licence", r.stderr_tail)
        r, _ = self.run_cues({"emphasis": [1.0]}, mode="other_output")
        self.assertFalse(r.ok); self.assertIn("is not the planned", r.stderr_tail)

    def test_mix_at_reads_the_cue_sheet_and_refuses_what_it_cannot_place(self):
        r, ws = self.run_cues({"cuts": [4.0], "emphasis": [2.0, 9.0]})
        sheet = r.output
        ap = AudioProductionAdapter.__new__(AudioProductionAdapter)
        ap.workspace, ap.allowed_inputs = ws, [ws]
        prog = str(Path(ws) / "prog.mp4")
        got = ap.expand_cue_sheet({"operation": "MIX_AT", "input": "prog", "cue_sheet": "sheet", "output": "out"}, {"sheet": sheet, "prog": prog})
        self.assertEqual(got["inputs"][0], "prog"); self.assertEqual(got["starts"], [0.0, 2.0, 4.0, 9.0]); self.assertEqual(got["levels"][1], {"gain_db": -6.0})
        self.assertTrue(all(Path(i).parent == Path(sheet).parent / "files" for i in got["inputs"][1:]))
        self.assertNotIn("cue_sheet", got)
        d = json.loads(Path(sheet).read_text(encoding="utf-8"))
        d["cues"][0]["file_offset"] = 0.3
        Path(sheet).write_text(json.dumps(d), encoding="utf-8")
        with self.assertRaises(ToolError) as cm:
            ap.expand_cue_sheet({"operation": "MIX_AT", "input": "prog", "cue_sheet": "sheet", "output": "out"}, {"sheet": sheet})
        self.assertIn("file_offset", str(cm.exception))
        d["cues"] = [dict(d["cues"][1], index=i) for i in range(8)]
        Path(sheet).write_text(json.dumps(d), encoding="utf-8")
        with self.assertRaises(ToolError) as cm:
            ap.expand_cue_sheet({"operation": "MIX_AT", "input": "prog", "cue_sheet": "sheet", "output": "out"}, {"sheet": sheet})
        self.assertIn("at most 7", str(cm.exception))
        with self.assertRaises(ToolError):
            ap.expand_cue_sheet({"operation": "MIX", "input": "prog", "cue_sheet": "sheet", "output": "out"}, {"sheet": sheet})


if __name__ == "__main__":
    unittest.main()
