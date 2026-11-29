"""ADR-175 / ADR-176 (roadmap step 21): the delivery presets `nle-layers` (the Remotion Skill's `pipeline --layers` on the user's Remotion project, the layers@1
manifest registered and read back, the editor timeline derived) and `loudness-set` (one delivery target per loudness version, the engine's `loudness -I -tp` of
the finished picture and `check --lufs --tp` per version), on the fake remotion-ffmpeg-skill (tests/fake_remotion.py) and the fake media engine.
Nothing here renders or measures: tests/test_integration.py::NleLayersLoudnessSetRealTests runs both on the real engines."""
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
from test_remotion import RfCaps, _Base, project, rf_adapter, rf_capabilities, rf_service  # noqa: E402

from video_agent.agent import delivery_presets as dp  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.agent.remotion import parse_remotion_requirements  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.models import Operation, Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import Service  # noqa: E402
from video_agent.service import _check_requirement_keys  # noqa: E402
from video_agent.tools.remotion import render_name  # noqa: E402


def reqs(d):
    return [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in d.items()]


class VocabularyTests(unittest.TestCase):
    def test_remotion_layers_only_where_the_skill_splits_a_composition(self):
        p = project(os.path.realpath(__import__("tempfile").mkdtemp()))
        self.assertEqual(parse_remotion_requirements({"remotion.comp": "Karaoke", "remotion.project": p, "remotion.layers": "true"}), {"comp": "Karaoke", "project": p, "layers": True})
        self.assertNotIn("layers", parse_remotion_requirements({"remotion.comp": "Karaoke", "remotion.project": p, "remotion.layers": "false"}))
        with self.assertRaises(EditRequirementError) as cm:
            parse_remotion_requirements({"remotion.comp": "PeakPulse", "remotion.project": p, "remotion.layers": True})
        self.assertIn("has none to split", str(cm.exception))
        with self.assertRaises(ValueError):
            _check_requirement_keys({"remotion.comp": "Pip", "remotion.project": p, "remotion.layers": True})
        with self.assertRaises(EditRequirementError):
            parse_remotion_requirements({"remotion.comp": "Captioned", "remotion.project": p, "remotion.layers": "maybe"})

    def test_what_nle_layers_implies_and_what_the_user_keeps(self):
        got = {r.key: r.value for r in dp.derived(reqs({"delivery.preset": "nle-layers", "remotion.comp": "Captioned"}))}
        self.assertEqual(got, {"remotion.layers": True, "delivery.timeline": "otio", "delivery.nle": "export"})
        got = {r.key: r.value for r in dp.derived(reqs({"delivery.preset": "key-fill,nle-layers", "delivery.timeline": "none", "delivery.nle": "none"}))}
        self.assertEqual(got, {}, "no composition named: no layers key; the user's own timeline keys stay")
        self.assertEqual(dp.derived(reqs({"delivery.preset": "key-fill"})), [])
        self.assertEqual(dp.derived(reqs({"remotion.comp": "Captioned"})), [])

    def test_loudness_versions_and_refusals(self):
        m = requirement_map(reqs({"delivery.preset": "loudness-set"}))
        p = dp.parse(m)
        self.assertEqual([t["loudness"]["lufs"] for t in dp.targets(p)], [-14.0, -23.0, -24.0])
        self.assertEqual([t["id"] for t in dp.targets(p)], ["loudness_streaming", "loudness_ebu_r128", "loudness_broadcast_jp"])
        p = dp.parse(requirement_map(reqs({"delivery.preset": "loudness-set", "delivery.preset.loudness": "ebu-r128"})))
        self.assertEqual([t["id"] for t in dp.targets(p)], ["loudness_ebu_r128"])
        for bad, msg in (({"delivery.preset": "loudness-set", "delivery.preset.loudness": "atsc"}, "not one of"), ({"delivery.preset": "key-fill", "delivery.preset.loudness": "streaming"}, "needs loudness-set"),
                         ({"delivery.preset": "loudness-set", "delivery.preset.loudness": "streaming,streaming"}, "distinct")):
            with self.assertRaises(dp.DeliveryPresetError, msg=str(bad)) as cm:
                dp.parse(requirement_map(reqs(bad)))
            self.assertIn(msg, str(cm.exception))
        _check_requirement_keys({"delivery.preset": "loudness-set", "delivery.preset.loudness": "streaming,ebu-r128"})


class AdapterTests(_Base):
    def run_op(self, args, comp="Captioned"):
        ad = rf_adapter(self.tmp)
        src = fake_media(self.tmp, duration=12.0)
        out = str(Path(ad.workspace) / "jobs" / "j" / "ops" / "m" / render_name(src, comp))
        return ad, src, out, ad.run(Operation(tool="remotion-ffmpeg-skill/pipeline", args=dict({"input": "src", "comp": comp, "project": project(self.tmp)}, **args, output="out"),
                                              inputs=["src"], outputs=["out", "out_layers"]), {"src": src, "out": out})

    def test_layers_flag_and_the_files_read_back(self):
        ad, src, out, r = self.run_op({"layers": True})
        self.assertTrue(r.ok, r.data)
        [argv] = self.rf_calls("pipeline")
        self.assertIn("--layers", argv)
        lay = r.data["layers"]
        self.assertEqual((lay["manifest"], lay["groups"], lay["frames"], lay["pix_fmt"]), (out[:-4] + ".layers.json", ["captions", "lower_thirds"], 360, ["yuva444p12le"]))
        self.assertTrue(all(os.path.isfile(f) for f in lay["files"]))
        _, _, _, r2 = self.run_op({"layers": False})
        self.assertNotIn("--layers", self.rf_calls("pipeline")[-1]); self.assertNotIn("layers", r2.data)

    def test_layers_that_the_files_do_not_bear_out_are_refused(self):
        for mode, why in (("layers_short", "has 359 frames"), ("layers_flat", "not ProRes with an alpha plane")):
            with self.subTest(mode=mode):
                os.environ["FAKE_RF_MODE"] = mode
                _, _, _, r = self.run_op({"layers": True})
                self.assertEqual((r.ok, r.data["error"]["code"]), (False, "INVALID_OUTPUT"))
                self.assertIn(why, r.data["error"]["message"])

    def test_refused_before_a_process(self):
        _, _, _, r = self.run_op({"layers": True}, comp="PeakPulse")
        self.assertEqual((r.ok, r.data["error"]["code"]), (False, "INVALID_REQUEST")); self.assertIn("no graphic groups", r.data["error"]["message"])
        ad = rf_adapter(self.tmp)
        del ad.contract["tools"][next(i for i, t in enumerate(ad.contract["tools"]) if t["name"] == "pipeline")]["inputSchema"]["properties"]["layers"]   # a checkout before 0.19.0
        src = fake_media(self.tmp, duration=12.0)
        out = str(Path(ad.workspace) / "o" / render_name(src, "Captioned"))
        r = ad.run(Operation(tool="remotion-ffmpeg-skill/pipeline", args={"input": "src", "comp": "Captioned", "project": project(self.tmp), "layers": True, "output": "out"}, inputs=["src"], outputs=["out"]),
                   {"src": src, "out": out})
        self.assertEqual((r.ok, r.data["error"]["code"]), (False, "INVALID_REQUEST")); self.assertIn("0.19.0 or later", r.data["error"]["message"])
        self.assertEqual(self.rf_calls("pipeline"), [])


class NleLayersPlanTests(_Base):
    def plan(self, reqs_=None, installed=True):
        self.svc = rf_service(self.tmp, installed=installed)
        self.media = fake_media(self.tmp, duration=16.0)
        base = {"delivery.preset": "nle-layers", "delivery.timeline": "none", "delivery.nle": "none"}
        return self.svc.plan([self.media], "generic", user_requirements=dict(base, **(reqs_ if reqs_ is not None else {"remotion.comp": "Captioned", "remotion.project": project(self.tmp)})))

    def test_a_plan_with_the_layers_manifest_as_a_planned_output(self):
        ir = self.plan()
        d = ir.doc
        self.assertEqual(self.svc.validate(ir).errors, [])
        [dec] = [x for x in d["decisions"] if x["subject"] == "video.measured_motion"]
        self.assertEqual((dec["type"], dec["approval"], dec["params"]["layers"]), ("TRANSFORM", "CONFIRM", True))
        self.assertIn("alpha ProRes 4444 file per graphic group", dec["decision"])
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "measured_motion")
        asset = list(d["assets"])[0]
        self.assertEqual((step["params"]["layers"], step["outputs"]), (True, [f"{asset}_measured_motion", f"{asset}_measured_motion_layers"]))
        out = next(o for o in d["plan"]["outputs"] if o["role"] == "NLE_LAYERS")
        self.assertEqual((out["logical"], out["format"], out["expected"]["comp"]), (f"{asset}_measured_motion_layers", "remotion-ffmpeg-skill/layers@1", "Captioned"))
        self.assertFalse([x for x in d["decisions"] if x["subject"] == "delivery_preset.nle-layers"])

    def test_the_timeline_of_the_cut_is_asked_for_with_the_layers(self):
        ir = self.plan({"remotion.comp": "Titled", "remotion.project": project(self.tmp)} | {"delivery.timeline": "otio", "delivery.nle": "export"})
        subjects = {x["subject"] for x in ir.doc["decisions"]}
        self.assertTrue({"timeline.export", "timeline.nle"} <= subjects, subjects)

    def test_without_a_composition_and_project_it_is_blocked_naming_them(self):
        for given in ({}, {"remotion.comp": "PeakPulse"}):
            ir = self.plan(given) if "remotion.comp" not in given else None
            if ir is None:
                with self.assertRaises(ValueError):
                    self.plan(given)
                continue
            blk = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.nle-layers")
            self.assertEqual(blk["approval"], "BLOCK")
            for word in ("remotion.comp", "remotion.project", "Captioned | Karaoke | Titled", "options.layer_export", "job.render_3d"):
                self.assertIn(word, blk["reason"])
            self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")

    def test_render_registers_the_manifest_and_reads_it_back(self):
        ir = self.plan()
        p = str(Path(self.tmp) / "p.json")
        from video_agent.project import load_ir, save_ir
        save_ir(ir, p)
        out = self.svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        [argv] = self.rf_calls("pipeline")
        self.assertIn("--layers", argv)
        art = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        self.assertTrue(art["path"].endswith("_Captioned.layers.json") and os.path.isfile(art["path"]), art["path"])
        items = {i["name"]: i for i in art["qa"]["items"]}
        self.assertEqual((items["nle_layers"]["status"], items["nle_layers_composite"]["status"]), ("PASS", "PASS"), items)
        self.assertRegex(items["nle_layers"]["observed"], r"^2 layer\(s\) of \d+ frames at 30.0 fps$")


class LoudnessSetPlanTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        import tempfile
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.media = fake_media(self.tmp, "talk.mp4", duration=16.0, lufs=-11.0)

    def tearDown(self):
        clear_modes()

    def test_one_loudness_target_per_version_each_with_its_own_check(self):
        svc = pipeline_service(self.tmp, caps=PipelineCaps())
        ir = svc.plan([self.media], "generic", user_requirements={"delivery.preset": "loudness-set"})
        d = ir.doc
        self.assertEqual((d["plan"]["status"], svc.validate(ir).errors), ("APPROVED", []), d["plan"]["summary"])
        t = {x["id"]: x for x in d["delivery"]["targets"] if x.get("set") == "loudness-set"}
        self.assertEqual({k: (v["loudness"]["lufs"], v["loudness"]["tp"], v["preset"]) for k, v in t.items()},
                         {"loudness_streaming": (-14.0, -1.0, None), "loudness_ebu_r128": (-23.0, -1.0, None), "loudness_broadcast_jp": (-24.0, -1.0, None)})
        steps = [s for s in d["plan"]["steps"] if s["skill"] in ("loudness_normalization", "delivery_check") and (s["params"] or {}).get("target", "").startswith("loudness_")]
        self.assertEqual([(s["skill"], s["tool"]) for s in steps], [("loudness_normalization", "ffmpeg-skill/loudness"), ("delivery_check", "ffmpeg-skill/check")] * 3)
        dec = next(x for x in d["decisions"] if x["subject"] == "delivery.loudness_ebu_r128")
        self.assertIn("-23 LUFS", dec["decision"]); self.assertIn("check --lufs -23 --tp -1", dec["decision"])
        from video_agent.execution.compiler import compile_ir
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        asset = list(d["assets"])[0]
        lo = {o.outputs[0]: o for o in ops if o.skill == "loudness_normalization"}
        self.assertEqual({k.rsplit("_delivery_", 1)[1]: (o.args["lufs"], o.args["tp"]) for k, o in lo.items()}, {"loudness_streaming": (-14.0, -1.0), "loudness_ebu_r128": (-23.0, -1.0), "loudness_broadcast_jp": (-24.0, -1.0)})
        ck = [o for o in ops if o.skill == "delivery_check" and o.args.get("lufs") is not None]
        self.assertEqual(sorted(o.args["lufs"] for o in ck), [-24.0, -23.0, -14.0])
        self.assertTrue(paths[f"{asset}_delivery_loudness_ebu_r128"].endswith("_loudness_ebu_r128.mp4"))
        ir2 = svc.plan([self.media], "generic", user_requirements={"delivery.preset": "loudness-set", "delivery.preset.loudness": "streaming,broadcast-jp"})
        self.assertEqual(sorted(x for x in {t["id"] for t in ir2.doc["delivery"]["targets"]} if x.startswith("loudness_")), ["loudness_broadcast_jp", "loudness_streaming"])

    def test_a_silent_source_is_blocked_not_set(self):
        svc = pipeline_service(self.tmp, caps=PipelineCaps(), audio=False)   # the fake engine probes a picture with no audio stream
        silent = fake_media(self.tmp, "silent.mp4", duration=16.0)
        ir = svc.plan([silent], "generic", user_requirements={"delivery.preset": "loudness-set"})
        blk = [x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.loudness-set"]
        self.assertTrue(blk and blk[0]["approval"] == "BLOCK" and "no audio stream" in blk[0]["reason"], [x["subject"] for x in ir.doc["decisions"]])
        self.assertFalse([x for x in ir.doc["decisions"] if x["subject"].startswith("delivery.loudness_")])

    def test_render_on_the_fake_engine_makes_three_versions(self):
        svc = pipeline_service(self.tmp, caps=PipelineCaps())
        r = plan_and_render(svc, [self.media], {"delivery.preset": "loudness-set"}, profile="generic", name="ls")
        self.assertEqual(r["out"]["execution"]["status"], "COMPLETED", r["out"]["execution"])
        names = sorted(a["logical_name"].rsplit("_delivery_", 1)[1] for a in r["out"]["artifacts"] if "_delivery_loudness_" in a["logical_name"])
        self.assertEqual(names, ["loudness_broadcast_jp", "loudness_ebu_r128", "loudness_streaming"])


def _real_ffmpeg_skill():
    ff = os.environ.get("VIDEO_AGENT_FFMPEG_SKILL_DIR")
    return ff if ff and (Path(ff) / "scripts" / "loudness.py").is_file() and shutil.which("ffmpeg") and shutil.which("ffprobe") else None


class LoudnessSetRealTests(unittest.TestCase):
    """ADR-176 on the real ffmpeg-skill: a 10 s picture with a tremolo tone, three versions made and measured again by the engine itself (loudness --measure-only),
    the video stream of each identical to the source's (stream copy)."""

    @classmethod
    def setUpClass(cls):
        cls.ff = _real_ffmpeg_skill()
        if not cls.ff:
            raise unittest.SkipTest("needs ffmpeg and an ffmpeg-skill checkout (VIDEO_AGENT_FFMPEG_SKILL_DIR)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_loudset_"))
        cls.src = str(Path(cls.tmp) / "src" / "loud.mp4")
        Path(cls.src).parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30000/1001:duration=10", "-f", "lavfi", "-i", "sine=frequency=300:duration=10,volume=0.3,tremolo=f=0.5:d=0.6",
                        "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-ar", "48000", "-ac", "2", cls.src], check=True)

    def _vmd5(self, path):
        return subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True, check=True).stdout.strip()

    def _lufs(self, path):
        r = subprocess.run([sys.executable, str(Path(self.ff) / "scripts" / "loudness.py"), path, "--measure-only", "--json"], capture_output=True, text=True)
        return float(json.loads(r.stdout[r.stdout.index("{"):])["measured"]["input_i"])

    def test_three_versions_each_at_its_target(self):
        svc = Service(workspace=str(Path(self.tmp) / "ws"))
        ir = svc.plan([self.src], "generic", user_requirements={"delivery.preset": "loudness-set"})
        self.assertEqual((svc.validate(ir).errors, ir.doc["plan"]["status"]), ([], "APPROVED"), ir.doc["plan"]["summary"])
        path = str(Path(svc.workspace) / "plans" / "loud.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        arts = {a["logical_name"].split("_delivery_", 1)[1]: a for a in out["artifacts"] if "_delivery_loudness_" in a["logical_name"]}
        want = {"loudness_streaming": -14.0, "loudness_ebu_r128": -23.0, "loudness_broadcast_jp": -24.0}
        self.assertEqual(sorted(arts), sorted(want))
        src_md5 = self._vmd5(self.src)
        for k, target in want.items():
            got = self._lufs(arts[k]["path"])
            row = next(i for i in arts[k]["qa"]["items"] if i["layer"] == "delivery" and i["name"] == "loudness")
            print(f"loudness-set {k}: {got:+.2f} LUFS (target {target:g}); engine check {row['status']} {row['observed']} vs {row['expected']}; video stream md5 equal: {self._vmd5(arts[k]['path']) == src_md5}")
            self.assertAlmostEqual(got, target, delta=0.5)
            self.assertEqual(row["status"], "PASS", row)
            self.assertEqual(self._vmd5(arts[k]["path"]), src_md5, "the picture is stream-copied")


def _real_remotion():
    d, proj = os.environ.get("VIDEO_AGENT_REMOTION_DIR"), os.environ.get("VIDEO_AGENT_REMOTION_PROJECT")
    return (d, proj) if d and proj and (Path(proj) / "node_modules" / "remotion" / "package.json").is_file() and _real_ffmpeg_skill() else None


class NleLayersRealTests(unittest.TestCase):
    """ADR-175 on the real remotion-ffmpeg-skill (0.19.0 or later) and a Remotion project whose `npm install` has run (VIDEO_AGENT_REMOTION_PROJECT; Remotion's browser
    is downloaded on its first render, so this is not run in CI): a 3 s picture with two captions, Captioned with `--layers`; the layer file is ProRes 4444 with an
    alpha plane and as many frames as the composite, the manifest is registered as an NLE_LAYERS artifact and read back."""

    @classmethod
    def setUpClass(cls):
        cls.rf = _real_remotion()
        if not cls.rf:
            raise unittest.SkipTest("needs ffmpeg-skill, VIDEO_AGENT_REMOTION_DIR and VIDEO_AGENT_REMOTION_PROJECT (an installed Remotion project)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_nlelayers_"))
        cls.src = str(Path(cls.tmp) / "src" / "talk.mp4")
        Path(cls.src).parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", cls.src], check=True)
        cls.srt = str(Path(cls.tmp) / "src" / "talk.srt")
        Path(cls.srt).write_text("1\n00:00:00,200 --> 00:00:01,400\nHello there\n\n2\n00:00:01,600 --> 00:00:02,800\nand goodbye\n", encoding="utf-8")

    def _probe(self, path):
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
                             "-of", "json", path], capture_output=True, text=True, check=True)
        return json.loads(pr.stdout)["streams"][0]

    def test_layers_of_the_captions_beside_the_composite(self):
        svc = Service(workspace=str(Path(self.tmp) / "ws"))
        ir = svc.plan([self.src], "generic", user_requirements={"delivery.preset": "nle-layers", "remotion.comp": "Captioned", "remotion.project": self.rf[1], "remotion.captions": self.srt,
                                                                "delivery.timeline": "none", "delivery.nle": "none"})
        self.assertEqual((svc.validate(ir).errors, ir.doc["plan"]["status"]), ([], "REVIEW"), ir.doc["plan"]["summary"])   # REVIEW: the render is CONFIRM
        path = str(Path(svc.workspace) / "plans" / "talk.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        lay = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        man = json.loads(Path(lay["path"]).read_text(encoding="utf-8"))
        comp = self._probe(man["composite"])
        files = [self._probe(x["file"]) for x in man["layers"]]
        print(f"nle-layers: {len(files)} layer(s) {[x['group'] for x in man['layers']]}: {files[0]['codec_name']} {files[0]['pix_fmt']} {files[0]['nb_read_frames']} frames {files[0]['r_frame_rate']}; composite {comp['nb_read_frames']} frames")
        self.assertTrue(all(f["codec_name"] == "prores" and f["pix_fmt"].startswith("yuva") for f in files), files)
        self.assertEqual({f["nb_read_frames"] for f in files} | {comp["nb_read_frames"]}, {"90"})
        self.assertEqual({i["name"]: i["status"] for i in lay["qa"]["items"]}, {"nle_layers": "PASS", "nle_layers_composite": "PASS"})


if __name__ == "__main__":
    unittest.main()
