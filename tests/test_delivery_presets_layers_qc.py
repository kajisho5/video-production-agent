"""ADR-183 / ADR-184 (roadmap step 21): `nle-layers` with the plan's own graphics elements (motion-graphics-skill's options.layer_export, no Remotion project
needed), and qc-skill's material checks named by the presets (a delivered graphic as a loop: `video.loop_seam_within_limit`; as a stinger: the alpha at its cut
point and the cut point inside its cover). The plan / render tests run on the fake engine, the fake motion-graphics-skill and the fake qc-skill; the classes at
the end run the same on the real Skills and skip without them (VIDEO_AGENT_FFMPEG_SKILL_DIR, VIDEO_AGENT_MOTION_GRAPHICS_DIR, VIDEO_AGENT_QC_DIR,
VIDEO_AGENT_REMOTION_DIR + VIDEO_AGENT_REMOTION_PROJECT)."""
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
from test_remotion import _Base as _RfBase, project, rf_service  # noqa: E402

from video_agent.agent import delivery_presets as dp  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.agent.finishing import parse_motion_options  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.execution.compiler import compile_ir  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import Service, _check_requirement_keys  # noqa: E402


def reqs(d):
    return [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in d.items()]


def rm(d):
    return requirement_map(reqs(d))


class VocabularyTests(unittest.TestCase):
    def test_layer_export_switch_states_codec_and_mode(self):
        self.assertEqual(parse_motion_options(rm({"motion.layer_export": "true"}))["options"], {"layer_export": {"alpha_codec": "prores4444", "alpha_mode": "straight"}})
        self.assertEqual(parse_motion_options(rm({"motion.layer_export": False}))["options"], {})
        with self.assertRaises(EditRequirementError):
            parse_motion_options(rm({"motion.layer_export": "maybe"}))
        _check_requirement_keys({"motion.lower_third": "Ann", "motion.layer_export": True})
        from video_agent.agent.finishing import GRAPHICS_LAYERS_SCHEMA
        from video_agent.tools.motion_graphics.adapter import LAYERS_SCHEMA
        self.assertEqual(GRAPHICS_LAYERS_SCHEMA, LAYERS_SCHEMA)

    def test_nle_layers_derives_the_graphics_layers_from_the_elements_asked_for(self):
        got = {r.key: r.value for r in dp.derived(reqs({"delivery.preset": "nle-layers", "motion.lower_third": "Ann"}))}
        self.assertEqual(got, {"motion.layer_export": True, "delivery.timeline": "otio", "delivery.nle": "export"})
        got = {r.key: r.value for r in dp.derived(reqs({"delivery.preset": "nle-layers", "motion.lower_third": "Ann", "motion.layer_export": False}))}
        self.assertNotIn("motion.layer_export", got, "the user's own false stays theirs")
        got = {r.key: r.value for r in dp.derived(reqs({"delivery.preset": "nle-layers", "motion.progress": False}))}
        self.assertNotIn("motion.layer_export", got, "a switch element set false asks for no element")
        self.assertEqual(dp.motion_elements(reqs({"motion.title": "Hi", "motion.layer_export": True, "motion.style": "news"})), ["motion.title"])

    def test_loop_seam_and_stinger_refinements(self):
        p = dp.parse(rm({"delivery.preset": "alpha-master,key-fill", "delivery.preset.loop_seam": "2", "delivery.preset.stinger": "0.5", "delivery.preset.stinger.cover": "0.3-0.8"}))
        self.assertEqual((p["loop_seam"], p["stinger"]), ({"max_seam_ratio": 2.0}, {"cut_point": 0.5, "cover": {"start": 0.3, "end": 0.8}}))
        t = {x["id"]: x for x in dp.targets(p)}
        self.assertEqual(t["alpha_master"]["qc"], ["video.alpha_mode_consistent", "video.alpha_edge_clean", "video.loop_seam_within_limit",
                                                   "video.stinger_opaque_at_cut_point", "video.stinger_cut_point_in_cover"])
        self.assertEqual(t["key_fill"]["qc"], ["video.key_fill_match", "video.alpha_mode_consistent", "video.loop_seam_within_limit"])
        self.assertNotIn("stinger", t["key_fill"], "a fill has no alpha plane: the stinger is the alpha master's")
        p = dp.parse(rm({"delivery.preset": "alpha-master", "delivery.preset.stinger": 1}))
        self.assertEqual(dp.targets(p)[0]["qc"][-1], "video.stinger_opaque_at_cut_point", "no cover stated: no cover check")
        for bad, msg in (({"delivery.preset": "aspect-set", "delivery.preset.loop_seam": 2}, "needs one of key-fill"),
                         ({"delivery.preset": "key-fill", "delivery.preset.loop_seam": 0}, "from 0.1 to 100"),
                         ({"delivery.preset": "key-fill", "delivery.preset.loop_seam": "nan"}, "from 0.1 to 100"),
                         ({"delivery.preset": "key-fill", "delivery.preset.stinger": 0.5}, "needs alpha-master"),
                         ({"delivery.preset": "alpha-master", "delivery.preset.stinger": -1}, "from 0 to 600"),
                         ({"delivery.preset": "alpha-master", "delivery.preset.stinger.cover": "0-1"}, "stinger is not"),
                         ({"delivery.preset": "alpha-master", "delivery.preset.stinger": 0.5, "delivery.preset.stinger.cover": "0.8-0.3"}, "end after"),
                         ({"delivery.preset": "alpha-master", "delivery.preset.stinger": 0.5, "delivery.preset.stinger.cover": "soon"}, "start-end"),
                         ({"delivery.preset.loop_seam": 2}, "ambiguous")):
            with self.assertRaises(dp.DeliveryPresetError, msg=str(bad)) as cm:
                dp.parse(rm(bad))
            self.assertIn(msg, str(cm.exception))
        _check_requirement_keys({"delivery.preset": "alpha-master", "delivery.preset.loop_seam": 2, "delivery.preset.stinger": 0.5, "delivery.preset.stinger.cover": "0.2-0.9"})


class GraphicsLayersPlanTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.media = fake_media(self.tmp, "talk.mp4")
        self.svc = pipeline_service(self.tmp, caps=PipelineCaps())

    def tearDown(self):
        clear_modes()

    def plan(self, extra=None, text=""):
        return self.svc.plan([self.media], "generic", request_text=text, user_requirements=dict({"motion.lower_third": "Ann Lee", "motion.title": "Opening", "motion.title.end": 3,
                                                                                                "delivery.timeline": "none", "delivery.nle": "none"}, **(extra or {})))

    def test_nle_layers_without_remotion_plans_the_element_layers(self):
        ir = self.plan(text="レイヤー別で")
        d = ir.doc
        self.assertEqual(self.svc.validate(ir).errors, [])
        self.assertFalse([x for x in d["decisions"] if x["subject"] == "delivery_preset.nle-layers"], "the plan's own elements are the layers: no BLOCK")
        opt = next(x for x in d["decisions"] if x["subject"] == "graphics.options")
        self.assertEqual(opt["params"]["options"]["layer_export"], {"alpha_codec": "prores4444", "alpha_mode": "straight"})
        asset = list(d["assets"])[0]
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "motion_graphics")
        self.assertEqual(step["outputs"], [f"{asset}_graphics", f"{asset}_graphics_layers"])
        out = next(o for o in d["plan"]["outputs"] if o["role"] == "NLE_LAYERS")
        self.assertEqual((out["logical"], out["format"], out["expected"]["composite"], len(out["expected"]["elements"])),
                         (f"{asset}_graphics_layers", "motion-graphics/layers@1", f"{asset}_graphics", 2))
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        op = next(o for o in ops if o.skill == "motion_graphics")
        self.assertEqual(op.args["options"]["layer_export"], {"directory": f"{asset}_graphics_layers", "alpha_codec": "prores4444", "alpha_mode": "straight"})
        self.assertEqual(Path(paths[f"{asset}_graphics_layers"]).name, "manifest.json")
        self.assertEqual(Path(paths[f"{asset}_graphics_layers"]).parent.parent, Path(paths[f"{asset}_graphics"]).parent)
        self.assertIn(f"{asset}_graphics_layers", op.outputs)

    def test_no_element_and_no_remotion_is_still_one_block_naming_both(self):
        ir = self.svc.plan([self.media], "generic", user_requirements={"delivery.preset": "nle-layers"})
        blk = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.nle-layers")
        self.assertEqual(blk["approval"], "BLOCK")
        for word in ("motion.lower_third", "options.layer_export", "remotion.comp", "remotion.project", "job.render_3d"):
            self.assertIn(word, blk["reason"])
        ir = self.plan({"delivery.preset": "nle-layers", "motion.layer_export": False})
        blk = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.nle-layers")
        self.assertIn("set to false here", blk["reason"])

    def test_layer_export_needs_an_element(self):
        with self.assertRaises(ValueError):
            self.svc.plan([self.media], "generic", user_requirements={"motion.layer_export": True})

    def test_render_registers_the_manifest_and_reads_it_back(self):
        r = plan_and_render(self.svc, [self.media], {"delivery.preset": "nle-layers", "motion.lower_third": "Ann Lee", "motion.title": "Opening", "motion.title.end": 3,
                                                     "delivery.timeline": "none", "delivery.nle": "none"}, profile="generic", name="gl")
        out = r["out"]
        self.assertEqual(out["execution"]["status"], "COMPLETED", out["execution"])
        art = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        self.assertEqual(Path(art["path"]).name, "manifest.json")
        items = {i["name"]: i for i in art["qa"]["items"]}
        self.assertEqual((items["nle_layers"]["status"], items["nle_layers_composite"]["status"]), ("PASS", "PASS"), items)
        self.assertIn("2 element layer(s) (prores4444, alpha straight)", items["nle_layers"]["observed"])
        self.assertEqual(items["nle_layers_frames"]["status"], "PASS", items["nle_layers_frames"])
        # a layer file changed after the render is found by the read-back
        man = json.loads(Path(art["path"]).read_text())
        Path(art["path"]).parent.joinpath(man["layers"][0]["file"]).write_bytes(b"changed")
        from video_agent.qa.checks import _graphics_layers_items
        again = {i.name: i for i in _graphics_layers_items("x", art["path"], None, [x["id"] for x in man["layers"]])}
        self.assertEqual(again["nle_layers"].status, "FAIL")
        self.assertIn("missing or changed", again["nle_layers"].observed)


class RemotionSkippedGroupTests(_RfBase):
    """ADR-183: the real remotion-ffmpeg-skill 0.21.0 lists a Titled group with nothing on screen (chapters, when none is asked for) with no file and its reason;
    the adapter and QA take it as no layer, said in the result, instead of refusing the render (it was refused before: measured)."""

    def test_titled_layers_with_a_skipped_group(self):
        svc = rf_service(self.tmp)
        media = fake_media(self.tmp, duration=16.0)
        ir = svc.plan([media], "generic", user_requirements={"delivery.preset": "nle-layers", "remotion.comp": "Titled", "remotion.project": project(self.tmp),
                                                              "delivery.timeline": "none", "delivery.nle": "none"})
        p = str(Path(self.tmp) / "p.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out.get("execution"))
        art = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        items = {i["name"]: i for i in art["qa"]["items"]}
        self.assertEqual(items["nle_layers"]["status"], "PASS", items)
        self.assertIn("1 group(s) with nothing on screen: chapters", items["nle_layers"]["observed"])


class MaterialQcTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.alpha = fake_media(self.tmp, "graphic.mov", pix_fmt="rgba")
        self.svc = pipeline_service(self.tmp, caps=PipelineCaps())

    def tearDown(self):
        clear_modes()
        os.environ.pop("FAKE_QC_VIDEO_SEAM_RATIO", None)
        os.environ.pop("FAKE_QC_STINGER", None)

    def test_the_plan_names_the_checks(self):
        ir = self.svc.plan([self.alpha], "generic", user_requirements={"delivery.preset": "alpha-master", "delivery.preset.loop_seam": 1.5,
                                                                       "delivery.preset.stinger": 1.0, "delivery.preset.stinger.cover": "0.5-1.5"})
        dec = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery.alpha_master")
        for c in ("video.loop_seam_within_limit", "video.stinger_opaque_at_cut_point", "video.stinger_cut_point_in_cover"):
            self.assertIn(c, dec["decision"])
        t = next(x for x in ir.doc["delivery"]["targets"] if x["id"] == "alpha_master")
        self.assertEqual((t["loop_seam"], t["stinger"]), ({"max_seam_ratio": 1.5}, {"cut_point": 1.0, "cover": {"start": 0.5, "end": 1.5}}))

    def test_render_runs_the_material_checks_on_the_delivered_files(self):
        req = {"delivery.preset": "alpha-master,key-fill", "delivery.preset.loop_seam": 1.5, "delivery.preset.stinger": 1.0, "delivery.preset.stinger.cover": "0.5-1.5"}
        r = plan_and_render(self.svc, [self.alpha], req, profile="generic", name="m1")
        self.assertEqual(r["out"]["execution"]["status"], "COMPLETED", r["out"]["execution"])
        arts = {a["logical_name"].rsplit("_delivery_", 1)[-1]: a for a in r["out"]["artifacts"] if "_delivery_" in a["logical_name"]}
        am = {i["name"]: i["status"] for i in arts["alpha_master"]["qa"]["items"] if i["layer"] == "qc"}
        self.assertEqual({k: am[k] for k in ("video.loop_seam_within_limit", "video.stinger_opaque_at_cut_point", "video.stinger_cut_point_in_cover")},
                         {"video.loop_seam_within_limit": "PASS", "video.stinger_opaque_at_cut_point": "PASS", "video.stinger_cut_point_in_cover": "PASS"})
        kf = {i["name"]: i["status"] for i in arts["key_fill"]["qa"]["items"] if i["layer"] == "qc"}
        self.assertEqual(kf.get("video.loop_seam_within_limit"), "PASS")
        self.assertNotIn("video.stinger_opaque_at_cut_point", kf)
        os.environ["FAKE_QC_VIDEO_SEAM_RATIO"] = "3.0"
        os.environ["FAKE_QC_STINGER"] = "not_opaque"
        r = plan_and_render(self.svc, [self.alpha], dict(req, **{"delivery.preset.stinger.cover": "1.2-1.5"}), profile="generic", name="m2")
        am = {i["name"]: i for i in next(a for a in r["out"]["artifacts"] if a["logical_name"].endswith("_delivery_alpha_master"))["qa"]["items"] if i["layer"] == "qc"}
        self.assertEqual({k: am[k]["status"] for k in ("video.loop_seam_within_limit", "video.stinger_opaque_at_cut_point", "video.stinger_cut_point_in_cover")},
                         {"video.loop_seam_within_limit": "FAIL", "video.stinger_opaque_at_cut_point": "FAIL", "video.stinger_cut_point_in_cover": "FAIL"})
        self.assertIn("VIDEO_LOOP_SEAM_JUMP", am["video.loop_seam_within_limit"]["observed"])

    def test_without_qc_skill_it_is_said_not_passed(self):
        svc = pipeline_service(self.tmp, caps=PipelineCaps(missing=("qc",)), skills=["video-editing"])
        r = plan_and_render(svc, [self.alpha], {"delivery.preset": "alpha-master", "delivery.preset.loop_seam": 1.5}, profile="generic", name="m3")
        items = [i for i in next(a for a in r["out"]["artifacts"] if a["logical_name"].endswith("_delivery_alpha_master"))["qa"]["items"] if i["name"] == "video.loop_seam_within_limit"]
        self.assertTrue(items and items[0]["status"] == "WARN" and items[0]["observed"].startswith("not checked"), items)


# ---------------------------------------------------------------- the real Skills

def _dir(var, probe):
    d = os.environ.get(var)
    return d if d and (Path(d) / probe).exists() else None


def _probe(path):
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
                         "-of", "json", path], capture_output=True, text=True, check=True)
    return json.loads(pr.stdout)["streams"][0]


class GraphicsLayersRealTests(unittest.TestCase):
    """ADR-183 on the real motion-graphics-skill and ffmpeg-skill: 「レイヤー別で」 with a lower third and a title on a 4 s picture, no Remotion project: the composite and
    one ProRes 4444 layer per element, the manifest read back. At 30 fps every layer has the composite's frames and the layers over the clean picture give the
    composite back. At 30000/1001 the Skill draws the layers at 2997/100 (one frame more over 4 s): QA's `nle_layers_frames` says so (FAIL), never a pass."""

    @classmethod
    def setUpClass(cls):
        cls.ff = _dir("VIDEO_AGENT_FFMPEG_SKILL_DIR", "scripts/background.py")
        cls.mg = _dir("VIDEO_AGENT_MOTION_GRAPHICS_DIR", "src/motion_graphics/layerexport.py")
        if not (cls.ff and cls.mg and shutil.which("ffmpeg")):
            raise unittest.SkipTest("needs ffmpeg, an ffmpeg-skill (VIDEO_AGENT_FFMPEG_SKILL_DIR) and a motion-graphics-skill with layer export (VIDEO_AGENT_MOTION_GRAPHICS_DIR)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_glayers_"))
        (Path(cls.tmp) / "src").mkdir()

    def _source(self, rate):
        p = str(Path(self.tmp) / "src" / f"talk_{rate.replace('/', '_')}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate={rate}:duration=4", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                        "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", p], check=True)
        return p

    def _render(self, src, name):
        svc = Service(workspace=str(Path(self.tmp) / name))
        ir = svc.plan([src], "generic", request_text="レイヤー別で", user_requirements={"motion.lower_third": "Ann Lee", "motion.lower_third.start": 0.5, "motion.lower_third.end": 3.5,
                                                                                        "motion.title": "Opening", "motion.title.end": 2, "delivery.timeline": "none", "delivery.nle": "none"})
        self.assertEqual(svc.validate(ir).errors, [])
        self.assertNotEqual(ir.doc["plan"]["status"], "BLOCKED", ir.doc["plan"]["summary"])
        self.assertFalse([x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.nle-layers"])
        path = str(Path(svc.workspace) / "plans" / f"{name}.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        lay = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        man = json.loads(Path(lay["path"]).read_text(encoding="utf-8"))
        folder = Path(lay["path"]).parent
        comp = folder.parent / man["programme"]["file"]
        pc = _probe(str(comp))
        files = {x["id"]: _probe(str(folder / x["file"])) for x in man["layers"]}
        qa = {i["name"]: i for i in lay["qa"]["items"]}
        print(f"graphics layers ({name}): {len(files)} layer(s): " + "; ".join(f"{k} {v['codec_name']} {v['pix_fmt']} {v['nb_read_frames']} frames {v['r_frame_rate']}" for k, v in files.items())
              + f"; composite {pc['codec_name']} {pc['nb_read_frames']} frames {pc['r_frame_rate']}; QA " + ", ".join(f"{k} {v['status']}" for k, v in qa.items())
              + f" ({qa['nle_layers_frames']['observed']})")
        self.assertEqual(len(files), 2)
        self.assertTrue(all(v["codec_name"] == "prores" and v["pix_fmt"].startswith("yuva") for v in files.values()), files)
        self.assertEqual((qa["nle_layers"]["status"], qa["nle_layers_composite"]["status"]), ("PASS", "PASS"))
        return src, man, folder, comp, pc, files, qa

    def test_element_layers_beside_the_composite_at_30fps(self):
        src, man, folder, comp, pc, files, qa = self._render(self._source("30"), "fps30")
        self.assertEqual({v["nb_read_frames"] for v in files.values()} | {v["r_frame_rate"] for v in files.values()}, {pc["nb_read_frames"], pc["r_frame_rate"]})
        self.assertEqual(qa["nle_layers_frames"]["status"], "PASS")
        # the layers laid over the clean picture (in the manifest's order) give the burned programme back; the clean picture is the source (no edit before the graphics)
        args = ["ffmpeg", "-v", "error", "-i", src] + [x for f in man["layers"] for x in ("-i", str(folder / f["file"]))]
        chain, prev = [], "[0:v]"
        for i in range(1, len(man["layers"]) + 1):
            chain.append(f"{prev}[{i}:v]overlay=0:0:format=auto[o{i}]")
            prev = f"[o{i}]"
        rebuilt = str(Path(self.tmp) / "rebuilt.mp4")
        subprocess.run(args + ["-filter_complex", ";".join(chain), "-map", prev, "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-y", rebuilt], check=True)
        psnr = subprocess.run(["ffmpeg", "-v", "info", "-i", rebuilt, "-i", str(comp), "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
        avg = float(psnr.rsplit("average:", 1)[1].split()[0]) if "average:" in psnr else 0.0
        print(f"graphics layers over the clean picture vs the composite: PSNR {avg:.2f} dB")
        self.assertGreaterEqual(avg, 30.0)

    def test_an_ntsc_rate_programme_is_reported_not_passed(self):
        _src, _man, _folder, _comp, pc, files, qa = self._render(self._source("30000/1001"), "fps2997")
        if {v["r_frame_rate"] for v in files.values()} == {pc["r_frame_rate"]} and {v["nb_read_frames"] for v in files.values()} == {pc["nb_read_frames"]}:
            self.assertEqual(qa["nle_layers_frames"]["status"], "PASS")   # a motion-graphics-skill that draws the canvas at the programme's own rate
        else:
            self.assertEqual(qa["nle_layers_frames"]["status"], "FAIL", qa["nle_layers_frames"])


class MaterialQcRealTests(unittest.TestCase):
    """ADR-184 on the real ffmpeg-skill and qc-skill: a 4 s alpha graphic delivered as an alpha master. A loop made of a whole number of periods passes the seam
    check; the same loop cut one period-fraction short fails it. A stinger opaque in its middle passes at a cut point there and fails at one in its transparent tail."""

    @classmethod
    def setUpClass(cls):
        cls.ff = _dir("VIDEO_AGENT_FFMPEG_SKILL_DIR", "scripts/export.py")
        cls.qc = _dir("VIDEO_AGENT_QC_DIR", "src/qc_skill/measurements/video_loop_seam.py")
        if not (cls.ff and cls.qc and shutil.which("ffmpeg")):
            raise unittest.SkipTest("needs ffmpeg, an ffmpeg-skill 4.x (VIDEO_AGENT_FFMPEG_SKILL_DIR) and qc-skill 1.4+ (VIDEO_AGENT_QC_DIR)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_material_"))
        (Path(cls.tmp) / "src").mkdir()

    def _graphic(self, name, d, vf=None):
        """A 640x360 30 fps QuickTime Animation graphic with alpha: a white bar swinging across the frame with a period of 2 s over blue (`vf` None), or the blue frame through `vf`."""
        p = str(Path(self.tmp) / "src" / name)
        bg = ["-f", "lavfi", "-i", f"color=c=0x2060ff:s=640x360:r=30:d={d}"]
        if vf is None:
            args = bg + ["-f", "lavfi", "-i", f"color=c=white:s=80x120:r=30:d={d}", "-filter_complex", "[0:v][1:v]overlay=x='280+200*sin(2*PI*t/2)':y=120,format=rgba"]
        else:
            args = bg + ["-vf", "format=rgba," + vf]
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + args + ["-c:v", "qtrle", p], check=True)
        return p

    def _render(self, src, name, reqs):
        svc = Service(workspace=str(Path(self.tmp) / name))
        ir = svc.plan([src], "generic", user_requirements=reqs)
        self.assertEqual((svc.validate(ir).errors, ir.doc["plan"]["status"]), ([], "APPROVED"), ir.doc["plan"]["summary"])
        path = str(Path(svc.workspace) / "plans" / f"{name}.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        art = next(a for a in out["artifacts"] if a["logical_name"].endswith("_delivery_alpha_master"))
        return {i["name"]: i for i in art["qa"]["items"] if i["layer"] == "qc"}

    def test_loop_seam(self):
        # a bar swinging with a period of 2 s: 4 s is two whole periods (the last frame runs into the first), 3.5 s is not
        for name, d, want in (("loop_whole", 4.0, "PASS"), ("loop_short", 3.5, "FAIL")):
            src = self._graphic(f"{name}.mov", d)
            got = self._render(src, name, {"delivery.preset": "alpha-master", "delivery.preset.loop_seam": 2.0})
            print(f"loop seam {name} ({d:g} s): {got['video.loop_seam_within_limit']['status']} {got['video.loop_seam_within_limit']['observed']}")
            self.assertEqual(got["video.loop_seam_within_limit"]["status"], want, got)

    def test_stinger_cut_point(self):
        # opaque from 1.0 to 3.0 s, fading out after 3.0 s; the cover is stated as 1.0-3.0
        src = self._graphic("stinger.mov", 4.0, "fade=t=in:st=0:d=1:alpha=1,fade=t=out:st=3:d=1:alpha=1")
        for cut, want_opaque, want_cover in ((2.0, "PASS", "PASS"), (3.5, "FAIL", "FAIL")):
            got = self._render(src, f"st_{int(cut * 10)}", {"delivery.preset": "alpha-master", "delivery.preset.stinger": cut, "delivery.preset.stinger.cover": "1.0-3.0"})
            print(f"stinger cut point {cut:g} s: opaque {got['video.stinger_opaque_at_cut_point']['status']} ({got['video.stinger_opaque_at_cut_point']['observed'][:160]}); "
                  f"in cover {got['video.stinger_cut_point_in_cover']['status']}")
            self.assertEqual((got["video.stinger_opaque_at_cut_point"]["status"], got["video.stinger_cut_point_in_cover"]["status"]), (want_opaque, want_cover), got)


class RemotionKaraokeTitledLayersRealTests(unittest.TestCase):
    """ADR-175 measured further (ADR-183): Karaoke and Titled with `--layers` on the real remotion-ffmpeg-skill and an installed Remotion project
    (VIDEO_AGENT_REMOTION_PROJECT; Remotion's browser is downloaded on the first render, so not run in CI). Titled carries two groups (lower thirds and scene titles):
    every layer is ProRes 4444 with alpha and as many frames as the composite, the manifest read back."""

    @classmethod
    def setUpClass(cls):
        cls.rd, cls.proj = os.environ.get("VIDEO_AGENT_REMOTION_DIR"), os.environ.get("VIDEO_AGENT_REMOTION_PROJECT")
        if not (cls.rd and cls.proj and (Path(cls.proj) / "node_modules" / "remotion" / "package.json").is_file() and _dir("VIDEO_AGENT_FFMPEG_SKILL_DIR", "scripts/probe.py")):
            raise unittest.SkipTest("needs ffmpeg-skill, VIDEO_AGENT_REMOTION_DIR and VIDEO_AGENT_REMOTION_PROJECT (an installed Remotion project)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_rlayers_"))
        src = Path(cls.tmp) / "src"
        src.mkdir()
        cls.src = str(src / "talk.mp4")
        # two shots (a hard cut at 2 s) so Titled has two measured scenes; 4 s, 640x360, 30 fps, a tone
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2", "-f", "lavfi", "-i", "smptebars=size=640x360:rate=30:duration=2",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a", "-shortest",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", cls.src], check=True)
        cls.srt = str(src / "talk.srt")
        Path(cls.srt).write_text("1\n00:00:00,200 --> 00:00:01,600\nHello there everyone\n\n2\n00:00:02,200 --> 00:00:03,600\nand goodbye now\n", encoding="utf-8")
        cls.opts = str(src / "titled.json")
        Path(cls.opts).write_text(json.dumps({"lowerThirds": [{"text": "Ann Lee", "sub": "Speaker", "start": 0.3, "end": 1.8}], "sceneTitles": ["One", "Two"]}), encoding="utf-8")

    def _run(self, name, comp, extra):
        svc = Service(workspace=str(Path(self.tmp) / name))
        ir = svc.plan([self.src], "generic", user_requirements=dict({"delivery.preset": "nle-layers", "remotion.comp": comp, "remotion.project": self.proj,
                                                                     "delivery.timeline": "none", "delivery.nle": "none"}, **extra))
        self.assertEqual(svc.validate(ir).errors, [])
        self.assertNotEqual(ir.doc["plan"]["status"], "BLOCKED", ir.doc["plan"]["summary"])
        path = str(Path(svc.workspace) / "plans" / "talk.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        lay = next(a for a in out["artifacts"] if a["type"] == "NLE_LAYERS")
        man = json.loads(Path(lay["path"]).read_text(encoding="utf-8"))
        comp_p = _probe(man["composite"])
        files = {x["group"]: _probe(x["file"]) for x in man["layers"] if x.get("file")}
        skipped = [x["group"] for x in man["layers"] if not x.get("file")]
        print(f"nle-layers {comp}: {len(files)} layer(s) (skipped: {skipped}): " + "; ".join(f"{g} {v['codec_name']} {v['pix_fmt']} {v['nb_read_frames']} frames {v['r_frame_rate']}" for g, v in files.items())
              + f"; composite {comp_p['nb_read_frames']} frames; manifest frames {man.get('frames')}")
        self.assertTrue(files and all(v["codec_name"] == "prores" and v["pix_fmt"].startswith("yuva") for v in files.values()), files)
        self.assertEqual({v["nb_read_frames"] for v in files.values()}, {comp_p["nb_read_frames"]})
        self.assertEqual({i["name"]: i["status"] for i in lay["qa"]["items"]}, {"nle_layers": "PASS", "nle_layers_composite": "PASS"})
        return files

    def test_karaoke(self):
        self._run("karaoke", "Karaoke", {"remotion.captions": self.srt})

    def test_titled_two_groups(self):
        files = self._run("titled", "Titled", {"remotion.options": self.opts})
        self.assertGreaterEqual(len(files), 2, files)


class LoudnessCeilingRealTests(unittest.TestCase):
    """ADR-176 measured further (ADR-184): material whose peaks reach the true-peak ceiling. A quiet tone with full-scale clicks cannot be raised to -14 LUFS without
    passing -1 dBTP; each version is measured again by the media engine (`loudness --measure-only`): its true peak at or under the ceiling, and the engine's `check`
    row in QA as the engine judged it."""

    @classmethod
    def setUpClass(cls):
        cls.ff = _dir("VIDEO_AGENT_FFMPEG_SKILL_DIR", "scripts/loudness.py")
        if not (cls.ff and shutil.which("ffmpeg")):
            raise unittest.SkipTest("needs ffmpeg and an ffmpeg-skill checkout (VIDEO_AGENT_FFMPEG_SKILL_DIR)")
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix="va_loudceil_"))
        cls.src = str(Path(cls.tmp) / "src" / "hot.mp4")
        Path(cls.src).parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30000/1001:duration=10", "-f", "lavfi", "-i",
                        "aevalsrc=0.03*sin(2*PI*300*t)+0.97*lt(mod(t\\,0.5)\\,0.004)*sin(2*PI*2000*t):s=48000:d=10", "-shortest", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", cls.src], check=True)

    def _measured(self, path):
        r = subprocess.run([sys.executable, str(Path(self.ff) / "scripts" / "loudness.py"), path, "--measure-only", "--json"], capture_output=True, text=True)
        m = json.loads(r.stdout[r.stdout.index("{"):])["measured"]
        return float(m["input_i"]), float(m["input_tp"])

    def test_versions_hold_the_ceiling(self):
        i0, tp0 = self._measured(self.src)
        svc = Service(workspace=str(Path(self.tmp) / "ws"))
        ir = svc.plan([self.src], "generic", user_requirements={"delivery.preset": "loudness-set"})
        self.assertEqual((svc.validate(ir).errors, ir.doc["plan"]["status"]), ([], "APPROVED"), ir.doc["plan"]["summary"])
        path = str(Path(svc.workspace) / "plans" / "hot.project.json")
        save_ir(ir, path)
        out = svc.render(load_ir(path), path, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution", {}).get("failed_op"))
        arts = {a["logical_name"].split("_delivery_", 1)[1]: a for a in out["artifacts"] if "_delivery_loudness_" in a["logical_name"]}
        print(f"loudness ceiling: source {i0:+.2f} LUFS, true peak {tp0:+.2f} dBTP")
        for k, (target, ceiling) in {"loudness_streaming": (-14.0, -1.0), "loudness_ebu_r128": (-23.0, -1.0), "loudness_broadcast_jp": (-24.0, -1.0)}.items():
            i1, tp1 = self._measured(arts[k]["path"])
            rows = {i["name"]: i for i in arts[k]["qa"]["items"] if i["layer"] == "delivery"}
            print(f"loudness ceiling {k}: {i1:+.2f} LUFS (target {target:g}), true peak {tp1:+.2f} dBTP (ceiling {ceiling:g}); engine check: "
                  + ", ".join(f"{n} {rows[n]['status']} {rows[n]['observed']}" for n in rows if "loud" in n or "peak" in n))
            self.assertLessEqual(tp1, ceiling + 0.1, f"{k}: the ceiling is held")
            # a version the ceiling kept away from its target is the engine's FAIL in QA, never a pass
            self.assertEqual(rows["loudness"]["status"], "PASS" if abs(i1 - target) <= 2.0 else "FAIL", rows["loudness"])


if __name__ == "__main__":
    unittest.main()
