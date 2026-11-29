"""ADR-162 (roadmap step 21): delivery presets for broadcast and NLE on the fake engine and the fake qc-skill: key-fill (two files, the same frames, a qc
key / fill check), alpha-master, intermediate and aspect-set targets, a BLOCK that names what this agent cannot make (a PNG sequence; nle-layers without a
Remotion project: ADR-175, loudness-set: ADR-176, tests/test_nle_layers_loudness_set.py), and blender-skill's alpha mode and passes in the render_3d handoff. tests/test_integration.py::DeliveryPresetsRealTests runs them on the real engines."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import PipelineCaps, clear_modes, fake_media, pipeline_service, plan_and_render  # noqa: E402
from video_agent.agent import delivery_presets as dp  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.service import _check_requirement_keys  # noqa: E402


def rm(d):
    return requirement_map([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in d.items()])


class VocabularyTests(unittest.TestCase):
    def test_refusals_and_defaults(self):
        self.assertIsNone(dp.parse(rm({})))
        p = dp.parse(rm({"delivery.preset": "key-fill,intermediate"}))
        self.assertEqual((p["names"], p["alpha_mode"], p["codec"]), (["key-fill", "intermediate"], None, None))
        for bad, msg in (({"delivery.preset": "prores"}, "not a delivery preset"), ({"delivery.preset": "key-fill,key-fill"}, "distinct"), ({"delivery.preset.alpha_mode": "straight"}, "ambiguous"),
                         ({"delivery.preset": "intermediate", "delivery.preset.alpha_mode": "straight"}, "needs key-fill or alpha-master"),
                         ({"delivery.preset": "key-fill", "delivery.preset.alpha_mode": "mixed"}, "straight, premultiplied"),
                         ({"delivery.preset": "alpha-master", "delivery.preset.codec": "dnxhr-hq"}, "prores4444"), ({"delivery.preset": "intermediate", "delivery.preset.codec": "prores4444"}, "dnxhr-hq"),
                         ({"delivery.preset": "key-fill", "delivery.preset.codec": "prores4444"}, "needs alpha-master or intermediate"),
                         ({"delivery.preset": "key-fill", "delivery.preset.aspects": "16:9"}, "needs aspect-set"), ({"delivery.preset": "aspect-set", "delivery.preset.aspects": "4:3"}, "not one of")):
            with self.assertRaises(dp.DeliveryPresetError, msg=str(bad)) as cm:
                dp.parse(rm(bad))
            self.assertIn(msg, str(cm.exception))
        _check_requirement_keys({"delivery.preset": "key-fill", "delivery.preset.alpha_mode": "premultiplied"})

    def test_phrases_name_a_preset_and_the_user_key_wins(self):
        self.assertEqual(dp.phrases("キーフィルで2本、1080i59.94相当の尺で"), ["key-fill"])
        self.assertEqual(dp.phrases("key and fill please"), ["key-fill"])
        self.assertEqual(dp.phrases("レイヤー別でください"), ["nle-layers"])
        self.assertEqual(dp.phrases("キーフィルで、レイヤー別でも"), ["key-fill", "nle-layers"])
        self.assertEqual(dp.phrases("make it pop"), [])

    def test_blender_handoff_names_alpha_mode_and_passes_from_the_pin(self):
        from video_agent.skills.handoff_contracts import HandoffParameterError, PINS, parse_param
        p = PINS["render_3d"]
        self.assertEqual((parse_param(p, "alpha_mode", "premultiplied"), parse_param(p, "passes", "beauty,ao,mist")), ("premultiplied", "beauty,ao,mist"))
        for name, v, msg in (("alpha_mode", "mixed", "one of straight, premultiplied"), ("passes", "beauty,depth", "not one of"), ("passes", "beauty,beauty", "distinct"),
                             ("passes", "shadow,object_index", "not all offered by one render engine")):
            with self.assertRaises(HandoffParameterError) as cm:
                parse_param(p, name, v)
            self.assertIn(msg, str(cm.exception))


class PlanTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.alpha = fake_media(self.tmp, "graphic.mov", pix_fmt="rgba")
        self.flat = fake_media(self.tmp, "flat.mp4")

    def tearDown(self):
        clear_modes()

    def _svc(self):
        return pipeline_service(self.tmp, caps=PipelineCaps())

    def test_key_fill_plans_two_files_of_the_same_frames_and_a_qc_check(self):
        svc = self._svc()
        ir = svc.plan([self.alpha], "generic", request_text="キーフィルで2本、1080i59.94相当の尺で")
        d = ir.doc
        self.assertEqual((d["plan"]["status"], svc.validate(ir).errors), ("APPROVED", []), d["plan"]["summary"])
        dec = next(x for x in d["decisions"] if x["subject"] == "delivery.key_fill")
        self.assertEqual((dec["type"], dec["approval"], dec["params"]["alpha_mode"], dec["params"]["qc"]), ("DELIVER", "AUTO", "premultiplied", ["video.key_fill_match", "video.alpha_mode_consistent"]))
        self.assertIn("the same frames", dec["decision"]); self.assertIn("video.key_fill_match", dec["decision"])
        asset = list(d["assets"])[0]
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "delivery_export" and s["params"]["target"] == "key_fill")
        self.assertEqual((step["params"]["preset"], step["params"]["alpha_mode"], step["outputs"]), ("key-fill", "premultiplied", [f"{asset}_delivery_key_fill", f"{asset}_delivery_key_fill_key"]))
        outs = {o["logical"]: o for o in d["plan"]["outputs"]}
        self.assertEqual(outs[f"{asset}_delivery_key_fill"]["format"], "key-fill"); self.assertEqual(outs[f"{asset}_delivery_key_fill_key"]["format"], "key-fill:key")
        tgt = next(t for t in d["delivery"]["targets"] if t["id"] == "key_fill")
        self.assertEqual((tgt["set"], tgt["key"], tgt["preset"]), ("key-fill", True, "key-fill"))

    def test_a_flat_source_is_blocked_not_keyed(self):
        svc = self._svc()
        ir = svc.plan([self.flat], "generic", user_requirements={"delivery.preset": "key-fill"})
        blk = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.key-fill")
        self.assertEqual(blk["approval"], "BLOCK"); self.assertIn("no alpha plane", blk["reason"]); self.assertIn("yuv420p", blk["reason"])
        self.assertFalse([x for x in ir.doc["decisions"] if x["subject"] == "delivery.key_fill"])
        self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")

    def test_key_fill_renders_two_artifacts_and_qc_checks_the_pair(self):
        svc = self._svc()
        r = plan_and_render(svc, [self.alpha], {"delivery.preset": "key-fill"}, profile="generic", name="kf")
        out, d = r["out"], r["ir"].doc
        self.assertEqual(out["execution"]["status"], "COMPLETED", out["execution"])
        arts = {a["logical_name"]: a for a in out["artifacts"]}
        asset = list(d["assets"])[0]
        fill, key = arts[f"{asset}_delivery_key_fill"], arts[f"{asset}_delivery_key_fill_key"]
        self.assertTrue(fill["path"].endswith("_key_fill.mov") and key["path"].endswith("_key_fill_key.mov"), (fill["path"], key["path"]))
        self.assertEqual(json.loads(Path(fill["path"]).read_text())["duration"], json.loads(Path(key["path"]).read_text())["duration"])
        items = {i["name"]: i for i in fill["qa"]["items"]}
        self.assertEqual(items["video.key_fill_match"]["status"], "PASS", items.get("video.key_fill_match"))
        self.assertEqual(items["video.key_fill_match"]["layer"], "qc")
        os.environ["FAKE_QC_KEYFILL"] = "mismatch"
        try:
            r2 = plan_and_render(svc, [self.alpha], {"delivery.preset": "key-fill"}, profile="generic", name="kf2")
        finally:
            os.environ.pop("FAKE_QC_KEYFILL", None)
        fill2 = next(a for a in r2["out"]["artifacts"] if a["logical_name"].endswith("_delivery_key_fill"))
        self.assertEqual(next(i for i in fill2["qa"]["items"] if i["name"] == "video.key_fill_match")["status"], "FAIL")

    def test_alpha_master_intermediate_and_aspect_set_are_export_targets(self):
        svc = self._svc()
        ir = svc.plan([self.alpha], "generic", user_requirements={"delivery.preset": "alpha-master,aspect-set", "delivery.preset.codec": "vp9-alpha",
                                                                 "delivery.preset.alpha_mode": "premultiplied", "delivery.preset.aspects": "16:9,9:16"})
        t = {x["id"]: x for x in ir.doc["delivery"]["targets"]}
        self.assertEqual((t["alpha_master"]["preset"], t["alpha_master"]["alpha_mode"], t["alpha_master"]["qc"]), ("vp9-alpha", "premultiplied", ["video.alpha_mode_consistent", "video.alpha_edge_clean"]))
        self.assertEqual({k: (v["preset"], v["platform"]) for k, v in t.items() if v.get("set") == "aspect-set"}, {"aspect_16x9": ("youtube", "youtube"), "aspect_9x16": ("shorts", "shorts")})
        from video_agent.execution.compiler import compile_ir
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        ex = {o.args.get("preset"): o for o in ops if o.skill == "delivery_export"}
        self.assertEqual(ex["vp9-alpha"].args["alpha_mode"], "premultiplied")
        self.assertNotIn("alpha_mode", ex["youtube"].args)
        asset = list(ir.doc["assets"])[0]
        self.assertTrue(paths[f"{asset}_delivery_alpha_master"].endswith(".webm"), paths[f"{asset}_delivery_alpha_master"])
        flat = svc.plan([self.flat], "generic", user_requirements={"delivery.preset": "intermediate,aspect-set"})
        self.assertEqual(flat.doc["plan"]["status"], "APPROVED", flat.doc["plan"]["summary"])
        ft = {x["id"]: x for x in flat.doc["delivery"]["targets"] if x.get("set")}
        self.assertEqual((ft["intermediate"]["preset"], sorted(k for k in ft if k.startswith("aspect_"))), ("dnxhr-hq", ["aspect_16x9", "aspect_1x1", "aspect_9x16"]))
        ops2, paths2 = compile_ir(flat, str(Path(self.tmp) / "job2"))
        self.assertTrue(paths2[f"{list(flat.doc['assets'])[0]}_delivery_intermediate"].endswith(".mov"))

    def test_what_the_agent_cannot_make_is_named_not_dropped(self):
        svc = self._svc()
        ir = svc.plan([self.alpha], "generic", request_text="レイヤー別で")
        blk = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery_preset.nle-layers")   # ADR-175: it needs the user's Remotion project; no longer unsupported
        self.assertEqual(blk["approval"], "BLOCK")
        for word in ("pipeline --layers", "remotion.comp", "remotion.project", "options.layer_export", "job.render_3d"):
            self.assertIn(word, blk["reason"])
        ir2 = svc.plan([self.alpha], "generic", user_requirements={"delivery.preset": "loudness-set,alpha-master", "delivery.preset.codec": "png-sequence"})
        subjects = {x["subject"]: x for x in ir2.doc["decisions"] if x["subject"].startswith("delivery_preset.")}
        self.assertEqual(sorted(subjects), ["delivery_preset.alpha-master"], "loudness-set is planned since ADR-176 (tests/test_nle_layers_loudness_set.py)")
        self.assertIn("sequence", subjects["delivery_preset.alpha-master"]["reason"])
        self.assertFalse([x for x in ir2.doc["decisions"] if x["subject"] == "delivery.alpha_master"])
        self.assertEqual(sorted(x["id"] for x in ir2.doc["delivery"]["targets"] if x.get("set") == "loudness-set"), ["loudness_broadcast_jp", "loudness_ebu_r128", "loudness_streaming"])

    def test_without_the_request_nothing_changes(self):
        svc = self._svc()
        ir = svc.plan([self.alpha], "generic")
        self.assertEqual([t["id"] for t in ir.doc["delivery"]["targets"]], ["main"])
        self.assertFalse([x for x in ir.doc["decisions"] if x["subject"].startswith("delivery_preset.")])


if __name__ == "__main__":
    unittest.main()
