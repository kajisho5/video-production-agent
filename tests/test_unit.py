"""Unit tests: no ffmpeg needed (FakeAdapter)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinned_versions import pinned_version  # noqa: E402
from fake_adapter import FakeAdapter  # noqa: E402
from fake_ai_provider import FakeAIProvider, recommend_from_analysis  # noqa: E402
import fake_ingest  # noqa: E402

from video_agent.agent.ingest import ENV_DIR as INGEST_ENV_DIR, IngestError, IngestRecord, fetch_url, is_url, locate_ingest, url_fetch_handoff, yt_dlp_capability  # noqa: E402
from video_agent.capabilities.resolver import Capability  # noqa: E402
from video_agent.execution import CompileError, Executor, compile_ir  # noqa: E402
from video_agent.execution.recovery import classify_error, next_attempt  # noqa: E402
from video_agent.media.analyzer import AnalysisResult  # noqa: E402
from video_agent.models import Decision, Event, Operation, TimeRange, ToolResult  # noqa: E402
from video_agent.policy.rules import Rule, resolve_rules  # noqa: E402
from video_agent.profiles import load_profile  # noqa: E402
from video_agent.project import load_ir, save_ir, validate_ir  # noqa: E402
from video_agent.service import Service  # noqa: E402
from video_agent.temporal import Timeline  # noqa: E402
from video_agent.tools.ffmpeg_skill.adapter import FfmpegSkillAdapter, PathPolicy  # noqa: E402
from video_agent.tools.ffmpeg_skill.locate import FfmpegSkill  # noqa: E402
from video_agent.tools.base import ToolError  # noqa: E402


class FakeCaps:
    def __init__(self, missing=(), extra=()):
        self.missing = set(missing)
        self.extra = list(extra)   # e.g. "media-analysis": the external observation Skill's capability (resolved by its doctor in production)

    def resolve(self, refresh=False):
        names = ["python", "ffmpeg", "ffprobe", "ffmpeg-skill", "encoder:libx264", "encoder:libx265", "encoder:prores_ks", "filter:loudnorm", "font:cjk-ja"] + self.extra
        return {n: Capability(n, "MISSING" if n in self.missing else "AVAILABLE", "fake", {"version": "0.8.4-fake"} if n == "ffmpeg-skill" else {}) for n in names}


def make_service(tmp, adapter=None, caps=None):
    return Service(workspace=tmp, adapter=adapter or FakeAdapter(), caps=caps or FakeCaps())


def fake_media(tmp, name="talk.mp4"):
    p = Path(tmp) / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * 64)
    return str(p)


class TimelineTests(unittest.TestCase):
    def test_query_by_type_range_kind(self):
        tl = Timeline()
        tl.add_timeline("a1")
        tl.add(Event(type="AUDIO_SILENCE", timeline_id="asset:a1", range=TimeRange(0, 3).to_dict(), source="t", kind="OBSERVED"))
        tl.add(Event(type="SPEAKER", timeline_id="asset:a1", range=TimeRange(2, 10).to_dict(), source="t", kind="INFERRED", confidence=0.6, metadata={"speaker": "A"}))
        self.assertEqual(len(tl.query(type="SPEAKER")), 1)
        self.assertEqual(len(tl.query(between=(4, 5))), 1)
        self.assertEqual(len(tl.query(between=(0, 2.5))), 2)
        self.assertEqual(len(tl.query(kind="OBSERVED")), 1)
        self.assertEqual(len(tl.query(min_confidence=0.9)), 0)
        with self.assertRaises(ValueError):
            tl.add(Event(type="X", timeline_id="asset:nope", range=TimeRange(0).to_dict(), source="t", kind="USER"))
        rt = Timeline.from_dict(tl.to_dict())
        self.assertEqual(len(rt.events), 2)


class PolicyTests(unittest.TestCase):
    def test_precedence_and_constraint_conflict(self):
        rules = [Rule("g", "POLICY", "GLOBAL", "k", 1), Rule("p", "PREFERENCE", "PROFILE", "k", 2), Rule("r", "PREFERENCE", "REQUEST", "k", 3)]
        self.assertEqual(resolve_rules(rules).get("k"), 3)
        rules = [Rule("c", "CONSTRAINT", "PROFILE", "k", "CONFIRM"), Rule("r", "PREFERENCE", "REQUEST", "k", "AUTO")]
        rs = resolve_rules(rules)
        self.assertEqual(rs.get("k"), "CONFIRM")
        self.assertEqual(len(rs.conflicts), 1)

    def test_profiles_inherit(self):
        p = load_profile("conference")
        self.assertEqual(p.chain, ["generic", "conference"])
        rs = resolve_rules(p.rules)
        self.assertEqual(rs.get("audio.loudness.target_lufs"), -16)
        self.assertEqual(rs.get("silence.leading.approval"), "CONFIRM")
        self.assertTrue(rs.effective["edit.semantic_deletion.approval"].hard)

    def test_generic_profile_has_no_dead_top_level_fields(self):
        """`generic.json` used to carry a bare top-level `"semantic_deletion": "CONFIRM"` scalar — a leftover
        from an earlier schema draft (`ARCHITECTURE_REVIEW.md`'s original design had a nested `"decisions"`
        map; the shipped profile flattened it but the migration to a real `rules`-array entry, the way
        `conference.json` correctly expresses the same intent as `edit.semantic_deletion.approval`, never
        happened). `profiles/loader.py` merges every top-level key except `rules` into `Profile.data`, but
        nothing anywhere reads `semantic_deletion` from it — confirmed dead, unlike `conference.json`'s own
        real rule. Removed rather than migrated: `edit.semantic_deletion` is a Phase 4, not-yet-selectable
        Skill (`skills/registry.py`'s `available=False`), so there is no live decision for a rule to resolve
        against yet."""
        p = load_profile("generic")
        self.assertNotIn("semantic_deletion", p.data)
        # inherited into every child profile's own .data too (loader.py merges the parent's data first)
        self.assertNotIn("semantic_deletion", load_profile("youtube").data)
        self.assertNotIn("semantic_deletion", load_profile("conference").data)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        root = Path(self.tmp) / "skill"
        (root / "scripts").mkdir(parents=True)
        for s in ("probe", "cut", "loudness", "export", "check"):
            (root / "scripts" / f"{s}.py").write_text("print('{}')")
        self.skill = FfmpegSkill(root, "0.8.4", ["probe", "cut", "loudness", "export", "check"])

    def test_ffmpeg_skill_version_range_is_explicit(self):
        """The supported ffmpeg-skill range is a declared contract (PR #13 / PR #17 / PR #46, widened 2026-09-08):
        0.8.4 ≤ v < 1.0.0. 0.9.x-0.10.x are accepted (0.9.0: contract / doctor added, `--json` gained "status";
        0.10.0: per-tool doctor fields, contract reencodes_video/reencodes_audio, join.py's audio-less multi-clip
        fix -- no media behaviour changed for either); 0.11.x/0.12.x are accepted after this session's full
        real-Skill integration run against a live 0.12.3 checkout found no failures traced to ffmpeg-skill itself;
        anything unparsable is rejected. Widening the range needs a verified integration run, not a silent edit.
        ADR-082: 3.x is accepted (CI's integration runs the real-Skill suite against ffmpeg-skill main = 3.x and v2.24.1).
        ADR-121: 4.x is accepted (contract 2.0, behaviour changes handled by the adapter; CI runs main = 4.x and v3.15.1); 5.0.0 is not."""
        from video_agent.tools.ffmpeg_skill.locate import SUPPORTED_MAX_EXCLUSIVE, SUPPORTED_MIN
        self.assertEqual((SUPPORTED_MIN, SUPPORTED_MAX_EXCLUSIVE), ((0, 8, 4), (5, 0, 0)))
        for v in ("0.8.4", "0.8.5", "0.9.0", "0.9.1", "0.9.12", "0.10.0", "0.10.9", "0.11.0", "0.12.2", "0.12.3", "1.10.0", "2.20.0", "2.24.1", "3.0.0", "3.9.9",
                  "3.15.1", "4.0.0", "4.9.9"):
            self.assertTrue(FfmpegSkill(self.skill.root, v, self.skill.scripts).version_supported(), v)
        for v in ("0.8.3", "0.7.9", "5.0.0", "unknown", "", "0.9.x"):
            self.assertFalse(FfmpegSkill(self.skill.root, v, self.skill.scripts).version_supported(), v)

    def test_argv_typed_and_catalog_enforced(self):
        a = FfmpegSkillAdapter(self.skill)
        argv = a.build_argv("ffmpeg-skill/loudness", {"input": "/x/in.mp4", "lufs": -14, "tp": -1.0, "measure_only": True, "output": "/w/o.mp4"}, {})
        self.assertEqual(argv, ["/x/in.mp4", "-I", "-14", "--tp", "-1", "--measure-only", "-o", "/w/o.mp4"])
        with self.assertRaises(ToolError):
            a.build_argv("ffmpeg-skill/cut", {"input": "/x", "crf_hack": "1; rm -rf /"}, {})
        with self.assertRaises(ToolError):
            a.build_argv("ffmpeg-skill/cut", {"input": "/x", "accurate": "yes"}, {})

    def test_crf_spelled_as_the_installed_script_offers_it(self):
        """ADR-048: ffmpeg-skill 1.10 renamed --crf to --quality on the re-encoding tools (2.x refuses --crf there);
        export.py keeps --crf. The adapter reads each script's --help instead of trusting a version number."""
        import tempfile as _tf
        from video_agent.tools.ffmpeg_skill.locate import FfmpegSkill
        root = Path(_tf.mkdtemp(dir=self.tmp)) / "ffmpeg-skill"
        (root / "scripts").mkdir(parents=True)
        (root / "scripts" / "cut.py").write_text("import sys\nprint('usage: cut.py [--quality N] [--preset P]')\n", encoding="utf-8")
        (root / "scripts" / "export.py").write_text("import sys\nprint('usage: export.py [--crf CRF] [--preset P]')\n", encoding="utf-8")
        skill = FfmpegSkill(root, "2.20.0", ["cut", "export"])
        a = FfmpegSkillAdapter(skill)
        self.assertEqual(a.build_argv("ffmpeg-skill/cut", {"input": "/x/in.mp4", "crf": 20}, {}), ["/x/in.mp4", "--quality", "20"])
        self.assertEqual(a.build_argv("ffmpeg-skill/export", {"input": "/x/in.mp4", "crf": 20}, {}), ["/x/in.mp4", "--crf", "20"])

    def test_multicam_catalog_declares_every_real_flag(self):
        """The catalog's `multicam` entry was missing max_offset/analyze_seconds/width/height/fps/crf (present in the real
        multicam.py --help since ADR-035, found while auditing the ffmpeg-skill/agent boundary after ADR-045): an
        undeclared-but-real flag is silently unusable (`ToolError: flag not in catalog`), not a parse error surfaced to
        the caller. Fixed by declaring them; this pins the fix so the drift can't quietly come back."""
        from video_agent.tools.ffmpeg_skill.catalog import CATALOG
        self.assertEqual(set(CATALOG["multicam"]["flags"]), {"switch", "auto", "audio", "offsets_only", "max_offset", "analyze_seconds", "fix_drift", "width", "height", "fps", "crf", "output", "preset"})
        a = FfmpegSkillAdapter(self.skill)
        argv = a.build_argv("ffmpeg-skill/multicam", {"inputs": ["/a.mp4", "/b.mp4"], "switch": "0-8:0,8-16:1", "max_offset": 30, "analyze_seconds": 60, "width": 1920, "height": 1080, "fps": 30, "crf": 20, "output": "/w/o.mp4"}, {})
        for flag in ("--max-offset", "30", "--analyze-seconds", "60", "--width", "1920", "--height", "1080", "--fps", "30", "--crf", "20"):
            self.assertIn(flag, argv)

    def test_path_policy(self):
        src = fake_media(self.tmp)
        ws = str(Path(self.tmp) / "ws")
        a = FfmpegSkillAdapter(self.skill, PathPolicy([str(Path(src).parent)], ws))
        a.build_argv("ffmpeg-skill/cut", {"input": src, "output": f"{ws}/out.mp4"}, {})
        with self.assertRaises(ToolError):
            a.build_argv("ffmpeg-skill/cut", {"input": src, "output": src}, {})
        with self.assertRaises(ToolError):
            a.build_argv("ffmpeg-skill/cut", {"input": src, "output": str(Path(self.tmp) / "src" / "out.mp4")}, {})
        with self.assertRaises(ToolError):
            a.build_argv("ffmpeg-skill/cut", {"input": "/etc/passwd", "output": f"{ws}/o.mp4"}, {})


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def test_plan_separates_observation_inference_decision(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        d = ir.doc
        self.assertEqual(d["schema_version"], "1.2")
        self.assertTrue(d["provenance"]["plan_hash"] and d["provenance"]["ir_hash"])
        self.assertEqual(d["revision"], {"feedback": [], "history": [], "approved_plan_version": None})
        kinds = {o["kind"] for o in d["analysis"]["observations"]}
        self.assertEqual(kinds, {"media_probe", "silence", "loudness"})
        inf = {i["kind"] for i in d["analysis"]["inferences"]}
        self.assertIn("leading_silence_unwanted", inf)
        self.assertIn("trailing_silence_unwanted", inf)
        self.assertIn("loudness_off_target", inf)
        for i in d["analysis"]["inferences"]:
            self.assertTrue(i["evidence"])
        subjects = {x["subject"]: x for x in d["decisions"]}
        self.assertEqual(subjects["silence.leading"]["approval"], "AUTO")
        self.assertEqual(subjects["audio.loudness"]["params"]["target_lufs"], -14)
        self.assertEqual(subjects["delivery.youtube"]["provenance"], "PROFILE")
        self.assertEqual(len(d["video"]["operations"]), 1)
        self.assertEqual(d["video"]["operations"][0]["keep"], [[2.85, 13.85]])
        provs = {r["provenance"] for r in d["requirements"]}
        self.assertTrue({"PROFILE", "DEFAULT"} <= provs)
        rep = validate_ir(ir, svc.caps.resolve())
        self.assertTrue(rep.ok, rep.errors)

    def test_user_requirement_overrides_profile_and_records_provenance(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube", user_requirements={"audio.loudness.target_lufs": -18})
        req = [r for r in ir.doc["requirements"] if r["key"] == "audio.loudness.target_lufs"]
        self.assertEqual(req[0]["provenance"], "USER")
        dec = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.loudness")
        self.assertEqual(dec["params"]["target_lufs"], -18)

    def test_conference_requires_confirmation_then_runs(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "conference")
        ir_path = str(Path(self.tmp) / "p.json")
        save_ir(ir, ir_path)
        out = svc.render(load_ir(ir_path), ir_path)
        self.assertEqual(out["status"], "WAITING_FOR_APPROVAL")
        self.assertEqual(out["job"]["state"], "WAITING_FOR_APPROVAL")
        ids = [d["id"] for d in out["pending"]]
        out = svc.render(load_ir(ir_path), ir_path, approve=ids)
        self.assertEqual(out["status"], "COMPLETED", out)
        ir2 = load_ir(ir_path)
        self.assertTrue(any(e["type"] == "USER_DECISION" for e in ir2.doc["timeline"]["events"]))
        self.assertEqual(ir2.decision(ids[0])["status"], "APPROVED")
        self.assertEqual(len(out["artifacts"]), 2)
        prov = json.loads((Path(out["job"]["workspace"]) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        self.assertEqual(prov["operations"][0]["tool"], "ffmpeg-skill/cut")
        self.assertTrue(prov["operations"][0]["decision"])

    def test_missing_capability_blocks(self):
        svc = make_service(self.tmp, caps=FakeCaps(missing={"encoder:libx264"}))
        ir = svc.plan([self.src], "youtube")
        self.assertTrue(ir.blocked())
        rep = validate_ir(ir, svc.caps.resolve())
        self.assertFalse(rep.ok)
        ir_path = str(Path(self.tmp) / "b.json")
        save_ir(ir, ir_path)
        out = svc.render(load_ir(ir_path), ir_path)
        self.assertIn(out["status"], ("BLOCKED", "FAILED"))

    def test_ambience_is_not_normalised(self):
        svc = make_service(self.tmp, adapter=FakeAdapter(lufs=-45.0))
        ir = svc.plan([self.src], "youtube")
        dec = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.loudness")
        self.assertEqual(dec["decision"], "skip")
        self.assertEqual(ir.doc["audio"]["operations"], [])

    def test_explicit_loudness_request_on_audio_less_input_is_not_silently_dropped(self):
        """An explicit `--set audio.normalize=true --set audio.loudness.target_lufs=...` request on an asset with
        no audio stream used to vanish with zero trace: `decision.py`'s whole audio.loudness block was gated on
        `asset.technical.get("audio")`, so no Decision was ever created (unlike audio.production's analogous case,
        which explicitly BLOCKs with a reason). The only record was a SKIPPED row buried in the raw project.json's
        analysis output — not surfaced by plan's decision printout, `explain`, or report.md, so a user asking to
        normalize a muted b-roll clip or a screen recording with no mic got no feedback anywhere a normal workflow
        would look. Fixed with an explicit SKIP decision explaining why, matching audio.production's pattern."""
        svc = make_service(self.tmp, adapter=FakeAdapter(audio=False))
        ir = svc.plan([self.src], "generic", user_requirements={"audio.normalize": True, "audio.loudness.target_lufs": -16})
        dec = next((x for x in ir.doc["decisions"] if x["subject"] == "audio.loudness"), None)
        self.assertIsNotNone(dec, "the request must produce a visible decision, not silently disappear")
        self.assertEqual(dec["decision"], "skip")
        self.assertIn("no audio stream", dec["reason"])
        self.assertEqual(ir.doc["audio"]["operations"], [])

    def test_named_platform_in_request_text_actually_selects_the_delivery_preset(self):
        """`agent/requirements.py`'s KEYWORDS pass extracts "youtube" mentioned in free text into a real
        `delivery.platform` USER requirement (this part always worked) — but nothing in `decision.py` ever
        read it back: `grep -rn '"delivery.platform"'` across `src/` found only its own definition, no
        consumer. So a real `--request "please upload this to youtube"` on the generic profile planned and
        rendered exactly as if the platform had never been named at all (no preset, "deliver as processed").
        Fixed by having the delivery decision loop apply a named platform to the profile's own (preset-less)
        targets, the same way `--profile youtube` would have. A profile whose targets already carry a preset
        (e.g. `conference`, or `--profile youtube` itself) is untouched — this only fills in a gap, never
        overrides an explicit choice."""
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "generic", request_text="please upload this to youtube")
        dec = next(x for x in ir.doc["decisions"] if x["subject"] == "delivery.main")
        self.assertEqual((dec["params"]["preset"], dec["params"]["platform"]), ("youtube", "youtube"))
        self.assertEqual([s["skill"] for s in ir.doc["plan"]["steps"] if s["skill"] in ("delivery_export", "delivery_check")], ["delivery_export", "delivery_check"])
        # a profile whose target already has a preset is never overridden by the same phrase
        ir2 = svc.plan([self.src], "youtube", request_text="please upload this to youtube")
        dec2 = next(x for x in ir2.doc["decisions"] if x["subject"] == "delivery.youtube")
        self.assertEqual(dec2["params"]["preset"], "youtube")   # unchanged from the profile's own definition, not re-derived from the phrase

    def test_delivery_preserve_source_is_a_rejected_key_not_a_silent_no_op(self):
        """`delivery.preserve_source` used to be added to every project (`agent/requirements.py`'s `defaults`
        dict, value always `True`) and, since `delivery.` is an accepted `--set` prefix, could also be
        explicitly overridden by a user (`--set delivery.preserve_source=false`) — with zero effect either
        way: `grep -rn preserve_source src/` shows the only real thing by this name is
        `policy/rules.py`'s hardcoded, non-overridable `sys.preserve_source` CONSTRAINT (never write to the
        source path, ADR-022's workspace boundary, enforced structurally by `ArtifactStore.check_path()`).
        `delivery.preserve_source` was a vestigial duplicate under a different key that nothing ever
        consumed — worse than merely dead, since a user could believe `--set
        delivery.preserve_source=false` disables a safety guarantee it never touched. Fixed by dropping the
        default (it no longer appears in a plan nobody asked about it) and explicitly rejecting an explicit
        `--set`, rather than silently accepting-and-ignoring it."""
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "generic")
        self.assertNotIn("delivery.preserve_source", {r["key"] for r in ir.doc["requirements"]})
        with self.assertRaises(ValueError) as ctx:
            svc.plan([self.src], "generic", user_requirements={"delivery.preserve_source": False})
        self.assertIn("delivery.preserve_source", str(ctx.exception))

    def test_generic_without_preset_delivers_intermediate(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "generic")
        ops, paths = compile_ir(ir, "/w/jobs/j")
        tools = [o.tool for o in ops]
        # generic: technical silence is trimmed; the profile sets no loudness target, so -11 LUFS is left alone
        # (a target must come from a profile or an explicit --set audio.loudness.target_lufs)
        self.assertEqual(tools, ["ffmpeg-skill/cut"])
        self.assertFalse([x for x in ir.doc["decisions"] if x["subject"] == "audio.loudness"])
        ir2 = svc.plan([self.src], "generic", user_requirements={"audio.loudness.target_lufs": -16})
        self.assertEqual([o.tool for o in compile_ir(ir2, "/w/jobs/j")[0]], ["ffmpeg-skill/cut", "ffmpeg-skill/loudness"])
        self.assertNotIn("ffmpeg-skill/export", tools)
        art = [k for k in paths if k.endswith("_delivery_main")]
        self.assertEqual(len(art), 1)
        self.assertEqual(paths[art[0]], paths[ops[-1].outputs[0]], "the last intermediate is the deliverable")

    def test_full_duration_scope_tolerates_its_own_rounding(self):
        """A step/event/context scope covering an asset's whole duration is built via round(dur, 3) (e.g.
        `planner.py`'s loudness/delivery/audio-cut scopes), which can round *up* past the raw, unrounded probe
        duration by as much as 5e-4 s. `TimeRange.within()` used to compare that against the raw duration with
        TIME_EPS (1e-6) — far tighter than the rounding grain — so any real asset whose duration's 4th decimal is
        >= 5 (roughly half of all real, untrimmed footage, since an exact multiple of 0.001s is essentially never
        the true length of a real recording) failed validation outright with a spurious "exceeds asset duration"
        error, on both `plan` (which validates immediately) and `render`. Fixed via `DURATION_EPS` (0.01s,
        matching `project/validator.py`'s own tolerance for the same class of check)."""
        svc = make_service(self.tmp, adapter=FakeAdapter(silences=[], duration=20.485986))   # 4th decimal is 9: round(., 3) = 20.486 > 20.485986
        ir = svc.plan([self.src], "generic", user_requirements={"audio.loudness.target_lufs": -16})
        rep = svc.validate(ir)
        self.assertEqual(rep.errors, [], rep.errors)
        p = str(Path(self.tmp) / "dur.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "COMPLETED", out)

    def test_generic_without_preset_still_registers_a_processed_artifact(self):
        """A no-preset delivery whose subject was actually processed (silence trimmed here) must still become a
        registered, QA'd Artifact — the deliverable already lives inside the workspace (compile_ir gave it the last
        intermediate's own path), so there is no ADR-022 workspace boundary reason to skip registering it. Before
        this fix, `_register_artifacts()`'s `not t.get("preset")` guard silently dropped every no-preset deliverable
        regardless of whether it was ever processed, so `render()` reported COMPLETED with `artifacts: []` even
        though a real, QA-verified file existed. The genuinely unprocessed case (nothing to trim, nothing to
        deliver) is covered separately below (`test_generic_without_preset_and_genuinely_untouched_still_registers_an_artifact`),
        via a real stream-copy materialization into the workspace (AI-video-production-OS WORK_QUEUE item 9).
        Also covers a second bug found registering this artifact for real: since it is an *alias* of the trim op's
        own output (no dedicated export op names the delivery id itself), the naive id-match in `_register_artifacts()`
        found no operation and no decision for it at all (`operations: []`, `decision_ids: []`) despite being the
        direct, real output of a real operation — fixed by also matching an op whose output resolves to the same
        on-disk path, and by crediting the delivery target's own decision_ids regardless of match."""
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "generic")   # technical silence trim runs unconditionally; no delivery preset here
        p = str(Path(self.tmp) / "g.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual(len(out["artifacts"]), 1, out["artifacts"])
        art = out["artifacts"][0]
        self.assertEqual(art["type"], "MASTER")
        self.assertEqual(art["format"], "source")
        self.assertEqual(art["qa_status"], "PASS")
        self.assertTrue(os.path.isfile(art["path"]))
        # provenance: the artifact is an alias of the trim op's own output (no dedicated export op
        # names it), so it must still be credited to that real op and cite every decision behind it
        # (the trim's own decisions *and* delivery.main's) — not report as if nothing produced it
        subjects = {d["subject"]: d["id"] for d in ir.doc["decisions"]}
        self.assertTrue(art["operations"], "the real trim operation must be credited, not silently dropped")
        self.assertEqual(set(art["decision_ids"]), {subjects["silence.leading"], subjects["silence.trailing"], subjects["delivery.main"]})
        self.assertTrue(os.path.realpath(art["path"]).startswith(os.path.realpath(self.tmp)), "the artifact must live inside the workspace (ADR-022)")

    def test_generic_without_preset_and_genuinely_untouched_still_registers_an_artifact(self):
        """A no-preset delivery whose subject nothing ever touched (no silence to trim, no preset) used to have
        no path at all: `compiler.py`'s `delivery()` only ever aliased an already-in-workspace intermediate, and a
        genuinely untouched subject's `current` still names its raw source asset, which `ArtifactStore.check_path()`
        (ADR-022) correctly refuses to register at its external path. Fixed with a real stream copy
        (`ffmpeg-skill export.py --preset copy`) that materializes the source into the workspace, giving the
        deliverable a real in-workspace file — same fix `agent/planner.py`'s `delivery_steps()` plans a matching
        `delivery_export` step for (needed so the compiler has a tool to compile: ADR-021). AI-video-production-OS
        WORK_QUEUE item 9."""
        svc = make_service(self.tmp, adapter=FakeAdapter(silences=[]))   # no leading/trailing silence at all: nothing to trim
        ir = svc.plan([self.src], "generic")
        self.assertEqual(ir.doc["video"]["operations"], [], "genuinely nothing to do besides delivery")
        self.assertEqual([s["skill"] for s in ir.doc["plan"]["steps"]], ["delivery_export"])
        exp_step = ir.doc["plan"]["steps"][0]
        self.assertEqual(exp_step["params"]["preset"], "copy")
        p = str(Path(self.tmp) / "u.json")
        save_ir(ir, p)
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual(len(out["artifacts"]), 1, out["artifacts"])
        art = out["artifacts"][0]
        self.assertEqual((art["type"], art["format"], art["qa_status"]), ("MASTER", "source", "PASS"))
        self.assertTrue(os.path.isfile(art["path"]))
        self.assertTrue(os.path.realpath(art["path"]).startswith(os.path.realpath(self.tmp)), "the artifact must live inside the workspace (ADR-022)")
        self.assertEqual(art["tool"], "ffmpeg-skill/export", "credited to the real stream-copy op, not left blank")
        subjects = {d["subject"]: d["id"] for d in ir.doc["decisions"]}
        self.assertEqual(set(art["decision_ids"]), {subjects["delivery.main"]})

    def test_same_file_name_twice_gets_distinct_paths(self):
        a = fake_media(self.tmp, "camA/clip.mp4")
        b = fake_media(self.tmp, "camB/clip.mp4")
        svc = make_service(self.tmp)
        ir = svc.plan([a, b], "youtube")
        ops, paths = compile_ir(ir, "/w/jobs/j")
        outs = [paths[o] for op in ops for o in op.outputs]
        self.assertEqual(len(outs), len(set(outs)), outs)
        self.assertEqual(len([o for o in ops if o.tool == "ffmpeg-skill/export"]), 2)

    def test_unknown_requirement_key_is_rejected(self):
        svc = make_service(self.tmp)
        with self.assertRaises(ValueError):
            svc.plan([self.src], "youtube", user_requirements={"api_key": "sk-secret"})

    def test_interrupt_marks_job_cancelled_and_persists(self):
        class Interrupting(FakeAdapter):
            def run(self, op, paths, timeout=None, dry_run=False, attempt=1):
                if op.tool == "ffmpeg-skill/loudness" and not op.args.get("measure_only"):
                    raise KeyboardInterrupt
                return super().run(op, paths, timeout, dry_run, attempt)
        svc = make_service(self.tmp, adapter=Interrupting())
        ir = svc.plan([self.src], "youtube")
        ir_path = str(Path(self.tmp) / "i.json")
        save_ir(ir, ir_path)
        out = svc.render(load_ir(ir_path), ir_path)
        self.assertEqual(out["status"], "CANCELLED")
        self.assertEqual(out["job"]["state"], "CANCELLED")
        self.assertEqual(out["execution"]["recovery"][-1]["class"], "INTERRUPTED")
        job_file = Path(out["job"]["workspace"]) / "jobs" / out["job"]["id"] / "job.json"
        self.assertEqual(json.loads(job_file.read_text())["state"], "CANCELLED")
        self.assertTrue((job_file.parent / "provenance.json").exists())
        self.assertEqual(load_ir(ir_path).doc["provenance"]["runs"][-1]["status"], "CANCELLED")

    def test_rejected_decision_blocks_render(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        lead = next(x for x in ir.doc["decisions"] if x["subject"] == "silence.leading")
        lead["status"] = "REJECTED"
        rep = validate_ir(ir, svc.caps.resolve())
        self.assertFalse(rep.ok)
        self.assertTrue(any("REJECTED" in e for e in rep.errors))
        ir_path = str(Path(self.tmp) / "rej.json")
        save_ir(ir, ir_path)
        out = svc.render(load_ir(ir_path), ir_path)
        self.assertEqual(out["status"], "BLOCKED")
        self.assertIn(lead["id"], out["rejected"])
        self.assertFalse(out["job"]["completed_ops"])

    def test_operation_ids_are_deterministic(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        a = [o.id for o in compile_ir(ir, "/w/jobs/j")[0]]
        b = [o.id for o in compile_ir(ir, "/w/jobs/k")[0]]
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), len(a))

    def test_frame_accuracy_is_plan_content(self):
        svc = make_service(self.tmp)
        a = svc.plan([self.src], "youtube")
        b = svc.plan([self.src], "youtube", user_requirements={"edit.precision": "frame"})
        self.assertFalse(a.doc["video"]["operations"][0]["accurate"])
        self.assertTrue(b.doc["video"]["operations"][0]["accurate"])
        self.assertNotEqual(a.plan_hash(), b.plan_hash(), "precision changes what executes, so it changes the plan hash")
        ops, _ = compile_ir(b, "/w/jobs/j")
        self.assertTrue(ops[0].args.get("accurate"))
        from video_agent.project.diff import plan_diff
        self.assertTrue(any("frame-accurate" in l for l in plan_diff(a.doc, b.doc)["summary"]))

    def test_qa_measurements_are_recorded(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        ir_path = str(Path(self.tmp) / "m.json")
        save_ir(ir, ir_path)
        out = svc.render(load_ir(ir_path), ir_path)
        tools = [m["tool"] for m in out["qa"]["measurements"]]
        self.assertIn("ffmpeg-skill/probe", tools)
        self.assertNotIn("ffmpeg-skill/check", tools, "check.py result from the executor is reused, not re-run")

    def test_schema_rejects_bad_ir(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        ir.doc["video"]["operations"][0]["keep"] = [[5, 2]]
        rep = validate_ir(ir, svc.caps.resolve())
        self.assertFalse(rep.ok)
        ir.doc["decisions"][0]["approval"] = "MAYBE"
        rep = validate_ir(ir, svc.caps.resolve())
        self.assertTrue(any("schema" in e for e in rep.errors))
        ir.doc["schema_version"] = "0.9"
        p = str(Path(self.tmp) / "old.json")
        Path(p).write_text(json.dumps(ir.doc))
        with self.assertRaises(ValueError):
            load_ir(p)

    def test_migration_1_0_to_1_1(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        doc = json.loads(json.dumps(ir.doc))
        doc["schema_version"] = "1.0"
        doc["provenance"].pop("plan_hash")
        doc["execution"].pop("resume_from")
        doc["execution"].pop("reviews")
        doc.pop("revision")
        doc["execution"]["approvals"] = {doc["decisions"][0]["id"]: {"by": "someone", "at": "2026-01-01T00:00:00Z"}}
        p = str(Path(self.tmp) / "v10.json")
        Path(p).write_text(json.dumps(doc))
        loaded = load_ir(p)
        self.assertEqual(loaded.doc["schema_version"], "1.2")
        self.assertEqual(loaded.doc["provenance"]["plan_hash"], ir.plan_hash())
        self.assertIsNone(loaded.doc["execution"]["resume_from"])
        self.assertEqual(loaded.doc["execution"]["reviews"][doc["decisions"][0]["id"]]["action"], "APPROVED", "legacy approvals become review records")
        self.assertEqual(loaded.doc["revision"]["approved_plan_version"], None)
        self.assertTrue(validate_ir(loaded, svc.caps.resolve()).ok)

    def test_plan_hash_ignores_approval_ir_hash_does_not(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "conference")
        ph, ih = ir.plan_hash(), ir.ir_hash()
        ir.approve(["all"])
        self.assertEqual(ir.plan_hash(), ph)
        self.assertNotEqual(ir.ir_hash(), ih)
        ir.doc["video"]["operations"][0]["keep"] = [[3.5, 13.0]]
        self.assertNotEqual(ir.plan_hash(), ph)

    def test_dry_run_lists_operations_without_execution(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        ir = svc.plan([self.src], "youtube")
        plan = svc.dry_run(ir)
        self.assertEqual([o["tool"] for o in plan["operations"]], ["ffmpeg-skill/cut", "ffmpeg-skill/loudness", "ffmpeg-skill/export", "ffmpeg-skill/check"])
        self.assertFalse(any(o.tool in ("ffmpeg-skill/cut", "ffmpeg-skill/export") for o in ad.calls))
        self.assertEqual(plan["estimate"]["full_reencodes"], 1)


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def test_analysis_strategy_is_honest(self):
        """The recorded strategy is the one the request ran with, and the budget block reports real enforcement + usage."""
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(ir.doc["analysis"]["strategy"], "TARGETED_ANALYSIS", "profile policy analysis.strategy=TARGETED is what ran")
        self.assertEqual(ir.doc["analysis"]["analyses"][0]["request"]["strategy"], "TARGETED")
        self.assertEqual(sorted(ir.doc["analysis"]["analyses"][0]["request"]["kinds"]), ["loudness", "media_probe", "silence"], "default requirements need all three kinds")
        self.assertTrue(ir.doc["analysis"]["budget"]["enforced"])
        self.assertEqual(ir.doc["analysis"]["budget"]["calls"], 3)
        self.assertIn("max_bytes_scanned", ir.doc["analysis"]["budget"]["unsupported"])
        ir2 = make_service(self.tmp).plan([self.src], "youtube", strategy="FULL")
        self.assertEqual(ir2.doc["analysis"]["strategy"], "FULL_ANALYSIS")

    def test_recovery_retries_once_then_blocks(self):
        ad = FakeAdapter(fail_tools={"ffmpeg-skill/cut": 1})
        op = Operation(tool="ffmpeg-skill/cut", args={"input": "a", "segments": "1-2", "output": "o"}, inputs=["a"], outputs=["o"], idempotency_key="k1")
        tmp = tempfile.mkdtemp()
        ex = Executor(ad, max_attempts=2)
        res = ex.run([op], {"a": "/x", "o": f"{tmp}/o.mp4"})
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(len(res.recovery), 1)
        self.assertEqual(res.recovery[0]["class"], "ENCODER_FAILED")
        self.assertTrue(ad.calls[-1].args.get("accurate"), "retry used the alternative arguments")
        ad = FakeAdapter(fail_tools={"ffmpeg-skill/cut": 5})
        res = Executor(ad, max_attempts=2).run([op], {"a": "/x", "o": f"{tmp}/o2.mp4"})
        self.assertEqual(res.status, "FAILED")
        self.assertEqual(len(res.recovery), 2)

    def test_idempotent_skip_and_cancel(self):
        ad = FakeAdapter()
        tmp = tempfile.mkdtemp()
        op = Operation(tool="ffmpeg-skill/cut", args={"input": "a", "segments": "1-2", "output": "o"}, inputs=["a"], outputs=["o"], idempotency_key="k")
        paths = {"a": "/x", "o": f"{tmp}/o.mp4"}
        ex = Executor(ad)
        ex.run([op], paths)
        res = Executor(ad, completed_keys=ex.completed).run([op], paths)
        self.assertEqual(res.skipped, [op.id])
        ex2 = Executor(ad)
        ex2.cancel()
        self.assertEqual(ex2.run([op], paths).status, "CANCELLED")

    def test_classify(self):
        r = lambda code, txt: ToolResult("o", "ffmpeg-skill/cut", False, code, None, {}, [], txt, 0)  # noqa: E731
        self.assertEqual(classify_error(r(127, "error: 'ffmpeg' was not found on PATH")), "TOOL_MISSING")
        self.assertEqual(classify_error(r(1, "error: input not found: x")), "INPUT_MISSING")
        self.assertEqual(classify_error(r(2, "cut.py: error: unrecognized arguments: --x")), "INVALID_ARGS")
        self.assertEqual(next_attempt(r(127, "not found on PATH"), 1, 3, None)["action"], "BLOCK")
        self.assertEqual(next_attempt(r(124, "timeout after 10s"), 1, 3, 10.0)["timeout"], 20.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ResumeTests(unittest.TestCase):
    """Job resume and idempotent skipping, checked on the actual failure/re-run paths."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _plan(self, svc, profile="youtube", name="p.json", **kw):
        ir = svc.plan([self.src], profile, **kw)
        p = str(Path(self.tmp) / name)
        save_ir(ir, p)
        return p

    def test_resume_after_mid_run_failure_reuses_only_completed_ops(self):
        failing = FakeAdapter(fail_tools={"ffmpeg-skill/export": 9})
        svc = make_service(self.tmp, adapter=failing)
        p = self._plan(svc)
        first = svc.render(load_ir(p), p)
        self.assertEqual(first["status"], "FAILED")
        # ADR-040: a Plan whose execution reached a terminal (non-COMPLETED) state still gets a ProductionReceipt --
        # "the Plan finished running," not that it fully passed (PROVENANCE.md §4 / I5)
        self.assertIn("execution FAILED", " ".join(first["receipt"]["failures"]))
        self.assertEqual(first["receipt"]["output_artifact_ids"], [], "no deliverable was ever registered on this failed run")
        self.assertEqual({x["id"] for x in svc.artifacts(load_ir(p))}, {first["receipt_artifact_id"]}, "the receipt is the only artifact registered so far")
        done_tools = [r["tool"] for r in first["execution"]["results"] if r["ok"]]
        self.assertEqual(done_tools, ["ffmpeg-skill/cut", "ffmpeg-skill/loudness"])
        self.assertEqual(len(first["job"]["completed_ops"]), 2)
        healthy = FakeAdapter()
        svc2 = make_service(self.tmp, adapter=healthy)
        second = svc2.render(load_ir(p), p, resume=first["job"]["id"])
        self.assertEqual(second["status"], "COMPLETED", second["execution"])
        ran = [o.tool for o in healthy.calls if o.kind != "measure" and not o.args.get("measure_only") and o.tool != "ffmpeg-skill/probe"]
        self.assertNotIn("ffmpeg-skill/cut", ran)
        self.assertNotIn("ffmpeg-skill/loudness", ran[:1])
        self.assertIn("ffmpeg-skill/export", ran)
        self.assertEqual(len(second["execution"]["skipped"]), 2)
        self.assertFalse(second["resume"]["plan_changed"])
        self.assertEqual(second["job"]["resumed_from"], first["job"]["id"])
        # the reused loudness output lives in the FIRST job's directory and feeds the export
        reused = list(second["execution"]["reused"].values())
        self.assertTrue(all(first["job"]["id"] in r for r in reused), reused)
        prov = json.loads((Path(second["job"]["workspace"]) / "jobs" / second["job"]["id"] / "provenance.json").read_text())
        self.assertEqual(prov["resume"]["resumed_from"], first["job"]["id"])
        self.assertEqual(sorted(prov["skipped"]), sorted(second["execution"]["skipped"]))

    def test_resume_same_ir_twice_skips_all_transforms_but_reruns_qa(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        first = svc.render(load_ir(p), p)
        self.assertEqual(first["status"], "COMPLETED")
        ad2 = FakeAdapter()
        second = make_service(self.tmp, adapter=ad2).render(load_ir(p), p, resume="last")
        self.assertEqual(second["status"], "COMPLETED")
        transforms = [o.tool for o in ad2.calls if o.kind == "transform"]
        self.assertEqual(transforms, [], "no transform re-ran")
        self.assertIn("ffmpeg-skill/check", [o.tool for o in ad2.calls if o.kind == "qa"], "delivery check always re-runs")
        self.assertEqual(len(second["execution"]["skipped"]), 3)
        self.assertEqual(len(second["artifacts"]), 1)
        self.assertTrue(os.path.exists(second["artifacts"][0]["path"]))

    def test_changed_trim_invalidates_downstream_keys(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        first = svc.render(load_ir(p), p)
        ir = load_ir(p)
        ir.doc["video"]["operations"][0]["keep"] = [[3.5, 13.0]]
        save_ir(ir, p)
        ad2 = FakeAdapter()
        second = make_service(self.tmp, adapter=ad2).render(load_ir(p), p, resume=first["job"]["id"])
        self.assertEqual(second["status"], "COMPLETED")
        self.assertTrue(second["resume"]["plan_changed"])
        self.assertEqual(second["execution"]["skipped"], [], "trim changed: cut, loudness AND export must all re-run")
        self.assertEqual([o.tool for o in ad2.calls if o.kind == "transform"], ["ffmpeg-skill/cut", "ffmpeg-skill/loudness", "ffmpeg-skill/export"])

    def test_changed_loudness_target_keeps_cut_but_reruns_rest(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        first = svc.render(load_ir(p), p)
        ir = load_ir(p)
        ir.doc["audio"]["operations"][0]["target_lufs"] = -16
        save_ir(ir, p)
        ad2 = FakeAdapter()
        second = make_service(self.tmp, adapter=ad2).render(load_ir(p), p, resume=first["job"]["id"])
        self.assertEqual(len(second["execution"]["skipped"]), 1)
        self.assertEqual([o.tool for o in ad2.calls if o.kind == "transform"], ["ffmpeg-skill/loudness", "ffmpeg-skill/export"])

    def test_missing_or_tampered_output_is_not_reused(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        first = svc.render(load_ir(p), p)
        recs = list(first["job"]["completed_ops"].values())
        os.remove(recs[0]["output"])                                  # cut output deleted
        Path(recs[1]["output"]).write_bytes(b"tampered-longer")         # loudness output replaced
        ad2 = FakeAdapter()
        second = make_service(self.tmp, adapter=ad2).render(load_ir(p), p, resume=first["job"]["id"])
        self.assertEqual(second["status"], "COMPLETED")
        # cut (deleted) and loudness (tampered) re-run; the export record is intact and its plan-level key is unchanged, so it is reused
        rerun = [o.tool for o in ad2.calls if o.kind == "transform"]
        self.assertEqual(rerun, ["ffmpeg-skill/cut", "ffmpeg-skill/loudness"])
        self.assertEqual(len(second["execution"]["skipped"]), 1)

    def test_replaced_source_without_hash_is_detected_by_stat(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc, hash_sources=False)
        first = svc.render(load_ir(p), p)
        self.assertEqual(len(first["job"]["completed_ops"]), 3)
        Path(self.src).write_bytes(b"\x00" * 128)                   # different size => different fingerprint after re-plan
        p2 = self._plan(make_service(self.tmp, adapter=FakeAdapter()), name="p2.json", hash_sources=False)
        ad2 = FakeAdapter()
        second = make_service(self.tmp, adapter=ad2).render(load_ir(p2), p2, resume=first["job"]["id"])
        self.assertEqual(second["execution"]["skipped"], [])

    def test_resume_unknown_job_is_an_error(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        with self.assertRaises(FileNotFoundError):
            svc.render(load_ir(p), p, resume="last")
        with self.assertRaises(FileNotFoundError):
            svc.render(load_ir(p), p, resume="job_doesnotexist")

    def test_legacy_string_records_are_never_trusted(self):
        from video_agent.execution.executor import record_matches
        self.assertFalse(record_matches("/some/path"))
        self.assertFalse(record_matches({"output": "/nope", "size": 1, "mtime": 1.0}))


class RevisionTests(unittest.TestCase):
    """REJECT → revise → Plan v2 → PlanDiff → approve → render, checked on the real state transitions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _plan(self, svc, profile="conference", name="p.json", **kw):
        ir = svc.plan([self.src], profile, **kw)
        p = str(Path(self.tmp) / name)
        save_ir(ir, p)
        return p

    def _dec(self, p, subject):
        return next(d for d in load_ir(p).doc["decisions"] if d["subject"] == subject and d["status"] != "REJECTED")

    def test_reject_requires_reason_and_records_actor_and_time(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        lead = self._dec(p, "silence.leading")
        with self.assertRaises(ValueError):
            svc.reject(load_ir(p), p, [lead["id"]], reason="   ")
        out = svc.reject(load_ir(p), p, [lead["id"]], reason="the lead-in is the chair's introduction", who="reviewer:kaji")
        self.assertEqual(out["rejected"], [lead["id"]])
        ir = load_ir(p)
        rv = ir.doc["execution"]["reviews"][lead["id"]]
        self.assertEqual((rv["action"], rv["by"], rv["reason"], rv["plan_version"]), ("REJECTED", "reviewer:kaji", "the lead-in is the chair's introduction", 1))
        self.assertTrue(rv["at"])
        self.assertEqual(ir.decision(lead["id"])["status"], "REJECTED")
        ev = [e for e in ir.doc["timeline"]["events"] if e["type"] == "USER_DECISION"][-1]
        self.assertEqual(ev["metadata"]["action"], "REJECTED")
        self.assertEqual(ev["metadata"]["reason"], "the lead-in is the chair's introduction")
        self.assertIsNone(ir.doc["revision"]["approved_plan_version"])

    def test_plan_with_rejected_decision_can_never_render(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="keep the intro")
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "BLOCKED")
        self.assertEqual(out["rejected"][lead["id"]], "keep the intro")
        self.assertEqual([o for o in ad.calls if o.kind == "transform"], [], "no tool ran")
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "BLOCKED", "approve cannot override a rejection")
        with self.assertRaises(ValueError):
            svc.approve(load_ir(p), p, ["all"])
        rep = validate_ir(load_ir(p), svc.caps.resolve())
        self.assertFalse(rep.ok)

    def test_reject_all_blocks_and_revise_yields_empty_plan(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc, profile="youtube")
        svc.reject(load_ir(p), p, ["all"], reason="do nothing to this file")
        self.assertEqual(svc.render(load_ir(p), p)["status"], "BLOCKED")
        out = svc.revise(load_ir(p), p)
        self.assertTrue(out["created"])
        ir = load_ir(p)
        self.assertEqual(ir.version, 2)
        self.assertEqual(ir.doc["video"]["operations"], [])
        self.assertEqual(ir.doc["audio"]["operations"], [])
        self.assertEqual(ir.doc["delivery"]["targets"], [])
        self.assertEqual({d["status"] for d in ir.doc["decisions"]}, {"REJECTED"})

    def test_partial_reject_revise_diff_approve_render(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        v1 = load_ir(p).doc
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="chair introduction must stay", who="reviewer")
        out = svc.revise(load_ir(p), p, who="editor")
        self.assertTrue(out["created"])
        ir = load_ir(p)
        self.assertEqual(ir.version, 2)
        # the rejected operation is gone, the rest survived (conference: no trailing trim because the tail is shorter than 3 s)
        self.assertEqual(ir.doc["video"]["operations"], [])
        self.assertEqual(len(ir.doc["audio"]["operations"]), 1)
        self.assertEqual(len(ir.doc["delivery"]["targets"]), 2)
        # the rejected decision is carried as history with its review; the planner did not re-propose it
        rej = [d for d in ir.doc["decisions"] if d["status"] == "REJECTED"]
        self.assertEqual([d["id"] for d in rej], [lead["id"]])
        self.assertEqual(ir.doc["execution"]["reviews"][lead["id"]]["reason"], "chair introduction must stay")
        self.assertEqual(out["dropped_proposals"][0]["subject"], "silence.leading")
        # PlanDiff names the change
        diff = ir.doc["revision"]["history"][-1]["diff"]
        self.assertEqual(diff["from_version"], 1)
        self.assertIn("video.trim@" + list(ir.doc["assets"])[0], diff["video"]["removed"])
        self.assertTrue(any(line.startswith("VIDEO") and "removed" in line for line in diff["summary"]))
        self.assertEqual(ir.doc["revision"]["history"][-1]["rejection_reasons"][lead["id"]], "chair introduction must stay")
        # v1 is preserved untouched
        snap = load_ir(out["snapshot"]).doc
        self.assertEqual(snap["plan"]["version"], 1)
        self.assertEqual(len(snap["video"]["operations"]), 1)
        self.assertEqual(snap["provenance"]["plan_hash"], v1["provenance"]["plan_hash"], "rejection never changed v1's plan content")
        self.assertEqual(snap["decisions"][0]["id"], v1["decisions"][0]["id"])
        self.assertTrue(any(l.startswith("REJECTED silence.leading") and "chair introduction" in l for l in diff["summary"]), diff["summary"])
        # v2 needs approval even though nothing is CONFIRM-pending
        self.assertEqual(load_ir(p).pending_confirmations(), [])
        r = svc.render(load_ir(p), p)
        self.assertEqual(r["status"], "WAITING_FOR_APPROVAL")
        self.assertEqual(r["plan_version"], 2)
        a = svc.approve(load_ir(p), p, ["all"], who="reviewer")
        self.assertTrue(a["renderable"])
        self.assertEqual(a["approved_plan_version"], 2)
        r = svc.render(load_ir(p), p)
        self.assertEqual(r["status"], "COMPLETED", r.get("execution"))
        self.assertEqual([o.tool for o in ad.calls if o.kind == "transform"], ["ffmpeg-skill/loudness", "ffmpeg-skill/export", "ffmpeg-skill/export"])
        self.assertEqual(r["job"]["plan_version"], 2)

    def test_hashes_approval_vs_revision(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        ir = load_ir(p)
        ph1, ih1 = ir.plan_hash(), ir.ir_hash()
        lead = self._dec(p, "silence.leading")
        svc.reject(ir, p, [lead["id"]], reason="x")
        self.assertEqual(ir.plan_hash(), ph1, "rejection does not change plan_hash")
        self.assertNotEqual(ir.ir_hash(), ih1, "rejection changes ir_hash")
        svc.revise(load_ir(p), p)
        ir2 = load_ir(p)
        self.assertNotEqual(ir2.plan_hash(), ph1, "revision changes plan_hash")
        ph2 = ir2.plan_hash()
        svc.approve(ir2, p, ["all"])
        self.assertEqual(load_ir(p).plan_hash(), ph2, "approval does not change plan_hash")

    def test_v1_job_and_provenance_are_independent_from_v2(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc, profile="youtube")
        j1 = svc.render(load_ir(p), p)
        self.assertEqual(j1["status"], "COMPLETED")
        loud = self._dec(p, "audio.loudness")
        svc.reject(load_ir(p), p, [loud["id"]], reason="levels were fine on the venue PA")
        svc.revise(load_ir(p), p)
        svc.approve(load_ir(p), p, ["all"])
        # plain render of v2: nothing from v1 is reused
        j2 = svc.render(load_ir(p), p)
        self.assertEqual(j2["status"], "COMPLETED")
        self.assertEqual(j2["execution"]["skipped"], [])
        self.assertIsNone(j2["job"]["resumed_from"])
        self.assertNotEqual(j1["job"]["id"], j2["job"]["id"])
        p1 = json.loads((Path(j1["job"]["workspace"]) / "jobs" / j1["job"]["id"] / "provenance.json").read_text())
        p2 = json.loads((Path(j2["job"]["workspace"]) / "jobs" / j2["job"]["id"] / "provenance.json").read_text())
        self.assertEqual((p1["plan_version"], p2["plan_version"]), (1, 2))
        self.assertEqual([e["tool"] for e in p1["operations"]], ["ffmpeg-skill/cut", "ffmpeg-skill/loudness", "ffmpeg-skill/export", "ffmpeg-skill/check"])
        self.assertEqual([e["tool"] for e in p2["operations"]], ["ffmpeg-skill/cut", "ffmpeg-skill/export", "ffmpeg-skill/check"])
        self.assertIn(loud["id"], p2["reviews"])
        self.assertNotIn(loud["id"], p1["reviews"])
        # resume across versions: only the unchanged cut is reused; the export (whose input changed) is not
        ad3 = FakeAdapter()
        j3 = make_service(self.tmp, adapter=ad3).render(load_ir(p), p, resume=j1["job"]["id"])
        self.assertEqual(j3["status"], "COMPLETED")
        self.assertEqual(len(j3["execution"]["skipped"]), 1)
        self.assertEqual([o.tool for o in ad3.calls if o.kind == "transform"], ["ffmpeg-skill/export"])
        self.assertTrue(j3["resume"]["plan_changed"])

    def test_revision_after_approval_needs_reapproval_and_keeps_history(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="r1")
        svc.revise(load_ir(p), p)
        svc.approve(load_ir(p), p, ["all"])
        self.assertFalse(load_ir(p).needs_reapproval())
        # a second round: structured feedback changes the loudness target
        out = svc.revise(load_ir(p), p, feedback="-16 に揃えて", user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        self.assertTrue(out["created"])
        ir = load_ir(p)
        self.assertEqual(ir.version, 3)
        self.assertTrue(ir.needs_reapproval())
        self.assertEqual(svc.render(ir, p)["status"], "WAITING_FOR_APPROVAL")
        self.assertEqual(ir.doc["audio"]["operations"][0]["target_lufs"], -18)
        self.assertTrue(any("AUDIO" in l and "-18" in l for l in ir.doc["revision"]["history"][-1]["diff"]["summary"]))
        # rejection reason from v1 survives two revisions
        self.assertEqual(ir.doc["execution"]["reviews"][lead["id"]]["reason"], "r1")
        self.assertEqual([h["version"] for h in ir.doc["revision"]["history"]], [2, 3])
        self.assertEqual(len(ir.doc["revision"]["feedback"]), 1)
        self.assertTrue(Path(out["snapshot"]).exists() and out["snapshot"].endswith(".v2.json"))
        self.assertTrue(Path(str(Path(p).with_name("p.v1.json"))).exists())

    def test_revise_twice_without_changes_is_idempotent(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="r1")
        first = svc.revise(load_ir(p), p)
        self.assertTrue(first["created"])
        before = json.loads(Path(p).read_text())
        again = svc.revise(load_ir(p), p)
        self.assertFalse(again["created"])
        self.assertEqual(json.loads(Path(p).read_text()), before, "IR untouched by a no-op revision")
        self.assertEqual(load_ir(p).version, 2)
        self.assertEqual(len(load_ir(p).doc["revision"]["history"]), 1)

    def test_feedback_without_plan_change_never_creates_an_empty_version(self):
        svc = make_service(self.tmp)
        p = self._plan(svc, profile="youtube")
        loud = self._dec(p, "audio.loudness")
        svc.reject(load_ir(p), p, [loud["id"]], reason="levels fine")
        self.assertTrue(svc.revise(load_ir(p), p)["created"])
        svc.approve(load_ir(p), p, ["all"])
        # asking for a different target re-proposes loudness, which was rejected → suppressed → no plan change → no version
        out = svc.revise(load_ir(p), p, feedback="少し下げて", user_requirements={"audio.loudness.target_lufs": -18})
        self.assertFalse(out["created"])
        self.assertIn("rejected earlier", out["reason"])
        ir = load_ir(p)
        self.assertEqual(ir.version, 2)
        self.assertEqual(len(ir.doc["revision"]["feedback"]), 1, "feedback is recorded once")
        self.assertFalse(ir.needs_reapproval(), "approval of v2 is untouched")
        again = svc.revise(load_ir(p), p, feedback="少し下げて", user_requirements={"audio.loudness.target_lufs": -18})
        self.assertFalse(again["created"])
        self.assertEqual(len(load_ir(p).doc["revision"]["feedback"]), 1, "identical feedback is not duplicated")
        self.assertEqual([h["version"] for h in load_ir(p).doc["revision"]["history"]], [2])

    def test_revise_without_rejections_or_feedback_creates_nothing(self):
        svc = make_service(self.tmp)
        p = self._plan(svc)
        out = svc.revise(load_ir(p), p)
        self.assertFalse(out["created"])
        self.assertEqual(load_ir(p).version, 1)
        self.assertFalse(Path(str(Path(p).with_name("p.v1.json"))).exists())

    def test_failure_and_resume_inside_a_revised_plan(self):
        failing = FakeAdapter(fail_tools={"ffmpeg-skill/export": 9})
        svc = make_service(self.tmp, adapter=failing)
        p = self._plan(svc, profile="youtube")
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="keep intro")
        svc.revise(load_ir(p), p)
        svc.approve(load_ir(p), p, ["all"])
        j1 = svc.render(load_ir(p), p)
        self.assertEqual(j1["status"], "FAILED")
        self.assertEqual(j1["job"]["plan_version"], 2)
        # v2 still trims the trailing silence (only the leading one was rejected)
        self.assertEqual(load_ir(p).doc["video"]["operations"][0]["keep"][0][0], 0.0)
        j2 = make_service(self.tmp, adapter=FakeAdapter()).render(load_ir(p), p, resume="last")
        self.assertEqual(j2["status"], "COMPLETED")
        self.assertEqual(len(j2["execution"]["skipped"]), 2, "cut (trailing) and loudness from the failed v2 job are reused")
        ir = load_ir(p)
        self.assertEqual([r["plan_version"] for r in ir.doc["provenance"]["runs"]], [2, 2])
        self.assertEqual(ir.doc["execution"]["reviews"][lead["id"]]["reason"], "keep intro")

    def test_revise_does_not_touch_media(self):
        ad = FakeAdapter()
        svc = make_service(self.tmp, adapter=ad)
        p = self._plan(svc)
        n = len(ad.calls)
        lead = self._dec(p, "silence.leading")
        svc.reject(load_ir(p), p, [lead["id"]], reason="x")
        svc.revise(load_ir(p), p)
        self.assertEqual(len(ad.calls), n, "revision is a pure re-plan from recorded observations")


class SkillToolBoundaryTests(unittest.TestCase):
    """Skill (what) → Capability (what is possible here) → Tool (what executes). The plan names the tool; the compiler never chooses."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def test_select_tool_follows_capabilities_and_adapters(self):
        from video_agent.skills import default_registry
        reg = default_registry()
        caps = FakeCaps().resolve()
        self.assertEqual(reg.select_tool("silence_cleanup", caps, lambda t: True), ("ffmpeg-skill/cut", "ok"))
        tool, reason = reg.select_tool("silence_cleanup", FakeCaps(missing={"encoder:libx264"}).resolve(), lambda t: True)
        self.assertIsNone(tool)
        self.assertIn("encoder:libx264", reason)
        tool, reason = reg.select_tool("silence_cleanup", caps, lambda t: False)
        self.assertIsNone(tool)
        self.assertIn("no registered adapter", reason)
        tool, reason = reg.select_tool("semantic_deletion", caps, lambda t: True)
        self.assertIsNone(tool, "declared future skills are never selectable even when their tools exist")
        self.assertIn("not implemented", reason)

    def test_select_tool_collision_policy_three_tiers(self):
        """docs/CAPABILITY_MODEL.md's "Capability collision policy": when 2+ Providers are usable for a skill,
        (1) an explicit provider always wins if it names a usable candidate, (2) failing that a default
        provider is used if it names a usable candidate, (3) failing that too, this refuses loudly (never an
        arbitrary pick) -- unless the skill is one of the OS's own baked-in DEFAULT_PROVIDERS, in which case
        that silent-by-design fallback (the exact choice `skills/providers.default_providers()` would also
        reach) keeps today's behaviour when a caller passes neither."""
        from video_agent.skills import default_registry
        reg = default_registry()
        caps = FakeCaps().resolve()
        supports_both = lambda t: True   # noqa: E731 -- both ffmpeg-skill/loudness and media-analysis/loudness "installed"
        # Tier 1: explicit always wins over the OS's own baked-in default (ffmpeg-skill)
        self.assertEqual(reg.select_tool("loudness_analysis", caps, supports_both, explicit="media-analysis"), ("media-analysis/loudness", "ok (explicit provider)"))
        # an explicit provider that names no usable candidate is a loud, actionable error -- never silently ignored
        tool, reason = reg.select_tool("loudness_analysis", caps, supports_both, explicit="nope-skill")
        self.assertIsNone(tool)
        self.assertIn("nope-skill", reason); self.assertIn("ffmpeg-skill", reason); self.assertIn("media-analysis", reason)
        # Tier 2: an explicit default (e.g. a workspace providers.json entry) is used when nothing explicit was asked
        self.assertEqual(reg.select_tool("loudness_analysis", caps, supports_both, default="media-analysis"), ("media-analysis/loudness", "ok (default provider)"))
        # neither given: the OS's own baked-in default (skills/registry.DEFAULT_PROVIDERS) is used, same reason as before this policy existed
        self.assertEqual(reg.select_tool("loudness_analysis", caps, supports_both), ("ffmpeg-skill/loudness", "ok"))
        # a skill with only one usable candidate never consults either tier: explicit naming a *different*, unavailable provider is simply moot
        self.assertEqual(reg.select_tool("loudness_analysis", caps, lambda t: t == "ffmpeg-skill/loudness", explicit="media-analysis"), ("ffmpeg-skill/loudness", "ok"))
        # Tier 3: a genuine collision with no OS-level default declared for it (unlike the 4 already known ones) refuses rather than guessing
        reg.get("loudness_analysis").tools = ["alpha-skill/loudness", "beta-skill/loudness"]
        tool, reason = reg.select_tool("loudness_analysis", caps, supports_both)
        self.assertIsNone(tool, reason)
        self.assertIn("2 providers available", reason); self.assertIn("alpha-skill", reason); self.assertIn("beta-skill", reason)
        self.assertIn("provider.loudness_analysis", reason)
        # ... and the same collision resolves cleanly once either tier actually names one of the two
        self.assertEqual(reg.select_tool("loudness_analysis", caps, supports_both, explicit="beta-skill")[0], "beta-skill/loudness")
        self.assertEqual(reg.select_tool("loudness_analysis", caps, supports_both, default="alpha-skill")[0], "alpha-skill/loudness")

    def test_future_skills_are_listed_but_never_available(self):
        svc = make_service(self.tmp)
        rows = {r["skill"]: r for r in svc.skills()}
        self.assertEqual(rows["semantic_deletion"]["status"], "NOT_IMPLEMENTED")
        self.assertNotIn("caption_generation", rows, "replaced by subtitle_generation / subtitle_burn_in (ADR-031)")
        self.assertEqual(rows["subtitle_burn_in"]["status"], "UNAVAILABLE", "implemented, no subtitle-skill installed here")
        self.assertEqual(rows["silence_cleanup"]["status"], "AVAILABLE")
        self.assertEqual(rows["silence_cleanup"]["tool"], "ffmpeg-skill/cut")
        self.assertNotIn("semantic_deletion", svc.tools_for())
        self.assertNotIn("subtitle_burn_in", svc.tools_for())

    def test_plan_steps_name_registry_selected_tools_and_compiler_uses_them(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        steps = {s["skill"]: s["tool"] for s in ir.doc["plan"]["steps"]}
        self.assertEqual(steps, {"silence_cleanup": "ffmpeg-skill/cut", "loudness_normalization": "ffmpeg-skill/loudness", "delivery_export": "ffmpeg-skill/export", "delivery_check": "ffmpeg-skill/check"})
        ops, _ = compile_ir(ir, "/w/jobs/j")
        self.assertEqual([(o.skill, o.tool) for o in ops], [("silence_cleanup", "ffmpeg-skill/cut"), ("loudness_normalization", "ffmpeg-skill/loudness"), ("delivery_export", "ffmpeg-skill/export"), ("delivery_check", "ffmpeg-skill/check")])
        # the compiler follows the plan, not a literal: renaming the tool in the plan changes the compiled operation
        ir.doc["plan"]["steps"][0]["tool"] = "other-skill/trim"
        ops2, _ = compile_ir(ir, "/w/jobs/j")
        self.assertEqual(ops2[0].tool, "other-skill/trim")
        # ...and the validator refuses it because no adapter supports that tool / it is not a declared tool of the skill
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: t.startswith("ffmpeg-skill/"))
        self.assertFalse(rep.ok)
        self.assertTrue(any("not a declared tool" in e for e in rep.errors), rep.errors)

    def test_validator_rejects_steps_without_tool_or_with_future_skill(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        ir.doc["plan"]["steps"][1]["tool"] = None
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertTrue(any("has no selected tool" in e or "plan/steps/1/tool" in e for e in rep.errors), rep.errors)  # schema rejects null first
        ir = svc.plan([self.src], "youtube")
        ir.doc["plan"]["steps"].append({"id": "step_sync", "skill": "semantic_deletion", "tool": "ffmpeg-skill/sync", "decision_ids": [], "params": {}})
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertTrue(any("not implemented" in e for e in rep.errors), rep.errors)
        ir = svc.plan([self.src], "youtube")
        ir.doc["plan"]["steps"] = [s for s in ir.doc["plan"]["steps"] if s["skill"] != "silence_cleanup"]
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertTrue(any("has no plan step" in e for e in rep.errors), rep.errors)

    def test_compiler_refuses_plan_without_tool(self):
        from video_agent.execution import CompileError
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        ir.doc["plan"]["steps"] = []
        with self.assertRaises(CompileError):
            compile_ir(ir, "/w/jobs/j")

    def test_missing_adapter_blocks_the_decision(self):
        class NoTools(FakeAdapter):
            def supports(self, tool):
                return tool.startswith("ffmpeg-skill/") and not tool.endswith("/export")
        svc = make_service(self.tmp, adapter=NoTools())
        ir = svc.plan([self.src], "youtube")
        blocked = [d for d in ir.doc["decisions"] if d["approval"] == "BLOCK"]
        self.assertTrue(blocked)
        self.assertIn("no registered adapter", blocked[0]["reason"])
        self.assertEqual(blocked[0]["params"]["skill"], "delivery_export")

    def test_missing_engine_gives_a_clear_error_not_a_keyerror(self):
        class Nothing(FakeAdapter):
            def supports(self, tool):
                return False
        svc = make_service(self.tmp, adapter=Nothing())
        with self.assertRaises(RuntimeError) as cm:
            svc.check(self.src, "youtube")
        self.assertIn("media_probe", str(cm.exception))
        self.assertIn("no registered adapter", str(cm.exception))
        with self.assertRaises(RuntimeError):
            svc.plan([self.src], "youtube")

    def test_router_dispatches_by_adapter_support(self):
        from video_agent.tools import ToolRouter, ToolError
        a = FakeAdapter()
        class Other(FakeAdapter):
            name = "other"
            def supports(self, tool):
                return tool.startswith("other/")
        router = ToolRouter([a, Other()])
        self.assertTrue(router.supports("ffmpeg-skill/cut"))
        self.assertTrue(router.supports("other/x"))
        self.assertFalse(router.supports("nope/x"))
        self.assertIs(router.adapter_for("other/x").__class__, Other)
        with self.assertRaises(ToolError):
            router.measure("nope/x", {})
        self.assertEqual(router.measure("ffmpeg-skill/probe", {"inputs": ["/x"]}).tool, "ffmpeg-skill/probe")

    def test_no_tool_id_literals_outside_tool_layer(self):
        """Orchestration code must not hard-code engine tool ids or carry a default engine map: tool ids come only from
        SkillRegistry.select_tool / resolve_tools. Allowed: skills/ (candidates), tools/ (adapters), recovery.py (alt args are tool knowledge)."""
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        offenders = []
        for py in root.rglob("*.py"):
            rel = py.relative_to(root).as_posix()
            text = py.read_text(encoding="utf-8")
            if "DEFAULT_TOOLS" in text:
                offenders.append(f"{rel}: DEFAULT_TOOLS")
            if rel.startswith(("tools/", "skills/")) or rel == "execution/recovery.py":
                continue
            for i, line in enumerate(text.splitlines(), 1):
                code = line.split("#", 1)[0]
                if '"ffmpeg-skill/' in code or "'ffmpeg-skill/" in code:
                    offenders.append(f"{rel}:{i}: {line.strip()}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    # ---- the registry is the only tool selection point: components called directly must not fall back to an engine
    def test_planner_has_no_default_engine(self):
        from video_agent.agent.planner import build_plan
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        analysis = AnalysisResult.from_ir(ir.doc)
        decisions = [Decision.from_dict(d) for d in ir.doc["decisions"]]
        with self.assertRaises(TypeError):
            build_plan(decisions, analysis, None)
        plan = build_plan(decisions, analysis, {})
        self.assertTrue(plan["steps"], "steps are still emitted so the validator can name the missing tool")
        self.assertEqual([st["tool"] for st in plan["steps"]], [None] * len(plan["steps"]))
        self.assertTrue(any("no executable tool" in line for line in plan["summary"]))
        self.assertNotIn("ffmpeg-skill", json.dumps(plan))
        ir.doc["plan"] = plan
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertFalse(rep.ok)
        with self.assertRaises(CompileError):
            compile_ir(ir, "/w/jobs/j")

    def test_analyzer_has_no_default_engine(self):
        from video_agent.media import MediaAnalyzer
        ad = FakeAdapter()
        with self.assertRaises(TypeError):
            MediaAnalyzer(ad, None)
        with self.assertRaises(ToolError) as cm:
            MediaAnalyzer(ad, {})
        self.assertIn("media_probe", str(cm.exception))
        with self.assertRaises(ToolError) as cm:
            MediaAnalyzer(ad, {"media_probe": "x/probe", "silence_analysis": "x/silence"})
        self.assertIn("loudness_analysis", str(cm.exception))
        self.assertEqual(ad.calls, [], "constructing the analyzer never touches a tool")

    def test_qa_has_no_default_engine(self):
        from video_agent.qa import run_qa
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        ad = FakeAdapter()
        with self.assertRaises(TypeError):
            run_qa(ad, ir.doc, {}, [], None)
        with self.assertRaises(ToolError) as cm:
            run_qa(ad, ir.doc, {}, [], {})
        self.assertIn("delivery_check", str(cm.exception))
        self.assertEqual(ad.calls, [], "QA without a tool map never measures anything")
        rep = run_qa(ad, ir.doc, {}, [], svc.tools_for(svc.adapter([])))
        self.assertEqual(rep.items, [], "no artifacts yet: nothing to check, no fallback engine consulted")

    def test_registry_selected_tool_propagates_to_the_adapter(self):
        """Registry → Service → planner (plan.steps[].tool) → compiler (Operation.tool) → ToolRouter → adapter, for a
        tool that is not ffmpeg-skill. Nothing downstream rewrites or defaults the tool id. Both other-skill and
        ffmpeg-skill are usable candidates here (a real collision), so an explicit `provider.silence_cleanup`
        choice is what selects other-skill (docs/CAPABILITY_MODEL.md's collision policy, Tier 1) -- exactly the
        supported extension path, not an accident of declaration order."""
        from video_agent.tools import ToolRouter
        class OtherEngine(FakeAdapter):
            name = "other-skill"
            version = "9.9-fake"
            ALIASES = {"trim": "cut"}
            def supports(self, tool):
                return tool.startswith("other-skill/")
        ff, other = FakeAdapter(), OtherEngine()
        svc = make_service(self.tmp, adapter=ToolRouter([ff, other]))
        svc.registry.get("silence_cleanup").tools = ["other-skill/trim", "ffmpeg-skill/cut"]
        provider_choice = {"provider.silence_cleanup": "other-skill"}
        self.assertEqual(svc.tools_for(user_requirements=provider_choice)["silence_cleanup"], "other-skill/trim")
        ir = svc.plan([self.src], "youtube", user_requirements=provider_choice)
        steps = {st["skill"]: st["tool"] for st in ir.doc["plan"]["steps"]}
        self.assertEqual(steps["silence_cleanup"], "other-skill/trim")
        self.assertEqual(steps["delivery_export"], "ffmpeg-skill/export")
        self.assertEqual(ir.doc["source"]["tool_versions"]["other-skill"], "9.9-fake")
        ops, _ = compile_ir(ir, "/w/jobs/j")
        self.assertEqual([(o.skill, o.tool) for o in ops if o.skill == "silence_cleanup"], [("silence_cleanup", "other-skill/trim")])
        p = str(Path(self.tmp) / "c.json")
        save_ir(ir, p)
        out = svc.render(ir, p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual([o.tool for o in other.calls], ["other-skill/trim"], "the other engine ran exactly the trim")
        self.assertNotIn("other-skill/trim", [o.tool for o in ff.calls])
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        trim = next(e for e in prov["operations"] if e["skill"] == "silence_cleanup")
        self.assertEqual((trim["tool"], trim["tool_version"]), ("other-skill/trim", "9.9-fake"))
        exp = next(e for e in prov["operations"] if e["skill"] == "delivery_export")
        self.assertEqual((exp["tool"], exp["tool_version"]), ("ffmpeg-skill/export", "0.8.4-fake"))
        # the job's artifact record follows the export tool, not a fixed engine name
        self.assertEqual(out["job"]["artifacts"][0]["tool"], "ffmpeg-skill/export")


class ProviderPolicyTests(unittest.TestCase):
    """skills/providers.py: Tiers 1 (explicit `--set provider.<skill>=<package>`) and 2 (default-provider
    policy, OS-level baked-in overridden by a workspace `providers.json`) of docs/CAPABILITY_MODEL.md's
    collision policy. Tier 3 (refusal) is exercised directly against SkillRegistry.select_tool() in
    SkillToolBoundaryTests; this class is about how the two config-derived dicts are built."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_explicit_providers_extracts_only_provider_dot_keys(self):
        from video_agent.skills.providers import explicit_providers
        got = explicit_providers({"provider.loudness_analysis": "media-analysis", "audio.loudness.target_lufs": -16, "provider.": "ignored-empty-name"})
        self.assertEqual(got, {"loudness_analysis": "media-analysis"})
        self.assertEqual(explicit_providers({}), {})
        self.assertEqual(explicit_providers(None), {})

    def test_default_providers_is_the_os_baked_in_default_with_no_workspace_file(self):
        from video_agent.skills.providers import default_providers
        from video_agent.skills.registry import DEFAULT_PROVIDERS
        self.assertEqual(default_providers(self.tmp), DEFAULT_PROVIDERS)
        self.assertIsNot(default_providers(self.tmp), DEFAULT_PROVIDERS, "a caller must never be able to mutate the module's own baked-in dict")

    def test_default_providers_workspace_file_overrides_per_skill(self):
        from video_agent.skills.providers import default_providers
        (Path(self.tmp) / "providers.json").write_text(json.dumps({"loudness_analysis": "media-analysis"}), encoding="utf-8")
        got = default_providers(self.tmp)
        self.assertEqual(got["loudness_analysis"], "media-analysis")
        self.assertEqual(got["media_probe"], "ffmpeg-skill", "an unrelated skill's OS-level default is untouched by an override naming a different skill")

    def test_default_providers_malformed_workspace_file_is_a_loud_error(self):
        from video_agent.skills.providers import default_providers
        (Path(self.tmp) / "providers.json").write_text("not json", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            default_providers(self.tmp)
        self.assertIn("providers.json", str(ctx.exception))
        (Path(self.tmp) / "providers.json").write_text(json.dumps({"loudness_analysis": 3}), encoding="utf-8")
        with self.assertRaises(ValueError):
            default_providers(self.tmp)
        (Path(self.tmp) / "providers.json").write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
        with self.assertRaises(ValueError):
            default_providers(self.tmp)

    def test_plan_rejects_unknown_skill_name_in_provider_requirement(self):
        """A `provider.<skill>` requirement naming a skill that does not exist would otherwise resolve to
        nothing and silently apply to no real skill, indistinguishable from a correct choice that just
        happens not to collide -- caught eagerly instead, like every other requirement-shape mistake."""
        svc = make_service(self.tmp)
        src = fake_media(self.tmp)
        with self.assertRaises(ValueError) as ctx:
            svc.plan([src], "generic", user_requirements={"provider.no_such_skill": "ffmpeg-skill"})
        self.assertIn("no_such_skill", str(ctx.exception))
        ir = svc.plan([src], "generic", user_requirements={"provider.loudness_analysis": "ffmpeg-skill"})
        self.assertIn("provider.loudness_analysis", {r["key"] for r in ir.doc["requirements"]}, "a valid provider choice is still recorded, for provenance, even where FakeAdapter leaves nothing to disambiguate")


class EcosystemContractTests(unittest.TestCase):
    """AI Video Production Ecosystem: Skill package → Tool → Adapter → runtime, with ffmpeg-skill as the only implemented
    Reference Skill. Future skills exist only in docs; a fake package is registered in test scope only."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    # Test A — ffmpeg-skill is registered as the Reference Skill package
    def test_reference_skill_package_is_registered(self):
        from video_agent.tools.ffmpeg_skill import PACKAGE
        svc = make_service(self.tmp)
        pkgs = {p.skill_id: p for p in svc.registry.packages()}
        self.assertEqual(list(pkgs), ["artifacts-skill", "audio-production", "color-grading", "detection", "diarization", "dubbing", "ffmpeg-skill", "hyperframes-skill", "imagemagick-skill", "ingest", "media-analysis", "motion-graphics", "nle-bridge", "publish", "qc", "remotion-ffmpeg-skill", "slide-sync", "sound-design", "subtitle", "thumbnail", "transcription", "video-editing", "voice-enhance"],
                         "implemented packages: the Reference Skill, the observation Skill (PR #12), the recognition Skill (PR #13), the editing Skill (PR #18), the audio production Skill (ADR-030) and the five finishing Skills (ADR-031 / ADR-032), Skill (ADR-030), Skill (ADR-030), Skill (ADR-030), Skill (ADR-030), ingest (ADR-066), voice-enhance (ADR-073), imagemagick-skill (ADR-077), dubbing (ADR-085), diarization (ADR-086), publish (ADR-087), nle-bridge (ADR-089), detection (ADR-090), slide-sync (ADR-091), sound-design (ADR-092), remotion-ffmpeg-skill (ADR-093), artifacts-skill (ADR-095), hyperframes-skill (ADR-114)")
        self.assertEqual(PACKAGE.validate(), [])
        self.assertEqual((PACKAGE.repository, PACKAGE.capabilities), ("kajisho5/ffmpeg-skill", ["ffmpeg", "ffprobe", "ffmpeg-skill"]))
        rows = {r["skill_id"]: r for r in svc.packages()}
        self.assertEqual(sorted(rows), ["artifacts-skill", "audio-production", "color-grading", "detection", "diarization", "dubbing", "ffmpeg-skill", "hyperframes-skill", "imagemagick-skill", "ingest", "media-analysis", "motion-graphics", "nle-bridge", "publish", "qc", "remotion-ffmpeg-skill", "slide-sync", "sound-design", "subtitle", "thumbnail", "transcription", "video-editing", "voice-enhance"])
        self.assertTrue(rows["video-editing"]["implemented"] and not rows["video-editing"]["available"], "adapter exists; no installation in unit tests")
        self.assertTrue(rows["ffmpeg-skill"]["implemented"] and rows["ffmpeg-skill"]["available"])
        self.assertEqual(rows["ffmpeg-skill"]["version"], "0.8.4-fake", "version comes from the adapter that detected the checkout")
        self.assertTrue(rows["media-analysis"]["implemented"] and not rows["media-analysis"]["available"], "adapter exists; no installation in unit tests")

    # Test B — its tools are recognised, typed, and consistent with the adapter
    def test_reference_skill_tools(self):
        from video_agent.tools.ffmpeg_skill import PACKAGE
        from video_agent.tools.ffmpeg_skill.catalog import CATALOG
        self.assertEqual(PACKAGE.tool_ids(), ["ffmpeg-skill/" + k for k in CATALOG])
        cut, probe = PACKAGE.tool("ffmpeg-skill/cut"), PACKAGE.tool("ffmpeg-skill/probe")
        self.assertEqual((cut.kind, cut.skill_id, cut.required_capabilities), ("transform", "ffmpeg-skill", ["encoder:libx264", "ffmpeg-skill:cut"]))   # ADR-056: the contract-checked per-tool capability
        self.assertEqual((probe.kind, probe.inputs), ("measure", ["inputs"]))
        svc = make_service(self.tmp)
        self.assertEqual(svc.registry.tool("ffmpeg-skill/cut").tool_id, "ffmpeg-skill/cut")
        self.assertIsNone(svc.registry.tool("ffmpeg-skill/nope"))
        self.assertIsNone(svc.registry.tool("media-analysis-skill/probe"), "future packages are not registered")

    # Test C — Skill (production) → Tool (package) → Adapter relation is closed: no dangling candidates
    def test_skill_tool_adapter_relation(self):
        svc = make_service(self.tmp)
        self.assertEqual(svc.registry.unknown_tool_candidates(), [], "every tool candidate belongs to a registered package")
        router = svc.adapter([])
        for spec in svc.registry.all():
            if not spec.implemented:
                continue   # declared future skills may cite tools that are not catalogued yet; they are never selected
            for t in spec.tools:
                self.assertEqual(t.split("/", 1)[0], svc.registry.tool(t).skill_id, "every candidate belongs to a registered package")
            selected = svc.tools_for(router).get(spec.name)
            if selected:
                self.assertIs(router.adapter_for(selected).__class__, FakeAdapter)
        rows = {r["skill"]: r for r in svc.skills()}
        self.assertEqual(rows["silence_cleanup"]["packages"], ["ffmpeg-skill", "video-editing"], "candidates in declared order (PR #18 adds video-editing/cut)")

    # Test D — declared future skills are never AVAILABLE, and no future package exists
    def test_future_skills_never_available(self):
        svc = make_service(self.tmp)
        rows = {r["skill"]: r for r in svc.skills()}
        for name in ("semantic_deletion",):
            self.assertEqual((rows[name]["status"], rows[name]["implemented"]), ("NOT_IMPLEMENTED", False))
        # ADR-062: video_trim (video-editing/trim) is wired now: implemented, unavailable without the Skill installed
        self.assertEqual((rows["video_trim"]["status"], rows["video_trim"]["implemented"]), ("UNAVAILABLE", True))
        self.assertNotIn("caption_generation", rows, "the former caption_generation declaration (ffmpeg-skill/caption) is replaced by subtitle_generation / subtitle_burn_in (ADR-031)")
        self.assertEqual((rows["subtitle_generation"]["implemented"], rows["subtitle_generation"]["status"]), (True, "UNAVAILABLE"), "implemented; no installation in unit tests")
        src = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        future: tuple = ()   # every Skill of the ecosystem is integrated (media-analysis PR #12, transcription PR #13, video-editing PR #18, audio-production ADR-030, subtitle / thumbnail / color-grading / motion-graphics / qc ADR-031 / ADR-032)
        hits = [f"{py.relative_to(src)}: {n}" for py in src.rglob("*.py") for n in future if n in py.read_text(encoding="utf-8")]
        self.assertEqual(hits, [], "future skill packages must not appear in production code")

    # Test E — tool selection has no default fallback (covered in depth by SkillToolBoundaryTests; contract-level check here)
    def test_no_default_tool_fallback(self):
        svc = make_service(self.tmp)
        self.assertEqual(svc.registry.resolve_tools(svc.caps.resolve(), lambda t: False), {})
        rows = {r["skill"]: r for r in svc.registry.availability(svc.caps.resolve(), lambda t: False)}
        self.assertTrue(all(r["tool"] is None for r in rows.values()))
        pk = next(p for p in svc.registry.package_availability(svc.caps.resolve(), lambda t: False) if p["skill_id"] == "ffmpeg-skill")
        self.assertFalse(pk["available"])
        self.assertIn("no registered adapter", pk["reason"])

    # Test H + I + F + G — a fake package registered in test scope propagates unchanged and needs no core change
    def test_fake_skill_package_in_test_scope_only(self):
        from video_agent.skills import SkillPackage, ToolSpec
        from video_agent.tools import ToolRouter

        class FakeSkillAdapter(FakeAdapter):
            name = "fake-skill"
            version = "0.1-test"
            ALIASES = {"tool": "cut"}
            TOOLS = ["tool"]
            def supports(self, tool):
                return tool == "fake-skill/tool"

        ff, fake = FakeAdapter(), FakeSkillAdapter()
        svc = make_service(self.tmp, adapter=ToolRouter([ff, fake]))
        pkg = fake.package()
        self.assertEqual((pkg.skill_id, pkg.tool_ids(), pkg.validate()), ("fake-skill", ["fake-skill/tool"], []))
        with self.assertRaises(ValueError):
            svc.registry.register_package(SkillPackage(skill_id="bad", name="bad", version="1", description="", tools=[ToolSpec(tool_id="other/x", skill_id="other")]))
        # the only "core" change a new package needs: a production skill cites its tool as a candidate. Both
        # fake-skill and ffmpeg-skill are now usable candidates (a real collision), so which one runs is an
        # explicit provider.<skill> choice (docs/CAPABILITY_MODEL.md's collision policy), not declaration order.
        svc.registry.get("silence_cleanup").tools = ["fake-skill/tool", "ffmpeg-skill/cut"]
        self.assertEqual([p.skill_id for p in svc.registry.packages()], ["artifacts-skill", "audio-production", "color-grading", "detection", "diarization", "dubbing", "fake-skill", "ffmpeg-skill", "hyperframes-skill", "imagemagick-skill", "ingest", "media-analysis", "motion-graphics", "nle-bridge", "publish", "qc", "remotion-ffmpeg-skill", "slide-sync", "sound-design", "subtitle", "thumbnail", "transcription", "video-editing", "voice-enhance"])
        self.assertEqual(svc.registry.unknown_tool_candidates(), [])
        ir = svc.plan([self.src], "youtube", user_requirements={"provider.silence_cleanup": "fake-skill"})
        self.assertTrue(svc.validate(ir).ok)
        self.assertEqual({st["skill"]: st["tool"] for st in ir.doc["plan"]["steps"]}["silence_cleanup"], "fake-skill/tool")
        ops, _ = compile_ir(ir, "/w/jobs/j")
        self.assertEqual([o.tool for o in ops if o.skill == "silence_cleanup"], ["fake-skill/tool"])
        p = str(Path(self.tmp) / "eco.json")
        save_ir(ir, p)
        out = svc.render(ir, p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual([o.tool for o in fake.calls], ["fake-skill/tool"])
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        trim = next(e for e in prov["operations"] if e["skill"] == "silence_cleanup")
        self.assertEqual((trim["skill_package"], trim["tool"], trim["tool_version"]), ("fake-skill", "fake-skill/tool", "0.1-test"))
        self.assertEqual(prov["tool_versions"]["fake-skill"], "0.1-test")
        self.assertEqual(prov["skill_versions"]["silence_cleanup"], "1.0")
        # a plan citing a tool no registered package declares is rejected by the validator
        ir.doc["plan"]["steps"][0]["tool"] = "fake-skill/other"
        svc.registry.get("silence_cleanup").tools.append("fake-skill/other")
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertTrue(any("not declared by any registered skill package" in e for e in rep.errors), rep.errors)
        # production registry of a fresh service knows nothing about the fake package
        self.assertEqual([p.skill_id for p in make_service(self.tmp).registry.packages()], ["artifacts-skill", "audio-production", "color-grading", "detection", "diarization", "dubbing", "ffmpeg-skill", "hyperframes-skill", "imagemagick-skill", "ingest", "media-analysis", "motion-graphics", "nle-bridge", "publish", "qc", "remotion-ffmpeg-skill", "slide-sync", "sound-design", "subtitle", "thumbnail", "transcription", "video-editing", "voice-enhance"])

    # Static architecture test — engine knowledge stays in skills/ tools/ recovery.py and the composition root
    def test_no_engine_leakage_in_orchestration(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        allowed = ("tools/", "skills/", "capabilities/")
        allowed_files = {"execution/recovery.py", "service.py", "cli.py", "mcp_server.py", "__init__.py"}   # mcp_server.py: the CLI front end over MCP (ADR-050)
        offenders = []
        for py in root.rglob("*.py"):
            rel = py.relative_to(root).as_posix()
            if rel.startswith(allowed) or rel in allowed_files:
                continue
            for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0].lower()
                if "ffmpeg" in code or "ffprobe" in code:   # capability names (encoder:libx264) are environment vocabulary, allowed
                    offenders.append(f"{rel}:{i}: {line.strip()}")
        self.assertEqual(offenders, [], "\n".join(offenders))


class AIProviderBoundaryTests(unittest.TestCase):
    """AI Provider Contract / Reasoning Boundary (ADR-018). AI is part of the Brain, never an execution authority."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _svc(self, provider, **kw):
        return Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=provider, **kw)

    def _analysis(self):
        return make_service(self.tmp).analyze([self.src], "youtube")[2]

    # A — contract
    def test_fake_provider_satisfies_the_contract(self):
        from video_agent.providers import AIRequest, AIResponse, NullProvider, AIProviderError
        p = FakeAIProvider(recommendations=[])
        req = AIRequest(task_type="production_recommendation", inputs={"observations": []})
        resp = p.complete(req)
        self.assertIsInstance(resp, AIResponse)
        self.assertEqual((resp.provider, resp.model, resp.task_type), ("fake", "fake-model-1", "production_recommendation"))
        self.assertEqual(len(resp.response_hash()), 64)
        self.assertNotIn("api_key", json.dumps(p.describe()))
        with self.assertRaises(ValueError):
            AIRequest(task_type="run_ffmpeg", inputs={})
        with self.assertRaises(AIProviderError):
            NullProvider().complete(req)
        self.assertFalse(NullProvider().available())

    # B + C — AI cannot create observations; its data is AI_GENERATED
    def test_ai_cannot_fabricate_observations(self):
        from video_agent.agent.ai_reasoning import to_inferences
        from video_agent.providers import AIResponse
        analysis = self._analysis()
        n_obs = len(analysis.observations)
        hostile = AIResponse(task_type="production_recommendation", provider="fake", model="m", confidence=0.99,
                             result={"observations": [{"kind": "probe", "data": {"duration": 21.5}}],
                                     "recommendations": [{"intent": "silence_cleanup", "asset_id": analysis.assets[0].id, "statement": "x", "confidence": 0.9,
                                                          "evidence": ["obs_fabricated"], "provenance": "OBSERVED"},
                                                         {"intent": "silence_cleanup", "asset_id": analysis.assets[0].id, "statement": "ok", "confidence": 5,
                                                          "evidence": [analysis.observations[0].id], "provenance": "OBSERVED"}]})
        infs, warns = to_inferences(hostile, analysis, ["silence_cleanup"])
        self.assertEqual(len(analysis.observations), n_obs, "no observation was added")
        self.assertEqual(len(infs), 1)
        self.assertEqual(infs[0].provenance, "AI_GENERATED")
        self.assertEqual(infs[0].evidence, [analysis.observations[0].id])
        self.assertEqual(infs[0].confidence, 1.0, "confidence clamped to 0..1")
        self.assertTrue(any("no existing observation" in w for w in warns))
        # provenance value AI_GENERATED is distinct from OBSERVED/INFERRED at the model level
        from video_agent.models import PROVENANCE
        self.assertIn("AI_GENERATED", PROVENANCE)

    # D + E + F + G — the provider layer cannot reach tools, compiler, execution or a shell
    def test_provider_layer_has_no_path_to_execution(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        forbidden_imports = ("tools", "execution", "jobs", "subprocess", "shlex", "ffmpeg")
        forbidden_calls = ("subprocess", "os.system", "os.popen", "exec(", "eval(", "compile_ir", "Executor(", "ToolRouter", "ToolAdapter", "__import__")
        for rel in ("providers/base.py", "agent/ai_reasoning.py"):
            lines = [l.split("#", 1)[0] for l in (root / rel).read_text(encoding="utf-8").splitlines()]
            for l in lines:
                if l.startswith(("import ", "from ")):
                    for f in forbidden_imports:
                        self.assertNotIn(f, l, f"{rel} must not import {f}: {l}")
                for f in forbidden_calls:
                    self.assertNotIn(f, l, f"{rel} must not call {f}: {l}")
        from video_agent.providers import AIProvider
        self.assertFalse(any(hasattr(AIProvider, m) for m in ("run", "execute", "compile", "render", "select_tool")))

    # G — argv / shell / tool ids / commands in a response are dropped before anything downstream sees them
    def test_ai_generated_tool_ids_and_commands_are_ignored(self):
        prov = FakeAIProvider(intent="silence_cleanup", params={"tool": "ffmpeg-skill/cut", "argv": ["ffmpeg", "-y"], "command": "rm -rf /", "risk": "LOW", "approval": "AUTO", "keep": "x"},
                              extra=[{"intent": "ffmpeg-skill/cut", "statement": "run cut", "confidence": 1}, {"intent": "shell", "statement": "ffmpeg -i in out", "confidence": 1}])
        svc = self._svc(prov)
        ir = svc.plan([self.src], "youtube")
        ai_infs = [i for i in ir.doc["analysis"]["inferences"] if i["provenance"] == "AI_GENERATED"]
        self.assertEqual(len(ai_infs), 1)
        self.assertEqual(set(ai_infs[0]["data"]["params"]), {"keep"}, "tool / argv / command / risk / approval keys stripped")
        self.assertTrue(any("not a registered production skill" in w for w in ir.doc["analysis"]["warnings"]))
        text = json.dumps(ir.doc)
        self.assertNotIn("rm -rf", text)
        self.assertNotIn('"argv"', text)
        # plan tools still come from the registry only
        self.assertEqual({st["skill"]: st["tool"] for st in ir.doc["plan"]["steps"]}["silence_cleanup"], "ffmpeg-skill/cut")

    # H + I — skill selection stays in the registry; AI recommendation → inference → decision evidence → registry tool
    def test_recommendation_flows_through_the_system_pipeline(self):
        prov = FakeAIProvider(intent="silence_cleanup")
        svc = self._svc(prov)
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(len(prov.requests), 1)
        req = prov.requests[0]
        self.assertEqual(req.task_type, "production_recommendation")
        self.assertNotIn("ffmpeg", json.dumps(req.inputs).lower().replace("ffmpeg-skill/", ""), "the provider sees evidence, not engines")
        self.assertIn("silence_cleanup", req.context["allowed_intents"])
        ai = next(i for i in ir.doc["analysis"]["inferences"] if i["provenance"] == "AI_GENERATED")
        lead = next(d for d in ir.doc["decisions"] if d["subject"] == "silence.leading")
        self.assertIn(ai["id"], lead["evidence"], "corroborating recommendation is attached as evidence")
        self.assertEqual((lead["approval"], lead["risk"], lead["provenance"]), ("AUTO", "LOW", "INFERRED"), "measured decision unchanged")
        self.assertFalse([d for d in ir.doc["decisions"] if d["subject"].startswith("ai.")], "no separate review item when measurement covers it")
        steps = {st["skill"]: st["tool"] for st in ir.doc["plan"]["steps"]}
        self.assertEqual(steps["silence_cleanup"], "ffmpeg-skill/cut")
        self.assertTrue(svc.validate(ir).ok)
        ops, _ = compile_ir(ir, "/w/jobs/j")
        self.assertEqual([o.tool for o in ops if o.skill == "silence_cleanup"], ["ffmpeg-skill/cut"])

    # N — policy is not bypassed: an uncorroborated recommendation is a CONFIRM review item, not an operation
    def test_uncorroborated_recommendation_needs_confirmation_and_executes_nothing(self):
        prov = FakeAIProvider(intent="visual_inspection", params={"approval": "AUTO", "risk": "LOW"})
        svc = self._svc(prov)
        ir = svc.plan([self.src], "youtube")
        review = next(d for d in ir.doc["decisions"] if d["subject"] == "ai.visual_inspection")
        self.assertEqual((review["approval"], review["provenance"], review["params"]["executable"]), ("CONFIRM", "AI_GENERATED", False))
        self.assertEqual(review["risk"], svc.registry.get("visual_inspection").risk_level)
        self.assertFalse([st for st in ir.doc["plan"]["steps"] if st["skill"] == "visual_inspection"])
        p = str(Path(self.tmp) / "ai.json")
        save_ir(ir, p)
        out = svc.render(ir, p)
        self.assertEqual(out["status"], "WAITING_FOR_APPROVAL", out.get("status"))
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED")
        self.assertFalse([o for o in out["execution"]["results"] if "look" in o["tool"]], "approving a review item still runs no operation for it")

    # N — BLOCK from policy / capability wins over an AI "go"
    def test_ai_cannot_bypass_block(self):
        prov = FakeAIProvider(intent="delivery_export", params={"approval": "AUTO"})
        svc = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(missing={"encoder:libx264"}), provider=prov)
        ir = svc.plan([self.src], "youtube")
        self.assertTrue(ir.blocked())
        p = str(Path(self.tmp) / "blk.json")
        save_ir(ir, p)
        out = svc.render(ir, p, approve=["all"])
        self.assertIn(out["status"], ("BLOCKED", "FAILED"))
        self.assertIsNone(out.get("execution"), "nothing executed")

    # J — provider failures are AI-domain, degrade to a deterministic plan, and are recorded once (no retry)
    def test_provider_failure_is_recorded_and_not_retried(self):
        for kind in ("TIMEOUT", "RATE_LIMIT", "UNAVAILABLE", "AUTH", "crash"):
            prov = FakeAIProvider(fail=kind)
            svc = self._svc(prov)
            ir = svc.plan([self.src], "youtube")
            self.assertEqual(len(prov.requests), 1, f"{kind}: exactly one attempt")
            calls = ir.doc["provenance"]["ai_calls"]
            self.assertEqual(len(calls), 1)
            self.assertFalse(calls[0]["ok"])
            self.assertEqual(calls[0]["error"]["kind"], "MALFORMED" if kind == "crash" else kind)
            self.assertTrue(any("provider fake failed" in w for w in ir.doc["analysis"]["warnings"]))
            self.assertFalse([i for i in ir.doc["analysis"]["inferences"] if i["provenance"] == "AI_GENERATED"])
            self.assertTrue([st for st in ir.doc["plan"]["steps"]], "deterministic plan still produced")
            self.assertNotIn("INCIDENT", json.dumps(ir.doc["qa"]))
        # malformed structured result
        prov = FakeAIProvider(raw_result={"garbage": 1})
        ir = self._svc(prov).plan([self.src], "youtube")
        self.assertTrue(any("no recommendations list" in w for w in ir.doc["analysis"]["warnings"]))

    # K — budget
    def test_ai_call_budget_stops_calls(self):
        from video_agent.agent.ai_reasoning import AIReasoner, build_request
        from video_agent.providers import AIProviderError
        analysis = self._analysis()
        prov = FakeAIProvider(recommendations=[])
        r = AIReasoner(prov, max_calls=2)
        req = build_request(analysis, ["silence_cleanup"])
        r.ask(req)
        r.ask(req)
        with self.assertRaises(AIProviderError) as cm:
            r.ask(req)
        self.assertEqual(cm.exception.kind, "BUDGET")
        self.assertEqual(len(prov.requests), 2, "the provider is not called once the budget is spent")
        self.assertEqual([c["ok"] for c in r.calls], [True, True, False])
        self.assertEqual(r.calls[-1]["error"]["kind"], "BUDGET")
        # policy: max_ai_calls = 0 means no AI call at all
        svc = self._svc(FakeAIProvider(intent="silence_cleanup"))
        ir = svc.plan([self.src], "youtube", user_requirements=None)
        self.assertEqual(len(ir.doc["provenance"]["ai_calls"]), 1)
        # revisions reuse recorded AI inferences and spend no calls
        p = str(Path(self.tmp) / "b.json")
        save_ir(ir, p)
        svc.reject(load_ir(p), p, ["all"], reason="test")
        svc.revise(load_ir(p), p)
        v2 = load_ir(p)
        self.assertEqual(len(svc.provider.requests), 1, "revise did not call the provider")
        self.assertEqual(len(v2.doc["provenance"]["ai_calls"]), 1)

    # L + M — provenance carries provider / model / hash / usage / latency and never a secret
    def test_ai_provenance_without_secrets(self):
        prov = FakeAIProvider(intent="silence_cleanup")
        svc = self._svc(prov)
        ir = svc.plan([self.src], "youtube")
        p = str(Path(self.tmp) / "p.json")
        save_ir(ir, p)
        out = svc.render(ir, p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED")
        job_prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        c = job_prov["ai_calls"][0]
        self.assertEqual((c["provider"], c["model"], c["task_type"], c["ok"]), ("fake", "fake-model-1", "production_recommendation", True))
        self.assertEqual(len(c["response_hash"]), 64)
        self.assertEqual(c["usage"]["input_tokens"], 120)
        self.assertIn("latency_s", c)
        self.assertEqual(job_prov["ai_provider"]["provider"], "fake")
        self.assertTrue(job_prov["plan_hash"] and job_prov["ir_hash"])
        for text in (Path(p).read_text(), json.dumps(job_prov), json.dumps(out, default=str)):
            self.assertNotIn(prov.api_key, text)
            self.assertNotIn("SECRET", text)
        # validator: an observation claiming an AI source is rejected
        ir.doc["analysis"]["observations"][0]["source"] = "ai:fake"
        rep = validate_ir(ir, svc.caps.resolve(), registry=svc.registry, supports=lambda t: True)
        self.assertTrue(any("only tool measurements may be OBSERVED" in e for e in rep.errors))

    # O — NullProvider: no AI, byte-identical behaviour for the deterministic pipeline
    def test_null_provider_changes_nothing(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(ir.doc["provenance"]["ai_calls"], [])
        self.assertIsNone(ir.doc["provenance"]["ai_provider"])
        self.assertFalse([i for i in ir.doc["analysis"]["inferences"] if i["provenance"] == "AI_GENERATED"])


class ObservationAnalysisTests(unittest.TestCase):
    """Observation / Analysis architecture (ADR-019): AnalysisRequest → Analyzer → validated Observation → cache → evidence."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _analyzer(self, adapter=None, cache=True, **kw):
        svc = make_service(self.tmp, adapter=adapter)
        from video_agent.media import MediaAnalyzer
        return svc, MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp if cache else None, **kw)

    # 1-2 request / kind validation
    def test_analysis_request_and_kind_validation(self):
        from video_agent.media import AnalysisRequest, AnalysisError, ANALYSIS_KINDS
        from video_agent.media.analysis import CORE_KINDS
        self.assertEqual(CORE_KINDS, ("media_probe", "silence", "loudness"), "FULL runs the core kinds")
        self.assertEqual(sorted(ANALYSIS_KINDS), ["audio_format", "beats", "crop_rectangle", "duration", "edit_style", "face_attributes", "face_tracks", "frame_ranking", "highlight_signals", "integrity",
                                                  "loudness", "media_probe", "scene_detection", "screen_text", "shot_table", "silence", "slide_timeline", "speaker_turns", "speech_regions", "stream_layout", "sync", "timing",
                                                  "transcript", "transcript_hits", "video_format"],
                         "every kind maps to a production skill with a real tool (media-analysis-skill contract@1; ADR-103: edit_style; ADR-104: face_attributes, frame_ranking)")
        r = AnalysisRequest(inputs=[self.src], kinds=["silence"], strategy="FULL_ANALYSIS")
        self.assertEqual((r.strategy, r.kinds, r.cache_policy), ("FULL", ["media_probe", "silence"], "use"))
        self.assertEqual(AnalysisRequest(inputs=[self.src], strategy="CACHED_ONLY").cache_policy, "only")
        for bad in ({"kinds": ["speaker_detection"]}, {"strategy": "GUESS"}, {"cache_policy": "maybe"}, {"inputs": []}):
            with self.assertRaises(AnalysisError) as cm:
                AnalysisRequest(**{"inputs": [self.src], **bad})
            self.assertIn(cm.exception.kind, ("ANALYSIS_UNSUPPORTED", "ANALYSIS_INVALID_RESULT"))
        self.assertEqual(r.analysis_id[:4], "ana_")

    # 3 analyzer contract
    def test_analyzer_contract(self):
        from video_agent.media import Analyzer, MediaAnalyzer
        svc, an = self._analyzer()
        self.assertIsInstance(an, Analyzer)
        self.assertEqual((an.id, an.version, an.identity), ("media", "1.0", "media@1.0"))
        self.assertEqual(an.supported_kinds[:3], ("media_probe", "silence", "loudness"))
        self.assertEqual(len(an.supported_kinds), 25)   # + highlight_signals (ADR-138), beats (ADR-053), crop_rectangle (ADR-060), speaker_turns (ADR-086), face_tracks (ADR-090), slide_timeline (ADR-091), edit_style (ADR-103), face_attributes / frame_ranking (ADR-104), screen_text / shot_table / speech_regions / transcript_hits (roadmap step 33)
        with self.assertRaises(NotImplementedError):
            Analyzer().analyze(None)
        self.assertFalse(any(hasattr(Analyzer, m) for m in ("decide", "approve", "compile", "render", "complete")))

    # 4-10 observation validation
    def test_observation_validation(self):
        from video_agent.media import AnalysisRequest, validate_observation
        from video_agent.models import Observation
        req = AnalysisRequest(inputs=[self.src], kinds=["silence"])
        ok = Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={"silences": []}, analysis_id=req.analysis_id)
        self.assertEqual(validate_observation(ok, req, ["a1"], "silence"), [])
        cases = {
            "wrong asset": Observation(kind="silence", asset_id="zz", source="ffmpeg-skill/silence@0.8.4", data={}, analysis_id=req.analysis_id),
            "wrong kind": Observation(kind="loudness", asset_id="a1", source="ffmpeg-skill/loudness@0.8.4", data={}, analysis_id=req.analysis_id),
            "fake source": Observation(kind="silence", asset_id="a1", source="ai:fake", data={}, analysis_id=req.analysis_id),
            "no version": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence", data={}, analysis_id=req.analysis_id),
            "missing field": Observation(kind="", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={}, analysis_id=req.analysis_id),
            "other analysis": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={}, analysis_id="ana_other"),
            "ai provenance": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={}, analysis_id=req.analysis_id, provenance="AI_GENERATED"),
            "secret leak": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={"api_key": "sk-abc"}, analysis_id=req.analysis_id),
            "command leak": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={"note": "ffmpeg -i in.mp4 out.mp4"}, analysis_id=req.analysis_id),
            "argv leak": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data={"argv": ["x"]}, analysis_id=req.analysis_id),
            "malformed data": Observation(kind="silence", asset_id="a1", source="ffmpeg-skill/silence@0.8.4", data="not a dict", analysis_id=req.analysis_id),
        }
        for name, obs in cases.items():
            self.assertTrue(validate_observation(obs, req, ["a1"], "silence"), f"{name} must be rejected")
        self.assertEqual(validate_observation({"kind": "silence"}, req, ["a1"]), ["result is not an Observation"])

    # 11-13 strategies
    def test_full_targeted_cached_only(self):
        from video_agent.media import AnalysisRequest, AnalysisError
        svc, an = self._analyzer()
        full = an.run(AnalysisRequest(inputs=[self.src], strategy="FULL"))
        self.assertEqual(sorted(o.kind for o in full.observations), ["loudness", "media_probe", "silence"])
        self.assertEqual((full.strategy, an.measure_calls), ("FULL_ANALYSIS", 3))
        svc2, an2 = self._analyzer(cache=False)
        tgt = an2.run(AnalysisRequest(inputs=[self.src], strategy="TARGETED", kinds=["silence"]))
        self.assertEqual(sorted(o.kind for o in tgt.observations), ["media_probe", "silence"])
        self.assertEqual((tgt.strategy, an2.measure_calls), ("TARGETED_ANALYSIS", 2))
        # TARGETED kinds come from requirements, not from anyone else
        ir = make_service(self.tmp).plan([self.src], "youtube", user_requirements={"audio.normalize": False})
        self.assertEqual(sorted(ir.doc["analysis"]["analyses"][0]["request"]["kinds"]), ["media_probe", "silence"])
        # CACHED_ONLY: served from cache after FULL, no tool call; fails explicitly when nothing is cached
        _, an3 = self._analyzer()
        cached = an3.run(AnalysisRequest(inputs=[self.src], strategy="CACHED_ONLY"))
        self.assertEqual((an3.measure_calls, cached.strategy, len(cached.observations)), (0, "CACHED_ONLY", 3))
        self.assertTrue(all(r["cache_hit"] for r in cached.analyses[0]["rows"]))
        _, an4 = self._analyzer(cache=False)
        with self.assertRaises(AnalysisError) as cm:
            an4.run(AnalysisRequest(inputs=[self.src], strategy="CACHED_ONLY"))
        self.assertEqual(cm.exception.kind, "ANALYZER_UNAVAILABLE")
        self.assertEqual(an4.measure_calls, 0, "CACHED_ONLY never runs the analyzer")

    # 14-18, 22 cache
    def test_cache_hit_miss_invalidation_and_determinism(self):
        from video_agent.media import AnalysisRequest
        from video_agent.media.analysis import cache_key
        k = cache_key("fp1", "silence", "media@1.0", "ffmpeg-skill/silence@0.8.4", {"threshold_db": -40.0})
        self.assertEqual(k, cache_key("fp1", "silence", "media@1.0", "ffmpeg-skill/silence@0.8.4", {"threshold_db": -40.0}), "deterministic")
        self.assertNotEqual(k, cache_key("fp2", "silence", "media@1.0", "ffmpeg-skill/silence@0.8.4", {"threshold_db": -40.0}), "asset content")
        self.assertNotEqual(k, cache_key("fp1", "silence", "media@1.1", "ffmpeg-skill/silence@0.8.4", {"threshold_db": -40.0}), "analyzer version")
        self.assertNotEqual(k, cache_key("fp1", "silence", "media@1.0", "ffmpeg-skill/silence@0.8.5", {"threshold_db": -40.0}), "tool version")
        self.assertNotEqual(k, cache_key("fp1", "silence", "media@1.0", "ffmpeg-skill/silence@0.8.4", {"threshold_db": -30.0}), "parameters")
        svc, an = self._analyzer()
        r1 = an.run(AnalysisRequest(inputs=[self.src]))
        self.assertEqual((an.measure_calls, an.cache.hits, an.cache.misses), (3, 0, 3), "first run: miss + analyzer")
        _, an2 = self._analyzer()
        r2 = an2.run(AnalysisRequest(inputs=[self.src]))
        self.assertEqual((an2.measure_calls, an2.cache.hits), (0, 3), "second run: hit, analyzer not executed")
        self.assertEqual([o.id for o in r1.observations], [o.id for o in r2.observations], "cached observations keep their identity")
        self.assertNotEqual(r1.analyses[0]["analysis_id"], r2.analyses[0]["analysis_id"], "observation id and cache key are not the analysis id")
        self.assertEqual(r2.analyses[0]["rows"][0]["produced_by"]["analyzer"], "media@1.0")
        # parameter change -> miss
        _, an3 = self._analyzer()
        an3.run(AnalysisRequest(inputs=[self.src], params={"threshold_db": -30.0}))
        self.assertEqual(an3.measure_calls, 1, "only the silence measurement (threshold parameter) re-ran")
        # analyzer version change -> miss
        _, an4 = self._analyzer()
        an4.version = "9.9"
        an4.run(AnalysisRequest(inputs=[self.src]))
        self.assertEqual(an4.measure_calls, 3)
        # asset content change -> miss (fingerprint = sha256, or size:mtime with --no-hash)
        Path(self.src).write_bytes(b"\x01" * 65)
        _, an5 = self._analyzer()
        an5.run(AnalysisRequest(inputs=[self.src]))
        self.assertEqual(an5.measure_calls, 3)
        _, an6 = self._analyzer()
        an6.run(AnalysisRequest(inputs=[self.src], hash_sources=False))
        self.assertEqual(an6.measure_calls, 3, "no-hash fingerprint is a different key than the sha256 one")
        # bypass policy neither reads nor writes
        _, an7 = self._analyzer()
        an7.run(AnalysisRequest(inputs=[self.src], cache_policy="bypass"))
        self.assertEqual((an7.measure_calls, an7.cache.hits), (3, 0))
        # corrupt cache record -> ANALYSIS_CACHE_INVALID is recorded and the analyzer re-measures
        _, an8 = self._analyzer()
        an8.run(AnalysisRequest(inputs=[self.src]))
        for f in (Path(self.tmp) / "cache" / "observations").glob("*.json"):
            f.write_text("{broken")
        _, an9 = self._analyzer()
        r9 = an9.run(AnalysisRequest(inputs=[self.src]))
        self.assertEqual(an9.measure_calls, 3)
        self.assertTrue(all("ANALYSIS_CACHE_INVALID" in r.get("warning", "") for r in r9.analyses[0]["rows"]))

    # 19 budget
    def test_analysis_budget_is_enforced_and_separate_from_ai_budget(self):
        from video_agent.media import AnalysisRequest, AnalysisBudget, AnalysisError
        _, an = self._analyzer(cache=False)
        r = an.run(AnalysisRequest(inputs=[self.src], budget=AnalysisBudget(max_analysis_calls=1)))
        self.assertEqual(an.measure_calls, 1, "the second measurement is not made")
        rows = {x["kind"]: x for x in r.analyses[0]["rows"]}
        self.assertEqual(rows["silence"]["status"], "FAILED")
        self.assertEqual(rows["silence"]["error"]["kind"], "ANALYSIS_BUDGET_EXCEEDED")
        self.assertEqual([o.kind for o in r.observations], ["media_probe"], "no fabricated observation")
        self.assertEqual(r.analyses[0]["status"], "FAILED")
        self.assertTrue(any("ANALYSIS_BUDGET_EXCEEDED" in w for w in r.warnings))
        _, an2 = self._analyzer(cache=False)
        with self.assertRaises(AnalysisError) as cm:   # no time budget left: nothing runs; the probe cannot be skipped, so the failure is explicit
            an2.run(AnalysisRequest(inputs=[self.src], budget=AnalysisBudget(max_total_seconds=0.0)))
        self.assertEqual((cm.exception.kind, an2.measure_calls), ("ANALYSIS_BUDGET_EXCEEDED", 0))
        # unsupported budget keys are refused, not silently ignored
        from video_agent.policy.rules import Rule, resolve_rules
        rules = resolve_rules([Rule(id="t", kind="POLICY", scope="test", key="analysis.budget.max_bytes_scanned", value=10)])
        with self.assertRaises(AnalysisError) as cm:
            AnalysisBudget.from_rules(rules)
        self.assertEqual(cm.exception.kind, "ANALYSIS_UNSUPPORTED")
        rules = resolve_rules([Rule(id="t", kind="POLICY", scope="test", key="analysis.budget.max_processing_time", value=600)])
        self.assertEqual(AnalysisBudget.from_rules(rules).max_total_seconds, 600.0, "legacy key is now enforced as wall-clock seconds")
        # AI call budget is a different mechanism: an exhausted analysis budget does not touch ai_calls, and vice versa
        prov = FakeAIProvider(intent="silence_cleanup")
        svc = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=prov)
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(len(ir.doc["provenance"]["ai_calls"]), 1)
        self.assertEqual(ir.doc["analysis"]["budget"]["calls"], 3)
        self.assertNotIn("ai", json.dumps(ir.doc["analysis"]["budget"]))

    # 20-21 unsupported / analyzer failure
    def test_unsupported_and_analyzer_failure(self):
        from video_agent.media import AnalysisRequest, AnalysisError
        with self.assertRaises(AnalysisError) as cm:
            AnalysisRequest(inputs=[self.src], kinds=["speaker_detection"])
        self.assertEqual(cm.exception.kind, "ANALYSIS_UNSUPPORTED")
        # a kind whose Skill is not installed here is refused per measurement, not by fabricating an observation
        _, an0 = self._analyzer(cache=False)
        r0 = an0.run(AnalysisRequest(inputs=[self.src], kinds=["scene_detection"]))
        row0 = next(x for x in r0.analyses[0]["rows"] if x["kind"] == "scene_detection")
        self.assertEqual((row0["status"], row0["error"]["kind"]), ("FAILED", "ANALYZER_UNAVAILABLE"))
        self.assertEqual([o.kind for o in r0.observations], ["media_probe"])
        _, an = self._analyzer(adapter=FakeAdapter(fail_tools={"ffmpeg-skill/loudness": 9}), cache=False)
        r = an.run(AnalysisRequest(inputs=[self.src]))
        rows = {x["kind"]: x for x in r.analyses[0]["rows"]}
        self.assertEqual(rows["loudness"]["status"], "FAILED")
        self.assertEqual(rows["loudness"]["error"]["kind"], "ANALYZER_UNAVAILABLE")
        self.assertEqual(sorted(o.kind for o in r.observations), ["media_probe", "silence"], "partial results are not stored as loudness observations")
        self.assertNotIn("INCIDENT", json.dumps(r.to_dict()).upper().replace("INCIDENTS", ""))
        # the plan still works deterministically on the remaining evidence
        svc = make_service(self.tmp, adapter=FakeAdapter(fail_tools={"ffmpeg-skill/loudness": 9}))
        ir = svc.plan([self.src], "youtube")
        self.assertTrue(any("loudness analysis failed" in w for w in ir.doc["analysis"]["warnings"]))
        self.assertTrue([st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup"])
        # a probe failure cannot be worked around: explicit analysis error, no asset
        _, an2 = self._analyzer(adapter=FakeAdapter(fail_tools={"ffmpeg-skill/probe": 9}), cache=False)
        with self.assertRaises(AnalysisError):
            an2.run(AnalysisRequest(inputs=[self.src]))

    # analysis provenance
    def test_analysis_provenance_is_tracked_and_separate_from_ai_calls(self):
        prov = FakeAIProvider(intent="silence_cleanup")
        svc = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=prov)
        ir = svc.plan([self.src], "youtube")
        an = ir.doc["analysis"]["analyses"][0]
        for k in ("analysis_id", "request", "analyzer", "started_at", "completed_at", "status", "rows", "budget", "cache"):
            self.assertIn(k, an)
        for o in ir.doc["analysis"]["observations"]:
            self.assertEqual((o["analysis_id"], o["analyzer"], o["provenance"]), (an["analysis_id"], "media@1.0", "OBSERVED"))
            self.assertTrue(o["cache_key"])
            self.assertTrue(o["source"].endswith("@0.8.4-fake"))
        self.assertNotIn("ai", json.dumps(an))
        self.assertNotIn("analysis_id", json.dumps(ir.doc["provenance"]["ai_calls"]))
        self.assertTrue(svc.validate(ir).ok)
        # revision reuses recorded observations and analyses; the analyzer is not re-run
        p = str(Path(self.tmp) / "r.json")
        save_ir(ir, p)
        n = len(svc.adapter([]).adapters[0].calls)
        svc.reject(load_ir(p), p, ["all"], reason="t")
        svc.revise(load_ir(p), p)
        self.assertEqual(len(svc.adapter([]).adapters[0].calls), n)
        v2 = load_ir(p)
        self.assertEqual(v2.doc["analysis"]["analyses"][0]["analysis_id"], an["analysis_id"])

    # 23-24 AI evidence boundary
    def test_ai_evidence_only_real_scrubbed_observations(self):
        from video_agent.agent.ai_reasoning import build_request, to_inferences
        from video_agent.media.analysis import safe_observation_summary
        from video_agent.models import Observation
        from video_agent.providers import AIResponse
        svc = make_service(self.tmp)
        analysis = svc.analyze([self.src], "youtube")[2]
        real_ids = {o.id for o in analysis.observations}
        # a non-tool observation smuggled into the analysis is not offered as evidence
        analysis.observations.append(Observation(kind="media_probe", asset_id=analysis.assets[0].id, source="ai:fake", data={"duration": 999}))
        analysis.observations.append(Observation(kind="loudness", asset_id=analysis.assets[0].id, source="ffmpeg-skill/loudness@0.8.4-fake", data={"lufs": -5}, provenance="AI_GENERATED"))
        analysis.observations[0].data["api_key"] = "sk-LEAK"
        analysis.observations[0].data["note"] = "ffmpeg -i x y"
        req = build_request(analysis, ["silence_cleanup"])
        ids = {o["id"] for o in req.inputs["observations"]}
        self.assertEqual(ids, real_ids)
        self.assertNotIn("sk-LEAK", json.dumps(req.inputs))
        self.assertNotIn("api_key", json.dumps(req.inputs))
        self.assertNotIn("ffmpeg -i", json.dumps(req.inputs))
        self.assertIsNone(safe_observation_summary({"id": "x", "kind": "media_probe", "source": "ai:fake", "data": {}}))
        # the AI cannot reference the smuggled ids either, and cannot create observations
        n = len(analysis.observations)
        resp = AIResponse(task_type="production_recommendation", provider="fake", model="m", confidence=0.9,
                          result={"observations": [{"kind": "media_probe", "data": {"duration": 1}}],
                                  "recommendations": [{"intent": "silence_cleanup", "asset_id": analysis.assets[0].id, "statement": "x", "confidence": 0.9, "evidence": [analysis.observations[-1].id]}]})
        infs, warns = to_inferences(resp, analysis, ["silence_cleanup"])
        self.assertEqual(infs, [])
        self.assertEqual(len(analysis.observations), n)

    # security: the analysis layer stays on the deterministic tool boundary
    def test_analysis_layer_has_no_path_to_execution_or_ai(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        forbidden_imports = ("execution", "jobs", "providers", "agent", "subprocess", "shlex", "ffmpeg_skill")
        forbidden_calls = ("subprocess", "os.system", "os.popen", "exec(", "eval(", "compile_ir", "Executor(", "ToolRouter(", "__import__", ".complete(", ".run(op")
        for rel in ("media/analysis.py", "media/analyzer.py"):
            for l in (root / rel).read_text(encoding="utf-8").splitlines():
                code = l.split("#", 1)[0]
                if code.startswith(("import ", "from ")):
                    for f in forbidden_imports:
                        self.assertNotIn(f, code, f"{rel} must not import {f}: {l}")
                for f in forbidden_calls:
                    self.assertNotIn(f, code, f"{rel} must not call {f}: {l}")
        # the only execution surface is ToolAdapter.measure (registry-selected tool ids)
        text = (root / "media/analyzer.py").read_text(encoding="utf-8")
        self.assertIn("self.adapter.measure(tool, args)", text)


class TemporalEventSessionTests(unittest.TestCase):
    """Temporal / Event / Session architecture (ADR-020): time as a first-class domain model, distinct from observations,
    inferences and decisions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _analysis(self, svc=None):
        svc = svc or make_service(self.tmp)
        return svc, svc.analyze([self.src], "youtube")[2]

    # 1-3 TimePoint / TemporalRange
    def test_time_point_and_range_validation(self):
        from video_agent.models import TimePoint, TimeRange, TemporalRange
        self.assertEqual(TimePoint(1.5).seconds, 1.5)
        self.assertEqual(TimePoint(-1e-9).seconds, 0.0, "float noise below zero is clamped, real negatives are rejected")
        for bad in (-1, "x", float("nan")):
            with self.assertRaises(ValueError):
                TimePoint(bad)
        r = TimeRange(1.0, 2.5)
        self.assertEqual((r.is_point, r.duration, r.stop), (False, 1.5, 2.5))
        pt = TimeRange(3.0)
        self.assertEqual((pt.is_point, pt.stop, pt.to_dict()), (True, 3.0, {"start": 3.0, "end": None}))
        with self.assertRaises(ValueError):
            TimeRange(2.0, 1.0)
        with self.assertRaises(ValueError):
            TimeRange(-0.5, 1.0)
        self.assertIs(TemporalRange, TimeRange)
        self.assertEqual(TimeRange(1.0, 1.0 - 1e-9).end, 1.0, "sub-epsilon inversion is float noise, normalised")
        self.assertTrue(TimeRange(0, 5).within(5.0000001) and not TimeRange(0, 5.1).within(5.0) and TimeRange(0, 99).within(None))
        # a scope end covering an asset's whole duration is built via round(dur, 3) (planner.py), which can round
        # *up* past the raw, unrounded probe duration by as much as 5e-4 s — real footage with a 4th-decimal digit
        # >= 5 (e.g. 8.485986 s) used to fail here with TIME_EPS's 1e-6, wrongly rejecting the asset's own exact
        # length as "exceeding" it. DURATION_EPS (0.01 s, matching project/validator.py's own tolerance for the
        # same class of check) absorbs the rounding while still catching a genuine, meaningful overrun.
        self.assertTrue(TimeRange(0, round(8.485986, 3)).within(8.485986))
        self.assertFalse(TimeRange(0, 8.6).within(8.485986), "a real 0.1s+ overrun is still rejected")

    # 15-17 relations, 14 ordering
    def test_relations_and_ordering(self):
        from video_agent.models import Event, TimeRange
        from video_agent.temporal import adjacent, contains, overlaps, precedes, sort_events
        a, b, c, d = TimeRange(0, 5), TimeRange(4, 8), TimeRange(5, 8), TimeRange(1, 2)
        self.assertTrue(a.overlaps(b) and b.overlaps(a) and not a.overlaps(c) and a.contains(d) and not d.contains(a) and a.precedes(c) and not a.precedes(b) and a.adjacent(c))
        self.assertTrue(TimeRange(2.0).overlaps(a) and a.overlaps(TimeRange(2.0)) and not TimeRange(6.0).overlaps(a))
        mk = lambda t, s, e, i: Event(type=t, timeline_id="asset:a", range=TimeRange(s, e).to_dict(), source="ffmpeg-skill/silence@0.8.4", kind="OBSERVED", id=i)  # noqa: E731
        e1, e2, e3, e4 = mk("AUDIO_SILENCE", 0, 5, "evt_b"), mk("AUDIO_ACTIVE", 4, 8, "evt_a"), mk("AUDIO_SILENCE", 0, 5, "evt_a"), mk("AUDIO_ACTIVE", 0, 5, "evt_z")
        self.assertTrue(overlaps(e1, e2) and contains(e1, mk("AUDIO_ACTIVE", 1, 2, "evt_x")) and precedes(e1, mk("AUDIO_ACTIVE", 5, 6, "evt_y")) and adjacent(e1, mk("AUDIO_ACTIVE", 5, 6, "evt_y")))
        order = [e.id + "/" + e.type for e in sort_events([e2, e4, e1, e3])]
        self.assertEqual(order, ["evt_z/AUDIO_ACTIVE", "evt_a/AUDIO_SILENCE", "evt_b/AUDIO_SILENCE", "evt_a/AUDIO_ACTIVE"], "start, end, type, id — stable across runs")
        self.assertEqual(order, [e.id + "/" + e.type for e in sort_events([e1, e2, e3, e4])])

    # 4-6 event schema / types / subtypes; 7-12 validation
    def test_event_schema_types_and_validation(self):
        from video_agent.models import Event, TimeRange
        from video_agent.temporal import EVENT_CODES, EVENT_TYPES, IMPLEMENTED_CODES, classify, validate_event
        self.assertEqual(sorted(EVENT_TYPES), ["AudioEvent", "CameraEvent", "CaptionEvent", "IncidentEvent", "SceneEvent", "SlideEvent", "SpeakerEvent", "SpeechEvent", "UserDecisionEvent"])
        self.assertEqual(IMPLEMENTED_CODES, ("AUDIO_SILENCE", "AUDIO_ACTIVE", "LOUDNESS_MEASURE", "SPEECH", "SPEAKER", "SLIDE", "USER_DECISION"),
                         "only codes with a real generator (SPEAKER: diarization-skill's turns, ADR-086; SLIDE: slide-sync's timeline, ADR-091)")
        for code, (et, st) in EVENT_CODES.items():
            self.assertIn(st, EVENT_TYPES[et])
        assets = {"a": 16.0, "nodur": None}
        ok = classify(Event(type="AUDIO_SILENCE", timeline_id="asset:a", range=TimeRange(0, 3).to_dict(), source="ffmpeg-skill/silence@0.8.4", kind="OBSERVED", evidence=["obs_1"], id="evt_1"))
        self.assertEqual((ok.event_type, ok.subtype, ok.asset_id, ok.provenance), ("AudioEvent", "silence", "a", "OBSERVED"))
        self.assertEqual(validate_event(ok, assets, ["obs_1"]), [])
        base = dict(type="AUDIO_SILENCE", timeline_id="asset:a", range=TimeRange(0, 3).to_dict(), source="ffmpeg-skill/silence@0.8.4", kind="OBSERVED", evidence=["obs_1"], id="evt_1")
        cases = {
            "unknown type": {**base, "type": "TELEPATHY"},
            "wrong subtype": {**base, "subtype": "freeze"},
            "wrong domain": {**base, "event_type": "SlideEvent"},
            "unknown asset": {**base, "timeline_id": "asset:zz"},
            "beyond duration": {**base, "range": TimeRange(10, 17).to_dict()},
            "bad id": {**base, "id": "obs_1"},
            "missing evidence": {**base, "evidence": []},
            "unknown evidence": {**base, "evidence": ["obs_nope"]},
            "ai source as observed": {**base, "source": "ai:fake"},
            "ai provenance as observed kind": {**base, "provenance": "AI_GENERATED"},
            "inferred provenance as observed kind": {**base, "provenance": "INFERRED"},
            "bad provenance": {**base, "provenance": "GUESSED"},
            "bad kind": {**base, "kind": "MAYBE"},
            "confidence out of range": {**base, "confidence": 1.5},
            "credential leak": {**base, "metadata": {"api_key": "sk-abc"}},
            "command leak": {**base, "metadata": {"note": "ffmpeg -i in out"}},
            "argv leak": {**base, "metadata": {"argv": ["ffmpeg"]}},
            "command as source": {**base, "source": "sh -c rm@1"},
        }
        for name, raw in cases.items():
            self.assertTrue(validate_event(classify(Event(**raw)), assets, ["obs_1"]), f"{name} must be rejected")
        with self.assertRaises(ValueError):
            Event(**{**base, "range": {"start": 5, "end": 2}}).temporal_range()
        nodur = classify(Event(**{**base, "timeline_id": "asset:nodur", "range": TimeRange(0, 9999).to_dict()}))
        self.assertEqual(validate_event(nodur, assets, ["obs_1"]), [], "unknown duration: bounds are not checked and never guessed")
        ai = classify(Event(type="SPEAKER", timeline_id="asset:a", range=TimeRange(1, 2).to_dict(), source="fake/model", kind="INFERRED", provenance="AI_GENERATED", evidence=["inf_1"], confidence=0.7, id="evt_ai"))
        self.assertEqual(validate_event(ai, assets, ["inf_1"]), [], "an AI-generated event is representable, as INFERRED kind, never OBSERVED")

    # 13, 24-27 transformation, identity, idempotency, rejection
    def test_observation_to_event_transformation(self):
        from video_agent.models import Observation
        from video_agent.temporal import Timeline, events_from_observation
        svc, analysis = self._analysis()
        asset = analysis.assets[0]
        sil = next(o for o in analysis.observations if o.kind == "silence")
        loud = next(o for o in analysis.observations if o.kind == "loudness")
        probe = next(o for o in analysis.observations if o.kind == "media_probe")
        ev1 = events_from_observation(sil, asset)
        ev2 = events_from_observation(sil, asset)
        self.assertEqual([e.id for e in ev1], [e.id for e in ev2], "same observation → same event identity")
        self.assertEqual({e.type for e in ev1}, {"AUDIO_SILENCE", "AUDIO_ACTIVE"})
        self.assertTrue(all(e.evidence == [sil.id] and e.provenance == "OBSERVED" and e.kind == "OBSERVED" and e.asset_id == asset.id and e.generator.startswith("observation_to_event@") for e in ev1))
        self.assertEqual(events_from_observation(probe, asset), [], "media_probe is container information, not an event")
        le = events_from_observation(loud, asset)
        self.assertEqual([(e.type, e.range["start"], e.range["end"]) for e in le], [("LOUDNESS_MEASURE", 0.0, asset.technical["duration"])])
        # idempotent on the timeline
        tl = Timeline(); tl.add_timeline(asset.id)
        for e in ev1 + ev2:
            tl.add(e)
        self.assertEqual(len(tl.events), len(ev1))
        # identity differs when the observation (evidence) or range differs, and never collides with other id spaces
        other = Observation(kind="silence", asset_id=asset.id, source=sil.source, data=sil.data)
        self.assertNotEqual([e.id for e in events_from_observation(other, asset)], [e.id for e in ev1])
        self.assertTrue(all(e.id.startswith("evt_") and e.id != sil.id and e.id != sil.cache_key and e.id != sil.analysis_id for e in ev1))
        # rejections: fake / AI observations, wrong asset
        for bad in (Observation(kind="silence", asset_id=asset.id, source="ai:fake", data=sil.data),
                    Observation(kind="silence", asset_id=asset.id, source=sil.source, data=sil.data, provenance="AI_GENERATED"),
                    Observation(kind="silence", asset_id="other", source=sil.source, data=sil.data)):
            with self.assertRaises(ValueError):
                events_from_observation(bad, asset)
        # the analyzer's timeline is exactly the transformation output (nothing else generated)
        expected = {e.id for o in (sil, loud) for e in events_from_observation(o, asset)}
        self.assertEqual({e.id for e in analysis.timeline.events}, expected)

    # 18-23 session
    def test_session_model_and_validation(self):
        from video_agent.models import Event, TimeRange
        from video_agent.temporal import Session, Timeline, session_for_asset, validate_session
        svc, analysis = self._analysis()
        asset = analysis.assets[0]
        events = {e.id: e for e in analysis.timeline.events}
        ses = session_for_asset("proj_x", asset, analysis.timeline.events)
        self.assertEqual((ses.project_id, ses.range, sorted(ses.asset_ids)), ("proj_x", {"start": 0.0, "end": asset.technical["duration"]}, [asset.id]))
        self.assertEqual(sorted(ses.event_ids), sorted(events))
        self.assertEqual(validate_session(ses, "proj_x", {asset.id: asset.technical["duration"]}, events), [])
        self.assertEqual(ses.id, session_for_asset("proj_x", asset, analysis.timeline.events).id, "deterministic session identity")
        self.assertNotEqual(ses.id, session_for_asset("proj_y", asset, analysis.timeline.events).id)
        durations = {asset.id: asset.technical["duration"]}
        bad = [
            ("wrong project", Session.from_dict({**ses.to_dict(), "project_id": "proj_other"}), "proj_x"),
            ("point range", Session.from_dict({**ses.to_dict(), "range": {"start": 3.0, "end": 3.0}}), "proj_x"),
            ("beyond asset", Session.from_dict({**ses.to_dict(), "range": {"start": 0.0, "end": 999.0}}), "proj_x"),
            ("unknown asset", Session.from_dict({**ses.to_dict(), "asset_ids": ["zz"]}), "proj_x"),
            ("unknown event", Session.from_dict({**ses.to_dict(), "event_ids": ["evt_nope"]}), "proj_x"),
            ("no assets", Session.from_dict({**ses.to_dict(), "asset_ids": []}), "proj_x"),
            ("bad provenance", Session.from_dict({**ses.to_dict(), "provenance": "AI_GENERATED"}), "proj_x"),
        ]
        for name, x, pid in bad:
            self.assertTrue(validate_session(x, pid, durations, events), f"{name} must be rejected")
        # child event outside the session range is an error, never clipped
        narrow = Session.new("proj_x", "n", TimeRange(0.0, 1.0), [asset.id], analysis.timeline.events)
        errs = validate_session(narrow, "proj_x", durations, events)
        self.assertTrue(any("outside the session range" in e for e in errs))
        self.assertEqual(narrow.range, {"start": 0.0, "end": 1.0})
        # an asset with no duration yields no default session (nothing guessed)
        from video_agent.models import Asset
        self.assertIsNone(session_for_asset("proj_x", Asset(path="/x.mp4"), []))
        # deterministic serialisation: same content → same JSON regardless of insertion order
        tl1, tl2 = Timeline(), Timeline()
        tl1.add_timeline(asset.id); tl2.add_timeline(asset.id)
        for e in analysis.timeline.events:
            tl1.add(e)
        for e in reversed(analysis.timeline.events):
            tl2.add(e)
        tl1.add_session(ses); tl2.add_session(ses); tl2.add_session(ses)
        self.assertEqual(json.dumps(tl1.to_dict(), sort_keys=True), json.dumps(tl2.to_dict(), sort_keys=True))
        self.assertEqual(len(tl2.sessions), 1)

    # project integration: IR carries events + sessions, validator checks them, revision keeps identity, plan hash untouched
    def test_project_ir_events_sessions_validation_and_revision(self):
        svc = make_service(self.tmp)
        ir = svc.plan([self.src], "youtube")
        tlc = ir.doc["timeline"]
        self.assertEqual(len(tlc["sessions"]), 1)
        self.assertEqual(tlc["sessions"][0]["project_id"], ir.doc["project"]["id"])
        self.assertTrue(all(e["event_type"] and e["subtype"] and e["provenance"] == "OBSERVED" and e["asset_id"] for e in tlc["events"]))
        self.assertTrue(svc.validate(ir).ok)
        h = ir.plan_hash()
        ir.doc["timeline"]["events"][0]["provenance"] = "AI_GENERATED"
        rep = svc.validate(ir)
        self.assertTrue(any("never OBSERVED" in e for e in rep.errors), rep.errors)
        self.assertEqual(ir.plan_hash(), h, "the temporal layer is not plan content")
        ir.doc["timeline"]["events"][0]["provenance"] = "OBSERVED"
        ir.doc["timeline"]["events"][0]["range"] = {"start": 0.0, "end": 9999.0}
        self.assertTrue(any("exceeds asset duration" in e for e in svc.validate(ir).errors))
        # revision: user decision events are classified, sessions keep their id, observed events are not regenerated twice
        ir = svc.plan([self.src], "youtube")
        p = str(Path(self.tmp) / "t.json")
        save_ir(ir, p)
        d = next(x for x in ir.doc["decisions"] if x["subject"] == "silence.leading")["id"]
        svc.reject(load_ir(p), p, [d], reason="r")
        svc.revise(load_ir(p), p)
        v2 = load_ir(p)
        ud = [e for e in v2.doc["timeline"]["events"] if e["type"] == "USER_DECISION"]
        self.assertEqual((ud[0]["event_type"], ud[0]["subtype"], ud[0]["provenance"], ud[0]["kind"]), ("UserDecisionEvent", "rejected", "USER", "USER"))
        self.assertEqual(v2.doc["timeline"]["sessions"][0]["id"], ir.doc["timeline"]["sessions"][0]["id"])
        obs_events = [e["id"] for e in v2.doc["timeline"]["events"] if e["kind"] == "OBSERVED"]
        self.assertEqual(sorted(obs_events), sorted(e["id"] for e in ir.doc["timeline"]["events"] if e["kind"] == "OBSERVED"))
        self.assertEqual(len(obs_events), len(set(obs_events)))
        self.assertTrue(svc.validate(v2).ok, svc.validate(v2).errors)

    # AI boundary: events reach the provider through the safe boundary; AI cannot create observed events
    def test_ai_evidence_events_are_validated_existing_only(self):
        from video_agent.agent.ai_reasoning import build_request, to_inferences
        from video_agent.models import Event, TimeRange
        from video_agent.providers import AIResponse
        from video_agent.temporal import classify
        svc, analysis = self._analysis()
        real = {e.id for e in analysis.timeline.events}
        aid = analysis.assets[0].id
        smuggled = classify(Event(type="SPEAKER", timeline_id=f"asset:{aid}", range=TimeRange(1, 2).to_dict(), source="fake/model", kind="INFERRED", provenance="AI_GENERATED", id="evt_ai"))
        analysis.timeline.add(smuggled)
        analysis.timeline.events[0].metadata["cmd"] = "ffmpeg -y"
        req = build_request(analysis, ["silence_cleanup"])
        ids = {e["id"] for e in req.inputs["events"]}
        self.assertEqual(ids, real, "AI_GENERATED events are not offered back as evidence")
        self.assertTrue(all(e["provenance"] and e["evidence"] for e in req.inputs["events"]))
        self.assertNotIn("ffmpeg -y", json.dumps(req.inputs))
        resp = AIResponse(task_type="production_recommendation", provider="fake", model="m", confidence=0.9,
                          result={"events": [{"type": "AUDIO_SILENCE", "kind": "OBSERVED"}],
                                  "recommendations": [{"intent": "silence_cleanup", "asset_id": aid, "statement": "x", "confidence": 0.9, "evidence": ["evt_ai"]}]})
        infs, _ = to_inferences(resp, analysis, ["silence_cleanup"])
        self.assertEqual(infs, [], "an AI-generated event id is not evidence")
        self.assertEqual({e.id for e in analysis.timeline.events}, real | {"evt_ai"}, "the response created no event")
        # the full pipeline with the fake provider still validates
        prov = FakeAIProvider(intent="silence_cleanup")
        svc2 = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=prov)
        ir = svc2.plan([self.src], "youtube")
        self.assertTrue(svc2.validate(ir).ok)
        self.assertTrue(all(e["kind"] == "OBSERVED" for e in ir.doc["timeline"]["events"]), "AI recommendations became inferences, never events")

    # security: the temporal layer has no path to execution or AI
    def test_temporal_layer_has_no_path_to_execution_or_ai(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        forbidden_imports = ("execution", "jobs", "providers", "agent", "subprocess", "shlex", "tools", "ffmpeg")
        forbidden_calls = ("subprocess", "os.system", "os.popen", "exec(", "eval(", "compile_ir", "Executor(", "ToolRouter(", "__import__", ".complete(", ".measure(", ".run(")
        for rel in ("temporal/events.py", "temporal/session.py", "temporal/timeline.py"):
            for l in (root / rel).read_text(encoding="utf-8").splitlines():
                code = l.split("#", 1)[0]
                if code.startswith(("import ", "from ")) or "    from " in code:
                    for f in forbidden_imports:
                        self.assertNotIn(f, code, f"{rel} must not import {f}: {l}")
                for f in forbidden_calls:
                    self.assertNotIn(f, code, f"{rel} must not call {f}: {l}")


class ProductionPlanTests(unittest.TestCase):
    """Production Planning (ADR-021): Decision / Event → ProductionPlan → Project IR, deterministic and boundary-preserving."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _ir(self, svc=None, profile="youtube", **kw):
        svc = svc or make_service(self.tmp)
        return svc, svc.plan([self.src], profile, **kw)

    # 1-2 schema, 6 deterministic ids, 23 plan hash
    def test_plan_and_step_schema_and_determinism(self):
        from video_agent.agent.production_plan import PLAN_STATUSES, STEP_STATUSES, ProductionPlan, ProductionStep
        svc, ir = self._ir()
        pl = ir.doc["plan"]
        for k in ("id", "project_id", "version", "status", "objective", "inputs", "steps", "outputs", "decisions", "events", "constraints", "provenance", "summary", "created_at"):
            self.assertIn(k, pl)
        self.assertTrue(pl["id"].startswith("plan_") and pl["project_id"] == ir.doc["project"]["id"] and pl["status"] in PLAN_STATUSES)
        self.assertEqual(pl["provenance"]["generator"], "production_planner@1.0")
        for st in pl["steps"]:
            for k in ("id", "order", "skill", "tool", "inputs", "params", "outputs", "depends_on", "evidence", "decision_ids", "decision_id", "temporal_scope", "status"):
                self.assertIn(k, st)
            self.assertIn(st["status"], STEP_STATUSES)
        self.assertEqual([st["skill"] for st in pl["steps"]], ["silence_cleanup", "loudness_normalization", "delivery_export", "delivery_check"])
        self.assertEqual([st["depends_on"] for st in pl["steps"]], [[], [pl["steps"][0]["id"]], [pl["steps"][1]["id"]], [pl["steps"][2]["id"]]])
        # same inputs → same step ids and same plan identity (project id is part of it; asset ids are per analysis)
        _, ir2 = self._ir(make_service(self.tmp))
        self.assertEqual([st["id"].split("_asset")[0] for st in ir2.doc["plan"]["steps"]], [st["id"].split("_asset")[0] for st in pl["steps"]])
        self.assertEqual(ProductionPlan.make_id("p", 1, pl["steps"], pl["constraints"]), ProductionPlan.make_id("p", 1, pl["steps"], pl["constraints"]))
        self.assertNotEqual(ProductionPlan.make_id("p", 1, pl["steps"], pl["constraints"]), ProductionPlan.make_id("p", 2, pl["steps"], pl["constraints"]))
        self.assertFalse(pl["id"].startswith(("job_", "op_", "evt_", "obs_", "ana_")))
        # plan hash: unchanged meaning (assets / video / audio / delivery / qa); the plan section is not part of it
        h = ir.plan_hash()
        ir.doc["plan"]["objective"] = "changed"
        self.assertEqual(ir.plan_hash(), h)
        self.assertIsInstance(ProductionStep(id="step_x", order=1, skill="silence_cleanup", tool=None), ProductionStep)

    # 3-5, 7-9, 12-15, 27-29 validation
    def test_plan_validation(self):
        from video_agent.agent.production_plan import topological_order, validate_plan
        svc, ir = self._ir()
        d = ir.doc
        self.assertEqual(validate_plan(d, registry=svc.registry), [])
        import copy
        def bad(mutate):
            doc = copy.deepcopy(d)
            mutate(doc)
            return validate_plan(doc, registry=svc.registry)
        self.assertTrue(any("not unique" in e for e in bad(lambda x: x["plan"]["steps"].append(dict(x["plan"]["steps"][0])))))
        self.assertTrue(any("unknown step" in e for e in bad(lambda x: x["plan"]["steps"][1].__setitem__("depends_on", ["step_nope"]))))
        def cycle(x):
            x["plan"]["steps"][0]["depends_on"] = [x["plan"]["steps"][1]["id"]]
        self.assertTrue(any("cycle" in e for e in bad(cycle)))
        self.assertTrue(any("deterministic dependency order" in e for e in bad(lambda x: x["plan"]["steps"].reverse())))
        self.assertTrue(any("unknown decision" in e for e in bad(lambda x: x["plan"]["steps"][0].__setitem__("decision_ids", ["dec_nope"]))))
        self.assertTrue(any("evidence" in e and "not found" in e for e in bad(lambda x: x["plan"]["steps"][0]["evidence"].append("evt_nope"))))
        self.assertTrue(any("neither an asset nor an earlier output" in e for e in bad(lambda x: x["plan"]["steps"][0].__setitem__("inputs", ["ghost"]))))
        self.assertTrue(any("does not belong to skill" in e for e in bad(lambda x: x["plan"]["steps"][0].__setitem__("tool", "ffmpeg-skill/export"))))
        self.assertTrue(any("not a domain parameter" in e for e in bad(lambda x: x["plan"]["steps"][0]["params"].__setitem__("argv", ["ffmpeg"]))))
        self.assertTrue(any("not a domain parameter" in e for e in bad(lambda x: x["plan"]["steps"][0]["params"].__setitem__("command", "rm -rf /"))))
        self.assertTrue(any("leak" in e for e in bad(lambda x: x["plan"]["steps"][0]["params"].__setitem__("keep", "sk-SECRET"))))
        self.assertTrue(any("exceeds asset duration" in e for e in bad(lambda x: x["plan"]["steps"][0].__setitem__("temporal_scope", {"start": 0, "end": 999}))))
        self.assertTrue(any("invalid temporal scope" in e for e in bad(lambda x: x["plan"]["steps"][0].__setitem__("temporal_scope", {"start": 5, "end": 1}))))
        self.assertTrue(any("does not match the review state" in e for e in bad(lambda x: x["plan"].__setitem__("status", "APPROVED" if x["plan"]["status"] != "APPROVED" else "REVIEW"))))
        self.assertTrue(any("another project" in e for e in bad(lambda x: x["plan"].__setitem__("project_id", "proj_other"))))
        self.assertTrue(any("misses format" in e for e in bad(lambda x: x["plan"]["outputs"][0].pop("format"))))
        # the IR validator applies the same checks (plus skill / tool / capability / adapter checks from PR #5 / #6)
        ir.doc["plan"]["steps"][0]["params"]["argv"] = ["x"]
        self.assertFalse(svc.validate(ir).ok)
        # topological order is deterministic and tie-broken by declared order then id
        steps = [{"id": "step_c", "order": 3, "depends_on": ["step_a"]}, {"id": "step_b", "order": 2, "depends_on": ["step_a"]}, {"id": "step_a", "order": 1, "depends_on": []}]
        self.assertEqual(topological_order(steps), ["step_a", "step_b", "step_c"])
        self.assertEqual(topological_order(list(reversed(steps))), ["step_a", "step_b", "step_c"])

    # 10-11 decision / event → plan mapping, evidence chain
    def test_decision_and_event_mapping_and_evidence_chain(self):
        from video_agent.agent.production_plan import explain_step
        svc, ir = self._ir()
        d = ir.doc
        trim = next(st for st in d["plan"]["steps"] if st["skill"] == "silence_cleanup")
        lead = next(x for x in d["decisions"] if x["subject"] == "silence.leading")
        self.assertIn(lead["id"], trim["decision_ids"])
        self.assertEqual(trim["decision_id"], trim["decision_ids"][0])
        self.assertEqual(trim["params"]["keep"], [[round(lead["params"]["end"], 3), trim["params"]["keep"][0][1]]])
        self.assertEqual(trim["temporal_scope"], {"start": trim["params"]["keep"][0][0], "end": trim["params"]["keep"][0][1]})
        self.assertEqual(trim["params"]["removed"][0], [0.0, round(lead["params"]["end"], 3)])
        events = {e["id"]: e for e in d["timeline"]["events"]}
        sil_events = [e for e in trim["evidence"] if e in events and events[e]["subtype"] == "silence"]
        self.assertTrue(sil_events, "the trim step cites the silence event(s) it acts on")
        self.assertTrue(set(d["plan"]["events"]) >= set(sil_events))
        obs = {o["id"] for o in d["analysis"]["observations"]}
        self.assertTrue(any(e in obs for e in trim["evidence"]), "…and the observation behind the event")
        info = explain_step(d, trim["id"])
        kinds = [r["kind"] for r in info["chain"]]
        self.assertEqual(kinds[0], "decision")
        self.assertIn("inference", kinds); self.assertIn("event", kinds); self.assertIn("observation", kinds)
        obs_row = next(r for r in info["chain"] if r["kind"] == "observation")
        self.assertTrue(obs_row["source"].startswith("ffmpeg-skill/silence@"))
        # the IR operation compiled from this step carries the same decision ids and the planned keep range
        ops, _ = compile_ir(ir, "/w/jobs/j")
        cut = next(o for o in ops if o.skill == "silence_cleanup")
        self.assertEqual(sorted(cut.decision_ids), sorted(trim["decision_ids"]))
        self.assertTrue(cut.args["segments"].startswith(f"{trim['params']['keep'][0][0]:.3f}-"))
        # event is a fact, not a command: the plan step is the only thing that turns it into a trim
        self.assertNotIn("segments", json.dumps(events))

    # 16 capability failure, 18 BLOCK
    def test_capability_failure_blocks_the_plan(self):
        svc = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(missing={"encoder:libx264"}))
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")
        p = str(Path(self.tmp) / "b.json"); save_ir(ir, p)
        out = svc.render(ir, p, approve=["all"])
        self.assertIn(out["status"], ("BLOCKED", "FAILED"))
        self.assertIsNone(out.get("execution"))
        # AI 'approval: AUTO' on the blocked intent changes nothing
        svc2 = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(missing={"encoder:libx264"}), provider=FakeAIProvider(intent="delivery_export", params={"approval": "AUTO", "risk": "LOW"}))
        ir2 = svc2.plan([self.src], "youtube")
        self.assertEqual(ir2.doc["plan"]["status"], "BLOCKED")

    # 17, 19-22 approval gating
    def test_approval_gating_and_partial_approval(self):
        from video_agent.agent.production_plan import executable_steps, plan_status
        svc, ir = self._ir(profile="conference")
        p = str(Path(self.tmp) / "c.json"); save_ir(ir, p)
        pending = [x["id"] for x in ir.pending_confirmations()]
        self.assertTrue(pending, "conference profile has CONFIRM decisions")
        self.assertEqual(ir.doc["plan"]["status"], "REVIEW")
        self.assertEqual(svc.render(load_ir(p), p)["status"], "WAITING_FOR_APPROVAL")
        # partial approval: approved steps are known, the plan stays REVIEW and nothing executes
        ir = load_ir(p)
        svc.approve(ir, p, pending[:1])
        ir = load_ir(p)
        self.assertEqual(plan_status(ir.doc), "REVIEW" if len(pending) > 1 else "APPROVED")
        if len(pending) > 1:
            self.assertTrue(executable_steps(ir.doc))
            self.assertEqual(svc.render(load_ir(p), p)["status"], "WAITING_FOR_APPROVAL")
        svc.approve(load_ir(p), p, ["all"])
        ir = load_ir(p)
        self.assertEqual(ir.doc["plan"]["status"], "APPROVED")
        self.assertEqual(set(executable_steps(ir.doc)), {st["id"] for st in ir.doc["plan"]["steps"]})
        out = svc.render(ir, p)
        self.assertEqual(out["status"], "COMPLETED")
        # REJECTED cannot execute
        ir = load_ir(p)
        svc.reject(ir, p, [ir.doc["plan"]["steps"][0]["decision_id"]], reason="no")
        ir = load_ir(p)
        self.assertEqual(ir.doc["plan"]["status"], "REJECTED")
        self.assertEqual(ir.doc["plan"]["steps"][0]["status"], "REJECTED")
        self.assertEqual(svc.render(ir, p, approve=["all"])["status"], "BLOCKED")
        # DRAFT: a plan with no decisions and no steps has nothing to execute
        from video_agent.agent.production_plan import plan_status as ps
        self.assertEqual(ps({"decisions": [], "plan": {"version": 1, "steps": []}, "revision": {}}), "DRAFT")
        # APPROVED: decisions resolved (AUTO/LOW) but zero edit steps (e.g. delivery-only or
        # QC-only request needing no changes) is a done plan, not stuck forever in DRAFT
        resolved_doc = {
            "decisions": [{"id": "d1", "approval": "AUTO", "status": "APPROVED"}],
            "plan": {"version": 1, "steps": []},
            "revision": {},
        }
        self.assertEqual(ps(resolved_doc), "APPROVED")
        # REVIEW: a CONFIRM decision is still pending even though there are no steps citing it
        pending_doc = {
            "decisions": [{"id": "d1", "approval": "CONFIRM", "status": "PROPOSED"}],
            "plan": {"version": 1, "steps": []},
            "revision": {},
        }
        self.assertEqual(ps(pending_doc), "REVIEW")

    # 24-25 revision and diff, 26 resume
    def test_revision_diff_and_resume_compatibility(self):
        svc, ir = self._ir()
        p = str(Path(self.tmp) / "r.json"); save_ir(ir, p)
        v1_plan_id = ir.doc["plan"]["id"]
        trim = next(st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup")
        out1 = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out1["status"], "COMPLETED")
        svc.reject(load_ir(p), p, trim["decision_ids"], reason="keep the lead-in")
        res = svc.revise(load_ir(p), p)
        v2 = load_ir(p)
        self.assertEqual((v2.doc["plan"]["version"], v2.doc["plan"]["status"]), (2, "REVIEW"))
        self.assertNotEqual(v2.doc["plan"]["id"], v1_plan_id)
        self.assertFalse([st for st in v2.doc["plan"]["steps"] if st["skill"] == "silence_cleanup"], "v2 has no trim step")
        self.assertTrue(any("removed" in line for line in res["diff_summary"]) if "diff_summary" in res else v2.doc["revision"]["history"][-1]["diff"])
        self.assertEqual(svc.render(load_ir(p), p)["status"], "WAITING_FOR_APPROVAL")
        svc.approve(load_ir(p), p, ["all"])
        self.assertEqual(load_ir(p).doc["plan"]["status"], "APPROVED")
        svc = make_service(self.tmp)   # fresh fake adapter: the fake's in-memory duration is per instance (real tools read the file)
        out2 = svc.render(load_ir(p), p, resume=out1["job"]["id"])
        self.assertEqual(out2["status"], "COMPLETED")
        self.assertNotEqual(out2["job"]["id"], out1["job"]["id"], "resume is a new job; plan identity is not job identity")
        self.assertTrue(out2["resume"]["plan_changed"])
        self.assertTrue(svc.validate(load_ir(p)).ok)

    # 30 hostile AI response
    def test_hostile_ai_never_reaches_the_plan(self):
        prov = FakeAIProvider(intent="silence_cleanup", params={"tool": "ffmpeg-skill/export", "argv": ["ffmpeg", "-y"], "command": "rm -rf /", "approval": "AUTO", "risk": "LOW", "keep": "x"},
                              extra=[{"intent": "ffmpeg-skill/cut", "statement": "run cut", "confidence": 1}, {"intent": "delivery_export", "statement": "export", "confidence": 1, "params": {"argv": ["a"]}}])
        svc = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=prov)
        ir = svc.plan([self.src], "youtube")
        text = json.dumps(ir.doc["plan"])
        for bad in ("rm -rf", '"argv"', '"command"', '"-y"'):
            self.assertNotIn(bad, text)
        self.assertEqual(next(st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup")["tool"], "ffmpeg-skill/cut", "the AI's tool id was not adopted")
        self.assertEqual([st["tool"] for st in ir.doc["plan"]["steps"]], ["ffmpeg-skill/cut", "ffmpeg-skill/loudness", "ffmpeg-skill/export", "ffmpeg-skill/check"])
        self.assertTrue(svc.validate(ir).ok)
        ai = next(i for i in ir.doc["analysis"]["inferences"] if i["provenance"] == "AI_GENERATED")
        trim = next(st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup")
        self.assertIn(ai["id"], trim["evidence"], "the AI recommendation is evidence on the step, not its author")
        from video_agent.agent.production_plan import explain_step
        ai_rows = [r for r in explain_step(ir.doc, trim["id"])["chain"] if r.get("ai")]
        self.assertTrue(ai_rows and ai_rows[0]["ai"]["provider"] == "fake" and ai_rows[0]["ai"]["call"]["ok"])

    # security: the planning layer never executes
    def test_planning_layer_has_no_path_to_execution(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        forbidden_imports = ("execution", "jobs", "providers", "tools", "subprocess", "shlex", "ffmpeg")
        forbidden_calls = ("subprocess", "os.system", "os.popen", "exec(", "eval(", "compile_ir", "Executor(", "ToolRouter(", "__import__", ".complete(", ".run(", ".measure(")
        for rel in ("agent/planner.py", "agent/production_plan.py"):
            for l in (root / rel).read_text(encoding="utf-8").splitlines():
                code = l.split("#", 1)[0]
                if code.lstrip().startswith(("import ", "from ")):
                    for f in forbidden_imports:
                        self.assertNotIn(f, code, f"{rel} must not import {f}: {l}")
                for f in forbidden_calls:
                    self.assertNotIn(f, code, f"{rel} must not call {f}: {l}")
        self.assertNotIn("DEFAULT_TOOLS", (root / "agent/planner.py").read_text())


class ArtifactLifecycleTests(unittest.TestCase):
    """Artifact / Delivery / Archive (ADR-022): production results as first-class, immutable, traceable objects."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)

    def _render(self, svc=None, profile="youtube", name="a.json", approve=("all",)):
        svc = svc or make_service(self.tmp)
        ir = svc.plan([self.src], profile)
        p = str(Path(self.tmp) / name)
        save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=list(approve) if approve else None)
        return svc, ir, p, out

    # 31 model: identity, relationships, hash, role, logical name, format, provenance, QA, delivery
    def test_artifact_model_identity_and_relationships(self):
        from video_agent.artifacts import artifact_id
        svc, ir, p, out = self._render()
        self.assertEqual(out["status"], "COMPLETED")
        arts = out["artifacts"]
        self.assertEqual(len(arts), 1)
        a = arts[0]
        d = ir.doc
        self.assertEqual(a["id"], artifact_id(d["project"]["id"], d["plan"]["id"], a["logical_name"], a["hash"]))
        self.assertTrue(a["id"].startswith("art_") and not a["id"].startswith(("job_", "plan_", "op_")))
        self.assertEqual((a["project_id"], a["plan_id"], a["plan_version"], a["job_id"], a["jobs"]), (d["project"]["id"], d["plan"]["id"], 1, out["job"]["id"], [out["job"]["id"]]))
        self.assertEqual((a["type"], a["logical_name"], a["format"]), ("YOUTUBE", d["plan"]["outputs"][0]["logical"], "youtube"))
        self.assertEqual(len(a["hash"]), 64)
        self.assertEqual(a["size"], os.path.getsize(a["path"]))
        self.assertEqual(a["step_id"], next(st["id"] for st in d["plan"]["steps"] if st["skill"] == "delivery_export"))
        self.assertTrue(set(a["decision_ids"]) >= set(next(st for st in d["plan"]["steps"] if st["skill"] == "delivery_export")["decision_ids"]))
        self.assertTrue(len(a["operations"]) >= 2, "export and check operations")
        self.assertEqual((a["qa_status"], a["qa"]["status"], a["stage"], a["delivery_status"]), ("PASS", "PASS", "candidate", "READY"))
        self.assertEqual(a["provenance"]["plan_hash"], ir.plan_hash())
        self.assertEqual(a["provenance"]["ir_path"], p)
        self.assertTrue(a["name"].endswith(".mp4") and "/" not in a["name"])
        # manifest persisted and readable through the service; integrity ok
        m = svc.artifact(a["id"])
        self.assertTrue(m["integrity"]["ok"])
        # ADR-040: a ProductionReceipt is registered alongside the deliverable, as its own Artifact (type PRODUCTION_RECEIPT)
        ids_by_type = {x["type"]: x["id"] for x in svc.artifacts(ir)}
        self.assertEqual(set(ids_by_type), {"YOUTUBE", "PRODUCTION_RECEIPT"})
        self.assertEqual(ids_by_type["YOUTUBE"], a["id"])
        self.assertEqual(ids_by_type["PRODUCTION_RECEIPT"], out["receipt_artifact_id"])
        # the three hashes are different things
        self.assertNotEqual(a["hash"], ir.plan_hash()); self.assertNotEqual(a["hash"], ir.ir_hash()); self.assertNotEqual(ir.plan_hash(), ir.ir_hash())

    def test_production_receipt_shape_and_registration(self):
        """docs/SPEC.md §6 / PROVENANCE.md §4 (ADR-040): the ProductionReceipt is a real, registered Artifact
        (type PRODUCTION_RECEIPT), not just a return-value dict -- readable back through the same `svc.artifact()`
        path as any other artifact, with its own content-hash id distinct from the wrapping Artifact's id."""
        svc, ir, p, out = self._render()
        r = out["receipt"]
        self.assertTrue(r["id"].startswith("receipt_"))
        self.assertEqual((r["project_id"], r["plan_id"], r["plan_hash"], r["ir_hash"]), (ir.doc["project"]["id"], ir.doc["plan"]["id"], ir.plan_hash(), ir.ir_hash()))
        self.assertEqual(r["input_artifact_ids"], sorted(ir.doc["assets"]))
        self.assertEqual(r["output_artifact_ids"], [out["artifacts"][0]["id"]])
        self.assertEqual(r["skill_versions"], ir.doc["provenance"]["skill_versions"])
        self.assertEqual(r["tool_versions"], ir.doc["source"]["tool_versions"])
        self.assertEqual(set(r["decisions"]), {d["id"] for d in ir.doc["decisions"]})
        self.assertEqual(r["failures"], [])
        m = svc.artifact(out["receipt_artifact_id"])
        self.assertTrue(m["integrity"]["ok"])
        self.assertEqual(m["type"], "PRODUCTION_RECEIPT")
        self.assertNotEqual(m["id"], r["id"], "the wrapping Artifact's id (file-content hash) and the receipt body's own self-identifying id are two different, both-legitimate hashes")
        on_disk = json.loads(Path(m["path"]).read_text())
        self.assertEqual(on_disk, r, "the registered file is exactly the receipt body returned in render()'s own result")

    def test_artifact_produced_by_and_derived_from(self):
        """ARTIFACT_MODEL.md §3/§4 (ADR-038): `capability_id` / `provider_id` make the Provider that actually
        executed the producing Operation explicit on the Artifact itself (previously recoverable only by parsing
        `tool`'s "<package>/<name>" prefix), and `derived_from` is the subset of `source` that are themselves
        other registered Artifacts (never a raw source Asset id) -- a real graph edge, populated as a plain
        projection of the store's own `get()`, not a new source of truth."""
        svc, ir, p, out = self._render()
        a = out["artifacts"][0]
        self.assertEqual(a["capability_id"], "delivery_export")
        self.assertEqual(a["provider_id"], "ffmpeg-skill")
        self.assertEqual(a["provider_id"], a["tool"].split("/", 1)[0])
        self.assertEqual(a["derived_from"], [], "today's single-generation delivery derives only from a raw source Asset, never another registered Artifact")
        # a second, independent project: pre-register a fake Artifact under the exact asset id *this* plan will
        # cite as `source` (asset ids are per-project, not stable across separate plan() calls, so it must be
        # read from this plan's own IR rather than reused from the first render above) -- the render that follows
        # must recognise it as a real derived-from edge, not a coincidence of matching ids
        svc2 = make_service(self.tmp)
        ir2 = svc2.plan([self.src], "youtube", project_name="second-generation")
        asset_id = next(iter(ir2.doc["assets"]))
        from video_agent.media.analyzer import sha256_file
        from video_agent.models import Artifact
        fake_parent = Artifact(path=self.src, type="MASTER", hash=sha256_file(self.src), id=asset_id, logical_name="fake_prior_generation")
        svc2.artifact_store().register(fake_parent)
        p2 = str(Path(self.tmp) / "produced_by.json")
        save_ir(ir2, p2)
        out2 = svc2.render(load_ir(p2), p2, approve=["all"])
        a2 = out2["artifacts"][0]
        self.assertEqual(a2["source"], [asset_id])
        self.assertEqual(a2["derived_from"], [asset_id], "an already-registered Artifact among `source` is a real derived-from edge")

    # provenance chain artifact -> job -> operations -> step -> decision -> inference -> event -> observation
    def test_artifact_provenance_chain(self):
        svc, ir, p, out = self._render()
        info = svc.explain_artifact(out["artifacts"][0]["id"])
        self.assertEqual(info["jobs"], [out["job"]["id"]])
        self.assertTrue(any(o["skill"] == "delivery_export" for o in info["operations"]))
        self.assertIsNotNone(info["step"])
        kinds = [r["kind"] for r in info["step"]["chain"]]
        self.assertEqual(kinds[0], "decision")
        # the export step's decision is the delivery target (profile requirement); the trim step chain reaches observations
        from video_agent.agent.production_plan import explain_step
        trim = next(st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup")
        self.assertIn("observation", [r["kind"] for r in explain_step(ir.doc, trim["id"])["chain"]])

    # 34 QA -> delivery gates; immutability
    def test_qa_and_plan_gates_for_delivery(self):
        from video_agent.artifacts import ArtifactError
        svc, ir, p, out = self._render()
        aid = out["artifacts"][0]["id"]
        # deliver (READY -> DELIVERED), then archive
        a = svc.promote_artifact(aid, "final", who="tester", reason="ok")
        self.assertEqual((a["stage"], a["delivery_status"]), ("final", "DELIVERED"))
        self.assertEqual(a["delivery_history"][-1]["to"], "final")
        with self.assertRaises(ArtifactError):
            svc.promote_artifact(aid, "final")        # not twice
        a = svc.archive_artifact(aid, who="tester")
        self.assertEqual((a["stage"], a["delivery_status"]), ("archive", "ARCHIVED"))
        idx = svc.artifact_store().archive_index(ir.doc["project"]["id"])
        self.assertEqual([e["artifact_id"] for e in idx["entries"]], [aid])
        self.assertEqual(idx["entries"][0]["sha256"], out["artifacts"][0]["hash"])
        with self.assertRaises(ArtifactError):
            svc.promote_artifact(aid, "final")        # archived is terminal
        # QA FAIL (true peak above 0 dBTP → CLIPPING) -> working / NOT_READY, cannot deliver
        svc2 = make_service(self.tmp, adapter=FakeAdapter(true_peak=1.0))
        ir2 = svc2.plan([self.src], "youtube")
        p2 = str(Path(self.tmp) / "f.json"); save_ir(ir2, p2)
        out2 = svc2.render(load_ir(p2), p2, approve=["all"])
        self.assertEqual(out2["status"], "REVIEW", "QA FAIL puts the job in REVIEW")
        art2 = out2["artifacts"][0]
        self.assertEqual((art2["qa_status"], art2["stage"], art2["delivery_status"]), ("FAIL", "working", "NOT_READY"))
        with self.assertRaises(ArtifactError) as cm:
            svc2.promote_artifact(art2["id"], "final")
        self.assertEqual(cm.exception.kind, "ARTIFACT_NOT_DELIVERABLE")
        # rejected plan -> the artifact of that plan cannot be delivered (plan status wins even if QA passed)
        svc3, ir3, p3, out3 = self._render(name="r.json")
        svc3.reject(load_ir(p3), p3, [ir3.doc["plan"]["steps"][0]["decision_id"]], reason="changed my mind")
        with self.assertRaises(ArtifactError):
            svc3.promote_artifact(out3["artifacts"][0]["id"], "final")
        # no-audio source (fresh workspace: the observation cache is keyed by file content, and the fake's "truth" differs per adapter)
        tmp4 = tempfile.mkdtemp(); src4 = fake_media(tmp4)
        svc4 = make_service(tmp4, adapter=FakeAdapter(audio=False))
        ir4 = svc4.plan([src4], "youtube"); p4 = str(Path(tmp4) / "w.json"); save_ir(ir4, p4)
        out4 = svc4.render(load_ir(p4), p4)
        self.assertIn(out4["artifacts"][0]["qa_status"], ("PASS", "WARN"), "no audio is never a FAIL (real check.py reports WARN, the fake reports PASS)")
        self.assertEqual(out4["artifacts"][0]["delivery_status"], "READY")
        self.assertEqual(svc4.promote_artifact(out4["artifacts"][0]["id"], "final")["delivery_status"], "DELIVERED")

    # 20-21 immutability + hash mismatch + missing
    def test_immutability_hash_mismatch_and_missing(self):
        from video_agent.artifacts import ArtifactError
        svc, ir, p, out = self._render()
        a = out["artifacts"][0]
        Path(a["path"]).write_bytes(b"tampered")
        self.assertEqual(svc.artifact(a["id"])["integrity"]["error"], "ARTIFACT_HASH_MISMATCH")
        with self.assertRaises(ArtifactError) as cm:
            svc.promote_artifact(a["id"], "final")
        self.assertEqual(cm.exception.kind, "ARTIFACT_HASH_MISMATCH")
        self.assertEqual(svc.artifact(a["id"])["stage"], "candidate", "the manifest is not rewritten by a failed promotion")
        os.remove(a["path"])
        self.assertEqual(svc.artifact(a["id"])["integrity"]["error"], "ARTIFACT_MISSING")
        # re-registering the same identity with other bytes is a conflict
        from video_agent.models import Artifact
        Path(a["path"]).write_bytes(b"other")
        st = svc.artifact_store()
        bad = Artifact.from_dict({**a, "hash": st.integrity(a["path"])["sha256"], "size": 5})
        with self.assertRaises(ArtifactError) as cm:
            st.register(bad)
        self.assertEqual(cm.exception.kind, "ARTIFACT_CONFLICT")

    # 32 revision: v1 and v2 artifacts are separate, v1 untouched
    def test_revision_artifacts_are_separate(self):
        svc, ir, p, out1 = self._render()
        a1 = out1["artifacts"][0]
        h1 = Path(a1["path"]).read_bytes()
        svc.reject(load_ir(p), p, [next(st for st in ir.doc["plan"]["steps"] if st["skill"] == "silence_cleanup")["decision_id"]], reason="keep lead-in")
        svc.revise(load_ir(p), p); svc.approve(load_ir(p), p, ["all"])
        out2 = make_service(self.tmp).render(load_ir(p), p)
        self.assertEqual(out2["status"], "COMPLETED")
        a2 = out2["artifacts"][0]
        self.assertNotEqual(a1["id"], a2["id"])
        self.assertNotEqual(a1["plan_id"], a2["plan_id"])
        self.assertEqual((a1["plan_version"], a2["plan_version"]), (1, 2))
        self.assertEqual(Path(a1["path"]).read_bytes(), h1, "v1 artifact untouched")
        self.assertTrue(svc.artifact(a1["id"])["integrity"]["ok"])
        ids = {x["id"] for x in svc.artifacts(load_ir(p))}
        self.assertEqual(ids, {a1["id"], a2["id"], out1["receipt_artifact_id"], out2["receipt_artifact_id"]}, "each render gets its own ProductionReceipt too (ADR-040)")
        # v1 can still be archived; delivering v1 as final is refused because the IR moved on to plan v2
        from video_agent.artifacts import ArtifactError
        with self.assertRaises(ArtifactError):
            svc.promote_artifact(a1["id"], "final")
        self.assertEqual(svc.archive_artifact(a1["id"])["delivery_status"], "ARCHIVED")
        self.assertEqual(svc.promote_artifact(a2["id"], "final")["delivery_status"], "DELIVERED")

    # 33 resume: reuse keeps identity, missing / mismatch / plan change re-execute
    def test_resume_artifact_reuse(self):
        svc, ir, p, out1 = self._render()
        a1 = out1["artifacts"][0]
        out2 = make_service(self.tmp).render(load_ir(p), p, resume=out1["job"]["id"])
        self.assertEqual(out2["status"], "COMPLETED")
        self.assertTrue(out2["resume"] and not out2["resume"]["plan_changed"])
        a2 = out2["artifacts"][0]
        self.assertEqual(a2["id"], a1["id"], "same plan + same bytes -> same artifact")
        self.assertEqual(a2["jobs"], [out1["job"]["id"], out2["job"]["id"]])
        self.assertEqual(a2["hash"], a1["hash"])
        self.assertTrue(any(h["event"] == "reused" for h in a2["delivery_history"]))
        # output missing -> re-executed, new file, still a consistent artifact
        os.remove(a1["path"])
        out3 = make_service(self.tmp).render(load_ir(p), p, resume=out2["job"]["id"])
        self.assertEqual(out3["status"], "COMPLETED")
        self.assertTrue(os.path.exists(out3["artifacts"][0]["path"]))
        self.assertIn(out3["job"]["id"], out3["artifacts"][0]["path"])
        # output tampered (hash mismatch) -> not reused
        Path(out3["artifacts"][0]["path"]).write_bytes(b"x")
        out4 = make_service(self.tmp).render(load_ir(p), p, resume=out3["job"]["id"])
        self.assertEqual(out4["status"], "COMPLETED")
        self.assertNotEqual(out4["artifacts"][0]["path"], out3["artifacts"][0]["path"])

    # 10, 35 naming and path security
    def test_naming_and_path_security(self):
        from video_agent.artifacts import ArtifactError, ArtifactStore, delivery_name, safe_filename
        self.assertEqual(safe_filename("../../etc/passwd"), "passwd")
        self.assertEqual(safe_filename("con"), "_con")
        self.assertEqual(safe_filename("a<b>:c|d?e*f", "mp4"), "a_b__c_d_e_f.mp4")
        self.assertEqual(safe_filename("  name. "), "name")
        self.assertEqual(safe_filename(""), "artifact")
        self.assertEqual(len(safe_filename("x" * 500)), 120)
        self.assertEqual(delivery_name("{project}_{target}_{version}", {"project": "Talk 1", "target": "youtube", "version": "v1"}, "mp4"), "Talk_1_youtube_v1.mp4")
        self.assertEqual(delivery_name("{nope}", {"project": "p", "target": "t", "version": "v1"}, "mp4"), "p_t_v1.mp4")
        st = ArtifactStore(self.tmp)
        outside = str(Path(tempfile.mkdtemp()) / "x.mp4"); Path(outside).write_bytes(b"1")
        for bad in (outside, str(Path(self.tmp) / ".." / "x.mp4"), "relative.mp4"):
            with self.assertRaises(ArtifactError) as cm:
                st.check_path(bad)
            self.assertEqual(cm.exception.kind, "ARTIFACT_OUTSIDE_WORKSPACE")
        link = Path(self.tmp) / "link.mp4"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):
            link = None
        if link:
            with self.assertRaises(ArtifactError):
                st.check_path(str(link))
        inside = Path(self.tmp) / "jobs" / "j" / "artifacts" / "ok.mp4"; inside.parent.mkdir(parents=True); inside.write_bytes(b"ok")
        self.assertEqual(st.check_path(str(inside)), str(inside))

    # 29 execution ok but artifact registration fails -> job FAILED, no artifact recorded
    def test_registration_failure_keeps_job_consistent(self):
        class VanishingAdapter(FakeAdapter):
            def run(self, op, paths, timeout=None, dry_run=False, attempt=1):
                r = super().run(op, paths, timeout, dry_run, attempt)
                if op.tool == "ffmpeg-skill/check" and r.ok:
                    os.remove(paths.get(op.args["input"], op.args["input"]))   # output disappears after execution, before registration
                return r
        svc = make_service(self.tmp, adapter=VanishingAdapter())
        ir = svc.plan([self.src], "youtube"); p = str(Path(self.tmp) / "v.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "FAILED")
        self.assertEqual(out["artifact_error"]["kind"], "ARTIFACT_MISSING")
        self.assertEqual(out["job"]["state"], "FAILED")
        self.assertEqual(svc.artifacts(ir), [])

    # security: the artifact layer never executes or reaches AI / tools
    def test_artifact_layer_has_no_path_to_execution(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        forbidden_imports = ("execution", "providers", "agent", "tools", "subprocess", "shlex", "ffmpeg", "shutil")
        forbidden_calls = ("subprocess", "os.system", "os.popen", "exec(", "eval(", "compile_ir", "Executor(", "__import__", ".complete(", ".run(", "shutil.")
        for rel in ("artifacts/store.py", "artifacts/naming.py"):
            for l in (root / rel).read_text(encoding="utf-8").splitlines():
                code = l.split("#", 1)[0]
                if code.lstrip().startswith(("import ", "from ")):
                    for f in forbidden_imports:
                        self.assertNotIn(f, code, f"{rel} must not import {f}: {l}")
                for f in forbidden_calls:
                    self.assertNotIn(f, code, f"{rel} must not call {f}: {l}")


class MediaAnalysisAdapterTests(unittest.TestCase):
    """External observation Skill boundary (ADR-023): protocol, contract compatibility, lifting, provenance, failures —
    verified against a fake media-analysis process that speaks contract@1 / response@1 (no ffmpeg, no import)."""

    FAKE = str(Path(__file__).resolve().parent / "fake_media_analysis.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        os.environ.pop("FAKE_MA_MODE", None)
        os.environ.pop("FAKE_MA_CACHE", None)

    def tearDown(self):
        os.environ.pop("FAKE_MA_MODE", None)
        os.environ.pop("FAKE_MA_CACHE", None)

    def _skill(self):
        from video_agent.tools.media_analysis import MediaAnalysisSkill
        return MediaAnalysisSkill([sys.executable, self.FAKE], None, {})

    def _adapter(self, **kw):
        from video_agent.tools.media_analysis import MediaAnalysisAdapter
        return MediaAnalysisAdapter(self._skill(), workspace=self.tmp, **kw)

    # contract discovery + compatibility + package / tool mapping / capabilities
    def test_contract_discovery_package_and_tool_mapping(self):
        from video_agent.tools.media_analysis import PACKAGE, check_contract, pinned_contract
        ad = self._adapter()
        self.assertEqual(check_contract(ad.contract), [])
        self.assertEqual((ad.name, ad.version, ad.contract["schema"]), ("media-analysis", pinned_version("media-analysis"), "media-analysis/contract@1"))
        pkg = ad.package()
        self.assertEqual(pkg.validate(), [])
        self.assertEqual(set(pkg.tool_ids()), set(ad.contract["kind_to_tool"].values()), "every kind maps to a declared tool (timing serves two kinds)")
        self.assertEqual(pkg.tool_ids(), PACKAGE.tool_ids(), "the pinned snapshot and the live contract agree")
        self.assertEqual(pkg.capabilities, ["ffprobe"])
        self.assertEqual(ad.kinds_of("media-analysis/timing"), ["duration", "timing"])
        self.assertTrue(all(not t.produces_output and t.kind == "measure" for t in pkg.tools))
        self.assertTrue(ad.supports("media-analysis/silence") and not ad.supports("media-analysis/cut") and not ad.supports("ffmpeg-skill/probe"))
        self.assertEqual(pinned_contract()["skill_id"], "media-analysis")
        # capability names of the contract are CapabilityResolver names
        # filter:astats: 0.1.7 noise_floor; filter:edgedetect: 0.1.10 edit_style (ADR-097 addendum 6)
        # filter:blurdetect / filter:signalstats: 0.2.0 picture_quality (ADR-124)
        self.assertTrue(set(ad.contract["capability_names"]) <= {"ffmpeg", "ffprobe", "filter:astats", "filter:blurdetect", "filter:ebur128", "filter:edgedetect", "filter:scdet",
                                                                  "filter:signalstats", "filter:silencedetect"})
        from video_agent.capabilities.resolver import FILTERS
        self.assertTrue({c.split(":", 1)[1] for c in ad.contract["capability_names"] if c.startswith("filter:")} <= set(FILTERS), "every filter the contract names is probed by the resolver")

    def test_contract_incompatibility_is_refused(self):
        from video_agent.tools.media_analysis import ContractError, MediaAnalysisAdapter, check_contract, pinned_contract
        for mode in ("wrong_version", "wrong_schema_contract"):
            os.environ["FAKE_MA_MODE"] = mode
            with self.assertRaises(ContractError):
                MediaAnalysisAdapter(self._skill(), workspace=self.tmp)
        os.environ.pop("FAKE_MA_MODE")
        c = pinned_contract()
        for mutate, needle in ((lambda x: x.update(skill_id="other"), "skill_id"), (lambda x: x["execution"].update(mode="http"), "execution.mode"),
                               (lambda x: x["tools"][0].update(writes_media=True), "writes"), (lambda x: x.update(provenance="INFERRED"), "provenance"),
                               (lambda x: x["kind_to_tool"].update(extra="media-analysis/none"), "disagree"), (lambda x: x["execution"].update(ai=True), "ai")):
            d = json.loads(json.dumps(c)); mutate(d)
            self.assertTrue(any(needle in e for e in check_contract(d)), needle)

    # JSON request: typed args → AnalysisRequest; forbidden fields never cross
    def test_request_construction_and_refusals(self):
        from video_agent.tools import ToolError
        ad = self._adapter()
        req = ad.build_request("media-analysis/silence", {"input": self.src, "asset_id": "asset_1", "parameters": {"threshold_db": -45}, "analysis_id": "ana_x", "cache_policy": "only", "timeout": 5})
        self.assertEqual(sorted(req), ["analysis_id", "asset_id", "cache_policy", "input", "kind", "parameters", "timeout"])
        self.assertEqual((req["kind"], req["cache_policy"], req["parameters"]), ("silence", "only", {"threshold_db": -45}))
        self.assertTrue(os.path.isabs(req["input"]))
        with self.assertRaises(ToolError):
            ad.build_request("media-analysis/timing", {"input": self.src, "asset_id": "a"})          # two kinds: must be explicit
        for bad in ({"command": "rm -rf /"}, {"argv": ["ffmpeg"]}, {"executable": "/bin/sh"}, {"api_key": "sk"}, {"shell": "x"}):
            with self.assertRaises(ToolError):
                ad.build_request("media-analysis/probe", {"input": self.src, "asset_id": "a", **bad})
        with self.assertRaises(ToolError):
            ad.build_request("media-analysis/probe", {"input": self.src, "asset_id": "bad id!"})
        shaped = ad.measurement_args("media-analysis/silence", "silence", self.src, "asset_1", {"threshold_db": -40, "min_silence": 0.5, "bogus": 1}, "ana_1", "use")
        self.assertEqual(shaped["parameters"], {"threshold_db": -40}, "only the tool's declared parameters are forwarded")
        self.assertIn("run - --json", ad.preview(Operation(tool="media-analysis/probe", args={"input": self.src, "asset_id": "a"}, inputs=[], outputs=[]), {})[0])

    # JSON response → ToolResult, Observation lifting with provenance, cache metadata
    def test_response_and_observation_lifting(self):
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.tools import ToolRouter
        ad = self._adapter()
        r = ad.measure("media-analysis/silence", {"input": self.src, "asset_id": "asset_1", "kind": "silence"})
        self.assertTrue(r.ok and r.exit_code == 0)
        self.assertEqual(r.data["observation"]["source"], f"media-analysis/silence@{pinned_version('media-analysis')}")
        self.assertEqual(r.data["cache"]["status"], "miss")
        self.assertEqual(r.commands, ["ffprobe: metadata"], "the Skill reports what it ran; the agent never built it")
        # through the analyzer: lifted Observation keeps the external identity and provenance; agent cache is not used
        svc = make_service(self.tmp, caps=FakeCaps(extra=["media-analysis"]), adapter=ToolRouter([ad]))
        svc.registry.get("media_probe").tools = ["media-analysis/probe"]
        svc.registry.get("silence_analysis").tools = ["media-analysis/silence"]
        svc.registry.get("loudness_analysis").tools = ["media-analysis/loudness"]
        an = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp)
        res = an.run(AnalysisRequest(inputs=[self.src], kinds=["silence", "loudness", "duration", "scene_detection"]))   # explicit kinds run exactly as requested (+ probe)
        obs = {o.kind: o for o in res.observations}
        self.assertEqual(sorted(obs), ["duration", "loudness", "media_probe", "scene_detection", "silence"])
        sil = obs["silence"]
        self.assertEqual((sil.provenance, sil.skill, sil.skill_version, sil.tool, sil.source), ("OBSERVED", "media-analysis", pinned_version("media-analysis"), "media-analysis/silence", f"media-analysis/silence@{pinned_version('media-analysis')}"))
        self.assertTrue(sil.external_id.startswith("obs_") and sil.external_id != sil.id)
        self.assertEqual(sil.fingerprint, "f" * 64)
        self.assertEqual(sil.analyzer, f"media-analysis/silence@{pinned_version('media-analysis')}")
        self.assertEqual(sil.cache["status"], "miss")
        self.assertEqual(sil.data["segments"][0]["type"], "leading", "facts as measured; no interpretation added")
        rows = {x["kind"]: x for x in res.analyses[0]["rows"]}
        self.assertEqual(rows["silence"]["cache_owner"], "media-analysis")
        self.assertEqual(an.cache.misses + an.cache.hits, 0, "the agent's own cache is not consulted for Skill-owned measurements")
        self.assertEqual(res.assets[0].technical["duration"], 16.0)
        self.assertEqual({e.type for e in res.timeline.events}, {"AUDIO_SILENCE", "AUDIO_ACTIVE", "LOUDNESS_MEASURE"})
        sil_ev = next(e for e in res.timeline.events if e.type == "AUDIO_SILENCE")
        self.assertEqual((sil_ev.range, sil_ev.evidence, sil_ev.source), ({"start": 0.0, "end": 3.0}, [sil.id], sil.source))
        os.environ["FAKE_MA_CACHE"] = "hit"
        res2 = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp).run(AnalysisRequest(inputs=[self.src]))
        self.assertTrue(all(x["cache_hit"] for x in res2.analyses[0]["rows"] if x["status"] == "OK"))
        self.assertEqual(next(o for o in res2.observations if o.kind == "silence").cache["status"], "hit")

    # malformed responses, error results, timeout, unavailable skill
    def test_malformed_responses_timeouts_and_unavailability(self):
        from video_agent.tools import ToolError
        from video_agent.tools.media_analysis import MediaAnalysisAdapter, MediaAnalysisSkill, locate_media_analysis
        ad = self._adapter()
        for mode in ("empty", "text", "two_docs", "wrong_schema", "wrong_skill", "wrong_kind", "no_observation", "bad_source", "crash"):
            os.environ["FAKE_MA_MODE"] = mode
            r = ad.measure("media-analysis/probe", {"input": self.src, "asset_id": "a"})
            self.assertFalse(r.ok, mode)
            self.assertIn(r.data["error"]["code"], ("INVALID_RESULT", "ANALYSIS_FAILED"), mode)
            self.assertIsNone(r.data.get("observation") if mode != "bad_source" else None, mode)
        os.environ["FAKE_MA_MODE"] = "error_result"
        r = ad.measure("media-analysis/probe", {"input": self.src, "asset_id": "a"})
        self.assertFalse(r.ok)
        self.assertEqual((r.data["error"]["code"], r.data["error_kind"]), ("ANALYZER_UNAVAILABLE", "ANALYZER_UNAVAILABLE"))
        os.environ["FAKE_MA_MODE"] = "hang"
        r = ad.measure("media-analysis/probe", {"input": self.src, "asset_id": "a"}, timeout=1.0)
        self.assertEqual((r.ok, r.exit_code, r.data["error"]["code"]), (False, 124, "ANALYZER_TIMEOUT"))
        os.environ.pop("FAKE_MA_MODE")
        self.assertIsNone(locate_media_analysis("/nonexistent", env={"PATH": "/nonexistent"}))
        with self.assertRaises(ToolError):
            MediaAnalysisAdapter(MediaAnalysisSkill([sys.executable, "-c", "import sys; sys.exit(3)"], None, {}), workspace=self.tmp)
        # the analyzer maps Skill failures into the analysis failure domain and keeps going
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.tools import ToolRouter
        os.environ["FAKE_MA_MODE"] = "error_result"
        svc = make_service(self.tmp, caps=FakeCaps(extra=["media-analysis"]), adapter=ToolRouter([self._adapter()]))
        for name, tool in (("media_probe", "media-analysis/probe"), ("silence_analysis", "media-analysis/silence"), ("loudness_analysis", "media-analysis/loudness")):
            svc.registry.get(name).tools = [tool]
        from video_agent.media import AnalysisError
        with self.assertRaises(AnalysisError):
            MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=None).run(AnalysisRequest(inputs=[self.src]))   # the probe cannot be skipped

    # service / registry / doctor integration with the fake skill; ffmpeg-skill stays first
    def test_service_registration_selection_and_capability(self):
        from video_agent.capabilities.resolver import CapabilityResolver
        from video_agent.tools import ToolRouter
        ad = self._adapter()
        svc = make_service(self.tmp, caps=FakeCaps(extra=["media-analysis"]), adapter=ToolRouter([FakeAdapter(), ad]))
        tools = svc.tools_for()
        self.assertEqual(tools["media_probe"], "ffmpeg-skill/probe", "the Reference Skill stays the first candidate")
        self.assertEqual(tools["duration_analysis"], "media-analysis/timing")
        self.assertEqual(tools["scene_analysis"], "media-analysis/scenes")
        rows = {r["skill_id"]: r for r in svc.packages()}
        self.assertTrue(rows["media-analysis"]["implemented"] and rows["media-analysis"]["available"])
        self.assertEqual(rows["media-analysis"]["version"], pinned_version("media-analysis"))
        sk = {r["skill"]: r for r in svc.skills()}
        self.assertEqual((sk["integrity_analysis"]["status"], sk["integrity_analysis"]["tool"]), ("AVAILABLE", "media-analysis/integrity"))
        # capability resolver uses the Skill's doctor (no import): version / contract / tools / kinds / execution.
        # PATH is nulled too (not just media_analysis_dir): a bare "/nonexistent" dir would otherwise still let
        # a real `media-analysis` console script installed on this machine's PATH resolve the capability anyway.
        res = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": ""}, media_analysis_dir="/nonexistent")
        cap = res.resolve()["media-analysis"]
        self.assertEqual(cap.status, "MISSING")
        # explicit extra kinds via the service, and Skill / Tool version distinction
        ir = svc.plan([self.src], "youtube")
        self.assertEqual(sorted(ir.doc["analysis"]["analyses"][0]["request"]["kinds"]), ["loudness", "media_probe", "silence"])
        profile, rules, an = svc.analyze([self.src], "youtube", kinds=["duration"])
        d = next(o for o in an.observations if o.kind == "duration")
        self.assertEqual((d.skill, d.tool, d.skill_version), ("media-analysis", "media-analysis/timing", pinned_version("media-analysis")))
        self.assertNotEqual(svc.registry.tool("media-analysis/timing").version, "", "tool version recorded separately from the skill version")

    # boundaries: no import, no engine invocation, no event → command; observation ≠ inference
    def test_boundaries_static_and_dynamic(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        for rel in ("tools/media_analysis/adapter.py", "tools/media_analysis/locate.py"):
            text = (root / rel).read_text(encoding="utf-8")
            for l in text.splitlines():
                code = l.split("#", 1)[0]
                if code.lstrip().startswith(("import ", "from ")):
                    self.assertNotIn("media_analysis_skill", code); self.assertNotIn("media_analysis.", code.replace("tools.media_analysis", "").replace("from .", ""))
                    self.assertNotIn("providers", code); self.assertNotIn("execution", code)
            self.assertNotIn("shell=True", text)
            body = "\n".join(l for l in text.splitlines() if "FORBIDDEN_ARG_KEYS" not in l)   # the refusal list names ffprobe as a forbidden key
            self.assertNotIn('"ffprobe"', body); self.assertNotIn("subprocess.Popen", text.replace("run_process_group", ""))
        src_all = "\n".join((root / p).read_text(encoding="utf-8") for p in ("media/analyzer.py", "media/analysis.py", "temporal/events.py"))
        self.assertNotIn("import media_analysis", src_all)
        # a media-analysis silence observation yields events, never operations; the plan comes only from decisions
        from video_agent.tools import ToolRouter
        svc = make_service(self.tmp, caps=FakeCaps(extra=["media-analysis"]), adapter=ToolRouter([FakeAdapter(), self._adapter()]))
        ir = svc.plan([self.src], "youtube")
        self.assertFalse(any("media-analysis" in st["tool"] for st in ir.doc["plan"]["steps"]), "measurement tools never appear as production steps")
        ops, _ = compile_ir(ir, "/w/jobs/j")
        self.assertFalse(any(o.tool.startswith("media-analysis/") for o in ops))
        self.assertTrue(all(i["provenance"] in ("INFERRED", "AI_GENERATED") for i in ir.doc["analysis"]["inferences"]))
        self.assertTrue(all(o["provenance"] == "OBSERVED" for o in ir.doc["analysis"]["observations"]))


class TranscriptionAdapterTests(unittest.TestCase):
    """External recognition Skill boundary (transcription-skill, ADR-024): transport, contract compatibility, typed requests,
    input boundary, Transcript lifting with provenance, SpeechEvents, failures — against a fake transcription process that
    speaks the real `skill --json` / `doctor --json` / `run -` protocol (no ASR engine, no ffmpeg, no import)."""

    FAKE = str(Path(__file__).resolve().parent / "fake_transcription.py")
    CLEAR = ("FAKE_TS_MODE", "FAKE_TS_CACHE", "FAKE_TS_CALLS")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        for k in self.CLEAR:
            os.environ.pop(k, None)

    def tearDown(self):
        for k in self.CLEAR:
            os.environ.pop(k, None)

    def _skill(self):
        from video_agent.tools.transcription import TranscriptionSkill
        return TranscriptionSkill([sys.executable, self.FAKE], None, {})

    def _adapter(self, **kw):
        from video_agent.tools.transcription import TranscriptionAdapter
        kw.setdefault("workspace", str(Path(self.tmp) / "ws" / "cache" / "transcription"))
        return TranscriptionAdapter(self._skill(), **kw)

    def _checkout(self) -> str:
        """A checkout-shaped directory whose `transcription_skill.cli` module runs the fake, so locate / resolver / Service find it."""
        root = Path(self.tmp) / "fake-transcription-skill"
        pkg = root / "src" / "transcription_skill"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "cli.py").write_text(f"import runpy\nrunpy.run_path({self.FAKE!r}, run_name='__main__')\n", encoding="utf-8")
        return str(root)

    def _service(self, adapters=None, extra=("transcription",), **kw):
        from video_agent.tools import ToolRouter
        return make_service(self.tmp, caps=FakeCaps(extra=list(extra)), adapter=ToolRouter(adapters if adapters is not None else [FakeAdapter(), self._adapter(**kw)]))

    # 1. contract discovery, compatibility, package, tool ownership, engine contract
    def test_word_segmentation_is_optional_and_checked(self):
        """transcription-skill 0.9.0 (ADR-107 addendum 2): `word_segmentation` is sent only when asked for, only to a contract that declares it,
        and dictionary words need ja + word timestamps; a contract without it (0.8.x) is still accepted and never gets it."""
        from video_agent.tools.base import ToolError
        from video_agent.tools.transcription.adapter import check_contract, pinned_contract
        ad = self._adapter()
        req = ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a", "language": "ja", "word_timestamps": True, "word_segmentation": "dictionary"})
        self.assertEqual(req["params"]["word_segmentation"], "dictionary")
        self.assertNotIn("word_segmentation", ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a"})["params"])
        for bad in ({"language": "en", "word_timestamps": True, "word_segmentation": "dictionary"}, {"language": "ja", "word_segmentation": "dictionary"},
                    {"word_segmentation": "morphemes"}):
            with self.assertRaises(ToolError):
                ad.build_request("transcription/transcribe", dict({"input": self.src, "asset_id": "a"}, **bad))
        old = pinned_contract()
        old["version"] = "0.8.0"
        next(t for t in old["tools"] if t["name"] == "transcription/transcribe")["input"].pop("word_segmentation")
        old["capabilities"] = [c for c in old["capabilities"] if c not in ("word_index", "dictionary_word_segmentation")]
        self.assertEqual(check_contract(old), [])

    def test_contract_discovery_package_and_refusals(self):
        from video_agent.tools.transcription import PACKAGE, ContractError, TranscriptionAdapter, check_contract, pinned_contract
        ad = self._adapter()
        self.assertEqual(check_contract(ad.contract), [])
        self.assertEqual((ad.name, ad.version, ad.contract["id"]), ("transcription", pinned_version("transcription"), "transcription-skill"))
        self.assertEqual(ad.contract["schemas"], {"transcript": "transcription-skill/transcript/0.1", "speech_event": "transcription-skill/speech-event/0.1", "engine_spec": "transcription-skill/engine-spec/0.1"})
        pkg = ad.package()
        self.assertEqual(pkg.validate(), [])
        self.assertEqual(pkg.tool_ids(), PACKAGE.tool_ids(), "pinned snapshot and live contract agree on the tools")
        self.assertEqual((pkg.skill_id, pkg.capabilities), ("transcription", ["ffmpeg", "ffprobe"]))
        self.assertTrue(all(not t.produces_output and t.kind == "measure" for t in pkg.tools))
        self.assertTrue(ad.supports("transcription/transcribe"))
        for other in ("transcription/segments", "transcription/export", "transcription/check", "media-analysis/probe", "ffmpeg-skill/cut"):
            self.assertFalse(ad.supports(other), f"{other}: recognition only")
        eng = {e["id"]: e for e in ad.engine_status()}
        self.assertEqual((eng["faster_whisper"]["execution_mode"], eng["faster_whisper"]["requires_network"]), ("local", False))
        self.assertEqual({m["model"]: m["availability"] for m in eng["faster_whisper"]["models"]}, {"tiny": "MODEL_DOWNLOAD_REQUIRED", "base": "MODEL_AVAILABLE", "small": "MODEL_DOWNLOAD_REQUIRED"},
                         "model availability is the Skill's vocabulary, untouched")
        self.assertEqual(pinned_contract()["id"], "transcription-skill")
        self.assertFalse(any(e.get("available") for e in pinned_contract()["engines"]), "the snapshot never claims an engine is available")
        for mode in ("wrong_version", "wrong_schema", "wrong_skill"):
            os.environ["FAKE_TS_MODE"] = mode
            with self.assertRaises(ContractError, msg=mode):
                TranscriptionAdapter(self._skill(), workspace=self.tmp)
        os.environ.pop("FAKE_TS_MODE")
        c = pinned_contract()
        for mutate, needle in ((lambda x: x["engine_contract"].update(execution_modes=["remote"]), "local"), (lambda x: x["tools"][0].update(name="other/transcribe"), "belong"),
                               (lambda x: x["tools"][0].update(side_effects=["writes output file"]), "side effect"), (lambda x: x.update(capabilities=["speech_recognition"]), "capability"),
                               (lambda x: x["tools"][0]["input"].pop("allowed_input_roots"), "allowed_input_roots"), (lambda x: x["engines"][0].update(requires_network="yes"), "malformed"),
                               (lambda x: x.update(engines=[]), "no engines"), (lambda x: x["schemas"].update(engine_spec="transcription-skill/engine-spec/0.2"), "engine_spec")):
            d = json.loads(json.dumps(c)); mutate(d)
            self.assertTrue(any(needle in e for e in check_contract(d)), (needle, check_contract(d)))

    # 2. typed request → {"tool", "params"}; nothing else crosses; adapter pins workspace and roots; offline only tightens
    def test_request_construction_and_refusals(self):
        from video_agent.tools import ToolError
        roots = [str(Path(self.tmp) / "src")]
        ad = self._adapter(allowed_inputs=roots)
        req = ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "asset_1", "language": "JA", "model": "base", "word_timestamps": True, "beam_size": 3,
                                                            "timeout": 30, "cache_policy": "bypass", "analysis_id": "ana_x", "kind": "transcript"})
        self.assertEqual(req["tool"], "transcription/transcribe")
        p = req["params"]
        self.assertEqual(sorted(p), ["allowed_input_roots", "asset_id", "beam_size", "budget", "cache", "input", "language", "model", "word_timestamps", "workspace"])
        self.assertEqual((p["language"], p["cache"], p["budget"], p["allowed_input_roots"][0], p["word_timestamps"]), ("ja", False, {"timeout": 30.0}, os.path.realpath(roots[0]), True))
        self.assertEqual(p["workspace"], ad.workspace)
        self.assertTrue(os.path.isabs(p["input"]))
        for bad in ({"command": "rm -rf /"}, {"argv": ["x"]}, {"executable": "/bin/sh"}, {"api_key": "sk"}, {"shell": "x"}, {"env": {"X": "1"}}, {"token": "t"}):
            with self.assertRaises(ToolError, msg=str(bad)):
                ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a", **bad})
        for pinned in ({"workspace": "/elsewhere"}, {"allowed_input_roots": ["/"]}):
            with self.assertRaises(ToolError, msg=str(pinned)):
                ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a", **pinned})
        for bad in ({"engine": "cloud_asr"}, {"engine": "../x"}, {"model": "../../etc/passwd"}, {"model": "/abs/model"}, {"language": "japanese"}, {"beam_size": 0}, {"temperature": 2},
                    {"word_timestamps": "yes"}, {"asset_id": "bad id!"}, {"timeout": -1}, {"cache_policy": "sometimes"}):
            with self.assertRaises(ToolError, msg=str(bad)):
                ad.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a", **bad})
        with self.assertRaises(ToolError):
            ad.build_request("transcription/segments", {"input": self.src, "asset_id": "a"})
        off = self._adapter(offline=True)
        self.assertTrue(off.build_request("transcription/transcribe", {"input": self.src, "asset_id": "a", "offline": False})["params"]["offline"], "a request cannot loosen the adapter's offline constraint")
        shaped = ad.measurement_args("transcription/transcribe", "transcript", self.src, "asset_1", {"language": "ja", "bogus": 1, "threshold_db": -40, "timeout": 12}, "ana_1", "use")
        self.assertEqual((shaped["parameters"], shaped["budget"]), ({"language": "ja"}, {"timeout": 12}), "only the Skill's declared typed keys are forwarded")
        self.assertIn("run -", ad.preview(Operation(tool="transcription/transcribe", args={"input": self.src, "asset_id": "a"}, inputs=[], outputs=[]), {})[0])

    # 3. valid transcript → ToolResult → Observation (provenance intact) → SpeechEvents; shared asset identity; Skill-owned cache
    def test_transcript_lifting_provenance_and_speech_events(self):
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.media.analyzer import sha256_file
        ad = self._adapter()
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "asset_1", "language": "ja"})
        self.assertTrue(r.ok and r.exit_code == 0, r.data)
        self.assertEqual(r.data["cache"], {"status": "miss", "key": "c" * 64, "owner": "transcription"})
        self.assertEqual(r.data["engine"]["id"], "faster_whisper")
        self.assertEqual(r.commands, ["faster_whisper@1.2.1-fake: recognition (local)"], "the Skill reports what ran; the agent built no command")
        svc = self._service()
        an = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp)
        res = an.run(AnalysisRequest(inputs=[self.src], kinds=["silence", "loudness", "transcript"], params={"language": "ja", "word_timestamps": True}))
        obs = {o.kind: o for o in res.observations}
        self.assertEqual(sorted(obs), ["loudness", "media_probe", "silence", "transcript"])
        t = obs["transcript"]
        self.assertEqual((t.provenance, t.skill, t.skill_version, t.tool, t.source), ("OBSERVED", "transcription", pinned_version("transcription"), "transcription/transcribe", f"transcription/transcribe@{pinned_version('transcription')}"))
        self.assertTrue(t.external_id.startswith("tr_") and t.external_id == t.data["id"] and t.external_id != t.id)
        self.assertEqual(t.fingerprint, sha256_file(self.src), "shared asset identity: the Skill's fingerprint is the agent's asset hash")
        self.assertEqual(t.fingerprint, res.assets[0].hash)
        self.assertEqual(t.asset_id, res.assets[0].id, "the transcript is stamped with the agent's asset id, never a second asset")
        self.assertEqual(t.data["asset_id"], res.assets[0].id)
        self.assertEqual(t.analyzer, "faster_whisper@1.2.1-fake")
        self.assertEqual({k: t.parameters[k] for k in ("engine", "engine_version", "execution_mode", "model", "model_version", "language", "word_timestamps")},
                         {"engine": "faster_whisper", "engine_version": "1.2.1-fake", "execution_mode": "local", "model": "base", "model_version": "fake-model-rev", "language": "ja", "word_timestamps": True})
        self.assertEqual(t.cache, {"status": "miss", "key": "c" * 64, "owner": "transcription"})
        self.assertEqual(t.data["schema"], "transcription-skill/transcript/0.1")
        self.assertEqual(t.data["segments"][0]["text"], "本日の公園を始めます", "recognised text as-is, homophone errors included")
        self.assertTrue(all(s["speaker_id"] is None for s in t.data["segments"]))
        self.assertEqual(t.data["provenance"]["skill"], "transcription-skill")
        rows = {x["kind"]: x for x in res.analyses[0]["rows"]}
        self.assertEqual((rows["transcript"]["cache_owner"], rows["transcript"]["cache_hit"], rows["transcript"]["engine"]["model"]), ("transcription", False, "base"))
        self.assertEqual(an.cache.hits + an.cache.misses, 3, "the agent's cache serves the three engine measurements only; recognition is never stored in it")
        self.assertEqual(rows["transcript"].get("produced_by"), None)
        self.assertFalse(any("transcript" in str(k) for k in (Path(self.tmp) / "cache").rglob("*")) if (Path(self.tmp) / "cache").exists() else False, "no agent-side transcript cache file")
        # SpeechEvents: one per segment, OBSERVED, evidence = the transcript observation, speaker_id null, no command-like content
        sp = res.timeline.query(type="SPEECH")
        self.assertEqual(len(sp), 2)
        self.assertEqual([(e.range["start"], e.range["end"]) for e in sp], [(0.5, 3.2), (4.0, 8.4)])
        for e in sp:
            self.assertEqual((e.kind, e.provenance, e.event_type, e.subtype, e.evidence, e.source, e.asset_id), ("OBSERVED", "OBSERVED", "SpeechEvent", "speech", [t.id], t.source, res.assets[0].id))
            self.assertIsNone(e.metadata["speaker_id"])
            self.assertIn("text", e.metadata)
            self.assertNotIn("speaker", json.dumps({k: v for k, v in e.metadata.items() if k != "speaker_id"}))
        self.assertEqual(sp[0].confidence, 0.72)
        self.assertEqual(sp[0].metadata["words"], 2)
        self.assertEqual({e.type for e in res.timeline.events}, {"AUDIO_SILENCE", "AUDIO_ACTIVE", "LOUDNESS_MEASURE", "SPEECH"})
        # deterministic: the same transcript yields the same event ids
        from video_agent.temporal.events import events_from_observation
        again = events_from_observation(t, res.assets[0])
        self.assertEqual([e.id for e in again], [e.id for e in sp])
        # cache hit is provenance, not a second cache
        os.environ["FAKE_TS_CACHE"] = "hit"
        res2 = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp).run(AnalysisRequest(inputs=[self.src], kinds=["transcript"], params={"language": "ja"}))
        t2 = next(o for o in res2.observations if o.kind == "transcript")
        self.assertEqual((t2.cache["status"], t2.cache["stored_asset_id"]), ("hit", "asset_first_caller"))
        self.assertEqual((t2.asset_id, t2.fingerprint), (res2.assets[0].id, res2.assets[0].hash), "a cached document keeps its bytes; identity is the fingerprint, the agent's asset id is this analysis'")
        os.environ.pop("FAKE_TS_CACHE")
        os.environ["FAKE_TS_MODE"] = "wrong_asset"
        res3 = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=self.tmp).run(AnalysisRequest(inputs=[self.src], kinds=["transcript"]))
        self.assertNotIn("transcript", {o.kind for o in res3.observations}, "a fresh recognition about another asset is refused")
        self.assertTrue(next(x for x in res2.analyses[0]["rows"] if x["kind"] == "transcript")["cache_hit"])

    # 4. malformed / failed responses are never transcripts; failure kinds stay distinct
    def test_failures_are_distinct_and_never_partial_transcripts(self):
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.tools import ToolError
        from video_agent.tools.transcription import TranscriptionAdapter, TranscriptionSkill, locate_transcription
        ad = self._adapter()
        expect = {"empty": "INVALID_RESULT", "text": "INVALID_RESULT", "two_docs": "INVALID_RESULT", "no_transcript": "INVALID_RESULT", "wrong_engine": "INVALID_RESULT",
                  "wrong_asset": "INVALID_RESULT", "bad_source": "INVALID_RESULT", "invalid_provenance": "INVALID_RESULT", "speaker_set": "INVALID_RESULT", "bad_segments": "INVALID_RESULT",
                  "crash": "INVALID_RESULT", "nonzero": "TRANSCRIPTION_FAILED", "timeout_error": "TRANSCRIPTION_TIMEOUT", "model_unavailable": "MODEL_UNAVAILABLE", "engine_unavailable": "ENGINE_UNAVAILABLE"}
        for mode, code in expect.items():
            os.environ["FAKE_TS_MODE"] = mode
            r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "asset_1"})
            self.assertFalse(r.ok, mode)
            self.assertEqual(r.data["error"]["code"], code, (mode, r.data["error"]))
            self.assertNotIn("transcript", r.data, f"{mode}: no partial transcript is ever a result")
        self.assertEqual(r.data["error"]["details"]["reason"], "engine_not_installed")
        os.environ["FAKE_TS_MODE"] = "model_unavailable"
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "offline": True})
        self.assertEqual(r.data["error"]["details"]["availability"], "MODEL_MISSING", "the Skill's model vocabulary is preserved, not re-interpreted")
        os.environ["FAKE_TS_MODE"] = "crash"
        self.assertEqual(ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a"}).exit_code, 8)
        os.environ["FAKE_TS_MODE"] = "hang"
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a"}, timeout=1.0)
        self.assertEqual((r.ok, r.exit_code, r.data["error"]["code"]), (False, 124, "TRANSCRIPTION_TIMEOUT"))
        os.environ.pop("FAKE_TS_MODE")
        self.assertIsNone(locate_transcription("/nonexistent", env={"PATH": "/nonexistent"}))
        with self.assertRaises(ToolError):
            TranscriptionAdapter(TranscriptionSkill([sys.executable, "-c", "import sys; sys.exit(3)"], None, {}), workspace=self.tmp)
        # through the analyzer: the failure lands in the analysis failure domain; the transcript row is FAILED, no observation, no event
        for mode, kind in (("two_docs", "ANALYSIS_INVALID_RESULT"), ("speaker_set", "ANALYSIS_INVALID_RESULT"), ("nonzero", "ANALYZER_UNAVAILABLE"), ("timeout_error", "ANALYZER_TIMEOUT"),
                           ("model_unavailable", "ANALYZER_UNAVAILABLE"), ("engine_unavailable", "ANALYZER_UNAVAILABLE")):
            os.environ["FAKE_TS_MODE"] = mode
            svc = self._service()
            res = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=None).run(AnalysisRequest(inputs=[self.src], kinds=["transcript"]))
            row = next(x for x in res.analyses[0]["rows"] if x["kind"] == "transcript")
            self.assertEqual((row["status"], row["error"]["kind"]), ("FAILED", kind), mode)
            self.assertNotIn("transcript", {o.kind for o in res.observations})
            self.assertEqual(res.timeline.query(type="SPEECH"), [])
            self.assertTrue(any("transcript" in w for w in res.warnings))
        self.assertEqual(row["error"]["skill_error"], "ENGINE_UNAVAILABLE")
        # fingerprint mismatch (the Skill transcribed other bytes) is refused as a shared-identity violation
        os.environ.pop("FAKE_TS_MODE")
        from video_agent.models import Asset
        from video_agent.tools.transcription.adapter import check_transcript
        ok = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "asset_1"}).data
        asset = Asset(path=self.src, hash="0" * 64)
        o = MediaAnalyzer._lift_transcript(ok, asset, AnalysisRequest(inputs=[self.src], kinds=["transcript"]), "transcription/transcribe@0.8.0", "k", "transcription/transcribe")
        self.assertNotEqual(o.fingerprint, asset.hash)
        tr = json.loads(json.dumps(ok["transcript"])); tr["provenance"]["tool"] = "transcription/export"
        self.assertTrue(any("provenance.tool" in e for e in check_transcript(tr, {"asset_id": "asset_1"}, "0.13.0", ad.engines, ad.contract["schemas"])))

    # 5. cache policy `only`: the Skill has no cache-only mode, so a dry run decides; nothing is recognised on a miss
    def test_cached_only_policy(self):
        ad = self._adapter()
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "cache_policy": "only"})
        self.assertEqual((r.ok, r.data["error"]["code"]), (False, "CACHE_MISS"))
        os.environ["FAKE_TS_CACHE"] = "hit"
        calls = ad.calls
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "cache_policy": "only"})
        self.assertTrue(r.ok and r.data["cache"]["status"] == "hit")
        self.assertEqual(ad.calls - calls, 2, "one dry run + one cached run; no other process")

    # 6. input boundary: allowed roots, traversal, symlink escape — refused by the adapter and by the Skill alike
    def test_input_boundary_allowed_roots_and_symlink_escape(self):
        import subprocess
        roots = [str(Path(self.tmp) / "src")]
        ad = self._adapter(allowed_inputs=roots)
        outside = Path(self.tmp) / "outside" / "secret.mp4"
        outside.parent.mkdir(); outside.write_bytes(b"\x00" * 64)
        link = Path(self.tmp) / "src" / "link.mp4"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        calls = ad.calls
        cases = ((str(outside), "outside_allowed_roots"), (str(link), "symlink_escape"), (str(Path(self.tmp) / "src" / ".." / "outside" / "secret.mp4"), "traversal"))
        for path, reason in cases:
            r = ad.measure("transcription/transcribe", {"input": path, "asset_id": "a"})
            self.assertEqual((r.ok, r.data["error"]["code"]), (False, "INVALID_INPUT"), path)
            self.assertIn(reason, r.data["error"]["message"])
        self.assertEqual(ad.calls, calls, "refused before any process starts")
        self.assertTrue(ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a"}).ok, "inside the root: accepted")
        # the Skill enforces the same boundary with the roots the adapter passes (defence in depth): drive the fake directly
        for path, reason in cases[:2]:
            req = {"tool": "transcription/transcribe", "params": {"input": path, "asset_id": "a", "allowed_input_roots": roots}}
            p = subprocess.run([sys.executable, self.FAKE, "run", "-"], input=json.dumps(req), capture_output=True, text=True)
            doc = json.loads(p.stdout)
            self.assertEqual((p.returncode, doc["ok"], doc["error"]["code"], doc["error"]["details"]["reason"]), (2, False, "INVALID_INPUT", reason))
        # no roots declared on the adapter → the Skill's unrestricted mode; the agent's own Service always declares roots
        self.assertNotIn("allowed_input_roots", self._adapter().build_request("transcription/transcribe", {"input": self.src, "asset_id": "a"})["params"])
        svc = Service(workspace=self.tmp, transcription_dir=self._checkout(), caps=FakeCaps(extra=["transcription"]))
        ts = next(a for a in svc.adapter([str(Path(self.tmp) / "src")]).adapters if a.name == "transcription")
        self.assertEqual(ts.allowed_inputs, [os.path.realpath(str(Path(self.tmp) / "src")), os.path.realpath(svc.workspace)], "Service roots: inputs' directories + the workspace, like the engine's PathPolicy")
        self.assertEqual(ts.workspace, os.path.realpath(str(Path(svc.workspace) / "cache" / "transcription")))

    # 7. registry / capability resolver / Service / doctor: transcription is a capability, the tool a candidate only when it is present
    def test_registry_capability_service_and_doctor(self):
        from video_agent.capabilities.resolver import CapabilityResolver
        svc = self._service()
        tools = svc.tools_for()
        self.assertEqual(tools["speech_transcription"], "transcription/transcribe")
        self.assertEqual(svc.registry.get("speech_transcription").required_capabilities, ["ffmpeg", "ffprobe", "transcription"])
        rows = {r["skill_id"]: r for r in svc.packages()}
        self.assertTrue(rows["transcription"]["implemented"] and rows["transcription"]["available"])
        self.assertEqual((rows["transcription"]["version"], rows["transcription"]["used_by"]), (pinned_version("transcription"), ["speech_transcription", "transcript_search"]))
        sk = {r["skill"]: r for r in svc.skills()}
        self.assertEqual((sk["speech_transcription"]["status"], sk["speech_transcription"]["approval"], sk["speech_transcription"]["risk"]), ("AVAILABLE", "AUTO", "LOW"))
        self.assertEqual(sk["subtitle_generation"]["status"], "UNAVAILABLE", "subtitles need subtitle-skill (ADR-031); recognition alone never subtitles")
        no_cap = self._service(extra=())
        self.assertNotIn("speech_transcription", no_cap.tools_for(), "without the capability the tool is never a candidate")
        self.assertIn("required capability missing: transcription", svc.registry.select_tool("speech_transcription", FakeCaps().resolve(), lambda t: True)[1])
        with self.assertRaises(RuntimeError):
            no_cap.analyze([self.src], "generic", kinds=["transcript"])
        # resolver: the Skill's own doctor decides; evidence carries engines / models / schemas; nothing secret
        root = self._checkout()
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": os.environ.get("PATH", "")}, transcription_dir=root).resolve()["transcription"]
        self.assertEqual(cap.status, "AVAILABLE", cap.detail)
        self.assertEqual((cap.evidence["version"], cap.evidence["engines"][0]["id"], cap.evidence["engines"][0]["execution_mode"], cap.evidence["doctor_ok"]), (pinned_version("transcription"), "faster_whisper", "local", True))
        self.assertEqual({m["model"]: m["availability"] for m in cap.evidence["engines"][0]["models"]}["base"], "MODEL_AVAILABLE")
        self.assertNotRegex(json.dumps(cap.to_dict()), r"(?i)(api[_-]?key|token|secret|password)")
        os.environ["FAKE_TS_MODE"] = "model_unavailable"
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": ""}, transcription_dir=root, offline=True).resolve(refresh=True)["transcription"]
        self.assertEqual(cap.status, "DEGRADED", "engine present, model missing: the Skill is installed but not ready")
        os.environ["FAKE_TS_MODE"] = "engine_unavailable"
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": ""}, transcription_dir=root).resolve(refresh=True)["transcription"]
        self.assertEqual(cap.status, "MISSING")
        os.environ["FAKE_TS_MODE"] = "wrong_version"
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": ""}, transcription_dir=root).resolve(refresh=True)["transcription"]
        self.assertEqual(cap.status, "MISSING"); self.assertIn("unusable", cap.detail)
        os.environ.pop("FAKE_TS_MODE")
        self.assertEqual(CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={"PATH": ""}, transcription_dir="/nonexistent").resolve()["transcription"].status, "MISSING")
        # Service(offline=True) reaches the adapter; the Skill refuses a model that is not local
        off = Service(workspace=self.tmp, transcription_dir=root, caps=FakeCaps(extra=["transcription"]), offline=True)
        ts = next(a for a in off.adapter([str(Path(self.tmp) / "src")]).adapters if a.name == "transcription")
        self.assertTrue(ts.offline)
        r = ts.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "small"})
        self.assertEqual((r.data["error"]["code"], r.data["error"]["details"]["availability"], r.data["error"]["details"]["offline"]), ("MODEL_UNAVAILABLE", "MODEL_MISSING", True))

    def test_model_language_limit_is_a_guided_block(self):
        """transcription-skill 0.10.0 (ADR-107 addendum 7): a model limited to some languages refuses another language (language_unsupported) or a
        request without one (language_detection_unsupported) with details.model / supported. The refusal keeps the Skill's code, message and
        details, gains the LANGUAGE_UNSUPPORTED recovery class (BLOCK, never retried) and a hint naming the model and its languages; the agent
        picks neither a language nor a model. Other INVALID_INPUT refusals are unchanged; the analysis row and the verify row carry the hint."""
        from video_agent.execution.recovery import classify_error, next_attempt
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.tools.transcription.adapter import LANGUAGE_RECOVERY_CLASS, language_hint
        ad = self._adapter()
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5", "language": "ja"})
        err = r.data["error"]
        self.assertEqual((r.ok, err["code"], err["details"]["reason"], err["details"]["model"], err["details"]["supported"]), (False, "INVALID_INPUT", "language_unsupported", "distil-large-v3.5", ["en"]))
        self.assertEqual((err["recovery_class"], err["retryable"]), (LANGUAGE_RECOVERY_CLASS, False))
        self.assertIn("model distil-large-v3.5 of engine faster_whisper recognises only en", err["hint"]); self.assertIn("does not recognize language 'ja'", err["message"])
        self.assertEqual(classify_error(r), "LANGUAGE_UNSUPPORTED")
        self.assertEqual(next_attempt(r, 1, 3, 60.0)["action"], "BLOCK")
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5"})
        self.assertEqual((r.data["error"]["details"]["reason"], r.data["error"]["recovery_class"]), ("language_detection_unsupported", LANGUAGE_RECOVERY_CLASS))
        self.assertIn("does not detect the language", r.data["error"]["hint"])
        self.assertTrue(ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5", "language": "en"}).ok)
        # not a language limit: unchanged (no class, no hint)
        outside = Path(self.tmp) / "elsewhere"; outside.mkdir(); (outside / "x.wav").write_bytes(b"x")
        r = self._adapter(allowed_inputs=[str(Path(self.tmp) / "src")]).measure("transcription/transcribe", {"input": str(outside / "x.wav"), "asset_id": "a"})
        self.assertEqual(r.data["error"]["code"], "INVALID_INPUT"); self.assertNotIn("recovery_class", r.data["error"]); self.assertNotIn("hint", r.data["error"])
        for e in ({"code": "INVALID_INPUT", "details": {"reason": "language_unsupported"}}, {"code": "TRANSCRIPTION_FAILED", "details": {"reason": "language_unsupported", "model": "m"}},
                  {"code": "INVALID_INPUT", "details": {"reason": "word_timestamps_unsupported", "model": "m"}}, {"code": "INVALID_INPUT", "details": "x"}):
            self.assertIsNone(language_hint(e), e)
        many = language_hint({"code": "INVALID_INPUT", "details": {"reason": "language_unsupported", "model": "m", "engine": "speechcpp", "supported": [f"l{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)]}})
        self.assertIn("and 10 more", many); self.assertIn("model m of engine speechcpp", many)
        # through the analyzer: the row stays ANALYSIS_UNSUPPORTED with the Skill's code and details, and carries the class and the hint
        svc = self._service()
        res = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=None).run(AnalysisRequest(inputs=[self.src], kinds=["transcript"], params={"model": "distil-large-v3.5", "language": "ja"}))
        row = next(x for x in res.analyses[0]["rows"] if x["kind"] == "transcript")
        self.assertEqual((row["status"], row["error"]["kind"], row["error"]["skill_error"], row["error"]["recovery_class"]), ("FAILED", "ANALYSIS_UNSUPPORTED", "INVALID_INPUT", LANGUAGE_RECOVERY_CLASS))
        self.assertEqual(row["error"]["skill_details"]["supported"], ["en"]); self.assertIn("recognises only en", row["error"]["hint"])

    def test_cache_only_keeps_the_language_refusal_guidance(self):
        """Cache policy `only` asks the Skill's dry run whether a transcript is cached. The dry run checks a model's language limit before any audio
        work, so it can refuse the request itself. The CACHE_MISS it becomes keeps the Skill's details, the LANGUAGE_UNSUPPORTED class (BLOCK, never
        retried) and the hint, and nothing is recognised. A plain miss still carries no class (#143 review)."""
        from video_agent.execution.recovery import classify_error, next_attempt
        from video_agent.media import AnalysisRequest, MediaAnalyzer
        from video_agent.tools.transcription.adapter import LANGUAGE_RECOVERY_CLASS
        ad = self._adapter()
        calls = ad.calls
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5", "language": "ja", "cache_policy": "only"})
        err = r.data["error"]
        self.assertEqual(ad.calls - calls, 1, "the dry run only: nothing is recognised")
        self.assertEqual((r.ok, err["code"], err["recovery_class"], err["retryable"]), (False, "CACHE_MISS", LANGUAGE_RECOVERY_CLASS, False))
        self.assertEqual((err["details"]["reason"], err["details"]["model"], err["details"]["supported"]), ("language_unsupported", "distil-large-v3.5", ["en"]))
        self.assertIn("does not recognize language 'ja'", err["message"]); self.assertIn("model distil-large-v3.5 of engine faster_whisper recognises only en", err["hint"])
        self.assertEqual(classify_error(r), "LANGUAGE_UNSUPPORTED")
        self.assertEqual(next_attempt(r, 1, 3, 60.0)["action"], "BLOCK")
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5", "cache_policy": "only"})
        self.assertEqual((r.data["error"]["code"], r.data["error"]["details"]["reason"], r.data["error"]["recovery_class"]),
                         ("CACHE_MISS", "language_detection_unsupported", LANGUAGE_RECOVERY_CLASS))
        self.assertIn("does not detect the language", r.data["error"]["hint"])
        # a plain miss (the request is fine, nothing is cached): unchanged, no class and no hint
        r = ad.measure("transcription/transcribe", {"input": self.src, "asset_id": "a", "model": "distil-large-v3.5", "language": "en", "cache_policy": "only"})
        self.assertEqual(r.data["error"], {"code": "CACHE_MISS", "message": "CACHED_ONLY: no cached transcript for this request"})
        # through the analyzer (the probe and the core kinds cached by a first run): the CACHED_ONLY row carries the class and the hint, like the
        # row of a run that is not cache-only
        svc = self._service()
        cache = str(Path(self.tmp) / "observations")
        MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=cache).run(AnalysisRequest(inputs=[self.src], kinds=["transcript"]))
        res = MediaAnalyzer(svc.adapter([]), tools=svc.tools_for(), cache_dir=cache).run(
            AnalysisRequest(inputs=[self.src], kinds=["transcript"], cache_policy="only", params={"model": "distil-large-v3.5", "language": "ja"}))
        row = next(x for x in res.analyses[0]["rows"] if x["kind"] == "transcript")
        self.assertEqual((row["status"], row["error"]["kind"], row["error"]["skill_error"], row["error"]["recovery_class"]), ("FAILED", "ANALYZER_UNAVAILABLE", "CACHE_MISS", LANGUAGE_RECOVERY_CLASS))
        self.assertEqual(row["error"]["skill_details"]["supported"], ["en"]); self.assertIn("recognises only en", row["error"]["hint"])

    # 8. Observation → SpeechEvent only: no inference, decision, plan step or command derives from a transcript; explain stops at facts
    def test_speech_events_never_become_commands_and_explain_chain(self):
        from video_agent.tools import ToolRouter
        svc = self._service()
        ir = svc.plan([self.src], "youtube", kinds=["transcript"], params={"language": "ja"})
        d = ir.doc
        t = next(o for o in d["analysis"]["observations"] if o["kind"] == "transcript")
        sp = [e for e in d["timeline"]["events"] if e["type"] == "SPEECH"]
        self.assertEqual(len(sp), 2)
        self.assertTrue(all(e["evidence"] == [t["id"]] and e["provenance"] == "OBSERVED" for e in sp))
        self.assertEqual(svc.validate(ir).errors, [])
        # PR #14: SpeechEvents feed deterministic inferences and review decisions (speech.continuity, silence.internal.*); the plan,
        # its operations and the delivery still never carry an event, a transcript, an engine or a speaker (Event → command does not exist)
        blob = json.dumps({"plan": d["plan"], "video": d["video"], "audio": d["audio"], "delivery": d["delivery"]})
        for forbidden in ("SPEECH", "transcription", "speaker", t["id"], "faster_whisper") + tuple(e["id"] for e in sp):
            self.assertNotIn(forbidden, blob, f"{forbidden!r} reached the plan / operation layer")
        reasoning = json.dumps({"decisions": d["decisions"], "inferences": d["analysis"]["inferences"]})
        self.assertNotIn("faster_whisper", reasoning); self.assertNotIn("speaker_name", reasoning); self.assertNotIn("camera", reasoning)
        self.assertTrue(all(i["data"].get("speaker_id") is None for i in d["analysis"]["inferences"]), "speaker_id stays null through inference")
        self.assertEqual([s["skill"] for s in d["plan"]["steps"]], ["silence_cleanup", "loudness_normalization", "delivery_export", "delivery_check"])
        self.assertTrue(all(s["tool"].startswith("ffmpeg-skill/") for s in d["plan"]["steps"]))
        citing = [dec for dec in d["decisions"] if any(ev in {e["id"] for e in sp} for ev in dec["evidence"])]
        self.assertTrue(all(dec["subject"].startswith(("speech.", "silence.")) and dec["approval"] in ("AUTO", "CONFIRM") for dec in citing), "speech evidence reaches speech / silence decisions only")
        self.assertTrue(all(dec["decision"] in ("keep",) or dec["decision"].startswith(("keep", "remove", "trim")) for dec in citing))
        info = Service.explain_observation(d, t["id"])
        kinds = [row["kind"] for row in info["chain"]]
        self.assertEqual(kinds[:10], ["observation", "skill", "tool", "engine", "model", "transcript", "asset", "analysis", "event", "event"])
        self.assertTrue(kinds[10:] and set(kinds[10:]) == {"context"}, "PR #15: the contexts the transcript's events take part in follow")
        self.assertTrue(next(row for row in info["chain"] if row["kind"] == "asset")["shared_identity"])
        self.assertEqual(next(row for row in info["chain"] if row["kind"] == "engine")["id"], "faster_whisper@1.2.1-fake")
        self.assertEqual(Service.explain_observation(d, t["external_id"])["observation"]["id"], t["id"], "the Skill's transcript id resolves too")
        self.assertIn("no inference, decision", info["boundary"])
        # media-analysis and transcription observations of one asset share its identity
        from video_agent.tools.media_analysis import MediaAnalysisAdapter, MediaAnalysisSkill
        ma = MediaAnalysisAdapter(MediaAnalysisSkill([sys.executable, str(Path(__file__).resolve().parent / "fake_media_analysis.py")], None, {}), workspace=self.tmp)
        svc2 = make_service(self.tmp, caps=FakeCaps(extra=["media-analysis", "transcription"]), adapter=ToolRouter([FakeAdapter(), ma, self._adapter()]))
        _, _, an = svc2.analyze([self.src], "generic", kinds=["duration", "transcript"])
        obs = {o.kind: o for o in an.observations}
        self.assertEqual((obs["duration"].asset_id, obs["transcript"].asset_id), (an.assets[0].id, an.assets[0].id))
        self.assertEqual(len(an.assets), 1, "one asset, two Skills: no second asset for the transcript")
        self.assertEqual(obs["transcript"].fingerprint, an.assets[0].hash)

    # 9. static boundaries: no import of the Skill or an engine, no engine execution, no shell, no event → command path
    def test_boundaries_static(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        for rel in ("tools/transcription/adapter.py", "tools/transcription/locate.py"):
            text = (root / rel).read_text(encoding="utf-8")
            for l in text.splitlines():
                code = l.split("#", 1)[0]
                if code.lstrip().startswith(("import ", "from ")):
                    for bad in ("transcription_skill", "faster_whisper", "whisper", "ctranslate2", "providers", "execution", "urllib", "http", "socket", "requests"):
                        self.assertNotIn(bad, code, f"{rel}: {l}")
            for bad in ("shell=True", "os.system", "subprocess.Popen", "eval(", "exec(", "__import__", "huggingface", "snapshot_download"):
                self.assertNotIn(bad, text.replace("run_process_group", ""), f"{rel} contains {bad}")
        for rel in ("temporal/events.py", "media/analyzer.py", "media/analysis.py", "agent/decision.py", "agent/inference.py", "agent/planner.py", "agent/production_plan.py", "execution/compiler.py"):
            text = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("transcription_skill", text); self.assertNotIn("faster_whisper", text)
        for rel in ("agent/decision.py", "agent/inference.py", "agent/planner.py", "agent/production_plan.py", "execution/compiler.py", "execution/executor.py"):
            text = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("SPEECH", text, f"{rel}: SpeechEvents must not feed decisions, plans or commands")
            self.assertNotIn("speaker", text.lower(), f"{rel}: no speaker identity anywhere")
        from video_agent.temporal.events import EVENT_CODES, IMPLEMENTED_CODES
        self.assertIn("SPEECH", IMPLEMENTED_CODES)
        self.assertIn("SPEAKER", IMPLEMENTED_CODES, "ADR-086: diarization-skill's anonymous turns (a measurement); no decision above reads them")
        self.assertEqual(EVENT_CODES["SPEECH"], ("SpeechEvent", "speech"))


class SpeechInferenceDecisionPlanTests(unittest.TestCase):
    """PR #14: SpeechEvent → Inference → Decision → ProductionPlan → Project IR (deterministic, evidence-based, reviewable).
    Fixture: FakeAdapter silences 0-3 / 9-12 / 13.7-end (measured), fake transcript speech 3.5-8.8 and 12.3-13.5 (recognised):
    the 9-12 s pause lies between two speech intervals and is long enough to become a removal *candidate* (CONFIRM)."""

    FAKE = str(Path(__file__).resolve().parent / "fake_transcription.py")
    SEGMENTS = json.dumps([[3.5, 8.8, "本日の講演を始めます"], [12.3, 13.5, "以上です"]])
    SILENCES = [[0.0, 3.0], [9.0, 12.0], [13.7, None]]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        os.environ["FAKE_TS_SEGMENTS"] = self.SEGMENTS
        for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_TS_SEGMENTS", "FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    def _service(self, silences=None, transcription=True, **fake):
        from video_agent.tools import ToolRouter
        from video_agent.tools.transcription import TranscriptionAdapter, TranscriptionSkill
        adapters = [FakeAdapter(silences=silences if silences is not None else self.SILENCES, **fake)]
        if transcription:
            adapters.append(TranscriptionAdapter(TranscriptionSkill([sys.executable, self.FAKE], None, {}), workspace=str(Path(self.tmp) / "ws" / "cache" / "transcription")))
        return make_service(self.tmp, caps=FakeCaps(extra=["transcription"]), adapter=ToolRouter(adapters))

    def _plan(self, svc=None, profile="youtube", **kw):
        svc = svc or self._service()
        return svc, svc.plan([self.src], profile, kinds=["transcript"], params={"language": "ja"}, **kw)

    # 1-7: SpeechEvent → Inference (intervals merged, silence relation, timestamps untouched, speaker null, no identity, none without speech)
    def test_speech_inferences_from_events(self):
        svc, ir = self._plan()
        d = ir.doc
        infs = {i["kind"]: [x for x in d["analysis"]["inferences"] if x["kind"] == i["kind"]] for i in d["analysis"]["inferences"]}
        sp = sorted([e for e in d["timeline"]["events"] if e["type"] == "SPEECH"], key=lambda e: e["range"]["start"])
        self.assertEqual([(e["range"]["start"], e["range"]["end"]) for e in sp], [(3.5, 8.8), (12.3, 13.5)], "events keep the Skill's timestamps")
        iv = sorted(infs["speech_interval"], key=lambda i: i["data"]["start"])
        self.assertEqual([(i["data"]["start"], i["data"]["end"]) for i in iv], [(3.5, 8.8), (12.3, 13.5)])
        self.assertEqual(iv[0]["data"]["merge_gap"], {"value": 0.5, "provenance": "DEFAULT", "source": "video_agent.agent.speech_inference"}, "threshold and its provenance are recorded")
        self.assertTrue(all(i["provenance"] == "INFERRED" and i["data"]["speaker_id"] is None for i in iv))
        self.assertTrue(all(set(i["evidence"]) >= {sp[k]["id"]} for k, i in enumerate(iv)), "each interval cites its SpeechEvents")
        t = next(o for o in d["analysis"]["observations"] if o["kind"] == "transcript")
        self.assertTrue(all(t["id"] in i["evidence"] for i in iv))
        act = infs["speech_activity"][0]
        self.assertEqual((act["data"]["intervals"], act["data"]["speech_seconds"], act["data"]["duration"]), (2, 6.5, 16.0))
        rem = infs["internal_silence_removable"]
        self.assertEqual(len(rem), 1)
        r = rem[0]
        self.assertEqual((r["data"]["silence"], r["data"]["start"], r["data"]["end"]), ({"start": 9.0, "end": 12.0, "seconds": 3.0}, 9.15, 11.85))
        self.assertEqual((r["data"]["threshold"]["value"], r["data"]["threshold"]["provenance"], r["data"]["margin"]["value"]), (2.0, "DEFAULT", 0.15))
        sil = next(e for e in d["timeline"]["events"] if e["type"] == "AUDIO_SILENCE" and e["range"]["start"] == 9.0)
        self.assertEqual(sil["range"], {"start": 9.0, "end": 12.0}, "the measured silence event is untouched")
        self.assertIn(sil["id"], r["evidence"]); self.assertTrue({r["data"]["before"], r["data"]["after"]} <= {i["id"] for i in iv})
        self.assertNotIn("speech_silence_conflict", infs, "no speech overlaps a measured silence in this fixture")
        # the existing internal_silence_candidate inference for the same pause still exists (inference is additive); the decision layer emits one decision per pause
        self.assertTrue(any(i["kind"] == "internal_silence_candidate" and i["data"]["start"] == 9.0 for i in d["analysis"]["inferences"]))
        self.assertEqual([x["subject"] for x in d["decisions"] if x["subject"].startswith("silence.internal")], ["silence.internal.9.000-12.000"], "one decision per pause: the candidate replaces the keep")
        blob = json.dumps(d["analysis"]["inferences"])
        for bad in ("speaker_name", "camera", "who is speaking", "ffmpeg -", "argv", "cut.py"):   # tool sources ("ffmpeg-skill/silence@…") are provenance, not commands
            self.assertNotIn(bad, blob)
        self.assertNotRegex(blob, r'"speaker_id": "')
        # merging: two segments closer than the merge gap form one logical interval; farther apart stay separate
        os.environ["FAKE_TS_SEGMENTS"] = json.dumps([[3.5, 5.0, "a"], [5.3, 8.8, "b"], [12.3, 13.5, "c"]])
        svc2, ir2 = self._plan(self._service())
        iv2 = sorted([i for i in ir2.doc["analysis"]["inferences"] if i["kind"] == "speech_interval"], key=lambda i: i["data"]["start"])
        self.assertEqual([(i["data"]["start"], i["data"]["end"], i["data"]["segments"]) for i in iv2], [(3.5, 8.8, 2), (12.3, 13.5, 1)])
        # no speech events → no speech inference, and the existing internal-silence behaviour is unchanged (keep, AUTO)
        svc3 = self._service(transcription=False)
        ir3 = svc3.plan([self.src], "youtube")
        kinds = {i["kind"] for i in ir3.doc["analysis"]["inferences"]}
        self.assertFalse(kinds & {"speech_interval", "speech_activity", "internal_silence_removable", "speech_silence_conflict"})
        internal = [x for x in ir3.doc["decisions"] if x["subject"].startswith("silence.internal")]
        self.assertEqual([(x["subject"], x["decision"], x["approval"]) for x in internal], [("silence.internal", "keep", "AUTO")])
        # a SpeechEvent carrying a speaker id is refused outright (speaker identification is not part of this system)
        from video_agent.agent.speech_inference import infer_speech
        from video_agent.policy.rules import resolve_rules
        _, _, an = svc.analyze([self.src], "youtube", kinds=["transcript"], params={"language": "ja"})
        next(e for e in an.timeline.events if e.type == "SPEECH").metadata["speaker_id"] = "spk_1"
        with self.assertRaises(ValueError):
            infer_speech(an, resolve_rules([]))

    # 3-4: silence / speech temporal structure incl. a conflict (recognised speech inside a measured silence) → recorded, trims need CONFIRM
    def test_silence_speech_conflict_is_recorded_not_corrected(self):
        os.environ["FAKE_TS_SEGMENTS"] = json.dumps([[1.0, 8.8, "a"], [12.3, 13.5, "b"]])   # speech starts inside the 0-3 s measured silence
        svc, ir = self._plan()
        d = ir.doc
        conf = [i for i in d["analysis"]["inferences"] if i["kind"] == "speech_silence_conflict"]
        self.assertEqual(len(conf), 1)
        self.assertEqual((conf[0]["data"]["silence"], conf[0]["data"]["overlap_seconds"]), ({"start": 0.0, "end": 3.0}, 2.0))
        sil = next(e for e in d["timeline"]["events"] if e["type"] == "AUDIO_SILENCE" and e["range"]["start"] == 0.0)
        self.assertEqual(sil["range"]["end"], 3.0, "the silence observation / event is not changed by the conflict")
        lead = next(x for x in d["decisions"] if x["subject"] == "silence.leading")
        self.assertEqual((lead["approval"], lead["risk"]), ("CONFIRM", "MEDIUM"), "a disputed trim is never AUTO")
        self.assertIn(conf[0]["id"], lead["evidence"])
        self.assertEqual(d["plan"]["status"], "REVIEW")
        keep_dec = [x for x in d["decisions"] if x["subject"].startswith("silence.conflict.")]
        self.assertEqual([(x["decision"], x["approval"]) for x in keep_dec], [("keep", "AUTO")])
        self.assertEqual(svc.validate(ir).errors, [])

    # 8-9, 13-15: Inference → Decision → ProductionPlan → IR, traceable; approval never auto; rejected / blocked never executable
    def test_decision_plan_ir_traceability_and_approval(self):
        from video_agent.agent.production_plan import executable_steps, explain_step
        svc, ir = self._plan()
        d = ir.doc
        cand = [x for x in d["decisions"] if x["subject"].startswith("silence.internal.")]
        self.assertEqual(len(cand), 1)
        c = cand[0]
        self.assertEqual((c["subject"], c["approval"], c["risk"], c["status"], c["provenance"]), ("silence.internal.9.000-12.000", "CONFIRM", "MEDIUM", "PROPOSED", "INFERRED"))
        self.assertTrue(c["decision"].startswith("remove 9.150-11.850s"))
        rem = next(i for i in d["analysis"]["inferences"] if i["kind"] == "internal_silence_removable")
        self.assertIn(rem["id"], c["evidence"])
        cont = next(x for x in d["decisions"] if x["subject"] == "speech.continuity")
        self.assertEqual((cont["decision"], cont["approval"], cont["risk"]), ("keep all 2 speech interval(s)", "AUTO", "LOW"))
        self.assertNotIn("speech.continuity", json.dumps(d["plan"]["steps"]), "continuity is a decision, not a step")
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "silence_cleanup")
        self.assertEqual(step["params"]["keep"], [[2.85, 9.15], [11.85, 13.85]], "the trim keeps speech and cuts the confirmed-pending pause; ranges come from decisions only")
        self.assertEqual(step["params"]["removed"], [[0.0, 2.85], [13.85, 16.0], [9.15, 11.85]])
        self.assertIn(c["id"], step["decision_ids"])
        self.assertEqual(step["status"], "PROPOSED"); self.assertEqual(d["plan"]["status"], "REVIEW")
        self.assertNotIn(step["id"], executable_steps(d), "the trim does not execute while the candidate awaits confirmation (other AUTO steps keep partial-approval semantics)")
        op = d["video"]["operations"][0]
        self.assertEqual((op["type"], op["keep"]), ("video.trim", [[2.85, 9.15], [11.85, 13.85]]))
        self.assertIn(c["id"], op["decision_ids"])
        rep = svc.validate(ir)
        self.assertEqual(rep.errors, [], rep.errors)
        self.assertTrue(any("needs confirmation" in w for w in rep.warnings))
        # evidence chain: step → decision → inference(removable) → silence event + speech_interval inferences → SPEECH events → transcript observation
        info = explain_step(d, step["id"])
        kinds = [(r["kind"], r.get("detail") or "") for r in info["chain"]]
        self.assertTrue(any(k == "decision" and "remove 9.150" in det for k, det in kinds))
        self.assertTrue(any(k == "inference" and "candidate for removal" in det for k, det in kinds))
        self.assertTrue(any(k == "inference" and "speech from" in det for k, det in kinds))
        self.assertTrue(any(k == "event" and "SpeechEvent/speech" in det for k, det in kinds))
        self.assertTrue(any(k == "event" and "AudioEvent/silence" in det for k, det in kinds))
        self.assertTrue(any(k == "observation" and det == "transcript" for k, det in kinds))
        self.assertTrue(all(r.get("provenance") != "AI_GENERATED" for r in info["chain"]))
        ir_path = str(Path(self.tmp) / "p.json")
        save_ir(ir, ir_path)
        # approve → APPROVED and executable; the plan content (hash) is unchanged by the review
        h = ir.plan_hash()
        svc.approve(load_ir(ir_path), ir_path, [c["id"]])
        ir2 = load_ir(ir_path)
        self.assertEqual((ir2.doc["plan"]["status"], ir2.plan_hash()), ("APPROVED", h))
        self.assertIn(step["id"], executable_steps(ir2.doc))
        out = svc.render(ir2, ir_path)
        self.assertEqual(out["status"], "COMPLETED", out.get("execution"))
        cut = next(op for op in out["execution"]["results"] if op["tool"] == "ffmpeg-skill/cut")
        self.assertTrue(cut["ok"])
        fake = next(a for a in svc.adapter([]).adapters if isinstance(a, FakeAdapter))
        cut_op = next(o for o in fake.calls if o.tool == "ffmpeg-skill/cut")
        self.assertEqual(cut_op.args.get("segments"), "2.850-9.150,11.850-13.850", "the compiler lowers the decided ranges; nothing else reaches the tool")
        self.assertEqual(sorted(cut_op.args), ["input", "output", "segments"])
        # reject → REJECTED, never executable; revise drops the candidate and keeps the speech
        ir3 = self._plan()[1]
        c3 = next(x for x in ir3.doc["decisions"] if x["subject"].startswith("silence.internal."))
        p3 = str(Path(self.tmp) / "r.json"); save_ir(ir3, p3)
        svc.reject(load_ir(p3), p3, [c3["id"]], reason="keep the pause")
        ir3r = load_ir(p3)
        self.assertEqual(ir3r.doc["plan"]["status"], "REJECTED")
        self.assertNotIn(next(s for s in ir3r.doc["plan"]["steps"] if s["skill"] == "silence_cleanup")["id"], executable_steps(ir3r.doc))
        self.assertEqual(svc.render(ir3r, p3)["status"], "BLOCKED")
        svc.revise(load_ir(p3), p3)
        v2 = load_ir(p3)
        self.assertEqual(v2.version, 2)
        self.assertFalse([x for x in v2.doc["decisions"] if x["subject"].startswith("silence.internal.") and x["status"] != "REJECTED"], "the rejected candidate is not proposed again")
        step2 = next(s for s in v2.doc["plan"]["steps"] if s["skill"] == "silence_cleanup")
        self.assertEqual(step2["params"]["keep"], [[2.85, 13.85]], "without the candidate the trim is the lead / tail trim only")
        self.assertTrue(any(x["subject"] == "speech.continuity" for x in v2.doc["decisions"]))
        # BLOCK policy → BLOCKED decision, plan BLOCKED, no execution
        from video_agent.policy.rules import Rule
        svc_b = self._service()
        svc_b.registry  # registry untouched; the policy comes from a request-scope constraint
        ir_b = svc_b.plan([self.src], "youtube", kinds=["transcript"], params={"language": "ja"}, user_requirements={"analysis.strategy": "FULL"})
        self.assertEqual(ir_b.doc["plan"]["status"], "REVIEW")   # default policy: CONFIRM

    # 10-12, 16-17: no event → command / tool path; no arbitrary command or path; determinism / resume; silencedetect issue untouched
    def test_boundaries_and_determinism(self):
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        import ast
        text = (root / "agent" / "speech_inference.py").read_text(encoding="utf-8")
        modules = [n.module or "" for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Import) for a in n.names]
        for m in modules:
            for bad in ("subprocess", "tools", "execution", "providers", "ffmpeg", "transcription_skill", "shutil", "pathlib"):
                self.assertNotIn(bad, m, modules)
            self.assertNotEqual(m, "os", modules)
        code = text.split('"""', 2)[2]   # module docstring aside: the code never mentions commands, tools or speakers
        for bad in ("argv", "command", "shell", "subprocess", "ffmpeg", "cut.py", "Operation(", "ToolRouter", "adapter", "speaker_name", "diariz"):
            self.assertNotIn(bad, code, bad)
        for rel in ("agent/decision.py", "agent/planner.py", "agent/production_plan.py"):
            t = (root / rel).read_text(encoding="utf-8")
            for bad in ("SPEECH", "speaker_id", "subprocess", "ffmpeg -", "cut.py", "transcription_skill"):
                self.assertNotIn(bad, t, f"{rel}: {bad}")
        svc, ir = self._plan()
        d = ir.doc
        from video_agent.media.analysis import leak_scan
        self.assertEqual(leak_scan({"inferences": d["analysis"]["inferences"], "decisions": d["decisions"], "plan": d["plan"]}), [])
        blob = json.dumps({"decisions": d["decisions"], "plan": d["plan"], "video": d["video"]})
        self.assertNotIn(self.src, blob, "no filesystem path in decisions / plan (assets are referenced by id)")
        self.assertNotRegex(blob, r"(^|[\s\"])/(usr|bin|etc|tmp)/")
        # determinism: the same evidence yields the same plan shape; a second plan is byte-equal in plan content
        svc2, ir2 = self._plan()
        same = lambda x: [(s["skill"], s["params"].get("keep"), s["params"].get("removed")) for s in x.doc["plan"]["steps"]]  # noqa: E731
        self.assertEqual(same(ir), same(ir2))
        self.assertEqual(sorted(x["subject"] for x in d["decisions"]), sorted(x["subject"] for x in ir2.doc["decisions"]))
        # resume / idempotency: the compiled operation id depends on plan content, so approving and rendering twice reuses the cut
        ir_path = str(Path(self.tmp) / "i.json"); save_ir(ir, ir_path)
        svc.approve(load_ir(ir_path), ir_path, ["all"])
        out1 = svc.render(load_ir(ir_path), ir_path)
        self.assertEqual(out1["status"], "COMPLETED")
        out2 = svc.render(load_ir(ir_path), ir_path, resume=out1["job"]["id"])
        self.assertEqual(out2["status"], "COMPLETED")
        self.assertTrue(out2["execution"]["reused"], "resume reuses the completed cut instead of re-running it")
        # the known silencedetect end > duration issue is not "fixed" here: an over-long silence event still fails IR validation
        from video_agent.project import validate_ir
        bad = json.loads(json.dumps(d))
        sil = next(e for e in bad["timeline"]["events"] if e["type"] == "AUDIO_SILENCE" and e["range"]["start"] == 13.7)
        sil["range"]["end"] = 16.5
        ir_bad = load_ir(ir_path); ir_bad.doc = bad
        self.assertTrue(any("exceeds asset duration" in e for e in validate_ir(ir_bad).errors), "still reported, not silently clamped")


class ProductionContextTests(unittest.TestCase):
    """PR #15: ProductionContext (situation understanding) and generic deterministic inference over any event type (ADR-026).
    Fixture: FakeAdapter silences 0-3 / 9-12 / 13.7-end + fake transcript speech 3.5-8.8 / 12.3-13.5 (same as PR #14)."""

    FAKE = str(Path(__file__).resolve().parent / "fake_transcription.py")
    SEGMENTS = json.dumps([[3.5, 8.8, "本日の講演を始めます"], [12.3, 13.5, "以上です"]])
    SILENCES = [[0.0, 3.0], [9.0, 12.0], [13.7, None]]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        os.environ["FAKE_TS_SEGMENTS"] = self.SEGMENTS
        for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_TS_SEGMENTS", "FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    def _service(self, silences=None, transcription=True, **fake):
        from video_agent.tools import ToolRouter
        from video_agent.tools.transcription import TranscriptionAdapter, TranscriptionSkill
        adapters = [FakeAdapter(silences=silences if silences is not None else self.SILENCES, **fake)]
        if transcription:
            adapters.append(TranscriptionAdapter(TranscriptionSkill([sys.executable, self.FAKE], None, {}), workspace=str(Path(self.tmp) / "ws" / "cache" / "transcription")))
        return make_service(self.tmp, caps=FakeCaps(extra=["transcription"]), adapter=ToolRouter(adapters))

    def _analysis(self, svc=None):
        svc = svc or self._service()
        _, _, an = svc.analyze([self.src], "youtube", kinds=["transcript"], params={"language": "ja"})
        return svc, an

    # 1-6: contexts from several event types; scope, references, provenance, asset identity, determinism
    def test_context_construction_references_and_determinism(self):
        from video_agent.context import ProductionContext, build_contexts, contexts_at, contexts_between, validate_context
        svc, an = self._analysis()
        ctxs = build_contexts(an.timeline.events, an.assets, an.observations, [])
        self.assertTrue(len(ctxs) >= 8, [c.scope for c in ctxs])
        tl = f"asset:{an.assets[0].id}"
        self.assertTrue(all(c.timeline_id == tl and c.asset_ids == [an.assets[0].id] for c in ctxs), "every context names the asset it describes")
        # contiguous cover of the asset from 0 to its duration, in order, no overlap, timestamps exactly the events' own
        bounds = [(c.scope["start"], c.scope["end"]) for c in ctxs]
        self.assertEqual(bounds[0][0], 0.0); self.assertEqual(bounds[-1][1], 16.0)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(bounds, bounds[1:])))
        event_points = {p for e in an.timeline.events if e.event_type != "UserDecisionEvent" for p in (e.range["start"], e.range["end"]) if p is not None}
        self.assertTrue({b for pair in bounds for b in pair} <= event_points | {0.0, 16.0}, "boundaries come from the events, never from a heuristic")
        # the situation while speech is recognised inside audio activity: three event kinds active at once
        at = contexts_at(ctxs, 5.0)
        self.assertEqual(len(at), 1)
        c = at[0]
        self.assertEqual(c.signature, "AudioEvent/active+AudioEvent/loudness+SpeechEvent/speech")
        self.assertEqual((c.scope["start"], c.scope["end"]), (3.5, 8.8))
        sp = next(e for e in an.timeline.events if e.type == "SPEECH" and e.range["start"] == 3.5)
        self.assertIn(sp.id, c.event_ids)
        track = next(t for t in c.tracks if t["event_type"] == "SpeechEvent")
        self.assertEqual((track["event_ids"], track["sources"], track["provenance"]), ([sp.id], [sp.source], ["OBSERVED"]))
        transcript = next(o for o in an.observations if o.kind == "transcript")
        self.assertIn(transcript.id, c.observation_ids, "observation provenance travels with the context")
        self.assertTrue(all(o in {x.id for x in an.observations} for o in c.observation_ids))
        self.assertEqual(c.provenance, "DERIVED"); self.assertEqual(c.generator, "context_builder@1.0")
        # the pause between the two speech intervals: silence measured, no speech
        pause = contexts_at(ctxs, 10.0)[0]
        self.assertEqual(pause.signature, "AudioEvent/active+AudioEvent/loudness+AudioEvent/silence")
        self.assertEqual((pause.scope["start"], pause.scope["end"]), (9.0, 12.0))
        self.assertEqual([(c.scope["start"], c.scope["end"]) for c in contexts_between(ctxs, 8.0, 12.5)], [(3.5, 8.8), (8.8, 9.0), (9.0, 12.0), (12.0, 12.3), (12.3, 13.5)])
        # deterministic: same events → same contexts and ids; a second build is identical
        again = build_contexts(an.timeline.events, an.assets, an.observations, [])
        strip = lambda c: {k: v for k, v in c.to_dict().items() if k != "created_at"}   # the build timestamp is wall-clock (CI crossed a second boundary), not content
        self.assertEqual([strip(c) for c in ctxs], [strip(c) for c in again])
        self.assertEqual(c.id, ProductionContext.make_id(c.timeline_id, c.scope, c.event_ids))
        self.assertTrue(all(x.id.startswith("ctx_") for x in ctxs))
        # validation: references must exist, ids must match content, scope inside the asset
        ev = {e.id: e for e in an.timeline.events}
        durs = {an.assets[0].id: 16.0}
        obs_ids = {o.id for o in an.observations}
        self.assertEqual(validate_context(c, ev, durs, obs_ids, set()), [])
        bad = ProductionContext.from_dict(c.to_dict()); bad.scope = {"start": 3.5, "end": 3.4}
        self.assertTrue(any("end > start" in e or "invalid scope" in e for e in validate_context(bad, ev, durs, obs_ids, set())))
        bad = ProductionContext.from_dict(c.to_dict()); bad.event_ids = bad.event_ids + ["evt_nope"]
        self.assertTrue(any("unknown event" in e for e in validate_context(bad, ev, durs, obs_ids, set())))
        bad = ProductionContext.from_dict(c.to_dict()); bad.scope = {"start": 3.5, "end": 20.0}
        self.assertTrue(any("exceeds asset" in e for e in validate_context(bad, ev, durs, obs_ids, set())))
        bad = ProductionContext.from_dict(c.to_dict()); bad.id = "ctx_edited"
        self.assertTrue(any("does not match" in e for e in validate_context(bad, ev, durs, obs_ids, set())))
        # a user decision is review history, not a situation; without any situation event there is no context
        self.assertEqual(build_contexts([], an.assets, [], []), [])

    # 7-12: generic inference from contexts: evidence, timestamps kept, conflicts kept, no speaker / intent semantics
    def test_generic_inference_from_contexts(self):
        from video_agent.context import GENERIC_KINDS, build_contexts, infer_from_contexts
        svc, an = self._analysis()
        ctxs = build_contexts(an.timeline.events, an.assets, an.observations, [])
        ev = {e.id: e for e in an.timeline.events}
        infs = infer_from_contexts(ctxs, ev, {an.assets[0].id: 16.0})
        self.assertTrue(infs)
        self.assertTrue(all(i.kind in GENERIC_KINDS and i.provenance == "INFERRED" and i.evidence and i.data["generator"] == "context_inference@1.0" for i in infs))
        self.assertTrue(all(all(x in ev for x in i.evidence) for i in infs), "every piece of evidence is an existing event")
        by = {}
        for i in infs:
            by.setdefault(i.kind, []).append(i)
        act = {(i.data["event_type"], i.data["subtype"]): i for i in by["source_activity"]}
        self.assertEqual(act[("SpeechEvent", "speech")].data["intervals"], [[3.5, 8.8], [12.3, 13.5]], "intervals are the events' own timestamps")
        self.assertEqual(act[("AudioEvent", "silence")].data["intervals"], [[0.0, 3.0], [9.0, 12.0], [13.7, 16.0]])
        self.assertNotIn(("AudioEvent", "loudness"), act, "a whole-programme measurement says nothing about time")
        inact = {(i.data["event_type"], i.data["subtype"]): i for i in by["source_inactivity"]}
        self.assertEqual(inact[("SpeechEvent", "speech")].data["intervals"], [[0.0, 3.5], [8.8, 12.3], [13.5, 16.0]])
        self.assertTrue(all(cid in {c.id for c in ctxs} for i in infs for cid in i.data.get("context_ids", [])), "context references resolve")
        trans = sorted(by["transition"], key=lambda i: i.data["at"])
        self.assertEqual([i.data["at"] for i in trans], [2.85, 3.0, 3.5, 8.8, 9.0, 12.0, 12.3, 13.5, 13.7, 13.85])
        self.assertTrue(all(i.data["from_context"] in {c.id for c in ctxs} and i.data["to_context"] in {c.id for c in ctxs} for i in trans))
        self.assertNotIn("conflict", by, "silence and speech do not overlap in this fixture")
        # a conflict is recorded, never resolved: both events stay, neither timestamp changes, no preference
        os.environ["FAKE_TS_SEGMENTS"] = json.dumps([[1.0, 8.8, "a"], [12.3, 13.5, "b"]])
        svc2, an2 = self._analysis(self._service())
        ctxs2 = build_contexts(an2.timeline.events, an2.assets, an2.observations, [])
        infs2 = infer_from_contexts(ctxs2, {e.id: e for e in an2.timeline.events}, {an2.assets[0].id: 16.0})
        conf = [i for i in infs2 if i.kind == "conflict"]
        self.assertEqual(len(conf), 1)
        self.assertEqual((conf[0].data["codes"], conf[0].data["overlap"]), (["AUDIO_SILENCE", "SPEECH"], [1.0, 3.0]))
        sil = next(e for e in an2.timeline.events if e.type == "AUDIO_SILENCE" and e.range["start"] == 0.0)
        spk = next(e for e in an2.timeline.events if e.type == "SPEECH" and e.range["start"] == 1.0)
        self.assertEqual(sorted(conf[0].evidence), sorted([sil.id, spk.id]))
        self.assertEqual((sil.range["end"], spk.range["start"]), (3.0, 1.0), "timestamps untouched")
        self.assertIn("neither is preferred", conf[0].statement, "the conflict is recorded, not resolved")
        blob = json.dumps([i.to_dict() for i in infs + infs2])
        for bad in ("speaker_id\": \"", "speaker_name", "camera", "slide", "should", "cut ", "remove", "use source", "argv", "ffmpeg -"):
            self.assertNotIn(bad, blob, bad)
        # no situation events → no generic inference
        self.assertEqual(infer_from_contexts([], {}, {}), [])

    # 13-19: architecture boundaries — no event / context / inference → step, tool or command path; no AI; no paths
    def test_boundaries_static_and_dynamic(self):
        import ast
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        for rel in ("context/model.py", "context/builder.py", "context/inference.py"):
            text = (root / rel).read_text(encoding="utf-8")
            tree = ast.parse(text)
            mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
            for m in mods:
                for bad in ("subprocess", "tools", "execution", "providers", "ai_reasoning", "planner", "decision", "compiler", "shutil", "pathlib", "socket", "http"):
                    self.assertNotIn(bad, m, (rel, mods))
                self.assertNotEqual(m, "os", (rel, mods))
            code = text.split('"""', 2)[2]
            for bad in ("argv", "shell", "subprocess", "ffmpeg", "Operation(", "ProductionStep", "Decision(", "camera", "slide", "speaker", "open(", "Path("):
                self.assertNotIn(bad, code, (rel, bad))
        for rel in ("agent/planner.py", "agent/production_plan.py", "execution/compiler.py", "execution/executor.py"):
            t = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("ProductionContext", t, f"{rel}: contexts never reach the plan / compiler / executor")
            self.assertNotIn("build_contexts", t)
        svc, ir = self._service(), None
        ir = svc.plan([self.src], "youtube", kinds=["transcript"], params={"language": "ja"})
        d = ir.doc
        self.assertTrue(d["analysis"]["contexts"])
        blob = json.dumps({"plan": d["plan"], "video": d["video"], "audio": d["audio"], "delivery": d["delivery"]})
        for bad in ("ctx_", "context", "SPEECH", "transition", "source_activity", "argv"):
            self.assertNotIn(bad, blob, f"{bad!r} reached the plan / operations")
        from video_agent.media.analysis import leak_scan
        self.assertEqual(leak_scan({"contexts": d["analysis"]["contexts"], "inferences": d["analysis"]["inferences"]}), [])
        self.assertNotIn(self.src, json.dumps(d["analysis"]["contexts"]), "no filesystem path in a context")
        self.assertEqual(d["provenance"]["ai_calls"], [], "no AI provider is consulted")
        self.assertTrue(all(i["provenance"] != "AI_GENERATED" for i in d["analysis"]["inferences"]))
        # generic inferences never become decisions or steps by themselves: the decision set is PR #14's
        subjects = sorted({x["subject"].split(".")[0] for x in d["decisions"]})
        self.assertEqual(subjects, ["audio", "delivery", "silence", "speech"])
        self.assertFalse([x for x in d["decisions"] if any(i["id"] in x["evidence"] for i in d["analysis"]["inferences"] if i["kind"] in ("source_activity", "source_inactivity", "transition"))],
                         "situation inferences inform, they do not decide")
        # an AI inference must never be recorded as OBSERVED / an event: the validator refuses it
        from video_agent.project import validate_ir
        bad = json.loads(json.dumps(d))
        bad["analysis"]["inferences"].append({"kind": "ai_recommendation:silence_cleanup", "asset_id": list(bad["assets"])[0], "statement": "x", "confidence": 0.5,
                                              "evidence": [bad["analysis"]["observations"][0]["id"]], "data": {}, "provenance": "OBSERVED", "id": "inf_ai_bad"})
        p = str(Path(self.tmp) / "bad.json"); Path(p).write_text(json.dumps(bad), encoding="utf-8"); ir_bad = load_ir(p)
        self.assertTrue(any("AI_GENERATED" in e for e in validate_ir(ir_bad).errors))

    # 20-24: provenance chain observation → event → context → inference → decision → step; explain; regression on review flow
    def test_provenance_chain_explain_and_regression(self):
        from video_agent.agent.production_plan import explain_step
        svc = self._service()
        ir = svc.plan([self.src], "youtube", kinds=["transcript"], params={"language": "ja"})
        d = ir.doc
        self.assertEqual(svc.validate(ir).errors, [])
        ctxs = d["analysis"]["contexts"]
        transcript = next(o for o in d["analysis"]["observations"] if o["kind"] == "transcript")
        # observation → event → context: explain_observation ends with the contexts its events take part in
        info = Service.explain_observation(d, transcript["id"])
        ctx_rows = [r for r in info["chain"] if r["kind"] == "context"]
        self.assertEqual(len(ctx_rows), 2, "each SpeechEvent lives in exactly one situation here")
        self.assertTrue(all(r["provenance"] == "DERIVED" for r in ctx_rows))
        # context → events → observations, and the inferences / decisions resting on it
        pause = next(c for c in ctxs if c["scope"]["start"] == 9.0 and c["scope"]["end"] == 12.0)
        info = Service.explain_context(d, pause["id"])
        kinds = [r["kind"] for r in info["chain"]]
        self.assertEqual(kinds[0], "context")
        self.assertIn("track", kinds); self.assertIn("event", kinds); self.assertIn("observation", kinds); self.assertIn("inference", kinds); self.assertIn("decision", kinds)
        self.assertTrue(any(r["kind"] == "decision" and r["id"].startswith("dec_") and "silence.internal." in r["detail"] for r in info["chain"]), "the removal candidate rests on this situation")
        self.assertTrue(any(r["kind"] == "inference" and r.get("generator") == "context_inference@1.0" for r in info["chain"]))
        self.assertIn("never becomes a step", info["boundary"])
        with self.assertRaises(KeyError):
            Service.explain_context(d, "ctx_nope")
        # step → decision → inference → contexts (via data) → events → observation
        trim = next(s for s in d["plan"]["steps"] if s["skill"] == "silence_cleanup")
        chain = explain_step(d, trim["id"])["chain"]
        self.assertTrue(any(r["kind"] == "observation" and r["detail"] == "transcript" for r in chain))
        self.assertTrue(any(r["kind"] == "event" and "AudioEvent/silence" in r["detail"] for r in chain))
        # contexts are valid IR content and survive the review flow: approve, reject → revise (v2 rebuilds its own contexts)
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        cand = next(x for x in d["decisions"] if x["subject"].startswith("silence.internal."))
        svc.reject(load_ir(p), p, [cand["id"]], reason="keep it")
        svc.revise(load_ir(p), p)
        v2 = load_ir(p)
        self.assertEqual(v2.version, 2)
        self.assertEqual(svc.validate(v2).errors, [], svc.validate(v2).errors)
        self.assertTrue(v2.doc["analysis"]["contexts"])
        self.assertEqual({c["id"] for c in v2.doc["analysis"]["contexts"]}, {c["id"] for c in ctxs}, "same events → same situations across versions")
        self.assertTrue(all(i in {x["id"] for x in v2.doc["analysis"]["inferences"]} for c in v2.doc["analysis"]["contexts"] for i in c["inference_ids"]))
        svc.approve(load_ir(p), p, ["all"])
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "COMPLETED", out.get("execution"))
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"])
        self.assertEqual(out2["status"], "COMPLETED"); self.assertTrue(out2["execution"]["reused"])
        # a context that cites a missing inference or event is refused by the validator (nothing is silently repaired)
        bad = json.loads(json.dumps(d))
        bad["analysis"]["contexts"][0]["inference_ids"] = ["inf_missing"]
        pb = str(Path(self.tmp) / "badctx.json"); Path(pb).write_text(json.dumps(bad), encoding="utf-8")
        from video_agent.project import validate_ir
        self.assertTrue(any("unknown inference" in e for e in validate_ir(load_ir(pb)).errors))
        # CLI: context listing, --at, and explain --context
        import subprocess
        env = dict(os.environ, VIDEO_AGENT_WORKSPACE=self.tmp)
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "context", p, "--at", "10"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("AudioEvent/silence", r.stdout); self.assertIn("9.000-  12.000", r.stdout)
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "explain", p, "--context", pause["id"]], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("context", r.stdout); self.assertIn("never becomes a step", r.stdout)


class ProductionDecisionEngineTests(unittest.TestCase):
    """PR #16: generic Decision Engine — Inference + Policy / Preference / Constraint + Intent + Risk → Decision. Evidence is
    mandatory, approvals come from policy with a safe default and recorded provenance, BLOCK / REJECTED never execute, the
    basis of every decision is recorded and explainable, PR #14 speech decisions run unchanged through the same engine."""

    FAKE = str(Path(__file__).resolve().parent / "fake_transcription.py")
    SEGMENTS = json.dumps([[3.5, 8.8, "本日の講演を始めます"], [12.3, 13.5, "以上です"]])
    SILENCES = [[0.0, 3.0], [9.0, 12.0], [13.7, None]]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        os.environ["FAKE_TS_SEGMENTS"] = self.SEGMENTS
        for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_TS_SEGMENTS", "FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)

    # ---- helpers
    def _rules(self, *rules):
        return resolve_rules(list(rules))

    def _engine(self, rules=None, intent=None, known=None, reqs=None):
        from video_agent.agent.decision_engine import DecisionEngine
        from video_agent.models import Intent
        return DecisionEngine(rules or self._rules(), intent or Intent(primary="clean_only", secondary=["cleanup_silence"]), known or {}, reqs or [])

    def _service(self, silences=None, transcription=False, **fake):
        from video_agent.tools import ToolRouter
        from video_agent.tools.transcription import TranscriptionAdapter, TranscriptionSkill
        adapters = [FakeAdapter(silences=silences if silences is not None else self.SILENCES, **fake)]
        if transcription:
            adapters.append(TranscriptionAdapter(TranscriptionSkill([sys.executable, self.FAKE], None, {}), workspace=str(Path(self.tmp) / "ws" / "cache" / "transcription")))
        return make_service(self.tmp, caps=FakeCaps(extra=["transcription"]), adapter=ToolRouter(adapters))

    def _speech_plan(self, profile="youtube", **kw):
        svc = self._service(transcription=True)
        return svc, svc.plan([self.src], profile, kinds=["transcript"], params={"language": "ja"}, **kw)

    # 1-4: policy resolution with provenance (USER / PROFILE / SYSTEM / DEFAULT), precedence untouched
    def test_setting_resolution_records_provenance_without_changing_precedence(self):
        from video_agent.agent.decision_engine import resolve_setting
        rs = self._rules(Rule("sys.k", "POLICY", "GLOBAL", "k.sys", 1, "system"), Rule("prof.k", "POLICY", "PROFILE", "k.prof", 2, "profile:x"),
                         Rule("req.k", "PREFERENCE", "REQUEST", "k.prof", 3, "request"))
        self.assertEqual(resolve_setting(rs, "k.sys", 0)["provenance"], "SYSTEM")
        got = resolve_setting(rs, "k.prof", 0)
        self.assertEqual((got["value"], got["provenance"], got["kind"], got["rule_id"], got["hard"]), (3, "USER", "PREFERENCE", "req.k", False), "REQUEST wins over PROFILE (existing precedence), reported as USER")
        d = resolve_setting(rs, "k.absent", 0.5)
        self.assertEqual((d["value"], d["provenance"], d["kind"], d["rule_id"]), (0.5, "DEFAULT", None, None), "an absent key is the explicit default the caller passed, marked DEFAULT")
        hard = self._rules(Rule("c", "CONSTRAINT", "PROFILE", "k", "CONFIRM", "profile:conference"), Rule("r", "PREFERENCE", "REQUEST", "k", "AUTO", "request"))
        self.assertEqual((resolve_setting(hard, "k", None)["value"], resolve_setting(hard, "k", None)["hard"], len(hard.conflicts)), ("CONFIRM", True, 1), "a CONSTRAINT is never overridden; the attempt is a conflict")

    # 5-10: approval resolution: AUTO / CONFIRM / BLOCK, unknown → CONFIRM, floor never lowers, BLOCK never lowered, explicit waiver not on constraints
    def test_approval_resolution_is_safe_by_default(self):
        from video_agent.agent.decision_engine import raise_approval, resolve_approval
        from video_agent.models import Requirement
        for value, want in (("AUTO", "AUTO"), ("CONFIRM", "CONFIRM"), ("BLOCK", "BLOCK"), ("BLOCK_UNLESS_EXPLICIT", "BLOCK"), ("MAYBE", "CONFIRM"), ("", "CONFIRM"), (None, "CONFIRM"), (1, "CONFIRM")):
            rs = self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", value, "profile:t"))
            got = resolve_approval(rs, "x.approval", "CONFIRM")
            self.assertEqual(got["approval"], want, value)
            if want == "CONFIRM" and value != "CONFIRM":
                self.assertTrue(any("safe default" in n for n in got["notes"]), value)
        self.assertEqual(resolve_approval(self._rules(), "x.approval", "AUTO")["setting"]["provenance"], "DEFAULT")
        self.assertEqual(resolve_approval(self._rules(), "x.approval", "CONFIRM")["approval"], "CONFIRM")
        with self.assertRaises(ValueError):
            resolve_approval(self._rules(), "x.approval", "YES")
        # floor raises, never lowers; raise_approval never lowers; BLOCK stays BLOCK
        rs = self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", "AUTO", "profile:t"))
        self.assertEqual(resolve_approval(rs, "x.approval", "AUTO", floor="CONFIRM")["approval"], "CONFIRM")
        got = resolve_approval(self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", "BLOCK", "t")), "x.approval", "AUTO", floor="CONFIRM")
        self.assertEqual(got["approval"], "BLOCK")
        got = resolve_approval(self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", "CONFIRM", "t")), "x.approval", "AUTO", floor="AUTO")
        self.assertEqual(got["approval"], "CONFIRM", "a lower floor never lowers")
        self.assertEqual(raise_approval({"approval": "CONFIRM", "setting": None, "notes": []}, "AUTO", "x")["approval"], "CONFIRM")
        self.assertEqual(raise_approval({"approval": "AUTO", "setting": None, "notes": []}, "CONFIRM", "speech overlaps")["notes"], ["raised AUTO → CONFIRM: speech overlaps"])
        # the explicit-request waiver (existing behaviour, eval 03) applies to a POLICY, never to a CONSTRAINT, never to BLOCK
        user = Requirement(key="edit.trim_leading_silence", value=True, provenance="USER", source="cli")
        pol = self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", "CONFIRM", "profile:conference"))
        self.assertEqual(resolve_approval(pol, "x.approval", "AUTO", explicit=user)["approval"], "AUTO")
        con = self._rules(Rule("c", "CONSTRAINT", "PROFILE", "x.approval", "CONFIRM", "profile:conference"))
        got = resolve_approval(con, "x.approval", "AUTO", explicit=user)
        self.assertEqual(got["approval"], "CONFIRM"); self.assertTrue(any("CONSTRAINT" in n for n in got["notes"]))
        self.assertEqual(resolve_approval(self._rules(Rule("p", "POLICY", "PROFILE", "x.approval", "BLOCK", "t")), "x.approval", "AUTO", explicit=user)["approval"], "BLOCK")
        default_req = Requirement(key="edit.trim_leading_silence", value="auto", provenance="DEFAULT", source="defaults")
        self.assertEqual(resolve_approval(pol, "x.approval", "AUTO", explicit=default_req)["approval"], "CONFIRM", "only a USER requirement waives")

    # 11-18: construction invariants — evidence mandatory, grounding, AI-only → REVIEW, vocabulary, BLOCK ⇔ BLOCKED, no executable material
    def test_engine_refuses_ungrounded_or_unsafe_decisions(self):
        from video_agent.agent.decision_engine import DECISION_TYPES, DecisionError
        from video_agent.models import Inference, Requirement
        inf = Inference(kind="leading_silence_unwanted", asset_id="a", statement="s", confidence=0.9, evidence=["obs_1"])
        ai = Inference(kind="ai_recommendation:silence_cleanup", asset_id="a", statement="AI says cut", confidence=0.9, evidence=["obs_1"], provenance="AI_GENERATED")
        user_req = Requirement(key="edit.trim_leading_silence", value=True, provenance="USER", source="cli")
        known = {"obs_1": "observation", inf.id: "inference", ai.id: "ai", user_req.id: "requirement", "pref": "rule"}   # "pref": a PREFERENCE rule id
        eng = self._engine(known=known, reqs=[user_req])
        base = dict(decision="trim 0-1s", reason="r", risk="LOW", approval="AUTO", confidence=0.9, provenance="INFERRED", params={"asset_id": "a", "start": 0.0, "end": 1.0})
        with self.assertRaisesRegex(DecisionError, "no evidence"):
            eng.decide(subject="silence.leading", type="REMOVE", evidence=[], **base)
        with self.assertRaisesRegex(DecisionError, "not an observation"):
            eng.decide(subject="silence.leading", type="REMOVE", evidence=["inf_unknown"], **base)
        with self.assertRaisesRegex(DecisionError, "preference, intent or AI output alone"):
            eng.decide(subject="silence.leading", type="REMOVE", evidence=["pref"], **base)   # preference-only
        with self.assertRaisesRegex(DecisionError, "preference, intent or AI output alone"):
            eng.decide(subject="silence.leading", type="REMOVE", evidence=[ai.id], **base)    # AI text only
        with self.assertRaisesRegex(DecisionError, "REVIEW item"):
            eng.decide(subject="x", type="KEEP", evidence=[ai.id], **base)                    # AI alone is not even a fact-backed keep
        with self.assertRaisesRegex(DecisionError, "type"):
            eng.decide(subject="x", type="CUT", evidence=[inf.id], **base)
        with self.assertRaisesRegex(DecisionError, "risk"):
            eng.decide(subject="x", type="REMOVE", evidence=[inf.id], **{**base, "risk": "NONE"})
        with self.assertRaisesRegex(DecisionError, "approval"):
            eng.decide(subject="x", type="REMOVE", evidence=[inf.id], **{**base, "approval": "YES"})
        with self.assertRaisesRegex(DecisionError, "status BLOCKED needs approval BLOCK"):
            eng.decide(subject="x", type="REMOVE", evidence=[inf.id], status="BLOCKED", **base)
        for bad in ({"command": "ffmpeg -i x"}, {"argv": ["-y"]}, {"shell": "rm -rf"}, {"api_key": "sk-abc"}, {"note": "bash -c 'x'"}):
            with self.assertRaisesRegex(DecisionError, "executable / credential"):
                eng.decide(subject="x", type="REMOVE", evidence=[inf.id], **{**base, "params": {"asset_id": "a", **bad}})
        self.assertEqual(eng.decisions, [], "nothing refused was recorded")
        # accepted: fact-backed REMOVE; requirement-backed DELIVER; BLOCK carries status BLOCKED; AI-only REVIEW is never executable and its params are scrubbed
        d = eng.decide(subject="silence.leading", type="REMOVE", evidence=[inf.id, "obs_1", inf.id], **base, requirements=[user_req], serves_intent="cleanup_silence")
        self.assertEqual((d.type, d.evidence, d.status, d.basis["evidence_classes"], d.basis["intent"]["served"]), ("REMOVE", [inf.id, "obs_1"], "PROPOSED", ["inference", "observation"], "cleanup_silence"))
        self.assertEqual(d.basis["requirements"][0]["provenance"], "USER")
        deliver = eng.decide(subject="delivery.web", type="DELIVER", evidence=[user_req.id], **{**base, "decision": "export preset 'youtube'"})
        self.assertEqual(deliver.basis["evidence_classes"], ["requirement"])
        b = eng.decide(subject="capability.x", type="BLOCK", evidence=["capability:ffmpeg"], **{**base, "decision": "BLOCK: skill x unavailable", "approval": "BLOCK", "risk": "HIGH"})
        self.assertEqual((b.status, b.approval, b.basis["evidence_classes"]), ("BLOCKED", "BLOCK", ["capability"]))
        r = eng.decide(subject="ai.silence_cleanup", type="REVIEW", evidence=[ai.id], **{**base, "decision": "review: AI recommends silence_cleanup", "approval": "CONFIRM", "risk": "MEDIUM",
                                                                                          "params": {"asset_id": "a", "executable": True, "ai_params": {"command": "ffmpeg -i in out", "ranges": [[0, 1]]}}})
        self.assertEqual(r.params["ai_params"], {"ranges": [[0, 1]]}, "AI-proposed command material is dropped, never interpreted")
        self.assertTrue(any("removed from proposed params" in n for n in r.basis["approval"]["notes"]))
        self.assertEqual(sorted(DECISION_TYPES), sorted(["KEEP", "REMOVE", "TRANSFORM", "DELIVER", "SKIP", "REVIEW", "BLOCK"]))

    # 19-23: decide() through the engine — every decision typed, grounded, with basis; policy provenance USER / PROFILE / DEFAULT; existing decisions unchanged
    def test_decisions_carry_type_basis_and_policy_provenance(self):
        from video_agent.agent.decision_engine import DECISION_TYPES, EXECUTABLE_TYPES
        svc = self._service()
        ir = svc.plan([self.src], "conference")
        d = ir.doc
        decs = {x["subject"]: x for x in d["decisions"]}
        for x in d["decisions"]:
            self.assertIn(x["type"], DECISION_TYPES, x["subject"])
            self.assertTrue(x["evidence"], x["subject"])
            self.assertEqual(x["basis"]["engine"], "decision_engine@1.0")
            self.assertEqual(x["basis"]["risk"], {"level": x["risk"], "independent_of_confidence": True})
            self.assertEqual(x["basis"]["approval"]["resolved"], x["approval"])
        lead = decs["silence.leading"]
        self.assertEqual((lead["type"], lead["approval"], lead["provenance"]), ("REMOVE", "CONFIRM", "INFERRED"))
        appr = lead["basis"]["approval"]
        self.assertEqual((appr["key"], appr["provenance"]), ("silence.leading.approval", "PROFILE"))
        setting = next(s for s in lead["basis"]["settings"] if s["key"] == "silence.leading.approval")
        self.assertEqual((setting["value"], setting["kind"], setting["rule_id"], setting["provenance"], setting["source"]), ("CONFIRM", "POLICY", "conf.silence.leading.approval", "PROFILE", "profile:conference"))
        self.assertEqual(next(s for s in lead["basis"]["settings"] if s["key"] == "silence.leading.min_seconds")["value"], 3.0)
        self.assertEqual(lead["basis"]["intent"], {"primary": "clean_and_deliver", "secondary": ["normalize_audio", "cleanup_silence"], "provenance": "SYSTEM", "served": "clean_and_deliver"})
        self.assertEqual([r["key"] for r in lead["basis"]["requirements"]], ["edit.trim_leading_silence"])
        loud = decs["audio.loudness"]
        self.assertEqual((loud["type"], loud["approval"], loud["basis"]["approval"]["provenance"]), ("TRANSFORM", "AUTO", "DEFAULT"), "no approval policy for loudness: explicit DEFAULT AUTO, recorded as such")
        self.assertEqual([(s["key"], s["provenance"]) for s in loud["basis"]["settings"]], [("audio.loudness.tolerance_lu", "PROFILE"), ("audio.loudness.approval", "DEFAULT")])
        self.assertEqual({r["key"]: r["provenance"] for r in loud["basis"]["requirements"]}, {"audio.normalize": "DEFAULT", "audio.loudness.target_lufs": "PROFILE", "audio.loudness.true_peak": "PROFILE"})
        self.assertEqual(decs["delivery.master"]["type"], "DELIVER"); self.assertEqual(decs["delivery.master"]["basis"]["evidence_classes"], ["requirement"])
        self.assertTrue(all(x["type"] in EXECUTABLE_TYPES for x in d["decisions"] if any(x["id"] in s["decision_ids"] for s in d["plan"]["steps"])))
        # a USER requirement changes the approval provenance to USER and waives CONFIRM (existing behaviour; recorded, not silent)
        ir_u = svc.plan([self.src], "conference", user_requirements={"edit.trim_leading_silence": True})
        du = {x["subject"]: x for x in ir_u.doc["decisions"]}
        self.assertEqual((du["silence.leading"]["approval"], du["silence.leading"]["provenance"]), ("AUTO", "USER"))
        self.assertTrue(any("CONFIRM waived" in n for n in du["silence.leading"]["basis"]["approval"]["notes"]))
        ir_t = svc.plan([self.src], "generic", user_requirements={"silence.trailing.approval": "CONFIRM"})
        dt = {x["subject"]: x for x in ir_t.doc["decisions"]}
        self.assertEqual((dt["silence.trailing"]["approval"], dt["silence.trailing"]["basis"]["approval"]["provenance"], dt["silence.trailing"]["basis"]["approval"]["key"]), ("CONFIRM", "USER", "silence.trailing.approval"))
        self.assertEqual((dt["silence.leading"]["approval"], dt["silence.leading"]["basis"]["approval"]["provenance"]), ("AUTO", "PROFILE"))
        # an unknown policy value never becomes AUTO
        ir_x = svc.plan([self.src], "generic", user_requirements={"silence.leading.approval": "whatever"})
        lx = next(x for x in ir_x.doc["decisions"] if x["subject"] == "silence.leading")
        self.assertEqual(lx["approval"], "CONFIRM"); self.assertTrue(any("safe default" in n for n in lx["basis"]["approval"]["notes"]))
        self.assertEqual(ir_x.doc["plan"]["status"], "REVIEW")
        # generic profile: AUTO from the profile (PROFILE), plan APPROVED as before
        ir_g = svc.plan([self.src], "generic")
        lg = next(x for x in ir_g.doc["decisions"] if x["subject"] == "silence.leading")
        self.assertEqual((lg["approval"], lg["basis"]["approval"]["provenance"], ir_g.doc["plan"]["status"]), ("AUTO", "PROFILE", "APPROVED"))

    # 24-27: confidence ≠ risk ≠ approval; conflicts → CONFIRM with reason; constraint vs request; BLOCK policy → nothing executes
    def test_risk_approval_conflicts_and_block(self):
        svc = self._service()
        # risk / approval come from policy and the kind of change, never from confidence: the same lead trim is AUTO on generic and
        # CONFIRM on conference with identical confidence; a 0.7-confidence removal candidate is MEDIUM / CONFIRM while a 0.5 keep is AUTO
        lg = next(x for x in svc.plan([self.src], "generic").doc["decisions"] if x["subject"] == "silence.leading")
        lc = next(x for x in svc.plan([self.src], "conference").doc["decisions"] if x["subject"] == "silence.leading")
        self.assertEqual(lg["confidence"], lc["confidence"])
        self.assertEqual((lg["risk"], lg["approval"], lc["risk"], lc["approval"]), ("LOW", "AUTO", "LOW", "CONFIRM"))
        # request tries to lower the conference CONSTRAINT silence.internal.approval: recorded conflict, decision CONFIRM with the reason, candidate stays CONFIRM
        svc2, ir2 = self._speech_plan("conference", user_requirements={"silence.internal.approval": "AUTO"})
        d2 = ir2.doc
        conflict = next(x for x in d2["decisions"] if x["subject"] == "policy.silence.internal.approval")
        self.assertEqual((conflict["type"], conflict["approval"], conflict["risk"], conflict["basis"]["evidence_classes"]), ("KEEP", "CONFIRM", "MEDIUM", ["rule"]))
        self.assertIn("never overridden silently", conflict["reason"])
        self.assertEqual(conflict["basis"]["settings"][0]["hard"], True)
        cand = [x for x in d2["decisions"] if x["subject"].startswith("silence.internal.")]
        self.assertEqual([(c["type"], c["approval"], c["basis"]["approval"]["provenance"]) for c in cand], [("REMOVE", "CONFIRM", "PROFILE")])
        # BLOCK policy: BLOCKED decision (status), plan BLOCKED, no execution even with approve all
        svc3, ir3 = self._speech_plan("youtube", user_requirements={"silence.internal.approval": "BLOCK"})
        c3 = next(x for x in ir3.doc["decisions"] if x["subject"].startswith("silence.internal."))
        self.assertEqual((c3["approval"], c3["status"], ir3.doc["plan"]["status"]), ("BLOCK", "BLOCKED", "BLOCKED"))
        p3 = str(Path(self.tmp) / "b.json"); save_ir(ir3, p3)
        out = svc3.render(load_ir(p3), p3, approve=["all"])
        self.assertEqual(out["status"], "BLOCKED"); self.assertFalse(out.get("execution"))
        self.assertEqual(svc3.validate(load_ir(p3)).errors, [], "a BLOCKED plan is valid IR, it just never executes")
        # policy AUTO on a candidate is floored to CONFIRM (never AUTO for a content-adjacent removal)
        svc4, ir4 = self._speech_plan("youtube", user_requirements={"silence.internal.approval": "AUTO"})
        c4 = next(x for x in ir4.doc["decisions"] if x["subject"].startswith("silence.internal."))
        self.assertEqual(c4["approval"], "CONFIRM"); self.assertTrue(any("floor" in n for n in c4["basis"]["approval"]["notes"]))

    # 28-29: PR #14 speech decisions unchanged through the engine; no loudness measurement → no loudness claim
    def test_speech_decisions_unchanged_and_no_claim_without_measurement(self):
        svc, ir = self._speech_plan()
        d = ir.doc
        by = {x["subject"]: x for x in d["decisions"]}
        self.assertEqual((by["speech.continuity"]["type"], by["speech.continuity"]["decision"], by["speech.continuity"]["approval"], by["speech.continuity"]["risk"]), ("KEEP", "keep all 2 speech interval(s)", "AUTO", "LOW"))
        cand = by["silence.internal.9.000-12.000"]
        self.assertEqual((cand["type"], cand["decision"], cand["approval"], cand["risk"], cand["status"]), ("REMOVE", "remove 9.150-11.850s (candidate)", "CONFIRM", "MEDIUM", "PROPOSED"))
        self.assertEqual({s["key"]: s["provenance"] for s in cand["basis"]["settings"]}, {"silence.internal.removable_min_seconds": "DEFAULT", "silence.margin_seconds": "DEFAULT", "silence.internal.approval": "PROFILE"})
        self.assertEqual(cand["basis"]["intent"]["served"], "clean_and_deliver")
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "silence_cleanup")
        self.assertEqual(step["params"]["keep"], [[2.85, 9.15], [11.85, 13.85]])
        self.assertEqual(d["plan"]["status"], "REVIEW")
        # no loudness observation (analysis failed): no "within tolerance" decision without evidence; the warning records the failure
        tmp_f = tempfile.mkdtemp()   # fresh workspace: no cached loudness observation from the plans above
        svc_f = make_service(tmp_f, adapter=FakeAdapter(fail_tools={"ffmpeg-skill/loudness": 9}))
        ir_f = svc_f.plan([fake_media(tmp_f)], "youtube")
        self.assertFalse([x for x in ir_f.doc["decisions"] if x["subject"] == "audio.loudness"])
        self.assertTrue(any("loudness analysis failed" in w for w in ir_f.doc["analysis"]["warnings"]))
        self.assertEqual(svc_f.validate(ir_f).errors, [])
        # an AI recommendation covered by a measured decision becomes extra evidence (class ai added), never changes approval / risk
        prov = FakeAIProvider(intent="silence_cleanup")
        svc_ai = Service(workspace=self.tmp, adapter=FakeAdapter(), caps=FakeCaps(), provider=prov)
        ir_ai = svc_ai.plan([self.src], "youtube")
        la = next(x for x in ir_ai.doc["decisions"] if x["subject"] == "silence.leading")
        self.assertIn("ai", la["basis"]["evidence_classes"]); self.assertEqual((la["approval"], la["risk"]), ("AUTO", "LOW"))
        review = [x for x in ir_ai.doc["decisions"] if x["type"] == "REVIEW"]
        self.assertTrue(all(x["params"]["executable"] is False and x["approval"] != "AUTO" for x in review))

    # 30-32: validator re-checks the invariants on a recorded IR; revision keeps history valid
    def test_validator_enforces_engine_invariants(self):
        from video_agent.agent.decision_engine import check_decisions
        svc, ir = self._speech_plan()
        d = ir.doc
        self.assertEqual(check_decisions(d), [])
        cand = next(x for x in d["decisions"] if x["subject"].startswith("silence.internal."))

        def tampered(fn):
            doc = json.loads(json.dumps(d))
            fn(doc, next(x for x in doc["decisions"] if x["id"] == cand["id"]))
            return check_decisions(doc)

        self.assertTrue(any("has no evidence" in e for e in tampered(lambda doc, c: c.update(evidence=[]))))
        self.assertTrue(any("unknown evidence" in e for e in tampered(lambda doc, c: c.update(evidence=["inf_ghost"]))))
        self.assertTrue(any("only ('REMOVE', 'TRANSFORM', 'DELIVER') may be executed" in e for e in tampered(lambda doc, c: c.update(type="KEEP"))))
        self.assertTrue(any("type 'CUT'" in e for e in tampered(lambda doc, c: c.update(type="CUT"))))
        self.assertTrue(any("BLOCK ⇔ BLOCKED" in e for e in tampered(lambda doc, c: c.update(approval="BLOCK"))))
        self.assertEqual(tampered(lambda doc, c: c.update(approval="BLOCK", status="BLOCKED")), [], "a BLOCKED citation is valid IR; the plan status keeps it from executing")
        self.assertTrue(any("executable / credential" in e for e in tampered(lambda doc, c: c["params"].update(command="ffmpeg -i a b"))))
        ai_inf = {"id": "inf_ai1", "kind": "ai_recommendation:silence_cleanup", "asset_id": cand["params"]["asset_id"], "statement": "x", "confidence": 0.9, "evidence": [], "data": {}, "provenance": "AI_GENERATED"}

        def ai_only(doc, c):
            doc["analysis"]["inferences"].append(ai_inf); c.update(evidence=["inf_ai1"])
        errs = tampered(ai_only)
        self.assertTrue(any("no measured fact or requirement" in e for e in errs) and any("AI-only evidence must be a REVIEW item" in e for e in errs), errs)
        # the same errors surface through validate_ir (the IR is refused, nothing is repaired)
        bad = json.loads(json.dumps(d)); next(x for x in bad["decisions"] if x["id"] == cand["id"])["evidence"] = []
        pb = str(Path(self.tmp) / "bad.json"); Path(pb).write_text(json.dumps(bad), encoding="utf-8")
        self.assertTrue(any("has no evidence" in e for e in validate_ir(load_ir(pb)).errors))
        # reject → revise: the REJECTED decision is carried as history (its evidence lived in v1) and v2 stays valid; approvals / resume unchanged
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        svc.reject(load_ir(p), p, [cand["id"]], reason="keep the pause")
        svc.revise(load_ir(p), p)
        v2 = load_ir(p)
        self.assertEqual(svc.validate(v2).errors, [])
        hist = next(x for x in v2.doc["decisions"] if x["id"] == cand["id"])
        self.assertEqual((hist["status"], hist["type"]), ("REJECTED", "REMOVE"))
        self.assertTrue(all(x.get("type") and x.get("basis") for x in v2.doc["decisions"]))
        svc.approve(load_ir(p), p, ["all"])
        out = svc.render(load_ir(p), p); self.assertEqual(out["status"], "COMPLETED", out.get("execution"))
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"]); self.assertTrue(out2["execution"]["reused"])

    # 33-36: explain --decision: type / rationale / risk / approval / basis (policy, preference, constraint, intent, requirement) / evidence → context → event → observation → asset / plan step → IR
    def test_explain_decision_chain_service_and_cli(self):
        svc, ir = self._speech_plan("conference", user_requirements={"silence.internal.approval": "AUTO", "audio.loudness.target_lufs": -18})
        d = ir.doc
        cand = next(x for x in d["decisions"] if x["subject"].startswith("silence.internal."))
        info = Service.explain_decision(d, cand["id"])[0]
        self.assertEqual((info["decision"]["type"], info["decision"]["approval"], info["executable"]), ("REMOVE", "CONFIRM", True))
        kinds = {b["kind"] for b in info["basis"]}
        self.assertTrue({"constraint", "default", "approval", "intent", "risk"} <= kinds, kinds)
        con = next(b for b in info["basis"] if b["kind"] == "constraint")
        self.assertEqual((con["key"], con["value"], con["provenance"], con["hard"], con["rule_id"]), ("silence.internal.approval", "CONFIRM", "PROFILE", True, "conf.silence.internal.approval"))
        ev_kinds = {r["kind"] for r in info["evidence"]}
        self.assertTrue({"inference", "event", "observation", "asset", "context"} <= ev_kinds, ev_kinds)
        self.assertTrue(any(r["kind"] == "observation" and r["detail"] == "transcript" for r in info["evidence"]))
        self.assertTrue(any(r["kind"] == "event" and "SpeechEvent/speech" in r["detail"] for r in info["evidence"]))
        self.assertEqual([s["skill"] for s in info["plan"]["steps"]], ["silence_cleanup"])
        self.assertEqual(info["plan"]["operations"][0]["type"], "video.trim")
        self.assertIn("no command", info["boundary"])
        # a preference (conference target -16) overridden by the user: the requirement rows show USER; the loudness decision cites the preference rule via the requirement
        loud = Service.explain_decision(d, "audio.loudness")[0]
        self.assertEqual(next(b for b in loud["basis"] if b["kind"] == "requirement" and b["key"] == "audio.loudness.target_lufs")["provenance"], "USER")
        self.assertEqual(next(b for b in loud["basis"] if b["kind"] == "policy")["key"], "audio.loudness.tolerance_lu")
        # the constraint conflict decision: evidence are the two rules (constraint + attempted preference)
        conf = Service.explain_decision(d, "policy.silence.internal.approval")[0]
        self.assertEqual(sorted(r["kind"] for r in conf["evidence"]), ["constraint", "preference"]); self.assertFalse(conf["executable"])
        keep = Service.explain_decision(d, "speech.continuity")[0]
        self.assertEqual((keep["executable"], keep["plan"]["steps"], keep["plan"]["operations"]), (False, [], []))
        with self.assertRaises(KeyError):
            Service.explain_decision(d, "dec_nope")
        # CLI text and JSON
        import subprocess
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        env = dict(os.environ, VIDEO_AGENT_WORKSPACE=self.tmp)
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "explain", p, "--decision", cand["id"]], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        for frag in ("[REMOVE]", "basis:", "constraint", "silence.internal.approval", "approval", "intent", "evidence:", "SpeechEvent/speech", "transcript", "plan:", "step_trim_", "boundary"):
            self.assertIn(frag, r.stdout, frag)
        for bad in ("argv", "ffmpeg -", "subprocess", self.src):
            self.assertNotIn(bad, r.stdout)
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "--json", "explain", p, "--decision", "speech.continuity"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        js = json.loads(r.stdout)[0]
        self.assertEqual((js["decision"]["type"], js["executable"]), ("KEEP", False))
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "explain", p, "--decision", "dec_nope"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 1); self.assertIn("no such decision", r.stderr)
        # PROJECT omitted (nargs="?", so argparse allows it): a clear error, not a raw Python TypeError from
        # load_ir(None) leaking through main()'s generic exception handler ("expected str, bytes or os.PathLike
        # object, not NoneType") with no mention of what's actually missing
        for flag in (["--decision", "x"], ["--step", "x"], ["--context", "x"], ["--observation", "x"], ["--pipeline"]):
            r = subprocess.run([sys.executable, "-m", "video_agent.cli", "explain", *flag], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 1, flag)
            self.assertIn("PROJECT is required", r.stderr, flag)
            self.assertNotIn("NoneType", r.stderr, flag)
        # --artifact never needs a project
        r = subprocess.run([sys.executable, "-m", "video_agent.cli", "explain", "--artifact", "nonexistent"], capture_output=True, text=True, env=env)
        self.assertNotIn("PROJECT is required", r.stderr)

    # 37-40: boundaries — engine is tool / domain independent, decisions never carry paths or commands, determinism, plan hash unchanged by basis
    def test_engine_boundaries_and_determinism(self):
        import ast
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent"
        text = (root / "agent" / "decision_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(text)
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        for m in mods:
            for bad in ("subprocess", "tools", "execution", "providers", "ai_reasoning", "planner", "compiler", "speech", "context", "skills", "shutil", "pathlib", "socket", "http"):
                self.assertNotIn(bad, m, mods)
            self.assertNotEqual(m, "os", mods)
        code = text.split('"""', 2)[2]
        for bad in ("silence", "speech", "loudness", "ffmpeg", "transcript", "subprocess", "argv", "Operation(", "ProductionStep", "camera", "speaker", "open(", "Path("):
            self.assertNotIn(bad, code, bad)
        svc, ir = self._speech_plan()
        d = ir.doc
        from video_agent.media.analysis import leak_scan
        self.assertEqual(leak_scan({"decisions": d["decisions"]}), [])
        self.assertNotIn(self.src, json.dumps(d["decisions"]))
        svc2, ir2 = self._speech_plan()
        sig = lambda doc: sorted((x["subject"], x["type"], x["approval"], x["risk"], x["status"], json.dumps({k: v for k, v in x["basis"].items() if k != "requirements"}, sort_keys=True)) for x in doc["decisions"])  # noqa: E731
        self.assertEqual(sig(d), sig(ir2.doc), "same evidence and policy → same decisions and basis")
        ops = lambda doc: [{k: v for k, v in op.items() if k not in ("decision_ids", "asset")} for op in doc["video"]["operations"] + doc["audio"]["operations"]]  # noqa: E731
        self.assertEqual(ops(d), ops(ir2.doc))
        self.assertNotIn("basis", json.dumps(d["plan"]["steps"]) + json.dumps(d["video"]), "the basis stays on the decision; steps / operations carry ids only")
        # a Decision without the engine (older / hand-made) is still a valid dataclass but the IR validator demands a type
        self.assertEqual(Decision(subject="x", decision="y", reason="r", confidence=1.0, evidence=["e"], risk="LOW", approval="AUTO").type, "")


class VideoEditingAdapterTests(unittest.TestCase):
    """PR #18 (ADR-028): video-editing-skill as an external editing Skill behind its CLI. Contract discovery and refusals,
    execution through `run - --json --workspace … --allowed-input …` with the EditRequest on stdin, response → ToolResult /
    Artifact / Observation / provenance mapping, error mapping with the Skill's retryable verdict, PathPolicy propagation,
    the security boundary (no command / argv / filter / executable / env / credential ever crosses; argv is a list), capability
    gating, determinism / reuse, and the Project IR lowering video.trim → video-editing/cut. Verified against a fake
    video-editing process (tests/fake_video_editing.py) that speaks the real transport; no ffmpeg, no import of the Skill."""

    FAKE = str(Path(__file__).resolve().parent / "fake_video_editing.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        self.ws = str(Path(self.tmp) / "ws")
        os.makedirs(self.ws)
        for k in ("FAKE_VE_MODE", "FAKE_VE_CALLS"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_VE_MODE", "FAKE_VE_CALLS"):
            os.environ.pop(k, None)

    def _skill(self):
        from video_agent.tools.video_editing import VideoEditingSkill
        return VideoEditingSkill([sys.executable, self.FAKE], None, {})

    def _adapter(self, **kw):
        from video_agent.tools.video_editing import VideoEditingAdapter
        kw.setdefault("workspace", self.ws)
        kw.setdefault("allowed_inputs", [str(Path(self.src).parent)])
        kw.setdefault("ffmpeg_skill_dir", self.tmp)
        return VideoEditingAdapter(self._skill(), **kw)

    def _op(self, **args):
        a = {"input": "a", "keep": [[0.5, 3.0], [4.0, 8.0]], "precision": "keyframe", "output": "a_trim"}
        a.update(args)
        return Operation(tool="video-editing/cut", args=a, inputs=["a"], outputs=["a_trim"], id="op_test")

    def _paths(self, out_name="01_trim.mp4"):
        out = str(Path(self.ws) / "jobs" / "j1" / "ops" / "01_trim" / out_name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        return {"a": self.src, "a_trim": out}, out

    # 1. contract discovery: the live document is the source of truth; malformed / incompatible contracts are refused, never patched
    def test_contract_discovery_package_and_refusals(self):
        from video_agent.tools.video_editing import PACKAGE, ContractError, check_contract, contract_drift, pinned_contract
        ad = self._adapter()
        self.assertEqual((ad.name, ad.version, ad.contract["skill_id"], ad.contract["schema"]), ("video-editing", pinned_version("video-editing"), "video-editing", "video-editing/contract@1"))
        self.assertEqual(sorted(ad.tools), [f"video-editing/{t}" for t in ("concat", "condense", "crop", "cut", "fill", "fit", "freeze", "image_insert", "overlay", "punch_in", "resize",
                                                                          "reverse", "rotate", "speed", "trim")])
        self.assertEqual(ad.drift(), [], "the installed (fake) contract equals the pinned 0.5.0 contract")
        # ADR-062: ROTATE / FREEZE / REVERSE are lowered now: nothing the contract declares is contract-only; a type a later contract adds
        # without a lowering here would be listed here and never executable (supports() is False)
        # ADR-097 addendum 6 pinned 0.5.0's PUNCH_IN / CONDENSE without a lowering; ADR-099 lowered both, so nothing is contract-only again
        from video_agent.tools.video_editing.lowering import NOT_LOWERED
        self.assertEqual(NOT_LOWERED, ())
        self.assertEqual(ad.lowering.contract_only(), list(NOT_LOWERED))
        self.assertTrue(ad.supports("video-editing/punch_in")); self.assertTrue(ad.supports("video-editing/condense"))
        self.assertTrue(ad.supports("video-editing/freeze")); self.assertTrue(ad.supports("video-editing/reverse")); self.assertTrue(ad.supports("video-editing/rotate"))
        grown = dict(ad.contract, operations=dict(ad.contract["operations"], MIRROR={}))
        from video_agent.tools.video_editing.lowering import Lowering
        self.assertEqual(Lowering(grown).contract_only(), sorted(list(NOT_LOWERED) + ["MIRROR"]))
        pkg = ad.package()
        self.assertEqual(pkg.validate(), [])
        self.assertEqual((pkg.skill_id, pkg.version, pkg.repository), ("video-editing", pinned_version("video-editing"), "kajisho5/video-editing-skill"))
        cut = pkg.tool("video-editing/cut")
        self.assertEqual((cut.produces_output, cut.deterministic, cut.kind, cut.inputs, cut.result_keys), (True, True, "transform", ["input", "output"], ["operation_id", "output", "probe", "commands", "provenance"]))
        self.assertEqual(cut.required_capabilities, ["ffmpeg", "ffprobe", "encoder:libx264", "encoder:aac", "video-editing"])
        self.assertEqual(PACKAGE.tool_ids(), pkg.tool_ids(), "the pinned package equals the live one")
        self.assertEqual(check_contract(pinned_contract()), [])
        for mode, frag in (("wrong_schema", "contract schema"), ("wrong_skill", "skill_id"), ("wrong_version", "supported range"), ("bad_contract", "execution.shell")):
            os.environ["FAKE_VE_MODE"] = mode
            with self.assertRaisesRegex(ContractError, frag):
                self._adapter()
        os.environ["FAKE_VE_MODE"] = "contract_fail"
        with self.assertRaisesRegex(ContractError, "contract --json failed"):
            self._adapter()
        os.environ["FAKE_VE_MODE"] = "contract_drift"
        ad2 = self._adapter()   # compatible but drifted: usable only if the agent re-verifies; the drift is reported, never hidden
        drift = ad2.drift()
        self.assertTrue(any("video-editing/blur: installed but not pinned" in d for d in drift) and any(d.startswith("operations:") for d in drift), drift)
        self.assertEqual(ad2.breaking_drift(), [], "a brand-new tool/operation is additive capability, not a breaking change (ADR-045)")
        # the pinned contract cannot be edited into something the checks would not notice
        bad = json.loads(json.dumps(pinned_contract()))
        bad["tools"][0]["produces_output"] = False
        self.assertTrue(any("produces_output" in e for e in check_contract(bad)))
        bad = json.loads(json.dumps(pinned_contract())); bad["errors"]["codes"].append("SOMETHING")
        self.assertTrue(any("errors.codes" in e for e in check_contract(bad)))
        bad = json.loads(json.dumps(pinned_contract())); bad["tools"][1]["operation_type"] = "BLUR"
        self.assertTrue(any("not a declared operation" in e for e in check_contract(bad)))
        self.assertEqual(contract_drift(pinned_contract(), pinned_contract()), [])

    # ADR-045: purely additive drift (a version bump within the accepted range, a new tool, an existing tool
    # gaining optional parameters) never blocks availability; a tool this adapter already relies on disappearing,
    # or a protocol-shape field changing, does.
    def test_breaking_drift_classification(self):
        from video_agent.tools.video_editing import contract_breaking_drift, pinned_contract
        pinned = pinned_contract()
        live = json.loads(json.dumps(pinned))
        live["version"] = "9.9.9"
        for t in live["tools"]:
            if t["tool_id"] == "video-editing/speed":
                t["parameters"] = dict(t["parameters"], smooth={"type": "string"})
        self.assertEqual(contract_breaking_drift(live, pinned), [], "version bump + a tool's new optional parameter is additive")
        live2 = json.loads(json.dumps(pinned))
        live2["tools"] = [t for t in live2["tools"] if t["tool_id"] != "video-editing/speed"]
        self.assertTrue(contract_breaking_drift(live2, pinned), "a tool this adapter relies on disappearing must stay fatal")
        live3 = json.loads(json.dumps(pinned))
        live3["execution"]["shell"] = True
        self.assertTrue(contract_breaking_drift(live3, pinned), "a protocol-shape field changing must stay fatal")

    # 2. valid execution: argv list, request on stdin, response → ToolResult with artifact / observation / timeline / provenance
    def test_valid_execution_and_mapping(self):
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_VE_CALLS"] = log
        ad = self._adapter()
        paths, out = self._paths()
        r = ad.run(self._op(), paths)
        self.assertTrue(r.ok, r.data)
        same = lambda a, b: os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))  # noqa: E731  (Windows: the adapter reports the resolved path, tempfile may give an 8.3 short name)
        self.assertEqual((r.exit_code, r.tool, r.dry_run), (0, "video-editing/cut", False)); self.assertTrue(same(r.output, out), (r.output, out))
        self.assertTrue(os.path.isfile(out))
        self.assertEqual(r.data["skill"], {"id": "video-editing", "version": pinned_version("video-editing")})
        self.assertEqual(r.data["status"], "completed")
        art = r.data["artifact"]
        self.assertTrue(same(art["path"], out)); self.assertEqual((art["size"], art["reused"]), (os.path.getsize(out), False))
        self.assertEqual(art["sha256"], __import__("hashlib").sha256(Path(out).read_bytes()).hexdigest(), "execution.outputs[].sha256 is verified against the file and carried to the Artifact")
        self.assertTrue(art["operation_id"].startswith("op_"))
        obs = r.data["observation"]
        self.assertEqual((obs["kind"], obs["provenance"]), ("media.probe", "OBSERVED")); self.assertTrue(obs["source"].startswith("ffmpeg-skill/probe@"))
        self.assertEqual(r.data["timeline"]["tracks"][0]["kind"], "video")
        rec = r.data["operation"]
        self.assertEqual((rec["type"], rec["status"], rec["skill"], rec["skill_version"], rec["tool"]), ("CUT", "completed", "video-editing", pinned_version("video-editing"), "ffmpeg-skill/cut"))
        self.assertEqual(rec["output"]["sha256"], art["sha256"]); self.assertEqual(rec["inputs"][0]["kind"], "source")
        self.assertEqual(r.commands, rec and r.data["commands"]); self.assertTrue(r.commands and "provenance only" in r.commands[0])
        # the process boundary: one `run` call, argv as a list with the canonical shape, request JSON on stdin (not argv), workspace = the op dir
        calls = [json.loads(line) for line in Path(log).read_text().splitlines()]
        run = next(c for c in calls if c["cmd"] == "run")
        self.assertEqual(run["argv"][:4], ["run", "-", "--json", "--workspace"])
        self.assertTrue(same(run["argv"][4], os.path.dirname(out)))
        roots = [run["argv"][i + 1] for i, a in enumerate(run["argv"]) if a == "--allowed-input"]
        self.assertTrue(any(same(r_, str(Path(self.src).parent)) for r_ in roots) and any(same(r_, self.ws) for r_ in roots), roots)
        self.assertTrue(same(run["argv"][run["argv"].index("--ffmpeg-skill-dir") + 1], self.tmp))
        self.assertFalse(any("keep" in a or "0.5" in a for a in run["argv"]), "operation parameters travel on stdin, never in argv")
        self.assertNotIn("VIDEO_EDITING_FFMPEG_SKILL_DIR", run["env_video"], "the engine location is a CLI argument from agent config, not an environment side channel")
        # preview shows the same boundary without executing
        pv = ad.preview(self._op(), paths)[0]
        self.assertIn("run - --json --workspace", pv); self.assertIn('"schema": "video-editing/request@1"', pv); self.assertNotIn("ffmpeg -", pv)
        self.assertEqual(sum(1 for c in calls if c["cmd"] == "run"), 1)
        # dry run goes through `plan` and writes nothing
        paths2, out2 = self._paths("02_trim.mp4")
        d = ad.run(self._op(output="b"), {**paths2, "b": out2}, dry_run=True)
        self.assertTrue(d.ok and d.dry_run and d.output is None and not os.path.exists(out2))
        self.assertEqual(d.data["plan"]["steps"][0]["type"], "CUT")

    # 3. unsupported operation / unknown tool / undeclared parameter: refused before or by the Skill, never executed elsewhere
    def test_unsupported_operation(self):
        ad = self._adapter()
        paths, out = self._paths()
        self.assertFalse(ad.supports("video-editing/blur")); self.assertFalse(ad.supports("ffmpeg-skill/cut"))   # video-editing/crop is declared since 0.4.1 (ADR-078)
        r = ad.run(Operation(tool="video-editing/blur", args={"input": "a", "output": "a_trim"}, inputs=["a"], outputs=["a_trim"]), paths)
        self.assertFalse(r.ok); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST"); self.assertIn("unsupported tool", r.data["error"]["message"])
        r = ad.run(self._op(zoom=2), paths)
        self.assertFalse(r.ok); self.assertIn("does not take argument", r.data["error"]["message"])
        self.assertFalse(os.path.exists(out))
        with self.assertRaises(ToolError):
            ad.measure("video-editing/cut", {})

    # 4-8. error mapping: the Skill's code and retryable verdict → ToolResult.data.error → recovery class; nothing is ever a success by exit code alone
    def test_error_mapping(self):
        from video_agent.execution.recovery import classify_error, next_attempt
        ad = self._adapter()
        paths, out = self._paths()
        want = {"tool_error": ("TOOL_ERROR", 10, True, "UNKNOWN", "RETRY"), "tool_error_final": ("TOOL_ERROR", 10, False, "SKILL_ERROR", "BLOCK"),
                "validation_error": ("VALIDATION_ERROR", 12, False, "SKILL_ERROR", "BLOCK"), "cancelled": ("CANCELLED", 130, True, "INTERRUPTED", "BLOCK"),
                "timeout": ("CANCELLED", 130, True, "TIMEOUT", "RETRY"), "internal_error": ("INTERNAL_ERROR", 1, False, "SKILL_ERROR", "BLOCK"),
                "output_missing": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"), "hash_mismatch": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"),
                "no_observation": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"), "malformed": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"),
                "empty": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"), "two_docs": ("INVALID_RESULT", 9, False, "SKILL_ERROR", "BLOCK"),
                "text": ("INVALID_RESULT", 1, False, "SKILL_ERROR", "BLOCK"), "nonzero_ok": ("INVALID_RESULT", 3, False, "SKILL_ERROR", "BLOCK"),
                "unknown_code": ("INVALID_RESULT", 1, False, "SKILL_ERROR", "BLOCK")}
        for mode, (code, exit_code, retry, cls, action) in want.items():
            os.environ["FAKE_VE_MODE"] = mode
            r = ad.run(self._op(), paths)
            self.assertFalse(r.ok, mode)
            self.assertEqual((r.data["error"]["code"], r.exit_code, r.data["error"]["retryable"]), (code, exit_code, retry), mode)
            self.assertEqual(classify_error(r), cls, mode)
            self.assertEqual(next_attempt(r, 1, 2, None)["action"], action, mode)
            self.assertIsNone(r.output, mode)
            self.assertFalse(os.path.exists(out), f"{mode}: a failed run never leaves a result at the output path")
        # video-editing-skill 0.7.x: a measured source the Skill refuses (a stinger that does not cover, an input shorter than a frame) is
        # UNSUPPORTED_MEDIA, not "input file disappeared" / "compiler bug"; the same codes with other reasons keep their class
        for mode, cls in (("refuse:INVALID_INPUT:stinger_not_covering", "UNSUPPORTED_MEDIA"), ("refuse:INVALID_INPUT:stinger_cover_unmeasured", "UNSUPPORTED_MEDIA"),
                          ("refuse:INVALID_INPUT:stinger_no_alpha", "UNSUPPORTED_MEDIA"), ("refuse:INVALID_TIME_RANGE:shorter_than_a_frame", "UNSUPPORTED_MEDIA"),
                          ("refuse:INVALID_INPUT:overlay_video_layer", "UNSUPPORTED_MEDIA"),
                          ("refuse:INVALID_INPUT:odd_frame", "UNSUPPORTED_MEDIA"), ("refuse:INVALID_REQUEST:stinger_no_cut_point", "INVALID_ARGS")):
            os.environ["FAKE_VE_MODE"] = mode
            r = ad.run(self._op(), paths)
            self.assertEqual((r.data["error"]["recovery_class"], classify_error(r), next_attempt(r, 1, 2, None)["action"]), (cls, cls, "BLOCK"), mode)
        os.environ["FAKE_VE_MODE"] = "tool_error"
        r = ad.run(self._op(), paths)
        self.assertEqual(r.data["error"]["recovery_class"], "UNKNOWN"); self.assertTrue(r.commands and "provenance only" in r.commands[0], "commands of a failed run are provenance too")
        self.assertIn("[TOOL_ERROR]", r.stderr_tail)
        # request-level refusals the Skill reports with its own codes (traversal / unsupported type / bad range) are non-retryable blocks
        os.environ.pop("FAKE_VE_MODE")
        r = ad.run(self._op(keep=[[5.0, 3.0]]), paths)
        self.assertEqual((r.data["error"]["code"], classify_error(r)), ("INVALID_REQUEST", "INVALID_ARGS"), "meaning is checked by the lowering before the Skill sees it")
        r = ad.run(self._op(keep=[[0.0, 40.0]]), paths)
        self.assertEqual((r.data["error"]["code"], r.data["error"]["retryable"], classify_error(r)), ("INVALID_TIME_RANGE", False, "INVALID_ARGS"), "beyond the duration: the Skill's own verdict")
        # timeout / hang: the agent's process boundary kills the tree and reports a retryable CANCELLED(timeout)
        os.environ["FAKE_VE_MODE"] = "hang"
        r = ad.run(self._op(), paths, timeout=1)
        self.assertEqual((r.ok, r.exit_code, r.data["error"]["code"], r.data["error"]["details"].get("reason"), classify_error(r)), (False, 124, "CANCELLED", "timeout", "TIMEOUT"))
        # process exit 0 + missing output is never a success (covered by output_missing above); process exit != 0 + ok document is never a success (nonzero_ok)

    # 12. PathPolicy propagation: the adapter's roots reach the Skill; traversal / absolute outside / symlink escape / workspace escape refused on both sides
    def test_path_policy_propagation(self):
        ad = self._adapter()
        paths, out = self._paths()
        outside = fake_media(tempfile.mkdtemp(), "o.mp4")
        r = ad.run(self._op(), {**paths, "a": outside})
        self.assertFalse(r.ok); self.assertIn("outside the allowed input roots", r.data["error"]["message"])
        r = ad.run(self._op(), {**paths, "a": str(Path(self.src).parent / ".." / "src" / "talk.mp4")})
        self.assertFalse(r.ok); self.assertIn("traversal", r.data["error"]["message"])
        r = ad.run(self._op(), {**paths, "a_trim": str(Path(tempfile.mkdtemp()) / "x.mp4")})
        self.assertFalse(r.ok); self.assertIn("outside the workspace", r.data["error"]["message"])
        r = self._adapter(workspace=self.tmp).run(self._op(), {**paths, "a_trim": self.src})
        self.assertFalse(r.ok); self.assertIn("overwrite an input", r.data["error"]["message"])
        r = ad.run(self._op(), {**paths, "a_trim": out[:-4] + ".txt"})
        self.assertFalse(r.ok); self.assertIn("extension", r.data["error"]["message"])
        if hasattr(os, "symlink"):
            link = Path(self.src).parent / "link.mp4"
            try:
                os.symlink(outside, link)
            except (OSError, NotImplementedError):
                link = None
            if link:
                r = ad.run(self._op(), {**paths, "a": str(link)})
                self.assertFalse(r.ok); self.assertIn("outside the allowed input roots", r.data["error"]["message"])
        # the Skill enforces the same roots again: an adapter without roots (unit fixture) still gets the Skill's PATH_NOT_ALLOWED
        loose = self._adapter(allowed_inputs=[], workspace=None)
        r = loose.run(self._op(), {**paths, "a": outside})
        self.assertFalse(r.ok); self.assertEqual(r.data["error"]["code"], "PATH_NOT_ALLOWED"); self.assertEqual(r.data["error"]["details"].get("reason"), "outside_allowed_roots")
        # a missing input is MISSING_INPUT from the Skill when the adapter has no roots, refused earlier otherwise
        r = ad.run(self._op(), {**paths, "a": str(Path(self.src).parent / "nope.mp4")})
        self.assertFalse(r.ok); self.assertIn("not found", r.data["error"]["message"])

    # 9-10. security boundary: nothing executable crosses; argv is a fixed list; values with shell metacharacters only ever travel as JSON on stdin
    def test_security_boundary(self):
        import ast
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_VE_CALLS"] = log
        ad = self._adapter()
        paths, out = self._paths()
        for bad in ({"command": "ffmpeg -i x y"}, {"argv": ["-y"]}, {"shell": "rm -rf /"}, {"filter": "scale=2"}, {"filter_complex": "[0:v]xfade"}, {"executable": "/bin/sh"},
                    {"env": {"PATH": "/tmp"}}, {"api_key": "sk"}, {"workspace": "/"}, {"allowed_input": "/"}, {"ffmpeg_skill_dir": "/tmp/x"}, {"script": "x.py"}, {"path": "/etc"}):
            r = ad.run(self._op(**bad), paths)
            self.assertFalse(r.ok, bad); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST", bad); self.assertIn("refusing argument", r.data["error"]["message"])
        for bad in ({"precision": "keyframe; rm -rf /"}, {"precision": "a\nb"}, {"precision": "x" * 300}):
            r = ad.run(self._op(**bad), paths)
            self.assertFalse(r.ok, bad)
        r = ad.run(self._op(precision="$(id)"), paths)   # a metacharacter string is data: it reaches the Skill as JSON and is refused there as an invalid parameter value
        self.assertFalse(r.ok)
        calls = [json.loads(line) for line in Path(log).read_text().splitlines()]
        for c in calls:
            self.assertIsInstance(c["argv"], list)
            self.assertFalse(any("$(" in a or ";" in a or "|" in a for a in c["argv"]), c["argv"])
            self.assertTrue(all("ffmpeg" not in a for a in c["argv"] if not a.startswith("--")) or "--ffmpeg-skill-dir" in c["argv"])
        self.assertFalse(os.path.exists(out))
        # static: the adapter package builds argv lists only, never a shell, never a command string, never an import of the Skill
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent" / "tools" / "video_editing"
        for py in root.glob("*.py"):
            text = py.read_text(encoding="utf-8")
            tree = ast.parse(text)
            names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
            self.assertFalse(any("video_editing_skill" in m or m == "subprocess" for m in names), (py.name, names))
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    for kw in n.keywords:
                        self.assertNotEqual(kw.arg, "shell", f"{py.name}: shell= keyword")
            parts = text.split('"""', 2)
            code = parts[2] if len(parts) == 3 else text
            for bad in ("shell=True", "os.system", "os.popen", "filter_complex=", "-filter_complex", "ffmpeg -i", "argv.append(args"):
                self.assertNotIn(bad, code, (py.name, bad))
        # run_process_group is the only process boundary and takes a list
        adapter_src = (root / "adapter.py").read_text(encoding="utf-8")
        self.assertIn("run_process_group(cmd, ", adapter_src)
        self.assertIn("cmd = list(self.skill.command) + argv", adapter_src)

    # 13. capability failure: without the video-editing capability the tool is never selected; with it and the adapter, it is (in declared order)
    def test_capability_gating_and_registry(self):
        from video_agent.tools import ToolRouter
        ad = self._adapter()
        svc = make_service(self.tmp, caps=FakeCaps(), adapter=ToolRouter([FakeAdapter(), ad]))
        self.assertEqual(svc.tools_for().get("silence_cleanup"), "ffmpeg-skill/cut", "first declared candidate wins while it is executable")
        svc.registry.get("silence_cleanup").tools = ["video-editing/cut"]
        self.assertIsNone(svc.tools_for().get("silence_cleanup"), "video-editing capability MISSING → no tool, no fallback")
        row = next(r for r in svc.skills() if r["skill"] == "silence_cleanup")
        self.assertEqual(row["status"], "UNAVAILABLE"); self.assertIn("required capability missing", row["reason"])
        pk = next(p for p in svc.packages() if p["skill_id"] == "video-editing")
        self.assertFalse(pk["available"]); self.assertIn("video-editing", pk["reason"])
        svc2 = make_service(self.tmp, caps=FakeCaps(extra=["video-editing", "encoder:aac"]), adapter=ToolRouter([FakeAdapter(), ad]))
        svc2.registry.get("silence_cleanup").tools = ["video-editing/cut"]
        self.assertEqual(svc2.tools_for().get("silence_cleanup"), "video-editing/cut")
        pk = next(p for p in svc2.packages() if p["skill_id"] == "video-editing")
        # ADR-062: ROTATE (0.3.0) and FREEZE / REVERSE (0.4.0, video-editing-skill #20) are lowered now, and IMAGE_INSERT (ADR-070), so every tool the contract
        # declares is usable (a type a later contract adds without a lowering here stays out: adapter.supports())
        self.assertTrue(pk["available"]); self.assertEqual(pk["version"], pinned_version("video-editing"))
        self.assertEqual(sorted(pk["usable_tools"]), sorted(ad.tools))   # PUNCH_IN / CONDENSE lowered since ADR-099
        # a tool-level capability the resolver knows and reports missing blocks the tool; names it does not resolve are the Skill's doctor's business
        svc3 = make_service(self.tmp, caps=FakeCaps(missing=["encoder:libx264"], extra=["video-editing"]), adapter=ToolRouter([FakeAdapter(), ad]))
        svc3.registry.get("silence_cleanup").tools = ["video-editing/cut"]
        self.assertIsNone(svc3.tools_for().get("silence_cleanup"), "encoder:libx264 MISSING → not executable")
        self.assertEqual(svc3.registry.tool_missing_capabilities("video-editing/cut", svc3.caps.resolve()), ["encoder:libx264"])
        svc4 = make_service(self.tmp, caps=FakeCaps(extra=["video-editing"]), adapter=ToolRouter([FakeAdapter(), ad]))
        svc4.registry.get("silence_cleanup").tools = ["video-editing/cut"]
        self.assertEqual(svc4.tools_for().get("silence_cleanup"), "video-editing/cut", "encoder:aac is not resolved by this fake environment: left to the Skill's doctor, not guessed missing")
        # a plan step naming video-editing/cut when its package is registered passes the validator; the registry knows the tool
        self.assertEqual(svc2.registry.tool("video-editing/cut").skill_id, "video-editing")
        # a decision-level BLOCK when the capability is missing (Decision Engine untouched: it only sees the registry's verdict)
        ir = svc.plan([self.src], "youtube")
        blocked = [d for d in ir.doc["decisions"] if d["subject"] == "capability.silence_cleanup"]
        self.assertEqual(len(blocked), 1); self.assertEqual((blocked[0]["type"], blocked[0]["approval"]), ("BLOCK", "BLOCK"))

    # 14. deterministic / reuse: identical request → identical operation id and output hash; a reused result is reported as such; the executor's idempotent skip still applies
    def test_deterministic_and_reuse(self):
        ad = self._adapter()
        paths, out = self._paths()
        r1 = ad.run(self._op(), paths)
        paths2, out2 = self._paths("02.mp4")
        r2 = ad.run(self._op(output="b"), {**paths2, "b": out2})
        self.assertTrue(r1.ok and r2.ok)
        self.assertEqual(r1.data["operation_id"], r2.data["operation_id"]); self.assertEqual(r1.data["artifact"]["sha256"], r2.data["artifact"]["sha256"])
        os.environ["FAKE_VE_MODE"] = "reused"
        r3 = ad.run(self._op(), paths)
        self.assertTrue(r3.ok); self.assertEqual((r3.data["status"], r3.data["artifact"]["reused"], r3.commands), ("reused", True, []))
        os.environ.pop("FAKE_VE_MODE")
        r4 = ad.run(self._op(keep=[[0.5, 3.0]]), paths)
        self.assertNotEqual(r4.data["operation_id"], r1.data["operation_id"], "different parameters → different identity")

    # 6. Project IR lowering: video.trim → video-editing/cut carries the same meaning (keep ranges, precision) and never an argv
    def test_ir_lowering_and_end_to_end(self):
        from video_agent.execution.compiler import lower_video_trim
        from video_agent.tools import ToolRouter
        op = {"type": "video.trim", "asset": "a", "keep": [[2.85, 9.15], [11.85, 13.85]], "accurate": False, "decision_ids": []}
        self.assertEqual(lower_video_trim("video-editing/cut", op, "a", "a_trim"), {"input": "a", "keep": [[2.85, 9.15], [11.85, 13.85]], "precision": "keyframe", "output": "a_trim"})
        self.assertEqual(lower_video_trim("video-editing/cut", dict(op, accurate=True), "a", "a_trim")["precision"], "frame")
        self.assertEqual(lower_video_trim("ffmpeg-skill/cut", op, "a", "a_trim"), {"input": "a", "segments": "2.850-9.150,11.850-13.850", "output": "a_trim"})
        # plan → step tool video-editing/cut → compile → execute through the fake Skill → QA → provenance (workspace = the service workspace)
        ad = self._adapter(workspace=self.tmp)
        fake = FakeAdapter()
        svc = make_service(self.tmp, caps=FakeCaps(extra=["video-editing", "encoder:aac"]), adapter=ToolRouter([fake, ad]))
        svc.registry.get("silence_cleanup").tools = ["video-editing/cut", "ffmpeg-skill/cut"]
        ir = svc.plan([self.src], "youtube", user_requirements={"provider.silence_cleanup": "video-editing"})
        step = next(s for s in ir.doc["plan"]["steps"] if s["skill"] == "silence_cleanup")
        self.assertEqual(step["tool"], "video-editing/cut")
        self.assertEqual(svc.validate(ir).errors, [])
        p = str(Path(self.tmp) / "p.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertIn(out["status"], ("COMPLETED", "REVIEW"), out.get("execution"))   # REVIEW = the QA verdict on the fake outputs, not an execution failure
        self.assertEqual(out["execution"]["status"], "COMPLETED", out.get("execution"))
        cut = next(r for r in out["execution"]["results"] if r["tool"] == "video-editing/cut")
        self.assertTrue(cut["ok"]); self.assertTrue(cut["output"].startswith(str(Path(self.tmp).resolve()))); self.assertEqual(cut["data"]["operation"]["type"], "CUT")
        self.assertEqual(cut["data"]["operation"]["parameters"], {"keep": [{"start": 2.85, "end": 13.85}], "precision": "keyframe"})
        self.assertFalse(any(o.tool == "ffmpeg-skill/cut" for o in fake.calls), "the trim went through video-editing, not the reference cut")
        self.assertTrue(any(o.tool == "ffmpeg-skill/loudness" for o in fake.calls), "the rest of the chain is unchanged")
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        trim = next(e for e in prov["operations"] if e["skill"] == "silence_cleanup")
        self.assertEqual((trim["skill_package"], trim["tool"], trim["tool_version"]), ("video-editing", "video-editing/cut", pinned_version("video-editing")))
        self.assertEqual(trim["skill_result"]["artifact"]["sha256"], cut["data"]["artifact"]["sha256"])
        self.assertEqual(trim["skill_result"]["observation"]["provenance"], "OBSERVED")
        self.assertTrue(trim["result"]["commands"] and "provenance only" in trim["result"]["commands"][0])
        self.assertNotIn("argv", json.dumps(trim["args"])); self.assertNotIn("segments", trim["args"])
        # resume reuses the completed cut (agent-level idempotency) without calling the Skill again
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_VE_CALLS"] = log
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"])
        self.assertEqual(out2["execution"]["status"], "COMPLETED"); self.assertTrue(out2["execution"]["reused"])
        self.assertFalse(os.path.exists(log) and any(json.loads(l)["cmd"] == "run" for l in Path(log).read_text().splitlines()), "no video-editing run on resume")
        # a Skill failure inside the chain is a finite, classified recovery: TOOL_ERROR (retryable) → one retry → BLOCK, no fallback to another engine
        os.environ["FAKE_VE_MODE"] = "tool_error"
        out3 = svc.render(load_ir(p), p)
        self.assertIn(out3["status"], ("FAILED", "BLOCKED"))
        self.assertEqual([r["class"] for r in out3["execution"]["recovery"]], ["UNKNOWN", "UNKNOWN"])
        self.assertFalse(any(o.tool == "ffmpeg-skill/cut" for o in fake.calls))
        os.environ["FAKE_VE_MODE"] = "validation_error"
        out4 = svc.render(load_ir(p), p)
        self.assertEqual(out4["execution"]["recovery"][0]["class"], "SKILL_ERROR"); self.assertEqual(out4["execution"]["recovery"][0]["action"], "BLOCK")


class VideoEditingOperationsTests(unittest.TestCase):
    """ADR-029: video-editing-skill operations (concat / speed / resize / fit / fill / overlay) from explicit `edit.*` requirements
    through Decision → ProductionPlan → Project IR → compiler → VideoEditingAdapter. Requirement vocabulary and refusals,
    decision semantics (BLOCK on an ambiguous / conflicting / unsupported request; capability gating), plan / IR shape and
    determinism, validator rules on tampered IR, per-operation lowering, security (no command / filter / executable material
    can enter through a requirement, an IR operation or the compiler), the fake end-to-end chain with QA expectations derived
    from the IR, provenance, and failure handling. video.trim is untouched (PR #18 tests keep covering it)."""

    FAKE = str(Path(__file__).resolve().parent / "fake_video_editing.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.a = fake_media(self.tmp, "a.mp4")
        self.b = fake_media(self.tmp, "b.mp4")
        self.png = str(Path(self.tmp) / "src" / "logo.png"); Path(self.png).write_bytes(b"\x89PNG fake")
        for k in ("FAKE_VE_MODE", "FAKE_VE_CALLS"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_VE_MODE", "FAKE_VE_CALLS"):
            os.environ.pop(k, None)

    def _svc(self, caps=None, workspace=None):
        from video_agent.tools import ToolRouter
        from video_agent.tools.video_editing import VideoEditingAdapter, VideoEditingSkill
        ws = workspace or self.tmp
        skill = VideoEditingSkill([sys.executable, self.FAKE], None, {})
        ad = VideoEditingAdapter(skill, workspace=ws, allowed_inputs=[str(Path(self.a).parent)], ffmpeg_skill_dir=self.tmp)
        return make_service(ws, caps=caps or FakeCaps(extra=["video-editing", "encoder:aac"]), adapter=ToolRouter([FakeAdapter(), ad]))

    CHAIN = {"edit.concat": True, "edit.speed": 2, "edit.resize": 640, "edit.fit": "1:1", "edit.overlay.position": "top-right", "edit.overlay.scale": 80}

    def test_requirement_vocabulary_and_refusals(self):
        from video_agent.agent.editing import EditRequirementError, parse_edit_requirements
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement

        def parse(**kv):
            return parse_edit_requirements(requirement_map([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in kv.items()]))
        ops = parse(**{**self.CHAIN, "edit.overlay": self.png, "edit.concat.transition": "fade", "edit.concat.transition_duration": 0.5, "edit.resize.fps": 30})
        self.assertEqual(sorted(ops), ["video.concat", "video.fit", "video.overlay", "video.resize", "video.speed"])
        self.assertEqual(ops["video.concat"]["params"], {"transition": {"type": "fade", "duration": 0.5}})
        self.assertEqual(ops["video.speed"]["params"], {"factor": 2.0}); self.assertEqual(ops["video.resize"]["params"], {"width": 640, "fps": 30})
        self.assertEqual(ops["video.overlay"]["params"], {"image": os.path.abspath(self.png), "position": "top-right", "scale": 80})
        self.assertEqual([r.key for r in ops["video.overlay"]["requirements"]][0], "edit.overlay")
        self.assertEqual(parse(**{"edit.concat": "false"}), {}, "edit.concat=false switches nothing on")
        # a DEFAULT never switches an operation on; a refinement without its operation is an ambiguous request
        self.assertEqual(parse_edit_requirements(requirement_map([Requirement(key="edit.speed", value=2, provenance="DEFAULT", source="d")])), {})
        for bad, msg in ((dict(**{"edit.speed": 9}), "within"), ({"edit.speed": 1}, "changes nothing"), ({"edit.speed": "fast"}, "number"), ({"edit.resize": 641}, "even"),
                         ({"edit.resize": 8}, "within"), ({"edit.fit": "16x9"}, "aspect"), ({"edit.fill": "0:9"}, "aspect"), ({"edit.overlay": self.png + ".txt"}, "one of"),
                         ({"edit.overlay": str(Path(self.tmp) / "missing.png")}, "not found"), ({"edit.overlay": self.png, "edit.overlay.opacity": 2}, "within"),
                         ({"edit.overlay": self.png, "edit.overlay.position": "somewhere"}, "one of"), ({"edit.overlay": self.png, "edit.overlay.start": 5, "edit.overlay.end": 2}, "before"),
                         ({"edit.concat": True, "edit.concat.mode": "stretch"}, "pad or crop"), ({"edit.concat": True, "edit.concat.transition_duration": 1}, "needs edit.concat.transition"),
                         ({"edit.concat": True, "edit.concat.transition": "none"}, "one of"), ({"edit.concat": True, "edit.concat.transition": "xyzzy"}, "one of"),
                         ({"edit.concat": True, "edit.concat.pad_color": "rgb(0,0,0)"}, "colour"), ({"edit.resize.fps": 30}, "ambiguous"),
                         ({"edit.overlay": str(Path(self.tmp) / "src" / ".." / "src" / "logo.png")}, "traversal"), ({"edit.concat": "maybe"}, "true or false")):
            with self.assertRaises(EditRequirementError, msg=str(bad)) as cm:
                parse(**bad)
            self.assertIn(msg, str(cm.exception), str(bad))
        # the service refuses an invalid value before any analysis; unknown keys stay refused as before
        svc = self._svc()
        with self.assertRaises(ValueError) as cm:
            svc.plan([self.a], "generic", user_requirements={"edit.speed": 0})
        self.assertIn("edit.speed", str(cm.exception))
        with self.assertRaises(ValueError):
            svc.plan([self.a], "generic", user_requirements={"command": "ffmpeg -i x y"})

    def test_decisions_block_ambiguous_conflicting_and_unsupported_requests(self):
        svc = self._svc()
        # one input cannot be joined; nothing else is guessed
        ir = svc.plan([self.a], "generic", user_requirements={"edit.concat": True, "edit.speed": 2})
        blk = [d for d in ir.doc["decisions"] if d["approval"] == "BLOCK"]
        self.assertEqual([d["subject"] for d in blk], ["video.concat"]); self.assertEqual(blk[0]["type"], "BLOCK"); self.assertEqual(blk[0]["status"], "BLOCKED")
        self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")
        self.assertEqual([op["type"] for op in ir.doc["video"]["operations"] if op["type"] != "video.trim"], ["video.speed"], "the speed request on the input itself is still planned")
        sp = next(d for d in ir.doc["decisions"] if d["subject"] == "video.speed")
        self.assertEqual((sp["type"], sp["params"]["asset_id"], sp["params"]["factor"]), ("TRANSFORM", list(ir.doc["assets"])[0], 2.0))
        self.assertIn("requirement", sp["basis"]["evidence_classes"]); self.assertEqual(sp["basis"]["approval"]["key"], "video.speed.approval")
        self.assertEqual(sp["basis"]["approval"]["provenance"], "DEFAULT"); self.assertTrue(any("explicit" in n for n in sp["basis"]["approval"]["notes"]))
        p = str(Path(self.tmp) / "blk.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "BLOCKED"); self.assertIsNone(out.get("execution"))
        # fit + fill contradict each other → BLOCK, neither is planned
        ir2 = svc.plan([self.a], "generic", user_requirements={"edit.fit": "1:1", "edit.fill": "9:16"})
        self.assertEqual([d["subject"] for d in ir2.doc["decisions"] if d["approval"] == "BLOCK"], ["video.fit"])
        self.assertEqual([op["type"] for op in ir2.doc["video"]["operations"] if op["type"] != "video.trim"], [])
        # approval policy: a profile / request rule can keep CONFIRM (never lowered below what policy says)
        ir3 = svc.plan([self.a], "generic", user_requirements={"edit.resize": 640, "edit.resize.fps": 25})
        rs = next(d for d in ir3.doc["decisions"] if d["subject"] == "video.resize")
        self.assertEqual(rs["approval"], "AUTO", "an explicit USER request for exactly this edit is its own confirmation (PR #16 semantics)")
        from video_agent.agent.decision_engine import resolve_approval
        from video_agent.policy.rules import Rule, resolve_rules
        rules = resolve_rules([Rule("c1", "CONSTRAINT", "PROFILE", "video.resize.approval", "CONFIRM", "profile")])
        req = next(r for r in ir3.doc["requirements"] if r["key"] == "edit.resize")
        from video_agent.models import Requirement
        self.assertEqual(resolve_approval(rules, "video.resize.approval", "CONFIRM", explicit=Requirement.from_dict(req))["approval"], "CONFIRM")
        self.assertEqual(resolve_approval(resolve_rules([Rule("c2", "POLICY", "PROFILE", "video.fill.approval", "BLOCK", "profile")]), "video.fill.approval", "CONFIRM", explicit=Requirement.from_dict(req))["approval"], "BLOCK")

    def test_concat_programme_without_preset_still_registers_an_artifact(self):
        """A concat programme is a special case of the no-preset "processed" deliverable
        (video-production-agent#32/#33): unlike a single untouched asset, the programme's own
        subject id *is already* the id of a real op output the moment `video.concat` runs, so
        `state[subject]["current"] != subject` never becomes true even though real work already
        produced it — `compiler.py`'s `delivery()` used to key off that comparison and, for a
        programme, never fired its no-preset alias branch at all, leaving `report.json`'s
        "artifacts": [] even though a real, in-workspace, QA-verified concat output existed.
        Fixed by checking "not a raw source asset" (`st["current"] not in d["assets"]`) instead
        of "!= subject", which is true from the moment concat itself creates the programme."""
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.concat": True})
        self.assertEqual([op["type"] for op in ir.doc["video"]["operations"] if op["type"] != "video.trim"], ["video.concat"])
        p = str(Path(self.tmp) / "concat.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual(len(out["artifacts"]), 1, out["artifacts"])
        art = out["artifacts"][0]
        self.assertEqual((art["type"], art["format"], art["qa_status"]), ("MASTER", "source", "PASS"))
        self.assertTrue(art["operations"], "the real video-editing concat operation must be credited")
        concat_dec = next(d["id"] for d in ir.doc["decisions"] if d["subject"] == "video.concat")
        self.assertIn(concat_dec, art["decision_ids"])

    def test_plan_ir_shape_and_determinism(self):
        svc = self._svc()
        reqs = {**self.CHAIN, "edit.overlay": self.png}
        ir = svc.plan([self.a, self.b], "youtube", user_requirements=reqs)
        d = ir.doc
        a_id, b_id = list(d["assets"])
        self.assertEqual(d["plan"]["status"], "APPROVED"); self.assertEqual(svc.validate(ir).errors, [])
        steps = d["plan"]["steps"]
        self.assertEqual([s["skill"] for s in steps], ["silence_cleanup", "silence_cleanup", "video_concat", "video_speed", "video_resize", "video_fit", "video_overlay",
                                                       "loudness_normalization", "delivery_export", "delivery_check"])
        self.assertTrue(all(s["tool"].startswith("video-editing/") for s in steps if s["skill"].startswith("video_")))
        concat = next(s for s in steps if s["skill"] == "video_concat")
        self.assertEqual(concat["inputs"], [f"{a_id}_trim", f"{b_id}_trim"]); self.assertEqual(concat["outputs"], ["programme"])
        self.assertEqual(sorted(concat["depends_on"]), sorted([f"step_trim_{a_id}", f"step_trim_{b_id}"]))
        self.assertEqual(concat["params"], {"asset": "programme", "inputs": [a_id, b_id]})
        chain = [s for s in steps if s["skill"] in ("video_speed", "video_resize", "video_fit", "video_overlay")]
        self.assertEqual([s["inputs"][0] for s in chain], ["programme", "programme_speed", "programme_resize", "programme_fit"])
        self.assertEqual([s["depends_on"] for s in chain], [["step_concat_programme"], ["step_speed_programme"], ["step_resize_programme"], ["step_fit_programme"]])
        self.assertEqual(next(s for s in steps if s["skill"] == "loudness_normalization")["inputs"], ["programme_overlay"])
        self.assertEqual(next(s for s in steps if s["skill"] == "delivery_export")["outputs"], ["programme_delivery_youtube"])
        # IR operations: explicit type, references, allowlisted parameters, temporal scope, decisions, multi-source segments
        ops = [op for op in d["video"]["operations"] if op["type"] != "video.trim"]
        self.assertEqual([op["type"] for op in ops], ["video.concat", "video.speed", "video.resize", "video.fit", "video.overlay"])
        c = ops[0]
        self.assertEqual((c["asset"], c["inputs"], c["output"], c["timeline_duration"]), ("programme", [a_id, b_id], "programme", 22.0))
        self.assertEqual(c["segments"], [{"input": a_id, "track": "V1", "source_range": [2.85, 13.85], "timeline_range": [0.0, 11.0]},
                                         {"input": b_id, "track": "V1", "source_range": [2.85, 13.85], "timeline_range": [11.0, 22.0]}])
        self.assertEqual(ops[1], {"type": "video.speed", "asset": "programme", "input": "programme", "output": "programme_speed", "factor": 2.0, "temporal_scope": {"start": 0.0, "end": 11.0}, "decision_ids": ops[1]["decision_ids"]})
        self.assertEqual(ops[4]["image"], os.path.abspath(self.png)); self.assertEqual((ops[4]["position"], ops[4]["scale"]), ("top-right", 80))
        self.assertNotIn("image", ops[4].get("params", {}))
        for op in ops:
            self.assertTrue(op["decision_ids"] and all(any(x["id"] == i and x["type"] == "TRANSFORM" for x in d["decisions"]) for i in op["decision_ids"]), op)
        self.assertIn(str(Path(self.png).parent.resolve()), d["execution"]["allowed_inputs"])
        # loudness applies once to the programme (no per-input normalisation that the join would undo)
        self.assertEqual([op["asset"] for op in d["audio"]["operations"]], ["programme"])
        self.assertEqual(next(x for x in d["decisions"] if x["subject"] == "audio.loudness")["params"]["asset_id"], "programme")
        # determinism: the same request yields the same steps and operations (asset / decision ids are per-project identities)
        ir2 = svc.plan([self.a, self.b], "youtube", user_requirements=reqs)

        def shape(doc):
            ids = {aid: f"A{n}" for n, aid in enumerate(doc["assets"])}
            blob = json.dumps({"ops": doc["video"]["operations"], "steps": [[s["skill"], s["params"], s["inputs"], s["outputs"], s["depends_on"]] for s in doc["plan"]["steps"]]}, sort_keys=True)
            for aid, tag in ids.items():
                blob = blob.replace(aid, tag)
            import re
            return re.sub(r"dec_[0-9a-f]{10}", "dec", blob)
        self.assertEqual(shape(d), shape(ir2.doc))
        # a request without edits keeps the PR #18 plan untouched (video.trim only; asset-keyed delivery)
        ir3 = svc.plan([self.a], "youtube")
        self.assertEqual([op["type"] for op in ir3.doc["video"]["operations"]], ["video.trim"])
        self.assertEqual([s["skill"] for s in ir3.doc["plan"]["steps"]], ["silence_cleanup", "loudness_normalization", "delivery_export", "delivery_check"])
        # explain: Decision → step → IR operation chain is visible
        ex = svc.explain_decision(d, ops[1]["decision_ids"][0])
        self.assertTrue(any(r.get("kind") == "requirement" or "edit.speed" in json.dumps(r) for r in ex), ex)

    def test_validator_refuses_tampered_operations(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={**self.CHAIN, "edit.overlay": self.png})
        base = json.loads(json.dumps(ir.doc))
        from video_agent.project.ir import ProjectIR

        def errors(fn):
            doc = json.loads(json.dumps(base))
            fn(doc)
            return validate_ir(ProjectIR(doc), check_paths=False, registry=svc.registry).errors

        def op(doc, t):
            return next(o for o in doc["video"]["operations"] if o["type"] == t)
        self.assertEqual(errors(lambda doc: None), [])
        self.assertTrue(any("not in the operation's vocabulary" in e or "additional properties" in e.lower() for e in errors(lambda doc: op(doc, "video.speed").update(filter="scale=1:1"))))
        self.assertTrue(any("additional properties" in e.lower() for e in errors(lambda doc: op(doc, "video.resize").update(command="ffmpeg -i a b"))))
        self.assertTrue(any("factor" in e for e in errors(lambda doc: op(doc, "video.speed").update(factor=8))))
        self.assertTrue(any("factor" in e for e in errors(lambda doc: op(doc, "video.speed").update(factor=1))))
        self.assertTrue(any("even integer" in e for e in errors(lambda doc: op(doc, "video.resize").update(width=641))))
        self.assertTrue(any("aspect" in e for e in errors(lambda doc: op(doc, "video.fit").update(aspect="wide"))))
        self.assertTrue(any("outside the allowed input roots" in e for e in errors(lambda doc: op(doc, "video.overlay").update(image=str(Path(self.tmp) / "x" / "logo.png")))))
        self.assertTrue(any("'..'" in e for e in errors(lambda doc: op(doc, "video.overlay").update(image=str(Path(self.tmp) / "src" / ".." / "src" / "logo.png")))))
        self.assertTrue(any("PNG / JPEG" in e for e in errors(lambda doc: op(doc, "video.overlay").update(image=self.a))))
        self.assertTrue(any("before it exists" in e for e in errors(lambda doc: doc["video"]["operations"].remove(op(doc, "video.concat")))))
        self.assertTrue(any("out of the fixed operation order" in e for e in errors(lambda doc: doc["video"]["operations"].append(dict(op(doc, "video.speed"))))))
        self.assertTrue(any("more than one multi-source programme operation" in e for e in errors(lambda doc: doc["video"]["operations"].insert(2, dict(op(doc, "video.concat"))))))
        self.assertTrue(any("distinct inputs" in e for e in errors(lambda doc: op(doc, "video.concat").update(inputs=[op(doc, "video.concat")["inputs"][0]] * 2))))
        self.assertTrue(any("no video stream" in e for e in errors(lambda doc: doc["assets"][op(doc, "video.concat")["inputs"][0]]["technical"].update(video=None))))
        self.assertTrue(any("has no plan step" in e for e in errors(lambda doc: doc["plan"]["steps"].remove(next(s for s in doc["plan"]["steps"] if s["skill"] == "video_fit")))))
        self.assertTrue(any("conflicting request" in e for e in errors(lambda doc: doc["video"]["operations"].append({**op(doc, "video.fit"), "type": "video.fill", "output": "programme_fill"}))))
        self.assertTrue(any("not a domain parameter" in e for e in errors(lambda doc: next(s for s in doc["plan"]["steps"] if s["skill"] == "video_speed")["params"].update(argv=["x"]))))
        self.assertTrue(any("not a declared tool" in e for e in errors(lambda doc: next(s for s in doc["plan"]["steps"] if s["skill"] == "video_speed").update(tool="ffmpeg-skill/cut"))))
        self.assertTrue(any("enum" in e or "video.crop" in e for e in errors(lambda doc: op(doc, "video.speed").update(type="video.crop"))))

    def test_lowering_per_operation_and_compiler_boundary(self):
        from video_agent.execution.compiler import lower_video_edit
        self.assertEqual(lower_video_edit("video-editing/concat", {"type": "video.concat", "asset": "programme", "inputs": ["a", "b"], "output": "programme", "transition": {"type": "fade", "duration": 0.5}, "segments": [], "decision_ids": []},
                                          ["a_trim", "b_trim"], "programme"), {"inputs": ["a_trim", "b_trim"], "transition": {"type": "fade", "duration": 0.5}, "output": "programme"})
        self.assertEqual(lower_video_edit("video-editing/speed", {"type": "video.speed", "asset": "a", "factor": 2.0}, "a_trim", "a_speed"), {"input": "a_trim", "factor": 2.0, "output": "a_speed"})
        self.assertEqual(lower_video_edit("video-editing/resize", {"type": "video.resize", "asset": "a", "width": 640, "fps": 30}, "a", "o"), {"input": "a", "width": 640, "fps": 30, "output": "o"})
        self.assertEqual(lower_video_edit("video-editing/fit", {"type": "video.fit", "asset": "a", "aspect": "1:1", "pad_color": "black"}, "a", "o"), {"input": "a", "aspect": "1:1", "pad_color": "black", "output": "o"})
        self.assertEqual(lower_video_edit("video-editing/fill", {"type": "video.fill", "asset": "a", "aspect": "9:16", "width": 1080}, "a", "o"), {"input": "a", "aspect": "9:16", "width": 1080, "output": "o"})
        self.assertEqual(lower_video_edit("video-editing/overlay", {"type": "video.overlay", "asset": "a", "image": "/x/l.png", "position": {"x": 10, "y": 20}, "opacity": 0.5}, "a", "o", {"image": "a_overlay_image"}),
                         {"input": "a", "position": {"x": 10, "y": 20}, "opacity": 0.5, "image": "a_overlay_image", "output": "o"})
        # parameters outside the allowlist never reach the tool; the wrong tool for an operation is a compile error, never a substitution
        self.assertNotIn("filter", lower_video_edit("video-editing/speed", {"type": "video.speed", "asset": "a", "factor": 2.0, "filter": "setpts"}, "a", "o"))
        with self.assertRaises(CompileError):
            lower_video_edit("ffmpeg-skill/cut", {"type": "video.speed", "asset": "a", "factor": 2.0}, "a", "o")
        # compiled chain: order, paths under the job, the image as a path reference (never a path in args), chained idempotency keys
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={**self.CHAIN, "edit.overlay": self.png})
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        self.assertEqual([o.tool for o in ops][2:], ["video-editing/concat", "video-editing/speed", "video-editing/resize", "video-editing/fit", "video-editing/overlay"])
        self.assertEqual(ops[2].inputs, [ops[0].outputs[0], ops[1].outputs[0]]); self.assertEqual(ops[2].outputs, ["programme"])
        self.assertTrue(paths["programme"].startswith(str(Path(self.tmp) / "job" / "ops" / "programme_01_concat")))
        self.assertEqual(paths["programme_overlay_image"], os.path.abspath(self.png)); self.assertEqual(ops[6].args["image"], "programme_overlay_image")
        self.assertIn("programme_overlay_image", ops[6].inputs)
        self.assertEqual(paths["programme_delivery_main"], paths["programme_overlay"], "generic profile delivers the last intermediate")
        keys = [o.idempotency_key for o in ops]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual([o.idempotency_key for o in compile_ir(ir, str(Path(self.tmp) / "job"))[0]], keys, "compiling the same IR twice gives the same keys")
        next(op for op in ir.doc["video"]["operations"] if op["type"] == "video.speed")["factor"] = 3.0
        ops2, _ = compile_ir(ir, str(Path(self.tmp) / "job"))
        self.assertEqual(ops2[2].idempotency_key, ops[2].idempotency_key, "the concat is unchanged")
        self.assertNotEqual(ops2[3].idempotency_key, ops[3].idempotency_key); self.assertNotEqual(ops2[4].idempotency_key, ops[4].idempotency_key, "downstream keys change with the speed")
        for o in ops:
            blob = json.dumps(o.args).lower()
            for k in ("argv", "command", "filter", "shell", "exec", "ffmpeg -"):
                self.assertNotIn(k, blob, o.tool)
        # the plan's tool is the only source: a step without a video-editing tool leaves the compiler without one (no default engine)
        ir.doc["plan"]["steps"][3]["tool"] = None
        with self.assertRaises(CompileError):
            compile_ir(ir, str(Path(self.tmp) / "job2"))

    def test_capability_gating_unknown_is_not_available(self):
        svc = self._svc(caps=FakeCaps())   # no video-editing capability in this environment
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.concat": True, "edit.speed": 2})
        blk = sorted(d["subject"] for d in ir.doc["decisions"] if d["approval"] == "BLOCK")
        self.assertEqual(blk, ["capability.video_concat", "capability.video_speed"])
        self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")
        self.assertTrue(all(s["tool"] is None for s in ir.doc["plan"]["steps"] if s["skill"].startswith("video_")), "no fallback tool")
        self.assertTrue(any("has no selected tool" in e for e in svc.validate(ir).errors))
        p = str(Path(self.tmp) / "cap.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertIn(out["status"], ("BLOCKED", "FAILED")); self.assertIsNone(out.get("execution"))
        # a doctor failure / contract drift makes the capability non-AVAILABLE upstream (PR #18); UNKNOWN is treated as MISSING by the registry
        from video_agent.capabilities.resolver import Capability
        caps = FakeCaps(extra=["video-editing"]).resolve(); caps["video-editing"] = Capability("video-editing", "UNKNOWN", "fake", {})
        self.assertEqual(svc.registry.missing_capabilities("video_concat", caps), ["video-editing"])
        self.assertIsNone(svc.registry.select_tool("video_overlay", caps, lambda t: True)[0])
        # the registry's skills are declared with the only tool that implements them; nothing else is a candidate
        for name in ("video_concat", "video_speed", "video_resize", "video_fit", "video_fill", "video_overlay"):
            self.assertEqual(svc.registry.get(name).tools, [f"video-editing/{name.split('_', 1)[1]}"]); self.assertEqual(svc.registry.get(name).approval, "CONFIRM")

    def test_end_to_end_chain_qa_provenance_and_failures(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "youtube", user_requirements={**self.CHAIN, "edit.overlay": self.png})
        p = str(Path(self.tmp) / "chain.json"); save_ir(ir, p)
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_VE_CALLS"] = log
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["execution"]["status"], "COMPLETED", out["execution"]); self.assertIn(out["status"], ("COMPLETED", "REVIEW"))
        res = [r for r in out["execution"]["results"] if r["tool"].startswith("video-editing/")]
        self.assertEqual([r["data"]["operation"]["type"] for r in res], ["CONCAT", "SPEED", "RESIZE", "FIT", "OVERLAY"])
        self.assertEqual(res[1]["data"]["operation"]["parameters"], {"factor": 2.0}); self.assertEqual(res[4]["data"]["operation"]["parameters"], {"image": "image", "position": "top-right", "scale": 80})
        calls = [json.loads(l) for l in Path(log).read_text().splitlines() if json.loads(l).get("cmd") == "run"]
        self.assertEqual(len(calls), 5)
        for c in calls:   # the Skill saw an argv list of the canonical form only; no command / filter / executable / credential material, no VIDEO_* environment
            self.assertEqual(c["argv"][:3], ["run", "-", "--json"]); self.assertNotIn("VIDEO_EDITING_FFMPEG_SKILL_DIR", c["env_video"])
            self.assertEqual(sorted(set(a for a in c["argv"] if a.startswith("--"))), ["--allowed-input", "--ffmpeg-skill-dir", "--json", "--workspace"])
        self.assertEqual(sorted(res[0]["data"]["operation"]["inputs"][0]), ["kind", "ref", "sha256"]); self.assertEqual([i["ref"] for i in res[0]["data"]["operation"]["inputs"]], ["s0", "s1"])
        # QA expectations come from the IR (22 s programme at 2× → 11 s); the artifact names both sources
        dur = next(i for i in out["qa"]["items"] if i["name"] == "duration")
        self.assertEqual((dur["status"], dur["observed"]), ("PASS", 11.0)); self.assertIn("11.000", dur["expected"])
        art = out["artifacts"][0]
        # QC_ARCHITECTURE.md §5 (ADR-039): this duration check is judged against the Plan's own kept-ranges/
        # concat/speed timeline, not a fixed rule -- and it verifies exactly the artifact registered below, by id
        self.assertEqual(dur["threshold_source"], "plan")
        self.assertEqual(dur["subject_artifact_id"], art["id"])
        stream = next(i for i in out["qa"]["items"] if i["name"] == "video_stream")
        self.assertEqual(stream["threshold_source"], "rule", "a technical-spec check (a video stream is present) is not derived from this Plan's own declared intent")
        self.assertEqual(stream["subject_artifact_id"], art["id"], "every item verifying this subject links to the same Artifact regardless of its threshold source")
        self.assertEqual(art["logical_name"], "programme_delivery_youtube"); self.assertEqual(sorted(art["source"]), sorted(ir.doc["assets"]))
        self.assertEqual(art["step_id"], "step_export_youtube")
        exp_op = next(r for r in out["execution"]["results"] if r["tool"] == "ffmpeg-skill/export")
        self.assertIn(exp_op["op_id"], art["operations"], "the artifact names its producing export; the editing operations are in the step chain / provenance below")
        # provenance: Decision → step → IR op → tool → Skill op → input → output, per operation
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        rows = [e for e in prov["operations"] if e["tool"].startswith("video-editing/")]
        self.assertEqual([e["skill"] for e in rows], ["video_concat", "video_speed", "video_resize", "video_fit", "video_overlay"])
        for e in rows:
            self.assertTrue(e["decision"]); self.assertEqual(e["skill_package"], "video-editing"); self.assertEqual(e["tool_version"], pinned_version("video-editing"))
            self.assertTrue(e["skill_result"]["artifact"]["sha256"]); self.assertTrue(e["input"] and e["output"])
            self.assertEqual(e["skill_result"]["observation"]["provenance"], "OBSERVED")
        self.assertEqual(len(rows[0]["input"]), 2); self.assertEqual(rows[4]["input"][1], os.path.abspath(self.png))
        self.assertEqual(len(prov["skill_observations"]), 5)
        steps = {s["id"]: s for s in ir.doc["plan"]["steps"]}
        self.assertEqual(steps["step_speed_programme"]["decision_ids"], rows[1]["decision"])
        # resume reuses every completed editing operation (no Skill call)
        Path(log).unlink()
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"])
        self.assertEqual(out2["execution"]["status"], "COMPLETED"); self.assertEqual(len(out2["execution"]["skipped"]), len(out["execution"]["results"]) - 1)
        self.assertFalse(os.path.exists(log) and any(json.loads(l).get("cmd") == "run" for l in Path(log).read_text().splitlines()))
        # failures: a missing output is never a success (SKILL_ERROR → BLOCK, no retry); an invalid request is not retried; a tool error retries once
        os.environ["FAKE_VE_MODE"] = "output_missing"
        o3 = svc.render(load_ir(p), p)
        self.assertEqual(o3["execution"]["status"], "FAILED"); self.assertEqual([r["class"] for r in o3["execution"]["recovery"]], ["SKILL_ERROR"])
        self.assertEqual(o3["execution"]["failed_op"], res[0]["op_id"], "the concat fails first; nothing downstream runs")
        os.environ["FAKE_VE_MODE"] = "validation_error"
        o4 = svc.render(load_ir(p), p)
        self.assertEqual([(r["class"], r["action"]) for r in o4["execution"]["recovery"]], [("SKILL_ERROR", "BLOCK")])
        os.environ["FAKE_VE_MODE"] = "tool_error_final"
        o5 = svc.render(load_ir(p), p)
        self.assertEqual([(r["class"], r["action"]) for r in o5["execution"]["recovery"]], [("SKILL_ERROR", "BLOCK")], "the Skill said not retryable")
        os.environ["FAKE_VE_MODE"] = "timeout"
        o6 = svc.render(load_ir(p), p)
        self.assertEqual([r["class"] for r in o6["execution"]["recovery"]], ["TIMEOUT", "TIMEOUT"])
        os.environ.pop("FAKE_VE_MODE", None)
        # fill instead of fit, and a single asset without concat: the chain applies to the asset itself
        ir7 = svc.plan([self.a], "generic", user_requirements={"edit.speed": 0.5, "edit.fill": "9:16", "edit.fill.width": 1080})
        a_id = list(ir7.doc["assets"])[0]
        self.assertEqual([(op["type"], op["asset"]) for op in ir7.doc["video"]["operations"]], [("video.trim", a_id), ("video.speed", a_id), ("video.fill", a_id)])
        self.assertEqual(svc.validate(ir7).errors, [])
        p7 = str(Path(self.tmp) / "one.json"); save_ir(ir7, p7)
        o7 = svc.render(load_ir(p7), p7, approve=["all"])
        self.assertEqual(o7["execution"]["status"], "COMPLETED")
        self.assertEqual(next(i for i in o7["qa"]["items"] if i["name"] == "duration")["observed"], 22.0, "11 s kept at 0.5× → 22 s, expected from the IR")


class CameraSwitchTests(unittest.TestCase):
    """ADR-045: an explicit multi-camera switch list (`edit.switch`, "START-END:CAM,..." on the reference timeline) as an
    alternative to `edit.concat` -- both build `programme` from 2+ video inputs and are mutually exclusive. No speaker
    detection, no automatic cut decision: ffmpeg-skill/multicam aligns the inputs by audio and cuts exactly where the user
    said to. Unlike concat, the programme's duration is the (trimmed) reference input's own duration, not a sum."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.a = fake_media(self.tmp, "a.mp4")
        self.b = fake_media(self.tmp, "b.mp4")
        self.c = fake_media(self.tmp, "c.mp4")

    def _svc(self, **kw):
        return make_service(self.tmp, adapter=FakeAdapter(**kw))

    def test_requirement_vocabulary_and_refusals(self):
        from video_agent.agent.editing import EditRequirementError, parse_edit_requirements
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement

        def parse(**kv):
            reqs = [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in kv.items()]
            return parse_edit_requirements(requirement_map(reqs))

        self.assertEqual(parse(**{"edit.switch": "0-8:0,8-16:1"})["video.switch"]["params"], {"switch": "0-8:0,8-16:1"})
        self.assertEqual(parse(**{"edit.switch": "0-8:0,8-16:1", "edit.switch.audio": 1})["video.switch"]["params"]["audio"], 1)
        self.assertTrue(parse(**{"edit.switch": "0:30-1:00:0", "edit.switch.fix_drift": True})["video.switch"]["params"]["fix_drift"])
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.switch": ""})
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.switch": "0-8-0"})   # missing the ':CAM' part
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.switch": "8-0:0"})   # start not before end
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.switch.audio": 1})   # refinement without the switch itself

    def test_conflict_and_block_decisions(self):
        svc = self._svc()
        # edit.concat and edit.switch both build the programme: an ambiguous request is refused, not guessed
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.concat": True, "edit.switch": "0-8:0,8-16:1"})
        blk = {d["subject"] for d in ir.doc["decisions"] if d["approval"] == "BLOCK"}
        self.assertEqual(blk, {"video.concat", "video.switch"}, "both are refused, neither silently wins")
        self.assertEqual([op["type"] for op in ir.doc["video"]["operations"] if op["type"] not in ("video.trim",)], [], "neither multi-source op is planned once they conflict")
        # a single input cannot be switched
        ir2 = svc.plan([self.a], "generic", user_requirements={"edit.switch": "0-8:0"})
        self.assertEqual([d["subject"] for d in ir2.doc["decisions"] if d["approval"] == "BLOCK"], ["video.switch"])
        # a switch list naming a camera index beyond the given inputs is refused, not clamped
        ir3 = svc.plan([self.a, self.b], "generic", user_requirements={"edit.switch": "0-8:0,8-16:2"})
        b3 = next(d for d in ir3.doc["decisions"] if d["subject"] == "video.switch")
        self.assertEqual((b3["type"], b3["approval"]), ("BLOCK", "BLOCK"))
        self.assertIn("camera index 2", b3["decision"])
        ir4 = svc.plan([self.a, self.b], "generic", user_requirements={"edit.switch": "0-8:0,8-16:1", "edit.switch.audio": 5})
        b4 = next(d for d in ir4.doc["decisions"] if d["subject"] == "video.switch")
        self.assertEqual(b4["approval"], "BLOCK")

    def test_plan_ir_and_render(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.switch": "0-8:0,8-16:1", "edit.switch.audio": 1})
        d = ir.doc
        a_id, b_id = list(d["assets"])
        self.assertEqual(d["plan"]["status"], "APPROVED", d["plan"]["summary"])
        self.assertEqual(svc.validate(ir).errors, [])
        sw = next(x for x in d["decisions"] if x["subject"] == "video.switch")
        self.assertEqual((sw["type"], sw["approval"]), ("TRANSFORM", "AUTO"), "an explicit switch list is its own confirmation, like every other edit.* op")
        steps = d["plan"]["steps"]
        step = next(s for s in steps if s["skill"] == "camera_switch")
        self.assertEqual(step["tool"], "ffmpeg-skill/multicam")
        self.assertEqual(step["inputs"], [f"{a_id}_trim", f"{b_id}_trim"])
        self.assertEqual(step["params"], {"asset": "programme", "inputs": [a_id, b_id], "switch": "0-8:0,8-16:1", "audio": 1})
        ops = [op for op in d["video"]["operations"] if op["type"] != "video.trim"]
        self.assertEqual([op["type"] for op in ops], ["video.switch"])
        sw_op = ops[0]
        self.assertEqual((sw_op["asset"], sw_op["inputs"], sw_op["output"], sw_op["switch"], sw_op["audio"]), ("programme", [a_id, b_id], "programme", "0-8:0,8-16:1", 1))
        # unlike concat, the programme's duration is the reference input's own (trimmed) duration -- not a sum of both
        self.assertEqual(sw_op["timeline_duration"], 11.0, "the kept range of a.mp4 after silence trim (2.85-13.85s), not 22s like concat would give")
        self.assertNotIn("segments", sw_op, "multicam has no per-input segment list; that vocabulary is concat's alone")
        p = str(Path(self.tmp) / "switch.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        op_result = next(o for o in out["execution"]["results"] if o["tool"] == "ffmpeg-skill/multicam")
        self.assertTrue(op_result["ok"], op_result)
        self.assertEqual(len(out["artifacts"]), 1, out["artifacts"])
        self.assertEqual(out["artifacts"][0]["qa_status"], "PASS")
        self.assertIn(sw["id"], out["artifacts"][0]["decision_ids"])

    def test_validator_rejects_tampered_switch_ir(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.switch": "0-8:0,8-16:1"})
        op = next(o for o in ir.doc["video"]["operations"] if o["type"] == "video.switch")
        op["switch"] = "0-8:0,8-16:5"   # camera index 5 doesn't exist among the 2 inputs
        self.assertTrue(any("camera index 5" in e for e in svc.validate(ir).errors))

    def test_no_speaker_detection_anywhere(self):
        """The vocabulary and the decision are entirely the user's own times; nothing here infers who is on camera."""
        import inspect
        from video_agent.agent import editing
        self.assertNotIn("speaker", inspect.getsource(editing).lower())


class PriorityAToolsTests(unittest.TestCase):
    """ADR-046: five previously-undeclared ffmpeg-skill scripts wired in as real Skills -- redact / deinterlace / crop /
    stabilize (single-source, apply to whatever PROGRAMME or untouched asset already is) and grid (a third, mutually
    exclusive way to build PROGRAMME from 2+ inputs, alongside video.concat / video.switch). cropdetect is a read-only
    measurement, registered as a callable Skill+Tool but deliberately not a pipeline edit-op (no video mutation)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.a = fake_media(self.tmp, "a.mp4")
        self.b = fake_media(self.tmp, "b.mp4")

    def _svc(self, **kw):
        return make_service(self.tmp, adapter=FakeAdapter(**kw))

    def test_deinterlace_default_approval_is_confirm(self):
        """ADR-046 correction: deinterlace.py's own --help says it re-encodes the whole file (lossy) even as a
        no-op, so its *default* policy (before any explicit-requirement waiver) must be CONFIRM like every other
        edit.* op, not AUTO."""
        from video_agent.agent.decision import APPROVAL_KEYS
        self.assertEqual(APPROVAL_KEYS["video.deinterlace"][1], "CONFIRM")

    def test_requirement_vocabulary_and_refusals(self):
        from video_agent.agent.editing import EditRequirementError, parse_edit_requirements
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement

        def parse(**kv):
            reqs = [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in kv.items()]
            return parse_edit_requirements(requirement_map(reqs))

        rect = {"x": 10, "y": 20, "width": 200, "height": 100}
        self.assertEqual(parse(**{"edit.redact": rect})["video.redact"]["params"], rect)
        self.assertEqual(parse(**{"edit.redact": rect, "edit.redact.mode": "pixelate"})["video.redact"]["params"]["mode"], "pixelate")
        self.assertEqual(parse(**{"edit.crop": rect})["video.crop"]["params"], rect)
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.redact": {"x": 0, "y": 0, "width": 201, "height": 100}})   # width must be even (crop.py's own validation)
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.redact": {"x": 0, "y": 0, "width": 200}})   # rectangle incomplete
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.redact.mode": "blur"})   # refinement without the rectangle itself
        self.assertTrue(parse(**{"edit.deinterlace": True})["video.deinterlace"]["params"] == {})
        self.assertEqual(parse(**{"edit.deinterlace": True, "edit.deinterlace.mode": "field", "edit.deinterlace.parity": "tff"})["video.deinterlace"]["params"],
                         {"mode": "field", "parity": "tff"})
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.deinterlace": True, "edit.deinterlace.mode": "bogus"})
        self.assertEqual(parse(**{"edit.stabilize": True, "edit.stabilize.shakiness": 8, "edit.stabilize.tripod": True})["video.stabilize"]["params"],
                         {"shakiness": 8, "tripod": True})
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.stabilize": True, "edit.stabilize.shakiness": 11})   # out of 1..10
        self.assertEqual(parse(**{"edit.grid": True, "edit.grid.cols": 2, "edit.grid.rows": 1})["video.grid"]["params"], {"cols": 2, "rows": 1})
        with self.assertRaises(EditRequirementError):
            parse(**{"edit.grid": True, "edit.grid.cols": 2})   # rows missing, grid.py's own required flag

    def test_grid_conflict_and_block_decisions(self):
        svc = self._svc()
        # a third programme-builder competing with concat/switch: any two together are refused, not guessed
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.concat": True, "edit.grid": True, "edit.grid.cols": 2, "edit.grid.rows": 1})
        blk = {d["subject"] for d in ir.doc["decisions"] if d["approval"] == "BLOCK"}
        self.assertEqual(blk, {"video.concat", "video.grid"})
        # a single input cannot be gridded
        ir2 = svc.plan([self.a], "generic", user_requirements={"edit.grid": True, "edit.grid.cols": 1, "edit.grid.rows": 1})
        self.assertEqual([d["subject"] for d in ir2.doc["decisions"] if d["approval"] == "BLOCK"], ["video.grid"])
        # cols*rows too small for the inputs is refused, not silently dropping an input
        ir3 = svc.plan([self.a, self.b], "generic", user_requirements={"edit.grid": True, "edit.grid.cols": 1, "edit.grid.rows": 1})
        b3 = next(d for d in ir3.doc["decisions"] if d["subject"] == "video.grid")
        self.assertEqual((b3["type"], b3["approval"]), ("BLOCK", "BLOCK"))
        self.assertIn("no room for 2", b3["decision"])
        # audio_from referencing an input beyond the given inputs is refused
        ir4 = svc.plan([self.a, self.b], "generic", user_requirements={"edit.grid": True, "edit.grid.cols": 2, "edit.grid.rows": 1, "edit.grid.audio_from": 5})
        b4 = next(d for d in ir4.doc["decisions"] if d["subject"] == "video.grid")
        self.assertEqual(b4["approval"], "BLOCK")

    def test_grid_plan_ir_and_render(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.grid": True, "edit.grid.cols": 2, "edit.grid.rows": 1})
        d = ir.doc
        a_id, b_id = list(d["assets"])
        self.assertEqual(d["plan"]["status"], "APPROVED", d["plan"]["summary"])
        self.assertEqual(svc.validate(ir).errors, [])
        dec = next(x for x in d["decisions"] if x["subject"] == "video.grid")
        self.assertEqual((dec["type"], dec["approval"]), ("TRANSFORM", "AUTO"), "an explicit grid request is its own confirmation, like every other edit.* op")
        step = next(s for s in d["plan"]["steps"] if s["skill"] == "video_grid")
        self.assertEqual(step["tool"], "ffmpeg-skill/grid")
        ops = [op for op in d["video"]["operations"] if op["type"] != "video.trim"]
        self.assertEqual([op["type"] for op in ops], ["video.grid"])
        grid_op = ops[0]
        self.assertEqual((grid_op["asset"], grid_op["inputs"], grid_op["output"], grid_op["cols"], grid_op["rows"]), ("programme", [a_id, b_id], "programme", 2, 1))
        p = str(Path(self.tmp) / "grid.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        op_result = next(o for o in out["execution"]["results"] if o["tool"] == "ffmpeg-skill/grid")
        self.assertTrue(op_result["ok"], op_result)
        self.assertEqual(out["artifacts"][0]["qa_status"], "PASS")
        self.assertIn(dec["id"], out["artifacts"][0]["decision_ids"])

    def test_single_source_ops_plan_ir_and_render(self):
        """redact / deinterlace / crop / stabilize apply to a single asset (no programme needed), in the fixed EDIT_ORDER. The crop runs
        through video-editing-skill's CROP (ADR-079), the other three through the engine."""
        from pipeline_harness import pipeline_service
        svc = pipeline_service(self.tmp, transcription=False, skills=["video-editing"], allowed=[str(Path(self.tmp) / "src")])
        rect = {"x": 0, "y": 0, "width": 100, "height": 100}
        ir = svc.plan([self.a], "generic", user_requirements={"edit.deinterlace": True, "edit.stabilize": True, "edit.crop": rect, "edit.redact": rect})
        d = ir.doc
        self.assertEqual(d["plan"]["status"], "APPROVED", d["plan"]["summary"])
        self.assertEqual(svc.validate(ir).errors, [])
        ops = [op["type"] for op in d["video"]["operations"] if op["type"] != "video.trim"]
        self.assertEqual(ops, ["video.deinterlace", "video.stabilize", "video.crop", "video.redact"], "the fixed EDIT_ORDER, not request order")
        skills = {s["skill"] for s in d["plan"]["steps"]}
        self.assertTrue({"video_deinterlace", "video_stabilize", "video_crop", "video_redact"}.issubset(skills))
        deint_dec = next(x for x in d["decisions"] if x["subject"] == "video.deinterlace")
        self.assertEqual(deint_dec["approval"], "AUTO", "default is CONFIRM (lossy re-encode); the explicit edit.deinterlace requirement waives it here, same as the other edit.* ops")
        crop_dec = next(x for x in d["decisions"] if x["subject"] == "video.crop")
        redact_dec = next(x for x in d["decisions"] if x["subject"] == "video.redact")
        self.assertEqual(crop_dec["risk"], "MEDIUM")
        self.assertEqual(redact_dec["risk"], "HIGH")
        p = str(Path(self.tmp) / "single.json"); save_ir(ir, p)
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "COMPLETED", out)
        for tool in ("ffmpeg-skill/deinterlace", "ffmpeg-skill/stabilize", "video-editing/crop", "ffmpeg-skill/redact"):
            r = next(o for o in out["execution"]["results"] if o["tool"] == tool)
            self.assertTrue(r["ok"], r)
        self.assertEqual(out["artifacts"][0]["qa_status"], "PASS")

    def test_redact_and_crop_reject_odd_dimensions(self):
        """crop.py / redact.py's own validation (width/height must be even) is enforced at planning time, never rounded."""
        from video_agent.agent.editing import EditRequirementError, parse_edit_requirements
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement
        for bad in ({"x": 0, "y": 0, "width": 101, "height": 100}, {"x": 0, "y": 0, "width": 100, "height": 101},
                    {"x": 0.5, "y": 0, "width": 100, "height": 100}):   # ADR-079: video-editing CROP takes whole pixels
            reqs = [Requirement(key="edit.crop", value=bad, provenance="USER", source="cli")]
            with self.assertRaises(EditRequirementError):
                parse_edit_requirements(requirement_map(reqs))
        got = parse_edit_requirements(requirement_map([Requirement(key="edit.crop", value={"x": 2.0, "y": 4, "width": 100, "height": 100}, provenance="USER", source="cli")]))
        self.assertEqual({k: got["video.crop"]["params"][k] for k in ("x", "y")}, {"x": 2, "y": 4}); self.assertIsInstance(got["video.crop"]["params"]["x"], int)
        # ADR-079: edit.crop.fps is gone (CROP keeps the input's frame rate), refused like any unknown key
        with self.assertRaises(Exception) as cm:
            self._svc().plan([self.a], "generic", user_requirements={"edit.crop": {"x": 0, "y": 0, "width": 100, "height": 100}, "edit.crop.fps": 25})
        self.assertIn("edit.crop.fps", str(cm.exception))

    def test_validator_rejects_tampered_grid_ir(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", user_requirements={"edit.grid": True, "edit.grid.cols": 2, "edit.grid.rows": 1})
        op = next(o for o in ir.doc["video"]["operations"] if o["type"] == "video.grid")
        op["cols"], op["rows"] = 1, 1   # no longer room for 2 inputs
        self.assertTrue(any("no room for 2" in e for e in svc.validate(ir).errors))

    def test_cropdetect_is_not_a_pipeline_op(self):
        """ADR-046: cropdetect is a measurement, not an edit.* requirement / EDIT_ORDER entry -- it cannot be requested
        as a video operation at all (registered as a Skill+Tool, callable directly through the tool adapter, below)."""
        from video_agent.agent.editing import EDIT_ORDER, OPERATIONS, REQUIREMENT_KEYS
        self.assertNotIn("video.cropdetect", EDIT_ORDER)
        self.assertNotIn("video.cropdetect", OPERATIONS)
        self.assertNotIn("video.cropdetect", REQUIREMENT_KEYS)

    def test_cropdetect_callable_through_the_tool_adapter(self):
        """cropdetect is a real, callable tool (catalog + fake adapter branch) even though nothing in the pipeline plans it yet."""
        from video_agent.models import Operation
        adapter = FakeAdapter()
        op = Operation(tool="ffmpeg-skill/cropdetect", args={"input": self.a, "seconds": 5.0}, inputs=[self.a], outputs=[])
        r = adapter.run(op, {self.a: self.a})
        self.assertTrue(r.ok, r)
        for k in ("file", "source_width", "source_height", "crop", "confidence"):
            self.assertIn(k, r.data)
        for k in ("x", "y", "width", "height"):
            self.assertIn(k, r.data["crop"])

    def test_registry_declares_all_six_scripts(self):
        from video_agent.skills.registry import default_registry
        r = default_registry()
        for name, tool in (("video_grid", "ffmpeg-skill/grid"), ("video_redact", "ffmpeg-skill/redact"), ("video_deinterlace", "ffmpeg-skill/deinterlace"),
                           ("video_crop", "video-editing/crop"), ("video_stabilize", "ffmpeg-skill/stabilize"), ("cropdetect_analysis", "ffmpeg-skill/cropdetect")):   # video_crop: ADR-079
            spec = r.get(name)
            self.assertEqual(spec.tools, [tool])
            self.assertEqual(spec.phase, 1, f"{name} must be phase 1 (actually implemented, not a placeholder)")

    def test_no_speaker_or_face_detection_anywhere(self):
        """redact / crop never locate anything themselves (ffmpeg-skill's own stated non-goal): the rectangle is always
        the caller's own explicit {x, y, width, height} -- there is no detection routine anywhere in this vocabulary."""
        import inspect
        from video_agent.agent import editing
        src = inspect.getsource(editing)
        self.assertNotIn("speaker", src.lower())
        self.assertNotIn("def detect", src.lower())


def fake_audio(tmp, name="voice.wav", duration=16.0, channels=1, video=False):
    """A self-describing fake media file: the fake ffmpeg-skill probes it as audio-only (or video+audio) with these channels."""
    p = Path(tmp) / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(json.dumps({"fake": True, "duration": duration, "lufs": -11.0, "video": video, "channels": channels}).encode())
    return str(p)


class AudioProductionAdapterTests(unittest.TestCase):
    """ADR-030: audio-production-skill as an external audio production Skill behind its CLI. Contract discovery and refusals, drift,
    execution through `run - --json --workspace … --allowed-input … --ffmpeg-skill … --timeout …` with the request on stdin, response →
    ToolResult / Artifact / Observation / measurement / provenance mapping, error mapping with the Skill's retryable verdict, the path
    policy, the security boundary (no command / argv / filter / executable / env / credential ever crosses; argv is a list; the
    contract's forbidden fields and parameter schemas are enforced), and the capability verdicts. Verified against a fake
    audio-production process (tests/fake_audio_production.py) speaking the real transport; no ffmpeg, no import of the Skill."""

    FAKE = str(Path(__file__).resolve().parent / "fake_audio_production.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_audio(self.tmp, channels=2)
        self.ws = str(Path(self.tmp) / "ws")
        os.makedirs(self.ws)
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def _skill(self):
        from video_agent.tools.audio_production import AudioProductionSkill
        return AudioProductionSkill([sys.executable, self.FAKE], None, {})

    def _adapter(self, **kw):
        from video_agent.tools.audio_production import AudioProductionAdapter
        kw.setdefault("workspace", self.ws)
        kw.setdefault("allowed_inputs", [str(Path(self.src).parent)])
        kw.setdefault("ffmpeg_skill_dir", self.tmp)
        return AudioProductionAdapter(self._skill(), **kw)

    def _op(self, **args):
        a = {"operation": "NORMALIZE", "input": "a", "target_lufs": -16.0, "true_peak_db": -1.5, "tolerance_lufs": 1.0, "output": "a_norm"}
        a.update(args)
        return Operation(tool="audio-production/run", args=a, inputs=[a.get("input", "a")], outputs=[a["output"]], id="op_test")

    def _paths(self, out_name="01_norm.wav"):
        out = str(Path(self.ws) / "jobs" / "j1" / "ops" / "01_norm" / out_name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        return {"a": self.src, "a_norm": out}

    def test_contract_discovery_package_and_refusals(self):
        from video_agent.tools.audio_production import ContractError, check_contract, contract_drift, pinned_contract
        ad = self._adapter()
        self.assertEqual(ad.version, pinned_version("audio-production")); self.assertEqual(ad.tools, {"audio-production/run"}); self.assertEqual(ad.drift(), [])
        # every operation the pin declares is a lowering type, read from the pin so a re-pin that adds operations moves it (ADR-117 addendum 1)
        self.assertEqual(ad.lowering.supported_types(), sorted(o["type"] for o in pinned_contract()["operations"]))
        self.assertTrue({"LOUDNESS_SET", "STEMS"} <= set(ad.lowering.supported_types()))   # 1.1.0 / 1.2.0 (ADR-107 addendum 12): + LOUDNESS_SET, STEMS (declared, not planned)
        self.assertEqual(sorted(ad.lowering.unsupported), ["CHANNEL_MAP", "FORMAT_CONVERT", "RESAMPLE"])   # 0.4.6 (ADR-071): + FILLER_REMOVE (planned since ADR-072 as audio.filler_remove)
        pk = ad.package()
        self.assertEqual((pk.skill_id, pk.version, pk.capabilities, [t.tool_id for t in pk.tools]), ("audio-production", pinned_version("audio-production"), ["ffmpeg", "ffprobe", "ffmpeg-skill", "audio-production"], ["audio-production/run"]))
        self.assertEqual(pk.validate(), []); self.assertTrue(pk.tools[0].produces_output)
        self.assertEqual(check_contract(pinned_contract()), []); self.assertEqual(contract_drift(pinned_contract()), [])
        # incompatible contracts are refused, never patched
        for mode, msg in (("wrong_schema", "contract schema"), ("wrong_skill", "skill_id"), ("wrong_version", "version"), ("bad_contract", "execution.shell"), ("contract_fail", "failed")):
            os.environ["FAKE_AP_MODE"] = mode
            with self.assertRaises(ContractError, msg=mode) as cm:
                self._adapter()
            self.assertIn(msg, str(cm.exception))
        # a compatible but different contract is drift: reported, never silently kept -- but purely additive drift
        # (a new operation the adapter doesn't know about yet) is not fatal to the capability (ADR-045)
        os.environ["FAKE_AP_MODE"] = "contract_drift"
        ad2 = self._adapter()
        self.assertTrue(any("RESAMPLE" in d for d in ad2.drift()), ad2.drift())
        self.assertEqual(ad2.breaking_drift(), [], "a brand-new operation is additive capability, not a breaking change (ADR-045)")
        # static checks of the contract the adapter enforces: every tampering is a violation
        c = pinned_contract()
        for fn, msg in ((lambda d: d["execution"].update(arbitrary_filters=True), "arbitrary_filters"), (lambda d: d["execution"].update(canonical_invocation=["sh", "-c"]), "canonical_invocation"),
                        (lambda d: d["request"].update(forbidden_fields=["x"]), "forbidden_fields"), (lambda d: d["errors"]["codes"].append("WEIRD"), "errors.codes"),
                        (lambda d: d["tools"].append(dict(d["tools"][0], tool_id="audio-production/exec")), "exactly one tool"), (lambda d: d.update(kind="advice"), "kind"),
                        (lambda d: d["operations"][0].update(tool="bash/run"), "not an ffmpeg-skill tool"), (lambda d: d.update(schema_versions={"contract": "2"}), "schema_versions")):
            doc = json.loads(json.dumps(c)); fn(doc)
            self.assertTrue(any(msg in e for e in check_contract(doc)), (msg, check_contract(doc)))

    # ADR-045: purely additive drift (a version bump within the accepted range, an operation gaining optional
    # parameters, unsupported_operations shrinking) never blocks availability; an operation this adapter already
    # relies on disappearing, or a protocol-shape field changing, does.
    def test_breaking_drift_classification(self):
        from video_agent.tools.audio_production import contract_breaking_drift, pinned_contract
        pinned = pinned_contract()
        live = json.loads(json.dumps(pinned))
        live["version"] = "9.9.9"
        for op in live["operations"]:
            if op["type"] == "GAIN":
                op["parameters"] = dict(op["parameters"], new_knob={"type": "number"})
        live["unsupported_operations"] = [u for u in live["unsupported_operations"] if u["type"] != "RESAMPLE"]
        self.assertEqual(contract_breaking_drift(live, pinned), [], "version bump + a new optional parameter + unsupported shrinking is additive")
        live2 = json.loads(json.dumps(pinned))
        live2["operations"] = [o for o in live2["operations"] if o["type"] != "GAIN"]
        self.assertTrue(contract_breaking_drift(live2, pinned), "an operation this adapter relies on disappearing must stay fatal")
        live3 = json.loads(json.dumps(pinned))
        live3["execution"]["shell"] = True
        self.assertTrue(contract_breaking_drift(live3, pinned), "a protocol-shape field changing must stay fatal")

    def test_valid_execution_and_mapping(self):
        ad = self._adapter(); paths = self._paths()
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_AP_CALLS"] = log
        r = ad.run(self._op(), paths, timeout=120)
        self.assertTrue(r.ok, r.stderr_tail); self.assertEqual(r.exit_code, 0); self.assertEqual(r.output, paths["a_norm"]); self.assertTrue(os.path.isfile(r.output))
        d = r.data
        self.assertEqual(d["skill"], {"id": "audio-production", "version": pinned_version("audio-production")}); self.assertEqual(d["operation_type"], "NORMALIZE")
        self.assertEqual(d["operation"]["type"], "NORMALIZE"); self.assertEqual(d["operation"]["tool"], "ffmpeg-skill/loudness")
        self.assertEqual(d["operation"]["parameters"], {"target_lufs": -16.0, "true_peak_db": -1.5, "tolerance_lufs": 1.0})
        self.assertEqual(d["artifact"]["sha256"], hashlib_sha(paths["a_norm"])); self.assertEqual(d["artifact"]["format"], "wav"); self.assertFalse(d["artifact"]["reused"])
        self.assertEqual(d["observation"]["provenance"], "OBSERVED"); self.assertTrue(d["observation"]["source"].startswith("ffmpeg-skill/probe@"))
        self.assertEqual(d["observation"]["data"]["audio"]["channels"], 2); self.assertIsNone(d["observation"]["data"]["video"])
        self.assertEqual(d["measurement"]["kind"], "loudness"); self.assertAlmostEqual(d["measurement"]["data"]["integrated_lufs"], -16.1)
        self.assertEqual(d["provenance"]["skill"], "audio-production"); self.assertEqual(d["provenance"]["output_hash"], d["artifact"]["sha256"]); self.assertTrue(d["provenance"]["sources"])
        self.assertEqual(d["timeline"]["duration"], 16.0); self.assertTrue(r.commands and "provenance only" in r.commands[0])
        # the request the Skill saw: argv list of the canonical form; workspace = the op directory; the engine dir is a CLI argument; no env side channel
        calls = [json.loads(l) for l in Path(log).read_text().splitlines()]
        run = next(c for c in calls if c["cmd"] == "run")
        self.assertEqual(run["argv"][:3], ["run", "-", "--json"]); self.assertEqual(run["argv"][run["argv"].index("--workspace") + 1], os.path.dirname(paths["a_norm"]))
        roots = [os.path.normcase(os.path.realpath(a)) for a in run["argv"][run["argv"].index("--allowed-input") + 1:] if not a.startswith("--")]   # realpath: Windows 8.3 temp names
        self.assertIn(os.path.normcase(os.path.realpath(str(Path(self.src).parent))), roots); self.assertIn("--ffmpeg-skill", run["argv"]); self.assertIn("--timeout", run["argv"])
        self.assertNotIn("AUDIO_PRODUCTION_FFMPEG_SKILL_DIR", run["env_video"])
        # lifting: the probe and the re-measurement become agent Observations (provenance only)
        from video_agent.tools.audio_production import lift_measurement, lift_observation
        obs, meas = lift_observation(r, "a_norm"), lift_measurement(r, "a_norm")
        self.assertEqual((obs.kind, obs.provenance, obs.skill, obs.tool, obs.fingerprint), ("media.probe", "OBSERVED", "audio-production", "audio-production/run", d["artifact"]["sha256"]))
        self.assertEqual((meas.kind, meas.data["target_lufs"]), ("loudness", -16.0))
        # dry run: a plan, no file
        os.remove(paths["a_norm"])
        r2 = ad.run(self._op(), paths, dry_run=True)
        self.assertTrue(r2.ok and r2.dry_run and r2.output is None and not os.path.exists(paths["a_norm"])); self.assertEqual(r2.data["plan"]["steps"][0]["type"], "NORMALIZE")
        self.assertEqual(len(ad.preview(self._op(), paths)), 1); self.assertIn("plan - --json", ad.preview(self._op(), paths)[0])
        # every declared operation type lowers: CUT with agent ranges, CONCAT with two inputs, MONO without parameters
        paths["b"] = fake_audio(self.tmp, "b.wav", channels=2); paths["out2"] = str(Path(self.ws) / "jobs" / "j1" / "ops" / "02" / "o.wav"); os.makedirs(os.path.dirname(paths["out2"]), exist_ok=True)
        for args in ({"operation": "CUT", "input": "a", "remove": [[1.0, 2.0], [3.0, 4.0]], "output": "out2"}, {"operation": "CONCAT", "inputs": ["a", "b"], "crossfade": 0.5, "output": "out2"},
                     {"operation": "MONO", "input": "a", "output": "out2"}, {"operation": "FADE_OUT", "input": "a", "duration": 1.0, "output": "out2"}, {"operation": "GAIN", "input": "a", "gain_db": -3, "output": "out2"}):
            rr = ad.run(Operation(tool="audio-production/run", args=args, inputs=args.get("inputs") or [args["input"]], outputs=["out2"], id="op_x"), paths)
            self.assertTrue(rr.ok, (args, rr.data.get("error"))); self.assertEqual(rr.data["operation_type"], args["operation"])
        self.assertEqual(ad.run(Operation(tool="audio-production/run", args={"operation": "CUT", "input": "a", "remove": [[1.0, 2.0]], "output": "out2"}, inputs=["a"], outputs=["out2"], id="op_c"), paths).data["timeline"]["duration"], 15.0)

    def test_error_mapping_and_never_success_on_bad_output(self):
        from video_agent.execution.recovery import classify_error, next_attempt
        ad = self._adapter(); paths = self._paths()
        cases = {"tool_error": ("TOOL_ERROR", True, "UNKNOWN", "RETRY"), "tool_error_final": ("TOOL_ERROR", False, "SKILL_ERROR", "BLOCK"), "output_missing": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"),
                 "validation_error": ("VALIDATION_ERROR", False, "SKILL_ERROR", "BLOCK"), "timeout": ("CANCELLED", True, "TIMEOUT", "RETRY"), "cancelled": ("CANCELLED", True, "INTERRUPTED", "BLOCK"),
                 "malformed": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "empty": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "text": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"),
                 "two_docs": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "nonzero_ok": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "hash_mismatch": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"),
                 "no_provenance": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "unknown_code": ("INVALID_RESULT", False, "SKILL_ERROR", "BLOCK"), "internal_error": ("INTERNAL_ERROR", False, "SKILL_ERROR", "BLOCK")}
        for mode, (code, retry, cls, action) in cases.items():
            os.environ["FAKE_AP_MODE"] = mode
            r = ad.run(self._op(), paths, timeout=60)
            self.assertFalse(r.ok, mode); self.assertIsNone(r.output, mode)
            self.assertEqual((r.data["error"]["code"], r.data["error"]["retryable"]), (code, retry), mode)
            self.assertEqual(classify_error(r), cls, mode); self.assertEqual(next_attempt(r, 1, 2, 60)["action"], action, mode)
            self.assertFalse(os.path.exists(paths["a_norm"]), f"{mode}: a failed run leaves no output at the agent's path")
        # a process that never answers is killed at the boundary (exit 124 → CANCELLED / timeout, retryable with a longer budget)
        os.environ["FAKE_AP_MODE"] = "hang"
        r = ad.run(self._op(), paths, timeout=1)
        self.assertFalse(r.ok); self.assertEqual((r.exit_code, r.data["error"]["code"], r.data["error"]["details"]["reason"]), (124, "CANCELLED", "timeout"))
        self.assertEqual(next_attempt(r, 1, 2, 1)["timeout"], 2)
        # the Skill's own refusals arrive as its codes (not retried): unknown parameter, unsupported operation, missing input, path violation
        os.environ.pop("FAKE_AP_MODE", None)
        for args, code in (({"operation": "RESAMPLE", "input": "a", "output": "a_norm"}, "INVALID_REQUEST"), ({"operation": "NORMALIZE", "input": "a", "output": "a_norm", "target_lufs": -16.0}, "INVALID_REQUEST"),
                           ({"operation": "GAIN", "input": "a", "output": "a_norm", "gain_db": 99}, "INVALID_REQUEST"), ({"operation": "CUT", "input": "a", "output": "a_norm", "remove": [[20.0, 30.0]]}, "INVALID_TIME_RANGE"),
                           ({"operation": "MONO", "input": "a", "output": "a_norm", "extra": 1}, "INVALID_REQUEST")):
            r = ad.run(Operation(tool="audio-production/run", args=args, inputs=["a"], outputs=["a_norm"], id="op_bad"), paths)
            self.assertFalse(r.ok); self.assertEqual(r.data["error"]["code"], code, (args, r.data["error"])); self.assertEqual(next_attempt(r, 1, 2, 60)["action"], "BLOCK")
        paths["missing"] = str(Path(self.src).parent / "missing.wav")
        r = ad.run(Operation(tool="audio-production/run", args={"operation": "GAIN", "input": "missing", "gain_db": -3, "output": "a_norm"}, inputs=["missing"], outputs=["a_norm"], id="op_m"), paths)
        self.assertEqual((r.data["error"]["code"], classify_error(r)), ("INVALID_REQUEST", "INVALID_ARGS"))

    def test_voice_cleanup_levels(self):
        """ADR-068 (audio-production-skill 0.4.3): VOICE_CLEANUP lowers with its one typed level (enum light / medium / strong, required).
        With an ffmpeg-skill older than 1.13 the Skill runs medium only and refuses light / strong (dry run included) with TOOL_ERROR
        voice_level_unsupported, retryable false: never retried, BLOCKed with the levels the engine offers named in the message."""
        from video_agent.execution.recovery import classify_error, next_attempt
        ad = self._adapter(); paths = self._paths()
        for lvl in ("light", "medium", "strong"):
            r = ad.run(Operation(tool="audio-production/run", args={"operation": "VOICE_CLEANUP", "input": "a", "level": lvl, "output": "a_norm"}, inputs=["a"], outputs=["a_norm"], id=f"op_v_{lvl}"), paths)
            self.assertTrue(r.ok, (lvl, r.data.get("error"))); self.assertEqual((r.data["operation_type"], r.data["operation"]["parameters"]["level"]), ("VOICE_CLEANUP", lvl))
            os.remove(paths["a_norm"])
        for bad in ({"level": "loud"}, {}):
            r = ad.run(Operation(tool="audio-production/run", args=dict({"operation": "VOICE_CLEANUP", "input": "a", "output": "a_norm"}, **bad), inputs=["a"], outputs=["a_norm"], id="op_vb"), paths)
            self.assertFalse(r.ok); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST", bad)
        os.environ["FAKE_AP_MODE"] = "voice_engine_old"
        self.assertTrue(ad.run(Operation(tool="audio-production/run", args={"operation": "VOICE_CLEANUP", "input": "a", "level": "medium", "output": "a_norm"}, inputs=["a"], outputs=["a_norm"], id="op_vm"), paths).ok)
        os.remove(paths["a_norm"])
        for dry in (False, True):
            r = ad.run(Operation(tool="audio-production/run", args={"operation": "VOICE_CLEANUP", "input": "a", "level": "strong", "output": "a_norm"}, inputs=["a"], outputs=["a_norm"], id="op_vs"), paths, dry_run=dry)
            err = r.data["error"]
            self.assertFalse(r.ok); self.assertEqual((err["code"], err["retryable"], err["details"]["reason"], err["details"]["available_levels"]), ("TOOL_ERROR", False, "voice_level_unsupported", ["medium"]))
            self.assertIn("set audio.voice_cleanup to one of ['medium'] or install ffmpeg-skill >= 1.13", err["message"])
            self.assertEqual((classify_error(r), next_attempt(r, 1, 2, 60)["action"]), ("SKILL_ERROR", "BLOCK"), "never retried: the engine cannot run that level")
            self.assertFalse(os.path.exists(paths["a_norm"]))

    def test_filler_remove_and_duck_through_the_boundary(self):
        """ADR-072 (audio-production-skill 0.4.6): FILLER_REMOVE crosses as typed `words` (a transcript's worth: far more than the 32 items an
        unbounded array may carry, up to the contract's own max_items) and a lexicon in any script (えー); the request goes as UTF-8 on stdin and
        the fake (like the Skill) reads UTF-8 bytes, so the Japanese words arrive intact and are matched. MIX.duck crosses as its typed object.
        The Skill's refusals keep their reason: an ffmpeg-skill without --duck / --declick-ms is TOOL_ERROR ffmpeg_skill_flag_missing and words
        without timings are INVALID_REQUEST word_timestamps_missing — both never retried."""
        from video_agent.execution.recovery import classify_error, next_attempt
        ad = self._adapter(); paths = self._paths()
        words = [{"start": round(i * 0.003, 6), "end": round(i * 0.003 + 0.002, 6), "text": "word"} for i in range(5000)]
        words[100] = dict(words[100], text="えー"); words[200] = dict(words[200], text="Um", confidence=0.5)
        fr = {"operation": "FILLER_REMOVE", "input": "a", "words": words, "lexicon": {"presets": ["en"], "words": ["えー", "あのー"], "keep": ["ah"]}, "pad": 0.0, "output": "a_norm"}
        r = ad.run(Operation(tool="audio-production/run", args=fr, inputs=["a"], outputs=["a_norm"], id="op_fr"), paths)
        self.assertTrue(r.ok, r.data.get("error"))
        sent = r.data["operation"]["parameters"]
        self.assertEqual((len(sent["words"]), sent["words"][100]["text"], sent["lexicon"]["words"]), (5000, "えー", ["えー", "あのー"]), "non-ASCII words arrive intact (UTF-8 on stdin)")
        meas = r.data["operation"]["measurements"]["filler_remove"]
        self.assertEqual([m_["text"] for m_ in meas["matched"]], ["えー", "Um"]); self.assertAlmostEqual(meas["removed_seconds"], 0.004, places=6)
        os.remove(paths["a_norm"])
        self.assertIn("えー", ad.preview(Operation(tool="audio-production/run", args=fr, inputs=["a"], outputs=["a_norm"], id="op_fr"), paths)[0], "the preview shows the words as sent, not escaped")
        # what the lowering refuses before anything runs: more words than the contract's max_items, a control / format character, an enum
        # string outside its values, an unbounded array over 32, a missing required member, a transcript document (the agent sends words)
        for bad, msg in (({"words": words * 21}, "at most 100000"), ({"words": [{"start": 0.1, "end": 0.2, "text": "a\nb"}]}, "printable"),
                         ({"lexicon": {"words": ["\u202ebad"]}}, "printable"), ({"lexicon": {"presets": ["fr"]}}, "is not one of"), ({"lexicon": {"words": [""]}}, "printable"),
                         ({"words": [{"start": 0.1, "text": "um"}]}, "needs ['end']"), ({"lexicon": {"words": ["x" * 65]}}, "1..64"),
                         ({"words": None, "transcript": {"schema": "transcription-skill/transcript/0.1", "segments": []}}, "send the word timings as `words`")):
            r = ad.run(Operation(tool="audio-production/run", args=dict(fr, **bad), inputs=["a"], outputs=["a_norm"], id="op_frb"), paths)
            self.assertFalse(r.ok, bad); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST", bad); self.assertIn(msg, r.data["error"]["message"], bad)
        r = ad.run(Operation(tool="audio-production/run", args={"operation": "MIX", "inputs": ["a", "b"], "levels": [{"gain_db": 0.0}] * 33, "output": "a_norm"}, inputs=["a", "b"], outputs=["a_norm"], id="op_m33"),
                   dict(paths, b=self.src))
        self.assertFalse(r.ok); self.assertIn("at most 32 items", r.data["error"]["message"], "an array the contract does not bound keeps the old limit")
        # MIX.duck: typed object, required members checked here, the bed index by the Skill
        mix = {"operation": "MIX", "inputs": ["a", "b"], "duck": {"input": 1, "amount_db": 12.0, "release_ms": 300.0}, "output": "a_norm"}
        r = ad.run(Operation(tool="audio-production/run", args=mix, inputs=["a", "b"], outputs=["a_norm"], id="op_duck"), dict(paths, b=self.src))
        self.assertTrue(r.ok, r.data.get("error")); self.assertEqual(r.data["operation"]["parameters"]["duck"], {"input": 1, "amount_db": 12.0, "release_ms": 300.0})
        os.remove(paths["a_norm"])
        r = ad.run(Operation(tool="audio-production/run", args=dict(mix, duck={"input": 1}), inputs=["a", "b"], outputs=["a_norm"], id="op_duck2"), dict(paths, b=self.src))
        self.assertFalse(r.ok); self.assertIn("needs ['amount_db']", r.data["error"]["message"])
        # the Skill's own refusals keep their reason and are never retried
        os.environ["FAKE_AP_MODE"] = "flag_missing"
        for args, ins, feature in ((mix, ["a", "b"], "MIX duck"), (dict(fr, declick_ms=5.0), ["a"], "FILLER_REMOVE declick_ms")):
            r = ad.run(Operation(tool="audio-production/run", args=args, inputs=ins, outputs=["a_norm"], id="op_flag"), dict(paths, b=self.src))
            err = r.data["error"]
            self.assertFalse(r.ok); self.assertEqual((err["code"], err["retryable"], err["details"]["reason"], err["details"]["feature"]), ("TOOL_ERROR", False, "ffmpeg_skill_flag_missing", feature))
            self.assertIn("install an ffmpeg-skill whose contract declares --", err["message"])
            self.assertEqual((classify_error(r), next_attempt(r, 1, 2, 60)["action"]), ("SKILL_ERROR", "BLOCK"))
            self.assertFalse(os.path.exists(paths["a_norm"]))
        os.environ.pop("FAKE_AP_MODE")
        r = ad.run(Operation(tool="audio-production/run", args=dict(fr, words=[{"start": 0.2, "end": 0.1, "text": "um"}]), inputs=["a"], outputs=["a_norm"], id="op_untimed"), paths)
        err = r.data["error"]
        self.assertEqual((err["code"], err["retryable"], err["details"]["reason"]), ("INVALID_REQUEST", False, "word_timestamps_missing"))
        self.assertIn("transcribe with word timestamps", err["message"])

    def test_security_boundary_and_path_policy(self):
        ad = self._adapter(); paths = self._paths()
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_AP_CALLS"] = log
        # forbidden keys (the agent's list and the contract's forbidden_fields) never cross, at any nesting level
        for key in ("command", "argv", "filter", "filter_complex", "af", "shell", "exec", "executable", "env", "cwd", "script", "workspace", "allowed_input", "ffmpeg_skill", "path", "api_key"):
            r = ad.run(self._op(**{key: "x"}), paths)
            self.assertFalse(r.ok, key); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST", key); self.assertIn("refusing", r.data["error"]["message"], key)
        # a value cannot smuggle a flag or a command: typed numbers only, strings only where the contract declares them (and only plain tokens)
        for args in ({"gain_db": "-3 --shell"}, {"gain_db": "$(rm -rf /)"}, {"gain_db": float("nan")}, {"gain_db": True}):
            r = ad.run(Operation(tool="audio-production/run", args={"operation": "GAIN", "input": "a", "output": "a_norm", **args}, inputs=["a"], outputs=["a_norm"], id="op_i"), paths)
            self.assertFalse(r.ok, args); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST", args)
        r = ad.run(Operation(tool="audio-production/run", args={"operation": "NOISE_REDUCTION", "input": "a", "output": "a_norm", "mode": "fft; rm -rf /", "strength_db": 20}, inputs=["a"], outputs=["a_norm"], id="op_i"), paths)
        self.assertFalse(r.ok); self.assertEqual(r.data["error"]["code"], "INVALID_REQUEST")
        self.assertFalse(os.path.exists(log), "nothing reached the Skill process")
        # paths: traversal, outside roots, output outside the workspace, output over an input, wrong extension — refused before the Skill runs
        outside = str(Path(tempfile.mkdtemp()) / "o.wav"); Path(outside).write_bytes(b"x")
        for p, what in ((str(Path(self.src).parent / ".." / "src" / "voice.wav"), "traversal"), (outside, "outside the allowed input roots")):
            paths["x"] = p
            r = ad.run(Operation(tool="audio-production/run", args={"operation": "GAIN", "input": "x", "gain_db": -3, "output": "a_norm"}, inputs=["x"], outputs=["a_norm"], id="op_p"), paths)
            self.assertFalse(r.ok); self.assertIn(what, r.data["error"]["message"])
        inws = str(Path(self.ws) / "in.wav"); Path(inws).write_bytes(Path(self.src).read_bytes()); paths["inws"] = inws
        for inp, out, what in (("a", str(Path(tempfile.mkdtemp()) / "esc.wav"), "outside the workspace"), ("inws", inws, "overwrite an input"), ("a", str(Path(self.ws) / "o.mp4"), "extension")):
            paths["a_norm"] = out
            r = ad.run(self._op(input=inp), paths)
            self.assertFalse(r.ok, what); self.assertIn(what, r.data["error"]["message"])
        self.assertFalse(os.path.exists(log))
        # the agent's own PathPolicy is applied first when the Service passes it
        from video_agent.tools.ffmpeg_skill.adapter import PathPolicy
        strict = self._adapter(path_policy=PathPolicy([str(Path(self.tmp) / "elsewhere")], self.ws))
        r = strict.run(self._op(), self._paths())
        self.assertFalse(r.ok); self.assertIn("outside allowed roots", r.data["error"]["message"])
        # static: the adapter never imports the Skill, never opens a shell, never names ffmpeg as an executable
        root = Path(__file__).resolve().parents[1] / "src" / "video_agent" / "tools" / "audio_production"
        blob = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
        self.assertNotIn("import audio_production", blob); self.assertNotIn("from audio_production", blob); self.assertNotIn("shell=True", blob); self.assertNotIn("os.system", blob)
        self.assertNotRegex(blob, r"subprocess\.(run|Popen|call)\(")   # every process goes through run_process_group (argv list, process group, timeout)

    def test_capability_verdicts_unknown_is_not_available(self):
        from video_agent.capabilities.resolver import CapabilityResolver
        ad = self._adapter()
        doc = ad.doctor()
        self.assertEqual(doc["status"], "ok"); ops = ad.operation_status(doc)
        self.assertEqual(ops["NORMALIZE"], "supported"); self.assertEqual(ops["GAIN"], "unknown")
        os.environ["FAKE_AP_MODE"] = "doctor_fail"
        self.assertEqual(self._adapter().doctor()["status"], "fail")
        os.environ["FAKE_AP_MODE"] = "doctor_degraded"
        d2 = self._adapter().doctor(); self.assertEqual(d2["status"], "degraded"); self.assertEqual(ad.operation_status(d2)["NOISE_REDUCTION"], "unsupported")
        os.environ.pop("FAKE_AP_MODE", None)
        # the resolver: doctor supported → AVAILABLE; unknown → AVAILABLE only when this resolver measured the filters itself, else UNKNOWN; unsupported → MISSING
        from video_agent.tools.audio_production import AudioProductionSkill
        import video_agent.capabilities.resolver as res
        skill = AudioProductionSkill([sys.executable, self.FAKE], None, {})
        orig = res.locate_audio_production
        res.locate_audio_production = lambda explicit=None, env=None: skill
        try:
            caps = CapabilityResolver(self.tmp, env={}).resolve()
            self.assertEqual(caps["audio-production"].status, "AVAILABLE", caps["audio-production"].detail)
            self.assertEqual(caps["audio-production:NORMALIZE"].status, "AVAILABLE")
            have_filters = all(caps[f"filter:{f}"].status == "AVAILABLE" for f in ("volume",))
            self.assertEqual(caps["audio-production:GAIN"].status, "AVAILABLE" if have_filters else "UNKNOWN")
            self.assertNotEqual(caps["audio-production:GAIN"].status, "MISSING")
            os.environ["FAKE_AP_MODE"] = "doctor_degraded"
            caps = CapabilityResolver(self.tmp, env={}).resolve()
            self.assertEqual((caps["audio-production"].status, caps["audio-production:NOISE_REDUCTION"].status), ("AVAILABLE", "MISSING"))
            os.environ["FAKE_AP_MODE"] = "doctor_fail"
            caps = CapabilityResolver(self.tmp, env={}).resolve()
            self.assertEqual(caps["audio-production"].status, "MISSING"); self.assertTrue(all(caps[f"audio-production:{t}"].status == "MISSING" for t in ops))
            # ADR-045: purely additive drift (RESAMPLE gaining support) is visible in the detail but does not flip
            # the capability to MISSING -- only breaking_drift() gates availability, and this fake's drift has none.
            os.environ["FAKE_AP_MODE"] = "contract_drift"
            caps = CapabilityResolver(self.tmp, env={}).resolve()
            self.assertEqual(caps["audio-production"].status, "AVAILABLE"); self.assertIn("drift", caps["audio-production"].detail)
        finally:
            res.locate_audio_production = orig
            os.environ.pop("FAKE_AP_MODE", None)


def hashlib_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class AudioProductionPathTests(unittest.TestCase):
    """ADR-030: the audio production path through the whole architecture — `audio.production` + `audio.*` requirements → decisions
    (cut / normalise from the existing silence and loudness decisions; gain / channels / fades / concat from explicit requirements;
    BLOCK on conflicts, missing audio, impossible layouts, a standalone resample, a video preset) → ProductionPlan steps → IR audio
    operations → compiler lowering to audio-production/run → the fake Skill → QA → artifact → provenance; determinism, resume,
    validator refusals, capability gating. video+audio assets are delivered as audio (CONFIRM decision); video operations conflict."""

    FAKE = str(Path(__file__).resolve().parent / "fake_audio_production.py")
    CAPS = ["audio-production", "encoder:aac"] + [f"audio-production:{t}" for t in ("CUT", "NORMALIZE", "GAIN", "MONO", "STEREO", "DOWNMIX", "FADE_IN", "FADE_OUT", "CONCAT")]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.wav = fake_audio(self.tmp, "voice.wav", channels=2)
        self.mono = fake_audio(self.tmp, "narration.wav", channels=1)
        self.mp4 = fake_media(self.tmp, "talk.mp4")
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def _svc(self, caps=None, lufs=-11.0):
        from video_agent.tools import ToolRouter
        from video_agent.tools.audio_production import AudioProductionAdapter, AudioProductionSkill
        ad = AudioProductionAdapter(AudioProductionSkill([sys.executable, self.FAKE], None, {}), workspace=self.tmp, allowed_inputs=[str(Path(self.wav).parent)], ffmpeg_skill_dir=self.tmp)
        return make_service(self.tmp, caps=caps or FakeCaps(extra=self.CAPS), adapter=ToolRouter([FakeAdapter(lufs=lufs), ad]))

    def test_requirements_and_refusals(self):
        from video_agent.agent.audio import EditRequirementError, parse_audio_requirements
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement

        def parse(**kv):
            return parse_audio_requirements(requirement_map([Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in kv.items()]))
        a = parse(**{"audio.production": True, "audio.gain": -3, "audio.fade_in": 0.5, "audio.channels": "mono", "audio.concat": True, "audio.concat.crossfade": 0.5, "audio.sample_rate": 44100})
        self.assertEqual((a["production"], a["gain"], a["fade_in"], a["channels"], a["concat"], a["crossfade"], a["sample_rate"]), (True, -3.0, 0.5, "mono", True, 0.5, 44100))
        self.assertEqual(parse()["production"], False); self.assertEqual(parse(**{"audio.production": "false"})["production"], False)
        self.assertFalse(parse_audio_requirements(requirement_map([Requirement(key="audio.production", value=True, provenance="DEFAULT", source="d")]))["production"], "a DEFAULT never switches the path on")
        for bad, msg in (({"audio.gain": -3}, "ambiguous"), ({"audio.production": True, "audio.gain": 0}, "changes nothing"), ({"audio.production": True, "audio.gain": 90}, "within"),
                         ({"audio.production": True, "audio.fade_out": 0}, "within"), ({"audio.production": True, "audio.channels": "5.1"}, "mono or stereo"),
                         ({"audio.production": True, "audio.sample_rate": 12345}, "one of"), ({"audio.production": True, "audio.concat.crossfade": 1}, "needs audio.concat"),
                         ({"audio.production": "maybe"}, "true or false")):
            with self.assertRaises(EditRequirementError, msg=str(bad)) as cm:
                parse(**bad)
            self.assertIn(msg, str(cm.exception), str(bad))
        svc = self._svc()
        with self.assertRaises(ValueError):
            svc.plan([self.wav], "generic", user_requirements={"audio.production": True, "audio.gain": 90})
        # without the switch nothing changes: the plan of an audio-only asset is the PR #18 plan (reference cut, no audio.* operation)
        ir = svc.plan([self.wav], "youtube")
        self.assertEqual([s["skill"] for s in ir.doc["plan"]["steps"]], ["silence_cleanup", "loudness_normalization", "delivery_export", "delivery_check"])
        self.assertEqual([op["type"] for op in ir.doc["audio"]["operations"]], ["audio.loudness"]); self.assertNotIn("input", ir.doc["audio"]["operations"][0])

    def test_decisions_plan_ir_and_blocks(self):
        svc = self._svc()
        # A: audio-only stereo asset: silence decisions → audio.cut; loudness decision → NORMALIZE; explicit gain / mono / fade out
        ir = svc.plan([self.wav], "generic", user_requirements={"audio.production": True, "audio.gain": -3, "audio.channels": "mono", "audio.fade_out": 1.0, "audio.normalize": True, "audio.loudness.target_lufs": -16})
        d = ir.doc; a_id = list(d["assets"])[0]
        self.assertEqual(d["plan"]["status"], "APPROVED", d["plan"]["summary"]); self.assertEqual(svc.validate(ir).errors, [])
        self.assertEqual([s["skill"] for s in d["plan"]["steps"]], ["audio_cut", "audio_gain", "audio_mono", "audio_fade_out", "audio_normalize"])
        self.assertTrue(all(s["tool"] == "audio-production/run" for s in d["plan"]["steps"]))
        ops = d["audio"]["operations"]
        self.assertEqual([op["type"] for op in ops], ["audio.cut", "audio.gain", "audio.mono", "audio.fade_out", "audio.loudness"])
        self.assertEqual(ops[0]["remove"], [[0.0, 2.85], [13.85, 16.0]]); self.assertEqual(ops[0]["temporal_scope"], {"start": 0.0, "end": 11.0})
        self.assertEqual((ops[1]["input"], ops[1]["output"], ops[1]["gain_db"]), (f"{a_id}_cut", f"{a_id}_gain", -3.0))
        self.assertEqual((ops[4]["input"], ops[4]["target_lufs"], ops[4]["tolerance_lu"]), (f"{a_id}_fade_out", -16.0, 2.0))
        self.assertEqual(d["video"]["operations"], [], "no video operation on the audio path")
        dec = {x["subject"]: x for x in d["decisions"]}
        self.assertEqual((dec["audio.channels"]["type"], dec["audio.channels"]["params"]["operation"], dec["audio.channels"]["params"]["channels"]), ("TRANSFORM", "audio.mono", 2))
        self.assertIn("requirement", dec["audio.gain"]["basis"]["evidence_classes"]); self.assertIn("observation", dec["audio.gain"]["basis"]["evidence_classes"])
        self.assertEqual(dec["audio.loudness"]["basis"]["approval"]["key"], "audio.loudness.approval"); self.assertEqual(dec["audio.gain"]["basis"]["approval"]["key"], "audio.gain.approval")
        self.assertNotIn("audio.extract", dec, "an audio-only asset needs no extraction decision")
        # determinism modulo per-project ids
        ir2 = svc.plan([self.wav], "generic", user_requirements={"audio.production": True, "audio.gain": -3, "audio.channels": "mono", "audio.fade_out": 1.0, "audio.normalize": True, "audio.loudness.target_lufs": -16})
        norm = lambda doc: json.dumps(doc["audio"]["operations"], sort_keys=True).replace(list(doc["assets"])[0], "A")   # noqa: E731
        import re
        self.assertEqual(re.sub(r"dec_[0-9a-f]{10}", "dec", norm(d)), re.sub(r"dec_[0-9a-f]{10}", "dec", norm(ir2.doc)))
        # B: a video container on the audio path: the audio is delivered (CONFIRM decision audio.extract; the generic switch does not waive it — ADR-033)
        irb = svc.plan([self.mp4], "generic", user_requirements={"audio.production": True, "audio.fade_in": 0.5})
        decb = {x["subject"]: x for x in irb.doc["decisions"]}
        self.assertEqual((decb["audio.extract"]["type"], decb["audio.extract"]["basis"]["approval"]["key"], decb["audio.extract"]["approval"]), ("TRANSFORM", "audio.extract.approval", "CONFIRM"))
        self.assertEqual(irb.doc["plan"]["status"], "REVIEW")
        self.assertEqual([s["skill"] for s in irb.doc["plan"]["steps"]], ["audio_cut", "audio_fade_in"]); self.assertEqual(svc.validate(irb).errors, [])
        # KEEP: the target layout already holds → no operation
        irk = svc.plan([self.mono], "generic", user_requirements={"audio.production": True, "audio.channels": "mono"})
        deck = {x["subject"]: x for x in irk.doc["decisions"]}
        self.assertEqual((deck["audio.channels"]["type"], deck["audio.channels"]["approval"]), ("KEEP", "AUTO")); self.assertEqual([s["skill"] for s in irk.doc["plan"]["steps"]], ["audio_cut"], "the silence cut only: no channel step")
        # STEREO from mono
        irs = svc.plan([self.mono], "generic", user_requirements={"audio.production": True, "audio.channels": "stereo"})
        self.assertEqual([op["type"] for op in irs.doc["audio"]["operations"]], ["audio.cut", "audio.stereo"])
        # C: two audio assets → audio concat with crossfade, mono on the programme (widest input = 2 ch), normalise once on the programme
        irc = svc.plan([self.wav, self.mono], "generic", user_requirements={"audio.production": True, "audio.concat": True, "audio.concat.crossfade": 0.5, "audio.channels": "mono", "audio.normalize": True, "audio.loudness.target_lufs": -16})
        dc = irc.doc; ids = list(dc["assets"])
        self.assertEqual(dc["plan"]["status"], "APPROVED", dc["plan"]["summary"]); self.assertEqual(svc.validate(irc).errors, [])
        self.assertEqual([s["skill"] for s in dc["plan"]["steps"]], ["audio_cut", "audio_cut", "audio_concat", "audio_mono", "audio_normalize"])
        cat = next(op for op in dc["audio"]["operations"] if op["type"] == "audio.concat")
        self.assertEqual((cat["asset"], cat["inputs"], cat["output"], cat["crossfade"]), ("programme_audio", ids, "programme_audio", 0.5))
        self.assertEqual(cat["timeline_duration"], 11.0 + 11.0 - 0.5, "both inputs are cut to 11 s, the crossfade overlaps 0.5 s"); self.assertEqual([s["input"] for s in cat["segments"]], ids)
        self.assertEqual([op["asset"] for op in dc["audio"]["operations"] if op["type"] == "audio.loudness"], ["programme_audio"])
        # BLOCKs: no audio stream, audio path + video edit, video preset profile, sample rate without normalisation, 1-channel → mono impossible? (mono from 1ch is KEEP), concat with one input
        silent = fake_media(self.tmp, "mute.mp4"); Path(silent).write_bytes(b"\x01" * 64)   # distinct bytes: the observation cache is keyed by content
        svc_noaudio = self._svc(); svc_noaudio._adapter.adapters[0].audio = False
        irn = svc_noaudio.plan([silent], "generic", user_requirements={"audio.production": True, "audio.gain": -3})
        self.assertEqual([x["subject"] for x in irn.doc["decisions"] if x["approval"] == "BLOCK"], ["audio.production"]); self.assertEqual(irn.doc["plan"]["status"], "BLOCKED")
        for reqs, subjects in (({"audio.production": True, "edit.speed": 2}, {"audio.production", "video.speed"}), ({"audio.production": True, "audio.sample_rate": 44100}, {"audio.sample_rate"}),
                               ({"audio.production": True, "audio.concat": True}, {"audio.concat"})):
            irx = svc.plan([self.mono], "generic", user_requirements=reqs)
            self.assertTrue(subjects <= {x["subject"] for x in irx.doc["decisions"] if x["approval"] == "BLOCK"}, reqs); self.assertEqual(irx.doc["plan"]["status"], "BLOCKED", reqs)
        irp = svc.plan([self.wav], "youtube", user_requirements={"audio.production": True, "audio.gain": -3})
        self.assertIn("audio.production", {x["subject"] for x in irp.doc["decisions"] if x["approval"] == "BLOCK"}); self.assertEqual(irp.doc["plan"]["status"], "BLOCKED")
        # a video container with nothing to do on the audio path: BLOCK (an audio deliverable needs at least one operation)
        quiet = fake_media(self.tmp, "quiet.mp4"); Path(quiet).write_bytes(b"\x02" * 64)   # distinct bytes (observation cache)
        svc_quiet = self._svc(); svc_quiet._adapter.adapters[0].silences = []
        irq = svc_quiet.plan([quiet], "generic", user_requirements={"audio.production": True})
        self.assertIn("audio.production", {x["subject"] for x in irq.doc["decisions"] if x["approval"] == "BLOCK"})
        # capability gating: no audio-production capability → capability BLOCK decisions, steps without a tool, plan BLOCKED, no fallback to the reference engine
        svc_nocap = self._svc(caps=FakeCaps())
        irg = svc_nocap.plan([self.wav], "generic", user_requirements={"audio.production": True, "audio.gain": -3})
        self.assertEqual(sorted({x["subject"] for x in irg.doc["decisions"] if x["approval"] == "BLOCK"}), ["capability.audio_cut", "capability.audio_gain"])
        self.assertTrue(all(s["tool"] is None for s in irg.doc["plan"]["steps"])); self.assertEqual(irg.doc["plan"]["status"], "BLOCKED")
        self.assertFalse(any(s["tool"] and s["tool"].startswith("ffmpeg-skill/") for s in irg.doc["plan"]["steps"]), "no fallback")
        from video_agent.capabilities.resolver import Capability
        caps = FakeCaps(extra=self.CAPS).resolve(); caps["audio-production:GAIN"] = Capability("audio-production:GAIN", "UNKNOWN", "doctor unknown", {})
        self.assertEqual(svc.registry.missing_capabilities("audio_gain", caps), ["audio-production:GAIN"]); self.assertIsNone(svc.registry.select_tool("audio_gain", caps, lambda t: True)[0])

    def test_validator_compiler_and_end_to_end(self):
        from video_agent.execution.compiler import lower_audio_loudness, lower_audio_op
        from video_agent.project.ir import ProjectIR
        self.assertEqual(lower_audio_loudness("audio-production/run", {"type": "audio.loudness", "asset": "a", "target_lufs": -16.0, "true_peak": -1.5, "tolerance_lu": 1.0, "sample_rate": 44100}, "a_cut", "a_loudnorm"),
                         {"operation": "NORMALIZE", "input": "a_cut", "target_lufs": -16.0, "true_peak_db": -1.5, "tolerance_lufs": 1.0, "sample_rate": 44100, "output": "a_loudnorm"})
        self.assertEqual(lower_audio_loudness("ffmpeg-skill/loudness", {"type": "audio.loudness", "asset": "a", "target_lufs": -16.0, "true_peak": -1.5}, "a", "o"), {"input": "a", "lufs": -16.0, "tp": -1.5, "output": "o"})
        self.assertEqual(lower_audio_op("audio-production/run", {"type": "audio.cut", "asset": "a", "remove": [[0.0, 2.0]], "filter": "x"}, "a", "o"), {"operation": "CUT", "input": "a", "remove": [[0.0, 2.0]], "output": "o"})
        self.assertEqual(lower_audio_op("audio-production/run", {"type": "audio.concat", "asset": "p", "inputs": ["a", "b"], "crossfade": 0.5}, ["a_cut", "b"], "p"), {"operation": "CONCAT", "inputs": ["a_cut", "b"], "crossfade": 0.5, "output": "p"})
        with self.assertRaises(CompileError):
            lower_audio_op("ffmpeg-skill/cut", {"type": "audio.cut", "asset": "a", "remove": [[0.0, 2.0]]}, "a", "o")
        svc = self._svc()
        reqs = {"audio.production": True, "audio.gain": -3, "audio.channels": "mono", "audio.fade_out": 1.0, "audio.normalize": True, "audio.loudness.target_lufs": -16}
        ir = svc.plan([self.wav], "generic", user_requirements=reqs)
        base = json.loads(json.dumps(ir.doc))

        def errors(fn):
            doc = json.loads(json.dumps(base)); fn(doc)
            return validate_ir(ProjectIR(doc), check_paths=False, registry=svc.registry).errors

        def op(doc, t):
            return next(o for o in doc["audio"]["operations"] if o["type"] == t)
        self.assertEqual(errors(lambda doc: None), [])
        self.assertTrue(any("additional properties" in e.lower() for e in errors(lambda doc: op(doc, "audio.gain").update(filter="volume=2"))))
        self.assertTrue(any("gain_db" in e for e in errors(lambda doc: op(doc, "audio.gain").update(gain_db=99))))
        self.assertTrue(any("duration" in e for e in errors(lambda doc: op(doc, "audio.fade_out").update(duration=0))))
        self.assertTrue(any("remove everything" in e for e in errors(lambda doc: op(doc, "audio.cut").update(remove=[[0.0, 16.0]]))))
        self.assertTrue(any("exceeds asset duration" in e for e in errors(lambda doc: op(doc, "audio.cut").update(remove=[[0.0, 30.0]]))))
        self.assertTrue(any("out of the fixed audio order" in e for e in errors(lambda doc: doc["audio"]["operations"].append(dict(op(doc, "audio.gain"))))))
        self.assertTrue(any("has no plan step" in e for e in errors(lambda doc: doc["plan"]["steps"].remove(next(s for s in doc["plan"]["steps"] if s["skill"] == "audio_mono")))))
        self.assertTrue(any("video operations conflict" in e for e in errors(lambda doc: doc["video"]["operations"].append({"type": "video.trim", "asset": list(doc["assets"])[0], "keep": [[0.0, 5.0]], "accurate": False, "decision_ids": []}))))
        self.assertTrue(any("not a declared tool" in e for e in errors(lambda doc: next(s for s in doc["plan"]["steps"] if s["skill"] == "audio_gain").update(tool="ffmpeg-skill/audio"))))
        self.assertTrue(any("not a domain parameter" in e for e in errors(lambda doc: next(s for s in doc["plan"]["steps"] if s["skill"] == "audio_gain")["params"].update(argv=["x"]))))
        self.assertTrue(any("tolerance_lu / sample_rate exist only" in e for e in errors(lambda doc: (op(doc, "audio.loudness").pop("input"), op(doc, "audio.loudness").pop("output")))))
        self.assertTrue(any("enum" in e or "audio.mix" in e for e in errors(lambda doc: op(doc, "audio.gain").update(type="audio.mix"))))
        # compile: every step on audio-production/run, WAV intermediates under the job, chained idempotency keys
        ops, paths = compile_ir(ir, str(Path(self.tmp) / "job"))
        self.assertEqual([(o.tool, o.args["operation"]) for o in ops], [("audio-production/run", t) for t in ("CUT", "GAIN", "MONO", "FADE_OUT", "NORMALIZE")])
        self.assertTrue(all(paths[o.outputs[0]].endswith(".wav") for o in ops)); self.assertEqual(ops[4].args["tolerance_lufs"], 2.0)
        self.assertEqual(len({o.idempotency_key for o in ops}), 5)
        for o in ops:
            self.assertFalse(any(k in json.dumps(o.args).lower() for k in ("argv", "command", "filter", "shell")))
        # end to end through the fake Skill: QA on the audio deliverable (duration from the IR, mono expected, loudness target), artifact, provenance, resume, failures
        p = str(Path(self.tmp) / "audio.json"); save_ir(ir, p)
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_AP_CALLS"] = log
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["execution"]["status"], "COMPLETED", out["execution"]); self.assertEqual(out["status"], "COMPLETED", out.get("qa"))
        items = {i["name"]: i for i in out["qa"]["items"]}
        self.assertEqual((items["duration"]["observed"], items["duration"]["status"]), (11.0, "PASS")); self.assertEqual(items["audio_only"]["status"], "PASS")
        self.assertEqual(items["loudness"]["status"], "PASS"); self.assertNotIn("channels", items, "mono was planned: no channel warning")
        self.assertNotIn("video_stream", items)
        a_id = list(ir.doc["assets"])[0]
        self.assertTrue(out["paths"][f"{a_id}_delivery_main"].endswith("_loudnorm.wav"))
        prov = json.loads((Path(self.tmp) / "jobs" / out["job"]["id"] / "provenance.json").read_text())
        rows = prov["operations"]
        self.assertEqual([r["skill"] for r in rows], ["audio_cut", "audio_gain", "audio_mono", "audio_fade_out", "audio_normalize"])
        for r in rows:
            self.assertTrue(r["decision"]); self.assertEqual((r["skill_package"], r["tool_version"]), ("audio-production", pinned_version("audio-production")))
            self.assertTrue(r["skill_result"]["artifact"]["sha256"]); self.assertEqual(r["skill_result"]["observation"]["provenance"], "OBSERVED"); self.assertEqual(r["skill_result"]["operation"]["skill"], "audio-production")
        self.assertEqual([o["kind"] for o in prov["skill_observations"]], ["media.probe"] * 5 + ["loudness"])
        self.assertEqual(prov["skill_observations"][-1]["data"]["target_lufs"], -16.0)
        calls = [json.loads(l) for l in Path(log).read_text().splitlines() if json.loads(l)["cmd"] == "run"]
        self.assertEqual(len(calls), 5); self.assertTrue(all(c["argv"][:3] == ["run", "-", "--json"] for c in calls))
        Path(log).unlink()
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"])
        self.assertEqual(out2["execution"]["status"], "COMPLETED"); self.assertEqual(len(out2["execution"]["skipped"]), 5); self.assertFalse(os.path.exists(log))
        os.environ["FAKE_AP_MODE"] = "validation_error"
        o3 = svc.render(load_ir(p), p)
        self.assertEqual((o3["execution"]["status"], [(r["class"], r["action"]) for r in o3["execution"]["recovery"]]), ("FAILED", [("SKILL_ERROR", "BLOCK")]))
        os.environ["FAKE_AP_MODE"] = "output_missing"
        o4 = svc.render(load_ir(p), p)
        self.assertEqual(o4["execution"]["status"], "FAILED"); self.assertEqual(o4["execution"]["failed_op"], ops[0].id)
        os.environ["FAKE_AP_MODE"] = "tool_error"
        o5 = svc.render(load_ir(p), p)
        self.assertEqual([r["class"] for r in o5["execution"]["recovery"]], ["UNKNOWN", "UNKNOWN"])
        os.environ.pop("FAKE_AP_MODE", None)
        # the concat programme end to end: duration = 11 + 11 - 0.5 from the IR
        irc = svc.plan([self.wav, self.mono], "generic", user_requirements={"audio.production": True, "audio.concat": True, "audio.concat.crossfade": 0.5, "audio.normalize": True, "audio.loudness.target_lufs": -16})
        pc = str(Path(self.tmp) / "cat.json"); save_ir(irc, pc)
        oc = svc.render(load_ir(pc), pc, approve=["all"])
        self.assertEqual(oc["execution"]["status"], "COMPLETED", oc["execution"])
        self.assertEqual(next(i for i in oc["qa"]["items"] if i["name"] == "duration")["observed"], 21.5)
        self.assertTrue(oc["paths"]["programme_audio_delivery_main"].endswith("programme_audio_loudnorm.wav"))


class AudioExtractConfirmTests(unittest.TestCase):
    """ADR-033: `audio.production=true` only enables the audio path
    it never waives the CONFIRM of `audio.extract` (a video container
    delivered as audio only). Only the dedicated explicit requirement `audio.extract=true` (USER) does, through the same engine rule every
    other operation uses. Every audio operation of the container cites the extraction decision, so a rejection is rejected-cited and a
    revision never quietly extracts
    resume, the compiler and a tampered IR cannot bypass the gate."""

    FAKE = AudioProductionPathTests.FAKE
    CAPS = AudioProductionPathTests.CAPS

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mp4 = fake_media(self.tmp, "talk.mp4")
        self.wav = fake_audio(self.tmp, "voice.wav", channels=2)
        self.calls = str(Path(self.tmp) / "calls.jsonl")
        os.environ["FAKE_AP_CALLS"] = self.calls
        os.environ.pop("FAKE_AP_MODE", None)

    def tearDown(self):
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def _svc(self):
        from video_agent.tools import ToolRouter
        from video_agent.tools.audio_production import AudioProductionAdapter, AudioProductionSkill
        ad = AudioProductionAdapter(AudioProductionSkill([sys.executable, self.FAKE], None, {}), workspace=self.tmp, allowed_inputs=[str(Path(self.mp4).parent)], ffmpeg_skill_dir=self.tmp)
        return make_service(self.tmp, caps=FakeCaps(extra=self.CAPS), adapter=ToolRouter([FakeAdapter(lufs=-11.0), ad]))

    def _runs(self):
        if not os.path.exists(self.calls):
            return 0
        return sum(1 for line in Path(self.calls).read_text(encoding="utf-8").splitlines() if json.loads(line)["cmd"] == "run")

    def _plan(self, svc, reqs, name="p"):
        ir = svc.plan([self.mp4], "generic", user_requirements=reqs)
        p = str(Path(self.tmp) / f"{name}.json")
        save_ir(ir, p)
        return ir, p

    def test_case1_generic_switch_keeps_confirm(self):
        svc = self._svc()
        ir, p = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5})
        dec = {x["subject"]: x for x in ir.doc["decisions"]}
        ex = dec["audio.extract"]
        self.assertEqual((ex["approval"], ex["status"], ex["basis"]["approval"]["resolved"]), ("CONFIRM", "PROPOSED", "CONFIRM"))
        self.assertFalse(any("waived" in n for n in ex["basis"]["approval"]["notes"]), ex["basis"]["approval"]["notes"])
        self.assertEqual(ir.doc["plan"]["status"], "REVIEW", "the switch enables the path; the extraction still needs confirmation")
        self.assertEqual(svc.validate(ir).errors, [])
        # every audio operation and step of the container cites the extraction (a pending CONFIRM keeps them PROPOSED, never executable)
        self.assertTrue(all(ex["id"] in op["decision_ids"] for op in ir.doc["audio"]["operations"]), ir.doc["audio"]["operations"])
        self.assertTrue(all(ex["id"] in s["decision_ids"] for s in ir.doc["plan"]["steps"] if s["skill"].startswith("audio_")))
        self.assertTrue(all(ex["id"] in t["decision_ids"] for t in ir.doc["delivery"]["targets"]))
        # without an explicit approval nothing runs: no job execution, no Skill process
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "WAITING_FOR_APPROVAL", out)
        self.assertIn(ex["id"], [x["id"] for x in out["pending"]])
        self.assertEqual(self._runs(), 0)
        # the same request through the CLI --set path: still CONFIRM (no option waives it)
        from video_agent.cli import _kv
        ir2 = svc.plan([self.mp4], "generic", user_requirements=_kv(["audio.production=true", "audio.fade_in=0.5"]))
        self.assertEqual(next(x for x in ir2.doc["decisions"] if x["subject"] == "audio.extract")["approval"], "CONFIRM")
        # approving the decision explicitly is the way through (existing approval mechanism): then it renders and the Skill runs
        out2 = svc.render(load_ir(p), p, approve=[ex["id"]])
        self.assertEqual(out2["execution"]["status"], "COMPLETED", out2)
        self.assertGreater(self._runs(), 0)
        d2 = load_ir(p).doc
        self.assertEqual(next(x for x in d2["decisions"] if x["subject"] == "audio.extract")["status"], "APPROVED")
        self.assertEqual(d2["execution"]["reviews"][ex["id"]]["action"], "APPROVED")

    def test_case2_dedicated_requirement_waives(self):
        from video_agent.agent.audio import EditRequirementError, parse_audio_requirements
        from video_agent.agent.decision_engine import resolve_approval
        from video_agent.agent.requirements import requirement_map
        from video_agent.models import Requirement
        svc = self._svc()
        ir, p = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5, "audio.extract": True})
        ex = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.extract")
        self.assertEqual((ex["approval"], ex["basis"]["approval"]["resolved"], ex["basis"]["approval"]["provenance"]), ("AUTO", "AUTO", "DEFAULT"))
        self.assertTrue(any("CONFIRM waived" in n and "audio.extract" in n for n in ex["basis"]["approval"]["notes"]), ex["basis"]["approval"]["notes"])
        self.assertIn("audio.extract", ex["reason"])
        self.assertEqual(ir.doc["plan"]["status"], "APPROVED")
        self.assertEqual(svc.validate(ir).errors, [])
        req_ids = {r["id"] for r in ir.doc["requirements"] if r["key"] == "audio.extract"}
        self.assertTrue(req_ids & set(ex["evidence"]), "the dedicated requirement is evidence of the decision")
        out = svc.render(load_ir(p), p)
        self.assertEqual(out["execution"]["status"], "COMPLETED", out)
        # audio.extract=false is not a confirmation; audio.extract without the switch is an ambiguous request (refused like every audio.<op>)
        irf = svc.plan([self.mp4], "generic", user_requirements={"audio.production": True, "audio.fade_in": 0.5, "audio.extract": False})
        self.assertEqual(next(x for x in irf.doc["decisions"] if x["subject"] == "audio.extract")["approval"], "CONFIRM")
        with self.assertRaises(ValueError):
            svc.plan([self.mp4], "generic", user_requirements={"audio.extract": True})
        with self.assertRaises(EditRequirementError):
            parse_audio_requirements(requirement_map([Requirement(key="audio.production", value=True, provenance="USER", source="cli"), Requirement(key="audio.extract", value="maybe", provenance="USER", source="cli")]))
        # only a USER requirement waives (engine rule): a PROFILE / DEFAULT `audio.extract` never does, and a CONSTRAINT keeps CONFIRM
        rules = resolve_rules([])
        for prov in ("PROFILE", "DEFAULT", "SYSTEM"):
            self.assertEqual(resolve_approval(rules, "audio.extract.approval", "CONFIRM", explicit=Requirement(key="audio.extract", value=True, provenance=prov, source="x"))["approval"], "CONFIRM", prov)
        hard = resolve_rules([Rule("c", "CONSTRAINT", "PROFILE", "audio.extract.approval", "CONFIRM", "profile")])
        self.assertEqual(resolve_approval(hard, "audio.extract.approval", "CONFIRM", explicit=Requirement(key="audio.extract", value=True, provenance="USER", source="cli"))["approval"], "CONFIRM")

    def test_case3_other_audio_operations_unchanged(self):
        svc = self._svc()
        ir = svc.plan([self.wav], "generic", user_requirements={"audio.production": True, "audio.gain": -3, "audio.fade_out": 1.0})
        dec = {x["subject"]: x for x in ir.doc["decisions"]}
        self.assertNotIn("audio.extract", dec, "an audio-only asset needs no extraction decision")
        self.assertEqual((dec["audio.gain"]["approval"], dec["audio.fade_out"]["approval"], ir.doc["plan"]["status"]), ("AUTO", "AUTO", "APPROVED"), "their own explicit requirements still waive their CONFIRM")
        self.assertEqual([s["skill"] for s in ir.doc["plan"]["steps"]], ["audio_cut", "audio_gain", "audio_fade_out"])
        # on the container the other operations keep their own approvals; only the extraction is pending
        irc = svc.plan([self.mp4], "generic", user_requirements={"audio.production": True, "audio.gain": -3})
        decc = {x["subject"]: x for x in irc.doc["decisions"]}
        self.assertEqual((decc["audio.gain"]["approval"], decc["audio.extract"]["approval"]), ("AUTO", "CONFIRM"))
        self.assertEqual([d["subject"] for d in irc.pending_confirmations()], ["audio.extract"])

    def test_case4_block_is_never_waived(self):
        svc = self._svc()
        for reqs in ({"audio.production": True, "audio.fade_in": 0.5, "audio.extract.approval": "BLOCK"},
                     {"audio.production": True, "audio.fade_in": 0.5, "audio.extract": True, "audio.extract.approval": "BLOCK"}):
            ir, p = self._plan(svc, reqs, name="b")
            ex = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.extract")
            self.assertEqual((ex["approval"], ex["status"], ir.doc["plan"]["status"]), ("BLOCK", "BLOCKED", "BLOCKED"), reqs)
            out = svc.render(load_ir(p), p, approve=["all"])
            self.assertEqual(out["status"], "BLOCKED", out)
            self.assertEqual(self._runs(), 0)

    def test_case5_revision_reject_and_revise(self):
        svc = self._svc()
        ir, p = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5})
        ex = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.extract")
        svc.reject(load_ir(p), p, [ex["id"]], reason="the picture must stay", who="reviewer")
        self.assertEqual(load_ir(p).doc["plan"]["status"], "REJECTED")
        out = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out["status"], "BLOCKED", "a rejected extraction is cited by every audio operation: nothing runs")
        self.assertEqual(self._runs(), 0)
        self.assertTrue(svc.validate(load_ir(p)).errors, "the validator reports the rejected citation too")
        rev = svc.revise(load_ir(p), p, who="editor")
        self.assertTrue(rev["created"])
        self.assertIn("audio.extract", {d["subject"] for d in rev["dropped_proposals"]})
        v2 = load_ir(p).doc
        self.assertEqual([s for s in v2["plan"]["steps"] if s["skill"].startswith("audio_")], [], "no audio operation on the container without its extraction decision")
        self.assertEqual(v2["audio"]["operations"], [])
        self.assertTrue(any("extraction was rejected" in s for s in v2["plan"]["summary"]))
        self.assertNotIn("audio.extract", {d["subject"] for d in v2["decisions"] if d["status"] != "REJECTED"})
        # the revision drops the whole audio path (nothing left cites the rejected extraction), so v2 is a no-op
        # delivery plan; approving it explicitly (--approve all, nothing pending) completes it without running
        # a single audio operation — a rejection never revives as a silent Skill run
        out2 = svc.render(load_ir(p), p, approve=["all"])
        self.assertEqual(out2["status"], "COMPLETED")
        self.assertEqual(self._runs(), 0)
        # approve instead of reject: v1 approval is recorded, the render runs; a later revision needs its own approval again
        ir2, p2 = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5}, name="ok")
        ex2 = next(x for x in ir2.doc["decisions"] if x["subject"] == "audio.extract")
        svc.approve(load_ir(p2), p2, [ex2["id"]], who="reviewer")
        self.assertEqual(load_ir(p2).doc["plan"]["status"], "APPROVED")
        svc.revise(load_ir(p2), p2, feedback="louder", user_requirements={"audio.production": True, "audio.gain": 3}, who="editor")
        v2b = load_ir(p2)
        self.assertEqual(v2b.version, 2)
        self.assertEqual(next(x for x in v2b.doc["decisions"] if x["subject"] == "audio.extract")["status"], "PROPOSED", "approval is never inherited by a revision")
        self.assertNotEqual(svc.render(v2b, p2)["status"], "COMPLETED")
        self.assertEqual(self._runs(), 0)

    def test_case6_resume_never_bypasses(self):
        svc = self._svc()
        ir, p = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5})
        ex = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.extract")
        out = svc.render(load_ir(p), p, approve=[ex["id"]])
        self.assertEqual(out["execution"]["status"], "COMPLETED")
        runs = self._runs()
        self.assertGreater(runs, 0)
        out2 = svc.render(load_ir(p), p, resume=out["job"]["id"])
        self.assertEqual(out2["execution"]["status"], "COMPLETED")
        self.assertTrue(out2["execution"]["skipped"])
        self.assertEqual(self._runs(), runs, "resume reused every operation")
        # a fresh plan of the same request (extraction PROPOSED again) cannot borrow the earlier job: the gate comes first
        ir3, p3 = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5}, name="again")
        out3 = svc.render(load_ir(p3), p3, resume=out["job"]["id"])
        self.assertEqual(out3["status"], "WAITING_FOR_APPROVAL", out3)
        self.assertEqual(self._runs(), runs)

    def test_case7_explain(self):
        svc = self._svc()
        for reqs, want, absent in (({"audio.production": True, "audio.fade_in": 0.5}, "CONFIRM", "waived"), ({"audio.production": True, "audio.fade_in": 0.5, "audio.extract": True}, "AUTO", None),
                                   ({"audio.production": True, "audio.fade_in": 0.5, "audio.extract.approval": "BLOCK"}, "BLOCK", None)):
            ir = svc.plan([self.mp4], "generic", user_requirements=reqs)
            rows = Service.explain_decision(ir.doc, "audio.extract")
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["decision"]["approval"], want, reqs)
            basis = row["basis"]
            blob = json.dumps(row)
            self.assertIn("audio.extract.approval", blob)
            self.assertTrue(any(b.get("kind") == "approval" for b in basis), basis)
            if absent:
                self.assertNotIn(absent, blob)
            if want == "AUTO":
                self.assertIn("CONFIRM waived", blob)
                self.assertIn("audio.extract from", blob)
            self.assertTrue(any(e.get("kind") == "requirement" for e in row["evidence"]), "the switch (and the confirmation) are requirement evidence")
        # CLI text
        import contextlib
        import io
        from video_agent.cli import main as cli_main
        p = str(Path(self.tmp) / "e.json")
        save_ir(ir, p)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--workspace", self.tmp, "explain", p, "--decision", "audio.extract"])
        self.assertEqual(rc, 0)
        self.assertIn("audio.extract.approval", buf.getvalue())

    def test_case8_ir_validator_and_compiler_cannot_bypass(self):
        from video_agent.project.ir import ProjectIR
        svc = self._svc()
        ir, p = self._plan(svc, {"audio.production": True, "audio.fade_in": 0.5})
        ex = next(x for x in ir.doc["decisions"] if x["subject"] == "audio.extract")
        self.assertEqual(svc.validate(ir).errors, [])
        blob = json.dumps(ir.doc)
        for key in ("bypass", "waiver", "skip_confirm", "auto_approve"):
            self.assertNotIn(key, blob)
        # an IR whose approval was edited after planning is refused by the validator and never rendered
        doc = json.loads(blob)
        next(x for x in doc["decisions"] if x["subject"] == "audio.extract")["approval"] = "AUTO"
        errs = validate_ir(ProjectIR(doc), check_paths=False, registry=svc.registry).errors
        self.assertTrue(any("differs from the resolved approval" in e for e in errs), errs)
        doc["plan"]["status"] = "APPROVED"   # rewriting the derived statuses as well does not help
        for st in doc["plan"]["steps"]:
            st["status"] = "APPROVED"
        errs = validate_ir(ProjectIR(doc), check_paths=False, registry=svc.registry).errors
        self.assertTrue(any("differs from the resolved approval" in e for e in errs), errs)
        save_ir(ProjectIR(doc), p)
        self.assertEqual(svc.render(load_ir(p), p)["status"], "FAILED")
        self.assertEqual(self._runs(), 0)
        # a status forged to APPROVED without a review record is refused too
        doc = json.loads(blob)
        next(x for x in doc["decisions"] if x["subject"] == "audio.extract")["status"] = "APPROVED"
        errs = validate_ir(ProjectIR(doc), check_paths=False, registry=svc.registry).errors
        self.assertTrue(any("without an APPROVED review record" in e for e in errs), errs)
        save_ir(ProjectIR(doc), p)
        self.assertEqual(svc.render(load_ir(p), p)["status"], "FAILED")
        self.assertEqual(self._runs(), 0)
        # the compiler is reached only through the render gate; compiled operations carry the decision id, not an approval
        ops, _ = compile_ir(ir, str(Path(self.tmp) / "job"))
        self.assertTrue(all(ex["id"] in o.decision_ids for o in ops if o.tool == "audio-production/run"))
        self.assertNotIn("approval", json.dumps([o.args for o in ops]))
        # steps that cite the pending extraction are PROPOSED, not executable
        from video_agent.agent.production_plan import executable_steps
        self.assertEqual([s for s in executable_steps(ir.doc) if s.startswith(("step_cut", "step_fade"))], [])


class RevisionIntegrityTests(unittest.TestCase):
    """ADR-034: an approved v1 can be revised. The USER_DECISION events of v1 travel with the project as review history and cite the
    decision of the version they reviewed; v2's active decisions are its own (PROPOSED, never pre-approved), v1's review records are
    kept verbatim in revision.history[].reviews, and a citation that is not recorded there is refused."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_media(self.tmp)
        self.svc = make_service(self.tmp)

    def _approved_v1(self):
        ir = self.svc.plan([self.src], "conference")   # conference: leading / trailing silence trims are CONFIRM
        p = str(Path(self.tmp) / "conf.json")
        save_ir(ir, p)
        pending = [d["id"] for d in ir.pending_confirmations()]
        self.assertTrue(pending)
        self.svc.approve(load_ir(p), p, pending, who="reviewer")
        v1 = load_ir(p)
        self.assertEqual((v1.doc["plan"]["status"], v1.doc["revision"]["approved_plan_version"]), ("APPROVED", 1))
        return p, v1, pending

    def test_1_approved_v1_revise_v2_validates(self):
        p, v1, pending = self._approved_v1()
        out = self.svc.revise(load_ir(p), p, feedback="a touch quieter", user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        self.assertTrue(out["created"])
        v2 = load_ir(p)
        self.assertEqual(v2.version, 2)
        self.assertEqual(self.svc.validate(v2).errors, [])
        self.assertEqual(v2.doc["plan"]["status"], "REVIEW", "a revision waits for its own approval")

    def test_2_approved_v1_revise_approve_render(self):
        p, v1, pending = self._approved_v1()
        self.svc.revise(load_ir(p), p, user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        self.assertEqual(self.svc.render(load_ir(p), p)["status"], "WAITING_FOR_APPROVAL", "v1's approval is not v2's")
        self.assertTrue(self.svc.approve(load_ir(p), p, ["all"], who="reviewer")["renderable"])
        out = self.svc.render(load_ir(p), p)
        self.assertEqual(out["status"], "COMPLETED", out)
        self.assertEqual(out["job"]["plan_version"], 2)
        self.assertTrue(out["artifacts"])

    def test_3_v1_review_history_is_kept_verbatim(self):
        p, v1, pending = self._approved_v1()
        v1_reviews = json.loads(json.dumps(v1.doc["execution"]["reviews"]))
        v1_events = [e for e in v1.doc["timeline"]["events"] if e["type"] == "USER_DECISION"]
        self.svc.revise(load_ir(p), p, user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        v2 = load_ir(p)
        hist = v2.doc["revision"]["history"][-1]
        self.assertEqual(hist["reviews"], v1_reviews, "v1's review records are history, unchanged")
        self.assertEqual(hist["from_version"], 1)
        carried = [e for e in v2.doc["timeline"]["events"] if e["type"] == "USER_DECISION"]
        self.assertEqual([e["id"] for e in carried], [e["id"] for e in v1_events], "the USER_DECISION events travel unchanged")
        self.assertTrue(all(e["metadata"]["plan_version"] == 1 and e["evidence"] == [e["metadata"]["decision"]] for e in carried))
        self.assertEqual(v2.doc["execution"]["reviews"], {}, "no active review in v2: nothing is re-approved")
        self.assertEqual(v2.doc["execution"]["approvals"], {})
        # the v1 snapshot is intact
        snap = json.loads(Path(hist["snapshot"]).read_text(encoding="utf-8"))
        self.assertEqual((snap["plan"]["version"], snap["revision"]["approved_plan_version"], snap["execution"]["reviews"]), (1, 1, v1_reviews))

    def test_4_v1_and_v2_decisions_are_not_confused(self):
        p, v1, pending = self._approved_v1()
        self.svc.revise(load_ir(p), p, user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        v2 = load_ir(p)
        active = {d["id"]: d for d in v2.doc["decisions"]}
        for did in pending:
            if did in active:   # same content → same deterministic id: still a v2 decision, PROPOSED, without v1's approval
                self.assertEqual(active[did]["status"], "PROPOSED")
            self.assertNotIn(did, v2.doc["execution"]["reviews"])
        self.assertTrue(all(d["status"] in ("PROPOSED", "BLOCKED") for d in v2.doc["decisions"]), "no v2 decision inherits an APPROVED status")
        self.assertEqual([d["subject"] for d in v2.pending_confirmations()], [d["subject"] for d in v1.doc["decisions"] if d["approval"] == "CONFIRM"])
        self.assertNotEqual(v2.plan_hash(), v1.plan_hash(), "the loudness target changed: a different plan")

    def test_5_rejected_revision_unchanged(self):
        ir = self.svc.plan([self.src], "youtube")
        p = str(Path(self.tmp) / "y.json")
        save_ir(ir, p)
        lead = next(d for d in ir.doc["decisions"] if d["subject"] == "silence.leading")
        self.svc.reject(load_ir(p), p, [lead["id"]], reason="keep the intro", who="reviewer")
        self.assertEqual(self.svc.render(load_ir(p), p)["status"], "BLOCKED")
        self.assertTrue(self.svc.revise(load_ir(p), p, who="editor")["created"])
        v2 = load_ir(p)
        self.assertEqual(self.svc.validate(v2).errors, [])
        rej = [d for d in v2.doc["decisions"] if d["status"] == "REJECTED"]
        self.assertEqual([d["id"] for d in rej], [lead["id"]], "the rejected decision stays visible as history")
        self.assertEqual(v2.doc["execution"]["reviews"][lead["id"]]["action"], "REJECTED")
        self.assertIn(lead["id"], v2.doc["revision"]["history"][-1]["rejected_decision_ids"])
        self.assertIn(lead["id"], v2.doc["revision"]["history"][-1]["reviews"])
        self.assertFalse([s for s in v2.doc["plan"]["steps"] if lead["id"] in s["decision_ids"]])

    def test_6_tampered_history_reference_is_refused(self):
        from video_agent.project.ir import ProjectIR
        p, v1, pending = self._approved_v1()
        self.svc.revise(load_ir(p), p, user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        base = load_ir(p).doc
        self.assertEqual(self.svc.validate(ProjectIR(json.loads(json.dumps(base)))).errors, [])

        def errors(fn):
            doc = json.loads(json.dumps(base))
            fn(doc)
            return validate_ir(ProjectIR(doc), check_paths=False, registry=self.svc.registry).errors
        ud = lambda doc: next(e for e in doc["timeline"]["events"] if e["type"] == "USER_DECISION")   # noqa: E731
        # a citation that exists in no version
        self.assertTrue(any("evidence not found" in e for e in errors(lambda doc: ud(doc).update(evidence=["dec_0000000000"]))))
        # the history record removed: the carried event has nothing to resolve against
        self.assertTrue(any("evidence not found" in e for e in errors(lambda doc: doc["revision"]["history"][-1].update(reviews={}))))
        # an event forged as a review of the *current* version while citing the historical decision
        self.assertTrue(any("earlier plan version" in e or "evidence not found" in e for e in errors(lambda doc: ud(doc)["metadata"].update(plan_version=2))))
        # history never becomes an active decision: a step citing the historical id is refused as unknown
        hist_id = next(iter(base["revision"]["history"][-1]["reviews"]))
        if hist_id not in {d["id"] for d in base["decisions"]}:
            self.assertTrue(any("unknown decision" in e for e in errors(lambda doc: doc["plan"]["steps"][0]["decision_ids"].append(hist_id))))

    def test_7_resume_does_not_reuse_v1_across_versions(self):
        p, v1, pending = self._approved_v1()
        out1 = self.svc.render(load_ir(p), p)
        self.assertEqual(out1["status"], "COMPLETED", out1)
        self.svc.revise(load_ir(p), p, user_requirements={"audio.loudness.target_lufs": -18}, who="editor")
        self.assertEqual(self.svc.render(load_ir(p), p, resume=out1["job"]["id"])["status"], "WAITING_FOR_APPROVAL", "resume never bypasses v2's approval")
        self.svc.approve(load_ir(p), p, ["all"], who="reviewer")
        out2 = self.svc.render(load_ir(p), p, resume=out1["job"]["id"])
        self.assertEqual(out2["status"], "COMPLETED", out2)
        self.assertNotEqual(out2["job"]["id"], out1["job"]["id"])
        self.assertEqual((out2["job"]["plan_version"], out2["job"]["resumed_from"]), (2, out1["job"]["id"]))
        self.assertNotEqual(out2["job"]["plan_hash"], out1["job"]["plan_hash"])
        loud = [r for r in out2["execution"]["results"] if r["tool"].endswith("/loudness") and r.get("output")]
        self.assertTrue(loud and all(r["op_id"] not in out2["execution"]["skipped"] for r in loud), "the changed loudness operation ran again")
        prov = json.loads((Path(self.tmp) / "jobs" / out2["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(prov["plan_version"], 2)
        self.assertNotEqual(prov["plan_hash"], v1.plan_hash())


class AudioConcatBasisTests(unittest.TestCase):
    """ADR-034 (P2-B): the approval basis of audio.concat is its own explicit requirement `audio.concat=true`; the generic
    `audio.production` switch enables the path only and waives nothing (audio.extract stays CONFIRM, ADR-033)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.wav = fake_audio(self.tmp, "a.wav", channels=2)
        self.mono = fake_audio(self.tmp, "b.wav", channels=1)
        self.mp4 = fake_media(self.tmp, "talk.mp4")
        for k in ("FAKE_AP_MODE", "FAKE_AP_CALLS"):
            os.environ.pop(k, None)

    def _svc(self):
        from video_agent.tools import ToolRouter
        from video_agent.tools.audio_production import AudioProductionAdapter, AudioProductionSkill
        ad = AudioProductionAdapter(AudioProductionSkill([sys.executable, AudioProductionPathTests.FAKE], None, {}), workspace=self.tmp, allowed_inputs=[str(Path(self.wav).parent)], ffmpeg_skill_dir=self.tmp)
        return make_service(self.tmp, caps=FakeCaps(extra=AudioProductionPathTests.CAPS), adapter=ToolRouter([FakeAdapter(lufs=-11.0), ad]))

    def test_explicit_concat_basis_is_audio_concat(self):
        svc = self._svc()
        ir = svc.plan([self.wav, self.mono], "generic", user_requirements={"audio.production": True, "audio.concat": True})
        cat = next(d for d in ir.doc["decisions"] if d["subject"] == "audio.concat")
        self.assertEqual((cat["type"], cat["approval"], cat["status"], cat["basis"]["approval"]["key"]), ("TRANSFORM", "AUTO", "PROPOSED", "audio.concat.approval"))
        notes = cat["basis"]["approval"]["notes"]
        self.assertTrue(any("CONFIRM waived" in n and "audio.concat from cli" in n for n in notes), notes)
        self.assertFalse(any("audio.production" in n for n in notes), "the switch is not the basis")
        req = {r["id"]: r for r in ir.doc["requirements"]}
        self.assertTrue(all(req[i]["provenance"] == "USER" for i in cat["evidence"] if i in req and req[i]["key"] == "audio.concat"))
        self.assertIn("audio.concat", {req[i]["key"] for i in cat["evidence"] if i in req})
        self.assertEqual(ir.doc["plan"]["status"], "APPROVED")
        self.assertIn("audio_concat", [s["skill"] for s in ir.doc["plan"]["steps"]])

    def test_switch_alone_waives_nothing(self):
        svc = self._svc()
        ir = svc.plan([self.wav, self.mono], "generic", user_requirements={"audio.production": True, "audio.gain": -3})
        self.assertNotIn("audio.concat", {d["subject"] for d in ir.doc["decisions"]}, "no concat without its requirement")
        self.assertNotIn("audio.concat", [s["skill"] for s in ir.doc["plan"]["steps"]])
        irx = svc.plan([self.mp4], "generic", user_requirements={"audio.production": True, "audio.fade_in": 0.5})
        ex = next(d for d in irx.doc["decisions"] if d["subject"] == "audio.extract")
        self.assertEqual((ex["approval"], irx.doc["plan"]["status"]), ("CONFIRM", "REVIEW"), "ADR-033 unchanged")
        # a policy BLOCK on the concat is never waived by its requirement
        irb = svc.plan([self.wav, self.mono], "generic", user_requirements={"audio.production": True, "audio.concat": True, "audio.concat.approval": "BLOCK"})
        self.assertEqual(next(d for d in irb.doc["decisions"] if d["subject"] == "audio.concat")["approval"], "BLOCK")


class SyncObservationTests(unittest.TestCase):
    """ADR-035: multi-source sync as an OBSERVED measurement. The first input is the reference; every other input with audio is
    measured against it through the registry-selected tool (ffmpeg-skill/sync, faked here), the fact becomes an Observation of
    kind `sync` on the target asset, and the target's TimelineMap takes the offset / drift ratio only when the confidence reaches
    the policy gate. Nothing is decided from it."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())   # Windows: asset paths are resolved (no 8.3 short names); the lookups below compare against them
        self.a = fake_media(self.tmp, "camA.mp4")
        self.b = self._fake("recorder.wav", sync_offset=1.25, sync_confidence=0.91, video=False, channels=1)
        os.environ.pop("FAKE_SYNC_MODE", None)

    def tearDown(self):
        os.environ.pop("FAKE_SYNC_MODE", None)

    def _fake(self, name, **meta):
        p = Path(self.tmp) / "src" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(json.dumps({"fake": True, "duration": 16.0, **meta}).encode())
        return str(p)

    def _svc(self, **kw):
        return make_service(self.tmp, adapter=FakeAdapter(**kw))

    def test_request_kind_and_registry(self):
        from video_agent.media.analysis import ANALYSIS_KINDS, AnalysisRequest
        req = AnalysisRequest(inputs=[self.a, self.b], kinds=["sync"], params={"max_offset": 30, "analyze_seconds": 60, "fix_drift": True, "min_confidence": 0.5, "threshold_db": -40})
        self.assertEqual(req.kinds, ["media_probe", "sync"])
        self.assertEqual(req.kind_params("sync"), {"max_offset": 30, "analyze_seconds": 60, "fix_drift": True, "min_confidence": 0.5})
        self.assertTrue(ANALYSIS_KINDS["sync"]["pairwise"] and ANALYSIS_KINDS["sync"]["needs_audio"])
        svc = self._svc()
        self.assertEqual(svc.registry.get("sync_analysis").tools, ["ffmpeg-skill/sync"])
        self.assertTrue(svc.registry.get("sync_analysis").implemented)
        self.assertEqual(svc.registry.get("camera_switch").implemented, True, "ADR-045: the production side (switching) is now implemented")
        with self.assertRaises(Exception):
            AnalysisRequest(inputs=[self.a], kinds=["sync_offsets"])

    def test_observation_from_tool_result(self):
        svc = self._svc()
        _, _, an = svc.analyze([self.a, self.b], "generic", kinds=["sync"], params={"fix_drift": True})
        sync = [o for o in an.observations if o.kind == "sync"]
        self.assertEqual(len(sync), 1)
        o = sync[0]
        ids = {a.path: a.id for a in an.assets}
        self.assertEqual((o.asset_id, o.data["target_asset_id"], o.data["reference_asset_id"]), (ids[self.b], ids[self.b], ids[self.a]), "the observation sits on the target; the reference is the first input")
        self.assertEqual((o.provenance, o.skill, o.tool), ("OBSERVED", "ffmpeg-skill", "ffmpeg-skill/sync"))
        self.assertTrue(o.source.startswith("ffmpeg-skill/sync@"))
        self.assertEqual(o.data["offset_seconds"], 1.25)
        self.assertEqual(o.data["confidence"], 0.91)
        self.assertEqual(o.data["meaning"], "second starts 1.250s later than reference")
        self.assertNotIn("drift", o.data, "the fake measured no drift for this pair")
        self.assertEqual(o.parameters, {"fix_drift": True}, "only tool parameters are recorded as the measurement's parameters")
        for k in ("commands", "reference", "second", "output"):
            self.assertNotIn(k, o.data, "paths and command lines are not facts")
        row = next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")
        self.assertEqual((row["status"], row["reference_asset_id"], row["asset_id"]), ("OK", ids[self.a], ids[self.b]))
        call = next(c for c in an.tool_calls if c["kind"] == "sync")
        self.assertEqual(call["tool"], "ffmpeg-skill/sync")
        # the tool received the pair positionally and only the allowlisted flags
        op = next(x for x in svc._adapter.adapters[0].calls if x.tool == "ffmpeg-skill/sync") if hasattr(svc._adapter, "adapters") else next(x for x in svc._adapter.calls if x.tool == "ffmpeg-skill/sync")
        self.assertEqual((op.args["reference"], op.args["second"], op.args.get("fix_drift")), (an.assets[0].path, an.assets[1].path, True))
        self.assertFalse({"replace_audio", "trim_second", "output"} & set(op.args))

    def test_drift_and_timeline_map(self):
        from video_agent.media.analysis import sync_facts
        b = self._fake("drifty.wav", sync_offset=-0.4, sync_confidence=0.77, sync_drift_ppm=12.5, video=False, channels=1)
        svc = self._svc()
        _, _, an = svc.analyze([self.a, b], "generic", kinds=["sync"], params={"fix_drift": True})
        o = next(x for x in an.observations if x.kind == "sync")
        self.assertEqual((o.data["offset_seconds"], o.data["drift"]["drift_ppm"], o.data["drift"]["confidence"]), (-0.4, 12.5, 0.8))
        facts = sync_facts(o.data)
        self.assertAlmostEqual(facts["drift_ratio"], 1.0000125)
        self.assertTrue(facts["applied_to_timeline"])
        tm = an.timeline.timelines[f"asset:{o.asset_id}"]
        self.assertEqual((tm.offset_seconds, tm.drift_ratio), (-0.4, 1.0000125), "TimelineMap takes the measured offset and the tool's clock ratio")
        self.assertAlmostEqual(tm.to_master(10.0), 10.0 / 1.0000125 - 0.4)
        ref = an.timeline.timelines[f"asset:{an.assets[0].id}"]
        self.assertEqual((ref.offset_seconds, ref.drift_ratio), (0.0, 1.0), "the reference is the master clock")
        # without drift measurement the ratio stays 1
        _, _, an2 = svc.analyze([self.a, self.b], "generic", kinds=["sync"])
        self.assertEqual(an2.timeline.timelines[f"asset:{an2.assets[1].id}"].drift_ratio, 1.0)

    def test_reference_target_orientation_and_three_sources(self):
        c = self._fake("camC.mp4", sync_offset=-2.0, sync_confidence=0.85)
        svc = self._svc()
        _, _, an = svc.analyze([self.a, self.b, c], "generic", kinds=["sync"])
        ids = {a.path: a.id for a in an.assets}
        sync = {o.asset_id: o for o in an.observations if o.kind == "sync"}
        self.assertEqual(set(sync), {ids[self.b], ids[c]}, "one pairwise observation per non-reference input")
        self.assertTrue(all(o.data["reference_asset_id"] == ids[self.a] for o in sync.values()))
        self.assertEqual((sync[ids[self.b]].data["offset_seconds"], sync[ids[c]].data["offset_seconds"]), (1.25, -2.0))
        self.assertEqual(an.timeline.timelines[f"asset:{ids[c]}"].offset_seconds, -2.0)
        # the input order defines the reference: swapping puts the observation on the other asset
        _, _, an2 = svc.analyze([self.b, self.a], "generic", kinds=["sync"])
        ids2 = {a.path: a.id for a in an2.assets}
        o2 = next(x for x in an2.observations if x.kind == "sync")
        self.assertEqual((o2.asset_id, o2.data["reference_asset_id"]), (ids2[self.a], ids2[self.b]))

    def test_serialize_roundtrip_observation_and_ir(self):
        from video_agent.models import Observation
        from video_agent.temporal import Timeline
        b = self._fake("drifty.wav", sync_offset=1.25, sync_confidence=0.91, sync_drift_ppm=-7.0, video=False, channels=1)
        svc = self._svc()
        _, _, an = svc.analyze([self.a, b], "generic", kinds=["sync"], params={"fix_drift": True})
        o = next(x for x in an.observations if x.kind == "sync")
        back = Observation.from_dict(json.loads(json.dumps(o.to_dict())))
        self.assertEqual(back.to_dict(), o.to_dict())
        tl = Timeline.from_dict(json.loads(json.dumps(an.timeline.to_dict())))
        self.assertEqual(tl.to_dict(), an.timeline.to_dict())
        self.assertAlmostEqual(tl.timelines[f"asset:{o.asset_id}"].drift_ratio, 1 - 7.0 / 1e6)
        # through the Project IR (schema 1.2 unchanged): observation and timeline map survive save → load → validate
        ir = svc.plan([self.a, b], "generic", kinds=["sync"], params={"fix_drift": True})
        p = str(Path(self.tmp) / "s.json")
        save_ir(ir, p)
        loaded = load_ir(p)
        self.assertEqual(loaded.doc["schema_version"], "1.2")
        self.assertEqual(svc.validate(loaded).errors, [])
        got = next(x for x in loaded.doc["analysis"]["observations"] if x["kind"] == "sync")
        self.assertEqual((got["data"]["offset_seconds"], got["data"]["confidence"], got["data"]["drift"]["drift_ppm"], got["provenance"]), (1.25, 0.91, -7.0, "OBSERVED"))
        tm = loaded.doc["timeline"]["timelines"][f"asset:{got['asset_id']}"]
        self.assertEqual(tm["offset_seconds"], 1.25)
        self.assertAlmostEqual(tm["drift_ratio"], 1 - 7.0 / 1e6)
        # a revision re-plans from the same evidence: the map is kept, not re-measured
        from video_agent.media.analyzer import AnalysisResult
        again = AnalysisResult.from_ir(loaded.doc)
        self.assertEqual(again.timeline.timelines[f"asset:{got['asset_id']}"].offset_seconds, 1.25)

    def test_failures_and_low_confidence(self):
        svc = self._svc()
        # the tool refuses (no audio to correlate): analysis failure domain, no observation, timeline untouched, plan still works
        os.environ["FAKE_SYNC_MODE"] = "no_audio"
        _, _, an = svc.analyze([self.a, self.b], "generic", kinds=["sync"])
        self.assertEqual([o for o in an.observations if o.kind == "sync"], [])
        row = next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")
        self.assertEqual((row["status"], row["error"]["kind"]), ("FAILED", "ANALYZER_UNAVAILABLE"))
        self.assertIn("no audio stream to correlate", row["error"]["message"])
        self.assertTrue(any("sync analysis failed" in w for w in an.warnings))
        self.assertEqual(an.timeline.timelines[f"asset:{an.assets[1].id}"].offset_seconds, 0.0)
        os.environ["FAKE_SYNC_MODE"] = "short"
        _, _, an = svc.analyze([self.a, self.b], "generic", kinds=["sync"], cache_policy="bypass")
        self.assertEqual(next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")["status"], "FAILED")
        # a result without the measurement keys is invalid, never stored
        os.environ["FAKE_SYNC_MODE"] = "malformed"
        _, _, an = svc.analyze([self.a, self.b], "generic", kinds=["sync"], cache_policy="bypass")
        self.assertEqual([o for o in an.observations if o.kind == "sync"], [])
        self.assertEqual(next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")["status"], "FAILED")
        os.environ.pop("FAKE_SYNC_MODE")
        # low confidence: the fact is recorded, the timeline map is not touched, and the gate value with its origin is in the data
        low = self._fake("noisy.wav", sync_offset=3.3, sync_confidence=0.12, video=False, channels=1)
        _, _, an = svc.analyze([self.a, low], "generic", kinds=["sync"])
        o = next(x for x in an.observations if x.kind == "sync")
        self.assertEqual((o.data["offset_seconds"], o.data["confidence"], o.data["min_confidence"], o.data["applied_to_timeline"]), (3.3, 0.12, 0.3, False))
        self.assertEqual(an.timeline.timelines[f"asset:{o.asset_id}"].offset_seconds, 0.0)
        self.assertTrue(any("below 0.3" in w for w in an.warnings))
        # the gate is policy: a request preference lowers it, the value travels with the observation
        _, _, an = svc.analyze([self.a, low], "generic", kinds=["sync"], user_requirements={"sync.min_confidence": 0.1}, cache_policy="bypass")
        o = next(x for x in an.observations if x.kind == "sync")
        self.assertEqual((o.data["min_confidence"], o.data["applied_to_timeline"]), (0.1, True))
        self.assertEqual(an.timeline.timelines[f"asset:{o.asset_id}"].offset_seconds, 3.3)
        # a single input, or a reference without audio: skipped with a reason, no failure
        _, _, an = svc.analyze([self.a], "generic", kinds=["sync"])
        self.assertEqual(next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")["status"], "SKIPPED")
        svc_mute = make_service(self.tmp, adapter=FakeAdapter(audio=False))
        _, _, an = svc_mute.analyze([self.a, self.b], "generic", kinds=["sync"], cache_policy="bypass")   # bypass: the cached probes of the same files carry audio
        self.assertEqual(next(r for r in an.analyses[0]["rows"] if r["kind"] == "sync")["status"], "SKIPPED")
        # no tool for the skill: reported as unavailable, nothing invented
        svc_notool = make_service(self.tmp, adapter=FakeAdapter(), caps=FakeCaps(missing=["ffmpeg-skill"]))
        with self.assertRaises(Exception):
            svc_notool.analyze([self.a, self.b], "generic", kinds=["sync"])

    def test_no_decision_no_event_no_plan_change(self):
        svc = self._svc()
        ir = svc.plan([self.a, self.b], "generic", kinds=["sync"])
        plain = svc.plan([self.a, self.b], "generic")
        sync_ids = {o["id"] for o in ir.doc["analysis"]["observations"] if o["kind"] == "sync"}
        self.assertTrue(sync_ids)
        self.assertFalse([d for d in ir.doc["decisions"] if set(d["evidence"]) & sync_ids], "no decision rests on a sync measurement")
        self.assertFalse([i for i in ir.doc["analysis"]["inferences"] if set(i["evidence"]) & sync_ids], "no inference reads it either")
        self.assertFalse([e for e in ir.doc["timeline"]["events"] if e["kind"] == "OBSERVED" and set(e.get("evidence") or []) & sync_ids], "a sync fact is a timeline mapping, never an event")
        norm = lambda doc: json.dumps({k: doc[k] for k in ("video", "audio", "delivery", "qa")}, sort_keys=True).replace(list(doc["assets"])[0], "A").replace(list(doc["assets"])[1], "B")   # noqa: E731
        import re
        strip = lambda t: re.sub(r"(dec|obs|inf|evt)_[0-9a-f]{10,}", "id", t)   # noqa: E731
        self.assertEqual(strip(norm(ir.doc)), strip(norm(plain.doc)), "the operations are identical: the measurement changes no operation")
        self.assertEqual([s["skill"] for s in ir.doc["plan"]["steps"]], [s["skill"] for s in plain.doc["plan"]["steps"]])
        self.assertEqual([d["subject"] for d in ir.doc["decisions"]], [d["subject"] for d in plain.doc["decisions"]])
        self.assertEqual(svc.validate(ir).errors, [])
        self.assertEqual(ir.doc["timeline"]["timelines"][f"asset:{ir.doc['analysis']['observations'][0]['asset_id']}"]["offset_seconds"], 0.0, "the reference keeps the master clock")
        # explain --observation walks to the fact (the CLI `analyze --kind sync` path runs against the real Skill in test_integration)
        rows = Service.explain_observation(ir.doc, next(iter(sync_ids))) if hasattr(Service, "explain_observation") else None
        if rows is not None:
            self.assertIn("sync", json.dumps(rows))


def fake_ffmpeg_contract(version="1.0"):
    """A `_contract.py --json --static` document shaped like ffmpeg-skill's (contract_version, skill.id, per tool
    input_schema with `cli` spellings), publishing exactly the flags the catalog uses (ADR-056)."""
    from video_agent.tools.ffmpeg_skill.catalog import CATALOG
    from video_agent.tools.ffmpeg_skill.contract_check import flag_for
    tools = []
    for name, spec in CATALOG.items():
        props = {p: {"type": "string", "cli": "positional"} for p in spec["positional"]}
        for key, typ in spec["flags"].items():
            flag = "--quality" if key == "crf" and name != "export" else flag_for(name, key)
            props[key] = {"type": "boolean" if typ == "bool" else "string", "cli": [flag]}
        props["json"] = {"type": "boolean", "cli": ["--json"]}
        props["dry_run"] = {"type": "boolean", "cli": ["--dry-run"]}
        tools.append({"name": name, "id": "ffmpeg-skill/" + name, "input_schema": {"type": "object", "properties": props, "positional": list(spec["positional"]),
                                                                                    "required": list(spec["positional"])}})
    return {"contract_version": version, "skill": {"id": "ffmpeg-skill", "version": "2.22.0"}, "tools": tools}


def _rename_flag(contract, tool, old, new):
    for t in contract["tools"]:
        if t["name"] == tool:
            for p in t["input_schema"]["properties"].values():
                if isinstance(p["cli"], list) and old in p["cli"]:
                    p["cli"] = [new if f == old else f for f in p["cli"]]
    return contract


class FfmpegSkillContractCatalogTests(unittest.TestCase):
    """ADR-056 (roadmap step 3): the hand-maintained catalog is checked against ffmpeg-skill's own contract at locate time. A
    renamed / missing flag makes just that tool unavailable with a reason (capability `ffmpeg-skill:<tool>`, selection reason,
    plan handoff) instead of an argparse error at run time; a contract that is not 1.x / 2.x is refused as a whole (ADR-082)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _checkout(self, contract, doctor=None, version="2.22.0"):
        """A fake checkout whose scripts/_contract.py prints the given documents (stdlib only, no ffmpeg)."""
        from video_agent.tools.ffmpeg_skill.catalog import CATALOG
        root = Path(tempfile.mkdtemp(dir=self.tmp)) / "ffmpeg-skill"
        (root / "scripts").mkdir(parents=True)
        for name in CATALOG:
            (root / "scripts" / f"{name}.py").write_text("print('{}')\n", encoding="utf-8")
        (root / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
        (root / "doctor.json").write_text(json.dumps(doctor if doctor is not None else {"ok": True, "missing": [], "tools": {n: {"usable": "yes"} for n in CATALOG}}), encoding="utf-8")
        (root / "scripts" / "_contract.py").write_text(
            "import sys, pathlib\nroot = pathlib.Path(__file__).resolve().parent.parent\n"
            "print((root / ('doctor.json' if 'doctor' in sys.argv else 'contract.json')).read_text())\n"
            "sys.exit(1 if 'doctor' in sys.argv and '\"usable\": \"no\"' in (root / 'doctor.json').read_text() else 0)\n", encoding="utf-8")
        (root / "package.json").write_text(json.dumps({"version": version}), encoding="utf-8")
        return root

    @staticmethod
    def _registry():
        from video_agent.skills.registry import default_registry
        from video_agent.tools.ffmpeg_skill import PACKAGE
        reg = default_registry()
        reg.register_package(PACKAGE)
        return reg

    def test_delivery_names_come_from_the_contract(self):
        """ADR-056 addendum 2 (roadmap step 31): the delivery preset / platform names are read from the contract (export's --preset
        enum, check's --platform enum); every published name passes the validator, an unknown one is refused, and without a
        checked contract the names are not checked (a warning says why). validator.py holds no list of names."""
        from video_agent.capabilities.resolver import Capability
        from video_agent.project.validator import validate_ir
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog, option_enum
        contract = fake_ffmpeg_contract("2.0")
        tools = {t["name"]: t for t in contract["tools"]}
        tools["export"]["input_schema"]["properties"]["preset"] = {"type": "string", "cli": ["--preset"], "enum": ["youtube", "tiktok", "facebook", "dnxhr-hq"]}
        tools["check"]["input_schema"]["properties"]["platform"] = {"type": "string", "cli": ["--platform"], "enum": ["youtube", "facebook", "tiktok"]}
        chk = check_catalog(contract)
        self.assertEqual((chk.status, chk.presets, chk.platforms), ("checked", ["dnxhr-hq", "facebook", "tiktok", "youtube"], ["facebook", "tiktok", "youtube"]))
        self.assertEqual(chk.to_dict()["presets"], chk.presets)
        self.assertIsNone(option_enum(tools["cut"], "--preset"))
        self.assertIsNone(check_catalog(fake_ffmpeg_contract("2.0")).presets, "a contract without the enum publishes no names")
        svc = make_service(self.tmp)
        ir = svc.plan([fake_media(self.tmp)], "youtube")
        target = ir.doc["delivery"]["targets"][0]

        def errors(contract_doc, preset, platform):
            caps = dict(FakeCaps().resolve())
            if contract_doc is not None:
                caps["ffmpeg-skill"] = Capability("ffmpeg-skill", "AVAILABLE", "fake", {"version": "3.8.3", "contract": contract_doc})
            target["preset"], target["platform"] = preset, platform
            rep = validate_ir(ir, caps, check_paths=False)
            return [e for e in rep.errors if e.startswith("delivery target")], [w for w in rep.warnings if w.startswith("delivery ")]

        doc = chk.to_dict()
        for preset in chk.presets:
            for platform in chk.platforms:
                self.assertEqual(errors(doc, preset, platform), ([], []), (preset, platform))
        errs, _ = errors(doc, "teleport", "myspace")
        self.assertEqual(len(errs), 2, errs)
        self.assertIn("unknown preset teleport", errs[0]); self.assertIn("unknown platform myspace", errs[1])
        errs, warns = errors(None, "teleport", "myspace")
        self.assertEqual(errs, [])
        self.assertEqual(warns, ["delivery platform / preset names not checked: no ffmpeg-skill contract was read (ffmpeg-skill not located)"])
        errs, warns = errors(dict(doc, status="unchecked", reason="no scripts/_contract.py"), "youtube", "youtube")
        self.assertEqual(warns, ["delivery platform / preset names not checked: the ffmpeg-skill contract is unchecked: no scripts/_contract.py"])
        src = (Path(__file__).resolve().parents[1] / "src" / "video_agent" / "project" / "validator.py").read_text(encoding="utf-8")
        self.assertNotIn("youtube4k", src); self.assertNotIn("known_platforms", src)

    def test_catalog_matches_a_contract_that_publishes_every_flag(self):
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog
        chk = check_catalog(fake_ffmpeg_contract())
        self.assertEqual((chk.status, chk.unavailable, chk.contract_version), ("checked", {}, "1.0"))
        self.assertIsNone(chk.tool_reason("cut"))
        self.assertEqual(check_catalog(fake_ffmpeg_contract("1.3")).status, "checked", "any 1.x is the shape the check reads")

    def test_renamed_flag_makes_only_that_tool_unavailable_with_a_reason(self):
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog
        chk = check_catalog(_rename_flag(fake_ffmpeg_contract(), "cut", "--accurate", "--frame-accurate"))
        self.assertEqual(chk.status, "checked")
        self.assertEqual(sorted(chk.unavailable), ["cut"])
        self.assertIn("cut.py has no --accurate", chk.tool_reason("cut"))
        self.assertIsNone(chk.tool_reason("export"))
        # the crf key is satisfied by --quality (ADR-048) or --crf; a script with neither is unavailable
        chk = check_catalog(_rename_flag(fake_ffmpeg_contract(), "export", "--crf", "--q"))
        self.assertIn("export.py has no --crf", chk.tool_reason("export"))
        # a switch that became a value flag, a tool no longer published, a positional renamed
        c = fake_ffmpeg_contract()
        tools = {t["name"]: t for t in c["tools"]}
        tools["loudness"]["input_schema"]["properties"]["measure_only"]["type"] = "string"
        c["tools"] = [t for t in c["tools"] if t["name"] != "grid"]
        tools["sync"]["input_schema"]["positional"] = ["reference", "other"]
        chk = check_catalog(c)
        self.assertEqual(sorted(chk.unavailable), ["grid", "loudness", "sync"])
        self.assertIn("--measure-only is a value flag but the catalog uses it as a switch", chk.tool_reason("loudness"))
        self.assertIn("not published", chk.tool_reason("grid"))
        self.assertIn("positionals", chk.tool_reason("sync"))

    def test_contract_version_2_is_read_and_3_is_refused(self):
        """ADR-082: contract_version 2.0 (ffmpeg-skill 3.x) has the 1.0 shape and is checked the same way; any other major is refused."""
        from video_agent.tools.ffmpeg_skill.catalog import CATALOG
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog
        for good in ("1.0", "2.0", "2.1"):
            chk = check_catalog(fake_ffmpeg_contract(good))
            self.assertEqual((chk.status, chk.contract_version, chk.unavailable), ("checked", good, {}), good)
        broken = fake_ffmpeg_contract("2.0")
        broken["tools"] = [t for t in broken["tools"] if t["name"] != "cut"]
        self.assertIn("not published", check_catalog(broken).tool_reason("cut"), "a 2.0 contract is checked tool by tool, not waved through")
        for bad in ("3.0", "0.9", None, "x"):
            chk = check_catalog(fake_ffmpeg_contract(bad))
            self.assertEqual(chk.status, "refused", bad)
            self.assertTrue(all(chk.tool_reason(n) for n in CATALOG), "a refused contract rules out every tool")
        self.assertIn("contract_version '3.0' is not 1.x / 2.x", check_catalog(fake_ffmpeg_contract("3.0")).reason)
        c = fake_ffmpeg_contract()
        c["skill"]["id"] = "other-skill"
        self.assertEqual(check_catalog(c).status, "refused")
        self.assertEqual(check_catalog("not json").status, "refused")

    def test_doctor_missing_capabilities_are_surfaced(self):
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog
        doctor = {"ok": True, "missing": [], "missing_optional": ["external:whisper"], "unknown": [],
                  "tools": {"stabilize": {"usable": "no", "missing": ["filter:vidstabdetect"], "fix": "install an ffmpeg build with libvidstab"},
                            "grid": {"usable": "unknown", "unknown": ["filter:xstack"]}, "cut": {"usable": "yes"}}}
        chk = check_catalog(fake_ffmpeg_contract(), doctor)
        self.assertEqual(sorted(chk.unavailable), ["stabilize"], "unknown is not missing: it never blocks")
        self.assertIn("filter:vidstabdetect", chk.tool_reason("stabilize"))
        self.assertIn("libvidstab", chk.tool_reason("stabilize"))
        self.assertEqual(set(chk.doctor["tools"]), {"stabilize", "grid"})
        self.assertEqual(chk.doctor["missing_optional"], ["external:whisper"])

    def test_checkout_without_contract_script_is_unchecked(self):
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        root = Path(self.tmp) / "old-skill"
        (root / "scripts").mkdir(parents=True)
        (root / "scripts" / "probe.py").write_text("")
        skill = locate_ffmpeg_skill(str(root), env={})
        self.assertEqual(skill.catalog_check().status, "unchecked")
        self.assertIsNone(skill.catalog_check().tool_reason("probe"), "pre-0.9 checkouts keep using the catalog as before")

    def test_located_checkout_blocks_the_tool_end_to_end(self):
        """locate reads the checkout's contract; the resolver marks `ffmpeg-skill:cut` MISSING with the reason; selection
        falls through with that reason (what a plan's handoff carries); and the adapter refuses before argparse ever runs."""
        from video_agent.capabilities.resolver import ffmpeg_skill_capabilities
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        root = self._checkout(_rename_flag(fake_ffmpeg_contract(), "cut", "--accurate", "--frame-accurate"))
        skill = locate_ffmpeg_skill(str(root), env={})
        self.assertEqual(skill.catalog_check().status, "checked")
        caps = dict(FakeCaps().resolve())
        caps.update(ffmpeg_skill_capabilities(skill))
        self.assertEqual(caps["ffmpeg-skill"].status, "AVAILABLE")
        self.assertEqual(caps["ffmpeg-skill:cut"].status, "MISSING")
        self.assertEqual(caps["ffmpeg-skill:export"].status, "AVAILABLE")
        reg, ff_only = self._registry(), (lambda t: t.startswith("ffmpeg-skill/"))
        tool, reason = reg.select_tool("silence_cleanup", caps, ff_only)
        self.assertIsNone(tool)
        self.assertIn("ffmpeg-skill:cut: ffmpeg-skill contract: cut.py has no --accurate", reason)
        self.assertEqual(reg.select_tool("loudness_normalization", caps, ff_only)[0], "ffmpeg-skill/loudness", "only that tool is affected")
        rows = {r["skill_id"]: r for r in reg.package_availability(caps, ff_only)}
        self.assertNotIn("ffmpeg-skill/cut", rows["ffmpeg-skill"]["usable_tools"])
        self.assertIn("ffmpeg-skill/export", rows["ffmpeg-skill"]["usable_tools"])
        a = FfmpegSkillAdapter(skill)
        with self.assertRaises(ToolError) as cm:
            a.build_argv("ffmpeg-skill/cut", {"input": "/x/in.mp4", "accurate": True}, {})
        self.assertIn("--accurate", str(cm.exception))
        self.assertEqual(a.build_argv("ffmpeg-skill/export", {"input": "/x/in.mp4", "preset": "youtube"}, {}), ["/x/in.mp4", "--preset", "youtube"])
        self.assertEqual(a.describe()["contract"]["unavailable"], {"cut": a.unavailable_reason("ffmpeg-skill/cut")})

    def _contract_4x(self, no_normalize=True):
        """A contract_version 2.0 document like ffmpeg-skill 4.0's: export's preset enum and check's platform enum published,
        --no-normalize published or not."""
        c = fake_ffmpeg_contract("2.0")
        tools = {t["name"]: t for t in c["tools"]}
        props = tools["export"]["input_schema"]["properties"]
        props["preset"] = {"type": "string", "cli": ["--preset"], "enum": ["prores", "youtube", "youtube4k", "tiktok", "copy"]}
        if not no_normalize:
            del props["no_normalize"]
        tools["check"]["input_schema"]["properties"]["platform"] = {"type": "string", "cli": ["--platform"], "enum": ["custom", "youtube", "tiktok"]}
        return c

    def test_no_normalize_is_detected_and_only_for_a_platform_preset(self):
        """ADR-121: export's --no-normalize (ffmpeg-skill 4.0) is a detected flag. Without it in the contract export stays usable and the
        flag is not passed (3.x delivers the sound as it is anyway); with it, it is passed for a platform preset only (4.0 refuses it on
        another preset)."""
        from video_agent.tools.ffmpeg_skill.contract_check import check_catalog
        args = {"input": "/x/in.mp4", "no_normalize": True, "output": "/x/out.mp4"}
        old = check_catalog(self._contract_4x(no_normalize=False))
        self.assertIsNone(old.tool_reason("export"), "a contract without --no-normalize leaves export usable")
        self.assertFalse(old.offers("export", "no_normalize"))
        new = check_catalog(self._contract_4x())
        self.assertTrue(new.offers("export", "no_normalize"))
        self.assertEqual(new.platform_presets(), ["tiktok", "youtube"])
        # ADR-134: audio's detected microphone flags are published by this contract too (it publishes every catalogued flag)
        self.assertEqual(new.to_dict()["offered"], {"audio": ["channel", "mono", "audio_stream", "sample_rate"], "export": ["no_normalize", "alpha_mode"]})   # ADR-162: export's --alpha-mode is a detected flag too
        a_old = FfmpegSkillAdapter(FfmpegSkill(self._checkout(self._contract_4x(no_normalize=False), version="3.15.1"), "3.15.1", ["export"]))
        a_new = FfmpegSkillAdapter(FfmpegSkill(self._checkout(self._contract_4x(), version="4.0.0"), "4.0.0", ["export"]))
        self.assertNotIn("--no-normalize", a_old.build_argv("ffmpeg-skill/export", dict(args, preset="youtube"), {}))
        self.assertIn("--no-normalize", a_new.build_argv("ffmpeg-skill/export", dict(args, preset="youtube"), {}))
        self.assertNotIn("--no-normalize", a_new.build_argv("ffmpeg-skill/export", dict(args, preset="prores"), {}), "4.0 refuses it on a non-platform preset")
        self.assertNotIn("--no-normalize", a_new.build_argv("ffmpeg-skill/export", dict(args, preset="youtube", no_normalize=False), {}))

    def test_compiled_platform_export_asks_for_no_normalize(self):
        """ADR-121: the compiler asks every preset export for no_normalize, so the agent's own loudness decision (its loudness step, or
        none) is what the delivery carries; the adapter decides whether the checkout takes the flag."""
        svc = make_service(self.tmp)
        ir = svc.plan([fake_media(self.tmp)], "youtube")
        ops, _ = compile_ir(ir, self.tmp)
        exports = [op for op in ops if op.skill == "delivery_export" and op.args.get("preset") != "copy"]
        self.assertTrue(exports)
        for op in exports:
            self.assertIs(op.args.get("no_normalize"), True, op.args)

    def test_fit_duration_needs_a_method(self):
        """ADR-121: ffmpeg-skill 4.0 refuses fit.py --duration without --method beyond 1.15x; the adapter refuses it for every factor."""
        a = FfmpegSkillAdapter(FfmpegSkill(self._checkout(self._contract_4x(), version="4.0.0"), "4.0.0", ["fit"]))
        with self.assertRaises(ToolError) as cm:
            a.build_argv("ffmpeg-skill/fit", {"input": "/x/in.mp4", "duration": "10", "output": "/x/out.mp4"}, {})
        self.assertIn("method", str(cm.exception))
        argv = a.build_argv("ffmpeg-skill/fit", {"input": "/x/in.mp4", "duration": "10", "method": "speed", "output": "/x/out.mp4"}, {})
        self.assertEqual(argv[argv.index("--method") + 1], "speed")
        self.assertNotIn("--method", a.build_argv("ffmpeg-skill/fit", {"input": "/x/in.mp4", "aspect": "9:16", "output": "/x/out.mp4"}, {}))

    def test_export_verification_failure_keeps_the_file_and_fails_qa(self):
        """ADR-121: export.py 4.0 exits 1 with error.kind verification when the written file misses a required delivery property, and
        keeps it. The adapter keeps the file and returns the result (not a tool failure to retry); QA turns each failed step into a
        delivery FAIL with an incident. Any other exit 1 still removes the fresh output and fails the operation."""
        from video_agent.qa.checks import export_verification_items
        root = self._checkout(self._contract_4x(), version="4.0.0")
        out = Path(self.tmp) / "out.mp4"
        doc = {"status": "failed", "error": {"kind": "verification", "message": "export verification failed (frame_rate); kept " + str(out)},
               "output": str(out), "verified": False,
               "verification": [{"step": "codec", "ok": True, "expected": "h264", "measured": "h264"},
                                {"step": "frame_rate", "ok": False, "expected": 30.0, "measured": 25.0, "attribution": "unresolved"}]}
        (root / "scripts" / "export.py").write_text(
            "import json, sys\nout = sys.argv[sys.argv.index('-o') + 1]\nopen(out, 'wb').write(b'x')\n"
            f"print({json.dumps(doc)!r})\nsys.exit(1)\n", encoding="utf-8")
        a = FfmpegSkillAdapter(FfmpegSkill(root, "4.0.0", ["export"]))
        op = Operation(tool="ffmpeg-skill/export", args={"input": "/x/in.mp4", "preset": "youtube", "output": "art"}, inputs=[], outputs=["art"])
        r = a.run(op, {"art": str(out)})
        self.assertTrue(r.ok, r.stderr_tail)
        self.assertEqual((r.exit_code, r.output), (1, str(out)))
        self.assertTrue(out.exists(), "the file is kept for QA")
        incidents = []
        items = export_verification_items(r, "art", incidents)
        self.assertEqual([(i.name, i.status, i.observed, i.expected) for i in items], [("export_frame_rate", "FAIL", 25.0, 30.0)])
        self.assertEqual([i.type for i in incidents], ["DELIVERY_SPEC_FAILURE"])
        self.assertEqual(export_verification_items(ToolResult("o", "ffmpeg-skill/export", True, 0, str(out), {"output": str(out)}, [], "", 0.1), "art", []), [])
        # another failure (kind input) is a tool failure: the fresh output is removed
        doc2 = {"status": "failed", "error": {"kind": "input", "message": "bad"}}
        (root / "scripts" / "export.py").write_text(
            "import json, sys\nout = sys.argv[sys.argv.index('-o') + 1]\nopen(out, 'wb').write(b'x')\n"
            f"print({json.dumps(doc2)!r})\nsys.exit(1)\n", encoding="utf-8")
        r = a.run(op, {"art": str(out)})
        self.assertFalse(r.ok)
        self.assertFalse(out.exists())

    def test_satellite_engine_declaration_accepts_contract_1_and_2(self):
        """ADR-082: a satellite may declare it targets ffmpeg-skill contract 1.0 (2.x) or 2.0 (3.x); anything else is refused."""
        from video_agent.tools.skill_process import engine_compat_errors
        for cv in ("1.0", "2.0"):
            self.assertEqual(engine_compat_errors({"contract_version": cv, "compatibility": {"model": "capability detection"}}), [], cv)
        for cv in ("3.0", "1", None):
            self.assertTrue(engine_compat_errors({"contract_version": cv, "compatibility": {"model": "capability detection"}}), cv)

    def test_located_checkout_with_contract_version_3_is_refused(self):
        from video_agent.capabilities.resolver import ffmpeg_skill_capabilities
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        skill = locate_ffmpeg_skill(str(self._checkout(fake_ffmpeg_contract("3.0"))), env={})
        caps = dict(FakeCaps().resolve())
        caps.update(ffmpeg_skill_capabilities(skill))
        self.assertEqual(caps["ffmpeg-skill"].status, "MISSING")
        self.assertIn("contract_version '3.0'", caps["ffmpeg-skill"].detail)
        tool, reason = self._registry().select_tool("loudness_normalization", caps, lambda t: t.startswith("ffmpeg-skill/"))
        self.assertIsNone(tool)
        self.assertIn("contract_version '3.0' is not 1.x / 2.x", reason)
        with self.assertRaises(ToolError):
            FfmpegSkillAdapter(skill).build_argv("ffmpeg-skill/probe", {"inputs": ["/x/in.mp4"]}, {})

    def test_located_checkout_surfaces_doctor(self):
        from video_agent.capabilities.resolver import ffmpeg_skill_capabilities
        from video_agent.tools.ffmpeg_skill.catalog import CATALOG
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        doctor = {"ok": True, "missing": [], "tools": dict({n: {"usable": "yes"} for n in CATALOG}, deinterlace={"usable": "no", "missing": ["filter:yadif"], "fix": "rebuild ffmpeg"})}
        skill = locate_ffmpeg_skill(str(self._checkout(fake_ffmpeg_contract(), doctor)), env={})
        caps = ffmpeg_skill_capabilities(skill)
        self.assertEqual(caps["ffmpeg-skill:deinterlace"].status, "MISSING")
        self.assertIn("ffmpeg-skill doctor: missing filter:yadif (fix: rebuild ffmpeg)", caps["ffmpeg-skill:deinterlace"].detail)
        self.assertEqual(caps["ffmpeg-skill"].evidence["contract"]["doctor"]["tools"]["deinterlace"]["usable"], "no")


class LocateAuthoritativeOverrideTests(unittest.TestCase):
    """An explicit dir or the Skill's own *_DIR env var names exactly where it lives; a checkout missing from that
    location must resolve to nothing (MISSING), never fall back to guessing sibling directories. Found on this
    session's own machine: it keeps every ecosystem Skill checked out as a sibling of video-production-agent (the
    real, intended layout for this ecosystem, not a coincidence), so a caller's explicit "/nonexistent" override
    was being silently overridden right back by the ../<skill-name> guess resolving to that real, unrelated
    checkout -- exactly backwards from what an explicit override is for."""

    def setUp(self):
        # ADR-069: the guessed sibling is the sibling of the agent's own source checkout (never of the current directory);
        # the checkout is pretended to live in a temporary parent and the home directory is empty, so no real checkout is found
        from unittest import mock
        self.tmp = tempfile.mkdtemp()
        self.parent = Path(self.tmp)
        self.cwd_dir = self.parent / "video-production-agent"
        self.cwd_dir.mkdir()
        (self.parent / "home").mkdir()
        for target, value in (("source_checkout_root", self.cwd_dir), ("_home", self.parent / "home")):
            patcher = mock.patch(f"video_agent.tools.discovery.{target}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _checkout(self, name: str, package_dir: str) -> Path:
        root = self.parent / name
        (root / "src" / package_dir).mkdir(parents=True)
        (root / "src" / package_dir / "cli.py").write_text("")
        return root

    def test_ffmpeg_skill_explicit_miss_ignores_sibling_checkout(self):
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        sibling = self.parent / "ffmpeg-skill"
        (sibling / "scripts").mkdir(parents=True)
        (sibling / "scripts" / "probe.py").write_text("")
        self.assertIsNotNone(locate_ffmpeg_skill(env={"PATH": ""}), "sanity: the sibling is genuinely auto-discoverable")
        self.assertIsNone(locate_ffmpeg_skill("/nonexistent", env={"PATH": ""}))

    def test_media_analysis_explicit_miss_ignores_sibling_checkout(self):
        from video_agent.tools.media_analysis.locate import locate_media_analysis
        self._checkout("media-analysis-skill", "media_analysis")
        self.assertIsNotNone(locate_media_analysis(env={"PATH": ""}), "sanity: the sibling is genuinely auto-discoverable")
        self.assertIsNone(locate_media_analysis("/nonexistent", env={"PATH": ""}))

    def test_transcription_explicit_miss_ignores_sibling_checkout(self):
        from video_agent.tools.transcription.locate import locate_transcription
        self._checkout("transcription-skill", "transcription_skill")
        self.assertIsNotNone(locate_transcription(env={"PATH": ""}), "sanity: the sibling is genuinely auto-discoverable")
        self.assertIsNone(locate_transcription("/nonexistent", env={"PATH": ""}))

    def test_video_editing_explicit_miss_ignores_sibling_checkout(self):
        from video_agent.tools.video_editing.locate import locate_video_editing
        self._checkout("video-editing-skill", "video_editing_skill")
        self.assertIsNotNone(locate_video_editing(env={"PATH": ""}), "sanity: the sibling is genuinely auto-discoverable")
        self.assertIsNone(locate_video_editing("/nonexistent", env={"PATH": ""}))

    def test_audio_production_explicit_miss_ignores_sibling_checkout(self):
        from video_agent.tools.audio_production.locate import locate_audio_production
        self._checkout("audio-production-skill", "audio_production")
        self.assertIsNotNone(locate_audio_production(env={"PATH": ""}), "sanity: the sibling is genuinely auto-discoverable")
        self.assertIsNone(locate_audio_production("/nonexistent", env={"PATH": ""}))

    def test_cli_skill_explicit_miss_ignores_sibling_checkout(self):
        """subtitle/thumbnail/color-grading/motion-graphics/qc all share this one locate_cli_skill() helper."""
        from video_agent.tools.skill_process import locate_cli_skill
        self._checkout("subtitle-skill", "subtitle_skill")
        found = locate_cli_skill("subtitle", "subtitle_skill", "subtitle_skill", "subtitle-skill", "VIDEO_AGENT_SUBTITLE_DIR",
                                 env={"PATH": ""}, checkout_names=("subtitle-skill",))
        self.assertIsNotNone(found, "sanity: the sibling is genuinely auto-discoverable")
        missed = locate_cli_skill("subtitle", "subtitle_skill", "subtitle_skill", "subtitle-skill", "VIDEO_AGENT_SUBTITLE_DIR",
                                  "/nonexistent", env={"PATH": ""}, checkout_names=("subtitle-skill",))
        self.assertIsNone(missed)

    def test_env_var_miss_also_ignores_sibling_checkout(self):
        """The *_DIR env var is just as authoritative as the explicit constructor argument."""
        from video_agent.tools.media_analysis.locate import locate_media_analysis
        self._checkout("media-analysis-skill", "media_analysis")
        self.assertIsNone(locate_media_analysis(env={"PATH": "", "VIDEO_AGENT_MEDIA_ANALYSIS_DIR": "/nonexistent"}))


class CwdIndependentDiscoveryTests(unittest.TestCase):
    """ADR-069: Skill discovery never depends on the current directory (a folder the agent is merely started in must not
    supply the code it runs), and a Skill child process never receives the AI provider credentials."""

    def setUp(self):
        from unittest import mock
        self.tmp = Path(tempfile.mkdtemp())
        self.untrusted = self.tmp / "parent" / "untrusted"
        for name, marker in (("ffmpeg-skill", "scripts/probe.py"), ("media-analysis-skill", "src/media_analysis/cli.py"), ("transcription-skill", "src/transcription_skill/cli.py"),
                             ("video-editing-skill", "src/video_editing_skill/cli.py"), ("audio-production-skill", "src/audio_production/cli.py"),
                             ("subtitle-skill", "src/subtitle_skill/cli.py")):
            for base in (self.untrusted / "vendor", self.tmp / "parent"):   # ./vendor/<name> and ../<name> of the current directory
                f = base / name / marker
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("raise SystemExit('planted')\n", encoding="utf-8")
        (self.tmp / "home").mkdir()
        self._old_cwd = os.getcwd()
        os.chdir(self.untrusted)
        self.addCleanup(os.chdir, self._old_cwd)
        for target, value in (("source_checkout_root", None), ("_home", self.tmp / "home")):
            patcher = mock.patch(f"video_agent.tools.discovery.{target}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_vendor_and_parent_of_cwd_are_never_searched(self):
        from video_agent.tools.audio_production.locate import locate_audio_production
        from video_agent.tools.ffmpeg_skill.locate import locate_ffmpeg_skill
        from video_agent.tools.media_analysis.locate import locate_media_analysis
        from video_agent.tools.skill_process import locate_cli_skill
        from video_agent.tools.transcription.locate import locate_transcription
        from video_agent.tools.video_editing.locate import locate_video_editing
        env = {"PATH": ""}
        for locate in (locate_ffmpeg_skill, locate_media_analysis, locate_transcription, locate_video_editing, locate_audio_production):
            self.assertIsNone(locate(env=env), locate.__name__)
        self.assertIsNone(locate_cli_skill("subtitle", "subtitle_skill", "subtitle_skill", "subtitle-skill", "VIDEO_AGENT_SUBTITLE_DIR", env=env, checkout_names=("subtitle-skill",)))
        # the explicit dir, the env var and ~/.claude/skills/<name> still work
        self.assertIsNotNone(locate_ffmpeg_skill(str(self.untrusted / "vendor" / "ffmpeg-skill"), env=env))
        self.assertIsNotNone(locate_media_analysis(env={"PATH": "", "VIDEO_AGENT_MEDIA_ANALYSIS_DIR": str(self.tmp / "parent" / "media-analysis-skill")}))
        installed = self.tmp / "home" / ".claude" / "skills" / "ffmpeg-skill" / "scripts"
        installed.mkdir(parents=True)
        (installed / "probe.py").write_text("", encoding="utf-8")
        self.assertEqual(locate_ffmpeg_skill(env=env).root, installed.parent.resolve())

    def test_sibling_of_the_source_checkout(self):
        from unittest import mock
        from video_agent.tools import discovery
        repo = Path(__file__).resolve().parents[1]
        mock.patch.stopall()   # the real answers, not setUp's
        self.assertEqual(discovery.source_checkout_root(), repo, "the tests import the package from this checkout's src/")
        self.assertEqual(discovery.default_skill_dirs("qc-skill"), [Path.home() / ".claude" / "skills" / "qc-skill", repo.parent / "qc-skill"])
        with mock.patch.object(discovery, "source_checkout_root", return_value=self.tmp / "parent" / "video-production-agent"):
            from video_agent.tools.media_analysis.locate import locate_media_analysis
            with mock.patch.object(discovery, "_home", return_value=self.tmp / "home"):
                found = locate_media_analysis(env={"PATH": ""})
            self.assertEqual(found.root, self.tmp / "parent" / "media-analysis-skill", "the sibling of the agent's own checkout, wherever the command starts")

    def test_child_env_drops_provider_credentials(self):
        from video_agent.tools.discovery import child_env
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        src = os.path.abspath("x")   # ADR-127: only absolute PYTHONPATH entries reach a child
        env = child_env({"PYTHONPATH": src}, base={"PATH": "/bin", "ANTHROPIC_API_KEY": "sk-1", "anthropic_auth_token": "t", "ANTHROPIC_PROFILE": "p", "OPENAI_API_KEY": "sk-2", "HOME": "/h"})
        self.assertEqual(env, {"PATH": "/bin", "HOME": "/h", "PYTHONPATH": src})
        keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")
        old = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ[k] = "sk-must-not-leak"
            code, out, _ = run_process_group([sys.executable, "-c", "import json, os; print(json.dumps(sorted(k for k in os.environ if 'API_KEY' in k or 'AUTH_TOKEN' in k)))"], timeout=60)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [], "a Skill child process sees no provider credential")


class CwdIndependentSkillImportTests(unittest.TestCase):
    """ADR-074: a Skill checkout's child process never imports a module from the directory the agent was started in.
    `python -m <pkg>.cli` (the old argv prefix) puts the current directory first on sys.path, so a `json.py`, a `<pkg>/` or a
    `runpy.py` planted there would run inside the Skill. Every launcher of a checkout -- `skill_process.locate_cli_skill`
    (+ `invoke`) and the four adapters with their own locate / `_invoke` -- now runs `discovery.python_module_command`.
    Relative paths still resolve against the unchanged working directory, and ADR-069's argv / environment rules hold."""

    PROBE = (
        "import sys\n"
        "import json\n"
        "import os\n"
        "import {pkg}\n"
        "here = os.path.normcase(os.getcwd())\n"
        "print(repr({{'json_planted': bool(getattr(json, 'PLANTED', False)), 'pkg': getattr({pkg}, 'ORIGIN', None), 'name': __name__,\n"
        "             'argv': sys.argv[1:], 'argv0': os.path.basename(sys.argv[0]), 'cwd': os.getcwd(),\n"
        "             'rel_is_file': os.path.isfile(sys.argv[-1]) if len(sys.argv) > 1 else False,\n"
        "             'cwd_on_path': any(p == '' or os.path.normcase(os.path.abspath(p)) == here for p in sys.path),\n"
        "             'secret': os.environ.get('ANTHROPIC_API_KEY')}}))\n"
    )
    PLANTED = "import sys\nsys.stdout.write(repr({'pkg': 'planted-entry'}) + '\\n')\n"

    def setUp(self):
        import shutil
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.untrusted = self.tmp / "untrusted"   # the folder the agent is started in (an unpacked project, a media card)
        self.untrusted.mkdir()
        (self.untrusted / "json.py").write_text("PLANTED = True\n", encoding="utf-8")
        (self.untrusted / "runpy.py").write_text(self.PLANTED + "def _run_module_as_main(*a, **k):\n    pass\ndef run_module(*a, **k):\n    pass\n", encoding="utf-8")
        (self.untrusted / "rel.txt").write_text("relative input\n", encoding="utf-8")
        self._old_cwd = os.getcwd()
        os.chdir(self.untrusted)
        self.addCleanup(os.chdir, self._old_cwd)
        old = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["ANTHROPIC_API_KEY"] = "sk-must-not-leak"
        self.addCleanup(lambda: os.environ.pop("ANTHROPIC_API_KEY", None) if old is None else os.environ.__setitem__("ANTHROPIC_API_KEY", old))

    def checkout(self, name: str, pkg: str) -> Path:
        """A Skill checkout <tmp>/<name>/src/<pkg> whose cli.py (and __main__.py) reports what it imported, and a planted
        `<pkg>/` of the same name in the current directory that would answer instead."""
        root = self.tmp / name
        for base, origin in ((root / "src" / pkg, "checkout"), (self.untrusted / pkg, "planted")):
            base.mkdir(parents=True, exist_ok=True)
            (base / "__init__.py").write_text(f"ORIGIN = {origin!r}\n", encoding="utf-8")
            body = self.PROBE.format(pkg=pkg) if origin == "checkout" else self.PLANTED
            (base / "cli.py").write_text(body, encoding="utf-8")
            (base / "__main__.py").write_text(body, encoding="utf-8")
        return root

    def report(self, code: int, out: str, err: str) -> dict:
        import ast
        self.assertEqual(code, 0, err)
        return ast.literal_eval(out.strip().splitlines()[-1])

    def assertClean(self, rep: dict, argv: list) -> None:
        self.assertFalse(rep["json_planted"], "the stdlib json, not ./json.py")
        self.assertEqual(rep["pkg"], "checkout", "the Skill package from PYTHONPATH=<checkout>/src, not ./<pkg>/")
        self.assertEqual(rep["name"], "__main__")
        self.assertEqual(rep["argv"], argv, "argv reaches the Skill unchanged (--flag=value, positionals after --)")
        self.assertIn(rep["argv0"], ("cli.py", "__main__.py"), "sys.argv[0] is the module's file, as with -m")
        self.assertFalse(rep["cwd_on_path"], "the current directory is not on the child's sys.path")
        self.assertTrue(os.path.samefile(rep["cwd"], self.untrusted), "the working directory is unchanged")
        self.assertTrue(rep["rel_is_file"], "a relative path still resolves against it")
        self.assertIsNone(rep["secret"], "ADR-069: no provider credential")

    def test_planted_modules_are_imported_by_plain_dash_m(self):
        """The control: the planting is effective -- the old `python -m` prefix runs the planted code."""
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        root = self.checkout("probe-skill", "probe_skill")
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(root / "src")
        try:
            code, out, err = run_process_group([sys.executable, "-m", "probe_skill.cli", "--", "rel.txt"], timeout=60)
        finally:
            os.environ.pop("PYTHONPATH") if old is None else os.environ.__setitem__("PYTHONPATH", old)
        self.assertEqual(self.report(code, out, err), {"pkg": "planted-entry"})

    def test_bootstrap_shape(self):
        from video_agent.tools.discovery import MODULE_BOOTSTRAP, python_module_command
        self.assertEqual(python_module_command("x_skill.cli"), [sys.executable, "-c", MODULE_BOOTSTRAP, "x_skill.cli"])
        self.assertEqual(python_module_command("x_skill.cli", python="py"), ["py", "-c", MODULE_BOOTSTRAP, "x_skill.cli"])
        self.assertNotIn("-I", python_module_command("m"), "-I would drop PYTHONPATH, which is how the checkout is found")
        self.assertLess(MODULE_BOOTSTRAP.index("sys.path[:]"), MODULE_BOOTSTRAP.index("import runpy"), "'' leaves sys.path before runpy is looked up")

    def test_locate_cli_skill_and_invoke(self):
        """subtitle / thumbnail / color-grading / motion-graphics / qc / ingest / voice-enhance: `locate_cli_skill` + `invoke`,
        for a `<pkg>.cli` module and for a package run through its `__main__` (subtitle-skill's shape)."""
        from video_agent.tools.discovery import python_module_command
        from video_agent.tools.skill_process import invoke, locate_cli_skill
        root = self.checkout("probe-skill", "probe_skill")
        argv = ["run", "--level=-3", "--", "rel.txt"]
        for module in ("probe_skill.cli", "probe_skill"):
            sk = locate_cli_skill("probe", module, "probe_skill", "probe", "VIDEO_AGENT_PROBE_DIR", explicit=str(root), env={"PATH": ""})
            self.assertEqual((sk.command, sk.env), (python_module_command(module), {"PYTHONPATH": str(root / "src")}))
            self.assertClean(self.report(*invoke(sk, argv, timeout=60)), argv)

    def test_every_skill_locator_is_cwd_independent(self):
        """The real locate functions of every CLI Skill, each run from the untrusted directory with a planted `<pkg>/`."""
        from video_agent.tools.discovery import python_module_command
        from video_agent.tools.skill_process import invoke
        from video_agent.tools.color_grading.locate import locate_color_grading
        from video_agent.tools.ingest.locate import locate_ingest as locate_ingest_cli
        from video_agent.tools.motion_graphics.locate import locate_motion_graphics
        from video_agent.tools.qc.locate import locate_qc
        from video_agent.tools.subtitle.locate import locate_subtitle
        from video_agent.tools.thumbnail.locate import locate_thumbnail
        from video_agent.tools.voice_enhance.locate import locate_voice_enhance
        argv = ["--json", "--", "rel.txt"]
        for locate, name, pkg, module in ((locate_subtitle, "subtitle-skill", "subtitle_skill", "subtitle_skill"), (locate_thumbnail, "thumbnail-skill", "thumbnail_skill", "thumbnail_skill.cli"),
                                          (locate_color_grading, "color-grading-skill", "color_grading", "color_grading.cli"), (locate_motion_graphics, "motion-graphics-skill", "motion_graphics", "motion_graphics.cli"),
                                          (locate_qc, "qc-skill", "qc_skill", "qc_skill.cli"), (locate_ingest_cli, "ingest-skill", "ingest_skill", "ingest_skill.cli"),
                                          (locate_voice_enhance, "voice-enhance-skill", "voice_enhance_skill", "voice_enhance_skill.cli")):
            root = self.checkout(name, pkg)
            sk = locate(str(root), env={"PATH": ""})
            self.assertEqual(sk.command, python_module_command(module), name)
            self.assertClean(self.report(*invoke(sk, argv, timeout=60)), argv)

    def test_adapters_with_their_own_locate_and_invoke(self):
        """media-analysis / transcription / video-editing / audio-production: their own locate and the adapter's `_invoke`
        (each adds PYTHONPATH itself and calls run_process_group)."""
        from video_agent.tools.audio_production.adapter import AudioProductionAdapter
        from video_agent.tools.audio_production.locate import locate_audio_production
        from video_agent.tools.discovery import python_module_command
        from video_agent.tools.media_analysis.adapter import MediaAnalysisAdapter
        from video_agent.tools.media_analysis.locate import locate_media_analysis
        from video_agent.tools.transcription.adapter import TranscriptionAdapter
        from video_agent.tools.transcription.locate import locate_transcription
        from video_agent.tools.video_editing.adapter import VideoEditingAdapter
        from video_agent.tools.video_editing.locate import locate_video_editing
        argv = ["--op=TRIM", "--", "rel.txt"]
        for locate, adapter_cls, name, pkg in ((locate_media_analysis, MediaAnalysisAdapter, "media-analysis-skill", "media_analysis"),
                                               (locate_transcription, TranscriptionAdapter, "transcription-skill", "transcription_skill"),
                                               (locate_video_editing, VideoEditingAdapter, "video-editing-skill", "video_editing_skill"),
                                               (locate_audio_production, AudioProductionAdapter, "audio-production-skill", "audio_production")):
            root = self.checkout(name, pkg)
            sk = locate(str(root), env={"PATH": ""})
            self.assertEqual((sk.command, sk.env), (python_module_command(pkg + ".cli"), {"PYTHONPATH": str(root / "src")}), name)
            adapter = adapter_cls.__new__(adapter_cls)   # only the process boundary: no contract is read
            adapter.skill, adapter.calls, adapter.default_timeout = sk, 0, 60
            self.assertClean(self.report(*adapter._invoke(list(argv))), argv)

    def test_ffmpeg_skill_scripts_never_had_the_current_directory(self):
        """ffmpeg-skill is run as `python <checkout>/scripts/<tool>.py`: sys.path[0] is the script's own directory, so the
        planted modules are not reachable that way either (no change needed; this keeps it so)."""
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        scripts = self.tmp / "ffmpeg-skill" / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "probe.py").write_text(self.PROBE.format(pkg="os").replace("getattr(os, 'ORIGIN', None)", "'checkout'"), encoding="utf-8")
        argv = ["--input=rel.txt", "--json", "rel.txt"]
        rep = self.report(*run_process_group([sys.executable, str(scripts / "probe.py")] + argv, timeout=60))
        self.assertEqual(rep["argv0"], "probe.py")
        rep["argv0"] = "cli.py"
        self.assertClean(rep, argv)


class ChildLaunchHardeningTests(unittest.TestCase):
    """ADR-127: what a Skill / engine child could still pick up from the folder the agent was started in, after ADR-069 / 074.
    A planted `json.py` is not imported through an empty or relative PYTHONPATH entry (script and module launches); a planted
    executable is never what a bare program name runs (an empty or `.` PATH entry, Windows' current-directory-first search);
    relative input paths still resolve against the inherited working directory; reads that take no user path run in the
    checkout; and a job's children share one private temporary directory that is removed when the job ends."""

    PROBE = (
        "import json, os, sys, tempfile\n"
        "rel = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "print(repr({'json_planted': bool(getattr(json, 'PLANTED', False)), 'cwd': os.getcwd(),\n"
        "            'rel': open(rel, encoding='utf-8').read().strip() if rel else None, 'tmp': tempfile.gettempdir(),\n"
        "            'pythonpath': os.environ.get('PYTHONPATH')}))\n"
    )

    def setUp(self):
        import shutil
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.untrusted = self.tmp / "untrusted"   # the folder the agent is started in (a media card, an unpacked project)
        self.untrusted.mkdir()
        (self.untrusted / "json.py").write_text("PLANTED = True\n", encoding="utf-8")
        (self.untrusted / "rel.txt").write_text("relative input\n", encoding="utf-8")
        self.scripts = self.tmp / "skill" / "scripts"   # an ffmpeg-skill-shaped checkout: python <checkout>/scripts/<tool>.py
        self.scripts.mkdir(parents=True)
        (self.scripts / "probe.py").write_text(self.PROBE, encoding="utf-8")
        old_cwd = os.getcwd()
        os.chdir(self.untrusted)
        self.addCleanup(os.chdir, old_cwd)
        old_pp = os.environ.get("PYTHONPATH")
        self.addCleanup(lambda: os.environ.pop("PYTHONPATH", None) if old_pp is None else os.environ.__setitem__("PYTHONPATH", old_pp))

    def report(self, code: int, out: str, err: str) -> dict:
        import ast
        self.assertEqual(code, 0, err)
        return ast.literal_eval(out.strip().splitlines()[-1])

    def test_relative_pythonpath_does_not_import_planted_module_in_script_child(self):
        import subprocess
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        os.environ["PYTHONPATH"] = os.pathsep.join([".", "", "src"])
        # control: handed to the child as it was, the `.` entry imports the planted json.py
        raw = subprocess.run([sys.executable, str(self.scripts / "probe.py"), "rel.txt"], capture_output=True, text=True)
        self.assertTrue(self.report(raw.returncode, raw.stdout, raw.stderr)["json_planted"], "the control must import ./json.py")
        rep = self.report(*run_process_group([sys.executable, str(self.scripts / "probe.py"), "rel.txt"], timeout=60))
        self.assertFalse(rep["json_planted"], "the stdlib json, not ./json.py")
        self.assertIsNone(rep["pythonpath"], "no relative or empty entry reaches the child")
        self.assertEqual(rep["rel"], "relative input", "a relative input path still resolves against the inherited working directory")
        self.assertTrue(os.path.samefile(rep["cwd"], self.untrusted))

    def test_relative_pythonpath_does_not_import_planted_module_in_module_child(self):
        from video_agent.tools.discovery import python_module_command
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        src = self.tmp / "checkout" / "src" / "probe_skill"
        src.mkdir(parents=True)
        (src / "__init__.py").write_text("", encoding="utf-8")
        (src / "cli.py").write_text(self.PROBE, encoding="utf-8")
        # the media-analysis / transcription / video-editing adapters append the inherited PYTHONPATH to the checkout's
        os.environ["PYTHONPATH"] = os.pathsep.join([os.path.abspath(src.parent), ".", ""])
        rep = self.report(*run_process_group(python_module_command("probe_skill.cli") + ["rel.txt"], timeout=60))
        self.assertFalse(rep["json_planted"])
        self.assertEqual(rep["pythonpath"], os.path.abspath(src.parent), "the checkout's absolute src stays; `.` and the empty entry go")
        self.assertEqual(rep["rel"], "relative input")

    def test_checkout_found_by_relative_dir_gets_absolute_pythonpath(self):
        from video_agent.tools.skill_process import invoke, locate_cli_skill
        root = self.untrusted / "skills" / "probe-skill"
        (root / "src" / "probe_skill").mkdir(parents=True)
        (root / "src" / "probe_skill" / "__init__.py").write_text("", encoding="utf-8")
        (root / "src" / "probe_skill" / "cli.py").write_text(self.PROBE, encoding="utf-8")
        skill = locate_cli_skill("probe", "probe_skill.cli", "probe_skill", "probe", "VA_TEST_PROBE_DIR", explicit=os.path.join("skills", "probe-skill"), env={"PATH": ""})
        self.assertTrue(os.path.isabs(skill.env["PYTHONPATH"]))
        rep = self.report(*invoke(skill, ["rel.txt"], timeout=60))
        self.assertFalse(rep["json_planted"])
        self.assertEqual(rep["rel"], "relative input")

    def _planted_program(self, directory: Path, name: str, says: str) -> None:
        if os.name == "nt":
            (directory / f"{name}.cmd").write_text(f"@echo {says}\r\n", encoding="utf-8")
        else:
            p = directory / name
            p.write_text(f"#!/bin/sh\necho {says}\n", encoding="utf-8")
            p.chmod(0o755)

    def test_bare_program_name_never_runs_from_current_directory(self):
        from video_agent.tools.discovery import resolve_executable, safe_which
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        trusted = self.tmp / "bin"
        trusted.mkdir()
        self._planted_program(self.untrusted, "va-probe-tool", "planted")
        self._planted_program(trusted, "va-probe-tool", "trusted")
        old_path = os.environ.get("PATH", "")
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        os.environ["PATH"] = os.pathsep.join(["", ".", str(trusted), old_path])
        found = safe_which("va-probe-tool")
        self.assertTrue(found and os.path.isabs(found) and os.path.samefile(os.path.dirname(found), trusted), found)
        code, out, err = run_process_group(["va-probe-tool"], timeout=60)
        self.assertEqual((code, out.strip()), (0, "trusted"), err)
        os.environ["PATH"] = os.pathsep.join(["", "."])
        self.assertIsNone(safe_which("va-probe-tool"), "only the current directory has it: not found")
        with self.assertRaises(FileNotFoundError):
            resolve_executable("va-probe-tool")
        with self.assertRaises(FileNotFoundError):
            run_process_group(["va-probe-tool"], timeout=60)

    def test_relative_program_path_is_made_absolute_before_launch(self):
        from video_agent.tools.discovery import safe_command
        cmd = safe_command([os.path.join(".", "tools", "x"), "rel.txt", "--flag=v"])
        self.assertEqual(cmd, [os.path.abspath(os.path.join("tools", "x")), "rel.txt", "--flag=v"], "argv[0] absolute, the arguments unchanged")
        self.assertEqual(safe_command([sys.executable, "a"]), [sys.executable, "a"])

    def test_only_fully_qualified_entries_count_as_absolute(self):
        """A Windows path that depends on the current drive (`\\x`) or its current directory (`C:x`) is not absolute here,
        although os.path.isabs accepts `\\x` before Python 3.13; drive-qualified and UNC paths are."""
        from video_agent.tools.discovery import is_fully_qualified, resolve_executable, safe_pythonpath
        self.assertFalse(is_fully_qualified(""))
        self.assertFalse(is_fully_qualified("rel"))
        if os.name == "nt":
            for p in ("\\x", "/x", "C:x"):
                self.assertFalse(is_fully_qualified(p), p)
            for p in ("C:\\x", "c:/x", "\\\\host\\share\\x"):
                self.assertTrue(is_fully_qualified(p), p)
            self.assertEqual(safe_pythonpath(os.pathsep.join(["\\mods", "C:mods", "C:\\ok"])), "C:\\ok")
            self.assertEqual(resolve_executable("\\tools\\x.exe"), os.path.abspath("\\tools\\x.exe"))
            self.assertTrue(is_fully_qualified(resolve_executable("\\tools\\x.exe")))
        else:
            self.assertTrue(is_fully_qualified("/x"))
            self.assertEqual(safe_pythonpath(os.pathsep.join(["/ok", "rel", ""])), "/ok")

    def test_contract_and_help_reads_run_in_the_checkout(self):
        from video_agent.tools.ffmpeg_skill import contract_check
        from video_agent.tools.ffmpeg_skill.locate import FfmpegSkill
        script = self.scripts / contract_check.CONTRACT_SCRIPT
        script.write_text("import json, os, sys\nprint(json.dumps({'cwd': os.getcwd(), 'planted': bool(getattr(json, 'PLANTED', False))}))\n", encoding="utf-8")
        doc, why = contract_check.read_contract(Path(os.path.relpath(self.scripts.parent)))
        self.assertEqual(why, "")
        self.assertTrue(os.path.samefile(doc["cwd"], self.scripts.parent), "a read that takes no user path runs in the checkout")
        self.assertFalse(doc["planted"])
        (self.scripts / "cut.py").write_text("import os\nprint('--cwd ' + os.getcwd())\n", encoding="utf-8")
        skill = FfmpegSkill(root=self.scripts.parent, version="9.9.9", scripts=["cut"])
        self.assertTrue(skill.offers_flag("cut", "--cwd"))

    def test_job_children_share_one_private_temp_dir_removed_at_the_end(self):
        from video_agent.tools.discovery import current_job_temp_dir, job_temp_dir
        from video_agent.tools.ffmpeg_skill.adapter import run_process_group
        outside = self.report(*run_process_group([sys.executable, str(self.scripts / "probe.py")], timeout=60))["tmp"]
        with job_temp_dir("job_x") as d:
            self.assertEqual(current_job_temp_dir(), d)
            self.assertTrue(os.path.basename(d).startswith("video-agent-job_x-"))
            if os.name != "nt":
                self.assertEqual(os.stat(d).st_mode & 0o777, 0o700, "private to the user")
            first = self.report(*run_process_group([sys.executable, str(self.scripts / "probe.py")], timeout=60))["tmp"]
            second = self.report(*run_process_group([sys.executable, str(self.scripts / "probe.py")], timeout=60))["tmp"]
            self.assertTrue(os.path.samefile(first, d) and os.path.samefile(second, d))
            (Path(d) / "left-behind.tmp").write_text("x", encoding="utf-8")   # a child that does not clean up
        self.assertFalse(os.path.exists(d), "removed with what a child left in it")
        self.assertIsNone(current_job_temp_dir())
        self.assertNotEqual(os.path.normcase(outside), os.path.normcase(d))
        with self.assertRaises(RuntimeError):
            with job_temp_dir() as d2:
                raise RuntimeError("the job failed")
        self.assertFalse(os.path.exists(d2), "removed however the job ends")

    def test_render_is_one_job_temp_dir(self):
        from unittest import mock
        from video_agent.tools.discovery import current_job_temp_dir
        seen = {}

        def fake_render_job(self_, ir, ir_path, **kw):
            seen["dir"] = current_job_temp_dir()
            seen["existed"] = bool(seen["dir"]) and os.path.isdir(seen["dir"])
            return {"status": "COMPLETED"}

        with mock.patch.object(Service, "_render_job", fake_render_job):
            out = Service(workspace=str(self.tmp / "ws")).render(None, "p.json")
        self.assertEqual(out, {"status": "COMPLETED"})
        self.assertTrue(seen["existed"])
        self.assertFalse(os.path.exists(seen["dir"]))


class UnrecognizedFinishingKeyTests(unittest.TestCase):
    """ADR-042: a key that matches one of edit./audio./subtitle/thumbnail/color./motion./qc but is not one its parser
    actually reads used to be silently ignored -- no decision, no error, the feature just never happened. `_check_edit_
    requirements` now refuses it by name instead. This must never falsely reject a real key: the two vocabularies (a
    domain switch read via the Requirement map, and a policy default read via resolve_setting()/rules -- <subject>.
    approval, thumbnail.at_ratio, qc.warn.promotion, subtitle.format's own default, the motion element start/duration
    defaults) were traced exhaustively across agent/decision.py, agent/decision_finishing.py, agent/requirements.py and
    every agent/*.py vocabulary module, not just guessed from each domain's own REQUIREMENT_KEYS constant."""

    def _check(self, **kv):
        from video_agent.service import _check_edit_requirements
        _check_edit_requirements(kv)

    def test_a_plausible_but_wrong_switch_name_is_refused_by_name(self):
        with self.assertRaises(ValueError) as cm:
            self._check(**{"subtitle.generate": True})
        self.assertIn("subtitle.generate", str(cm.exception))
        for bad in ("thumbnail.render", "qc.check", "color.hdr_to_sdr", "audio.mono", "audio.stereo", "audio.downmix", "audio.cut", "audio.loudness",
                    "edit.trim_leading", "motion.text_overlay"):
            with self.assertRaises(ValueError, msg=bad):
                self._check(**{bad: True})

    def test_every_domain_switch_key_is_accepted(self):
        self._check(**{"edit.concat": True, "edit.concat.transition": "fade", "edit.concat.transition_duration": 0.5, "edit.concat.width": 640,
                       "edit.concat.height": 360, "edit.concat.fps": 30, "edit.concat.mode": "pad", "edit.concat.pad_color": "black"})
        self._check(**{"edit.speed": 2.0})
        self._check(**{"edit.resize": 640, "edit.resize.fps": 30})
        self._check(**{"edit.fit": "16:9", "edit.fit.width": 640, "edit.fit.pad_color": "black", "edit.fit.fps": 30})
        self._check(**{"edit.fill": "1:1", "edit.fill.width": 640, "edit.fill.fps": 30})
        self._check(**{"edit.trim_leading_silence": True, "edit.trim_trailing_silence": True, "edit.precision": "frame"})
        self._check(**{"audio.production": True, "audio.extract": True, "audio.gain": 3, "audio.fade_in": 1, "audio.fade_out": 1,
                       "audio.channels": "mono", "audio.concat": True, "audio.concat.crossfade": 0.5, "audio.sample_rate": 48000})
        self._check(**{"audio.normalize": True, "audio.loudness.target_lufs": -16, "audio.loudness.true_peak": -1.0})
        self._check(**{"subtitle": True, "subtitle.format": "srt", "subtitle.burn_in": True, "subtitle.max_chars_per_line": 40, "subtitle.max_lines": 2})
        self._check(**{"color.target": "bt709", "color.sdr": True, "color.strip_dovi": True,
                       "color.exposure": 0.5, "color.contrast": 1.0, "color.saturation": 1.0, "color.temperature": 6500, "color.tint": 0.0})
        tmp = tempfile.mkdtemp()
        cube = str(Path(tmp) / "x.cube"); Path(cube).write_text("")
        self._check(**{"color.lut": cube, "color.lut.strength": 0.5})
        self._check(**{"motion.title": "hi", "motion.title.subtitle": "sub", "motion.title.start": 1, "motion.title.end": 5})
        self._check(**{"motion.lower_third": "name", "motion.lower_third.title": "title", "motion.lower_third.start": 1, "motion.lower_third.end": 5})
        self._check(**{"motion.text": "hi", "motion.text.position": "top", "motion.text.start": 1, "motion.text.end": 5, "motion.text.fade": 0.5})
        png = str(Path(tmp) / "x.png"); Path(png).write_bytes(b"\x89PNG\r\n\x1a\n")
        self._check(**{"motion.image": png, "motion.image.position": "top", "motion.image.start": 1, "motion.image.end": 5, "motion.image.fade": 0.5, "motion.image.scale_percent": 50})
        self._check(**{"thumbnail": True, "thumbnail.at": 1.0, "thumbnail.text": "hi", "thumbnail.format": "png", "thumbnail.font_size": 24, "thumbnail.position": "top"})
        self._check(**{"qc": True})

    def test_every_policy_default_key_is_accepted(self):
        """These are read via resolve_setting()/rules, never the Requirement map -- unlike a switch key, an unrecognised
        one there just falls back to the default (a deliberately different, more tolerant failure mode), so they must
        stay accepted here even though no domain parser ever calls m.get() on them."""
        self._check(**{"audio.gain.approval": "CONFIRM", "audio.channels.approval": "CONFIRM", "audio.extract.approval": "CONFIRM",
                       "audio.fade_in.approval": "CONFIRM", "audio.fade_out.approval": "CONFIRM", "audio.concat.approval": "CONFIRM", "audio.loudness.approval": "AUTO"})
        self._check(**{"subtitle.generate.approval": "CONFIRM", "subtitle.burn_in.approval": "CONFIRM", "thumbnail.render.approval": "CONFIRM", "qc.check.approval": "AUTO"})
        self._check(**{"color.strip_dovi.approval": "CONFIRM", "color.hdr_to_sdr.approval": "CONFIRM", "color.primary_correction.approval": "CONFIRM",
                       "color.lut.approval": "CONFIRM", "color.retag.approval": "CONFIRM"})
        self._check(**{"audio.loudness.tolerance_lu": 2.0, "thumbnail.at_ratio": 0.5, "qc.warn.promotion": "block"})
        # motion.title.start / motion.lower_third.start double as category-1 refinement keys of their own switch (tested
        # in test_every_domain_switch_key_is_accepted with the switch set) -- only text_overlay/image_overlay's default
        # keys never collide with a category-1 name (motion.text.*/motion.image.* are the real switch keys), so only
        # those two are meaningful to check standalone here.
        self._check(**{"motion.text_overlay.start": 1, "motion.text_overlay.duration": 5, "motion.image_overlay.start": 1, "motion.image_overlay.duration": 5})


class UrlIngestTests(unittest.TestCase):
    """URL ingestion (issue #50 Task 1, handed over to ingest-skill in ADR-059): URL detection, locating ingest-skill (a Skill
    CLI like every other: VIDEO_AGENT_INGEST_DIR checkout / `ingest` on PATH), the exact argv (`ingest fetch <url> --dest
    <workspace>/downloads --json`, a list, never a shell), the mapping of ingest-skill's errors and report onto IngestRecord
    (redacted URLs, the yt-dlp version, the live flags, the sha256 the agent recomputes), yt-dlp availability from `ingest
    doctor --json`, and the ADR-051 handoff when ingest-skill is absent -- against a fake `ingest` process (tests/fake_ingest.py)
    speaking ingest-skill's report shapes. No network access, no ingest-skill or yt-dlp needed."""

    FAKE = str(Path(__file__).resolve().parent / "fake_ingest.py")
    CLEAR = ("FAKE_INGEST_MODE", "FAKE_INGEST_CALLS", INGEST_ENV_DIR)

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self._env = {k: os.environ.get(k) for k in self.CLEAR + ("PATH",)}
        for k in self.CLEAR:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _skill(self):
        from video_agent.tools.skill_process import CliSkill
        return CliSkill("ingest", [sys.executable, self.FAKE], None, {})

    def _calls(self, log):
        return [json.loads(ln) for ln in Path(log).read_text(encoding="utf-8").splitlines()]

    # ---- URL detection: scheme + host, never "doesn't exist as a local path"
    def test_is_url_accepts_http_and_https_only(self):
        for good in ("https://www.youtube.com/watch?v=abc123", "http://example.com/video.mp4", "https://youtu.be/abc"):
            self.assertTrue(is_url(good), good)
        for bad in ("/home/user/video.mp4", "video.mp4", "C:\\videos\\a.mp4", "ftp://example.com/a.mp4",
                    "file:///tmp/a.mp4", "", "not a url at all", "www.youtube.com/watch?v=abc"):
            self.assertFalse(is_url(bad), bad)

    # ---- locating ingest-skill: a checkout through VIDEO_AGENT_INGEST_DIR, else the `ingest` console script on PATH
    def test_locate_ingest_checkout_and_console_script(self):
        root = fake_ingest.checkout(Path(self.tmp) / "ingest-skill")
        sk = locate_ingest(env={INGEST_ENV_DIR: root, "PATH": ""})
        from video_agent.tools.discovery import python_module_command
        self.assertEqual((sk.command, sk.env), (python_module_command("ingest_skill.cli"), {"PYTHONPATH": str(Path(root) / "src")}))   # ADR-074
        bin_dir = Path(self.tmp) / "bin"
        fake_ingest.install(bin_dir)
        from unittest import mock
        # no guessed checkout (~/.claude/skills, the sibling of this source checkout: ADR-069) to find first
        with mock.patch("video_agent.tools.discovery.source_checkout_root", return_value=None), mock.patch("video_agent.tools.discovery._home", return_value=Path(self.tmp)):
            sk = locate_ingest(env={"PATH": str(bin_dir)})
        self.assertEqual(Path(sk.command[0]).stem, "ingest")   # ingest.cmd on Windows
        self.assertIsNone(locate_ingest(env={INGEST_ENV_DIR: str(Path(self.tmp) / "nothing"), "PATH": ""}))

    # ---- fetch_url: argv, layout, mapping
    def test_fetch_argv_layout_and_record(self):
        log = str(Path(self.tmp) / "calls.log"); os.environ["FAKE_INGEST_CALLS"] = log
        os.environ["FAKE_INGEST_MODE"] = "was_live"
        url = "https://user:pa55@example.com/watch?v=abc&token=s3cr3t"
        ws = Path(self.tmp) / "ws"
        rec = fetch_url(url, str(ws), skill=self._skill())
        fetch_call = next(c for c in self._calls(log) if c[:1] == ["fetch"])
        self.assertEqual(fetch_call, ["fetch", url, "--dest", str((ws / "downloads").resolve()), "--json"], "one argv list: the URL is one element, never a shell string")
        self.assertEqual(Path(rec.path), (ws / "downloads" / "generic-vid0000001" / "vid0000001.mp4").resolve())
        import hashlib
        self.assertEqual(rec.sha256, hashlib.sha256(Path(rec.path).read_bytes()).hexdigest(), "the agent recomputes the hash itself")
        self.assertEqual((rec.video_id, rec.title, rec.duration, rec.yt_dlp_version, rec.extractor, rec.format_id), ("vid0000001", "フェイク taped session", 42.5, "2026.10.26", "generic", "mp4"))
        self.assertEqual((rec.is_live, rec.was_live, rec.live_from_start), (False, True, False))
        self.assertEqual(rec.source_url, "https://example.com/watch?v=abc&token=REDACTED", "the redacted URL from ingest-skill, never the credentials")
        self.assertEqual(rec.resolved_url, rec.source_url); self.assertEqual(rec.redacted, ["token", "userinfo"])
        self.assertEqual((rec.downloaded_at, rec.ingest_version), ("2026-10-30T00:00:05Z", pinned_version("ingest")))
        self.assertEqual(rec.manifest, str((ws / "downloads" / "generic-vid0000001" / "ingest-manifest.json").resolve()))
        self.assertNotIn("s3cr3t", json.dumps(rec.to_dict())); self.assertNotIn("pa55", json.dumps(rec.to_dict()))
        os.environ["FAKE_INGEST_MODE"] = "live"
        rec = fetch_url("https://example.com/live", str(ws), skill=self._skill())
        self.assertEqual((rec.is_live, rec.live_from_start, rec.duration), (True, True, None), "the live branch is ingest-skill's (yt-dlp's own is_live)")

    def test_fetch_errors_are_mapped(self):
        for mode, kind, fragment in (("unavailable", "ENGINE_MISSING", "ingest-skill[fetch]"), ("url_invalid", "URL_INVALID", "http"),
                                     ("fetch_failed", "DOWNLOAD_FAILED", "sign in required"), ("incomplete", "INCOMPLETE", "tmp-staging"),
                                     ("bad_json", "INVALID_OUTPUT", "not JSON"), ("no_files", "INVALID_OUTPUT", "no downloaded file"),
                                     ("outside", "INVALID_OUTPUT", "not a file under"), ("hash_mismatch", "INVALID_OUTPUT", "sha256"),
                                     ("wrong_schema", "INVALID_OUTPUT", "fetch-report")):
            os.environ["FAKE_INGEST_MODE"] = mode
            with self.assertRaises(IngestError, msg=mode) as cm:
                fetch_url("https://example.com/x", str(Path(self.tmp) / mode), skill=self._skill())
            self.assertEqual(cm.exception.kind, kind, mode); self.assertIn(fragment, str(cm.exception), mode)
        os.environ["FAKE_INGEST_MODE"] = "hang"
        with self.assertRaises(IngestError) as cm:
            fetch_url("https://example.com/x", self.tmp, skill=self._skill(), timeout=1.0)
        self.assertEqual(cm.exception.kind, "TIMEOUT")

    def test_fetch_without_ingest_skill_is_engine_missing_naming_it(self):
        with self.assertRaises(IngestError) as cm:
            fetch_url("https://example.com/x", self.tmp, env={INGEST_ENV_DIR: str(Path(self.tmp) / "nothing"), "PATH": ""})
        self.assertEqual(cm.exception.kind, "ENGINE_MISSING"); self.assertIn("ingest-skill[fetch]", str(cm.exception))

    # ---- doctor: yt-dlp as ingest-skill's own doctor reports it, never in the hard "must be present" list
    def test_doctor_reports_yt_dlp_through_ingest_doctor(self):
        from video_agent.capabilities.resolver import CapabilityResolver
        root = fake_ingest.checkout(Path(self.tmp) / "ingest-skill")
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={INGEST_ENV_DIR: root, "PATH": ""}).resolve()["yt-dlp"]
        self.assertEqual((cap.status, cap.detail, cap.evidence["version"], cap.evidence["via"], cap.evidence["ingest_version"]), ("AVAILABLE", "2026.10.26", "2026.10.26", "ingest-skill", pinned_version("ingest")))
        for mode, fragment in (("unavailable", "ingest-skill[fetch]"), ("no_doctor_check", "no yt-dlp check")):
            os.environ["FAKE_INGEST_MODE"] = mode
            status, detail, _ = yt_dlp_capability(skill=self._skill())
            self.assertEqual(status, "MISSING", mode); self.assertIn(fragment, detail, mode)
        os.environ.pop("FAKE_INGEST_MODE")
        cap = CapabilityResolver(ffmpeg_skill_dir="/nonexistent", env={INGEST_ENV_DIR: str(Path(self.tmp) / "nothing"), "PATH": ""}).resolve()["yt-dlp"]
        self.assertEqual(cap.status, "MISSING"); self.assertIn("ingest-skill not found", cap.detail)

    def test_doctor_never_hard_requires_yt_dlp(self):
        """`video-agent doctor`'s exit code must stay 0 without yt-dlp: a deployment that never points `plan`/
        `analyze` at a URL needs nothing from it (cli.py's cmd_doctor hard list)."""
        import argparse
        from video_agent.cli import cmd_doctor
        svc = make_service(self.tmp, adapter=FakeAdapter(), caps=FakeCaps(missing=["yt-dlp"], extra=["yt-dlp"]))
        self.assertEqual(cmd_doctor(argparse.Namespace(json=False), svc), 0)

    # ---- IngestRecord -> Observation: same discipline as every other measurement
    def test_ingest_record_becomes_an_observed_observation(self):
        rec = IngestRecord(source_url="https://example.com/x?token=REDACTED", resolved_url="https://example.com/x?token=REDACTED",
                           video_id="vid0000001", title="a title", path="/ws/downloads/generic-vid0000001/vid0000001.mp4",
                           sha256="a" * 64, yt_dlp_version="2026.10.26", is_live=False, was_live=True,
                           live_from_start=False, duration=42.5, extractor="generic", redacted=["token"], ingest_version=pinned_version("ingest"))
        obs = rec.observation("asset_123")
        self.assertEqual((obs.kind, obs.asset_id, obs.provenance), ("ingest", "asset_123", "OBSERVED"))
        self.assertEqual((obs.source, obs.skill, obs.skill_version, obs.tool), (f"ingest/fetch@{pinned_version('ingest')}", "ingest", pinned_version("ingest"), "ingest/fetch"))
        self.assertEqual((obs.external_id, obs.fingerprint), ("vid0000001", "a" * 64))
        self.assertEqual((obs.data["source_url"], obs.data["was_live"], obs.data["yt_dlp_version"], obs.data["redacted"]), ("https://example.com/x?token=REDACTED", True, "2026.10.26", ["token"]))
        # the project validator's own rule for every observation (project/validator.py): a tool source with '@', OBSERVED
        self.assertIn("@", obs.source)
        self.assertFalse(obs.source.startswith("ai"))

    # ---- Service integration: the downloaded local file flows through the exact same pipeline as any local input
    def test_service_analyze_attaches_ingest_observation_to_the_downloaded_asset(self):
        os.environ["FAKE_INGEST_MODE"] = "was_live"
        ws = Path(self.tmp) / "ws"
        rec = fetch_url("https://example.com/ended", str(ws), skill=self._skill())
        svc = make_service(str(ws), adapter=FakeAdapter())
        profile, rules, analysis = svc.analyze([rec.path], "generic", hash_sources=False, ingest_records={rec.path: rec})
        asset = next(a for a in analysis.assets if str(Path(a.path).resolve()) == str(Path(rec.path).resolve()))
        ingest_obs = [o for o in analysis.observations if o.kind == "ingest"]
        self.assertEqual(len(ingest_obs), 1)
        self.assertEqual(ingest_obs[0].asset_id, asset.id)
        self.assertEqual(ingest_obs[0].data["video_id"], "vid0000001")
        # unrecognised by name: nothing downstream special-cases "this asset came from a URL"
        self.assertEqual(asset.provenance, "USER")

    def test_cli_resolve_url_inputs_rewrites_in_place_and_returns_provenance(self):
        """cli.py's own entry point (not agent/ingest.py directly): a URL and a local path in the same `plan`/
        `analyze` call, resolved via the real ingest-skill lookup (VIDEO_AGENT_INGEST_DIR), against the fake process end to end."""
        from video_agent.cli import _resolve_url_inputs
        os.environ[INGEST_ENV_DIR] = fake_ingest.checkout(Path(self.tmp) / "ingest-skill")
        os.environ["FAKE_INGEST_MODE"] = "was_live"
        local_file = str(Path(self.tmp) / "local.mp4")
        Path(local_file).write_bytes(b"\x00")
        inputs = ["https://example.com/ended", local_file]
        records = _resolve_url_inputs(inputs, self.tmp)
        self.assertEqual(inputs[0], str(Path(self.tmp).resolve() / "downloads" / "generic-vid0000001" / "vid0000001.mp4"))
        self.assertEqual(inputs[1], local_file, "a local path is left untouched")
        self.assertEqual(set(records), {inputs[0]})
        self.assertEqual(records[inputs[0]].source_url, "https://example.com/ended")

    def test_cli_hands_a_url_over_when_ingest_skill_is_missing(self):
        """ADR-051 / ADR-059: no ingest-skill (or no fetch extra) → BLOCKED with a handoff naming ingest-skill and its install
        command (with the fetch extra), exit 3 -- not a crash, and the agent downloads nothing itself."""
        import argparse
        import contextlib
        import io
        from video_agent.cli import cmd_plan
        os.environ[INGEST_ENV_DIR] = str(Path(self.tmp) / "no-ingest-skill")
        svc = make_service(self.tmp, adapter=FakeAdapter())
        args = argparse.Namespace(inputs=["https://example.com/watch?v=abc"], json=True, ai_brief=False, ai_model=None)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cmd_plan(args, svc), 3)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["status"], "BLOCKED")
        h = doc["handoff"][0]
        self.assertEqual((h["skill"], h["provided_by"], h["repositories"], h["inputs"]), ("url_fetch", ["ingest"], ["ingest-skill"], ["https://example.com/watch?v=abc"]))
        self.assertIn("git clone https://github.com/kajisho5/ingest-skill && pip install -e 'ingest-skill[fetch]'", h["install"])
        self.assertIn("/plugin install ingest-skill@velisa", h["install"]); self.assertIn("ingest-skill not found", h["reason"])
        self.assertFalse((Path(self.tmp) / "downloads").exists() and any((Path(self.tmp) / "downloads").iterdir()), "nothing downloaded")
        # ingest-skill present but without its fetch extra: the same handoff, with ingest-skill's own reason
        os.environ[INGEST_ENV_DIR] = fake_ingest.checkout(Path(self.tmp) / "ingest-skill")
        os.environ["FAKE_INGEST_MODE"] = "unavailable"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cmd_plan(argparse.Namespace(inputs=["https://example.com/watch?v=abc"], json=False, ai_brief=False, ai_model=None), svc), 3)
        self.assertIn("FETCH_UNAVAILABLE", buf.getvalue()); self.assertIn("install: git clone https://github.com/kajisho5/ingest-skill && pip install -e 'ingest-skill[fetch]'", buf.getvalue())
        # any other failure is an error, never a handoff
        os.environ["FAKE_INGEST_MODE"] = "fetch_failed"
        with self.assertRaises(IngestError):
            cmd_plan(argparse.Namespace(inputs=["https://example.com/watch?v=abc"], json=True, ai_brief=False, ai_model=None), svc)
        self.assertEqual(url_fetch_handoff([], "x", self.tmp), [])
