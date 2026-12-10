"""QA after execution: video/audio facts vs expectations, delivery compliance via the selected delivery_check tool,
incidents for FAILs. Rendering success is not production success."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..agent import qc_checks
from ..agent.bgm import BGM_OUTPUT
from ..agent.editing import delivery_subjects
from ..agent.qc import PACKAGE_KIND, admit, admit_package
from ..agent.transcript_verify import timeline_of
from ..artifacts import artifact_id
from ..media.analysis import loudness_facts, probe_facts
from ..models import Incident, ToolResult
from ..tools.base import ToolAdapter, ToolError
from ..tools.remotion.adapter import LAYERS_SCHEMA
from ..tools.motion_graphics.adapter import LAYERS_SCHEMA as GRAPHICS_LAYERS_SCHEMA


@dataclass
class QAItem:
    layer: str          # video | audio | delivery | visual
    name: str
    status: str         # PASS | WARN | FAIL | SKIP
    observed: Any
    expected: Any
    kind: str = "format"
    fix_hint: str = ""
    artifact: str = ""
    # ---- QC_ARCHITECTURE.md §5 (ADR-039, Phase 5): `threshold_source` says whether `expected` came from this
    # Plan's own declared intent (kept ranges / concat timeline / speed factor for duration, the plan's own
    # loudness-normalization target) or from a fixed, context-free rule (everything else here) -- the doc's own
    # framing, not a new kind of question, just the existing threshold's provenance made visible on the finding.
    # `subject_artifact_id` names which registered Artifact this item verified (computed the same way
    # `artifacts.artifact_id()` will when `_register_artifacts()` runs, so it resolves even though QA runs first).
    threshold_source: str = "rule"    # "plan" | "rule"
    subject_artifact_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class QAReport:
    items: List[QAItem] = field(default_factory=list)
    incidents: List[Incident] = field(default_factory=list)
    sheets: List[str] = field(default_factory=list)
    measurements: List[Dict[str, Any]] = field(default_factory=list)   # every tool call QA made, for provenance

    @property
    def status(self) -> str:
        st = {i.status for i in self.items}
        return "FAIL" if "FAIL" in st else ("WARN" if "WARN" in st else "PASS")

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "items": [i.to_dict() for i in self.items], "incidents": [i.to_dict() for i in self.incidents], "sheets": self.sheets, "measurements": self.measurements}


REQUIRED_SKILLS = ("media_probe", "loudness_analysis", "delivery_check")   # visual_inspection is optional (contact sheet only)


def filler_removed_seconds(ir_doc: Dict[str, Any], paths: Dict[str, str], results: List[ToolResult]) -> Dict[str, Optional[float]]:
    """ADR-072: source asset id → the seconds audio-production reports its FILLER_REMOVE removed (`measurements.filler_remove.removed_seconds`
    of the successful result whose output is the operation's output), or None when no such result says so. What is matched is the
    Skill's business, so the expected length after it is the plan's upper bound less this observed amount."""
    out: Dict[str, Optional[float]] = {}
    for op in (ir_doc.get("audio") or {}).get("operations") or []:
        if op.get("type") != "audio.filler_remove":
            continue
        want = paths.get(str(op.get("output")))
        val: Optional[float] = None
        for r in results or []:
            if not r.ok or not want or not r.output or os.path.abspath(str(r.output)) != os.path.abspath(want):
                continue
            meas = (((r.data or {}).get("operation") or {}).get("measurements") or {}).get("filler_remove") or {}
            sec = meas.get("removed_seconds")
            if isinstance(sec, (int, float)) and not isinstance(sec, bool) and sec >= 0:
                val = float(sec)
        out[str(op.get("asset"))] = val
    return out


def export_verification_items(result: Optional[ToolResult], art: str, incidents: List[Incident]) -> List[QAItem]:
    """ADR-121: the delivery export tool may report error.kind `verification` when the written file misses a required delivery
    property (streams, codec, frame_size, frame_rate, duration, file_size); the file is kept. Each failed step is a delivery FAIL here,
    with an incident, so the job's QA fails on it. Nothing for a result without that error."""
    if result is None or not isinstance(result.data, dict):
        return []
    err = result.data.get("error")
    if not isinstance(err, dict) or err.get("kind") != "verification":
        return []
    items: List[QAItem] = []
    for step in result.data.get("verification") or []:
        if not isinstance(step, dict) or step.get("ok") is not False:
            continue
        name = str(step.get("step") or "export")
        items.append(QAItem("delivery", f"export_{name}", "FAIL", step.get("measured"), step.get("expected"), artifact=art,
                            fix_hint=f"export verification: {step.get('attribution') or 'unresolved'}"))
    if not items:   # the error says verification failed but names no step: still a failure, never a pass
        items.append(QAItem("delivery", "export_verification", "FAIL", str(err.get("message") or "failed")[:200], "every required delivery property", artifact=art))
    incidents.append(Incident(type="DELIVERY_SPEC_FAILURE", severity="MEDIUM", evidence=[art],
                              possible_cause=str(err.get("message") or "export verification failed")[:300],
                              recommended_action="inspect the export's verification rows; the file was kept for review"))
    return items


def run_qa(adapter: ToolAdapter, ir_doc: Dict[str, Any], paths: Dict[str, str], results: List[ToolResult], tools: Dict[str, str], sheet_dir: Optional[str] = None,
           check_by_artifact: Optional[Dict[str, ToolResult]] = None, qc_by_artifact: Optional[Dict[str, ToolResult]] = None,
           export_by_artifact: Optional[Dict[str, ToolResult]] = None,
           qc_packages: Optional[List[Any]] = None, documents: Optional[Dict[str, Optional[ToolResult]]] = None) -> QAReport:
    """check_by_artifact maps artifact id -> the check ToolResult the executor already produced, so QA does not measure twice.
    qc_by_artifact maps artifact id -> the qc/check ToolResult of the QC gate (ADR-032): admitted only when its fingerprint is the
    sha256 QA computes itself; its verdict is an additional gate beside the agent's own checks, never a replacement.
    qc_packages: (qc op args, ToolResult) of each deliverable set the gate checked together (ADR-065, kind delivery_package): admitted only
    when every member's fingerprint is QA's own sha256 of it; its verdict becomes a `delivery_package` item on every member.
    documents: document id -> the artifacts-skill verify ToolResult of each `qa.documents` entry (ADR-095), as QA items (layer document).
    tools: skill → tool id map selected by SkillRegistry for this environment. QA has no default engine; a missing
    measurement skill is an explicit error, never a silent fallback."""
    if tools is None:
        raise TypeError("run_qa needs the skill → tool map resolved by SkillRegistry (tools=None is not allowed)")
    missing = [x for x in REQUIRED_SKILLS if not tools.get(x)]
    if missing:
        raise ToolError("no tool selected for skill(s): " + ", ".join(missing) + " (SkillRegistry.resolve_tools must provide them)")
    rep = QAReport()
    check_by_artifact = check_by_artifact or {}
    qc_by_artifact = qc_by_artifact or {}
    export_by_artifact = export_by_artifact or {}
    qc_enabled = bool(((ir_doc.get("qa") or {}).get("qc") or {}).get("enabled"))

    def qc_items(art: str, path: str, expected_kind: str, qc_key: Optional[str] = None) -> None:
        """The QC gate's verdict for an artifact as QA items (layer qc): admission first (fingerprint == QA's own sha256 of the file,
        the kind QA asked for, OBSERVED), then the verdict and every failing / warning check by name. `qc_key` is the id the qc op was
        actually compiled against when it differs from `art` (a no-preset target gates the subject's own media directly, ADR-032)."""
        if not qc_enabled:
            return
        r = qc_by_artifact.get(qc_key or art)
        if r is None:
            rep.items.append(QAItem("qc", "verdict", "FAIL", "no report", "an admitted qc report", kind="judgement", artifact=art, fix_hint="the QC gate was planned but no report exists for this artifact"))
            return
        digest = _sha256(path)
        data = r.data if isinstance(r.data, dict) else {}
        if not r.ok:
            err = (data.get("error") or {})
            rep.items.append(QAItem("qc", "verdict", "FAIL", f"{err.get('code')}: {err.get('message')}", "an admitted qc report", kind="judgement", artifact=art))
            return
        problems = admit(data, digest, expected_kind)
        if problems:
            rep.items.append(QAItem("qc", "verdict", "FAIL", "; ".join(problems), "an admitted qc report", kind="judgement", artifact=art, fix_hint="the report does not describe this file as QA measured it"))
            return
        verdict = str(data.get("verdict"))
        rep.items.append(QAItem("qc", "verdict", "PASS" if verdict == "PASS" else ("WARN" if verdict == "WARN" else "FAIL"), verdict, "PASS", kind="judgement", artifact=art,
                                fix_hint="" if verdict == "PASS" else "see the qc findings"))
        for c in data.get("checks") or []:
            if c.get("status") in ("WARN", "FAIL"):
                rep.items.append(QAItem("qc", str(c.get("check_id")), str(c["status"]), ", ".join(str(x) for x in c.get("finding_codes") or []) or c["status"], "PASS", kind="judgement", artifact=art))
        if verdict == "FAIL":
            rep.incidents.append(Incident(type="DELIVERY_SPEC_FAILURE", severity="HIGH", evidence=[art], possible_cause="qc-skill reports a failing check", recommended_action="review the qc findings; the artifact is not deliverable"))

    def measure(tool: str, args: Dict[str, Any], kind: Optional[str] = None, artifact: Optional[str] = None) -> ToolResult:
        """One measurement through the adapter boundary. A measurement Skill that shapes its own request (media-analysis:
        asset id / kind / declared parameters) gets the typed arguments through `measurement_args`; QA never builds argv."""
        shaped = None
        if kind and artifact and hasattr(adapter, "measurement_args"):
            path = args.get("input") or (args.get("inputs") or [None])[0]
            shaped = adapter.measurement_args(tool, kind, path, artifact, {}, f"qa-{artifact}", "use")
        r = adapter.measure(tool, shaped if shaped is not None else args)
        rep.measurements.append({"tool": tool, "args": shaped if shaped is not None else args, "ok": r.ok, "exit_code": r.exit_code, "seconds": r.seconds, "commands": r.commands})
        return r

    def facts(r: ToolResult) -> Dict[str, Any]:
        """The measured facts: an external Skill's observation data, or the engine's result data."""
        d = r.data if isinstance(r.data, dict) else {}
        o = d.get("observation")
        return dict(o.get("data") or {}) if isinstance(o, dict) and isinstance(o.get("data"), dict) else d
    th = ir_doc["qa"].get("thresholds") or {}
    stinger_cfg = (ir_doc.get("qa") or {}).get("stinger_check")   # ADR-112: opt-in, written only when asked
    loop_cfg = (ir_doc.get("qa") or {}).get("loop_seam_check")
    loop_memo: Dict[str, Any] = {}   # the bed is measured once, whatever the number of deliverables
    dur_tol = float(th.get("duration_tolerance_s", 0.5))
    lu_tol = float(th.get("loudness_tolerance_lu", 2.0))
    required = set(ir_doc["qa"]["required"])
    removed_by_filler = filler_removed_seconds(ir_doc, paths, results)
    for subject in delivery_subjects(ir_doc):   # each asset, or the concat programme (ADR-029) whose expectations derive from the IR chain
        asset_id, asset = subject["id"], {"technical": subject["technical"]}
        kept = subject["duration"]        # expected output duration: kept ranges → concat timeline → speed factor (from the IR, not measured)
        filler_unknown = [a for a in subject.get("filler_sources") or [] if removed_by_filler.get(a) is None]
        if subject.get("filler_sources") and not filler_unknown:
            # ADR-072: the plan's length is an upper bound where fillers were removed; the Skill reported what it removed (its own ranges)
            kept = round(kept - sum(float(removed_by_filler[a]) for a in subject["filler_sources"]), 3)
        plan_lufs = subject["target_lufs"]
        for t in ir_doc["delivery"]["targets"]:
            art = f"{asset_id}_delivery_{t['id']}"
            target_lufs = float((t.get("loudness") or {}).get("lufs", plan_lufs)) if t.get("loudness") else plan_lufs   # ADR-176: a loudness version is measured against its own target
            # a no-preset target has no alias path unless something upstream changed the subject; when the
            # user asked for the QC gate specifically, `execution/compiler.py`'s `qc_gate()` still measured
            # the subject's own (unchanged) media directly, so QA must look there too or a real, already-admitted
            # qc report would go unsurfaced. Outside of qc=true this stays exactly as narrow as before — no
            # extra probing of a deliverable nobody asked to verify.
            qc_key = art if art in paths else (asset_id if not t.get("preset") and qc_enabled else None)
            path = paths.get(art) or (paths.get(asset_id) if not t.get("preset") and qc_enabled else None)
            if not path:
                continue
            start_idx = len(rep.items)   # QC_ARCHITECTURE.md §5.1: every item below verifies this one subject artifact
            try:   # a missing / unreadable path is the probe's own FAIL item below to report, never a crash here
                subject_artifact_id = artifact_id(ir_doc["project"]["id"], ir_doc["plan"].get("id", ""), art, _sha256(path))
            except OSError:
                subject_artifact_id = ""
            pr = measure(tools["media_probe"], {"inputs": [path]}, kind="media_probe", artifact=art)
            if not pr.ok:
                rep.items.append(QAItem("video", "probe", "FAIL", pr.stderr_tail, "readable file", artifact=art, subject_artifact_id=subject_artifact_id))
                rep.incidents.append(Incident(type="CORRUPTED_FRAME", severity="HIGH", evidence=[art], possible_cause="output unreadable by the probe tool", recommended_action="re-run the export; inspect the tool log"))
                continue
            p = probe_facts(facts(pr))
            v, a = p.get("video") or {}, p.get("audio") or {}
            if "video" in required and subject.get("audio_only") and filler_unknown:
                got = p.get("duration") or 0.0
                rep.items.append(QAItem("video", "duration", "FAIL", round(got, 3), f"at most {kept:.3f}, less what audio-production reports it removed", kind="judgement", artifact=art,
                                        fix_hint=f"no filler-removal result reports what was removed from {', '.join(filler_unknown)}", threshold_source="plan"))
                rep.incidents.append(Incident(type="DURATION_MISMATCH", severity="MEDIUM", start=0.0, end=got, evidence=[art],
                                              possible_cause="the expected length after filler removal is unknown", recommended_action="re-run the filler removal step"))
                rep.items.append(QAItem("video", "audio_only", "PASS" if not v else "FAIL", v.get("codec") if v else "none", "no video stream (audio deliverable)", artifact=art))
            elif "video" in required and subject.get("audio_only"):
                got = p.get("duration") or 0.0   # an audio deliverable: duration is checked, the picture facts are not expected
                ok = abs(got - kept) <= dur_tol
                rep.items.append(QAItem("video", "duration", "PASS" if ok else "FAIL", round(got, 3), f"{kept:.3f} ± {dur_tol}", kind="judgement", artifact=art,
                                        fix_hint="" if ok else "the audio cut landed differently from the planned ranges", threshold_source="plan"))
                if not ok:
                    rep.incidents.append(Incident(type="DURATION_MISMATCH", severity="MEDIUM", start=min(got, kept), end=max(got, kept), evidence=[art],
                                                  possible_cause="output duration differs from the planned kept duration", recommended_action="review the cut decision"))
                rep.items.append(QAItem("video", "audio_only", "PASS" if not v else "FAIL", v.get("codec") if v else "none", "no video stream (audio deliverable)", artifact=art))
            elif "video" in required:
                got = p.get("duration") or 0.0
                ok = abs(got - kept) <= dur_tol
                rep.items.append(QAItem("video", "duration", "PASS" if ok else "FAIL", round(got, 3), f"{kept:.3f} ± {dur_tol}", kind="judgement", artifact=art,
                                        fix_hint="" if ok else "trim landed on a keyframe or the export trimmed to a platform maximum", threshold_source="plan"))
                if not ok:
                    rep.incidents.append(Incident(type="DURATION_MISMATCH", severity="MEDIUM", start=min(got, kept), end=max(got, kept), evidence=[art],
                                                  possible_cause="output duration differs from the planned kept duration (keyframe snap, platform maximum, or a lost segment)",
                                                  recommended_action="review the trim decision or use frame-accurate cuts"))
                rep.items.append(QAItem("video", "video_stream", "PASS" if v else "FAIL", v.get("codec"), "present", artifact=art))
                if any(op.get("type") == "captions.mux" and op.get("asset") == asset_id for op in (ir_doc.get("captions") or {}).get("operations") or []):
                    # ADR-063: the soft subtitle track the plan muxed in must still be in the deliverable (a later step or a preset can drop it)
                    subs = int(p.get("subtitle_streams") or 0)
                    rep.items.append(QAItem("video", "subtitle_track", "PASS" if subs else "FAIL", subs, ">= 1 soft subtitle stream (subtitle.mode=mux)", artifact=art,
                                            fix_hint="" if subs else "the muxed subtitle track was dropped after the mux (export preset or a later step); deliver without a preset or mux after it",
                                            threshold_source="plan"))
                    if not subs:
                        rep.incidents.append(Incident(type="MISSING_SUBTITLE_TRACK", severity="HIGH", evidence=[art], possible_cause="the soft subtitle stream was not carried into the deliverable",
                                                      recommended_action="check the export preset's stream mapping"))
                sv = (asset.get("technical") or {}).get("video") or {}
                if v and sv:
                    tone_mapped = any(op.get("asset") == asset_id and op.get("type") == "color.hdr_to_sdr" for op in (ir_doc.get("color") or {}).get("operations") or [])
                    if sv.get("hdr") and not v.get("hdr") and not t.get("preset") and not tone_mapped:
                        rep.items.append(QAItem("video", "hdr_preserved", "WARN", v.get("hdr_format"), sv.get("hdr_format"), artifact=art, fix_hint="colour flattened; decide HDR vs SDR explicitly"))
                    elif sv.get("hdr") and tone_mapped:
                        rep.items.append(QAItem("video", "sdr", "PASS" if not v.get("hdr") else "FAIL", v.get("hdr_format") or "SDR", "SDR (colour decision)", kind="judgement", artifact=art))
                    if v.get("variable_frame_rate_suspected"):
                        rep.items.append(QAItem("video", "cfr", "WARN", "VFR suspected", "constant frame rate", artifact=art))
                    fps_src, fps_out = sv.get("fps") or 0, v.get("fps") or 0
                    if fps_src and fps_out and fps_out < fps_src - 0.5:
                        rep.items.append(QAItem("video", "fps", "WARN", fps_out, f"{fps_src} (source)", kind="judgement", artifact=art, fix_hint="preset reduced the frame rate"))
            if "audio" in required and (asset.get("technical") or {}).get("audio"):
                rep.items.append(QAItem("audio", "audio_stream", "PASS" if a else "FAIL", a.get("codec"), "present", artifact=art))
                if not a:
                    rep.incidents.append(Incident(type="MISSING_CHANNEL", severity="HIGH", evidence=[art], possible_cause="audio stream lost in processing", recommended_action="check the export preset and the source audio track"))
                if a:
                    sa = (asset.get("technical") or {}).get("audio") or {}
                    if sa.get("channels") and a.get("channels") and a["channels"] < min(2, sa["channels"]):
                        rep.items.append(QAItem("audio", "channels", "WARN", a["channels"], sa["channels"], artifact=art))
                    m = measure(tools["loudness_analysis"], {"input": path, "measure_only": True}, kind="loudness", artifact=art)
                    lf = loudness_facts(facts(m)) if m.ok else {}
                    if m.ok and not lf["silent"]:
                        lufs, tp = lf["lufs"], lf["true_peak"]
                        if target_lufs is not None and lufs is not None:
                            ok = abs(lufs - target_lufs) <= lu_tol
                            rep.items.append(QAItem("audio", "loudness", "PASS" if ok else "FAIL", lufs, f"{target_lufs:g} ± {lu_tol}", kind="judgement", artifact=art, threshold_source="plan"))
                            if not ok:
                                rep.incidents.append(Incident(type="LOUDNESS_FAILURE", severity="MEDIUM", evidence=[art], possible_cause="export re-encoded audio after normalisation or the platform trimmed the file",
                                                              recommended_action="normalise after export or check the preset's audio chain"))
                        elif lufs is None:   # a measurement without a figure is not a pass (ADR-048)
                            rep.items.append(QAItem("audio", "loudness", "WARN", None, "an integrated loudness figure", artifact=art, fix_hint="the loudness result carried no figure; re-measure"))
                        else:
                            rep.items.append(QAItem("audio", "loudness", "PASS", lufs, "measured only", artifact=art))
                        if tp is not None and tp > 0:
                            rep.items.append(QAItem("audio", "true_peak", "FAIL", tp, "<= 0 dBTP", artifact=art))
                            rep.incidents.append(Incident(type="CLIPPING", severity="HIGH", evidence=[art], possible_cause="true peak above 0 dBTP", recommended_action="apply loudness normalisation with a true-peak ceiling"))
                    elif m.ok:
                        rep.items.append(QAItem("audio", "silence", "WARN", "silent", "programme audio", artifact=art))
                        rep.incidents.append(Incident(type="UNEXPECTED_SILENCE", severity="HIGH", start=0.0, end=p.get("duration"), evidence=[art], possible_cause="output audio is silent", recommended_action="verify the source track and the audio mapping"))
            if "delivery" in required and (t.get("preset") or t.get("loudness")):
                rep.items.extend(export_verification_items(export_by_artifact.get(art), art, rep.incidents))
                cr = check_by_artifact.get(art)
                if cr is None or not cr.data.get("checks"):
                    cr = measure(tools["delivery_check"], {"input": path, "platform": t.get("platform", "custom"), **({"lufs": t["loudness"]["lufs"], "tp": t["loudness"]["tp"]} if t.get("loudness") else {})})
                if cr and cr.data.get("checks"):
                    for row in cr.data["checks"]:
                        rep.items.append(QAItem("delivery", row["check"], row["status"], row["value"], row["expected"], kind=row.get("kind", "format"), fix_hint=row.get("fix", ""), artifact=art))
                        if row["status"] == "FAIL":
                            rep.incidents.append(Incident(type=_incident_type(row["check"]), severity="MEDIUM" if row.get("kind") == "judgement" else "LOW", evidence=[art],
                                                          possible_cause=f"{row['check']}={row['value']} vs {row['expected']}", recommended_action=row.get("fix", "")))
                else:
                    rep.items.append(QAItem("delivery", "check", "WARN", "no result", "check.py output", artifact=art))
            qc_items(art, path, "audio" if subject.get("audio_only") else "delivery", qc_key=qc_key)
            if stinger_cfg is not None and qc_checks.stinger_concat(ir_doc, asset_id) is not None:   # ADR-112: the stinger join, on the delivered file
                rep.items.extend(stinger_items(ir_doc, subject, art, path, paths, results, stinger_cfg, tools, measure))
            if t.get("key") and t.get("preset"):   # ADR-162: a key-fill pair: the key against the fill's alpha / the fill black outside the key, every frame
                rep.items.extend(key_fill_items(art, path, paths.get(f"{art}_key"), tools, measure))
            if t.get("preset") and (t.get("loop_seam") or t.get("stinger")):   # ADR-184: the delivered graphic as a loop / a stinger, qc-skill's material checks
                rep.items.extend(material_items(art, path, t, tools, measure))
            if loop_cfg is not None and qc_checks.bed_mix_subject(ir_doc) == asset_id:   # ADR-112: the seams of the bed this deliverable carries
                rep.items.extend(loop_seam_items(art, paths, results, loop_cfg, tools, measure, loop_memo))
            for i in rep.items[start_idx:]:
                i.subject_artifact_id = subject_artifact_id
            if sheet_dir and v:
                sheet = f"{sheet_dir}/{art}_sheet.png"
                if not tools.get("visual_inspection"):
                    continue
                lk = measure(tools["visual_inspection"], {"input": path, "tiles": "4x2", "width": 1280, "output": sheet})
                if lk.ok:
                    rep.sheets.append(sheet)
                    rep.items.append(QAItem("visual", "contact_sheet", "PASS", sheet, "generated for human review", artifact=art))
        # finishing outputs of the subject (ADR-031): the subtitle sidecar (cue count as planned, well-formed) and the thumbnail (a non-empty image of the planned format)
        for o in (ir_doc.get("plan") or {}).get("outputs") or []:
            if (o.get("expected") or {}).get("source") != asset_id or o.get("role") not in ("CAPTIONS", "THUMBNAIL", "THUMBNAIL_LAYERS", "NLE_LAYERS", "TIMELINE"):
                continue
            art = o["logical"]
            path = paths.get(art)
            if not path or not os.path.isfile(path):
                rep.items.append(QAItem("delivery", "exists", "FAIL", "missing", o["role"].lower() + " file", artifact=art))
                continue
            size = os.path.getsize(path)
            if o["role"] == "CAPTIONS":
                text = _read_text(path)
                n = _cue_count(text, o.get("format") or "")
                want = int((o.get("expected") or {}).get("cues") or 0)
                rep.items.append(QAItem("delivery", "cues", "PASS" if n == want else "FAIL", n, want, kind="judgement", artifact=art, fix_hint="" if n == want else "the sidecar does not carry the planned cues"))
                rep.items.append(QAItem("delivery", "format", "PASS" if _looks_like(text, o.get("format") or "") else "FAIL", o.get("format"), "well-formed " + str(o.get("format")), artifact=art))
                qc_items(art, path, "subtitle")
            elif o["role"] == "TIMELINE":   # ADR-052: the timeline document the agent itself reads back (the clip count of an OTIO file)
                rep.items.extend(_timeline_items(art, path, o))
            elif o["role"] == "NLE_LAYERS" and o.get("format") == GRAPHICS_LAYERS_SCHEMA:   # ADR-183: motion-graphics-skill's element layers, read back from disk
                comp_path = paths.get(str((o.get("expected") or {}).get("composite") or ""))
                rep.items.extend(_graphics_layers_items(art, path, comp_path, (o.get("expected") or {}).get("elements")))
                rep.items.extend(_graphics_layers_frames(art, path, comp_path, tools, measure))
            elif o["role"] == "NLE_LAYERS":   # ADR-175: the alpha layer files of the manifest, read back from disk
                rep.items.extend(_nle_layers_items(art, path, paths.get(str((o.get("expected") or {}).get("composite") or "")), results))
            elif o["role"] == "THUMBNAIL_LAYERS":   # ADR-104: every layer the manifest names is on disk with its sha256
                rep.items.extend(_layers_items(art, path))
            else:
                ok = size > 0 and _image_magic(path, o.get("format") or "")
                rep.items.append(QAItem("delivery", "image", "PASS" if ok else "FAIL", f"{size} bytes", f"non-empty {o.get('format')}", artifact=art))
                rep.items.extend(_variant_items(art, path, results))   # ADR-104: a variant below the phone-size check is reported, never dropped
    for args, r in (qc_packages or []) if qc_enabled else []:
        package_items(rep, args, r, paths)
    for doc in (ir_doc.get("qa") or {}).get("documents") or []:
        rep.items.extend(document_items(doc, (documents or {}).get(doc["id"]), rep))
    return rep


def _nle_layers_items(art: str, path: str, composite: Optional[str], results: List[ToolResult]) -> List[QAItem]:
    """ADR-175: the layers manifest (the Remotion Skill's layers@1) read back by the agent: it is that schema, every layer file it names is on disk, and all layers
    state the frame count and frame rate of the manifest (the adapter admitted the files: ProRes 4444 with an alpha plane inside `<render>.layers/`). The frame count
    of the composite is the manifest's `frames` as the Skill verified it against its timeline; this agent does not decode the layers (no pixel check of them)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [QAItem("delivery", "nle_layers", "FAIL", "unreadable", f"a {LAYERS_SCHEMA} manifest", artifact=art)]
    rows = [x for x in doc.get("layers") or [] if isinstance(x, dict)]
    skipped = [x for x in rows if x.get("file") is None and isinstance(x.get("skipped"), str) and x["skipped"] and not x.get("times")]   # ADR-183: a group with nothing on screen
    rows = [x for x in rows if not any(x is y for y in skipped)]
    missing = [os.path.basename(str(x.get("file"))) for x in rows if not x.get("file") or not os.path.isfile(str(x["file"]))]
    odd = [str(x.get("group")) for x in rows if x.get("frames") != doc.get("frames")]
    ok = doc.get("schema") == LAYERS_SCHEMA and bool(rows) and not missing and not odd
    items = [QAItem("delivery", "nle_layers", "PASS" if ok else "FAIL", f"{len(rows)} layer(s) of {doc.get('frames')} frames at {doc.get('fps')} fps" + (f", missing {missing}" if missing else "") + (f", frames differ in {odd}" if odd else "")
                    + (f" ({len(skipped)} group(s) with nothing on screen: {', '.join(str(x.get('group')) for x in skipped)})" if skipped else ""),
                    "every layer file on disk, all with the manifest's frame count", artifact=art, fix_hint="" if ok else "render the layers again")]
    comp = next((as_comp for r in results or [] if r.ok and isinstance(r.data, dict) and (as_comp := (r.data.get("layers") or {}).get("composite"))), None)
    if comp and composite:
        same = os.path.realpath(str(comp)) == os.path.realpath(composite)
        items.append(QAItem("delivery", "nle_layers_composite", "PASS" if same else "FAIL", os.path.basename(str(comp)), os.path.basename(composite), artifact=art,
                            fix_hint="" if same else "the manifest names another composite than the planned render"))
    return items


def _graphics_layers_items(art: str, path: str, composite: Optional[str], elements: Optional[List[str]]) -> List[QAItem]:
    """ADR-183: motion-graphics-skill's layer export manifest (motion-graphics/layers@1) read back by the agent: one layer per planned element, every file beside the
    manifest with the sha256 it states, each verified by the Skill (the media engine read its alpha back) and as long as the programme; the programme it names is the
    planned render, by its sha256. The adapter admitted the same files when the step ran; this agent does not decode the layers (no pixel check of them)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [QAItem("delivery", "nle_layers", "FAIL", "unreadable", f"a {GRAPHICS_LAYERS_SCHEMA} manifest", artifact=art)]
    rows = [x for x in doc.get("layers") or [] if isinstance(x, dict)]
    folder = os.path.dirname(path)
    prog = doc.get("programme") if isinstance(doc.get("programme"), dict) else {}
    bad: List[str] = []
    for x in rows:
        f = os.path.join(folder, os.path.basename(str(x.get("file") or "")))
        if not x.get("file") or not os.path.isfile(f) or _sha256(f) != str(x.get("sha256") or "").split(":")[-1]:
            bad.append(f"{x.get('id')}: missing or changed")
        elif x.get("verified") is not True:
            bad.append(f"{x.get('id')}: alpha not verified")
        elif (short := _graphics_layer_length(x, prog)):
            bad.append(f"{x.get('id')}: {short}")
    ids = sorted(str(x.get("id")) for x in rows)
    want = sorted(elements) if elements else ids
    ok = doc.get("schema") == GRAPHICS_LAYERS_SCHEMA and bool(rows) and not bad and ids == want
    items = [QAItem("delivery", "nle_layers", "PASS" if ok else "FAIL", f"{len(rows)} element layer(s) ({doc.get('alpha_codec')}, alpha {doc.get('alpha_mode')})" + (f", {bad}" if bad else "")
                    + ("" if ids == want else f", layers {ids} for elements {want}"), "one verified layer per element, every file on disk with its sha256, as long as the programme",
                    artifact=art, fix_hint="" if ok else "render the graphics again")]
    if composite and os.path.isfile(composite):
        same = str(prog.get("sha256") or "").split(":")[-1] == _sha256(composite)
        items.append(QAItem("delivery", "nle_layers_composite", "PASS" if same else "FAIL", str(prog.get("file")), os.path.basename(composite), artifact=art,
                            fix_hint="" if same else "the manifest names another programme than the planned render"))
    return items


def _graphics_layer_length(layer: Dict[str, Any], prog: Dict[str, Any]) -> str:
    """ADR-185: one element layer's length against the programme's picture, or "" when it matches. motion-graphics-skill 1.1.0 (its ADR-36) gives a layer the
    programme's *video stream* length, and states it: `programme.frames` / `video_duration` and each layer's `frames`. `programme.duration` is the whole file's
    length, which an audio stream longer than the picture makes longer, so a layer is compared with the picture when the manifest states it: the frame counts
    when both are stated, else the layer's length with `video_duration`; an older manifest (no such field) is compared with `duration` as before."""
    num = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None   # noqa: E731
    count = lambda v: int(v) if isinstance(v, int) and not isinstance(v, bool) else None   # noqa: E731
    if count(layer.get("frames")) is not None and count(prog.get("frames")) is not None:
        return "" if layer["frames"] == prog["frames"] else f"{layer['frames']} frames, the programme's picture {prog['frames']} frames"
    got = num(layer.get("duration"))
    video = num(prog.get("video_duration"))
    if got is not None and video is not None:
        return "" if abs(got - video) <= 0.05 else f"{layer['duration']} s, the programme's picture {prog['video_duration']} s"
    whole = num(prog.get("duration"))
    if got is not None and whole is not None and abs(got - whole) > 0.05:
        return f"{layer['duration']} s, the programme {prog['duration']} s"
    return ""


def _graphics_layers_frames(art: str, path: str, composite: Optional[str], tools: Dict[str, str], measure: Any) -> List[QAItem]:
    """ADR-183: each element layer probed by the media engine against the composite it rebuilds: the same frame rate and the same frame count, so a layer laid on
    the clean picture in an editor lines up frame for frame (measured: motion-graphics-skill 1.0.0 draws a 30000/1001 programme's layers at 2997/100, one frame
    longer over 4 s; that is a FAIL here, never a pass on the manifest's word)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not composite or not os.path.isfile(composite) or not tools.get("media_probe"):
        return [QAItem("delivery", "nle_layers_frames", "WARN", "not checked: no composite or no probe tool", "every layer at the composite's frame rate and frame count", artifact=art)]

    def grid(p: str) -> Optional[Tuple[str, Any]]:
        r = measure(tools["media_probe"], {"inputs": [p]}, kind="media_probe", artifact=art)
        d = r.data if isinstance(r.data, dict) else {}
        o = d.get("observation")
        v = (probe_facts(dict(o.get("data") or {}) if isinstance(o, dict) and isinstance(o.get("data"), dict) else d).get("video") or {}) if r.ok else {}
        return (str(v.get("r_frame_rate") or v.get("fps")), v.get("nb_frames")) if v else None
    want = grid(composite)
    folder = os.path.dirname(path)
    got = {str(x.get("id")): grid(os.path.join(folder, os.path.basename(str(x.get("file") or "")))) for x in doc.get("layers") or [] if isinstance(x, dict)}
    odd = {k: v for k, v in got.items() if v is None or want is None or v[0] != want[0] or (v[1] is not None and want[1] is not None and int(v[1]) != int(want[1]))}
    shown = lambda g: "unreadable" if g is None else f"{g[0]} fps, {g[1] if g[1] is not None else '?'} frames"   # noqa: E731
    return [QAItem("delivery", "nle_layers_frames", "FAIL" if odd else "PASS", "; ".join(f"{k}: {shown(v)}" for k, v in sorted(odd.items())) if odd else f"{len(got)} layer(s) at {shown(want)}",
                   f"every layer at the composite's {shown(want)}", artifact=art, fix_hint="" if not odd else "the layers do not line up frame for frame with the composite: "
                   "re-time them in the editor or render the graphics at a whole-number frame rate")]


def _layers_items(art: str, path: str) -> List[QAItem]:
    """ADR-104: the layers manifest (thumbnail-skill/layers@1) read back by the agent: every layer file it names lies beside it with the sha256 it
    states (thumbnail-skill itself verified that the layers rebuild the thumbnail pixel for pixel; the adapter admitted that verdict)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [QAItem("delivery", "layers", "FAIL", "unreadable", "a thumbnail-skill/layers@1 manifest", artifact=art)]
    files = [x for x in doc.get("layers") or [] if isinstance(x, dict) and x.get("file")]
    bad = [x["file"] for x in files if not os.path.isfile(os.path.join(os.path.dirname(path), str(x["file"])))
           or _sha256(os.path.join(os.path.dirname(path), str(x["file"]))) != str(x.get("sha256") or "").split(":")[-1]]
    ok = doc.get("schema") == "thumbnail-skill/layers@1" and bool(files) and not bad and (doc.get("verified") or {}).get("pixel_equal") is True
    return [QAItem("delivery", "layers", "PASS" if ok else "FAIL", f"{len(files)} layer(s)" + (f", {len(bad)} changed or missing" if bad else ""),
                   "every layer on disk with its sha256, rebuilt pixel for pixel", artifact=art, fix_hint="" if ok else "render the thumbnail layers again")]


def _variant_items(art: str, path: str, results: List[ToolResult]) -> List[QAItem]:
    """ADR-104: the phone-size verdict thumbnail-skill gave this file when it is one of render_variants' variants (text height at phone width,
    contrast through qc-skill): fail → WARN with the findings, unknown (contrast not measured) → WARN, pass → PASS. Nothing for other thumbnails."""
    for r in results or []:
        for v in ((r.data or {}).get("variants") or []) if r.ok and isinstance(r.data, dict) else []:
            if os.path.realpath(str(v.get("output") or "")) != os.path.realpath(path):
                continue
            ss = v.get("small_size") or {}
            status = ss.get("status")
            finds = sorted({f.get("code") for t in ss.get("texts") or [] for f in t.get("findings") or [] if f.get("code")})
            return [QAItem("delivery", "phone_size", "PASS" if status == "pass" else "WARN", f"variant {v.get('variant')} ({v.get('description')}): {status}"
                           + (f" ({', '.join(finds)})" if finds else ""), f"text >= {ss.get('min_text_height_px')} px at {ss.get('phone_width')} px wide, contrast >= {ss.get('min_contrast_ratio')}",
                           kind="judgement", artifact=art, fix_hint="" if status == "pass" else "a variant below the phone-size check: compare before using it")]
    return []


def document_items(doc: Dict[str, Any], r: Optional[ToolResult], rep: "QAReport") -> List[QAItem]:
    """ADR-095: artifacts-skill's verdict on a document that goes out with the video, as QA items (layer document). Admission first: the
    report is about the file the plan recorded (the sha256 the adapter took before the run equals the plan's and QA's own of the file now).
    Then the verdict (pass / warn → PASS / WARN, fail → FAIL, unknown → WARN: never rounded up to a pass) and every check that did not pass,
    by the Skill's own id; a leftover placeholder (`leftover_placeholder_text`) is a FAIL with the markers found."""
    art = f"document:{doc.get('name')}"
    if r is None:
        return [QAItem("document", "verdict", "FAIL", "no report", "an admitted artifacts-skill report", kind="judgement", artifact=art,
                       fix_hint="the document verification was planned but no report exists")]
    data = r.data if isinstance(r.data, dict) else {}
    if not r.ok:
        err = data.get("error") or {}
        return [QAItem("document", "verdict", "FAIL", f"{err.get('code')}: {err.get('message')}", "an admitted artifacts-skill report", kind="judgement", artifact=art,
                       fix_hint="artifacts-skill could not verify the document")]
    now = _sha256(doc["path"]) if os.path.isfile(str(doc.get("path") or "")) else None
    if data.get("sha256") != doc.get("sha256") or now != doc.get("sha256"):
        return [QAItem("document", "verdict", "FAIL", f"sha256 {str(data.get('sha256'))[:12]} (now {str(now)[:12]})", f"the planned document sha256 {str(doc.get('sha256'))[:12]}",
                       kind="judgement", artifact=art, fix_hint="the document changed since the plan: plan again to verify the new file")]
    status = str(data.get("status"))
    mapped = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}.get(status, "WARN")
    items = [QAItem("document", "verdict", mapped, status, "pass", kind="judgement", artifact=art, fix_hint="" if mapped == "PASS" else "see the document checks")]
    for c in data.get("checks") or []:
        st = {"fail": "FAIL", "warn": "WARN", "unknown": "WARN"}.get(str(c.get("status")))
        if st is None:
            continue
        observed = data.get("placeholders") if c.get("id") == "leftover_placeholder_text" and data.get("placeholders") else (c.get("message") or c.get("status"))
        items.append(QAItem("document", str(c.get("id")), st, observed, "pass", kind="judgement", artifact=art,
                            fix_hint="remove the leftover placeholder text from the document" if c.get("id") == "leftover_placeholder_text" else str(c.get("message") or "")[:300]))
    if mapped == "FAIL":
        rep.incidents.append(Incident(type="DELIVERY_SPEC_FAILURE", severity="HIGH", evidence=[art], possible_cause="artifacts-skill reports a failing check on the document",
                                      recommended_action="fix the document (e.g. remove leftover placeholder text) and render again"))
    return items


# ---- ADR-112: opt-in qc-skill checks of what the agent joined (agent/qc_checks.py) ------------------------------------------------------
QC_CHECK_STATUS = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL", "UNKNOWN": "WARN"}   # UNKNOWN is never rounded up to a pass: a person looks


def _qc_check_run(tools: Dict[str, str], measure: Any, args: Dict[str, Any], expected_sha256: str, kind: str, companion: Optional[Tuple[str, str]] = None
                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """One qc-skill check through the QA measurement boundary → (admitted report data, "") or (None, why it did not run / was not admitted)."""
    tool = tools.get("qc_check")
    if not tool:
        return None, "qc-skill is not installed or not usable here (no tool for qc_check)"
    r = measure(tool, args)
    data = r.data if isinstance(r.data, dict) else {}
    if not r.ok:
        err = data.get("error") or {}
        return None, f"{err.get('code')}: {str(err.get('message') or '')[:300]}"
    problems = admit(data, expected_sha256, kind)
    if companion is not None and ((data.get("companions") or {}).get(companion[0]) != companion[1]):
        problems.append(f"the report does not carry the sha256 of the {companion[0]} file")
    if problems:
        return None, "; ".join(problems)
    return data, ""


def _qc_check_items(data: Dict[str, Any], art: str, check_ids: Tuple[str, ...], findings: Tuple[str, ...], expected: str, what: str) -> List[QAItem]:
    """The named checks of an admitted report as QA items (layer qc): PASS / WARN / FAIL as reported, UNKNOWN as WARN with the Skill's reason,
    each with the finding codes and messages it produced. A check the report did not run (its limit was not set) gives no item."""
    by_code = {str(f.get("code")): f for f in data.get("findings") or [] if isinstance(f, dict) and f.get("code") in findings}
    out: List[QAItem] = []
    for c in data.get("checks") or []:
        cid = str(c.get("check_id"))
        if cid not in check_ids:
            continue
        st = str(c.get("status"))
        codes = [str(x) for x in c.get("finding_codes") or []]
        if st == "UNKNOWN":
            observed = f"UNKNOWN: {c.get('reason') or 'not measured (no reason given)'}"
        elif codes:
            observed = "; ".join(f"{x}: {str((by_code.get(x) or {}).get('message') or '')[:300]}".rstrip(": ") for x in codes)
        else:
            observed = st
        out.append(QAItem("qc", cid, QC_CHECK_STATUS.get(st, "WARN"), observed, expected, kind="judgement", artifact=art,
                          fix_hint="" if st == "PASS" else f"see qc report {data.get('report_id')} ({what}); nothing was changed: review the join, re-render if it is wrong"))
    return out


def stinger_items(doc: Dict[str, Any], subject: Dict[str, Any], art: str, path: str, paths: Dict[str, str], results: List[ToolResult], cfg: Dict[str, Any],
                  tools: Dict[str, str], measure: Any) -> List[QAItem]:
    """ADR-112: qc-skill's stinger checks on one delivered file of the stinger programme. The cut times are video-editing's own (the concat's
    result), mapped onto the delivered timeline; without them the cut-frame check is not sent (and says so when the user set its limit)."""
    concat = qc_checks.stinger_concat(doc, subject["id"]) or {}
    out_path = paths.get(str(concat.get("output") or subject["id"]))
    res = next((r for r in results or [] if r.ok and r.output and out_path and os.path.realpath(str(r.output)) == os.path.realpath(out_path)
                and isinstance(r.data, dict) and ((r.data.get("reported") or {}).get("stinger"))), None)
    cuts = qc_checks.joins_cut_at(res.data) if res is not None else None
    items: List[QAItem] = []
    if cuts is not None:
        tl = timeline_of(doc, subject)
        cuts = qc_checks.delivered_times(cuts, float(tl.get("speed") or 1.0), float(tl.get("lead") or 0.0))
    elif cfg.get("max_cut_frame_difference") is not None:
        items.append(QAItem("qc", "video.stinger_cut_frame_matches", "WARN", "not checked: the CONCAT result reported no stinger joins (cut_at)",
                            f"each delivered cut frame within {cfg['max_cut_frame_difference']:g} of the stinger's frame at its cut point", kind="judgement", artifact=art,
                            fix_hint="re-render without resuming the CONCAT step to get video-editing's join times"))
    try:
        stinger_sha = _sha256(str(concat.get("stinger")))
    except OSError as e:
        return items + [QAItem("qc", "stinger", "WARN", f"not checked: the stinger file cannot be read ({e.strerror or e})", "a qc-skill stinger report", kind="judgement",
                               artifact=art, fix_hint="the stinger named by edit.concat.stinger must still exist inside the allowed input roots")]
    data, why = _qc_check_run(tools, measure, {"input": path, "kind": "video", "rules": qc_checks.stinger_rules(concat, cuts, cfg)}, _sha256(path), "video",
                              companion=("stinger", stinger_sha))
    if data is None:
        hint = ("the stinger file must be inside the allowed input roots (the plan adds its folder; re-plan if it moved)" if why.startswith("PATH_NOT_ALLOWED") or "outside" in why
                else "install / fix qc-skill (VIDEO_AGENT_QC_DIR) and re-run QA by rendering again" if "not installed" in why else "see the qc-skill error")
        return items + [QAItem("qc", "stinger", "WARN", f"not checked: {why}", "a qc-skill stinger report", kind="judgement", artifact=art, fix_hint=hint)]
    return items + _qc_check_items(data, art, qc_checks.STINGER_CHECKS, qc_checks.STINGER_FINDINGS,
                                   "the stinger covers the picture at its cut point (alpha >= 253/255 in every pixel), inside its stated cover"
                                   + (", and each delivered cut shows its frame" if cuts and cfg.get("max_cut_frame_difference") is not None else ""), "stinger cut point")


KEY_FILL_CHECKS = ("video.key_fill_match",)
KEY_FILL_FINDINGS = ("VIDEO_KEY_FILL_MISMATCH",)


def key_fill_items(art: str, path: str, key_path: Optional[str], tools: Dict[str, str], measure: Any) -> List[QAItem]:
    """ADR-162: qc-skill's `video.key_fill_match` on a key-fill pair (the fill is the input, the key its rule's key_file): size, rate, frame count, start time and
    timecode first, then every frame. A pair qc-skill cannot be asked about is a WARN that says why, never a silent pass."""
    exp = "the key file has the fill's size, rate, frame count and start, and every frame's key matches the fill"
    if not key_path or not os.path.isfile(key_path):
        return [QAItem("qc", "video.key_fill_match", "FAIL", "the key file is missing", exp, kind="judgement", artifact=art, fix_hint="the key-fill export wrote no key file; render again")]
    try:
        key_sha = _sha256(key_path)
    except OSError as e:
        return [QAItem("qc", "video.key_fill_match", "WARN", f"not checked: the key file cannot be read ({e.strerror or e})", exp, kind="judgement", artifact=art)]
    data, why = _qc_check_run(tools, measure, {"input": path, "kind": "video", "rules": {"video": {"key_fill": {"key_file": key_path}}}}, _sha256(path), "video", companion=("key", key_sha))
    if data is None:
        hint = "install / fix qc-skill (VIDEO_AGENT_QC_DIR) and render again to run the check" if "not installed" in why else "see the qc-skill error"
        return [QAItem("qc", "video.key_fill_match", "WARN", f"not checked: {why}", exp, kind="judgement", artifact=art, fix_hint=hint)]
    return _qc_check_items(data, art, KEY_FILL_CHECKS, KEY_FILL_FINDINGS, exp, "key / fill pair")


def material_items(art: str, path: str, t: Dict[str, Any], tools: Dict[str, str], measure: Any) -> List[QAItem]:
    """ADR-184: qc-skill's material checks on one delivered graphic of a delivery preset, in one request: `rules.video.loop_seam` (the whole file is the loop, its last
    frame against its first, judged by the ratio the user set) and `rules.video.stinger` without a file (the input is the stinger: its alpha at the stated cut point,
    and the cut point inside the stated cover). A file qc-skill cannot be asked about is a WARN that says why, never a silent pass."""
    from ..agent import delivery_presets as dp
    rules: Dict[str, Any] = {}
    checks: Tuple[str, ...] = ()
    findings: Tuple[str, ...] = ()
    words: List[str] = []
    if t.get("loop_seam"):
        rules["loop_seam"] = {"max_seam_ratio": float(t["loop_seam"]["max_seam_ratio"])}
        checks, findings = checks + dp.LOOP_SEAM_CHECKS, findings + dp.LOOP_SEAM_FINDINGS
        words.append(f"the loop's last frame runs into its first within {float(t['loop_seam']['max_seam_ratio']):g} x the step inside the loop")
    if t.get("stinger"):
        rules["stinger"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in t["stinger"].items()}
        checks, findings = checks + dp.STINGER_CHECKS, findings + dp.STINGER_FINDINGS
        words.append(f"the stinger covers the picture at its cut point {float(t['stinger']['cut_point']):g} s" + (" inside its stated cover" if t["stinger"].get("cover") else ""))
    exp = "; ".join(words)
    data, why = _qc_check_run(tools, measure, {"input": path, "kind": "video", "rules": {"video": rules}}, _sha256(path), "video")
    if data is None:
        hint = "install / fix qc-skill (VIDEO_AGENT_QC_DIR) and render again to run the check" if "not installed" in why else "see the qc-skill error"
        return [QAItem("qc", c, "WARN", f"not checked: {why}", exp, kind="judgement", artifact=art, fix_hint=hint) for c in checks if c in (t.get("qc") or checks)]
    return _qc_check_items(data, art, checks, findings, exp, "delivered graphic")


def loop_seam_items(art: str, paths: Dict[str, str], results: List[ToolResult], cfg: Dict[str, Any], tools: Dict[str, str], measure: Any,
                    memo: Dict[str, Any]) -> List[QAItem]:
    """ADR-112: qc-skill's loop-seam checks on the bed library-pick looped (measured once), as items on a deliverable that carries it."""
    if "result" not in memo:
        bed = paths.get(BGM_OUTPUT)
        res = next((r for r in results or [] if r.ok and r.output and bed and os.path.realpath(str(r.output)) == os.path.realpath(bed)
                    and isinstance(r.data, dict) and r.data.get("op") == "library-pick"), None)
        fit = ((res.data or {}).get("fit") or {}) if res is not None else {}
        try:
            seams = qc_checks.loop_seams(fit, ((res.data.get("outputs") or [{}])[0] or {}).get("duration")) if res is not None else None
            bed_sha = _sha256(bed) if seams else ""
        except (ValueError, OSError) as e:   # a loop whose seams are unknown, or a bed that cannot be read: not checked, and said so
            seams, why_not = None, str(getattr(e, "strerror", None) or e)
        else:
            why_not = ""
        if res is None:
            memo["result"] = ("WARN", "not checked: no library-pick result for the bed (the step was reused or did not run)", None)
        elif why_not:
            memo["result"] = ("WARN", f"not checked: {why_not}", None)
        elif seams is None:
            memo["result"] = ("SKIP", f"no seam: library-pick did not loop the bed (fit {fit.get('mode')!r})", None)
        elif not seams:
            memo["result"] = ("SKIP", "no seam: the looped bed is shorter than one loop period", None)
        else:
            data, why = _qc_check_run(tools, measure, {"input": bed, "kind": "audio", "rules": qc_checks.loop_rules(seams, cfg)}, bed_sha, "audio")
            memo["result"] = ("WARN", f"not checked: {why}", None) if data is None else (None, "", (data, seams))
    status, observed, payload = memo["result"]
    if payload is None:
        return [QAItem("qc", "loop_seam", status, observed, "the looped music bed's seams within the limits set", kind="judgement", artifact=art,
                       fix_hint="" if status == "SKIP" else "install / fix qc-skill (VIDEO_AGENT_QC_DIR) and render again")]
    data, seams = payload
    limits = ", ".join(f"{k} {cfg[k]:g}" for k in ("max_click_ratio", "max_level_diff_db", "max_band_diff_db") if cfg.get(k) is not None)
    return _qc_check_items(data, art, qc_checks.LOOP_CHECKS, qc_checks.LOOP_FINDINGS,
                           f"the music bed's {len(seams)} seam(s) at multiples of its loop period within {limits}", "music bed loop seams")


def package_items(rep: "QAReport", args: Dict[str, Any], r: Optional[ToolResult], paths: Dict[str, str]) -> None:
    """ADR-065: the verdict of one deliverable set as a `delivery_package` item (layer qc) on each member, then each failing / warning check
    on the member it names (a cross-artifact check on every member). Admission first: a report that does not describe these very files
    (QA's own sha256 of each) is FAIL for the whole set."""
    members = [(str(m["artifact_id"]), paths.get(str(m["input"]), str(m["input"]))) for m in args.get("artifacts") or []]
    names = [aid for aid, _p in members]
    if r is None or not r.ok:
        err = ((r.data or {}).get("error") or {}) if r is not None and isinstance(r.data, dict) else {}
        for aid in names:
            rep.items.append(QAItem("qc", PACKAGE_KIND, "FAIL", f"{err.get('code')}: {err.get('message')}" if err else "no report", "an admitted qc package report",
                                    kind="judgement", artifact=aid, fix_hint="the QC gate planned a package check but has no report for it"))
        return
    data = r.data if isinstance(r.data, dict) else {}
    problems = admit_package(data, {aid: (_sha256(p) if p and os.path.isfile(p) else None) for aid, p in members})
    if problems:
        for aid in names:
            rep.items.append(QAItem("qc", PACKAGE_KIND, "FAIL", "; ".join(problems), "an admitted qc package report", kind="judgement", artifact=aid,
                                    fix_hint="the report does not describe these files as QA measured them"))
        return
    verdict = str(data.get("verdict"))
    status = "PASS" if verdict == "PASS" else ("WARN" if verdict == "WARN" else "FAIL")
    for aid in names:
        rep.items.append(QAItem("qc", PACKAGE_KIND, status, verdict, "PASS", kind="judgement", artifact=aid, fix_hint="" if status == "PASS" else "see the package findings"))
        for c in data.get("checks") or []:
            if c.get("status") in ("WARN", "FAIL") and c.get("artifact_id") in (None, aid):
                rep.items.append(QAItem("qc", str(c.get("check_id")), str(c["status"]), ", ".join(str(x) for x in c.get("finding_codes") or []) or c["status"], "PASS", kind="judgement", artifact=aid))
    if verdict == "FAIL":
        rep.incidents.append(Incident(type="DELIVERY_SPEC_FAILURE", severity="HIGH", evidence=names, possible_cause="qc-skill reports the deliverable set incomplete or inconsistent",
                                      recommended_action="review the package findings; no member of the set is deliverable"))


def _timeline_items(art: str, path: str, o: Dict[str, Any]) -> List[QAItem]:
    """An editor timeline: well-formed in its format, and for OpenTimelineIO the planned number of clips (counted in the JSON
    document itself; the agent has no OTIO dependency). FCPXML / EDL clip counts are not read here (recorded as such)."""
    fmt, want = o.get("format") or "", int((o.get("expected") or {}).get("clips") or 0)
    text = _read_text(path)
    if fmt == "otio":
        try:
            doc = json.loads(text)
        except ValueError:
            return [QAItem("delivery", "format", "FAIL", "not JSON", "well-formed otio", artifact=art)]
        n = _otio_clips(doc)
        ok = isinstance(doc, dict) and str(doc.get("OTIO_SCHEMA", "")).startswith("Timeline.")
        return [QAItem("delivery", "format", "PASS" if ok else "FAIL", doc.get("OTIO_SCHEMA") if isinstance(doc, dict) else type(doc).__name__, "Timeline.*", artifact=art),
                QAItem("delivery", "clips", "PASS" if n == want else "FAIL", n, want, kind="judgement", artifact=art, fix_hint="" if n == want else "the timeline does not carry the planned cut list")]
    if fmt == "fcpxml":
        import xml.etree.ElementTree as ET
        try:
            root = ET.fromstring(text)
            ok = root.tag == "fcpxml"
        except ET.ParseError:
            ok = False
        return [QAItem("delivery", "format", "PASS" if ok else "FAIL", "fcpxml" if ok else "not fcpxml", "well-formed fcpxml", artifact=art)]
    ok = text.lstrip().startswith("TITLE:")
    return [QAItem("delivery", "format", "PASS" if ok else "FAIL", "edl" if ok else "no TITLE: header", "CMX 3600 edl", artifact=art)]


def _otio_clips(node: Any) -> int:
    if isinstance(node, dict):
        return (1 if str(node.get("OTIO_SCHEMA", "")).startswith("Clip.") else 0) + sum(_otio_clips(v) for v in node.values())
    if isinstance(node, list):
        return sum(_otio_clips(v) for v in node)
    return 0


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


TTML_NS = "http://www.w3.org/ns/ttml"   # ADR-101: TTML (IMSC 1.1 Text) and EBU-TT-D sidecars


def _ttml_paragraphs(text: str) -> int:
    """The number of <p> cues in the body of a TTML document, or -1 when it is not a TTML document (no DTD / entity is ever resolved)."""
    import xml.etree.ElementTree as ET
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return -1
    try:
        root = ET.fromstring(text.encode("utf-8"))
    except ET.ParseError:
        return -1
    if root.tag != f"{{{TTML_NS}}}tt":
        return -1
    body = root.find(f"{{{TTML_NS}}}body")
    return len(body.findall(f".//{{{TTML_NS}}}p")) if body is not None else 0


def _cue_count(text: str, fmt: str) -> int:
    import re
    if fmt in ("ttml", "ebu-tt-d"):
        return max(0, _ttml_paragraphs(text))
    return len(re.findall(r"^\s*\d{2}:\d{2}:\d{2}[,.]\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}[,.]\d{3}", text, flags=re.M))


def _looks_like(text: str, fmt: str) -> bool:
    if fmt in ("ttml", "ebu-tt-d"):
        return _ttml_paragraphs(text) >= 0
    if fmt == "vtt":
        return text.lstrip().startswith("WEBVTT")
    return bool(text.strip()) and "-->" in text and not text.lstrip().startswith("WEBVTT")


def _image_magic(path: str, fmt: str) -> bool:
    try:
        head = open(path, "rb").read(8)
    except OSError:
        return False
    return head.startswith(b"\x89PNG") if fmt == "png" else head[:2] == b"\xff\xd8"


def _incident_type(check: str) -> str:
    return {"aspect": "WRONG_ASPECT", "fps": "WRONG_FPS", "colour": "WRONG_COLOR", "loudness": "LOUDNESS_FAILURE", "true peak": "CLIPPING", "audio": "MISSING_CHANNEL"}.get(check, "DELIVERY_SPEC_FAILURE")


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
