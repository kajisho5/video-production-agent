"""Production Plan: the deterministic bridge between Decisions / Events and the Project IR (ADR-021).

    Observation → Event → Inference / Decision → ProductionPlan → Project IR → Compiler → Tool → Execution → QA

A ProductionPlan says which production steps happen, in what order, on what inputs, with which evidence, realised by
which registry-selected skill / tool. It is not an execution contract (that is the IR's video / audio / delivery
sections, compiled by execution/compiler.py) and not a decision (agent/decision.py). The planner is deterministic:
the same project, decisions, events and constraints produce the same plan identity. Nothing here executes anything,
selects a tool outside SkillRegistry, or accepts a command / argv from a decision, an event or an AI response.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..models import Model, TimeRange, now_iso, stable_hash

PLAN_STATUSES = ("DRAFT", "REVIEW", "APPROVED", "REJECTED", "BLOCKED")
STEP_STATUSES = ("PROPOSED", "APPROVED", "REJECTED", "BLOCKED")
PLANNER_ID = "production_planner@1.0"
# parameters a step may carry (domain vocabulary): anything else is dropped by the planner and refused by the validator
STEP_PARAMETERS = {"silence_cleanup": ("asset", "keep", "removed", "accurate"),
                   # ADR-099: the trim on video-editing-skill with the requested precision / segment cache, or CONDENSE of the approved proposals
                   "video_cut": ("asset", "keep", "removed", "accurate", "precision", "segment_cache"),
                   "video_condense": ("asset", "keep", "removed", "accurate", "condense"),
                   "video_punch_in": ("asset", "start", "end", "scale", "subject"), "loudness_normalization": ("asset", "target_lufs", "true_peak", "target"),   # ADR-176: a loudness version of the delivery preset names its target
                   "delivery_export": ("preset", "target", "alpha_mode"), "delivery_check": ("platform", "target", "target_lufs", "true_peak"),   # ADR-162: the alpha presets state how the colour is stored
                   # editing operations (ADR-029): the IR parameter allowlist of each operation plus the subject / references
                   "video_concat": ("asset", "inputs", "transition", "width", "height", "fps", "mode", "pad_color", "stinger"),
                   "camera_switch": ("asset", "inputs", "switch", "audio", "fix_drift"),
                   # ADR-046 Priority A batch
                   "video_grid": ("asset", "inputs", "cols", "rows", "cell_width", "cell_height", "fps", "label", "font", "font_size", "font_color", "pad", "audio_from", "gap", "background"),
                   "video_redact": ("asset", "x", "y", "width", "height", "mode", "blur_strength", "block_size", "audio_stream", "fps"),
                   "video_deinterlace": ("asset", "mode", "parity", "only_interlaced", "audio_stream"),
                   "video_crop": ("asset", "x", "y", "width", "height"),
                   "video_stabilize": ("asset", "shakiness", "smoothing", "zoom", "crop_mode", "tripod"),
                   "video_trim": ("asset", "keep", "removed", "accurate", "precision"),   # ADR-062: the same domain parameters as silence_cleanup (one kept range)
                   "video_rotate": ("asset", "degrees", "flip"),
                   "video_speed": ("asset", "factor"),
                   "video_reverse": ("asset",), "video_freeze": ("asset", "hold", "at"),   # ADR-141
                   "video_resize": ("asset", "width", "fps"), "video_fit": ("asset", "aspect", "width", "pad_color", "fps"), "video_fill": ("asset", "aspect", "width", "fps"),
                   "video_overlay": ("asset", "image", "position", "margin", "scale", "opacity", "start", "end", "fade"),
                   # ADR-077: the overlay image prepared by imagemagick-skill before the overlay (the subject, the user's image, the tool's parameters)
                   "image_strip": ("asset", "image"), "image_prepare": ("asset", "image", "width", "height", "mode"),
                   "image_pad": ("asset", "image", "width", "height", "color", "gravity"),
                   # ADR-070: the still → a clip at the picture's frame / rate (its join is a video_concat step on the same subject)
                   "video_image_insert": ("asset", "image", "duration", "position", "width", "height", "fps"),
                   # audio production path (ADR-030): the subject's audio through audio-production-skill
                   "audio_cut": ("asset", "remove"), "audio_normalize": ("asset", "target_lufs", "true_peak", "tolerance_lu", "sample_rate"), "audio_gain": ("asset", "gain_db"),
                   "audio_mono": ("asset",), "audio_stereo": ("asset",), "audio_downmix": ("asset",), "audio_fade_in": ("asset", "duration"), "audio_fade_out": ("asset", "duration"),
                   "audio_concat": ("asset", "inputs", "crossfade"),
                   # ADR-063: the mix (levels aligned with the inputs), noise reduction and dynamics, by the contract's parameter names
                   "audio_mix": ("asset", "inputs", "levels", "duck"),
                   # ADR-072: the filler removal (the words travel in the IR operation; the step names how many)
                   "audio_filler_remove": ("asset", "lexicon", "pad", "merge_gap", "declick_ms", "word_count"), "audio_voice_cleanup": ("asset", "level"), "audio_noise_reduction": ("asset", "mode", "strength_db"), "audio_dynamics": ("asset", "gate", "compressor", "limiter"),
                   # take assembly crossfades (ADR-054): the programme audio replaces the assembled picture's hard-cut audio
                   "audio_mux": ("asset", "video", "audio"),
                   # ADR-134: the clip's microphones -- one microphone as a WAV (its channel or its file's name, the clip's rate), the automix, the language tracks
                   "mic_extract": ("asset", "microphone", "channel", "file", "sample_rate"),
                   "audio_automix": ("asset", "inputs", "window_ms", "max_gain_rate_db_per_s", "hold_below_dbfs", "channels"),
                   "audio_mix_tracks": ("asset", "languages", "levels", "format"),
                   # finishing (ADR-031): colour / graphics / subtitles / thumbnail, and the QC gate (ADR-032)
                   # ADR-100: the parameters of the new colour operations by the contract's names
                   "color_ocio": ("asset", "config", "source_space", "destination_space", "display", "view", "look", "lut_size", "output_tags"),
                   "color_match_camera": ("asset", "reference_path", "reference_at", "at", "model", "patches", "lut_size"),
                   "color_legalize": ("asset", "profile", "knee", "lut_size"),
                   "color_strip_dovi": ("asset",), "color_hdr_to_sdr": ("asset",), "color_lut": ("asset", "lut", "lut_strength"), "color_retag": ("asset", "target"),
                   "color_primary_correction": ("asset", "exposure", "contrast", "saturation", "temperature", "tint", "gamma", "lift", "gain",
                                                "levels_in_black", "levels_in_white", "levels_out_black", "levels_out_white", "curves"),
                   "motion_graphics": ("asset", "elements"), "subtitle_generation": ("asset", "format", "language", "cues"), "subtitle_burn_in": ("asset",), "subtitle_mux": ("asset",),
                   "thumbnail_frame": ("asset", "at", "format", "frame"), "thumbnail_render": ("asset", "at", "format", "text", "frame"),
                   # ADR-104: the frame a face ranking chose (source, rank, source time), the variant count, a batch's presets / rows / files
                   "thumbnail_variants": ("asset", "at", "format", "text", "frame", "variants"), "thumbnail_layers": ("asset", "at", "format", "text", "frame"),
                   "thumbnail_batch": ("asset", "at", "format", "text", "frame", "presets", "rows", "files"), "qc_check": ("asset", "target", "kind", "artifact"),
                   # timeline export (ADR-052): the subject, the editor format and how many clips its cut list has
                   "timeline_export": ("asset", "format", "clips"),
                   # card offload (ADR-066): the card, the destinations the user named and the copy folder ingest-skill makes in each
                   "media_offload": ("source", "destinations", "project", "hash", "name_by", "reel", "roots"),
                   # voice-enhance-skill (ADR-073): the subject (the programme for bleed reduction, with its tracks) and the typed engine parameters
                   # ADR-090: blur faces -- how many segments are cut, how many rectangles redacted (with redact.py's mode / strength), how many pieces put back
                   "face_redact_segment": ("asset", "segments"), "face_redact_blur": ("asset", "rects", "mode", "blur_strength", "block_size"),
                   "face_redact_composite": ("asset", "inserts"),
                   # ADR-092: the music bed sound-design makes for the mix (library pick or generated), at the mix's length
                   # ADR-093: the Remotion composition (the user's files by name only)
                   # ADR-095: the document artifacts-skill verifies (by name; the path is in qa.documents)
                   "document_verify": ("document", "name", "preset"),
                   # ADR-152: with no source media the same skill draws the copy from nothing (`blank`: the length, the frame size, the style, the cue count)
                   "measured_motion": ("asset", "comp", "project", "captions", "options", "font_file", "words", "emphasis", "emphasis_auto", "words_data", "emphasis_data", "beats", "conform", "fast", "layers", "engine", "duration", "aspect", "width", "height", "size",
                                       "style", "codec", "loop", "alpha", "cards", "music", "music_seconds", "expected"),
                   # ADR-114: the motion.layer clip hyperframes-skill renders (template + values, or the user's scene request by name; segments; ProRes)
                   "html_scene_layer": ("asset", "codec", "template", "values", "font", "request", "segments", "workers"),
                   "audio_extract": ("asset", "video"), "sfx_cues": ("asset", "library", "cuts", "emphasis", "events"), "audio_mix_at": ("asset", "cue_sheet", "effects"), "bgm_library": ("asset", "library", "tags", "mood", "file", "crossfade", "duration"), "bgm_generate": ("asset", "prompt", "tags", "seed", "duration"),
                   "voice_isolate": ("asset", "atten_lim_db"), "voice_dereverb": ("asset", "taps", "delay", "iterations"), "voice_bleed_reduce": ("asset", "inputs", "dominance_db"),
                   # dubbing-skill DUB (ADR-085): the subject, the user's files (translated / source cues, reference voice + its consent record) and the typed options
                   "speech_dub": ("asset", "lang", "cues", "source_cues", "engine", "voice", "reference", "consent", "on_unfit", "pronunciation", "duck", "voice_gain", "max_overrun"),
                   # handed-off jobs with a pinned Skill contract (ADR-080): the job.<skill>.<name> parameters, named for the handoff (never run here)
                   "render_3d": ("model", "preset", "transparent", "alpha_mode", "passes"),
                   # ADR-151 (replacing ADR-080's handoff parameters scene / codec): the clip made from nothing by hyperframes-skill (the copy itself is in execution.blank)
                   "html_scene_render": ("engine", "duration", "aspect", "width", "height", "size", "style", "template", "codec", "bpm", "loop", "alpha", "cards", "music", "music_seconds", "kit", "font", "font_file", "project", "comp", "beats", "expected"),
                   # publish-skill (ADR-087): the subject, its delivery target, the platform and the metadata the user approved
                   # ADR-137: chapters written into a target's exported file (the chapters themselves are in delivery.chapters)
                   "container_chapters": ("asset", "target", "chapters"),
                   "publish_upload": ("asset", "target", "platform", "title", "description", "tags", "privacy", "thumbnail", "captions"),
                   # nle-bridge (ADR-089): the subject, export / conform, the interchange formats and the zip
                   "nle_export": ("asset", "mode", "formats", "zip"), "nle_conform": ("asset", "mode", "formats", "zip")}


@dataclass
class ProductionStep(Model):
    id: str
    order: int
    skill: str                                    # production skill (intent) — registry vocabulary
    tool: Optional[str]                           # registry-selected tool id; None = not executable here (validator / decide() block it)
    inputs: List[str] = field(default_factory=list)      # asset ids / logical artifact names consumed
    params: Dict[str, Any] = field(default_factory=dict)  # domain parameters (STEP_PARAMETERS), never tool argv
    outputs: List[str] = field(default_factory=list)     # logical artifact names produced (compiler decides paths)
    depends_on: List[str] = field(default_factory=list)  # step ids
    evidence: List[str] = field(default_factory=list)    # inference / event / observation ids behind the step's decisions
    decision_ids: List[str] = field(default_factory=list)
    decision_id: Optional[str] = None             # primary decision
    temporal_scope: Optional[Dict[str, Any]] = None   # TimeRange.to_dict() on the input asset
    status: str = "PROPOSED"                      # derived from the decisions (STEP_STATUSES)


@dataclass
class ProductionPlan(Model):
    id: str
    project_id: str
    version: int
    status: str                                   # PLAN_STATUSES (derived from the IR's review state, see plan_status)
    objective: str
    inputs: List[str]                             # asset ids
    steps: List[Dict[str, Any]]                   # ProductionStep.to_dict() in deterministic order
    outputs: List[Dict[str, Any]]                 # planned artifacts: role / logical name / format / expected
    decisions: List[str]                          # decision ids the plan rests on
    events: List[str]                             # event ids cited as evidence
    constraints: List[Dict[str, Any]]             # hard rules in force (id / key / value) — limits, not decisions
    provenance: Dict[str, Any]
    summary: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=now_iso)

    @staticmethod
    def make_id(project_id: str, version: int, steps: Iterable[Dict[str, Any]], constraints: Iterable[Dict[str, Any]]) -> str:
        content = [[s["id"], s["skill"], s.get("params"), s.get("inputs"), s.get("depends_on")] for s in steps]
        return "plan_" + stable_hash([project_id, version, content, [c.get("id") for c in constraints]])[:16]


# ---- dependency graph
def topological_order(steps: List[Dict[str, Any]]) -> List[str]:
    """Deterministic Kahn ordering (ties broken by declared order, then id). Raises ValueError on a missing dependency or a cycle."""
    ids = {s["id"] for s in steps}
    deps = {s["id"]: list(s.get("depends_on") or []) for s in steps}
    for sid, ds in deps.items():
        missing = [d for d in ds if d not in ids]
        if missing:
            raise ValueError(f"step {sid} depends on unknown step(s): {', '.join(missing)}")
    rank = {s["id"]: (int(s.get("order", 0)), s["id"]) for s in steps}
    remaining = dict(deps)
    out: List[str] = []
    while remaining:
        ready = sorted([sid for sid, ds in remaining.items() if all(d in out for d in ds)], key=lambda x: rank[x])
        if not ready:
            raise ValueError("dependency cycle among steps: " + ", ".join(sorted(remaining)))
        out.append(ready[0])
        del remaining[ready[0]]
    return out


# ---- status derivation (the IR's reviews / approvals stay the source of truth; nothing here approves anything)
def step_status(step: Dict[str, Any], decisions: Dict[str, Dict[str, Any]]) -> str:
    ds = [decisions[i] for i in step.get("decision_ids") or [] if i in decisions]
    if any(d["status"] == "BLOCKED" or d["approval"] == "BLOCK" for d in ds) or not step.get("tool"):
        return "BLOCKED"
    if any(d["status"] == "REJECTED" for d in ds):
        return "REJECTED"
    if all(d["status"] == "APPROVED" or d["approval"] == "AUTO" for d in ds):
        return "APPROVED"
    return "PROPOSED"


def plan_status(doc: Dict[str, Any]) -> str:
    """DRAFT: nothing has been decided yet (no steps and no decisions). REJECTED: a step cites a rejected decision. BLOCKED: a step cannot execute
    here (BLOCK decision / no tool) or a BLOCK decision is in force (ADR-029: a refused request blocks the plan even without a step). REVIEW: a CONFIRM decision is pending or the version needs re-approval.
    APPROVED: every step's decisions are approved (explicitly, or AUTO by policy) and the version is not awaiting review. A plan with decisions but zero
    edit steps (e.g. a delivery-only or QC-only request that needs no changes) is APPROVED once its decisions resolve, not stuck in DRAFT forever."""
    decisions = {d["id"]: d for d in doc.get("decisions") or []}
    steps = (doc.get("plan") or {}).get("steps") or []
    statuses = [step_status(s, decisions) for s in steps]
    if "REJECTED" in statuses:
        return "REJECTED"
    if "BLOCKED" in statuses or any(d["approval"] == "BLOCK" and d["status"] == "BLOCKED" for d in decisions.values()):
        return "BLOCKED"   # a BLOCK decision in force blocks the whole plan, whether or not a step cites it (a refused request is never partially run)
    if not steps and not decisions:
        return "DRAFT"
    version = int(doc["plan"].get("version", 1))
    approved_version = (doc.get("revision") or {}).get("approved_plan_version")
    own = [d for d in decisions.values() if not str(d.get("subject", "")).startswith("shorts.clip.")]   # ADR-138: clips are approved one by one
    pending = [d for d in own if d["approval"] == "CONFIRM" and d["status"] == "PROPOSED"]
    if pending or (version > 1 and approved_version != version and any(d["status"] != "APPROVED" for d in own if d["approval"] == "CONFIRM")):
        return "REVIEW"
    if version > 1 and approved_version != version:
        return "REVIEW"
    return "APPROVED"


def executable_steps(doc: Dict[str, Any]) -> List[str]:
    """Step ids whose decisions allow execution (partial approval: only these reach the compiler through the IR)."""
    decisions = {d["id"]: d for d in doc.get("decisions") or []}
    return [s["id"] for s in (doc.get("plan") or {}).get("steps") or [] if step_status(s, decisions) == "APPROVED"]


def subject_duration(doc: Dict[str, Any], subject: str, step: Optional[Dict[str, Any]] = None) -> Optional[float]:
    """Length of the timeline a step's temporal scope refers to: the source duration of an asset, the concat programme's
    timeline (a derived scope from the IR operation, not a source), and — for the speed step and every step after it — the
    length changed by the video.speed factor (the scope of a step is on the timeline its output has)."""
    ops = (doc.get("video") or {}).get("operations") or []
    aops = (doc.get("audio") or {}).get("operations") or []
    assets = doc.get("assets") or {}
    steps = (doc.get("plan") or {}).get("steps") or []
    if subject in assets:
        dur = ((assets[subject].get("technical") or {}).get("duration"))
    else:
        dur = next((op.get("timeline_duration") for op in ops + aops if op.get("type") in ("video.concat", "video.switch", "video.grid", "audio.concat", "audio.mix") and op.get("output") == subject), None)
    if dur is None:
        return None
    speed = next((op for op in ops if op.get("type") == "video.speed" and op.get("asset") == subject and op.get("factor")), None)
    if speed is not None:
        speed_step = next((s for s in steps if s.get("skill") == "video_speed" and (s.get("params") or {}).get("asset") == subject), None)
        after = step is None or speed_step is None or int(step.get("order", 0)) >= int(speed_step.get("order", 0))
        if after:
            dur = float(dur) / float(speed["factor"])
    # ADR-141: from a freeze on, the subject's timeline is longer by the hold
    for fr in (op for op in ops if op.get("type") == "video.freeze" and op.get("asset") == subject and op.get("hold")):
        fstep = next((s for s in steps if s.get("skill") == "video_freeze" and (s.get("params") or {}).get("asset") == subject), None)
        if step is None or fstep is None or int(step.get("order", 0)) >= int(fstep.get("order", 0)):
            dur = float(dur) + float(fr["hold"])
    # ADR-070: from the join of a still on, the subject's timeline is longer by the still
    for ins in (op for op in ops if op.get("type") == "video.image_insert" and op.get("asset") == subject and op.get("duration")):
        join = next((s for s in steps if s.get("id") == f"step_image_join_{subject}"), None)
        if step is None or join is None or int(step.get("order", 0)) >= int(join.get("order", 0)):
            dur = float(dur) + float(ins["duration"])
    return float(dur)


# ---- validation
def validate_plan(doc: Dict[str, Any], registry=None, supports=None) -> List[str]:
    """Structural / boundary errors of the plan recorded in an IR (the IR validator adds skill / tool / capability checks)."""
    from ..media.analysis import leak_scan
    errs: List[str] = []
    plan = doc.get("plan") or {}
    steps = plan.get("steps") or []
    assets = doc.get("assets") or {}
    decisions = {d["id"]: d for d in doc.get("decisions") or []}
    known_evidence = ({o["id"] for o in (doc.get("analysis") or {}).get("observations") or []} | {i["id"] for i in (doc.get("analysis") or {}).get("inferences") or []}
                      | {e["id"] for e in (doc.get("timeline") or {}).get("events") or []} | set(decisions) | {r["id"] for r in doc.get("requirements") or []})
    if plan.get("id") and not str(plan["id"]).startswith("plan_"):
        errs.append(f"invalid plan id {plan['id']!r}")
    if plan.get("project_id") and plan["project_id"] != (doc.get("project") or {}).get("id"):
        errs.append("plan belongs to another project")
    if plan.get("status") and plan["status"] not in PLAN_STATUSES:
        errs.append(f"invalid plan status {plan['status']!r}")
    if plan.get("status") and plan["status"] != plan_status(doc):
        errs.append(f"plan status {plan['status']} does not match the review state ({plan_status(doc)})")
    ids = [s["id"] for s in steps]
    if len(ids) != len(set(ids)):
        errs.append("step ids are not unique")
    try:
        if topological_order(steps) != [s["id"] for s in steps]:
            errs.append("steps are not recorded in deterministic dependency order")
    except ValueError as ex:
        errs.append(str(ex))
    logical_outputs: Set[str] = set()
    for s in steps:
        for f in ("id", "skill", "decision_ids"):
            if f not in s:
                errs.append(f"step {s.get('id')} misses {f}")
        if s.get("status") and s["status"] not in STEP_STATUSES:
            errs.append(f"step {s['id']}: invalid status {s['status']!r}")
        if s.get("status") and s["status"] != step_status(s, decisions):
            errs.append(f"step {s['id']}: status {s['status']} does not match its decisions ({step_status(s, decisions)})")
        for i in s.get("inputs") or []:
            if i not in assets and i not in logical_outputs:
                errs.append(f"step {s['id']}: input {i!r} is neither an asset nor an earlier output")
        logical_outputs.update(s.get("outputs") or [])
        for dcs in s.get("decision_ids") or []:
            if dcs not in decisions:
                errs.append(f"step {s['id']}: unknown decision {dcs}")
        if s.get("decision_id") and s["decision_id"] not in (s.get("decision_ids") or []):
            errs.append(f"step {s['id']}: primary decision is not among its decisions")
        for ev in s.get("evidence") or []:
            if ev not in known_evidence:
                errs.append(f"step {s['id']}: evidence {ev} not found")
        allowed = STEP_PARAMETERS.get(s.get("skill"), ())
        for k in (s.get("params") or {}):
            if k not in allowed:
                errs.append(f"step {s['id']}: parameter {k!r} is not a domain parameter of {s.get('skill')}")
        errs += [f"step {s['id']}: params leak {w}" for w in leak_scan(s.get("params") or {}, "params")]
        scope = s.get("temporal_scope")
        if scope is not None:
            try:
                rng = TimeRange(scope["start"], scope.get("end"))
                aid = (s.get("params") or {}).get("asset")
                dur = subject_duration(doc, aid, s) if aid else None
                if not rng.within(dur):
                    errs.append(f"step {s['id']}: temporal scope {scope} exceeds asset duration {dur}")
            except (ValueError, KeyError, TypeError) as ex:
                errs.append(f"step {s['id']}: invalid temporal scope: {ex}")
    for o in plan.get("outputs") or []:
        for f in ("role", "logical", "format"):
            if f not in o:
                errs.append(f"planned output misses {f}")
    if registry is not None:
        for s in steps:
            if s.get("skill") in registry.names() and s.get("tool") and s["tool"] not in registry.get(s["skill"]).tools:
                errs.append(f"step {s['id']}: tool {s['tool']} does not belong to skill {s['skill']}")
    from .word_cut import check_word_cuts   # ADR-109: the recorded seconds of the AI's word ranges are what the rule derives, and the trim removes them
    errs += check_word_cuts(doc)
    from .semantic_delete import check_semantic_cuts   # ADR-142: a semantic cut's quote, protected words and instruction are what the rule measures again
    errs += check_semantic_cuts(doc)
    from .cut_review import check_cut_nudges   # ADR-144: a moved cut point is where cut_nudge@1 puts it, and the trim has an edge there
    errs += check_cut_nudges(doc)
    if (doc.get("analysis") or {}).get("edit_view") is not None:   # ADR-143: the view the AI read is the one its observations and rule give
        from .edit_view import check_view
        errs += check_view(doc["analysis"]["edit_view"], [o.get("id") for o in doc["analysis"].get("observations") or []] or ["-"])
    return errs


# ---- explainability
def explain_step(doc: Dict[str, Any], step_id: str) -> Dict[str, Any]:
    """Evidence chain of a step: decisions → inferences (incl. AI provenance) → events → observations → tool sources."""
    steps = {s["id"]: s for s in (doc.get("plan") or {}).get("steps") or []}
    if step_id not in steps:
        raise KeyError(step_id)
    s = steps[step_id]
    decisions = {d["id"]: d for d in doc.get("decisions") or []}
    infs = {i["id"]: i for i in doc["analysis"].get("inferences") or []}
    obs = {o["id"]: o for o in doc["analysis"].get("observations") or []}
    events = {e["id"]: e for e in doc["timeline"].get("events") or []}
    ai_calls = doc.get("provenance", {}).get("ai_calls") or []
    chain: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def walk(eid: str, depth: int) -> None:
        if eid in seen:
            return
        seen.add(eid)
        if eid in infs:
            i = infs[eid]
            row = {"level": depth, "kind": "inference", "id": eid, "detail": i.get("statement"), "provenance": i.get("provenance"), "confidence": i.get("confidence")}
            if (i.get("data") or {}).get("context_ids"):
                row["contexts"] = list(i["data"]["context_ids"])   # the situations this inference was derived from (explain --context)
            if i.get("provenance") == "AI_GENERATED":
                row["ai"] = {"provider": i["data"].get("provider"), "model": i["data"].get("model"), "response_hash": i["data"].get("response_hash"),
                             "call": next((c for c in ai_calls if c.get("response_hash") == i["data"].get("response_hash")), None)}
            chain.append(row)
            for x in i.get("evidence") or []:
                walk(x, depth + 1)
        elif eid in events:
            e = events[eid]
            chain.append({"level": depth, "kind": "event", "id": eid, "detail": f"{e.get('event_type')}/{e.get('subtype')} {e['range']}", "provenance": e.get("provenance") or e.get("kind"), "source": e.get("source")})
            for x in e.get("evidence") or []:
                walk(x, depth + 1)
        elif eid in obs:
            o = obs[eid]
            chain.append({"level": depth, "kind": "observation", "id": eid, "detail": o.get("kind"), "provenance": o.get("provenance", "OBSERVED"), "source": o.get("source"), "analysis_id": o.get("analysis_id")})
        elif eid in decisions:
            chain.append({"level": depth, "kind": "decision", "id": eid, "detail": decisions[eid].get("decision"), "provenance": decisions[eid].get("provenance")})
        else:
            chain.append({"level": depth, "kind": "reference", "id": eid})

    for did in s.get("decision_ids") or []:
        d = decisions.get(did)
        if not d:
            continue
        chain.append({"level": 0, "kind": "decision", "id": did, "detail": f"{d['subject']}: {d['decision']} — {d['reason']}", "provenance": d.get("provenance"),
                      "approval": d["approval"], "risk": d["risk"], "status": d["status"]})
        for x in d.get("evidence") or []:
            walk(x, 1)
    return {"step": s, "chain": chain}
