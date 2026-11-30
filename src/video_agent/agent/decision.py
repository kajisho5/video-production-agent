"""Decision engine (domain layer): Requirements + Observations + Inferences + Policy + Constraints + Capabilities + Skills → Decisions.
Risk and approval are set independently from confidence (MASTER_SPEC §16).

This module says *which* decision a situation calls for (silence, speech, loudness, delivery, capabilities, AI review items).
Every decision is constructed through `decision_engine.DecisionEngine`, which enforces the generic invariants (evidence
mandatory, grounding for executable types, approval resolved from policy with provenance and a safe default, BLOCK ⇔
BLOCKED, no executable material) and records the basis on the decision (policy / preference / constraint values with
provenance, approval resolution, intent, requirements) for `explain --decision`."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..capabilities.resolver import Capability
from ..media.analysis import loudness_facts
from ..media.analyzer import AnalysisResult
from ..models import Alternative, Decision, Inference, Intent, Requirement
from ..policy.rules import RuleSet
from ..skills.registry import SkillRegistry
from .ai_reasoning import AI_KIND_PREFIX
from .decision_engine import DecisionEngine, raise_approval, resolve_approval, resolve_setting
from .audio import FILLER_MAX_WORDS, MAX_MIX_INPUTS as AUDIO_MAX_MIX_INPUTS, OPERATIONS as AUDIO_OPERATIONS, transcript_words, PROGRAMME_AUDIO, SWITCH as AUDIO_SWITCH, audio_channels, channel_operation, has_video, is_audio_capable, parse_audio_requirements
from .crop import decide_crop
from .faces import APPROVAL_KEY as FACE_APPROVAL_KEY, SUBJECT as FACE_SUBJECT, decide_faces
from .slides import decide_slides
from .documents import APPROVAL_KEY as DOCUMENT_APPROVAL_KEY, SUBJECT as DOCUMENT_SUBJECT, decide_documents
from .remotion import APPROVAL_KEY as REMOTION_APPROVAL_KEY, SUBJECT as REMOTION_SUBJECT, decide_remotion
from .sfx import APPROVAL_KEY as SFX_APPROVAL_KEY, SUBJECT as SFX_SUBJECT, decide_sfx   # ADR-177
from .faces import MEASURE_SKILL as FACE_MEASURE_SKILL   # ADR-179: the punch-in part of the YouTube pass needs the face measurement
from .punch_in_pass import decide_punch_in   # ADR-179
from .microphones import (APPROVAL_KEY as AUTOMIX_APPROVAL_KEY, SUBJECT as AUTOMIX_SUBJECT, TRACKS_APPROVAL_KEY, TRACKS_SUBJECT as LANGUAGE_TRACKS_SUBJECT,
                          decide_microphones, decide_transcript as decide_microphone_transcript, parse_requirements as parse_microphone_requirements, clip_of as microphone_clip)
from .bgm import APPROVAL_KEY as BGM_APPROVAL_KEY, BGM_INPUT, SUBJECT as BGM_SUBJECT, decide_bgm, parse_bgm_requirements
from .decision_finishing import APPROVAL_KEYS as FINISHING_APPROVAL_KEYS, decide_finishing
from .editing import (AI_KEY, AI_OP, CONDENSE_APPROVE_KEY, CONDENSE_KEY, CONDENSE_OP, CONDENSE_SKILL, IMAGE_INSERT_OP, OPERATIONS, PROGRAMME, PUNCH_IN_OP,
                      SINGLE_SOURCE_ORDER, TRIM_KEY, TRIM_OP, TRIM_SKILL, parse_edit_requirements, switch_cams)
from .editing import SELECTS_OP
from .selects import decide_selects
from .image_insert import decide_image_insert
from .requirements import requirement_map
from .takes import AI_INTENT as TAKE_AI_INTENT, CROSSFADE_SUBJECT, PICK_SUBJECT, SNAP_SUBJECT, decide_takes
from .timeline import TIMELINE_SUBJECT, decide_timeline
from .brief import decide_brief
from .handoffs import decide_jobs, decide_measurement_handoffs
from .nle import decide_nle
from .editor_timeline import SUBJECT as EDITOR_CUT_SUBJECT, decide_editor_cut
from .image_prepare import PACKAGE as IMAGE_PACKAGE, describe as describe_prepare, prepare_chain
from .voice import OPERATIONS as VOICE_OPERATIONS, decide_voice, parse_voice_requirements
from .dubbing import decide_dub
from .publish import decide_publish
from .editing import RETAKES_OP, TRANSCRIPT_EDIT_OP
from .retakes import decide_retakes
from .transcript_edit import decide_transcript_edit
from .word_cut import AI_INTENT as WORD_CUT_AI_INTENT, SUBJECT as WORD_CUT_SUBJECT, decide_word_cut
from .semantic_delete import AI_INTENT as SEMANTIC_AI_INTENT, decide_semantic_delete
from .chapters import AI_INTENT as CHAPTERS_AI_INTENT, decide_chapters
from .cut_review import decide_cut_nudges
from .shorts import AI_INTENT as SHORTS_AI_INTENT, decide_shorts

# production-skill intent → decision subjects that would already execute it (measured path)
INTENT_SUBJECTS = {"silence_cleanup": ("silence.leading", "silence.trailing"), "loudness_normalization": ("audio.loudness",),
                   "delivery_export": ("delivery.",), "delivery_check": ("delivery.",),
                   TAKE_AI_INTENT: (PICK_SUBJECT,),   # ADR-053: an AI take preference is evidence on the pick of that take (or a review item)
                   WORD_CUT_AI_INTENT: (WORD_CUT_SUBJECT,)}   # ADR-109: the AI's word ranges are converted into the words.cut decision (or refused there)
# user / profile intent (agent/intent.py vocabulary) → decision subjects that serve it (recorded in basis.intent)
SERVING_SUBJECTS = {"clean_and_deliver": ("silence.leading", "silence.trailing", "silence.internal.", "audio.loudness", "delivery."),
                    "clean_only": ("silence.leading", "silence.trailing", "silence.internal.", "audio.loudness"),
                    "inspect_and_clean": ("silence.leading", "silence.trailing", "audio.loudness"),
                    "normalize_audio": ("audio.loudness",), "automix_microphones": (AUTOMIX_SUBJECT,), "language_tracks": (LANGUAGE_TRACKS_SUBJECT,), "cleanup_silence": ("silence.leading", "silence.trailing", "silence.internal.")}
# approval policy keys and their explicit DEFAULT when a profile / request says nothing (recorded with provenance DEFAULT)
APPROVAL_KEYS = {"silence.leading": ("silence.leading.approval", "AUTO"), "silence.trailing": ("silence.trailing.approval", "AUTO"),
                 "silence.internal": ("silence.internal.approval", "CONFIRM"), "audio.loudness": ("audio.loudness.approval", "AUTO"),
                 "delivery.export": ("delivery.export.approval", "AUTO"), "video.vfr": ("video.vfr.approval", "AUTO"),
                 "video.hdr": ("video.hdr.approval", "CONFIRM"), "ai.recommendation": ("ai.recommendation.approval", "CONFIRM"),
                 # editing operations (ADR-029): CONFIRM unless the profile / request says otherwise; an explicit USER requirement waives it
                 "video.concat": ("video.concat.approval", "CONFIRM"), "video.speed": ("video.speed.approval", "CONFIRM"),
                 "video.reverse": ("video.reverse.approval", "CONFIRM"), "video.freeze": ("video.freeze.approval", "CONFIRM"), "video.resize": ("video.resize.approval", "CONFIRM"),
                 "video.fit": ("video.fit.approval", "CONFIRM"), "video.fill": ("video.fill.approval", "CONFIRM"), "video.overlay": ("video.overlay.approval", "CONFIRM"),
                 # audio production path (ADR-030): CONFIRM by default (the picture of a video container is not delivered); explicit USER requirement waives it.
                 # audio.extract is waived only by its own explicit requirement `audio.extract=true` — never by the generic `audio.production` switch (ADR-033)
                 "audio.extract": ("audio.extract.approval", "CONFIRM"), "audio.gain": ("audio.gain.approval", "CONFIRM"), "audio.channels": ("audio.channels.approval", "CONFIRM"),
                 "audio.fade_in": ("audio.fade_in.approval", "CONFIRM"), "audio.fade_out": ("audio.fade_out.approval", "CONFIRM"), "audio.concat": ("audio.concat.approval", "CONFIRM"),
                 # ADR-063: the mix (another way to build the audio programme), noise reduction and dynamics: CONFIRM, waived by their own explicit requirement
                 "audio.mix": ("audio.mix.approval", "CONFIRM"), "audio.noise_reduction": ("audio.noise_reduction.approval", "CONFIRM"),
                 "audio.dynamics": ("audio.dynamics.approval", "CONFIRM"),
                 # ADR-068: the speech clean-up preset, CONFIRM like noise reduction, waived by its own explicit requirement
                 "audio.voice_cleanup": ("audio.voice_cleanup.approval", "CONFIRM"),
                 # ADR-072: removing filler words removes recognised speech: CONFIRM with a CONFIRM floor (the explicit requirement does not waive it)
                 "audio.filler_remove": ("audio.filler_remove.approval", "CONFIRM"),
                 # explicit camera-switch programme (ADR-045): an explicit switch list waives CONFIRM like any other edit.* op; never AUTO by policy default
                 "video.switch": ("video.switch.approval", "CONFIRM"),
                 # ADR-046 Priority A batch: CONFIRM by default like every other edit.* op (an explicit USER
                 # requirement waives it, same as the rest). deinterlace was initially modelled as AUTO on the
                 # premise that it is a harmless no-op on already-progressive footage -- but deinterlace.py's own
                 # --help says otherwise ("still re-encodes the whole file, so don't run this by default"), and
                 # --mode field changes the output frame rate. A lossy re-encode the caller didn't confirm is not
                 # something this codebase's AUTO tier is for, so it is CONFIRM like the rest (ADR-046 correction).
                 "video.grid": ("video.grid.approval", "CONFIRM"), "video.redact": ("video.redact.approval", "CONFIRM"),
                 "video.deinterlace": ("video.deinterlace.approval", "CONFIRM"), "video.crop": ("video.crop.approval", "CONFIRM"),
                 "video.stabilize": ("video.stabilize.approval", "CONFIRM"),
                 # ADR-090: blurring measured faces changes the delivered picture irreversibly and the detector misses faces: CONFIRM, floor CONFIRM
                 FACE_SUBJECT: FACE_APPROVAL_KEY,
                 # ADR-092: a music bed (a library licence as declared, or generated music) under the mix: CONFIRM, floor CONFIRM
                 BGM_SUBJECT: BGM_APPROVAL_KEY,
                 # ADR-134: the microphones' automix replaces the clip's sound, the language tracks add a deliverable: CONFIRM, waived by their explicit requirement
                 AUTOMIX_SUBJECT: AUTOMIX_APPROVAL_KEY, LANGUAGE_TRACKS_SUBJECT: TRACKS_APPROVAL_KEY,
                 # ADR-093: a Remotion render of new graphics over the picture: CONFIRM, floor CONFIRM
                 REMOTION_SUBJECT: REMOTION_APPROVAL_KEY,
                 # ADR-177: sound effects mixed into the picture's sound (the library's licences are declared, not cleared): CONFIRM, floor CONFIRM
                 SFX_SUBJECT: SFX_APPROVAL_KEY,
                 # ADR-095: artifacts-skill reads a document and writes nothing: AUTO, like the QC gate's measurement
                 DOCUMENT_SUBJECT: DOCUMENT_APPROVAL_KEY,
                 # ADR-062: the explicit trim and the rotation, CONFIRM by default like every other edit.* op (an explicit USER requirement waives it)
                 TRIM_OP: ("video.trim.approval", "CONFIRM"), "video.rotate": ("video.rotate.approval", "CONFIRM"),
                 # ADR-070: a still joined before / after the picture changes what is delivered, so CONFIRM; its explicit requirement waives it
                 IMAGE_INSERT_OP: ("video.image_insert.approval", "CONFIRM"),
                 # ADR-099: a zoom on the user's box (CONFIRM like every edit.* op; its explicit requirement waives it) and the approved cut proposals: the
                 # user named each id, which is the approval of what is cut, so its explicit requirement waives CONFIRM too
                 PUNCH_IN_OP: ("video.punch_in.approval", "CONFIRM"), CONDENSE_OP: ("video.condense.approval", "CONFIRM"),
                 # ADR-052: an editor timeline changes no media (it references the sources and is written next to the deliverables), so AUTO
                 TIMELINE_SUBJECT: ("timeline.export.approval", "AUTO"),
                 # ADR-053: choosing which take of a line is used is editorial (the others are left out), so CONFIRM; the beat snap
                 # moves out points the user asked to put on the music (its explicit edit.takes.music waives CONFIRM)
                 PICK_SUBJECT: ("takes.pick.approval", "CONFIRM"), SNAP_SUBJECT: ("takes.beat_snap.approval", "CONFIRM"),
                 # the join crossfades replace a sample discontinuity with a short ramp and move no cut (what is seen and said is unchanged), so AUTO
                 CROSSFADE_SUBJECT: ("takes.crossfade.approval", "AUTO")}


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return False


def decide_condense(eng: Any, edit: Dict[str, Any], analysis: AnalysisResult, approval_for: Any, probe_ids_of: Any, cap_block: Any) -> None:
    """ADR-099: approved cut proposals → one `video.condense` TRANSFORM on the source they were measured on (or a BLOCK naming why not). The
    proposals file names its source (path and sha256) when silence / static were measured; a transcript-only file names none, and then the
    plan must have exactly one video input. Spans past the source's end are refused, never clamped."""
    req = edit["requirements"]
    p = edit["params"]
    ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
    videos = [a for a in analysis.assets if a.technical.get("video")]
    src = p.get("source")
    target = None
    why = None
    if src:
        target = next((a for a in videos if (src.get("sha256") and a.hash == src["sha256"]) or (src.get("path") and _same_file(a.path, src["path"]))), None)
        if target is None:
            why = f"the proposals were measured on {os.path.basename(src.get('path') or '?')}, which is not a video input of this plan (matched by sha256 / path)"
    elif len(videos) != 1:
        why = f"the proposals name no source (transcript only) and this plan has {len(videos)} video inputs: which one they are for is not guessed"
    else:
        target = videos[0]
    if target is not None and why is None:
        dur = float(target.technical.get("duration") or 0.0)
        late = [sp["id"] for sp in p["spans"] if dur and sp["end"] > dur + 0.001]
        if late:
            why = f"proposal(s) {', '.join(late)} end after {target.id} ({dur:.3f}s): a span is never clamped"
    words = ", ".join(f"{sp['id']} {sp['label']} {sp['start']:.2f}-{sp['end']:.2f}s" for sp in p["spans"])
    if why is not None:
        eng.decide(subject=CONDENSE_OP, type="BLOCK", decision=f"BLOCK: {CONDENSE_KEY} ({words})", reason=why, confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK",
                   provenance="USER", params={"asset_id": target.id if target is not None else None, **p}, requirements=req)
        return
    total = sum(sp["end"] - sp["start"] for sp in p["spans"])
    eng.decide(subject=CONDENSE_OP, type="TRANSFORM", decision=f"cut {len(p['spans'])} approved proposal(s) from {target.id}: {words}",
               reason=f"the user approved these proposal ids ({CONDENSE_APPROVE_KEY}, {req[0].source}) from {os.path.basename(p['proposals'])}; only they are cut "
                      f"(up to {total:.2f}s), by video-editing-skill CONDENSE on the source before every other edit; every other proposal is left in",
               confidence=1.0, evidence=ev, risk="MEDIUM", approval=approval_for(CONDENSE_OP, explicit=req[0]), provenance="USER",
               params={"asset_id": target.id, **p}, requirements=req, serves_intent=None)
    cap_block(CONDENSE_SKILL, f"capability.{CONDENSE_SKILL}")


def decide_ai_generated(eng: Any, edit: Dict[str, Any], analysis: AnalysisResult) -> None:
    """ADR-099: one KEEP record per input the user declares AI-generated (params: asset_id, generator, licence; provenance USER). The plan
    carries it to every video-editing request that reads the input or what was made from it; nothing about the media changes. An
    entry that names no input of this plan is refused (ValueError), never dropped."""
    req = edit["requirements"]
    for it in edit["params"]["sources"]:
        a = next((x for x in analysis.assets if _same_file(x.path, it["input"])), None)
        if a is None:
            raise ValueError(f"{AI_KEY}: {it['input']} is not an input of this plan")
        eng.decide(subject=AI_OP, type="KEEP", decision=f"{a.id} is declared AI-generated ({it['generator']}; licence {it['licence']})",
                   reason=f"the user declared it ({AI_KEY}, {req[0].source}); passed to video-editing-skill as sources[].ai_generated so every result that contains it "
                          "is marked AI_GENERATED (provenance DECLARED); never inferred from the media",
                   confidence=1.0, evidence=[r.id for r in req], risk="LOW", approval="AUTO", provenance="USER",
                   params={"asset_id": a.id, "generator": it["generator"], "licence": it["licence"]}, requirements=req, serves_intent=None)


def _serves(intent: Intent, subject: str) -> Optional[str]:
    """Which intent (primary first, then secondary) this subject serves; None when the decision is not what was asked for."""
    for name in [intent.primary] + list(intent.secondary):
        if any(subject == s or (s.endswith(".") and subject.startswith(s)) for s in SERVING_SUBJECTS.get(name, ())):
            return name
    return None


def decide(reqs: List[Requirement], intent: Intent, analysis: AnalysisResult, inferences: List[Inference], rules: RuleSet,
           caps: Dict[str, Capability], registry: SkillRegistry, tool_supports=None,
           explicit_providers: Optional[Dict[str, str]] = None, default_providers: Optional[Dict[str, str]] = None,
           mic_channel_ok: Optional[bool] = None, mic_track_ok: Optional[bool] = None) -> List[Decision]:
    """tool_supports: callable(tool id) -> bool from the tool router; when given, a skill whose tools no adapter supports is
    BLOCKED too -- including one whose Providers collide and neither explicit_providers nor default_providers resolves it
    (docs/CAPABILITY_MODEL.md's collision policy, Tier 3): the same per-skill choices `Service.tools_for()` used to build
    the tools map this plan's steps cite, so a step's tool and its BLOCK/no-BLOCK gating never disagree."""
    m = requirement_map(reqs)
    known = DecisionEngine.evidence_index(analysis.observations, analysis.timeline.events, inferences, reqs, rules, ai_prefix=AI_KIND_PREFIX)
    eng = DecisionEngine(rules, intent, known, reqs)
    decs = eng.decisions
    by_asset: Dict[str, List[Inference]] = {}
    for inf in inferences:
        by_asset.setdefault(inf.asset_id, []).append(inf)

    def approval_for(subject_key: str, explicit: Optional[Requirement] = None, floor: Optional[str] = None, keys: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        key, default = (keys or APPROVAL_KEYS)[subject_key]
        return resolve_approval(rules, key, default, floor=floor, explicit=explicit)

    # policy conflicts surface as decisions requiring confirmation (a constraint is never overridden silently)
    for c in rules.conflicts:
        eng.decide(subject=f"policy.{c.key}", type="KEEP", decision=f"keep constraint {c.constraint.value}",
                   reason=f"request/preference {c.attempted.value} conflicts with constraint {c.constraint.id}; constraints are never overridden silently",
                   confidence=1.0, evidence=[c.constraint.id, c.attempted.id], risk="MEDIUM", approval="CONFIRM", provenance="SYSTEM",
                   settings=[resolve_setting(rules, c.key, c.constraint.value)])

    # the reading of the user's brief (ADR-061): one record citing the brief and every requirement taken from it
    decide_brief(eng, reqs)

    from . import youtube_pass as ytp
    from .finishing import parse_motion_requirements

    def cap_missing(skill: str) -> Optional[str]:
        """Why `skill` cannot run here (missing capabilities / no executable tool), or None; decides nothing (cap_block does)."""
        missing = registry.missing_capabilities(skill, caps)
        if missing:
            return f"required capability missing: {', '.join(missing)}"
        if tool_supports is not None:
            tool, reason = registry.select_tool(skill, caps, tool_supports, explicit=(explicit_providers or {}).get(skill), default=(default_providers or {}).get(skill))
            if tool is None:
                return reason or "no executable tool"
        return None

    def cap_block(skill: str, subject: str) -> Optional[Decision]:
        missing = registry.missing_capabilities(skill, caps)
        if missing:
            return eng.decide(subject=subject, type="BLOCK", decision=f"BLOCK: skill {skill} unavailable", reason=f"required capability missing: {', '.join(missing)}", confidence=1.0,
                              evidence=[f"capability:{x}" for x in missing], risk="HIGH", approval="BLOCK", provenance="SYSTEM", params={"skill": skill, "missing": missing})
        if tool_supports is not None:
            tool, reason = registry.select_tool(skill, caps, tool_supports, explicit=(explicit_providers or {}).get(skill), default=(default_providers or {}).get(skill))
            if tool is None:
                return eng.decide(subject=subject, type="BLOCK", decision=f"BLOCK: skill {skill} has no executable tool", reason=reason, confidence=1.0,
                                  evidence=[f"skill:{skill}"], risk="HIGH", approval="BLOCK", provenance="SYSTEM", params={"skill": skill, "missing": []})
        return None

    # ---- editing operations (ADR-029): explicit `edit.*` requirements only; an invalid value is refused here (EditRequirementError)
    edits = parse_edit_requirements(m)
    video_assets = [a for a in analysis.assets if a.technical.get("video")]

    def probe_ids_of(asset_ids: List[str]) -> List[str]:
        return [o.id for o in analysis.observations if o.asset_id in asset_ids and o.kind in ("media_probe", "probe")]

    # ---- audio production path (ADR-030): explicit `audio.production` + `audio.*` requirements; the audio of the asset becomes the subject
    audio = parse_audio_requirements(m)
    vreq = parse_voice_requirements(m)   # ADR-073: voice-enhance ops, opt-in on the request; refused here without audio.production
    # the YouTube editing pass (ADR-161): every part, planned or not, with its reason (ADR-179: the punch-in part needs the face measurement to be runnable here)
    punch_why = "the audio production path delivers no picture" if audio["production"] else cap_missing(FACE_MEASURE_SKILL)
    ytp.decide(eng, m, mg_planned=bool(parse_motion_requirements(m)), punch_why=punch_why)
    audio_assets = [a for a in analysis.assets if is_audio_capable(a.technical)] if audio["production"] else []
    audio_programme_ok = False   # an audio programme is built from the inputs (audio.concat, or audio.mix since ADR-063)
    audio_mix_ok = False
    if audio["production"]:
        sw = m[AUDIO_SWITCH]
        a_ev = [r.id for r in audio["requirements"]]
        if edits:
            eng.decide(subject="audio.production", type="BLOCK", decision="BLOCK: audio production and video editing requested together",
                       reason="the audio path delivers audio only; edit.* operations edit the picture — a conflicting request is never resolved by guessing",
                       confidence=1.0, evidence=a_ev + [r.id for e in edits.values() for r in e["requirements"]], risk="HIGH", approval="BLOCK", provenance="USER", requirements=audio["requirements"])
        targets_req = m.get("delivery.targets")
        if targets_req and any(t.get("preset") for t in (targets_req.value or [])):
            eng.decide(subject="audio.production", type="BLOCK", decision="BLOCK: audio deliverable with a video platform preset",
                       reason="the delivery targets of this profile export with a video preset; an audio-only deliverable cannot take it (use a profile without presets)",
                       confidence=1.0, evidence=a_ev + [targets_req.id], risk="HIGH", approval="BLOCK", provenance="USER", requirements=audio["requirements"] + [targets_req])
        for a in analysis.assets:
            if not is_audio_capable(a.technical):
                eng.decide(subject="audio.production", type="BLOCK", decision=f"BLOCK: {a.id} has no audio stream", reason="audio production needs an audio stream (unsupported input, not guessed)",
                           confidence=1.0, evidence=a_ev + probe_ids_of([a.id]), risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": a.id}, requirements=audio["requirements"])
        if audio.get("concat"):
            if len(audio_assets) < 2:
                eng.decide(subject="audio.concat", type="BLOCK", decision="BLOCK: audio concat needs two or more inputs with audio", reason=f"{len(audio_assets)} input(s) carry audio",
                           confidence=1.0, evidence=a_ev + probe_ids_of([a.id for a in analysis.assets]), risk="HIGH", approval="BLOCK", provenance="USER", requirements=audio["requirements"])
            else:
                audio_programme_ok = True
                cf = float(audio.get("crossfade") or 0.0)
                eng.decide(subject="audio.concat", type="TRANSFORM", decision="audio concat " + " + ".join(a.id for a in audio_assets) + f" → {PROGRAMME_AUDIO}" + (f" (crossfade {cf:g}s)" if cf else ""),
                           reason=f"user asked to join the audio of the inputs in the given order ({sw.source}); the cut inputs become one programme",
                           confidence=1.0, evidence=a_ev + probe_ids_of([a.id for a in audio_assets]), risk=AUDIO_OPERATIONS["audio.concat"]["risk"],
                           approval=approval_for("audio.concat", explicit=m["audio.concat"]),   # the concat's own explicit requirement; the switch enables the path only (ADR-033 / ADR-034)
                           provenance="USER", params={"asset_id": PROGRAMME_AUDIO, "inputs": [a.id for a in audio_assets], "crossfade": cf}, requirements=audio["requirements"], serves_intent=None)
                cap_block("audio_concat", "capability.audio_concat")
        if audio.get("mix"):
            # ADR-063: every audio input, in input order, summed into one programme by the Skill's MIX (2..8 inputs; the first sets the length)
            ids = [a.id for a in audio_assets]
            bgm_req = parse_bgm_requirements({k: r.value for k, r in m.items()})   # ADR-092: sound-design's bed is the mix's last input
            if bgm_req is not None:
                ids = ids + [BGM_INPUT]
            levels = audio.get("mix_levels")
            why = (f"{len(ids)} input(s) carry audio; a mix sums two or more" if len(ids) < 2
                   else f"{len(ids)} inputs carry audio; the Skill's MIX takes at most {AUDIO_MAX_MIX_INPUTS}" if len(ids) > AUDIO_MAX_MIX_INPUTS
                   else f"audio.mix.levels lists {len(levels)} level(s) for {len(ids)} inputs: which level is meant for which input is not guessed" if levels is not None and len(levels) != len(ids)
                   # ADR-072: the bed is named by its index among the mixed inputs; an index outside them is not mapped to some other input
                   else f"audio.mix.duck.input={audio['mix_duck']['input']} names no bed: the mix has inputs 0..{len(ids) - 1} (input 0 is the key)" if audio.get("mix_duck") and audio["mix_duck"]["input"] >= len(ids)
                   else None)
            if why is not None:
                eng.decide(subject="audio.mix", type="BLOCK", decision="BLOCK: audio mix " + " + ".join(ids), reason=why, confidence=1.0,
                           evidence=a_ev + probe_ids_of([a.id for a in analysis.assets]), risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": PROGRAMME_AUDIO, "inputs": ids},
                           requirements=audio["requirements"])
            else:
                audio_programme_ok = audio_mix_ok = True
                words = ", ".join(f"{a} {'muted' if lv['mute'] else format(lv['gain_db'], '+g') + ' dB'}" for a, lv in zip(ids, levels)) if levels else "every input at 0 dB"
                duck = audio.get("mix_duck")
                if duck:   # ADR-072: MIX.duck, opt-in with the bed and the amount named; the other fields keep ffmpeg-skill's defaults when unset
                    words += f"; {ids[duck['input']]} ducked {duck['amount_db']:g} dB under {ids[0]}" + "".join(f", {k} {duck[k]:g}" for k in ("threshold_db", "attack_ms", "release_ms") if k in duck)
                eng.decide(subject="audio.mix", type="TRANSFORM", decision="audio mix " + " + ".join(ids) + f" → {PROGRAMME_AUDIO} ({words})",
                           reason=f"user asked to mix the audio of the inputs ({m['audio.mix'].source}); the inputs are summed on their own timelines from 0 s and the mix lasts as long as {ids[0]} "
                                  "(the first input); no silence is cut from a mixed input (it would move one input against the others)"
                                  + (f"; the bed {ids[duck['input']]} is lowered by a sidechain compressor keyed by {ids[0]} (needs an engine whose audio tool offers ducking; "
                                     "otherwise the Skill refuses the step)" if duck else ""),
                           confidence=1.0, evidence=a_ev + probe_ids_of([i for i in ids if i != BGM_INPUT]), risk=AUDIO_OPERATIONS["audio.mix"]["risk"], approval=approval_for("audio.mix", explicit=m["audio.mix"]),
                           provenance="USER", params={"asset_id": PROGRAMME_AUDIO, "inputs": ids, **({"levels": levels} if levels else {}), **({"duck": duck} if duck else {})},
                           requirements=audio["requirements"], serves_intent=None)
                cap_block("audio_mix", "capability.audio_mix")
                if bgm_req is not None:
                    decide_bgm(eng, m, approval_for, a_ev, cap_block)
        if audio.get("filler_remove") is not None:   # ADR-072: per input, at the transcript's word timings
            decide_filler_remove(eng, audio, m, analysis, audio_assets, audio_mix_ok, lambda aid: a_ev + probe_ids_of([aid]), approval_for, cap_block)
        if vreq["ops"]:   # ADR-073: voice-enhance-skill per input after its cut / filler removal (bleed reduction: all mixed inputs), always CONFIRM
            decide_voice(eng, vreq, analysis, audio_assets, audio_mix_ok, [a.id for a in audio_assets] if audio_mix_ok else [], caps,
                         lambda aid: a_ev + probe_ids_of([aid]), approval_for, cap_block)
    # ---- the clip's microphones (ADR-134): automix → the clip's sound, the interpreters' language tracks, the transcript by microphone
    mic_req = parse_microphone_requirements(m)
    if mic_req is not None:
        timing = sorted(k for k in edits if k in ("video.speed", "video.freeze", "video.reverse", IMAGE_INSERT_OP)) + sorted(k for k in ("edit.takes", "edit.selects") if k in m and m[k].provenance == "USER")
        decide_microphones(eng, m, analysis, approval_for, cap_block, probe_ids_of, mic_channel_ok,
                           {"audio_production": audio["production"], "timing": timing, "inputs": len(analysis.assets), "track_ok": mic_track_ok})
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for mic in mic_req["microphones"]:
            a_, _ = microphone_clip(mic, analysis.assets)
            if a_ is not None:
                groups.setdefault(a_.id, []).append(mic)
        decide_microphone_transcript(eng, analysis, groups)
    # ---- take selection (ADR-053): explicit `edit.takes`; the picks (one per line, in line order) become the concat inputs, the other
    # takes and the music bed get no decision and no step of their own
    takes = decide_takes(eng, m, analysis, inferences, edits, approval_for, probe_ids_of, cap_block, AI_KIND_PREFIX, cap_missing=cap_missing)
    concat_ok = False
    excluded: set = set()
    take_picks: set = set()
    if takes is not None:
        excluded, take_picks = set(takes["excluded"]), set(takes["picks"])
        if takes["ok"]:
            by_id = {a.id: a for a in analysis.assets}
            video_assets = [by_id[a] for a in takes["picks"]]
            concat_ok = len(video_assets) >= 2
    # ---- batch selects (ADR-124): the kept shots of each clip (the selects file the user previewed); the clips with kept shots become the
    # concat inputs in source order, the others get no decision and no step. It builds the programme, so it excludes takes / concat / switch / grid
    if SELECTS_OP in edits:
        if takes is not None:
            sreq = edits[SELECTS_OP]["requirements"]
            eng.decide(subject=SELECTS_OP, type="BLOCK", decision="BLOCK: edit.selects with edit.takes",
                       reason="both build the programme from chosen parts of the inputs, each its own way; which one was meant is not guessed",
                       confidence=1.0, evidence=[r.id for r in sreq] + probe_ids_of([a.id for a in analysis.assets]), risk="MEDIUM", approval="BLOCK",
                       provenance="USER", requirements=sreq)
        else:
            sel = decide_selects(eng, edits[SELECTS_OP], analysis, edits, approval_for, probe_ids_of, cap_block, PROGRAMME, "silence_cleanup")
            takes = {"excluded": set(sel["left_out"]), "picks": list(sel["used"]), "ok": sel["ok"]}
            excluded = set(sel["left_out"])
            take_picks = set(sel["used"])   # like a pick, a selected clip is cut to its kept ranges only: no silence trims of its own
            if sel["ok"]:
                by_id = {a.id: a for a in analysis.assets}
                video_assets = [by_id[a] for a in sel["used"]]
                concat_ok = len(video_assets) >= 2
    if "video.concat" in edits and takes is None:
        req = edits["video.concat"]["requirements"]
        ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
        if "video.switch" in edits or "video.grid" in edits:
            eng.decide(subject="video.concat", type="BLOCK", decision="BLOCK: more than one programme-building operation requested (edit.concat / edit.switch / edit.grid)",
                       reason="each builds the programme timeline its own way (join / camera switch / composite grid); an ambiguous request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
        elif len(video_assets) < 2 or len(video_assets) != len(analysis.assets):
            eng.decide(subject="video.concat", type="BLOCK", decision="BLOCK: concat needs two or more inputs with a video stream",
                       reason=f"{len(video_assets)} of {len(analysis.assets)} input(s) carry a video stream; an ambiguous or unsupported multi-source request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"inputs": [a.id for a in analysis.assets]}, requirements=req)
        else:
            p = edits["video.concat"]["params"]
            concat_ok = True
            eng.decide(subject="video.concat", type="TRANSFORM", decision="concat " + " + ".join(a.id for a in video_assets) + f" → {PROGRAMME}" + (f" ({p['transition']['type']} {p['transition']['duration']:g}s)" if (p.get("transition") or {}).get("duration") is not None
                                                                                                                    else f" (stinger {Path(p['stinger']).name}, cut at {p['transition']['cut_point']:g}s of it)" if p.get("stinger") else ""),
                       reason=f"user asked to join the inputs in the given order ({req[0].source}); the trimmed inputs become one programme timeline",
                       confidence=1.0, evidence=ev, risk=OPERATIONS["video.concat"]["risk"], approval=approval_for("video.concat", explicit=req[0]), provenance="USER",
                       params={"asset_id": PROGRAMME, "inputs": [a.id for a in video_assets], **p}, requirements=req, serves_intent=None)
            cap_block("video_concat", "capability.video_concat")
    # ---- explicit multi-camera switch (ADR-045): an alternative way to build PROGRAMME from 2+ video inputs, mutually
    # exclusive with video.concat (both ask "what is the programme timeline?" and cannot both answer it). ffmpeg-skill/
    # multicam.py aligns every input to the first (reference) by audio and cuts between them on the reference timeline
    # per the user's own switch list -- no automatic detection of anything, no automatic cut decision; the times are the user's.
    if "video.switch" in edits and takes is None:
        req = edits["video.switch"]["requirements"]
        ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
        if "video.concat" in edits or "video.grid" in edits:
            eng.decide(subject="video.switch", type="BLOCK", decision="BLOCK: more than one programme-building operation requested (edit.concat / edit.switch / edit.grid)",
                       reason="each builds the programme timeline its own way (join / camera switch / composite grid); an ambiguous request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
        elif len(video_assets) < 2 or len(video_assets) != len(analysis.assets):
            eng.decide(subject="video.switch", type="BLOCK", decision="BLOCK: switch needs two or more inputs with a video stream",
                       reason=f"{len(video_assets)} of {len(analysis.assets)} input(s) carry a video stream; an ambiguous or unsupported multi-source request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"inputs": [a.id for a in analysis.assets]}, requirements=req)
        else:
            p = edits["video.switch"]["params"]
            bad_cams = [c for c in switch_cams(p["switch"]) if c >= len(video_assets)]
            if p.get("audio", 0) >= len(video_assets):
                bad_cams.append(p["audio"])
            if bad_cams:
                eng.decide(subject="video.switch", type="BLOCK", decision=f"BLOCK: switch list references camera index {max(bad_cams)}, only {len(video_assets)} input(s) given",
                           reason="a switch/audio index must name one of the given inputs (0 = reference); an out-of-range index is never guessed at",
                           confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
            else:
                concat_ok = True   # PROGRAMME now exists, built by switch instead of concat -- every concat_ok-gated block below (loudness, finishing, delivery) applies just the same
                eng.decide(subject="video.switch", type="TRANSFORM", decision=f"switch {' + '.join(a.id for a in video_assets)} → {PROGRAMME} per {p['switch']}",
                           reason=f"user asked to cut between the inputs on the reference timeline (their own switch list, {req[0].source}); the registry-selected tool aligns them by audio first",
                           confidence=1.0, evidence=ev, risk=OPERATIONS["video.switch"]["risk"], approval=approval_for("video.switch", explicit=req[0]), provenance="USER",
                           params={"asset_id": PROGRAMME, "inputs": [a.id for a in video_assets], **p}, requirements=req, serves_intent=None)
                cap_block("camera_switch", "capability.camera_switch")
    # ---- explicit comparison grid (ADR-046): a third, mutually exclusive way to build PROGRAMME from 2+ video inputs --
    # ffmpeg-skill/grid.py composites them side by side (COLSxROWS) instead of joining or cutting between them. Like
    # video.switch, it has no automatic layout decision: cols/rows are the user's own explicit choice.
    if "video.grid" in edits and takes is None:
        req = edits["video.grid"]["requirements"]
        ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
        if "video.concat" in edits or "video.switch" in edits:
            eng.decide(subject="video.grid", type="BLOCK", decision="BLOCK: more than one programme-building operation requested (edit.concat / edit.switch / edit.grid)",
                       reason="each builds the programme timeline its own way (join / camera switch / composite grid); an ambiguous request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
        elif len(video_assets) < 2 or len(video_assets) != len(analysis.assets):
            eng.decide(subject="video.grid", type="BLOCK", decision="BLOCK: grid needs two or more inputs with a video stream",
                       reason=f"{len(video_assets)} of {len(analysis.assets)} input(s) carry a video stream; an ambiguous or unsupported multi-source request is never guessed",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"inputs": [a.id for a in analysis.assets]}, requirements=req)
        else:
            p = edits["video.grid"]["params"]
            if p["cols"] * p["rows"] < len(video_assets):
                eng.decide(subject="video.grid", type="BLOCK", decision=f"BLOCK: {p['cols']}x{p['rows']} grid has no room for {len(video_assets)} input(s)",
                           reason="cols*rows must be at least the number of inputs; a layout that drops inputs silently is never guessed at",
                           confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
            elif p.get("audio_from") is not None and p["audio_from"] >= len(video_assets):
                eng.decide(subject="video.grid", type="BLOCK", decision=f"BLOCK: audio_from references input index {p['audio_from']}, only {len(video_assets)} input(s) given",
                           reason="audio_from must name one of the given inputs; an out-of-range index is never guessed at",
                           confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", requirements=req)
            else:
                concat_ok = True   # PROGRAMME now exists, built by grid instead of concat/switch -- every concat_ok-gated block below applies just the same
                eng.decide(subject="video.grid", type="TRANSFORM", decision=f"grid {' + '.join(a.id for a in video_assets)} → {PROGRAMME} ({p['cols']}x{p['rows']})",
                           reason=f"user asked to composite the inputs into a {p['cols']}x{p['rows']} grid ({req[0].source})",
                           confidence=1.0, evidence=ev, risk=OPERATIONS["video.grid"]["risk"], approval=approval_for("video.grid", explicit=req[0]), provenance="USER",
                           params={"asset_id": PROGRAMME, "inputs": [a.id for a in video_assets], **p}, requirements=req, serves_intent=None)
                cap_block("video_grid", "capability.video_grid")
    # ---- explicit trim (ADR-062): the user's in / out range on the one input. It narrows that input's video.trim (silence decisions
    # still apply inside it); never clamped to the duration, never spread over several inputs by guessing which one was meant
    if TRIM_OP in edits:
        req = edits[TRIM_OP]["requirements"]
        p = edits[TRIM_OP]["params"]
        ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
        a0 = analysis.assets[0] if len(analysis.assets) == 1 else None
        dur0 = float((a0.technical.get("duration") or 0.0) if a0 is not None else 0.0)
        why = (f"{TRIM_KEY} names one in / out range and this plan has {len(analysis.assets)} inputs: which one it is meant for is not guessed" if a0 is None
               else f"{a0.id} has no video stream; {TRIM_KEY} is a video operation (unsupported input, not guessed)" if not a0.technical.get("video")
               else f"{TRIM_KEY} ends at {p['end']:g}s, after the end of {a0.id} ({dur0:.3f}s): the range is not clamped" if dur0 and p["end"] > dur0 + 0.001
               else None)
        if why is not None:
            eng.decide(subject=TRIM_OP, type="BLOCK", decision=f"BLOCK: {TRIM_KEY} {p['start']:g}-{p['end']:g}s", reason=why, confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK",
                       provenance="USER", params={"asset_id": a0.id if a0 is not None else None, **p}, requirements=req)
        else:
            eng.decide(subject=TRIM_OP, type="TRANSFORM", decision=f"video.trim on {a0.id}: keep {p['start']:.3f}-{p['end']:.3f}s",
                       reason=f"user asked for this in / out range ({req[0].source}); cut frame-accurately at the times given, before every other edit"
                       + "; silence decisions on the input apply inside it",
                       confidence=1.0, evidence=ev, risk="MEDIUM", approval=approval_for(TRIM_OP, explicit=req[0]), provenance="USER",
                       params={"asset_id": a0.id, **p}, requirements=req, serves_intent=None)
            cap_block(TRIM_SKILL, f"capability.{TRIM_SKILL}")
    # ---- approved cut proposals (ADR-099): the spans of `edit.condense` the user approved by id, cut out of the one source they were measured on
    if CONDENSE_OP in edits:
        decide_condense(eng, edits[CONDENSE_OP], analysis, approval_for, probe_ids_of, cap_block)
    # ---- retake candidates (ADR-160): video-editing-skill propose's candidates, one CONFIRM decision each, the quoted words in it
    if RETAKES_OP in edits:
        decide_retakes(eng, edits[RETAKES_OP], analysis, approval_for, probe_ids_of, cap_block, CONDENSE_SKILL)
    # ---- editing by transcript (ADR-123): the user's selection, placed by transcription-skill select and video-editing-skill ripple
    if TRANSCRIPT_EDIT_OP in edits:
        decide_transcript_edit(eng, edits[TRANSCRIPT_EDIT_OP], analysis, approval_for, probe_ids_of, cap_block, CONDENSE_SKILL)
    # ---- AI-generated inputs (ADR-099): the user's declaration per input, carried to video-editing-skill as sources[].ai_generated
    if AI_OP in edits:
        decide_ai_generated(eng, edits[AI_OP], analysis)
    for asset in analysis.assets:
        if asset.id in excluded:
            continue   # ADR-053: a take that was not picked, or the music bed: not part of the programme, nothing is decided for it
        infs = by_asset.get(asset.id, [])
        dur = asset.technical.get("duration") or 0.0
        # ---- silence trimming
        want_lead = m.get("edit.trim_leading_silence")
        want_tail = m.get("edit.trim_trailing_silence")
        keep_start, keep_end = 0.0, dur
        lead = next((i for i in infs if i.kind == "leading_silence_unwanted"), None)
        tail = next((i for i in infs if i.kind == "trailing_silence_unwanted"), None)
        conflicts = [i for i in infs if i.kind == "speech_silence_conflict"]
        if asset.id in take_picks:
            lead = tail = None   # ADR-053: a pick keeps its speech span (+ handles) as one range; its own decision trims it
        mixed = audio_mix_ok and asset in audio_assets
        if mixed:
            lead = tail = None   # ADR-063: a mixed input keeps its own timeline from 0 s (a cut would move it against the other inputs)

        def disputed(start: float, end: float) -> List[Inference]:
            """Speech / silence conflicts overlapping a trim range: recognised speech inside a 'technical' silence. The trim then
            needs confirmation whatever the policy says (safe side); nothing is corrected."""
            return [c for c in conflicts if c.data["silence"]["start"] < end and c.data["silence"]["end"] > start]

        if lead and want_lead and want_lead.value in (True, "auto"):
            appr = approval_for("silence.leading", explicit=want_lead)
            lead_conf = disputed(0.0, lead.data["end"])
            if lead_conf:
                raise_approval(appr, "CONFIRM", "recognised speech overlaps this silence")
            keep_start = lead.data["end"]
            eng.decide(subject="silence.leading", type="REMOVE", decision=f"trim 0.000-{keep_start:.3f}s",
                       reason=lead.statement + f"; policy silence.leading.approval={appr['setting']['value']}" + ("; recognised speech overlaps this silence, so the trim needs confirmation" if lead_conf else ""),
                       confidence=lead.confidence, evidence=[lead.id] + lead.evidence + [c.id for c in lead_conf], risk="MEDIUM" if lead_conf else "LOW", approval=appr,
                       alternatives=[Alternative("keep", "leave the lead-in untouched", "output keeps the silent seconds").to_dict()],
                       provenance="USER" if want_lead.provenance == "USER" else "INFERRED", params={"asset_id": asset.id, "start": 0.0, "end": keep_start},
                       settings=[resolve_setting(rules, "silence.leading.min_seconds", 1.0), resolve_setting(rules, "silence.margin_seconds", lead.data.get("margin"))],
                       requirements=[want_lead], serves_intent=_serves(intent, "silence.leading"))
        if tail and want_tail and want_tail.value in (True, "auto"):
            appr = approval_for("silence.trailing", explicit=want_tail)
            tail_conf = disputed(tail.data["start"], dur)
            if tail_conf:
                raise_approval(appr, "CONFIRM", "recognised speech overlaps this silence")
            keep_end = tail.data["start"]
            eng.decide(subject="silence.trailing", type="REMOVE", decision=f"trim {keep_end:.3f}-{dur:.3f}s",
                       reason=tail.statement + ("; recognised speech overlaps this silence, so the trim needs confirmation" if tail_conf else ""),
                       confidence=tail.confidence, evidence=[tail.id] + tail.evidence + [c.id for c in tail_conf], risk="MEDIUM" if tail_conf else "LOW", approval=appr,
                       alternatives=[Alternative("keep", "leave the tail untouched").to_dict()],
                       provenance="USER" if want_tail.provenance == "USER" else "INFERRED", params={"asset_id": asset.id, "start": keep_end, "end": dur},
                       settings=[resolve_setting(rules, "silence.margin_seconds", tail.data.get("margin"))],
                       requirements=[want_tail], serves_intent=_serves(intent, "silence.trailing"))
        # ---- speech (recognition evidence): continuity is kept as a fact-backed decision; long internal pauses between speech
        # become removal *candidates*. Approval comes from policy (`silence.internal.approval`, generic / conference: CONFIRM) with a
        # CONFIRM floor: "speech was recognised" ≠ "this pause must go". Who speaks is never part of it.
        activity = next((i for i in infs if i.kind == "speech_activity"), None)
        if activity:
            eng.decide(subject="speech.continuity", type="KEEP", decision=f"keep all {activity.data['intervals']} speech interval(s)", reason=activity.statement + "; recognised speech is never removed by an automatic edit",
                       confidence=activity.confidence, evidence=[activity.id] + activity.evidence, risk="LOW", approval="AUTO", provenance="INFERRED",
                       params={"asset_id": asset.id, "intervals": activity.data["intervals"], "speech_seconds": activity.data["speech_seconds"]})
        removable = [i for i in infs if i.kind == "internal_silence_removable" and asset.id not in take_picks and not mixed]   # a pick's pauses are scored, not cut (ADR-053)
        covered = {(i.data["silence"]["start"], i.data["silence"]["end"]) for i in removable}
        for inf in removable:
            appr = approval_for("silence.internal", floor="CONFIRM")
            eng.decide(subject=f"silence.internal.{inf.data['silence']['start']:.3f}-{inf.data['silence']['end']:.3f}", type="REMOVE",
                       decision=f"remove {inf.data['start']:.3f}-{inf.data['end']:.3f}s (candidate)",
                       reason=inf.statement + f"; policy silence.internal.approval={appr['setting']['value']}: a pause between speech is content-adjacent and needs confirmation",
                       confidence=inf.confidence, evidence=[inf.id] + inf.evidence, risk="MEDIUM", approval=appr,
                       alternatives=[Alternative("keep", "leave the pause untouched", "output keeps the silent seconds").to_dict()], provenance="INFERRED",
                       params={"asset_id": asset.id, "start": inf.data["start"], "end": inf.data["end"], "seconds": inf.data["seconds"]},
                       settings=[{**inf.data["threshold"], "key": "silence.internal.removable_min_seconds", "kind": None if inf.data["threshold"]["provenance"] == "DEFAULT" else rules.effective["silence.internal.removable_min_seconds"].kind,
                                  "rule_id": None if inf.data["threshold"]["provenance"] == "DEFAULT" else rules.effective["silence.internal.removable_min_seconds"].id, "hard": False},
                                 {**inf.data["margin"], "key": "silence.margin_seconds", "kind": None if inf.data["margin"]["provenance"] == "DEFAULT" else rules.effective["silence.margin_seconds"].kind,
                                  "rule_id": None if inf.data["margin"]["provenance"] == "DEFAULT" else rules.effective["silence.margin_seconds"].id, "hard": False}],
                       serves_intent=_serves(intent, "silence.internal."))
        for inf in (i for i in infs if i.kind == "internal_silence_candidate"):
            if (inf.data.get("start"), inf.data.get("end")) in covered:
                continue   # the same pause is a removal candidate above (one decision per pause)
            eng.decide(subject="silence.internal", type="KEEP", decision="keep", reason=inf.statement + "; internal gaps are content-adjacent, removal needs CONFIRM and is not proposed automatically",
                       confidence=inf.confidence, evidence=[inf.id] + inf.evidence, risk="MEDIUM", approval="AUTO", provenance="INFERRED", params={"asset_id": asset.id, **inf.data},
                       settings=[resolve_setting(rules, "silence.internal.approval", APPROVAL_KEYS["silence.internal"][1])])
        for inf in (i for i in infs if i.kind == "speech_silence_conflict"):
            eng.decide(subject=f"silence.conflict.{inf.data['silence']['start']:.3f}-{inf.data['silence']['end']:.3f}", type="KEEP", decision="keep",
                       reason=inf.statement + "; a disputed interval is never edited automatically",
                       confidence=inf.confidence, evidence=[inf.id] + inf.evidence, risk="MEDIUM", approval="AUTO", provenance="INFERRED",
                       params={"asset_id": asset.id, **inf.data["silence"]})
        if keep_start > 0 or keep_end < dur or removable:
            cap_block("audio_cut" if asset in audio_assets else "silence_cleanup", "capability.audio_cut" if asset in audio_assets else "capability.silence_cleanup")
        # ---- loudness
        want_norm = m.get("audio.normalize")
        target = m.get("audio.loudness.target_lufs")
        off = next((i for i in infs if i.kind == "loudness_off_target"), None)
        amb = next((i for i in infs if i.kind == "ambience_not_programme"), None)
        silent = next((i for i in infs if i.kind == "audio_silent"), None)
        loud_obs = [o.id for o in analysis.observations if o.asset_id == asset.id and o.kind == "loudness"]
        loud_measured = [o.id for o in analysis.observations if o.asset_id == asset.id and o.kind == "loudness" and loudness_facts(o.data)["lufs"] is not None]
        tol = resolve_setting(rules, "audio.loudness.tolerance_lu", 2.0)
        if want_norm and want_norm.value in (True, "auto") and target is not None and not asset.technical.get("audio"):
            eng.decide(subject="audio.loudness", type="SKIP", decision="skip", reason=f"{asset.id} has no audio stream; loudness normalization needs one (unsupported input, not guessed)",
                       confidence=1.0, evidence=[target.id] + probe_ids_of([asset.id]), risk="LOW", approval="AUTO", provenance="USER" if want_norm.provenance == "USER" else target.provenance,
                       params={"asset_id": asset.id}, requirements=[want_norm, target], serves_intent=_serves(intent, "audio.loudness"))
        elif want_norm and want_norm.value in (True, "auto") and target is not None and asset.technical.get("audio"):
            if silent:
                eng.decide(subject="audio.loudness", type="SKIP", decision="skip", reason=silent.statement, confidence=silent.confidence, evidence=[silent.id] + silent.evidence, risk="LOW", approval="AUTO",
                           provenance="INFERRED", requirements=[want_norm, target], serves_intent=_serves(intent, "audio.loudness"))
            elif amb and want_norm.provenance != "USER":
                eng.decide(subject="audio.loudness", type="SKIP", decision="skip", reason=amb.statement, confidence=amb.confidence, evidence=[amb.id] + amb.evidence, risk="MEDIUM", approval="AUTO",
                           alternatives=[Alternative(f"normalize to {target.value:g} LUFS", "force normalisation", "raises noise floor").to_dict()], provenance="INFERRED",
                           requirements=[want_norm, target], serves_intent=_serves(intent, "audio.loudness"))
            elif concat_ok or (audio_programme_ok and asset in audio_assets):
                pass   # the joined programme is normalised once (decision below); a per-input normalisation would be undone by the join
            elif off or want_norm.provenance == "USER":
                tp = m.get("audio.loudness.true_peak")
                ev = ([off.id] + off.evidence) if off else [target.id] + loud_obs
                on_audio_path = asset in audio_assets
                extra = ({"tolerance_lu": float(tol["value"])} | ({"sample_rate": audio["sample_rate"]} if audio.get("sample_rate") else {})) if on_audio_path else {}
                eng.decide(subject="audio.loudness", type="TRANSFORM", decision=f"normalize to {float(target.value):g} LUFS / {float(tp.value) if tp else -1:g} dBTP",
                           reason=(off.statement if off else "user asked for normalisation") + f"; target from {target.provenance.lower()} ({target.source})" + ("; audio production path: the Skill re-measures its output against the tolerance" if on_audio_path else ""),
                           confidence=off.confidence if off else 1.0, evidence=ev + ([r.id for r in audio["requirements"]] if on_audio_path else []), risk="LOW", approval=approval_for("audio.loudness"),
                           provenance="USER" if want_norm.provenance == "USER" else target.provenance,
                           params={"asset_id": asset.id, "target_lufs": float(target.value), "true_peak": float(tp.value) if tp else -1.0, **extra},
                           settings=[tol], requirements=[want_norm, target] + ([tp] if tp else []) + (audio["requirements"] if on_audio_path else []), serves_intent=_serves(intent, "audio.loudness"))
                cap_block("audio_normalize" if on_audio_path else "loudness_normalization", "capability.audio_normalize" if on_audio_path else "capability.loudness_normalization")
            elif loud_measured:   # a real integrated-loudness figure, within tolerance (no loudness_off_target inference)
                eng.decide(subject="audio.loudness", type="KEEP", decision="keep", reason=f"measured loudness within tolerance of {float(target.value):g} LUFS", confidence=0.95,
                           evidence=loud_measured, risk="LOW", approval="AUTO", provenance="OBSERVED", settings=[tol], requirements=[want_norm, target], serves_intent=_serves(intent, "audio.loudness"))
            elif loud_obs:   # a loudness observation without a figure in it is never claimed as "within tolerance" (ADR-048)
                eng.decide(subject="audio.loudness", type="KEEP", decision="keep", reason="loudness could not be read from the measurement; not normalised -- re-measure before delivery",
                           confidence=0.3, evidence=loud_obs, risk="MEDIUM", approval="CONFIRM", provenance="OBSERVED", settings=[tol], requirements=[want_norm, target],
                           serves_intent=_serves(intent, "audio.loudness"))
        # ---- VFR / HDR facts that change tool behaviour are surfaced as decisions too
        v = (asset.technical.get("video") or {})
        probe_ids = [o.id for o in analysis.observations if o.asset_id == asset.id and o.kind in ("media_probe", "probe")]
        if v.get("variable_frame_rate_suspected"):
            eng.decide(subject="video.vfr", type="TRANSFORM", decision="frame-accurate cuts, conform to CFR", reason="probe reports variable frame rate; lossless (stream-copy) cuts are unreliable, so trims are compiled as frame-accurate",
                       confidence=0.9, evidence=probe_ids, risk="LOW", approval=approval_for("video.vfr"), provenance="OBSERVED")
        if v.get("hdr"):
            eng.decide(subject="video.hdr", type="KEEP", decision=f"keep HDR ({v.get('hdr_format')}) through intermediates; SDR presets warn", reason="probe reports HDR; intermediates keep HDR on re-encode, platform presets output SDR without tone mapping",
                       confidence=0.9, evidence=probe_ids, risk="MEDIUM", approval=approval_for("video.hdr"), provenance="OBSERVED",
                       alternatives=[Alternative("tone-map to SDR first", "correct colours on SDR-only platforms", "one extra re-encode").to_dict()])
    # ---- loudness of the concat programme (one decision for the joined output; evidence: every input's measurement)
    if concat_ok:
        want_norm = m.get("audio.normalize")
        target = m.get("audio.loudness.target_lufs")
        offs = [i for i in inferences if i.kind == "loudness_off_target" and i.asset_id in {a.id for a in video_assets}]
        loud_obs = [o.id for o in analysis.observations if o.kind == "loudness" and o.asset_id in {a.id for a in video_assets}]
        if want_norm and want_norm.value in (True, "auto") and target is not None and all(a.technical.get("audio") for a in video_assets) and (offs or want_norm.provenance == "USER") and (loud_obs or offs):
            tp = m.get("audio.loudness.true_peak")
            eng.decide(subject="audio.loudness", type="TRANSFORM", decision=f"normalize {PROGRAMME} to {float(target.value):g} LUFS / {float(tp.value) if tp else -1:g} dBTP",
                       reason=("; ".join(i.statement for i in offs) if offs else "user asked for normalisation") + f"; applied once to the joined programme; target from {target.provenance.lower()} ({target.source})",
                       confidence=min(i.confidence for i in offs) if offs else 1.0, evidence=[i.id for i in offs] + [e for i in offs for e in i.evidence] + loud_obs, risk="LOW",
                       approval=approval_for("audio.loudness"), provenance="USER" if want_norm.provenance == "USER" else target.provenance,
                       params={"asset_id": PROGRAMME, "target_lufs": float(target.value), "true_peak": float(tp.value) if tp else -1.0},
                       settings=[resolve_setting(rules, "audio.loudness.tolerance_lu", 2.0)], requirements=[want_norm, target] + ([tp] if tp else []), serves_intent=_serves(intent, "audio.loudness"))
            cap_block("loudness_normalization", "capability.loudness_normalization")
    # ---- audio production operations on the audio programme (concat) or on each audio subject (ADR-030)
    if audio["production"] and audio_assets:
        sw = m[AUDIO_SWITCH]
        a_ev = [r.id for r in audio["requirements"]]
        if audio_programme_ok:
            want_norm, target = m.get("audio.normalize"), m.get("audio.loudness.target_lufs")
            offs = [i for i in inferences if i.kind == "loudness_off_target" and i.asset_id in {a.id for a in audio_assets}]
            loud_obs = [o.id for o in analysis.observations if o.kind == "loudness" and o.asset_id in {a.id for a in audio_assets}]
            if want_norm and want_norm.value in (True, "auto") and target is not None and (offs or want_norm.provenance == "USER") and (loud_obs or offs):
                tp = m.get("audio.loudness.true_peak")
                tol = resolve_setting(rules, "audio.loudness.tolerance_lu", 2.0)
                eng.decide(subject="audio.loudness", type="TRANSFORM", decision=f"normalize {PROGRAMME_AUDIO} to {float(target.value):g} LUFS / {float(tp.value) if tp else -1:g} dBTP",
                           reason=("; ".join(i.statement for i in offs) if offs else "user asked for normalisation") + f"; applied once to the audio programme (the join or the mix); target from {target.provenance.lower()} ({target.source})",
                           confidence=min(i.confidence for i in offs) if offs else 1.0, evidence=[i.id for i in offs] + [e for i in offs for e in i.evidence] + loud_obs + a_ev, risk="LOW",
                           approval=approval_for("audio.loudness"), provenance="USER" if want_norm.provenance == "USER" else target.provenance,
                           params={"asset_id": PROGRAMME_AUDIO, "target_lufs": float(target.value), "true_peak": float(tp.value) if tp else -1.0, "tolerance_lu": float(tol["value"]),
                                   **({"sample_rate": audio["sample_rate"]} if audio.get("sample_rate") else {})},
                           settings=[tol], requirements=[want_norm, target] + ([tp] if tp else []) + audio["requirements"], serves_intent=_serves(intent, "audio.loudness"))
                cap_block("audio_normalize", "capability.audio_normalize")
        a_subjects = [(PROGRAMME_AUDIO, [a.id for a in audio_assets])] if audio_programme_ok else [(a.id, [a.id]) for a in audio_assets]
        normalised = {d.params.get("asset_id") for d in decs if d.subject == "audio.loudness" and d.type == "TRANSFORM"}
        for subject, sources in a_subjects:
            src = [a for a in analysis.assets if a.id in sources]
            ev = a_ev + probe_ids_of(sources)
            planned_ops: List[str] = []
            if audio.get("gain") is not None:
                eng.decide(subject="audio.gain", type="TRANSFORM", decision=f"gain {audio['gain']:+g} dB on {subject}", reason=f"user asked for a fixed gain ({sw.source})", confidence=1.0, evidence=ev,
                           risk=AUDIO_OPERATIONS["audio.gain"]["risk"], approval=approval_for("audio.gain", explicit=m["audio.gain"]), provenance="USER",
                           params={"asset_id": subject, "gain_db": audio["gain"]}, requirements=audio["requirements"], serves_intent=None)
                planned_ops.append("audio_gain")
            if audio.get("voice_cleanup") is not None:   # ADR-068: VOICE_CLEANUP's one typed level, first in the chain
                lvl = audio["voice_cleanup"]["level"]
                eng.decide(subject="audio.voice_cleanup", type="TRANSFORM", decision=f"voice clean-up ({lvl}) on {subject}",
                           reason=f"user asked for speech clean-up ({sw.source}); the engine's {lvl} speech chain runs first, on the raw signal"
                           + ("" if lvl == "medium" else "; this level needs engine release 1.13+ (an older engine runs medium only and the Skill refuses the step)"),
                           confidence=1.0, evidence=ev, risk=AUDIO_OPERATIONS["audio.voice_cleanup"]["risk"],
                           approval=approval_for("audio.voice_cleanup", explicit=m["audio.voice_cleanup"]), provenance="USER",
                           params={"asset_id": subject, "level": lvl}, requirements=audio["requirements"], serves_intent=None)
                planned_ops.append("audio_voice_cleanup")
            if audio.get("noise_reduction") is not None:   # ADR-063: NOISE_REDUCTION's own parameters, by name
                nr = audio["noise_reduction"]
                eng.decide(subject="audio.noise_reduction", type="TRANSFORM", decision=f"noise reduction ({nr['mode']}, {nr['strength_db']:g} dB) on {subject}",
                           reason=f"user asked for noise reduction ({sw.source}); the Skill's FFT denoiser removes a {nr['strength_db']:g} dB noise floor, before every other audio operation",
                           confidence=1.0, evidence=ev, risk=AUDIO_OPERATIONS["audio.noise_reduction"]["risk"],
                           approval=approval_for("audio.noise_reduction", explicit=m["audio.noise_reduction.strength_db"]), provenance="USER",
                           params={"asset_id": subject, **nr}, requirements=audio["requirements"], serves_intent=None)
                planned_ops.append("audio_noise_reduction")
            if audio.get("channels"):
                chans = [c for c in (audio_channels(a.technical) for a in src) if c is not None]
                ch: Optional[int] = max(chans) if chans and len(chans) == len(src) else None   # a concat programme carries the widest input's layout (Skill contract)
                op_type, why = channel_operation(audio["channels"], ch)
                if op_type == "BLOCK":
                    eng.decide(subject="audio.channels", type="BLOCK", decision=f"BLOCK: {audio['channels']} on {subject}", reason=why + "; a channel layout the Skill cannot produce is never guessed",
                               confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject, "layout": audio["channels"]}, requirements=audio["requirements"])
                elif op_type is None:
                    eng.decide(subject="audio.channels", type="KEEP", decision=f"keep {audio['channels']} on {subject}", reason=why + " (probe); no operation needed", confidence=1.0, evidence=ev,
                               risk="LOW", approval="AUTO", provenance="OBSERVED", params={"asset_id": subject, "layout": audio["channels"], "channels": ch}, requirements=audio["requirements"])
                else:
                    eng.decide(subject="audio.channels", type="TRANSFORM", decision=f"{op_type} on {subject}: {why}", reason=f"user asked for {audio['channels']} ({sw.source}); the probe reports {ch} channel(s)",
                               confidence=1.0, evidence=ev, risk=AUDIO_OPERATIONS[op_type]["risk"], approval=approval_for("audio.channels", explicit=m["audio.channels"]), provenance="USER",
                               params={"asset_id": subject, "layout": audio["channels"], "operation": op_type, "channels": ch}, requirements=audio["requirements"], serves_intent=None)
                    planned_ops.append(AUDIO_OPERATIONS[op_type]["skill"])
            if audio.get("dynamics") is not None:   # ADR-063: DYNAMICS' stages (gate → compressor → limiter, the Skill's order), unset fields keep ffmpeg's defaults
                dyn = audio["dynamics"]
                words = "; ".join(f"{st} " + (", ".join(f"{k}={v:g}" for k, v in dyn[st].items()) or "defaults") for st in ("gate", "compressor", "limiter") if st in dyn)
                eng.decide(subject="audio.dynamics", type="TRANSFORM", decision=f"dynamics on {subject}: {words}",
                           reason=f"user asked for dynamics processing ({sw.source}); applied after gain and channel layout, before the fades and the loudness normalisation",
                           confidence=1.0, evidence=ev, risk=AUDIO_OPERATIONS["audio.dynamics"]["risk"],
                           approval=approval_for("audio.dynamics", explicit=m[audio["dynamics_keys"][0]]), provenance="USER",
                           params={"asset_id": subject, **dyn}, requirements=audio["requirements"], serves_intent=None)
                planned_ops.append("audio_dynamics")
            for key in ("fade_in", "fade_out"):
                if audio.get(key) is not None:
                    eng.decide(subject=f"audio.{key}", type="TRANSFORM", decision=f"{key.replace('_', ' ')} {audio[key]:g}s on {subject}", reason=f"user asked for a {key.replace('_', ' ')} ({sw.source})",
                               confidence=1.0, evidence=ev, risk="LOW", approval=approval_for(f"audio.{key}", explicit=m[f"audio.{key}"]), provenance="USER",
                               params={"asset_id": subject, "duration": audio[key]}, requirements=audio["requirements"], serves_intent=None)
                    planned_ops.append(f"audio_{key}")
            if audio.get("sample_rate") and subject not in normalised:
                eng.decide(subject="audio.sample_rate", type="BLOCK", decision=f"BLOCK: resample to {audio['sample_rate']} Hz on {subject}",
                           reason="the Skill has no standalone resample; a sample rate is only applied by a loudness normalisation, and none was decided for this subject",
                           confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject, "sample_rate": audio["sample_rate"]}, requirements=audio["requirements"])
            for a in src:
                if has_video(a.technical):
                    # the switch enables the path; it is not the confirmation of the extraction. Only the dedicated `audio.extract=true` requirement
                    # is "the user asked for exactly this" (ADR-033) — the generic switch is never passed as `explicit`
                    extract_req = m["audio.extract"] if audio.get("extract") else None
                    eng.decide(subject="audio.extract", type="TRANSFORM", decision=f"deliver the audio track of {a.id} only",
                               reason=f"audio production was asked for ({sw.source}); the picture is not delivered on this path"
                               + (f"; the user confirmed the extraction up front (audio.extract from {extract_req.source})" if extract_req is not None else "; delivering audio only needs confirmation"),
                               confidence=1.0, evidence=a_ev + probe_ids_of([a.id]), risk="MEDIUM", approval=approval_for("audio.extract", explicit=extract_req), provenance="USER",
                               params={"asset_id": a.id}, requirements=audio["requirements"], serves_intent=None)
            cut_planned = any(d.subject in ("silence.leading", "silence.trailing") or (d.subject.startswith("silence.internal.") and d.decision.startswith("remove"))
                              or (d.subject in ("audio.filler_remove",) + tuple(VOICE_OPERATIONS) and d.type == "TRANSFORM") for d in decs if d.params.get("asset_id") in sources and d.status != "REJECTED")
            if not planned_ops and subject not in normalised and not cut_planned and not audio_programme_ok and any(has_video(a.technical) for a in src):
                eng.decide(subject="audio.production", type="BLOCK", decision=f"BLOCK: nothing to do on the audio path for {subject}",
                           reason="a video container on the audio path needs at least one audio operation (cut / filler removal / voice enhancement / normalise / voice clean-up / noise reduction / gain / channels / dynamics / fade); none was decided", confidence=1.0,
                           evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject}, requirements=audio["requirements"])
            for sk in planned_ops:
                cap_block(sk, f"capability.{sk}")
    # ---- single-source editing operations on the programme (concat) or on each video asset, in the fixed order
    if "video.fit" in edits and "video.fill" in edits:
        req = edits["video.fit"]["requirements"] + edits["video.fill"]["requirements"]
        eng.decide(subject="video.fit", type="BLOCK", decision="BLOCK: fit and fill both requested", reason="edit.fit (letterbox) and edit.fill (crop) contradict each other; a conflicting request is never resolved by guessing",
                   confidence=1.0, evidence=[r.id for r in req], risk="HIGH", approval="BLOCK", provenance="USER", params={"ops": ["video.fit", "video.fill"]}, requirements=req)
        edits = {k: v for k, v in edits.items() if k not in ("video.fit", "video.fill")}
    subjects = [(PROGRAMME, [a.id for a in video_assets])] if concat_ok else [(a.id, [a.id]) for a in analysis.assets if a.id not in excluded]
    # ---- measured black bars (ADR-060): a CONFIRM proposal of video.crop with the measured rectangle, on an input that is its own subject
    decide_crop(eng, analysis, subjects, edits, "a programme of several inputs" if concat_ok or takes is not None else "the audio production path" if audio["production"] else None,
                approval_for, probe_ids_of, cap_block)
    # ---- blur faces (ADR-090): detection-skill's face tracks → a CONFIRM video.redact_faces on each video input (or a handoff / BLOCK)
    decide_faces(eng, m, analysis, approval_for, probe_ids_of, cap_missing, cap_block)
    # ---- the editor's timeline read back (ADR-098): a CONFIRM cut per source whose kept ranges the editor changed (nle-bridge diff observation)
    decide_editor_cut(eng, analysis, subjects, bool(audio["production"]), approval_for, probe_ids_of)
    for op in SINGLE_SOURCE_ORDER:
        if op not in edits:
            continue
        req = edits[op]["requirements"]
        p = edits[op]["params"]
        for subject, sources in subjects:
            src = [a for a in analysis.assets if a.id in sources]
            ev = [r.id for r in req] + probe_ids_of(sources)
            if not all(a.technical.get("video") for a in src):
                eng.decide(subject=op, type="BLOCK", decision=f"BLOCK: {op} on {subject} (no video stream)", reason=f"{subject} has no video stream; {op} is a video operation (unsupported input, not guessed)",
                           confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject}, requirements=req)
                continue
            words = ", ".join(f"{k}={v}" for k, v in p.items() if k not in ("image", "prepare")) or "defaults"
            prep = p.get("prepare")   # ADR-077: the overlay image prepared by imagemagick-skill first (part of this decision: same request, same approval)
            eng.decide(subject=op, type="TRANSFORM", decision=f"{op} on {subject}: {words}" + (f" (image {Path(p['image']).name}" + (f", {describe_prepare(prep)} first" if prep else "") + ")"
                                                                                            if op == "video.overlay" else ""),
                       reason=f"user asked for {op} ({req[0].source}); applied to {'the joined programme' if subject == PROGRAMME else 'the input'} after the trims"
                              + (f"; the image is prepared by {IMAGE_PACKAGE} into a new file beforehand (the user's file is never written)" if prep else ""),
                       confidence=1.0, evidence=ev, risk=OPERATIONS[op]["risk"], approval=approval_for(op, explicit=req[0]), provenance="USER",
                       params={"asset_id": subject, **p}, requirements=req, serves_intent=None)
        cap_block(OPERATIONS[op]["skill"], f"capability.{OPERATIONS[op]['skill']}")
        if op == "video.overlay" and p.get("prepare"):   # ADR-077: without imagemagick-skill each preparation step is handed off (ADR-051)
            for sk, _tool, _params in prepare_chain(p["prepare"]):
                cap_block(sk, f"capability.{sk}")
    # ---- punch-in on the face at a share of the cuts (ADR-179, the YouTube pass): the face boxes measured on each input, the zoom ranges made by the planner
    if not audio["production"]:
        decide_punch_in(eng, m, subjects, analysis, approval_for, probe_ids_of, cap_block, edits, punch_why)
    # ---- measured motion graphics (ADR-093): one Remotion composition over the edited picture of each video subject (never on the audio path)
    if not audio["production"]:
        decide_remotion(eng, m, subjects, analysis, approval_for, probe_ids_of, cap_block)
        decide_sfx(eng, m, subjects, analysis, approval_for, probe_ids_of, cap_block)   # ADR-177: after the picture's edits, with Remotion's emphasis
    # ---- finishing (ADR-031 / ADR-032): subtitles, colour, motion graphics, thumbnail, QC gate — on the programme or each asset, after the edits
    def has_edit(subject: str) -> bool:
        srcs = [a.id for a in video_assets] if subject == PROGRAMME else [subject]
        return concat_ok or any(d.type in ("TRANSFORM", "REMOVE") and d.status != "REJECTED" and (d.subject in OPERATIONS or d.subject == TRIM_OP) and d.params.get("asset_id") == subject for d in decs) \
            or any(d.type == "REMOVE" and d.status != "REJECTED" and d.subject.startswith("silence.") and d.params.get("asset_id") in srcs for d in decs) \
            or any(d.type == "TRANSFORM" and d.status != "REJECTED" and d.subject == EDITOR_CUT_SUBJECT and d.params.get("asset_id") in srcs for d in decs)
    # ---- dubbing (ADR-085): the user's translated cues spoken over the subject's picture after its edits (dubbing-skill DUB), always CONFIRM
    decide_dub(eng, m, analysis, subjects, caps, approval_for, probe_ids_of, cap_block)
    decide_finishing(eng, m, analysis, rules, caps, cap_block, approval_for, probe_ids_of, subjects, bool(audio["production"]), has_edit)
    # ---- a still joined before / after the finished picture (ADR-070): after finishing (whose subtitle decisions it must not contradict) and
    # before the timeline export, which names it among what a cut list does not carry (like every other TRANSFORM it cannot express)
    if IMAGE_INSERT_OP in edits:
        decide_image_insert(eng, decs, m, analysis, subjects, edits[IMAGE_INSERT_OP], bool(audio["production"]), approval_for, probe_ids_of, cap_block)
    # ---- timeline export (ADR-052): the cut list of each video subject as an editor timeline
    decide_timeline(eng, m, analysis, decs, subjects, bool(audio["production"]), cap_block, approval_for, probe_ids_of)
    # ---- the timeline handed to an NLE through nle-bridge (ADR-089): it reads the timeline record above, so it comes after it
    decide_nle(eng, m, decs, subjects, approval_for, probe_ids_of, cap_block)
    # ---- ecosystem jobs this agent hands off (ADR-057): the ask is recorded and BLOCKED with a handoff, never dropped or done here
    decide_jobs(eng, m, [a.id for a in analysis.assets], probe_ids_of)
    # ---- measurements an explicit requirement asks for that cannot run here (ADR-086): recorded and BLOCKED with a handoff, never dropped
    decide_measurement_handoffs(eng, m, analysis, probe_ids_of, cap_missing)
    # ---- the slide timeline an explicit requirement asks for (ADR-091): handed off when it cannot run here, BLOCKED with slide-sync's code when it failed
    decide_slides(eng, m, analysis, probe_ids_of, cap_missing)
    # ---- a document that goes out with the video, verified by artifacts-skill (ADR-095): a read-only measurement QA gates on
    decide_documents(eng, m, approval_for, cap_block)
    # ---- delivery
    targets = m.get("delivery.targets")
    platform_req = m.get("delivery.platform")   # a named-platform hint in the request text (agent/requirements.py's KEYWORDS, e.g. "upload this to youtube")
    target_list = list(targets.value) if targets else []
    platform_targets: set = set()
    if platform_req and target_list and not any(t.get("preset") for t in target_list):
        # the profile's own targets are generic (no preset chosen yet): the platform named in the request
        # text picks the export preset instead of the request silently doing nothing — the platform name
        # is the preset name for every platform this keyword pass currently recognises (just "youtube")
        target_list = [dict(t, preset=platform_req.value, platform=platform_req.value) for t in target_list]
        platform_targets = {t["id"] for t in target_list}
    for t in target_list:
        if t.get("preset"):
            plat_ev = [platform_req.id] if t["id"] in platform_targets else []
            eng.decide(subject=f"delivery.{t['id']}", type="DELIVER", decision=f"export preset '{t['preset']}', check platform '{t.get('platform', 'custom')}'",
                       reason=(f"the request named the platform \"{t['preset']}\" for delivery" if t["id"] in platform_targets else
                               f"delivery target from {targets.provenance.lower()} ({targets.source})") + "; codec/container follow the preset (format-level, mechanical)",
                       confidence=1.0, evidence=[targets.id] + plat_ev, risk="LOW", approval=approval_for("delivery.export"),
                       provenance=platform_req.provenance if t["id"] in platform_targets else targets.provenance, params=dict(t),
                       requirements=([targets, platform_req] if t["id"] in platform_targets else [targets]), serves_intent=_serves(intent, f"delivery.{t['id']}"))
            cap_block("delivery_export", f"capability.delivery_export.{t['id']}")
        else:
            eng.decide(subject=f"delivery.{t['id']}", type="DELIVER", decision="deliver the processed file without re-encoding to a platform preset",
                       reason="profile target has no preset (generic: keep source format)", confidence=1.0, evidence=[targets.id], risk="LOW", approval="AUTO", provenance=targets.provenance, params=dict(t),
                       requirements=[targets], serves_intent=_serves(intent, f"delivery.{t['id']}"))
    # ---- delivery presets (ADR-162): key-fill / alpha-master / intermediate / aspect-set targets, and a BLOCK naming what this agent cannot make
    from . import delivery_presets as dpresets
    preset_targets = dpresets.decide(eng, m, analysis, approval_for, cap_block, probe_ids_of, lambda subject: _serves(intent, subject))
    target_list += [{k: v for k, v in t.items() if k != "needs_alpha"} for t in preset_targets]
    # ---- publishing (ADR-087): after the QC gate and the delivery targets it names; always CONFIRM, the upload itself a human's separate command
    decide_publish(eng, m, decs, subjects, target_list, approval_for, probe_ids_of, cap_block)
    # ---- word-index plans (ADR-109): `edit.word_cut` + the AI's word ranges → the derived cut on the source (CONFIRM), or the refusal recorded
    decide_word_cut(eng, m, analysis, inferences, approval_for, AI_KIND_PREFIX)
    # ---- semantic deletion (ADR-142): `edit.semantic_delete` + the AI's off-topic / repeated / flubbed cuts → one words.cut decision per cut (CONFIRM at least, protected words never without a request)
    decide_semantic_delete(eng, m, analysis, inferences, approval_for, AI_KIND_PREFIX)
    # ---- the cut points the self-review moved (ADR-144): one CONFIRM decision each, with the measurement that confirms the fault
    decide_cut_nudges(eng, m, analysis, approval_for)
    # ---- chapters from the transcript (ADR-137): `delivery.chapters` + the AI's segment numbers → container chapters (CONFIRM), or why not
    decide_chapters(eng, m, analysis, inferences, approval_for, AI_KIND_PREFIX, cap_block)
    # ---- a set of vertical clips (ADR-138): `shorts.count` + the AI's segment ranges → one `shorts.clip` decision per clip (CONFIRM), or why not
    decide_shorts(eng, m, analysis, inferences, approval_for, AI_KIND_PREFIX)
    # ---- AI recommendations (provenance AI_GENERATED): proposals only. A recommendation that a measured decision already
    # covers becomes extra evidence on that decision (its confidence / risk / approval are untouched). Anything else is a
    # review item: approval from policy (default CONFIRM), risk from the skill registry, never executable by itself.
    for inf in inferences:
        if not inf.kind.startswith(AI_KIND_PREFIX):
            continue
        ai_intent = str(inf.data.get("intent") or inf.kind[len(AI_KIND_PREFIX):])
        if ai_intent in (WORD_CUT_AI_INTENT, SEMANTIC_AI_INTENT, CHAPTERS_AI_INTENT, SHORTS_AI_INTENT):
            continue   # ADR-109: decide_word_cut owns these (a cut, a refusal, or a BLOCK by policy); a recorded one without edit.word_cut is not used
        subjects = INTENT_SUBJECTS.get(ai_intent, ())
        covered_decs = [d for d in decs if d.status != "BLOCKED" and any(d.subject == sub or (sub.endswith(".") and d.subject.startswith(sub)) for sub in subjects)
                        and (d.params.get("asset_id") in (None, inf.asset_id))]
        if covered_decs:
            for d in covered_decs:
                if inf.id not in d.evidence:
                    d.evidence.append(inf.id)
                    d.basis["evidence_classes"] = sorted(set(d.basis.get("evidence_classes", [])) | {"ai"})
            continue
        spec = registry.get(ai_intent) if ai_intent in registry.names() else None
        eng.decide(subject=f"ai.{ai_intent}", type="REVIEW", decision=f"review: AI recommends {ai_intent}",
                   reason=inf.statement + "; no measurement supports automatic execution and AI output is not an execution authority",
                   confidence=inf.confidence, evidence=[inf.id] + inf.evidence, risk=spec.risk_level if spec else "HIGH",
                   approval=approval_for("ai.recommendation"), provenance="AI_GENERATED",
                   params={"asset_id": inf.asset_id, "intent": ai_intent, "executable": False, "ai_params": inf.data.get("params") or {}})
    return decs


def decide_filler_remove(eng: DecisionEngine, audio: Dict[str, Any], m: Dict[str, Requirement], analysis: Any, audio_assets: List[Any], mixed: bool,
                         evidence_of_asset: Any, approval_for: Any, cap_block: Any) -> None:
    """ADR-072: `audio.filler_remove` → one decision per input on the audio path. TRANSFORM (CONFIRM floor: it removes recognised speech)
    when its transcript carries word timestamps for every segment; BLOCK when it would move a mixed input against the others, when
    there is no transcript, or when a segment has no word timestamps (`word_timestamps_missing`: a timing is never guessed); KEEP when
    nothing was recognised. Which words are fillers is matched by the Skill against the lexicon the user chose."""
    fr = audio["filler_remove"]
    reqs = [m[k] for k in audio["filler_remove_keys"]]
    lex = fr["lexicon"]
    lex_words = "+".join(lex.get("presets") or []) + (f"{'+' if lex.get('presets') else ''}{len(lex['words'])} word(s)" if lex.get("words") else "") + (f", keeping {len(lex['keep'])}" if lex.get("keep") else "")
    for a in audio_assets:
        ev = evidence_of_asset(a.id)
        base = {"asset_id": a.id, "lexicon": lex, **{k: fr[k] for k in ("pad", "merge_gap", "declick_ms") if k in fr}}
        trs = [o for o in analysis.observations if o.kind == "transcript" and o.asset_id == a.id]
        words: List[Dict[str, Any]] = []
        why, reason_code = None, None
        if mixed:
            why, reason_code = "a mixed input keeps its own timeline from 0 s; removing words from it would move it against the other inputs", "mixed_input"
        elif not trs:
            why, reason_code = "no transcript of this input (speech recognition did not run or failed): FILLER_REMOVE cuts only at recognised word timings", "no_transcript"
        else:
            got, untimed, problem = transcript_words((trs[0].data or {}).get("segments") or [])
            if problem:
                why, reason_code = problem + "; the Skill takes only timed, printable words", "word_invalid"
            elif untimed:
                why, reason_code = (f"{len(untimed)} transcript segment(s) carry no word timestamps ({', '.join(untimed[:5])}{'...' if len(untimed) > 5 else ''}): "
                                    "a filler is removed only where a recognised word's own times say it is (transcribe with word timestamps)"), "word_timestamps_missing"
            elif len(got or []) > FILLER_MAX_WORDS:
                why, reason_code = f"{len(got or [])} words: more than the Skill takes in one request ({FILLER_MAX_WORDS})", "too_many_words"
            words = got or []
        if why is not None:
            eng.decide(subject="audio.filler_remove", type="BLOCK", decision=f"BLOCK: filler removal on {a.id}", reason=why, confidence=1.0, evidence=ev + [o.id for o in trs[:1]],
                       risk="HIGH", approval="BLOCK", provenance="USER", params={**base, "reason": reason_code}, requirements=reqs)
            continue
        if not words:
            eng.decide(subject="audio.filler_remove", type="KEEP", decision=f"keep {a.id}: no word recognised", reason="the transcript has no words, so there is no filler to remove",
                       confidence=1.0, evidence=ev + [trs[0].id], risk="LOW", approval="AUTO", provenance="OBSERVED", params={**base, "transcript_id": trs[0].id, "word_count": 0},
                       requirements=reqs)
            continue
        eng.decide(subject="audio.filler_remove", type="TRANSFORM", decision=f"remove filler words ({lex_words}) from {a.id}",
                   reason=f"user asked for filler removal ({reqs[0].source}); the Skill removes the words of the transcript ({len(words)} timed word(s)) that match the chosen lexicon, "
                          "at their recognised times, after this input's silence cut; what is matched is known only when the Skill runs, so the planned length is an upper bound; "
                          "removing recognised speech always needs confirmation",
                   confidence=1.0, evidence=ev + [trs[0].id], risk=AUDIO_OPERATIONS["audio.filler_remove"]["risk"], approval=approval_for("audio.filler_remove", floor="CONFIRM"),
                   provenance="USER", params={**base, "transcript_id": trs[0].id, "word_count": len(words)}, requirements=reqs, serves_intent=None)
        cap_block("audio_filler_remove", "capability.audio_filler_remove")
