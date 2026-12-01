"""Deterministic production planner: Decisions (with their event / observation evidence) → ProductionPlan (what to
produce, in which order, on which inputs, with which registry-selected skill / tool) + IR sections (the execution
contract the compiler lowers). The planner never emits tool arguments, never executes, never takes tool ids from anyone
but the registry map it is given (ADR-021)."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from ..media.analyzer import AnalysisResult
from ..models import Decision, Inference, now_iso
from .audio import (AUDIO_ORDER, OPERATIONS as AUDIO_OPERATIONS, PROGRAMME_AUDIO, PROGRAMME_OPS as AUDIO_PROGRAMME_OPS, concat_segments as audio_concat_segments, cut_ranges, has_video,
                    ir_audio_operation, is_audio_capable, kept_after_cut, mix_segments, transcript_words, words_after_cut)
from .editing import (PUNCH_IN_OP, AI_OP, CONDENSE_KEEP_LABEL, CONDENSE_OP, CONDENSE_SKILL, CUT_SKILL, subtract_spans,
                      IMAGE_INSERT_OP, IMAGE_INSERT_SKILL, IMAGE_JOIN_SKILL, OPERATIONS, PROGRAMME, SINGLE_SOURCE_ORDER, TRIM_OP, TRIM_SKILL, concat_fps, concat_segments, input_rate, ir_operation, programme_rate,
                      kept_duration)
from .image_insert import still_frame
from .punch_in_pass import plan_ranges as plan_punch_in_ranges
from .youtube_pass import refine_punch_in
from .sfx import CUES_SKILL as SFX_CUES_SKILL, EXTRACT_SKILL as SFX_EXTRACT_SKILL, MIX_SKILL as SFX_MIX_SKILL, MAX_CHUNKS as SFX_MAX_CHUNKS, SUBJECT as SFX_SUBJECT, chunks_of as sfx_chunks, events_of as sfx_events, ir_sfx
from .remotion import DATA_KEYS as REMOTION_DATA_KEYS, LAYERS_SCHEMA as REMOTION_LAYERS_SCHEMA, PARAMS as REMOTION_PARAMS, SKILL as REMOTION_SKILL, SUBJECT as REMOTION_SUBJECT, delivered_words
from .html_layer import PARAMS as HTML_LAYER_PARAMS, SKILL as HTML_LAYER_SKILL, SUBJECT as HTML_LAYER_SUBJECT, layer_id as html_layer_id
from .documents import SKILL as DOCUMENT_SKILL, SUBJECT as DOCUMENT_SUBJECT
from .bgm import BGM_INPUT, BGM_OUTPUT, SUBJECT as BGM_SUBJECT, ir_bgm, skill_of as bgm_skill_of
from .faces import BLUR_SKILL as FACE_BLUR_SKILL, COMPOSITE_SKILL as FACE_COMPOSITE_SKILL, SEGMENT_SKILL as FACE_SEGMENT_SKILL, SUBJECT as FACE_SUBJECT, ir_redact_faces
from .finishing import GRAPHICS_LAYERS_SCHEMA
from .finishing import (COLOR_OPERATIONS, COLOR_ORDER, ELEMENT_TYPES, GRAPHICS_SKILL, THUMBNAIL_FRAME_SKILL, THUMBNAIL_SKILLS, ir_color_operation,
                        ir_graphics_render, ir_thumbnail, picture_size, thumbnail_layout)
from .thumbnail_features import PRESETS, choose_ranked_frame, faces_on_picture, inside_keep
from .handoffs import JOB_PREFIX
from .production_plan import PLANNER_ID, ProductionPlan, ProductionStep
from .qc import QC_SKILL, rules_for_subject, sidecar_rules
from .subtitles import (BURN_SKILL, GENERATE_SKILL, MUX_SKILL, QC_FORMATS, annotate_cues, cues_from_transcripts, ir_captions_burn, ir_captions_generate, kept_ranges_of,
                        words_on_timeline)
from .editor_timeline import SUBJECT as EDITOR_CUT_SUBJECT
from .takes import AUDIO_MUX_SKILL, CROSSFADE_SUBJECT, PICK_SUBJECT, SNAP_SUBJECT
from .selects import SUBJECT as SELECTS_SUBJECT
from .timeline import TIMELINE_SKILL, TIMELINE_SUBJECT, ir_timeline_export, timeline_clips
from .nle import MODES as NLE_MODES, SUBJECT as NLE_SUBJECT, ir_nle
from .image_prepare import PACKAGE as IMAGE_PACKAGE, describe as describe_prepare, prepare_chain, prepared_id
from .voice import OPERATIONS as VOICE_OPERATIONS, PER_INPUT as VOICE_PER_INPUT, ir_voice_operation
from .dubbing import OP as DUB_OP, PARAMS as DUB_PARAMS, SKILL as DUB_SKILL, ir_dub_operation
from .publish import SKILL as PUBLISH_SKILL, SUBJECT as PUBLISH_SUBJECT
from .editing import RETAKES_OP, TRANSCRIPT_EDIT_OP
from .word_cut import SUBJECT as WORD_CUT_SUBJECT
from .cut_review import SUBJECT as NUDGE_SUBJECT, apply_nudges, complement
from . import chapters as chapters_task
from .microphones import (AUTOMIX_SKILL, EXTRACT_SKILL as MIC_EXTRACT_SKILL, SUBJECT as AUTOMIX_SUBJECT, TRACKS_ROLE, TRACKS_SKILL, TRACKS_SUBJECT, ir_automix,
                          ir_tracks)


def build_plan(decisions: List[Decision], analysis: AnalysisResult, tools: Dict[str, str], version: int = 1, frame_accurate: bool = False,
               project_id: str = "", constraints: Optional[List[Dict[str, Any]]] = None, objective: str = "", inferences: Optional[List[Inference]] = None,
               audio_production: bool = False, qc_tolerance_lu: float = 2.0, precision: Optional[str] = None, segment_cache: bool = False) -> Dict[str, Any]:
    """Decisions (+ the events / observations they rest on) → ProductionPlan + IR sections.
    `tools` is the skill → tool map produced by SkillRegistry.resolve_tools for this environment; it is the only
    source of tool ids here (the planner has no default engine). A step whose skill is absent from the map is emitted
    with tool=None and the plan is marked BLOCKED so the validator / decide() refuse it explicitly.
    Returns {"plan": ProductionPlan.to_dict(), "steps", "summary", "video_ops", "audio_ops", "delivery", "captions_ops", "graphics_ops", "color_ops", "qc", "timelines"}
    (ADR-031 / ADR-032: the finishing sections and the QC gate; ADR-052: the editor timeline exports).
    ADR-099: `precision` is the user's own `edit.precision` (frame / keyframe-ok / auto / smart (ADR-106); None when only the default applies) and `segment_cache`
    their `edit.segment_cache`: auto and the segment cache run the trims on video-editing-skill (video_cut / video_trim); a cut the plan needs
    frame-accurate (beat snap, crossfade, the editor's timeline, approved proposals) stays frame-accurate whatever is asked."""
    if tools is None:
        raise TypeError("build_plan needs the skill → tool map resolved by SkillRegistry (tools=None is not allowed)")
    no_tool: List[str] = []
    inf_map = {i.id: i for i in (inferences or [])}
    dec_map = {d.id: d for d in decisions}

    def tool_for(skill: str):
        t = tools.get(skill)
        if not t and skill not in no_tool:
            no_tool.append(skill)
        return t or None

    def evidence_of(dec_ids: List[str]) -> List[str]:
        """Decision evidence expanded through inferences to the events / observations behind them (deterministic order)."""
        out: List[str] = []
        for did in dec_ids:
            for ev in dec_map[did].evidence:
                out.append(ev)
                if ev in inf_map:
                    out.extend(inf_map[ev].evidence)
        return sorted(set(out))

    steps: List[ProductionStep] = []
    video_ops: List[Dict[str, Any]] = []
    audio_ops: List[Dict[str, Any]] = []
    captions_ops: List[Dict[str, Any]] = []
    graphics_ops: List[Dict[str, Any]] = []
    color_ops: List[Dict[str, Any]] = []
    automix_ops: List[Dict[str, Any]] = []   # ADR-134: audio.automix[] (the clips' microphones), written only when planned
    speech_ops: List[Dict[str, Any]] = []   # ADR-085: the `speech` section (dubbing-skill DUB), written only when planned
    qc_plan: Dict[str, Any] = {"enabled": False, "decision_ids": [], "subjects": {}, "sidecars": {}}
    delivery: List[Dict[str, Any]] = []
    timelines: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    summary: List[str] = []
    blocked = [d for d in decisions if d.approval == "BLOCK"]
    order = 0
    durations = {a.id: float(a.technical.get("duration") or 0.0) for a in analysis.assets}
    concat_dec = next((d for d in decisions if d.subject == "video.concat" and d.type == "TRANSFORM" and d.status != "REJECTED"), None)
    switch_dec = next((d for d in decisions if d.subject == "video.switch" and d.type == "TRANSFORM" and d.status != "REJECTED"), None)   # ADR-045: alternative to concat_dec, mutually exclusive
    grid_dec = next((d for d in decisions if d.subject == "video.grid" and d.type == "TRANSFORM" and d.status != "REJECTED"), None)         # ADR-046: alternative to concat_dec/switch_dec, mutually exclusive
    # audio production path (ADR-030): explicit `audio.production` puts every asset with audio on it (its audio is the subject, delivered as audio)
    audio_subjects = {a.id for a in analysis.assets if is_audio_capable(a.technical)} if audio_production else set()
    # the decision that builds the audio programme: audio.concat (ADR-030) or audio.mix (ADR-063), never both
    audio_concat_dec = next((d for d in decisions if d.subject in AUDIO_PROGRAMME_OPS and d.type == "TRANSFORM" and d.status != "REJECTED"), None) if audio_production else None
    # ADR-033: a video container on the audio path is delivered as audio only under its `audio.extract` decision. Every audio operation of
    # that subject cites it (a REJECTED extraction is rejected-cited → BLOCKED; a pending CONFIRM keeps the steps PROPOSED), and once the user
    # rejected it (revise drops the proposal) nothing is planned for the asset on the audio path — the picture is never quietly dropped.
    extract_of: Dict[str, Optional[Decision]] = {a.id: next((d for d in decisions if d.subject == "audio.extract" and d.type == "TRANSFORM" and d.status != "REJECTED"
                                                              and d.params.get("asset_id") == a.id), None)
                                                 for a in analysis.assets if a.id in audio_subjects and has_video(a.technical)}
    extract_refused = {a for a, d in extract_of.items() if d is None}
    if audio_concat_dec is not None and any(a in extract_refused for a in audio_concat_dec.params.get("inputs") or []):
        summary.append(f"{audio_concat_dec.subject} not planned: the extraction of a video input was rejected")
        audio_concat_dec = None

    def extract_ids(subject: str) -> List[str]:
        """The `audio.extract` decision id(s) an audio operation on `subject` additionally cites (programme: those of its inputs)."""
        if subject == PROGRAMME_AUDIO:
            inputs: List[str] = list(audio_concat_dec.params.get("inputs") or []) if audio_concat_dec is not None else []
            return [x.id for x in (extract_of.get(a) for a in inputs) if x is not None]
        d = extract_of.get(subject)
        return [d.id] if d is not None else []
    current_of: Dict[str, str] = {}      # subject → latest logical output
    last_of: Dict[str, str] = {}
    scope_of: Dict[str, Dict[str, float]] = {}   # subject → temporal scope on the timeline the subject's current output has
    sidecar_of: Dict[str, str] = {}      # subject → logical id of its subtitle sidecar (captions.generate output)
    picture_of: Dict[str, str] = {}      # subject → the logical output the thumbnail is taken from (the finished picture before loudness / export)
    techn = {a.id: a.technical for a in analysis.assets}
    # ADR-099: the inputs the user declared AI-generated (KEEP decisions): written to the IR's video section for the compiler's requests
    ai_sources = {d.params["asset_id"]: {"generator": d.params["generator"], "licence": d.params["licence"], "decision_ids": [d.id]}
                  for d in decisions if d.subject == AI_OP and d.type == "KEEP" and d.status != "REJECTED" and d.params.get("asset_id") in techn}
    raw_asset_ids = set(techn)   # subject ids that name a raw source asset (as opposed to a produced intermediate/programme)

    def decided(subject: str, subj: str) -> List[Decision]:
        return [x for x in decisions if x.subject == subj and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject]

    def finishing_steps(subject: str, sources: List[str]) -> None:
        """Colour → motion graphics → subtitle sidecar (+ burn-in) on the subject's current picture (ADR-031). Each decision becomes one
        step and one IR operation; the sidecar's cues are the transcript segments mapped through this plan's trim / concat / speed."""
        nonlocal order
        for op_type in COLOR_ORDER:
            for d in decided(subject, op_type):
                spec = COLOR_OPERATIONS[op_type]
                params = {k: v for k, v in d.params.items() if k in spec["params"] or k == "lut"}
                out_id = f"{subject}_{op_type.split('.', 1)[1]}"
                scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
                color_ops.append(ir_color_operation(op_type, subject, params, [d.id], current_of[subject], out_id, scope=scope))
                order += 1
                st = ProductionStep(id=f"step_{op_type.split('.', 1)[1]}_{subject}", order=order, skill=spec["skill"], tool=tool_for(spec["skill"]), inputs=[current_of[subject]],
                                    params={"asset": subject, **params}, outputs=[out_id], depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of([d.id]),
                                    decision_ids=[d.id], decision_id=d.id, temporal_scope=scope)
                steps.append(st)
                current_of[subject], last_of[subject] = out_id, st.id
                summary.append(d.decision)
        g_decs = [d for typ in ELEMENT_TYPES for d in decided(subject, f"graphics.{typ}")]
        hl = next(iter(decided(subject, HTML_LAYER_SUBJECT)), None)
        hl_step: Optional[str] = None
        if hl is not None and g_decs:   # ADR-114: the rendered layer's clip, rendered by hyperframes-skill before the render that places it
            hp = {k: hl.params[k] for k in HTML_LAYER_PARAMS if hl.params.get(k) is not None}
            graphics_ops.append({"type": HTML_LAYER_SUBJECT, "asset": subject, "output": html_layer_id(subject), "codec": "prores", **hp, "decision_ids": [hl.id]})
            order += 1
            st = ProductionStep(id=f"step_html_layer_{subject}", order=order, skill=HTML_LAYER_SKILL, tool=tool_for(HTML_LAYER_SKILL), inputs=[],
                                params={"asset": subject, "codec": "prores", **{k: (os.path.basename(v) if k in ("font", "request") else v) for k, v in hp.items()}},
                                outputs=[html_layer_id(subject)], depends_on=[], evidence=evidence_of([hl.id]), decision_ids=[hl.id], decision_id=hl.id)
            steps.append(st)
            hl_step = st.id
            summary.append(hl.decision)
        if g_decs:
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            elements = []
            for n, d in enumerate(g_decs):
                end = d.params.get("end")
                el: Dict[str, Any] = {"id": f"el{n + 1}_{d.params['type']}", "type": d.params["type"], "start": float(d.params["start"]),
                                      "end": round(float(end), 3) if end is not None else round(scope["end"], 3), "parameters": dict(d.params.get("parameters") or {})}
                if d.params.get("fade") is not None:
                    el["animation"] = {"kind": "fade", "parameters": {"duration": float(d.params["fade"])}}
                for k in ("style", "fit"):   # ADR-102
                    if d.params.get(k) is not None:
                        el[k] = d.params[k]
                elements.append(el)
            out_id = f"{subject}_graphics"
            o_dec = next((x for x in decisions if x.subject == "graphics.options" and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject), None)
            graphics_ops.append(ir_graphics_render(subject, elements, [d.id for d in g_decs] + ([o_dec.id] if o_dec is not None else []), current_of[subject], out_id, scope=scope,
                                                   options=dict(o_dec.params["options"]) if o_dec is not None else None))
            order += 1
            layer_export = bool(((o_dec.params.get("options") or {}) if o_dec is not None else {}).get("layer_export"))   # ADR-183: the elements alone, beside the render
            st = ProductionStep(id=f"step_graphics_{subject}", order=order, skill=GRAPHICS_SKILL, tool=tool_for(GRAPHICS_SKILL),
                                inputs=[current_of[subject]] + ([html_layer_id(subject)] if hl_step else []),
                                params={"asset": subject, "elements": [e["id"] for e in elements]}, outputs=[out_id] + ([f"{out_id}_layers"] if layer_export else []),
                                depends_on=([last_of[subject]] if last_of.get(subject) else []) + ([hl_step] if hl_step else []),
                                evidence=evidence_of([d.id for d in g_decs] + ([o_dec.id] if o_dec is not None else [])),
                                decision_ids=[d.id for d in g_decs] + ([o_dec.id] if o_dec is not None else []), decision_id=g_decs[0].id, temporal_scope=scope)
            steps.append(st)
            if layer_export:   # ADR-183: motion-graphics-skill's manifest.json of the layer files, a planned NLE_LAYERS output read back by QA
                outputs.append({"role": "NLE_LAYERS", "logical": f"{out_id}_layers", "format": GRAPHICS_LAYERS_SCHEMA,
                                "expected": {"source": subject, "composite": out_id, "elements": [e["id"] for e in elements]}})
            current_of[subject], last_of[subject] = out_id, st.id
            summary.append(f"Render {len(elements)} graphics element(s) on {subject}" + (", each element also alone on a transparent picture (one file per element + manifest)" if layer_export else ""))
        for d in decided(subject, "subtitle.generate"):
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            speed = next((float(op["factor"]) for op in video_ops if op.get("asset") == subject and op.get("type") == "video.speed"), 1.0)
            concat = next((op for op in video_ops if op.get("type") == "video.concat" and op.get("output") == subject), None)
            cues: List[Dict[str, Any]] = []
            words: List[Dict[str, Any]] = []   # ADR-101: the word timings on the delivered timeline, only when the cues must carry them (shorts captions)
            tmap: Dict[str, Any] = {"speed": speed, "inputs": {}}
            for n, src in enumerate(sources):
                keep = kept_ranges_of(video_ops, src, durations.get(src, 0.0))
                offset = 0.0
                if concat is not None:   # where the input's first kept range lands on the programme timeline (map_point already removed the trimmed material)
                    seg = next((s_ for s_ in concat.get("segments") or [] if s_.get("input") == src), None)
                    offset = round(float(seg["timeline_range"][0]), 3) if seg else 0.0
                trs = [o for o in analysis.observations if o.kind == "transcript" and o.asset_id == src]
                cues += cues_from_transcripts(trs, keep, offset=offset, speed=speed, id_prefix=f"c{n + 1}_" if len(sources) > 1 else "c")
                if d.params.get("words"):
                    for o in trs:
                        ws, _untimed, _why = transcript_words((o.data or {}).get("segments") or [])
                        words += words_on_timeline(ws or [], keep, offset=offset, speed=speed)
                tmap["inputs"][src] = {"keep": keep, "offset": offset}
            cues.sort(key=lambda c: (c["start"], c["id"]))
            if d.params.get("ruby") or d.params.get("vertical") or d.params.get("words"):   # ADR-101: only what the user asked for
                cues = annotate_cues(cues, ruby=d.params.get("ruby"), vertical=bool(d.params.get("vertical")),
                                     words=sorted(words, key=lambda w: (w["start"], w["end"])) if d.params.get("words") else None)
            out_id = f"{subject}_captions"
            captions_ops.append(ir_captions_generate(subject, out_id, d.params["format"], d.params["language"], cues, [d.id], list(d.params.get("transcript_ids") or []), tmap,
                                                     constraints=d.params.get("constraints"), scope=scope, regional_profile=d.params.get("regional_profile")))
            order += 1
            st = ProductionStep(id=f"step_captions_{subject}", order=order, skill=GENERATE_SKILL, tool=tool_for(GENERATE_SKILL), inputs=[],
                                params={"asset": subject, "format": d.params["format"], "language": d.params["language"], "cues": len(cues)}, outputs=[out_id],
                                depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope)
            steps.append(st)
            sidecar_of[subject] = out_id
            outputs.append({"role": "CAPTIONS", "logical": out_id, "format": d.params["format"], "expected": {"cues": len(cues), "language": d.params["language"], "source": subject}})
            summary.append(f"Subtitles for {subject}: {len(cues)} cue(s) ({d.params['format']}, {d.params['language']}) on the delivered timeline")
            for b in decided(subject, "subtitle.burn_in"):
                burn_out = f"{subject}_burn"
                captions_ops.append(ir_captions_burn(subject, current_of[subject], out_id, burn_out, [b.id], scope=scope, render=b.params))
                order += 1
                bst = ProductionStep(id=f"step_burn_{subject}", order=order, skill=BURN_SKILL, tool=tool_for(BURN_SKILL), inputs=[current_of[subject], out_id], params={"asset": subject},
                                     outputs=[burn_out], depends_on=[x for x in [last_of.get(subject), st.id] if x], evidence=evidence_of([b.id]),
                                     decision_ids=[b.id], decision_id=b.id, temporal_scope=scope)
                steps.append(bst)
                current_of[subject], last_of[subject] = burn_out, bst.id
                summary.append(b.decision)
            for x in decided(subject, "subtitle.mux"):   # ADR-063: the same render, mode mux — a soft track in the deliverable
                mux_out = f"{subject}_subs"
                captions_ops.append(ir_captions_burn(subject, current_of[subject], out_id, mux_out, [x.id], scope=scope, op_type="captions.mux", render=x.params))
                order += 1
                mst = ProductionStep(id=f"step_mux_{subject}", order=order, skill=MUX_SKILL, tool=tool_for(MUX_SKILL), inputs=[current_of[subject], out_id], params={"asset": subject},
                                     outputs=[mux_out], depends_on=[x_ for x_ in [last_of.get(subject), st.id] if x_], evidence=evidence_of([x.id]),
                                     decision_ids=[x.id], decision_id=x.id, temporal_scope=scope)
                steps.append(mst)
                current_of[subject], last_of[subject] = mux_out, mst.id
                summary.append(x.decision)
        picture_of[subject] = current_of[subject]

    def thumbnail_steps(subject: str, sources: List[str]) -> None:
        nonlocal order
        for d in decided(subject, "thumbnail.render"):
            scope = scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)}
            end = max(0.0, float(scope["end"]) - 0.001)
            at = d.params.get("at")
            fc = None
            if d.params.get("frame_choice"):   # ADR-104: the first ranked face frame that the edit keeps, on the delivered timeline
                speed = next((float(op["factor"]) for op in video_ops if op.get("asset") == subject and op.get("type") == "video.speed"), 1.0)
                concat = next((op for op in video_ops if op.get("type") == "video.concat" and op.get("output") == subject), None)

                def timeline_of(src: str, t: float) -> Optional[float]:
                    x = inside_keep(t, kept_ranges_of(video_ops, src, durations.get(src, 0.0)))
                    if x is None:
                        return None
                    seg = next((s_ for s_ in (concat or {}).get("segments") or [] if s_.get("input") == src), None)
                    v = round((x + (float(seg["timeline_range"][0]) if seg else 0.0)) / speed, 3)
                    return v if v <= end else None
                obs_ids = set(d.params["frame_choice"].get("observations") or [])
                fc = choose_ranked_frame([(o.asset_id, o) for src in sources for o in analysis.observations if o.id in obs_ids and o.asset_id == src], timeline_of)
                if fc is None:
                    raise ValueError(f"thumbnail.at=faces: every ranked frame with a face of {subject} lies in material the edit removes: name the frame with thumbnail.at")
                at = fc["timestamp"]
            if at is None:
                at = round(float(scope["end"]) * float(d.params.get("at_ratio") or 0.0), 3)
            size = picture_size(techn.get(sources[0]) or {}, video_ops, subject) if sources else None
            params: Dict[str, Any] = {"timestamp": min(float(at), end), "format": d.params["format"]}
            skill = str(d.params.get("skill") or THUMBNAIL_FRAME_SKILL)
            if skill != THUMBNAIL_FRAME_SKILL:   # a document: render / variants / layers / batch (ADR-088, ADR-104)
                params.update({"width": size[0] if size else None, "height": size[1] if size else None})
                if d.params.get("text") is not None:
                    params.update({"text": d.params["text"], "font_id": d.params.get("font_id", "sans-bold"), "font_size": int(d.params.get("font_size") or 48),
                                   "color": d.params.get("color", "#FFFFFF"), "position": d.params.get("position", "bottom")})
                if size and (d.params.get("texts") or d.params.get("logo")):   # ADR-088: the full document, laid out on the subject's own canvas
                    logo, texts = thumbnail_layout(size[0], size[1], d.params.get("logo"), list(d.params.get("texts") or []), int(d.params.get("font_size") or 48),
                                                   d.params.get("position") or "bottom")
                    params.update({"texts": texts, "logo": logo})
            if fc is not None:
                params["frame_choice"] = {k: fc[k] for k in ("source", "observation", "source_time", "rank", "score", "eyes_closed")}
            if d.params.get("avoid_faces") is not None and fc is not None and size:
                faces = faces_on_picture(fc, size)
                if faces is None:
                    raise ValueError(f"thumbnail.avoid_faces: the measured frame of {fc['source']} does not scale onto the {size[0]}x{size[1]} picture")
                params["avoid_faces"] = {"faces": faces, "frame_size": {"width": size[0], "height": size[1]}, **dict(d.params["avoid_faces"])}
            out_id = f"{subject}_thumbnail"
            produced: List[Dict[str, Any]] = [{"role": "THUMBNAIL", "logical": out_id, "format": params["format"], "expected": {"timestamp": params["timestamp"], "source": subject}}]
            if d.params.get("variants"):   # ADR-104: variant 1 is the thumbnail itself; variants 2..N are further thumbnails of the same subject
                v = dict(d.params["variants"])
                ids = [f"{subject}_thumbnail_v{k}" for k in range(2, int(v["count"]) + 1)]
                params["variants"] = {**{k: v[k] for k in ("count", "frames", "phone_width", "min_text_height", "min_contrast") if k in v}, "outputs": ids}
                produced[0]["expected"]["variant"] = 1
                produced += [{"role": "THUMBNAIL", "logical": x, "format": params["format"], "expected": {"timestamp": params["timestamp"], "source": subject, "variant": k}}
                             for k, x in enumerate(ids, start=2)]
            if d.params.get("layers"):
                params["layers"] = {"output": f"{subject}_thumbnail_layers"}
                produced.append({"role": "THUMBNAIL_LAYERS", "logical": f"{subject}_thumbnail_layers", "format": "json", "expected": {"source": subject, "thumbnail": out_id}})
            if d.params.get("batch"):   # ADR-104: one file per table row and preset, each laid out on the preset's own canvas; no single thumbnail
                bt = d.params["batch"]
                targets = []
                for preset in bt["presets"]:
                    pw, ph = int(PRESETS[preset]["width"]), int(PRESETS[preset]["height"])
                    logo, _t = thumbnail_layout(pw, ph, d.params.get("logo"), [], int(d.params.get("font_size") or 48), d.params.get("position") or "bottom")
                    targets.append({"preset": preset, "width": pw, "height": ph, **({"logo": logo} if logo else {})})
                _l, texts = thumbnail_layout(1, 1, None, list(d.params.get("texts") or []), int(d.params.get("font_size") or 48), d.params.get("position") or "bottom")
                for k in ("logo", "width", "height", "texts"):
                    params.pop(k, None)
                if texts:
                    params["texts"] = texts
                params["batch"] = {**{k: bt[k] for k in ("csv", "csv_sha256", "encoding", "delimiter", "name", "min_font_size") if k in bt}, "rows": bt["rows"], "targets": targets,
                                   "outputs": [{"row": f["row"], "preset": f["preset"], "name": f["name"], "output": f"{subject}_thumbnail_{f['name']}"} for f in bt["files"]]}
                produced = [{"role": "THUMBNAIL", "logical": f"{subject}_thumbnail_{f['name']}", "format": params["format"],
                             "expected": {"timestamp": params["timestamp"], "source": subject, "row": f["row"], "preset": f["preset"]}} for f in bt["files"]]
                out_id = produced[0]["logical"]
            src = picture_of.get(subject) or current_of[subject]
            graphics_ops.append(ir_thumbnail(subject, params, [d.id], src, out_id))
            order += 1
            dep = next((s_.id for s_ in steps if src in s_.outputs), None)
            sp: Dict[str, Any] = {"asset": subject, "at": params["timestamp"], "format": params["format"], **({"text": params["text"]} if "text" in params else {})}
            if params.get("variants"):
                sp["variants"] = int(params["variants"]["count"])
            if params.get("batch"):
                sp.update({"presets": list(d.params["batch"]["presets"]), "rows": int(d.params["batch"]["rows"]), "files": len(produced)})
            if fc is not None:
                sp["frame"] = {"source": fc["source"], "rank": fc["rank"], "source_time": fc["source_time"]}
            st = ProductionStep(id=f"step_thumbnail_{subject}", order=order, skill=skill, tool=tool_for(skill), inputs=[src], params=sp, outputs=[o["logical"] for o in produced],
                                depends_on=[dep] if dep else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id)
            steps.append(st)
            outputs.extend(produced)
            summary.append(d.decision)

    def timeline_steps(subject: str, sources: List[str]) -> None:
        """The subject's cut list as an editor timeline (ADR-052): the kept source ranges of `sources` in programme order. The step
        reads the sources themselves (the timeline references them), so it waits on no other step."""
        nonlocal order
        for d in [x for x in decisions if x.subject == TIMELINE_SUBJECT and x.type == "DELIVER" and x.status != "REJECTED" and x.params.get("asset_id") == subject]:
            clips = timeline_clips(video_ops, sources, durations)
            out_id = f"{subject}_timeline"
            # the cut list rests on the decisions that made it (the trims' silence decisions, the concat): cited too, so a rejected cut
            # makes the timeline rejected-cited as well and a pending one keeps it PROPOSED
            cut_ids = [x for op in video_ops if op.get("type") == "video.trim" and op.get("asset") in sources for x in op.get("decision_ids") or []]
            cut_ids += [concat_dec.id] if (concat_dec is not None and subject == PROGRAMME) else []
            ids = [d.id] + [x for x in dict.fromkeys(cut_ids) if x != d.id]
            rec = ir_timeline_export(subject, d.params["format"], clips, ids, out_id)
            timelines.append(rec)
            order += 1
            steps.append(ProductionStep(id=f"step_timeline_{subject}", order=order, skill=TIMELINE_SKILL, tool=tool_for(TIMELINE_SKILL), inputs=list(dict.fromkeys(sources)),
                                        params={"asset": subject, "format": d.params["format"], "clips": len(clips)}, outputs=[out_id], depends_on=[],
                                        evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id))
            outputs.append({"role": "TIMELINE", "logical": out_id, "format": d.params["format"],
                            "expected": {"clips": len(clips), "duration": rec["timeline_duration"], "source": subject}})
            summary.append(f"Export the cut of {subject} as an {d.params['format']} timeline ({len(clips)} clip(s), {rec['timeline_duration']:.2f}s)")

    nle_recs: List[Dict[str, Any]] = []   # ADR-089: delivery.nle, written only when planned

    def nle_steps(subject: str, sources: List[str]) -> None:
        """ADR-089: the `timeline.nle` decision → one step (nle-bridge export / conform) that reads the project IR the job executes; it waits on
        the subject's timeline step only for order (both read the sources, nothing produced in between)."""
        nonlocal order
        for d in [x for x in decisions if x.subject == NLE_SUBJECT and x.type == "DELIVER" and x.status != "REJECTED" and x.params.get("asset_id") == subject]:
            skill = NLE_MODES[d.params["mode"]][0]
            out_id = f"{subject}_nle"
            nle_recs.append(ir_nle(subject, d.params["mode"], list(d.params["formats"]), bool(d.params.get("zip")), [d.id], out_id))
            order += 1
            dep = next((s_.id for s_ in steps if s_.skill == TIMELINE_SKILL and (s_.params or {}).get("asset") == subject), None)
            steps.append(ProductionStep(id=f"step_nle_{subject}", order=order, skill=skill, tool=tool_for(skill), inputs=list(dict.fromkeys(sources)),
                                        params={"asset": subject, "mode": d.params["mode"], "formats": list(d.params["formats"]), "zip": bool(d.params.get("zip"))},
                                        outputs=[out_id], depends_on=[dep] if dep else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id))
            summary.append(d.decision)

    def qc_steps(subject: str, tolerance_lu: float) -> None:
        """One qc_check step per delivery artifact of the subject (after its check), and one for the subtitle sidecar (ADR-032)."""
        nonlocal order
        for d in [x for x in decisions if x.subject == "qc.check" and x.type == "DELIVER" and x.status != "REJECTED" and x.params.get("asset_id") == subject]:
            qc_plan["enabled"] = True
            qc_plan["decision_ids"].append(d.id)
            if d.params.get("reference"):   # ADR-058: the master the video deliverables are compared against (written only when asked)
                qc_plan["reference"] = dict(d.params["reference"])
            preset_targets = set()
            gated: List[Any] = []   # (target, deliverable, its qc step) — ADR-065: the set each one heads
            for exp in [s_ for s_ in steps if s_.skill == "delivery_export" and (s_.params or {}).get("target") and s_.outputs and s_.outputs[0].startswith(f"{subject}_delivery_")]:
                target = exp.params["target"]
                preset_targets.add(target)
                art = exp.outputs[0]
                chk = next((s_.id for s_ in steps if s_.skill == "delivery_check" and (s_.params or {}).get("target") == target and art in s_.inputs), exp.id)
                order += 1
                st = ProductionStep(id=f"step_qc_{target}_{subject}", order=order, skill=QC_SKILL, tool=tool_for(QC_SKILL), inputs=[art], params={"asset": subject, "target": target, "kind": "delivery", "artifact": art},
                                    outputs=[], depends_on=[chk], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id)
                steps.append(st)
                gated.append((target, art, st.id))
                qc_plan["subjects"][subject] = {"kind": "delivery", "targets": sorted(set(list((qc_plan["subjects"].get(subject) or {}).get("targets") or []) + [target]))}
            # no-preset targets: no delivery_export step exists (compiler.delivery() aliases the deliverable
            # to the subject's own current media instead, no re-encode), so gate directly against that real
            # media — same bytes as the deliverable, nothing to wait on but the last real edit (ADR-032's
            # own "each deliverable" promise still holds; only the discovery of *which* op stands in differs)
            for t in delivery:
                target = t["id"]
                if t.get("preset") or target in preset_targets:
                    continue
                art = current_of[subject]
                order += 1
                st = ProductionStep(id=f"step_qc_{target}_{subject}", order=order, skill=QC_SKILL, tool=tool_for(QC_SKILL), inputs=[art], params={"asset": subject, "target": target, "kind": "delivery", "artifact": art},
                                    outputs=[], depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id)
                steps.append(st)
                gated.append((target, art, st.id))
                qc_plan["subjects"][subject] = {"kind": "delivery", "targets": sorted(set(list((qc_plan["subjects"].get(subject) or {}).get("targets") or []) + [target]))}
            sc_fmt = next((op.get("format") for op in captions_ops if op.get("type") == "captions.generate" and op.get("asset") == subject), None)
            qc_reads = sc_fmt in QC_FORMATS   # ADR-101: a TTML / EBU-TT-D sidecar is not one qc-skill reads; subtitle-skill's own conformance check stands for it
            if subject in sidecar_of and not qc_reads:
                summary.append(f"QC of the {sc_fmt} sidecar of {subject}: subtitle-skill's {sc_fmt} conformance check (qc-skill reads {', '.join(QC_FORMATS)} sidecars)")
            if subject in sidecar_of and qc_reads:
                sc = sidecar_of[subject]
                ref = next((s_.outputs[0] for s_ in steps if s_.skill == "delivery_export" and s_.outputs and s_.outputs[0].startswith(f"{subject}_delivery_")), None)
                order += 1
                st = ProductionStep(id=f"step_qc_captions_{subject}", order=order, skill=QC_SKILL, tool=tool_for(QC_SKILL), inputs=[sc] + ([ref] if ref else []),
                                    params={"asset": subject, "target": "captions", "kind": "subtitle", "artifact": sc}, outputs=[],
                                    depends_on=[x for x in [next((s_.id for s_ in steps if sc in s_.outputs), None), next((s_.id for s_ in steps if ref and ref in s_.outputs), None)] if x],
                                    evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id)
                steps.append(st)
                qc_plan["sidecars"][sc] = {"kind": "subtitle", "reference": ref, "subject": subject}
            # ADR-065: the deliverable set of each target checked together (qc-skill kind delivery_package) when the deliverable has
            # company — its subtitle sidecar and / or thumbnail; a lone deliverable is already covered by its own report
            sc_id = sidecar_of.get(subject) if qc_reads else None
            # the subject's one thumbnail (variant 1 of variants; a batch has several files and none of them is "the" thumbnail: ADR-104)
            th_id = next((o for s_ in steps if s_.skill in THUMBNAIL_SKILLS and (s_.params or {}).get("asset") == subject for o in s_.outputs if o == f"{subject}_thumbnail"), None)
            extra = [x for x in (sc_id, th_id) if x]
            for target, art, qc_step in gated if extra else []:
                order += 1
                deps = [qc_step] + [x for x in (next((s_.id for s_ in steps if s_.id == f"step_qc_captions_{subject}"), None),
                                                 next((s_.id for s_ in steps if th_id and th_id in s_.outputs), None)) if x]
                steps.append(ProductionStep(id=f"step_qc_package_{target}_{subject}", order=order, skill=QC_SKILL, tool=tool_for(QC_SKILL), inputs=[art] + extra,
                                            params={"asset": subject, "target": target, "kind": "delivery_package", "artifact": art}, outputs=[], depends_on=deps,
                                            evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id))
            if extra and gated:
                qc_plan.setdefault("packages", {})[subject] = {"targets": sorted({t for t, _a, _s in gated}), "captions": sc_id, "thumbnail": th_id}
            summary.append(d.decision)

    publish_rec: Dict[str, Any] = {}   # ADR-087: delivery.publish, written only when planned
    chapters_rec: Dict[str, Any] = {}   # ADR-137: delivery.chapters, written only when planned
    chapter_dec = next((x for x in decisions if x.subject == chapters_task.SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED"), None)

    def chapter_step(subject: str, t: Dict[str, Any], art: str, exp: Any, dur: float) -> Optional[ProductionStep]:
        """ADR-137: the decided chapters (source times) on this subject's programme timeline, written into the target's exported file by one
        `container_chapters` step between the export and its check. None (with the reason in the summary) when they cannot be written."""
        nonlocal order
        if chapter_dec is None or chapter_dec.params.get("asset_id") != subject:
            return None
        ext = {"prores": "mov", "gif": "gif"}.get(t["preset"], "mp4")
        if "." + ext not in chapters_task.CHAPTER_EXTENSIONS:
            summary.append(f"Chapters are not written into '{t['id']}': its preset {t['preset']} makes a .{ext}, which holds no chapters")
            return None
        if not chapters_rec:
            keep = next((op["keep"] for op in video_ops if op.get("type") == "video.trim" and op.get("asset") == subject), None)
            mapped = chapters_task.on_programme(chapter_dec.params, keep, float(dur))
            if len(mapped["chapters"]) < 2:
                summary.append(f"Chapters are not written: after the trim {len(mapped['chapters'])} chapter(s) of at least "
                               f"{float(chapter_dec.params.get('min_seconds') or chapters_task.MIN_DEFAULT):g}s are left")
                chapters_rec["skipped"] = True
                return None
            chapters_rec.update({"type": "delivery.chapters", "asset": subject, "targets": [], "rule": chapters_task.RULE_VERSION,
                                 "min_seconds": float(chapter_dec.params.get("min_seconds") or chapters_task.MIN_DEFAULT), "transcript_id": chapter_dec.params.get("transcript_id"),
                                 "programme_seconds": mapped["programme_seconds"], "chapters": mapped["chapters"], "dropped": mapped["dropped"], "decision_ids": [chapter_dec.id]})
            summary.append(f"Write {len(mapped['chapters'])} chapters from the transcript into the deliverable: "
                           + ", ".join(chapters_task.description_lines(mapped["chapters"]))
                           + (f" ({len(mapped['dropped'])} joined to the chapter before after the trim)" if mapped["dropped"] else ""))
        if chapters_rec.get("skipped"):
            return None
        chapters_rec["targets"].append(t["id"])
        order += 1
        return ProductionStep(id=f"step_chapters_{t['id']}_{subject}", order=order, skill=chapters_task.SKILL, tool=tool_for(chapters_task.SKILL), inputs=[art],
                              params={"asset": subject, "target": t["id"], "chapters": len(chapters_rec["chapters"])}, outputs=[], depends_on=[exp.id],
                              evidence=evidence_of([chapter_dec.id]), decision_ids=[chapter_dec.id], decision_id=chapter_dec.id)

    def publish_steps(subject: str) -> None:
        """ADR-087: the `publish.upload` decision of a subject → one step after every QC step of the subject (the upload comes after QC). No IR
        operation: the compiler never runs it; render makes the Skill's offline plan and dry run, `video-agent publish` the upload."""
        nonlocal order
        for d in [x for x in decisions if x.subject == PUBLISH_SUBJECT and x.type == "DELIVER" and x.status != "REJECTED" and x.params.get("asset_id") == subject]:
            target = d.params["target"]
            art = f"{subject}_delivery_{target}"
            qc_ids = [s_.id for s_ in steps if s_.skill == QC_SKILL and (s_.params or {}).get("asset") == subject]
            meta = {k: d.params[k] for k in ("title", "description", "tags", "privacy") if d.params.get(k) is not None}
            if chapters_rec.get("chapters") and chapters_rec.get("asset") == subject and target in chapters_rec.get("targets", []) and d.params["platform"] == "youtube":
                # ADR-137: the chapters as YouTube description timestamps (publish-skill checks them: three or more, from 0:00, each 10 s or longer)
                desc, why = chapters_task.with_description(meta.get("description"), chapters_rec["chapters"])
                if why:
                    summary.append(f"YouTube description: {why}")
                else:
                    meta["description"] = desc
                    chapters_rec["description"] = {"platform": "youtube", "lines": chapters_task.description_lines(chapters_rec["chapters"])}
            attach = {k: bool(d.params.get(k)) for k in ("thumbnail", "captions")}
            publish_rec.update({"type": "publish.upload", "asset": subject, "target": target, "artifact": art, "platform": d.params["platform"], **meta, **attach,
                                **({"caption_language": d.params["caption_language"]} if d.params.get("caption_language") else {}), "decision_ids": [d.id]})
            order += 1
            steps.append(ProductionStep(id=f"step_publish_{subject}", order=order, skill=PUBLISH_SKILL, tool=tool_for(PUBLISH_SKILL), inputs=[art],
                                        params={"asset": subject, "target": target, "platform": d.params["platform"], **meta, **attach}, outputs=[],
                                        depends_on=qc_ids, evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id))
            summary.append(d.decision + " -- after QC; the upload needs a human's confirmation token (video-agent publish)")

    def pass_punch_in_ranges(subject: str, sources: List[str], d: Decision) -> Dict[str, Any]:
        """ADR-180: the zoom ranges of the YouTube pass on `subject` (the plan's trims and the face boxes measured on its input), and the pass's decision told what came of it."""
        asset = next((a for a in analysis.assets if a.id in sources), None)
        obs = next((x for x in analysis.observations if x.kind == "face_tracks" and asset is not None and x.asset_id == asset.id), None)
        res = plan_punch_in_ranges(video_ops, asset, sources, durations, obs, float(d.params["scale"]), int(d.params["every"]))
        yd = next((x for x in decisions if x.subject == "edit.youtube_pass"), None)
        if yd is not None:
            refine_punch_in(yd, res)
        return res

    def edit_steps(subject: str, sources: List[str]) -> None:
        """The single-source editing operations decided for `subject` (video.speed → resize → fit / fill → overlay), chained on its
        current output. Each becomes one plan step and one IR operation with allowlisted parameters; nothing is inferred."""
        nonlocal order
        for op_type in SINGLE_SOURCE_ORDER:
            d = next((x for x in decisions if x.subject == op_type and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject), None)
            if d is None:
                continue
            spec = OPERATIONS[op_type]
            params = {k: v for k, v in d.params.items() if k in spec["params"]}
            out_id = f"{subject}_{op_type.split('.', 1)[1]}"
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            if op_type == PUNCH_IN_OP and d.params.get("pass"):   # ADR-179 / ADR-180: the YouTube pass's zooms at the plan's cuts, one chained step per range
                zoom = pass_punch_in_ranges(subject, sources, d)
                if not zoom["ranges"]:
                    summary.append("No punch-in at the cuts: " + ("; ".join(zoom["notes"]) or "no segment between the plan's cuts could be zoomed"))
                    continue
                video_ops.append(ir_operation(op_type, subject, {"ranges": zoom["ranges"], "scale": zoom["scale"]}, [d.id], scope=scope, input=current_of[subject], output=out_id))
                prev_out = current_of[subject]
                for k, rg in enumerate(zoom["ranges"], start=1):
                    order += 1
                    k_out = out_id if k == len(zoom["ranges"]) else f"{out_id}_{k}"
                    st = ProductionStep(id=f"step_punch_in_{subject}_{k}", order=order, skill=spec["skill"], tool=tool_for(spec["skill"]), inputs=[prev_out],
                                        params={"asset": subject, "start": rg["start"], "end": rg["end"], "scale": zoom["scale"], "subject": rg["subject"]}, outputs=[k_out],
                                        depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id,
                                        temporal_scope=scope)
                    steps.append(st)
                    prev_out, last_of[subject] = k_out, st.id
                current_of[subject], scope_of[subject] = out_id, scope
                summary.append(d.decision + f" ({len(zoom['ranges'])} range(s))")
                continue
            refs: Dict[str, Any] = {"input": current_of[subject], "output": out_id}
            if op_type == "video.speed":
                scope = {"start": 0.0, "end": round((scope["end"] - scope["start"]) / float(params["factor"]), 3)}
            elif op_type == "video.freeze":   # ADR-141: the held frame lengthens the picture by the hold
                scope = {"start": 0.0, "end": round((scope["end"] - scope["start"]) + float(params["hold"]), 3)}
            prep_last: Optional[str] = None
            if op_type == "video.overlay":
                refs["image"] = d.params["image"]
                if d.params.get("prepare"):   # ADR-077: the image prepared by imagemagick-skill (strip → resize → pad) before the overlay composites it
                    refs["prepare"] = dict(d.params["prepare"])
                    prev: Optional[str] = None
                    for sk, tool_name, tparams in prepare_chain(d.params["prepare"]):
                        order += 1
                        pst = ProductionStep(id=f"step_{sk}_{subject}", order=order, skill=sk, tool=tool_for(sk), inputs=[prev] if prev else [],
                                             params={"asset": subject, "image": d.params["image"], **tparams}, outputs=[prepared_id(subject, tool_name)],
                                             depends_on=[prep_last] if prep_last else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id)
                        steps.append(pst)   # no scope on the subject's timeline: the image is its own source
                        prev, prep_last = prepared_id(subject, tool_name), pst.id
                    summary.append(f"Prepare the overlay image {os.path.basename(d.params['image'])}: {describe_prepare(d.params['prepare'])} ({IMAGE_PACKAGE})")
            video_ops.append(ir_operation(op_type, subject, params, [d.id], scope=scope, **refs))
            order += 1
            st = ProductionStep(id=f"step_{op_type.split('.', 1)[1]}_{subject}", order=order, skill=spec["skill"], tool=tool_for(spec["skill"]), inputs=[current_of[subject]],
                                params={"asset": subject, **params, **({"image": d.params["image"]} if op_type == "video.overlay" else {})}, outputs=[out_id],
                                depends_on=[x for x in (last_of.get(subject), prep_last) if x], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id,
                                temporal_scope=scope)
            steps.append(st)
            current_of[subject], last_of[subject], scope_of[subject] = out_id, st.id, scope
            summary.append(d.decision)
        rd = next((x for x in decisions if x.subject == REMOTION_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject), None)
        if rd is not None:   # ADR-093: one Remotion composition over the edited picture (it keeps the clock: same scope), before the finishing
            out_id = f"{subject}_measured_motion"
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            p_ = {k: rd.params[k] for k in REMOTION_PARAMS if rd.params.get(k) is not None}
            if rd.params.get("words_source") == "transcript":   # ADR-171: the transcript's words on the delivered timeline, the plan's own list
                p_["words_data"] = delivered_words(video_ops, subject, sources, durations, analysis)
            video_ops.append({"type": REMOTION_SUBJECT, "asset": subject, "input": current_of[subject], "output": out_id, **p_, "decision_ids": [rd.id],
                              "temporal_scope": {"start": round(scope["start"], 3), "end": round(scope["end"], 3)}})
            order += 1
            st = ProductionStep(id=f"step_measured_motion_{subject}", order=order, skill=REMOTION_SKILL, tool=tool_for(REMOTION_SKILL), inputs=[current_of[subject]],
                                params={"asset": subject, **{k: (f"{len(v)} word(s)" if k in REMOTION_DATA_KEYS else os.path.basename(v) if isinstance(v, str) and k not in ("comp", "emphasis_auto") else v)
                                                            for k, v in p_.items()}},
                                outputs=[out_id] + ([f"{out_id}_layers"] if p_.get("layers") else []),   # ADR-175: the layers@1 manifest beside the render
                                depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of([rd.id]), decision_ids=[rd.id], decision_id=rd.id,
                                temporal_scope=scope)
            if p_.get("layers"):
                outputs.append({"role": "NLE_LAYERS", "logical": f"{out_id}_layers", "format": REMOTION_LAYERS_SCHEMA, "expected": {"source": subject, "composite": out_id, "comp": p_["comp"]}})
            steps.append(st)
            current_of[subject], last_of[subject], scope_of[subject] = out_id, st.id, scope
            summary.append(rd.decision)
        sd = next((x for x in decisions if x.subject == SFX_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject), None)
        if sd is not None:   # ADR-177: the sound effects of the YouTube pass: cue sheet, MIX_AT, the mixed sound under the picture (after Remotion, before the finishing)
            ev = sfx_events(video_ops, subject, sources, durations, analysis)
            chunks = sfx_chunks(ev["cuts"], ev["emphasis"])
            if not chunks or len(chunks) > SFX_MAX_CHUNKS:
                summary.append(f"No sound effect on {subject}: " + (f"the plan has {len(ev['cuts'])} cut(s) and {len(ev['emphasis'])} number(s) and the effects are placed at most "
                                                                   f"{SFX_MAX_CHUNKS * 7} to a plan, none is chosen away" if chunks else "the plan has no cut point and no number in the transcript "
                                                                   + "".join(f" ({n})" for n in ev["notes"])))
            else:
                scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
                op = ir_sfx(subject, current_of[subject], sd.params["library"], chunks, [sd.id])
                op["temporal_scope"] = {"start": round(scope["start"], 3), "end": round(scope["end"], 3)}
                video_ops.append(op)
                order += 1
                ex = ProductionStep(id=f"step_sfx_audio_{subject}", order=order, skill=SFX_EXTRACT_SKILL, tool=tool_for(SFX_EXTRACT_SKILL), inputs=[current_of[subject]],
                                    params={"asset": subject, "video": current_of[subject]}, outputs=[f"{subject}_sfx_audio"], depends_on=[last_of[subject]] if last_of.get(subject) else [],
                                    evidence=evidence_of([sd.id]), decision_ids=[sd.id], decision_id=sd.id, temporal_scope=scope)
                steps.append(ex)
                prev_step, mixed = ex.id, f"{subject}_sfx_audio"
                for k, ch in enumerate(chunks):
                    order += 1
                    cs = ProductionStep(id=f"step_sfx_cues_{subject}_{k}", order=order, skill=SFX_CUES_SKILL, tool=tool_for(SFX_CUES_SKILL), inputs=[],
                                        params={"asset": subject, "library": os.path.basename(sd.params["library"].rstrip(os.sep)), "cuts": ch["cuts"], "emphasis": ch["emphasis"]},
                                        outputs=[f"{subject}_sfx_cues_{k}"], depends_on=[prev_step] if prev_step else [], evidence=evidence_of([sd.id]), decision_ids=[sd.id],
                                        decision_id=sd.id, temporal_scope=scope)
                    order += 1
                    mx = ProductionStep(id=f"step_sfx_mix_{subject}_{k}", order=order, skill=SFX_MIX_SKILL, tool=tool_for(SFX_MIX_SKILL), inputs=[mixed, f"{subject}_sfx_cues_{k}"],
                                        params={"asset": subject, "cue_sheet": f"{subject}_sfx_cues_{k}", "effects": len(ch["cuts"]) + len(ch["emphasis"])},
                                        outputs=[f"{subject}_sfx_mix_{k}"], depends_on=[cs.id], evidence=evidence_of([sd.id]), decision_ids=[sd.id], decision_id=sd.id, temporal_scope=scope)
                    steps.extend([cs, mx])
                    prev_step, mixed = mx.id, f"{subject}_sfx_mix_{k}"
                order += 1
                mux = ProductionStep(id=f"step_sfx_mux_{subject}", order=order, skill=AUDIO_MUX_SKILL, tool=tool_for(AUDIO_MUX_SKILL), inputs=[current_of[subject], mixed],
                                     params={"asset": subject, "video": current_of[subject], "audio": mixed}, outputs=[op["output"]], depends_on=[prev_step],
                                     evidence=evidence_of([sd.id]), decision_ids=[sd.id], decision_id=sd.id, temporal_scope=scope)
                steps.append(mux)
                current_of[subject], last_of[subject], scope_of[subject] = op["output"], mux.id, scope
                summary.append(f"{sd.decision}: {op['events']} effect(s) ({len(ev['cuts'])} at cuts, {len(ev['emphasis'])} at numbers) in {len(chunks)} cue sheet(s)")

    def face_steps(asset: Any, current: str, after: Optional[str] = None) -> "tuple[str, Optional[str]]":
        """ADR-090: an approved (or pending) video.redact_faces on a source, before its trim (the rectangles are on the source timeline):
        one IR operation and three steps -- the segments cut out, their rectangles redacted, the pieces put back over the source."""
        nonlocal order
        d = next((x for x in decisions if x.subject == FACE_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == asset.id), None)
        if d is None:
            return current, None
        op = ir_redact_faces(asset.id, current, d)
        video_ops.append(op)
        scope = {"start": 0.0, "end": round(durations.get(asset.id, 0.0), 3)}
        segs = op["regions"]
        seg_ids = [f"{asset.id}_faces_seg{n:02d}" for n in range(1, len(segs) + 1)]
        blurred = [f"{asset.id}_faces_blur{n:02d}_{k}" for n, reg in enumerate(segs, start=1) for k in range(1, len(reg["rects"]) + 1)]
        last_pieces = [f"{asset.id}_faces_blur{n:02d}_{len(reg['rects'])}" for n, reg in enumerate(segs, start=1)]
        rp = {k: op[k] for k in ("mode", "blur_strength", "block_size") if k in op}
        prev: Optional[str] = after   # ADR-134: the step that made `current` (the microphones' mux), if any
        for sid, skill, params, ins, outs in (
                (f"step_faces_segment_{asset.id}", FACE_SEGMENT_SKILL, {"segments": len(segs)}, [current], seg_ids),
                (f"step_faces_blur_{asset.id}", FACE_BLUR_SKILL, {"rects": sum(len(x["rects"]) for x in segs), **rp}, seg_ids, blurred),
                (f"step_faces_composite_{asset.id}", FACE_COMPOSITE_SKILL, {"inserts": len(segs)}, [current] + last_pieces, [op["output"]])):
            order += 1
            steps.append(ProductionStep(id=sid, order=order, skill=skill, tool=tool_for(skill), inputs=ins, params={"asset": asset.id, **params}, outputs=outs,
                                        depends_on=[prev] if prev else [], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope))
            prev = sid
        summary.append(d.decision)
        return op["output"], prev
    def mic_steps(asset: Any, current: str) -> "tuple[str, Optional[str]]":
        """ADR-134: the clip's microphones (an approved / pending `audio.automix`): each microphone as a mono WAV at the clip's rate (a channel of
        the clip, or its own file), AUTOMIX of the floor / presenter microphones, and the mix muxed under the picture -- before the faces / the trim,
        so every later edit cuts the mixed sound with its picture. Returns (current, last step)."""
        nonlocal order
        d = next((x for x in decisions if x.subject == AUTOMIX_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == asset.id), None)
        if d is None:
            return current, None
        rec = ir_automix(asset.id, d, d.params["microphones"], current)
        automix_ops.append(rec)
        scope = {"start": 0.0, "end": round(durations.get(asset.id, 0.0), 3)}
        prev: List[str] = []
        for x in rec["microphones"]:
            order += 1
            sid = f"step_mic_{asset.id}_{x['id']}"
            steps.append(ProductionStep(id=sid, order=order, skill=MIC_EXTRACT_SKILL, tool=tool_for(MIC_EXTRACT_SKILL), inputs=[current] if "channel" in x else [],
                                        params={"asset": asset.id, "microphone": x["id"], **({"channel": x["channel"]} if "channel" in x else {"file": os.path.basename(x["path"])}),
                                                "sample_rate": rec["sample_rate"]},
                                        outputs=[x["output"]], depends_on=[], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope))
            prev.append(sid)
        order += 1
        am = ProductionStep(id=f"step_automix_{asset.id}", order=order, skill=AUTOMIX_SKILL, tool=tool_for(AUTOMIX_SKILL), inputs=[x["output"] for x in rec["microphones"]],
                            params={"asset": asset.id, "inputs": [x["id"] for x in rec["microphones"]], **{k: rec[k] for k in ("window_ms", "max_gain_rate_db_per_s", "hold_below_dbfs", "channels") if k in rec}},
                            outputs=[rec["output"]], depends_on=prev, evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope)
        order += 1
        mx = ProductionStep(id=f"step_automix_mux_{asset.id}", order=order, skill=AUDIO_MUX_SKILL, tool=tool_for(AUDIO_MUX_SKILL), inputs=[current, rec["output"]],
                            params={"asset": asset.id, "video": current, "audio": rec["output"]}, outputs=[rec["mux"]["output"]], depends_on=[am.id],
                            evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope)
        steps.extend([am, mx])
        summary.append(d.decision)
        return rec["mux"]["output"], mx.id

    def language_track_steps(asset: Any, remove: List[List[float]]) -> None:
        """ADR-134: the interpreters' language tracks of a clip (MIX_TRACKS over the floor mix and each interpreter microphone), each input cut first
        with the clip's trim (the removed ranges of its picture), written as one MKV of language-tagged tracks next to the programme."""
        nonlocal order
        rec = next((r for r in automix_ops if r["asset"] == asset.id), None)
        d = next((x for x in decisions if x.subject == TRACKS_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == asset.id), None)
        if rec is None or d is None:
            if d is not None:
                summary.append(f"{TRACKS_SUBJECT} of {asset.id} not planned: the automix it puts under the interpreters is not")
            return
        tr = ir_tracks(asset.id, d, rec_mics(rec, d), rec["output"], cut_ranges(remove) if remove else [])
        rec["language_tracks"] = tr
        rec["decision_ids"] = sorted(set(rec["decision_ids"]) | {d.id})
        dur = durations.get(asset.id, 0.0)
        ids = [d.id] + list(rec["decision_ids"])
        prev: List[str] = [f"step_automix_{asset.id}"]
        for x in tr["microphones"]:
            order += 1
            sid = f"step_mic_{asset.id}_{x['id']}"
            steps.append(ProductionStep(id=sid, order=order, skill=MIC_EXTRACT_SKILL, tool=tool_for(MIC_EXTRACT_SKILL), inputs=[asset.id] if "channel" in x else [],
                                        params={"asset": asset.id, "microphone": x["id"], **({"channel": x["channel"]} if "channel" in x else {"file": os.path.basename(x["path"])}),
                                                "sample_rate": rec["sample_rate"]},
                                        outputs=[x["output"]], depends_on=[], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id,
                                        temporal_scope={"start": 0.0, "end": round(dur, 3)}))
            prev.append(sid)
        ins = list(tr["inputs"])
        if tr.get("remove"):
            cut_prev = list(prev)
            for i, cut_id in dict.fromkeys(zip(list(ins), tr["cut"])):   # the floor is an input of every track: it is cut once
                order += 1
                sid = f"step_language_cut_{cut_id}"
                steps.append(ProductionStep(id=sid, order=order, skill="audio_cut", tool=tool_for("audio_cut"), inputs=[i], params={"asset": asset.id, "remove": tr["remove"]},
                                            outputs=[cut_id], depends_on=cut_prev, evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                                            temporal_scope={"start": 0.0, "end": kept_after_cut(dur, tr["remove"])}))
                prev.append(sid)
            ins = list(tr["cut"])
        order += 1
        st = ProductionStep(id=f"step_language_tracks_{asset.id}", order=order, skill=TRACKS_SKILL, tool=tool_for(TRACKS_SKILL), inputs=ins,
                            params={"asset": asset.id, "languages": [l["language"] for l in tr["languages"]], "levels": tr["levels"], "format": tr["format"]},
                            outputs=[tr["output"]], depends_on=prev, evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                            temporal_scope={"start": 0.0, "end": kept_after_cut(dur, tr["remove"]) if tr.get("remove") else round(dur, 3)})
        steps.append(st)
        outputs.append({"role": TRACKS_ROLE, "logical": tr["output"], "format": tr["format"],
                        "expected": {"source": asset.id, "languages": [l["language"] for l in tr["languages"]], "tracks": len(tr["languages"])}})
        summary.append(d.decision + (" (cut like the picture)" if tr.get("remove") else ""))

    def rec_mics(rec: Dict[str, Any], d: Decision) -> List[Dict[str, Any]]:
        return list((next((x for x in decisions if x.id in rec["decision_ids"] and x.subject == AUTOMIX_SUBJECT), d)).params.get("microphones") or [])

    def dub_steps(subject: str) -> None:
        """ADR-085: the `speech.dub` decision of a subject → one step (dubbing-skill DUB) and one IR `speech` operation on the subject's picture after
        its edits and before the finishing: the programme with its dialogue replaced (video stream-copied), on the same timeline."""
        nonlocal order
        for d in decided(subject, DUB_OP):
            out_id = f"{subject}_dub"
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            params = {k: d.params[k] for k in DUB_PARAMS if d.params.get(k) is not None}
            speech_ops.append(ir_dub_operation(subject, params, [d.id], current_of[subject], out_id, scope))
            order += 1
            st = ProductionStep(id=f"step_dub_{subject}", order=order, skill=DUB_SKILL, tool=tool_for(DUB_SKILL), inputs=[current_of[subject]],
                                params={"asset": subject, **params}, outputs=[out_id], depends_on=[last_of[subject]] if last_of.get(subject) else [],
                                evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id, temporal_scope=scope)
            steps.append(st)
            current_of[subject], last_of[subject], scope_of[subject] = out_id, st.id, scope
            summary.append(f"{d.decision} -- {d.params.get('lifecycle')}, needs confirmation")

    def image_insert_steps(subject: str, sources: List[str]) -> None:
        """ADR-070: the still of a `video.image_insert` decision → a silent clip at the picture's own frame / rate (video_image_insert),
        then the join of that clip and the finished picture in the decided order (video_concat). One IR operation records both; it runs
        after the finishing (colour / graphics / burnt-in subtitles) and before loudness, so the subject's timeline grows by the still."""
        nonlocal order
        for d in decided(subject, IMAGE_INSERT_OP):
            frame, _why = still_frame(techn.get(sources[0]) or {}, video_ops, subject) if sources else (None, "")
            w, h, fps = frame if frame is not None else (d.params["width"], d.params["height"], d.params["fps"])   # the plan's own ops first; the decision's frame otherwise
            dur = float(d.params["duration"])
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            total = round(float(scope["end"]) - float(scope["start"]) + dur, 3)
            still_id, out_id = f"{subject}_still", f"{subject}_image_insert"
            inputs = [still_id, current_of[subject]] if d.params["position"] == "before" else [current_of[subject], still_id]
            params = {"duration": dur, "position": d.params["position"], "width": w, "height": h, "fps": fps}
            video_ops.append(ir_operation(IMAGE_INSERT_OP, subject, params, [d.id], scope={"start": 0.0, "end": total}, input=current_of[subject], output=out_id,
                                          image=d.params["image"], inputs=inputs))
            order += 1
            ist = ProductionStep(id=f"step_image_insert_{subject}", order=order, skill=IMAGE_INSERT_SKILL, tool=tool_for(IMAGE_INSERT_SKILL), inputs=[],
                                 params={"asset": subject, "image": d.params["image"], **params}, outputs=[still_id], depends_on=[], evidence=evidence_of([d.id]),
                                 decision_ids=[d.id], decision_id=d.id)   # no scope on the subject's timeline: the still is its own source
            steps.append(ist)
            order += 1
            jst = ProductionStep(id=f"step_image_join_{subject}", order=order, skill=IMAGE_JOIN_SKILL, tool=tool_for(IMAGE_JOIN_SKILL), inputs=list(inputs),
                                 params={"asset": subject, "inputs": list(inputs), "width": w, "height": h, "fps": fps}, outputs=[out_id],
                                 depends_on=[x for x in (ist.id, last_of.get(subject)) if x], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id,
                                 temporal_scope={"start": 0.0, "end": total})
            steps.append(jst)
            current_of[subject], last_of[subject], scope_of[subject] = out_id, jst.id, {"start": 0.0, "end": total}
            summary.append(d.decision)

    def loudness_steps(subject: str, audio_path: bool = False) -> None:
        """The audio.loudness decision of a subject → one audio.loudness IR operation. On the audio production path the step's skill
        is audio_normalize (audio-production-skill NORMALIZE, with the tolerance the Skill re-measures against); otherwise the existing
        loudness_normalization (the reference engine's loudness tool). Same decision, same IR type; the compiler lowers by the plan's tool."""
        nonlocal order
        dur = (scope_of.get(subject) or {}).get("end") or durations.get(subject) or 0.0
        for d in decisions:
            if d.subject == "audio.loudness" and d.params.get("asset_id") == subject and d.decision.startswith("normalize"):
                op: Dict[str, Any] = {"type": "audio.loudness", "asset": subject, "target_lufs": d.params["target_lufs"], "true_peak": d.params["true_peak"]}
                params = {"asset": subject, "target_lufs": d.params["target_lufs"], "true_peak": d.params["true_peak"]}
                skill = "loudness_normalization"
                if audio_path:
                    skill = "audio_normalize"
                    op.update({"input": current_of[subject], "output": f"{subject}_loudnorm"})
                    for k in ("tolerance_lu", "sample_rate"):
                        if d.params.get(k) is not None:
                            op[k] = d.params[k]; params[k] = d.params[k]
                    op["temporal_scope"] = {"start": 0.0, "end": round(dur, 3)}
                ids = [d.id] + (extract_ids(subject) if audio_path else [])
                op["decision_ids"] = ids
                audio_ops.append(op)
                order += 1
                st = ProductionStep(id=f"step_loudness_{subject}", order=order, skill=skill, tool=tool_for(skill), inputs=[current_of[subject]],
                                    params=params, outputs=[f"{subject}_loudnorm"],
                                    depends_on=[last_of[subject]] if last_of.get(subject) else [], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                                    temporal_scope={"start": 0.0, "end": round(dur, 3)} if dur else None)
                steps.append(st)
                current_of[subject], last_of[subject] = st.outputs[0], st.id
                summary.append(f"Normalise audio to {d.params['target_lufs']:g} LUFS / {d.params['true_peak']:g} dBTP" + (" (audio-production)" if audio_path else ""))

    # ADR-073: voice-enhance-skill on the audio path -- bleed reduction once for all mixed inputs (as recorded), then per input
    # dereverberation and isolation, each right after that input's cut / filler removal and before the programme and the chain
    voice_decs = {op: [d for d in decisions if d.subject == op and d.type == "TRANSFORM" and d.status != "REJECTED"] for op in VOICE_OPERATIONS} if audio_production else {}
    bleed_dec = (voice_decs.get("voice.bleed_reduce") or [None])[0]
    if bleed_dec is not None and (audio_concat_dec is None or audio_concat_dec.subject != "audio.mix" or list(bleed_dec.params.get("inputs") or []) != list(audio_concat_dec.params.get("inputs") or [])):
        summary.append("voice.bleed_reduce not planned: it runs on exactly the inputs of the decided audio mix")
        bleed_dec = None
    bleed_step: List[str] = []

    def voice_steps(asset_id: str, current: str, last_step: Optional[str]) -> "tuple[str, Optional[str]]":
        """The voice-enhance steps of one input on the audio path, chained on its current output; returns the new (current, last step)."""
        nonlocal order
        if bleed_dec is not None and asset_id in (bleed_dec.params.get("inputs") or []):
            if not bleed_step:
                ins = list(bleed_dec.params["inputs"])
                ids = [bleed_dec.id] + [x for a in ins for x in extract_ids(a)]
                outs = [f"{a}_bleed_reduce" for a in ins]
                params = {k: bleed_dec.params[k] for k in VOICE_OPERATIONS["voice.bleed_reduce"]["params"] if bleed_dec.params.get(k) is not None}
                audio_ops.append(ir_voice_operation("voice.bleed_reduce", PROGRAMME_AUDIO, params, ids, inputs=ins, outputs=outs))
                order += 1
                st = ProductionStep(id=f"step_bleed_reduce_{PROGRAMME_AUDIO}", order=order, skill=VOICE_OPERATIONS["voice.bleed_reduce"]["skill"],
                                    tool=tool_for(VOICE_OPERATIONS["voice.bleed_reduce"]["skill"]), inputs=ins, params={"asset": PROGRAMME_AUDIO, "inputs": ins, **params},
                                    outputs=outs, depends_on=[], evidence=evidence_of(ids), decision_ids=ids, decision_id=bleed_dec.id)
                steps.append(st)
                bleed_step.append(st.id)
                summary.append(f"{bleed_dec.decision} -- {bleed_dec.params.get('lifecycle')}, needs confirmation")
            current, last_step = f"{asset_id}_bleed_reduce", bleed_step[0]
        for op in VOICE_PER_INPUT:
            d = next((x for x in voice_decs.get(op) or [] if x.params.get("asset_id") == asset_id), None)
            if d is None:
                continue
            spec = VOICE_OPERATIONS[op]
            name = op.split(".", 1)[1]
            out_id = f"{asset_id}_{name}"
            scope = dict(scope_of.get(asset_id) or {"start": 0.0, "end": round(durations.get(asset_id, 0.0), 3)})
            ids = [d.id] + extract_ids(asset_id)
            params = {k: d.params[k] for k in spec["params"] if d.params.get(k) is not None}
            audio_ops.append(ir_voice_operation(op, asset_id, params, ids, scope=scope, input=current, output=out_id))
            order += 1
            st = ProductionStep(id=f"step_{name}_{asset_id}", order=order, skill=spec["skill"], tool=tool_for(spec["skill"]), inputs=[current],
                                params={"asset": asset_id, **params}, outputs=[out_id], depends_on=[last_step] if last_step else [], evidence=evidence_of(ids),
                                decision_ids=ids, decision_id=d.id, temporal_scope=scope)
            steps.append(st)
            current, last_step = out_id, st.id
            scope_of[asset_id] = scope
            summary.append(f"{d.decision} -- {d.params.get('lifecycle')}, needs confirmation")
        return current, last_step

    def audio_steps(subject: str) -> None:
        """Audio production operations decided for `subject` (noise reduction → gain → channels → dynamics → fade in → fade out), chained on
        its current audio output."""
        nonlocal order
        for op_type in AUDIO_ORDER:
            if op_type == "audio.loudness":
                continue
            if op_type in ("audio.mono", "audio.stereo", "audio.downmix"):
                d = next((x for x in decisions if x.subject == "audio.channels" and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject and x.params.get("operation") == op_type), None)
            else:
                d = next((x for x in decisions if x.subject == op_type and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == subject), None)
            if d is None:
                continue
            spec = AUDIO_OPERATIONS[op_type]
            params = {k: v for k, v in d.params.items() if k in spec["params"]}
            out_id = f"{subject}_{op_type.split('.', 1)[1]}"
            scope = dict(scope_of.get(subject) or {"start": 0.0, "end": durations.get(subject, 0.0)})
            ids = [d.id] + extract_ids(subject)
            audio_ops.append(ir_audio_operation(op_type, subject, params, ids, scope=scope, input=current_of[subject], output=out_id))
            order += 1
            st = ProductionStep(id=f"step_{op_type.split('.', 1)[1]}_{subject}", order=order, skill=spec["skill"], tool=tool_for(spec["skill"]), inputs=[current_of[subject]],
                                params={"asset": subject, **params}, outputs=[out_id], depends_on=[last_of[subject]] if last_of.get(subject) else [],
                                evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id, temporal_scope=scope)
            steps.append(st)
            current_of[subject], last_of[subject], scope_of[subject] = out_id, st.id, scope
            summary.append(d.decision)

    def delivery_steps(subject: str, first: bool, single: bool) -> None:
        nonlocal order
        dur = (scope_of.get(subject) or {}).get("end") or durations.get(subject) or 0.0
        current, last_step = current_of[subject], last_of.get(subject)
        ex_ids = extract_ids(subject) if (subject in audio_subjects or subject == PROGRAMME_AUDIO) else []
        for d in decisions:
            if d.subject.startswith("delivery."):
                t = d.params
                ids = [d.id] + ex_ids
                if not any(x["id"] == t["id"] for x in delivery):
                    delivery.append({"id": t["id"], "preset": t.get("preset"), "platform": t.get("platform", "custom"), "artifact_type": t.get("artifact_type", "MASTER"), "decision_ids": ids,
                                     **{k: t[k] for k in ("set", "alpha_mode", "key", "qc", "aspect", "loudness", "loop_seam", "stinger") if k in t}})   # ADR-162: what a delivery preset adds (ADR-184: loop_seam, stinger)
                art = f"{subject}_delivery_{t['id']}"
                if t.get("loudness"):   # ADR-176: one loudness version of the finished picture (the video stream-copied), checked against its own target
                    lv = t["loudness"]
                    order += 1
                    ls = ProductionStep(id=f"step_loudness_{t['id']}" if single else f"step_loudness_{t['id']}_{subject}", order=order, skill="loudness_normalization",
                                        tool=tool_for("loudness_normalization"), inputs=[current], params={"target": t["id"], "target_lufs": lv["lufs"], "true_peak": lv["tp"]}, outputs=[art],
                                        depends_on=[last_step] if last_step else [], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                                        temporal_scope={"start": 0.0, "end": round(dur, 3)} if dur else None)
                    order += 1
                    chk = ProductionStep(id=f"step_check_{t['id']}" if single else f"step_check_{t['id']}_{subject}", order=order, skill="delivery_check",
                                         tool=tool_for("delivery_check"), inputs=[art], params={"platform": t.get("platform", "custom"), "target": t["id"], "target_lufs": lv["lufs"], "true_peak": lv["tp"]},
                                         outputs=[], depends_on=[ls.id], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id)
                    steps.extend([ls, chk])
                    outputs.append({"role": t.get("artifact_type", "MASTER"), "logical": art, "format": f"loudness:{lv['name']}", "expected": {"platform": t.get("platform", "custom"), "source": subject}})
                    if first:
                        summary.append(f"Loudness version '{lv['name']}' ({lv['lufs']:g} LUFS / {lv['tp']:g} dBTP): the picture copied, the audio normalised in two passes, checked with {', '.join(t['qc'])}")
                elif t.get("preset"):
                    order += 1
                    exp = ProductionStep(id=f"step_export_{t['id']}" if single else f"step_export_{t['id']}_{subject}", order=order, skill="delivery_export",
                                         tool=tool_for("delivery_export"), inputs=[current], params={"preset": t["preset"], "target": t["id"], **({"alpha_mode": t["alpha_mode"]} if t.get("alpha_mode") else {})},
                                         outputs=[art] + ([f"{art}_key"] if t.get("key") else []),   # ADR-162: a key-fill export writes the key beside the fill
                                         depends_on=[last_step] if last_step else [], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                                         temporal_scope={"start": 0.0, "end": round(dur, 3)} if dur else None)
                    cst = chapter_step(subject, t, art, exp, dur)   # ADR-137: chapters written into the exported file before it is checked
                    order += 1
                    chk = ProductionStep(id=f"step_check_{t['id']}" if single else f"step_check_{t['id']}_{subject}", order=order, skill="delivery_check",
                                         tool=tool_for("delivery_check"), inputs=[art], params={"platform": t.get("platform", "custom"), "target": t["id"]}, outputs=[],
                                         depends_on=[cst.id if cst else exp.id], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id)
                    steps.extend([exp] + ([cst] if cst else []) + [chk])
                    outputs.append({"role": t.get("artifact_type", "MASTER"), "logical": art, "format": t["preset"], "expected": {"platform": t.get("platform", "custom"), "source": subject}})
                    if t.get("key"):   # ADR-162: the key of a key-fill pair is a deliverable of its own, the same frames as the fill
                        outputs.append({"role": t.get("artifact_type", "MASTER"), "logical": f"{art}_key", "format": "key-fill:key", "expected": {"platform": t.get("platform", "custom"), "source": subject}})
                    if first:
                        summary.append(f"Export '{t['id']}' with preset {t['preset']} and check against {t.get('platform', 'custom')} spec"
                                       + (f" (delivery preset {t['set']}; qc-skill checks {', '.join(t['qc'])})" if t.get("set") else ""))
                elif current in raw_asset_ids and techn.get(subject, {}).get("video"):
                    # generic profile, genuinely untouched (no edit/loudness step ever ran): `current` still names
                    # the raw source asset, which ArtifactStore.check_path() (ADR-022) refuses to register directly
                    # since it lives outside the workspace. Materialize it with one real stream copy (ffmpeg-skill
                    # export.py --preset copy) instead of the alias below — same bytes, but now a real in-workspace
                    # file the deliverable's Artifact can point at. Requires a video stream (export.py dies without
                    # one), so a genuinely untouched pure-audio subject on the audio-production path still falls
                    # through to the alias branch unchanged.
                    order += 1
                    exp = ProductionStep(id=f"step_export_{t['id']}" if single else f"step_export_{t['id']}_{subject}", order=order, skill="delivery_export",
                                         tool=tool_for("delivery_export"), inputs=[current], params={"preset": "copy", "target": t["id"]}, outputs=[art],
                                         depends_on=[last_step] if last_step else [], evidence=evidence_of(ids), decision_ids=ids, decision_id=d.id,
                                         temporal_scope={"start": 0.0, "end": round(dur, 3)} if dur else None)
                    steps.append(exp)
                    outputs.append({"role": t.get("artifact_type", "MASTER"), "logical": art, "format": "source", "expected": {"platform": t.get("platform", "custom"), "source": subject}})
                    if first:
                        summary.append(f"Deliver '{t['id']}' as a stream copy of the untouched source (no platform preset)")
                else:
                    outputs.append({"role": t.get("artifact_type", "MASTER"), "logical": art, "format": "source", "expected": {"platform": t.get("platform", "custom"), "source": subject}})
                    if first:
                        summary.append(f"Deliver '{t['id']}' as processed (no platform preset)")

    # take selection (ADR-053): every pick decision lists its line's takes; the takes not picked and the music bed get no step. A pick's
    # trim is its decided keep range (speech span + handles, out point on the beat when snapped), cut frame-accurately when snapped.
    pick_decs = [d for d in decisions if d.subject == PICK_SUBJECT and d.type == "TRANSFORM"]
    snap_dec = next((d for d in decisions if d.subject == SNAP_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED"), None)
    # ADR-054: the join crossfades of the assembly; every crossfaded pick is cut frame-accurately (its audio is cut sample-accurately
    # around the same in / out points, so a keyframe cut would put the picture off its sound)
    xf_dec = next((d for d in decisions if d.subject == CROSSFADE_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED"), None) if concat_dec is not None else None
    take_crossfade: Optional[Dict[str, Any]] = None
    take_left_out = ({t["asset_id"] for d in pick_decs for t in d.params.get("takes") or []} - {d.params["asset_id"] for d in pick_decs}) \
        | {d.params["music_bed"] for d in pick_decs if d.params.get("music_bed")}
    # ADR-124: batch selects -- a clip with no kept shot (or not in the selects file) gets no step
    sel_decs = [d for d in decisions if d.subject == SELECTS_SUBJECT]
    sel_used = {d.params.get("asset_id") for d in sel_decs if d.type == "TRANSFORM"}
    sel_left_out = {a.id for a in analysis.assets if a.id not in sel_used} if sel_used else set()
    for asset in analysis.assets:
        if asset.id in take_left_out:
            summary.append(f"{asset.path.split('/')[-1]}: not used (a take that was not picked, or the music bed)")
            continue
        if asset.id in sel_left_out:
            summary.append(f"{asset.path.split('/')[-1]}: not used (no shot of it is kept in the selects)")
            continue
        if asset.id in extract_refused:
            summary.append(f"{asset.path.split('/')[-1]}: audio extraction was rejected; nothing is planned for it on the audio path")
            continue
        dur = asset.technical.get("duration") or 0.0
        start, end = 0.0, dur
        dec_ids: List[str] = []
        removed: List[List[float]] = []
        explicit_trim = False   # ADR-062: the user's own in / out range (edit.trim) is part of this trim
        for d in decisions:
            if d.params.get("asset_id") != asset.id:
                continue
            if d.subject == TRIM_OP and d.type == "TRANSFORM":
                start, end = max(start, float(d.params["start"])), min(end, float(d.params["end"]))
                dec_ids, explicit_trim = dec_ids + [d.id], True
                removed += [r for r in ([0.0, round(float(d.params["start"]), 3)], [round(float(d.params["end"]), 3), round(dur, 3)]) if r[1] > r[0]]
            if d.subject == "silence.leading":
                start, dec_ids = max(start, d.params["end"]), dec_ids + [d.id]
                removed.append([0.0, round(d.params["end"], 3)])
            if d.subject == "silence.trailing":
                end, dec_ids = min(end, d.params["start"]), dec_ids + [d.id]
                removed.append([round(d.params["start"], 3), round(dur, 3)])
            if d.subject == PICK_SUBJECT and d.type == "TRANSFORM":
                start, end = max(start, float(d.params["keep"][0])), min(end, float(d.params["keep"][1]))
                dec_ids = dec_ids + [d.id] + ([snap_dec.id] if snap_dec is not None else []) + ([xf_dec.id] if xf_dec is not None else [])
                removed += [r for r in ([0.0, round(start, 3)], [round(end, 3), round(dur, 3)]) if r[1] > r[0]]
        internal = sorted(([round(d.params["start"], 3), round(d.params["end"], 3)], d.id) for d in decisions
                          if d.params.get("asset_id") == asset.id and d.subject.startswith("silence.internal.") and d.decision.startswith("remove") and d.status != "REJECTED")
        # ADR-109: the seconds the agent derived from the AI's word ranges (rule word_ranges@1, recorded on the decision) are cut the same way
        word_cuts = sorted(([float(r[0]), float(r[1])], d.id) for d in decisions if d.subject == WORD_CUT_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED"
                           and d.params.get("asset_id") == asset.id for r in d.params.get("remove") or [])
        n_pauses = len(internal)
        internal = sorted(internal + word_cuts)
        # ADR-098: the editor's timeline read back -- this source is cut to exactly the editor's kept ranges, frame-accurate, instead of the
        # ranges the decisions above give (they stay in the plan, superseded for this source; rejecting the editor's cut restores them)
        editor_dec = next((d for d in decisions if d.subject == EDITOR_CUT_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED"
                           and d.params.get("asset_id") == asset.id), None) if asset.id not in audio_subjects else None
        # ADR-124: the kept shots of this clip (batch selects) are cut the same way as the editor's kept ranges: exactly these ranges, frame-accurate
        sel_dec = next((d for d in sel_decs if d.type == "TRANSFORM" and d.status != "REJECTED" and d.params.get("asset_id") == asset.id), None) \
            if editor_dec is None and asset.id not in audio_subjects else None
        if sel_dec is not None:
            editor_dec = sel_dec
        if editor_dec is not None:
            ek = [[round(float(s_), 3), round(float(e_), 3)] for s_, e_ in editor_dec.params["keep"]]
            start, end, dec_ids, internal = ek[0][0], ek[-1][1], [editor_dec.id], []
            removed = [r for r in ([[0.0, ek[0][0]]] + [[ek[i][1], ek[i + 1][0]] for i in range(len(ek) - 1)] + [[ek[-1][1], round(dur, 3)]]) if r[1] > r[0]]
        # ADR-099: the cut proposals the user approved on this source: subtracted from the kept ranges like the internal pauses, executed by
        # video-editing-skill CONDENSE (frame-accurate; the labelled spans are cut, everything outside the kept ranges by default)
        cond_dec = next((d for d in decisions if d.subject == CONDENSE_OP and d.type == "TRANSFORM" and d.status != "REJECTED"
                         and d.params.get("asset_id") == asset.id), None) if asset.id not in audio_subjects else None
        # ADR-123: the user's transcript selection on this source -- its frame-exact cuts are CONDENSE spans like approved proposals
        te_dec = next((d for d in decisions if d.subject == TRANSCRIPT_EDIT_OP and d.type == "TRANSFORM" and d.status != "REJECTED"
                       and d.params.get("asset_id") == asset.id), None)
        if te_dec is not None and asset.id in audio_subjects:
            raise ValueError(f"{asset.id}: a transcript edit cuts the picture and the sound together (video-editing-skill CONDENSE); this source is on the audio-production path")
        # ADR-160: the retake candidates still in the plan (one decision each; a rejected one is left in the picture) are CONDENSE spans too
        rt_decs = [d for d in decisions if d.subject == RETAKES_OP and d.type == "TRANSFORM" and d.status != "REJECTED" and d.params.get("asset_id") == asset.id]
        if rt_decs and asset.id in audio_subjects:
            raise ValueError(f"{asset.id}: retake candidates cut the picture and the sound together (video-editing-skill CONDENSE); this source is on the audio-production path")
        cond_spans = (list(cond_dec.params["spans"]) if cond_dec is not None else []) + (list(te_dec.params["spans"]) if te_dec is not None else []) \
            + [dict(d.params["span"]) for d in rt_decs]
        current = asset.id
        last_step: Optional[str] = None
        if asset.id not in audio_subjects:   # ADR-134: the microphones' automix becomes the clip's sound first; ADR-090: then the faces, before anything re-times it
            current, mic_last = mic_steps(asset, current)
            current, last_step = face_steps(asset, current, mic_last)
            last_step = last_step or mic_last
        audio_remove: List[List[float]] = []   # ADR-072: what this plan cuts out of the input's audio (the filler words' times follow it)
        if (dec_ids or internal or cond_spans) and end > start:
            keep = [[round(start, 3), round(end, 3)]] if editor_dec is None else [list(r) for r in ek]
            for (rs, re_), did in internal:   # cut each removal out of the kept ranges; the decision carries the range, the planner only subtracts
                nxt: List[List[float]] = []
                for ks, ke in keep:
                    if re_ <= ks or rs >= ke:
                        nxt.append([ks, ke])
                        continue
                    if rs > ks:
                        nxt.append([ks, rs])
                    if re_ < ke:
                        nxt.append([re_, ke])
                keep = nxt
                removed.append([rs, re_])
                if did not in dec_ids:   # a word-cut decision removes several ranges
                    dec_ids.append(did)
            keep = [k for k in keep if k[1] > k[0]]
            condensed: List[Dict[str, Any]] = []
            if cond_spans:
                keep, condensed = subtract_spans(keep, cond_spans, places=6 if te_dec is not None else 3)
                removed += [[r["start"], r["end"]] for r in condensed]
                dec_ids += [d.id for d in (cond_dec, te_dec, *rt_decs) if d is not None]
            if not keep:
                raise ValueError(f"{asset.id}: the approved proposals and the other cuts remove the whole source; nothing would be left to deliver")
            # ADR-144: the cut points the self-review moved (each a CONFIRM decision): a kept range's edge goes to the position cut_nudge@1 derived; the editor's
            # timeline and the selects keep their own exact ranges
            nudge_decs = [d for d in decisions if d.subject == NUDGE_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED" and d.params.get("asset_id") == asset.id] \
                if editor_dec is None and asset.id not in audio_subjects else []
            if nudge_decs:
                keep, applied, nprob = apply_nudges(keep, [d.params["nudge"] for d in nudge_decs], dur)
                applied_ids = [d.id for d in nudge_decs if d.params["nudge"] in applied]
                if applied:
                    removed = complement(keep, dur)
                    dec_ids += [x for x in applied_ids if x not in dec_ids]
                    summary.append(f"Moved {len(applied)} cut point(s) of {asset.path.split('/')[-1]} after the self-review of the render (pending confirmation)")
                summary += [f"{asset.path.split('/')[-1]}: a cut point was not moved: {x}" for x in nprob]
                start, end = keep[0][0], keep[-1][1]
            order += 1
            kept_total = sum(e - s for s, e in keep)
            if asset.id in audio_subjects:
                # audio production path: the same silence decisions as one audio.cut (explicit remove ranges; the Skill joins the remainder)
                remove = cut_ranges(removed)
                audio_remove = remove
                cut_ids = dec_ids + extract_ids(asset.id)
                audio_ops.append(ir_audio_operation("audio.cut", asset.id, {"remove": remove}, cut_ids, scope={"start": 0.0, "end": kept_after_cut(dur, remove)}, input=current, output=f"{asset.id}_cut"))
                st = ProductionStep(id=f"step_cut_{asset.id}", order=order, skill="audio_cut", tool=tool_for("audio_cut"), inputs=[current],
                                    params={"asset": asset.id, "remove": remove}, outputs=[f"{asset.id}_cut"], depends_on=[last_step] if last_step else [], evidence=evidence_of(cut_ids), decision_ids=cut_ids,
                                    decision_id=dec_ids[0], temporal_scope={"start": 0.0, "end": kept_after_cut(dur, remove)})
                scope_of[asset.id] = {"start": 0.0, "end": kept_after_cut(dur, remove)}
            else:
                # a beat-snapped join must land on its frame, not a keyframe; a crossfaded pick's picture must start where its audio is cut
                # ADR-062: the user's in / out points are cut where they were given (frame-accurate); one kept range is video-editing TRIM,
                # several (internal pauses removed inside it) stay the multi-range cut of silence_cleanup
                # ADR-109: a cut between words is far tighter than a pause, so a word cut is frame-accurate whatever precision is asked
                forced = bool(editor_dec is not None or cond_spans or (snap_dec is not None and snap_dec.id in dec_ids) or (xf_dec is not None and xf_dec.id in dec_ids)
                              or any(did in dec_ids for _, did in word_cuts)
                              # ADR-134: the interpreters' tracks are cut sample-accurately at the same ranges, so the picture is cut on them too
                              or any(x.subject == TRACKS_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and x.params.get("asset_id") == asset.id for x in decisions))
                accurate = bool(frame_accurate or explicit_trim or forced)
                trim_skill = TRIM_SKILL if (explicit_trim or editor_dec is not None) and len(keep) == 1 else "silence_cleanup"
                rec: Dict[str, Any] = {"type": "video.trim", "asset": asset.id, "keep": keep, "accurate": accurate, "decision_ids": dec_ids}
                # ADR-099: how this trim runs on video-editing-skill. CONDENSE when proposals were approved; the segment cache (frame-precision CUT,
                # one range included); the user's precision auto (stream copy where the copy lands within 0.2 s) unless the cut must be frame-accurate
                if cond_spans:
                    trim_skill, rec["condense"] = CONDENSE_SKILL, condensed
                elif segment_cache:
                    trim_skill, accurate, rec["accurate"], rec["precision"], rec["segment_cache"] = CUT_SKILL, True, True, "frame", True
                elif precision == "auto" and not forced:
                    trim_skill, accurate, rec["accurate"], rec["precision"] = (TRIM_SKILL if trim_skill == TRIM_SKILL else CUT_SKILL), False, False, "auto"
                elif precision == "smart":
                    # ADR-106: smart is frame-accurate (the partial GOPs at each cut point re-encoded, the whole GOPs between copied, checked against
                    # the source; else the whole cut re-encoded, reported), so a cut the plan needs frame-accurate may take it too. Only when asked.
                    trim_skill, accurate, rec["accurate"], rec["precision"] = (TRIM_SKILL if trim_skill == TRIM_SKILL else CUT_SKILL), True, True, "smart"
                video_ops.append(rec)
                st = ProductionStep(id=f"step_trim_{asset.id}", order=order, skill=trim_skill, tool=tool_for(trim_skill), inputs=[current],
                                    params={"asset": asset.id, "keep": keep, "removed": removed, "accurate": accurate,
                                            **{k: rec[k] for k in ("precision", "segment_cache", "condense") if k in rec}}, outputs=[f"{asset.id}_trim"],
                                    depends_on=[last_step] if last_step else [], evidence=evidence_of(dec_ids), decision_ids=dec_ids, decision_id=dec_ids[0],
                                    temporal_scope={"start": keep[0][0], "end": keep[-1][1]})
                scope_of[asset.id] = {"start": 0.0, "end": round(kept_total, 3)}
            steps.append(st)
            current, last_step = st.outputs[0], st.id
            if te_dec is not None:
                summary.append(f"Cut the {len(te_dec.params['spans'])} range(s) of speech the user selected in the transcript out of {asset.path.split('/')[-1]} "
                               f"({float(te_dec.params['summary'].get('removed_seconds') or 0):.3f}s, video-editing CONDENSE; the transcript and subtitles are retimed after the render)")
            if cond_dec is not None:
                summary.append(f"Cut the {len(cond_dec.params['spans'])} approved proposal(s) out of {asset.path.split('/')[-1]} ({sum(r['end'] - r['start'] for r in condensed):.2f}s, "
                               "video-editing CONDENSE; every other proposal is left in)")
            summary.append(f"Trim {asset.path.split('/')[-1]} to {start:.2f}-{end:.2f}s (removes {dur - kept_total:.2f}s" + (" to the kept shots of the selects" if sel_dec is not None else " as the editor's timeline" if editor_dec is not None else " outside the requested in / out range" if explicit_trim else " in all" if cond_spans else " of silence")
                           + (f", {n_pauses} internal pause(s) pending confirmation" if n_pauses and editor_dec is None else "")
                           + (f", {len(word_cuts)} range(s) around the words the AI chose to cut, pending confirmation" if word_cuts and editor_dec is None else "") + (", audio-production cut" if asset.id in audio_subjects else "") + ")")
        fr_dec = next((d for d in decisions if d.subject == "audio.filler_remove" and d.type == "TRANSFORM" and d.status != "REJECTED" and d.params.get("asset_id") == asset.id), None) \
            if asset.id in audio_subjects else None
        if fr_dec is not None:
            # ADR-072: the transcript's word timings carried onto the cut audio's timeline; the Skill matches the lexicon and joins the rest
            tr = next((o for o in analysis.observations if o.id == fr_dec.params.get("transcript_id")), None)
            words, _, _ = transcript_words(((tr.data or {}).get("segments") or []) if tr is not None else [])
            words, dropped = words_after_cut(words or [], audio_remove, dur)
            if not words:
                summary.append(f"{asset.path.split('/')[-1]}: no recognised word is left after the cut; no filler removal")
            else:
                fr_ids = [fr_dec.id] + extract_ids(asset.id)
                scope = dict(scope_of.get(asset.id) or {"start": 0.0, "end": round(dur, 3)})
                p_fr = {"words": words, "lexicon": fr_dec.params["lexicon"], **{k: fr_dec.params[k] for k in ("pad", "merge_gap", "declick_ms") if k in fr_dec.params}}
                out_id = f"{asset.id}_filler_remove"
                audio_ops.append(ir_audio_operation("audio.filler_remove", asset.id, p_fr, fr_ids, scope=scope, input=current, output=out_id))
                order += 1
                st = ProductionStep(id=f"step_filler_remove_{asset.id}", order=order, skill="audio_filler_remove", tool=tool_for("audio_filler_remove"), inputs=[current],
                                    params={"asset": asset.id, "lexicon": p_fr["lexicon"], **{k: p_fr[k] for k in ("pad", "merge_gap", "declick_ms") if k in p_fr}, "word_count": len(words)},
                                    outputs=[out_id], depends_on=[last_step] if last_step else [], evidence=evidence_of(fr_ids), decision_ids=fr_ids, decision_id=fr_dec.id,
                                    temporal_scope=scope)
                steps.append(st)
                current, last_step = out_id, st.id
                summary.append(f"Remove filler words from {asset.path.split('/')[-1]} at {len(words)} recognised word timing(s)" + (f" ({dropped} word(s) inside the cut left out)" if dropped else "")
                               + f"; at most {scope['end']:.2f}s remain (what is removed is matched by audio-production)")
        if asset.id in audio_subjects and voice_decs:
            current, last_step = voice_steps(asset.id, current, last_step)
        if asset.id not in audio_subjects:   # ADR-134: the interpreters' tracks, cut with the clip's trim (the ranges its picture loses)
            language_track_steps(asset, [list(r) for r in removed] if (dec_ids or internal or cond_spans) and end > start else [])
        current_of[asset.id] = current
        if last_step:
            last_of[asset.id] = last_step
        if asset.id in audio_subjects:
            if audio_concat_dec is None:
                audio_steps(asset.id)
                loudness_steps(asset.id, audio_path=True)
                delivery_steps(asset.id, first=asset is analysis.assets[0], single=len(analysis.assets) == 1)
        elif concat_dec is None and switch_dec is None and grid_dec is None:
            edit_steps(asset.id, [asset.id])
            dub_steps(asset.id)
            finishing_steps(asset.id, [asset.id])
            image_insert_steps(asset.id, [asset.id])
            loudness_steps(asset.id)
            delivery_steps(asset.id, first=asset is analysis.assets[0], single=len(analysis.assets) == 1)
            timeline_steps(asset.id, [asset.id])
            nle_steps(asset.id, [asset.id])
            thumbnail_steps(asset.id, [asset.id])
            qc_steps(asset.id, qc_tolerance_lu)
            publish_steps(asset.id)
    def crossfade_steps(xd: Decision, concat_step: str, total: float) -> Dict[str, Any]:
        """ADR-054: each pick's audio span (its picture range + the join handles) cut out of its source (audio-production CUT), the spans
        of every run of crossfaded joins joined with the crossfade (CONCAT), the runs joined without one, and the result muxed under the
        assembled picture (skill audio_mux). The picture and its cut list are not touched. Returns the IR record."""
        nonlocal order
        xp = xd.params
        ids = [xd.id]
        span_out: Dict[str, str] = {}
        step_of: Dict[str, str] = {}
        spans: List[Dict[str, Any]] = []
        for sp in xp["spans"]:
            a = sp["asset_id"]
            dur = durations.get(a, 0.0)
            remove = [[round(x, 6), round(y, 6)] for x, y in ([0.0, sp["audio"][0]], [sp["audio"][1], dur]) if y - x > 1e-6]
            rec = {"asset": a, "video": list(sp["video"]), "audio": list(sp["audio"]), "in_handle": sp["in_handle"], "out_handle": sp["out_handle"],
                   "programme_start": sp["programme_start"], "remove": remove}
            if remove:
                out_id = f"{a}_xfade_audio"
                order += 1
                st_ = ProductionStep(id=f"step_xfade_audio_{a}", order=order, skill="audio_cut", tool=tool_for("audio_cut"), inputs=[a], params={"asset": a, "remove": remove},
                                     outputs=[out_id], depends_on=[], evidence=evidence_of(ids), decision_ids=ids, decision_id=xd.id,
                                     temporal_scope={"start": round(sp["audio"][0], 6), "end": round(sp["audio"][1], 6)})
                steps.append(st_)
                span_out[a], step_of[out_id] = out_id, st_.id
                rec["output"] = out_id
            else:
                span_out[a] = a   # the whole source is the span: CONCAT reads the source itself
                rec["output"] = a
            spans.append(rec)
        final_id = f"{PROGRAMME}_xfade_audio"
        concats: List[Dict[str, Any]] = []
        runs = [list(r) for r in xp["runs"]]
        elements: List[str] = []
        for k, run in enumerate(runs):
            ins = [span_out[xp["spans"][i]["asset_id"]] for i in run]
            if len(run) == 1:
                elements.append(ins[0])
                continue
            out_id = final_id if len(runs) == 1 else f"{PROGRAMME}_xfade_run{k + 1}"
            concats.append({"output": out_id, "inputs": ins, "crossfade": float(xp["crossfade"])})
            elements.append(out_id)
        if len(elements) >= 2:
            concats.append({"output": final_id, "inputs": elements, "crossfade": 0.0})
        for c in concats:
            order += 1
            st_ = ProductionStep(id=f"step_xfade_concat_{c['output']}", order=order, skill="audio_concat", tool=tool_for("audio_concat"), inputs=list(c["inputs"]),
                                 params={"asset": c["output"], "inputs": list(c["inputs"]), "crossfade": c["crossfade"]}, outputs=[c["output"]],
                                 depends_on=[step_of[i] for i in c["inputs"] if i in step_of], evidence=evidence_of(ids), decision_ids=ids, decision_id=xd.id)
            steps.append(st_)
            step_of[c["output"]] = st_.id
        mux_out = f"{PROGRAMME}_xfade"
        order += 1
        st_ = ProductionStep(id=f"step_xfade_mux_{PROGRAMME}", order=order, skill=AUDIO_MUX_SKILL, tool=tool_for(AUDIO_MUX_SKILL), inputs=[current_of[PROGRAMME], final_id],
                             params={"asset": PROGRAMME, "video": current_of[PROGRAMME], "audio": final_id}, outputs=[mux_out],
                             depends_on=[concat_step, step_of[final_id]], evidence=evidence_of(ids), decision_ids=ids, decision_id=xd.id,
                             temporal_scope={"start": 0.0, "end": round(total, 3)})
        steps.append(st_)
        current_of[PROGRAMME], last_of[PROGRAMME] = mux_out, st_.id
        summary.append(f"Crossfade the audio at {xp['crossfaded']} of {len(xp['joins'])} join(s) ({float(xp['crossfade']):g}s; picture cuts unchanged, audio muxed back in sync)")
        return {"type": CROSSFADE_SUBJECT, "asset": PROGRAMME, "crossfade": float(xp["crossfade"]), "spans": spans, "joins": [dict(j) for j in xp["joins"]], "concats": concats,
                "audio": final_id, "mux": {"video": PROGRAMME, "audio": final_id, "output": mux_out}, "timeline_duration": round(total, 6), "decision_ids": ids}

    if audio_concat_dec is not None:
        # ---- audio programme: the cut audio of every input, in the decided order (concat), or every input summed from 0 s (mix, ADR-063);
        # later audio operations apply to it
        inputs = list(audio_concat_dec.params["inputs"])
        lengths = {a: (scope_of.get(a) or {}).get("end") or durations.get(a, 0.0) for a in inputs if a != BGM_INPUT}
        bgm_dec = next((d for d in decisions if d.subject == BGM_SUBJECT and d.type == "TRANSFORM" and d.status != "REJECTED"), None)
        if BGM_INPUT in inputs:   # ADR-092: sound-design-skill's bed, made at the mix's length (its first input's) before the mix places it
            length = round(float(lengths.get(inputs[0]) or 0.0), 3)
            lengths[BGM_INPUT] = length
            if bgm_dec is not None:
                op = ir_bgm(bgm_dec, length)
                audio_ops.append(op)
                sk = bgm_skill_of(bgm_dec.params)
                order += 1
                bst = ProductionStep(id=f"step_bgm_{BGM_INPUT}", order=order, skill=sk, tool=tool_for(sk), inputs=[],
                                     params={"asset": BGM_INPUT, **{k: op[k] for k in ("library", "prompt", "tags", "mood", "file", "crossfade", "seed", "duration") if k in op}},
                                     outputs=[BGM_OUTPUT], depends_on=[], evidence=evidence_of([bgm_dec.id]), decision_ids=[bgm_dec.id], decision_id=bgm_dec.id,
                                     temporal_scope={"start": 0.0, "end": length})
                steps.append(bst)
                current_of[BGM_INPUT], last_of[BGM_INPUT] = BGM_OUTPUT, bst.id
                summary.append(bgm_dec.decision + f" ({length:.2f}s)")
            else:
                current_of[BGM_INPUT] = BGM_OUTPUT
        op_type = audio_concat_dec.subject
        name = op_type.split(".", 1)[1]
        if op_type == "audio.mix":
            segments, total = mix_segments(inputs, lengths)
            p_ = {k: audio_concat_dec.params[k] for k in ("levels", "duck") if audio_concat_dec.params.get(k)}   # ADR-072: MIX.duck rides with the levels
        else:
            cf = float(audio_concat_dec.params.get("crossfade") or 0.0)
            segments, total = audio_concat_segments(inputs, lengths, cf)
            p_ = {"crossfade": cf}
        scope = {"start": 0.0, "end": total}
        cat_ids = [audio_concat_dec.id] + extract_ids(PROGRAMME_AUDIO) + ([bgm_dec.id] if BGM_INPUT in inputs and bgm_dec is not None else [])
        audio_ops.append(ir_audio_operation(op_type, PROGRAMME_AUDIO, p_, cat_ids, scope=scope, inputs=inputs, output=PROGRAMME_AUDIO, segments=segments, timeline_duration=total))
        order += 1
        skill = AUDIO_OPERATIONS[op_type]["skill"]
        st = ProductionStep(id=f"step_{name}_{PROGRAMME_AUDIO}", order=order, skill=skill, tool=tool_for(skill), inputs=[current_of[a] for a in inputs],
                            params={"asset": PROGRAMME_AUDIO, "inputs": inputs, **p_}, outputs=[PROGRAMME_AUDIO],
                            depends_on=[last_of[a] for a in inputs if last_of.get(a)], evidence=evidence_of(cat_ids), decision_ids=cat_ids, decision_id=audio_concat_dec.id,
                            temporal_scope=scope)
        steps.append(st)
        current_of[PROGRAMME_AUDIO], last_of[PROGRAMME_AUDIO], scope_of[PROGRAMME_AUDIO] = PROGRAMME_AUDIO, st.id, scope
        durations[PROGRAMME_AUDIO] = total
        summary.append(f"Mix the audio of {' + '.join(inputs)} into one programme ({total:.2f}s, as long as {inputs[0]})" if op_type == "audio.mix"
                       else f"Join the audio of {' + '.join(inputs)} into one programme ({total:.2f}s)")
        audio_steps(PROGRAMME_AUDIO)
        loudness_steps(PROGRAMME_AUDIO, audio_path=True)
        delivery_steps(PROGRAMME_AUDIO, first=True, single=True)
    if concat_dec is not None:
        # ---- multi-source timeline: the trimmed inputs, in the decided order, become one programme; later operations apply to it
        inputs = list(concat_dec.params["inputs"])
        params = {k: v for k, v in concat_dec.params.items() if k in OPERATIONS["video.concat"]["params"]}
        made = [a for a in inputs if a in ai_sources]
        if made and not any(params.get(k) for k in ("width", "height", "fps")):
            # ADR-099 (contract.ai_generated.normalisation): a generated clip is conformed to the edit's format, not the other way round -- the frame
            # and rate of the first input that is not declared AI-generated are named on the CONCAT, so a generated first clip does not decide them
            ref = next((a for a in inputs if a not in ai_sources), None)
            v_ = ((techn.get(ref) or {}).get("video") or {}) if ref else {}
            if v_.get("width") and v_.get("height"):
                params["width"], params["height"] = int(v_["width"]) // 2 * 2, int(v_["height"]) // 2 * 2
                if v_.get("fps"):
                    params["fps"] = concat_fps(v_["fps"])   # ADR-120: the exact rate ("30000/1001"), not the probe's 3-decimal float
                summary.append(f"Conform the AI-generated input(s) {', '.join(made)} to {ref}'s {params['width']}x{params['height']}" + (f" @ {float(v_['fps']):g} fps" if params.get("fps") else ""))
        # ADR-115: placed on the output frame grid the way video-editing-skill joins (contract.whole_frames): params.fps, else the first input's rate
        segments, total = concat_segments(inputs, video_ops, durations, params.get("transition"), rate=programme_rate(inputs, techn, ai_sources, params),
                                          input_rates={a: input_rate(techn.get(a)) for a in inputs})
        scope = {"start": 0.0, "end": total}
        # a concat assembled from take picks (ADR-053) cites them too: a rejected pick makes the assembly rejected-cited, a pending one keeps it PROPOSED
        known_ids = {x.id for x in decisions}
        cat_ids = [concat_dec.id] + [x for x in concat_dec.params.get("picks") or [] if x in known_ids]
        video_ops.append(ir_operation("video.concat", PROGRAMME, params, cat_ids, scope=scope, inputs=inputs, output=PROGRAMME, segments=segments, timeline_duration=total))
        order += 1
        st = ProductionStep(id=f"step_concat_{PROGRAMME}", order=order, skill="video_concat", tool=tool_for("video_concat"), inputs=[current_of[a] for a in inputs],
                            params={"asset": PROGRAMME, "inputs": inputs, **params}, outputs=[PROGRAMME],
                            depends_on=[last_of[a] for a in inputs if last_of.get(a)], evidence=evidence_of(cat_ids), decision_ids=cat_ids, decision_id=concat_dec.id,
                            temporal_scope=scope)
        steps.append(st)
        current_of[PROGRAMME], last_of[PROGRAMME], scope_of[PROGRAMME] = PROGRAMME, st.id, scope
        durations[PROGRAMME] = total
        summary.append(f"Join {' + '.join(inputs)} into one programme ({total:.2f}s)")
        if xf_dec is not None:
            take_crossfade = crossfade_steps(xf_dec, st.id, total)
        edit_steps(PROGRAMME, inputs)
        dub_steps(PROGRAMME)
        finishing_steps(PROGRAMME, inputs)
        image_insert_steps(PROGRAMME, inputs)
        loudness_steps(PROGRAMME)
        delivery_steps(PROGRAMME, first=True, single=True)
        timeline_steps(PROGRAMME, inputs)
        nle_steps(PROGRAMME, inputs)
        thumbnail_steps(PROGRAMME, inputs)
        qc_steps(PROGRAMME, qc_tolerance_lu)
        publish_steps(PROGRAMME)
    if switch_dec is not None:
        # ---- explicit camera switch (ADR-045): unlike concat, the programme's duration is the (trimmed) reference input's
        # own duration, not a sum of segments -- multicam cuts between already-aligned sources on the reference timeline.
        inputs = list(switch_dec.params["inputs"])
        params = {k: v for k, v in switch_dec.params.items() if k in OPERATIONS["video.switch"]["params"]}
        total = kept_duration(video_ops, inputs[0], durations.get(inputs[0], 0.0))
        scope = {"start": 0.0, "end": total}
        video_ops.append(ir_operation("video.switch", PROGRAMME, params, [switch_dec.id], scope=scope, inputs=inputs, output=PROGRAMME, timeline_duration=total))
        order += 1
        st = ProductionStep(id=f"step_switch_{PROGRAMME}", order=order, skill="camera_switch", tool=tool_for("camera_switch"), inputs=[current_of[a] for a in inputs],
                            params={"asset": PROGRAMME, "inputs": inputs, **params}, outputs=[PROGRAMME],
                            depends_on=[last_of[a] for a in inputs if last_of.get(a)], evidence=evidence_of([switch_dec.id]), decision_ids=[switch_dec.id], decision_id=switch_dec.id,
                            temporal_scope=scope)
        steps.append(st)
        current_of[PROGRAMME], last_of[PROGRAMME], scope_of[PROGRAMME] = PROGRAMME, st.id, scope
        durations[PROGRAMME] = total
        summary.append(f"Switch {' + '.join(inputs)} into one programme per {params['switch']} ({total:.2f}s)")
        edit_steps(PROGRAMME, inputs)
        dub_steps(PROGRAMME)
        finishing_steps(PROGRAMME, inputs)
        image_insert_steps(PROGRAMME, inputs)
        loudness_steps(PROGRAMME)
        delivery_steps(PROGRAMME, first=True, single=True)
        thumbnail_steps(PROGRAMME, inputs)
        qc_steps(PROGRAMME, qc_tolerance_lu)
        publish_steps(PROGRAMME)
    if grid_dec is not None:
        # ---- explicit comparison grid (ADR-046): unlike concat, the programme's duration is the shortest (trimmed) input's own
        # duration by default -- grid.py runs only as long as its shortest clip unless --pad holds every shorter cell's last frame
        # out to the longest clip's duration.
        inputs = list(grid_dec.params["inputs"])
        params = {k: v for k, v in grid_dec.params.items() if k in OPERATIONS["video.grid"]["params"]}
        kept = [kept_duration(video_ops, a, durations.get(a, 0.0)) for a in inputs]
        total = max(kept) if params.get("pad") else min(kept)
        scope = {"start": 0.0, "end": total}
        video_ops.append(ir_operation("video.grid", PROGRAMME, params, [grid_dec.id], scope=scope, inputs=inputs, output=PROGRAMME, timeline_duration=total))
        order += 1
        st = ProductionStep(id=f"step_grid_{PROGRAMME}", order=order, skill="video_grid", tool=tool_for("video_grid"), inputs=[current_of[a] for a in inputs],
                            params={"asset": PROGRAMME, "inputs": inputs, **params}, outputs=[PROGRAMME],
                            depends_on=[last_of[a] for a in inputs if last_of.get(a)], evidence=evidence_of([grid_dec.id]), decision_ids=[grid_dec.id], decision_id=grid_dec.id,
                            temporal_scope=scope)
        steps.append(st)
        current_of[PROGRAMME], last_of[PROGRAMME], scope_of[PROGRAMME] = PROGRAMME, st.id, scope
        durations[PROGRAMME] = total
        summary.append(f"Composite {' + '.join(inputs)} into a {params['cols']}x{params['rows']} grid programme ({total:.2f}s)")
        edit_steps(PROGRAMME, inputs)
        dub_steps(PROGRAMME)
        finishing_steps(PROGRAMME, inputs)
        image_insert_steps(PROGRAMME, inputs)
        loudness_steps(PROGRAMME)
        delivery_steps(PROGRAMME, first=True, single=True)
        thumbnail_steps(PROGRAMME, inputs)
        qc_steps(PROGRAMME, qc_tolerance_lu)
        publish_steps(PROGRAMME)
    # ---- ecosystem jobs handed off (ADR-057): one step per requested job, on the request's assets, with no tool (BLOCKED; the
    # plan's handoff names the owning package and its install command). It waits on nothing and produces nothing the agent tracks.
    # ADR-083 / ADR-086 / ADR-090: a measurement an explicit requirement asked for that no tool can run here (`handoff: true`) takes the same step
    for d in [x for x in decisions if (x.subject.startswith(JOB_PREFIX) or x.params.get("handoff") is True) and x.type == "TRANSFORM" and x.status != "REJECTED"]:
        skill = d.params["skill"]
        order += 1
        steps.append(ProductionStep(id=f"step_job_{skill}", order=order, skill=skill, tool=tool_for(skill), inputs=[a.id for a in analysis.assets],
                                    params=dict(d.params.get("args") or {}), outputs=[], depends_on=[], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id))
        summary.append(f"Hand off {skill} ({d.subject}): " + ("not runnable here" if d.params.get("handoff") else "no adapter here") + "; see the plan's handoff")
    # ---- ADR-095: a document verified by artifacts-skill (read-only; QA gates on its checks). It waits on nothing and produces nothing
    documents: List[Dict[str, Any]] = []
    for d in [x for x in decisions if x.subject == DOCUMENT_SUBJECT and x.type == "DELIVER" and x.status != "REJECTED"]:
        doc_id = d.params["asset_id"]
        documents.append({"id": doc_id, "path": d.params["path"], "name": d.params["name"], "sha256": d.params["sha256"],
                          **({"preset": d.params["preset"]} if d.params.get("preset") else {}), "decision_ids": [d.id]})
        order += 1
        steps.append(ProductionStep(id=f"step_document_verify_{doc_id}", order=order, skill=DOCUMENT_SKILL, tool=tool_for(DOCUMENT_SKILL), inputs=[],
                                    params={"document": doc_id, "name": d.params["name"], **({"preset": d.params["preset"]} if d.params.get("preset") else {})},
                                    outputs=[], depends_on=[], evidence=evidence_of([d.id]), decision_ids=[d.id], decision_id=d.id))
        summary.append(d.decision)
    # ADR-139: the paper edit's report -- lines said differently (both texts), lines with no take, takes like no line
    script_picks = [x for x in decisions if x.subject == PICK_SUBJECT and x.type == "TRANSFORM" and x.status != "REJECTED" and (x.params.get("script") or {}).get("differences")]
    for x in sorted(script_picks, key=lambda d_: d_.params["line"]):
        sp = x.params["script"]
        summary.append(f"Script line {sp['line']} is said differently (confirm to keep it as said; reject to cut it and retake): script \u201c{sp['text']}\u201d / spoken \u201c{sp['spoken']}\u201d")
    for x in [x for x in decisions if x.subject in ("script.missing", "script.unplaced")]:
        summary.append(x.decision)
    clip_decs = [x for x in decisions if x.subject.startswith("shorts.clip.") and x.type == "TRANSFORM" and x.status != "REJECTED"]
    if clip_decs:   # ADR-138: the clips are rendered after this plan, each as a project of its own (Service.render_shorts)
        summary.append(f"Make {len(clip_decs)} vertical {clip_decs[0].params.get('platform')} clip(s), each a project of its own after its approval: "
                       + "; ".join(f"{d.params['start']:.1f}-{d.params['end']:.1f}s \u201c{d.params['hook']}\u201d" for d in clip_decs))
    if chapter_dec is not None and not chapters_rec:
        summary.append("Chapters are not written: the plan has no delivery target with a preset to write them into")
    if blocked:
        summary.append("BLOCKED: " + "; ".join(d.reason for d in blocked))
    if no_tool:
        summary.append("BLOCKED: no executable tool selected for skill(s) " + ", ".join(no_tool) + " (see `video-agent skills`)")
    if not steps:
        summary.append("Nothing to do: no technical clean-up needed and no delivery preset requested")
    step_dicts = [s.to_dict() for s in steps]
    dec_ids_all = sorted({i for s in steps for i in s.decision_ids})
    event_ids = sorted({e for s in steps for e in s.evidence if e.startswith("evt_")})
    cons = list(constraints or [])
    plan = ProductionPlan(id=ProductionPlan.make_id(project_id, version, step_dicts, cons), project_id=project_id, version=version, status="DRAFT",
                          objective=objective, inputs=[a.id for a in analysis.assets], steps=step_dicts, outputs=outputs, decisions=dec_ids_all, events=event_ids,
                          constraints=[{"id": c.get("id"), "key": c.get("key"), "value": c.get("value")} for c in cons],
                          provenance={"generator": PLANNER_ID, "created_at": now_iso(), "decision_ids": dec_ids_all, "event_ids": event_ids,
                                      "evidence": sorted({e for s in steps for e in s.evidence})}, summary=summary)
    return {"ai_generated": {a: dict(v) for a, v in sorted(ai_sources.items())}, "plan": plan.to_dict(), "version": version, "steps": step_dicts, "summary": summary, "video_ops": video_ops, "audio_ops": audio_ops, "speech_ops": speech_ops, "publish": dict(publish_rec) if publish_rec else None,
            "chapters": dict(chapters_rec) if chapters_rec.get("chapters") else None, "nle": list(nle_recs), "delivery": delivery,
            "captions_ops": captions_ops, "graphics_ops": graphics_ops, "color_ops": color_ops, "qc": qc_plan, "timelines": timelines, "take_crossfade": take_crossfade,
            "documents": documents, "automix": automix_ops}
