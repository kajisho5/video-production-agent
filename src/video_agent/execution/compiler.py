"""Compiler: Project IR → ordered Operations with typed adapter args. Fixed order per subject:
trim → concat → edits → dub (ADR-085) → colour → graphics → captions (sidecar, burn-in or soft track) → a joined still (ADR-070) → loudness → export → check → timeline → thumbnail → QC gate.
Paths for intermediates are decided here; no engine flags appear here.

Idempotency keys are chained: key(op) = H(source fingerprint, tool, args, tool version, keys of the ops that
produced its inputs). Changing the trim therefore changes the loudness key too, so a resumed job can never reuse
an output whose upstream changed. Operation ids are deterministic (H(tool, args, inputs)) so provenance and
job records can be matched across compiles."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..agent.audio import AUDIO_ORDER, OPERATIONS as AUDIO_OPERATIONS, PROGRAMME_AUDIO, PROGRAMME_OPS as AUDIO_PROGRAMME_OPS, TOOL as AUDIO_TOOL
from ..agent import delivery_presets as dpresets
from ..agent.editing import (CONDENSE_KEEP_LABEL, CONDENSE_SKILL, IMAGE_INSERT_OP, IMAGE_INSERT_SKILL, IMAGE_JOIN_SKILL, OPERATIONS, PROGRAMME, SINGLE_SOURCE_ORDER, TRIM_SKILL,
                             TRIM_SKILLS, delivery_subjects)
from ..agent.finishing import COLOR_ALPHA_CONTAINERS, COLOR_OPERATIONS, COLOR_ORDER, COLOR_TOOL, GRAPHICS_SKILL, GRAPHICS_TOOL, THUMBNAIL_FRAME_TOOL
from ..agent.chapters import SKILL as CHAPTERS_SKILL, TOOL_NAME as CHAPTERS_TOOL_NAME
from ..agent.finishing import THUMBNAIL_BATCH_TOOL, THUMBNAIL_TOOL_OF, thumbnail_skill_of
from ..agent.qc import PACKAGE_KIND, PACKAGE_TYPES, QC_SKILL, QC_TOOL, package_rules, rules_for_subject, sidecar_rules
from ..agent.subtitles import BURN_SKILL, GENERATE_SKILL, GENERATE_TOOL, MUX_SKILL, RENDER_TOOL, SIDECAR_EXTENSIONS
from ..agent.takes import AUDIO_MUX_SKILL
from ..agent.microphones import AUTOMIX_SKILL, EXTRACT_SKILL as MIC_EXTRACT_SKILL, TRACKS_SKILL
from ..agent.timeline import TIMELINE_EXTENSIONS, TIMELINE_SKILL, TIMELINE_SUBJECT
from ..agent.nle import MODES as NLE_MODES
from ..agent.image_prepare import prepare_chain, prepared_id
from ..agent.documents import SKILL as DOCUMENT_SKILL, TOOL_NAME as DOCUMENT_TOOL_NAME
from ..agent.html_layer import PARAMS as HTML_LAYER_PARAMS, SKILL as HTML_LAYER_SKILL, SUBJECT as HTML_LAYER_SUBJECT, TOOL as HTML_LAYER_TOOL, layer_id as html_layer_id
from ..agent.sfx import CUES_SKILL as SFX_CUES_SKILL, EXTRACT_SKILL as SFX_EXTRACT_SKILL, MIX_SKILL as SFX_MIX_SKILL, SUBJECT as SFX_SUBJECT
from ..agent.remotion import FILE_KEYS as REMOTION_FILE_KEYS, PARAMS as REMOTION_PARAMS, SKILL as REMOTION_SKILL, SUBJECT as REMOTION_SUBJECT
from ..tools.remotion.adapter import render_name as remotion_render_name
from ..agent.bgm import BGM_INPUT, SUBJECT as BGM_SUBJECT, TOOL_NAMES as BGM_TOOL_NAMES, skill_of as bgm_skill_of
from ..agent.faces import BLUR_SKILL as FACE_BLUR_SKILL, COMPOSITE_SKILL as FACE_COMPOSITE_SKILL, SEGMENT_SKILL as FACE_SEGMENT_SKILL, SUBJECT as FACE_SUBJECT, TOOL_NAMES as FACE_TOOL_NAMES
from ..agent.voice import OPERATIONS as VOICE_OPERATIONS, PER_INPUT as VOICE_PER_INPUT
from ..agent.dubbing import OP as DUB_OP, PARAMS as DUB_PARAMS, SKILL as DUB_SKILL, user_files as dub_user_files
from ..tools.dubbing.adapter import TOOL_DUB
from ..tools.voice_enhance.adapter import stem_name as voice_stem_name
from ..models import Operation, stable_hash
from ..project.ir import ProjectIR
from ..tools.skill_process import sha256_file


def _stat(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
        return {"size": st.st_size, "mtime": st.st_mtime}
    except OSError:
        return {}


def tool_version_of(versions: Dict[str, str], tool: str) -> str:
    """Version of the adapter that owns a tool id ("<adapter>/<tool>")."""
    return str(versions.get(tool.split("/", 1)[0], ""))


def _op_id(tool: str, args: Dict[str, Any], inputs: List[str]) -> str:
    return "op_" + stable_hash([tool, args, inputs])[:12]


def source_fingerprint(asset: Dict[str, Any]) -> str:
    """sha256 when the analyzer hashed the file; otherwise size+mtime (weaker, but still detects replaced sources)."""
    if asset.get("hash"):
        return "sha256:" + asset["hash"]
    f = (asset.get("technical") or {}).get("file") or {}
    if f.get("size") is not None and f.get("mtime") is not None:
        return f"stat:{f['size']}:{f['mtime']}"
    return "unknown:" + asset.get("path", "")


def image_fingerprint(path: str) -> str:
    """ADR-077: an overlay image's identity for the keys of its preparation: the path with its size and mtime (a replaced file changes it)."""
    try:
        s = os.stat(path)
        return f"image:{path}:{s.st_size}:{int(s.st_mtime)}"
    except OSError:
        return "image:" + path


class CompileError(ValueError):
    pass


PROJECT_IR = "project_ir"   # ADR-089: the artifact id of the project IR snapshot nle-bridge reads (<job>/nle/project.json, written by the service)


def lower_dub(tool: str, op: Dict[str, Any], current: str, out_id: str) -> Dict[str, Any]:
    """ADR-085: IR `speech.dub` → dubbing/dub's typed arguments: the picture by artifact id, the output id, and the allowlisted parameters copied
    by name (the user's files as the paths they named; the adapter checks them inside the allowed roots). Nothing else is copied."""
    if tool != TOOL_DUB:
        raise CompileError(f"{DUB_OP} cannot be executed by {tool}; the only tool of this operation is {TOOL_DUB}")
    if (op.get("reference") is None) != (op.get("consent") is None):
        raise CompileError(f"{DUB_OP}: a reference voice goes only with its consent record (the user's), never one without the other")
    args: Dict[str, Any] = {"input": current, "output": out_id}
    for k in DUB_PARAMS:
        if op.get(k) is not None:
            args[k] = op[k]
    return args


def lower_video_trim(tool: str, op: Dict[str, Any], current: str, out_id: str) -> Dict[str, Any]:
    """IR `video.trim` (keep ranges on one asset) → the typed arguments of the tool the plan selected. The meaning is the
    same for every tool: keep exactly these ranges, in this order, everything else is removed; `accurate` is the plan's
    precision requirement. The reference cut tool takes them as `segments` (+ `accurate`); video-editing/cut (ADR-028) as
    the contract's CUT parameters `keep` [{start, end}] and `precision` frame | keyframe. The tool itself comes from the
    plan (registry-selected); the compiler never chooses an engine and never falls back to another one."""
    keep = [[round(float(s), 3), round(float(e), 3)] for s, e in op["keep"]]
    precision = op.get("precision") or ("frame" if op.get("accurate") else "keyframe")   # ADR-099: the plan's auto, when it asked for it
    if op.get("condense") is not None:   # ADR-099: approved proposals -- CONDENSE keeps the kept ranges (rule keep) and cuts the rest (default cut)
        if tool != "video-editing/condense":
            raise CompileError(f"a video.trim with approved proposals runs on video-editing/condense, not {tool}")
        # ADR-123: 6 decimals, so the frame-exact cuts of a transcript edit stay on their frames (ffmpeg-skill's cut keeps the frames that start in
        # [start, end), so a millisecond above a frame's start drops it); a value written to the millisecond is the same at 6 decimals
        keep6 = [[round(float(s), 6), round(float(e), 6)] for s, e in op["keep"]]
        segs = sorted([{"start": s, "end": e, "label": CONDENSE_KEEP_LABEL} for s, e in keep6]
                      + [{"start": round(float(r["start"]), 6), "end": round(float(r["end"]), 6), "label": r["label"]} for r in op["condense"]], key=lambda x: x["start"])
        rules: Dict[str, Any] = {CONDENSE_KEEP_LABEL: "keep"}
        rules.update({r["label"]: "cut" for r in op["condense"] if r["label"] != CONDENSE_KEEP_LABEL})
        return {"input": current, "segments": segs, "rules": rules, "default": "cut", "output": out_id}
    if tool == "video-editing/trim":   # ADR-062: the contract's TRIM takes one range as start / end
        if len(keep) != 1:
            raise CompileError(f"video-editing/trim keeps exactly one range; this video.trim keeps {len(keep)}")
        return {"input": current, "start": keep[0][0], "end": keep[0][1], "precision": precision, "output": out_id}
    if tool == "video-editing/cut":
        args0: Dict[str, Any] = {"input": current, "keep": keep, "precision": precision, "output": out_id}
        if op.get("segment_cache"):   # ADR-099: options.segment_cache (frame precision only; the lowering refuses anything else)
            args0["segment_cache"] = True
        return args0
    if op.get("precision") in ("auto", "smart") or op.get("segment_cache"):   # ADR-106: smart, like auto, is video-editing-skill's
        raise CompileError(f"precision auto / smart and the segment cache are video-editing-skill's; {tool} cannot run this video.trim")
    # the reference catalog shape (any adapter implementing the typed `cut` catalog): unchanged since Phase 1
    args: Dict[str, Any] = {"input": current, "segments": ",".join(f"{s:.3f}-{e:.3f}" for s, e in keep), "output": out_id}
    if op.get("accurate"):
        args["accurate"] = True   # frame-accurate cut is part of the plan content (hashed, diffed), not a side channel
    return args


def lower_video_edit(tool: str, op: Dict[str, Any], current: str, out_id: str, extra_refs: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """IR editing operation (ADR-029: video.speed / resize / fit / fill / overlay / concat) → the typed arguments of the selected
    video-editing tool. Only the operation's allowlisted parameters are copied, by name; references become artifact ids the
    adapter resolves through the paths map. The compiler never invents a parameter, a filter or a command, and refuses a
    tool that does not belong to the operation (the plan names the tool; the compiler only checks the pairing)."""
    spec = OPERATIONS[op["type"]]
    if "tool" in spec and tool != spec["tool"]:
        raise CompileError(f"{op['type']} cannot be executed by {tool}; the only tool of this operation is {spec['tool']}")
    args: Dict[str, Any] = {}
    if op["type"] in ("video.concat", "video.switch", "video.grid"):
        args["inputs"] = list(current if isinstance(current, list) else [current])
    else:
        args["input"] = current
    for k in spec["params"]:
        if op.get(k) is not None:
            args[k] = op[k]
    for k, v in (extra_refs or {}).items():
        args[k] = v
    args["output"] = out_id
    return args


def lower_image_prepare(tool: str, tool_name: str, params: Dict[str, Any], image_id: str, out_id: str) -> Dict[str, Any]:
    """ADR-077: one preparation of an overlay image → imagemagick-skill/<tool>'s typed arguments (the IR's values by the contract's names;
    references are artifact ids). The plan names the tool; the compiler only checks it is the one for this preparation."""
    if tool.split("/", 1)[-1] != tool_name:
        raise CompileError(f"the overlay image's {tool_name} cannot be executed by {tool}")
    return {"input": image_id, **{k: v for k, v in params.items() if v is not None}, "output": out_id}


def lower_image_insert(tool: str, join_tool: str, op: Dict[str, Any], image_id: str, still_id: str, current: str, out_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """ADR-070: IR `video.image_insert` → (video-editing/image_insert args, video-editing/concat args). The still becomes a clip at the
    operation's duration / width / height / fps (the contract's IMAGE_INSERT names); the join takes the clip and the picture in the
    decided order at the same frame and rate, so the picture is not rescaled. Nothing else is copied."""
    spec = OPERATIONS[IMAGE_INSERT_OP]
    if tool != spec["tool"]:
        raise CompileError(f"{IMAGE_INSERT_OP} cannot be executed by {tool}; the only tool of this operation is {spec['tool']}")
    if join_tool != OPERATIONS["video.concat"]["tool"]:
        raise CompileError(f"the join of a {IMAGE_INSERT_OP} cannot be executed by {join_tool}; it is {OPERATIONS['video.concat']['tool']}")
    if op.get("position") not in ("before", "after"):
        raise CompileError(f"{IMAGE_INSERT_OP}: position {op.get('position')!r} is not before / after")
    frame = {k: op[k] for k in ("width", "height", "fps") if op.get(k) is not None}
    still = {"input": image_id, "duration": float(op["duration"]), **frame, "output": still_id}
    join = {"inputs": [still_id, current] if op["position"] == "before" else [current, still_id], **frame, "output": out_id}
    return still, join


def lower_redact_faces(tools: Dict[str, str], op: Dict[str, Any], current: str, seg_ids: List[str], blur_ids: List[List[str]], out_id: str
                       ) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]], Dict[str, Any]]:
    """ADR-090: IR `video.redact_faces` → (one cut per region, the redacts of each region in order, the broll). Each region is cut out of the
    source frame-accurately ([start, end] as decided), each of its rectangles redacted on that piece (redact.py's x / y / width / height,
    mode and its one parameter), and every last piece shown over the source at its own [start, end] with the source's own audio (`audio: a`).
    The tools are the plan's; each skill has exactly one."""
    for skill, want in FACE_TOOL_NAMES.items():
        if str(tools.get(skill) or "").split("/", 1)[-1] != want:
            raise CompileError(f"{FACE_SUBJECT} needs a {want} tool for {skill}, the plan names {tools.get(skill)}")
    cuts: List[Dict[str, Any]] = []
    blurs: List[List[Dict[str, Any]]] = []
    last: List[str] = []
    extra = {k: op[k] for k in ("blur_strength", "block_size") if op.get(k) is not None}
    for reg, seg_id, ids in zip(op["regions"], seg_ids, blur_ids):
        if len(ids) != len(reg["rects"]):
            raise CompileError(f"{FACE_SUBJECT}: {len(reg['rects'])} rectangle(s) but {len(ids)} output id(s)")
        cuts.append({"input": current, "segments": f"{float(reg['start']):.3f}-{float(reg['end']):.3f}", "accurate": True, "output": seg_id})
        prev, row = seg_id, []
        for r, bid in zip(reg["rects"], ids):
            row.append({"input": prev, "x": int(r["x"]), "y": int(r["y"]), "width": int(r["width"]), "height": int(r["height"]), "mode": op["mode"], **extra, "output": bid})
            prev = bid
        blurs.append(row)
        last.append(prev)
    broll = {"input": current, "insert": last, "at": [f"{float(r['start']):.3f}" for r in op["regions"]], "end": [f"{float(r['end']):.3f}" for r in op["regions"]],
             "audio": "a", "output": out_id}
    return cuts, blurs, broll


def lower_bgm(tool: str, op: Dict[str, Any], out_id: str, library_id: Optional[str]) -> Dict[str, Any]:
    """ADR-092: IR `audio.bgm` → sound-design library-pick / generate-bgm arguments: the decided parameters by the Skill's names, the duration the
    mix needs, the library as an artifact id (a user folder, like a LUT). The tool is the plan's; each mode has exactly one."""
    want = BGM_TOOL_NAMES[bgm_skill_of(op)]
    if tool.split("/", 1)[-1] != want:
        raise CompileError(f"{BGM_SUBJECT} ({op.get('mode')}) needs a {want} tool, the plan names {tool}")
    args: Dict[str, Any] = {k: op[k] for k in (("tags", "mood", "file", "crossfade") if op["mode"] == "library" else ("prompt", "tags", "seed")) if op.get(k) is not None}
    if op["mode"] == "library":
        args["library"] = library_id
    args.update(duration=float(op["duration"]), output=out_id)
    return args


def lower_audio_loudness(tool: str, op: Dict[str, Any], current: str, out_id: str) -> Dict[str, Any]:
    """IR `audio.loudness` → the typed arguments of the tool the plan selected: the reference loudness tool takes {input, lufs,
    tp, output}; audio-production/run (ADR-030) takes the contract's NORMALIZE parameters (target_lufs, true_peak_db, the
    tolerance the Skill re-measures against, an optional output sample rate). The compiler never chooses the engine."""
    if tool == AUDIO_TOOL:
        args: Dict[str, Any] = {"operation": "NORMALIZE", "input": current, "target_lufs": float(op["target_lufs"]), "true_peak_db": float(op["true_peak"]), "output": out_id}
        if op.get("tolerance_lu") is not None:
            args["tolerance_lufs"] = float(op["tolerance_lu"])
        if op.get("sample_rate") is not None:
            args["sample_rate"] = int(op["sample_rate"])
        return args
    return {"input": current, "lufs": op["target_lufs"], "tp": op["true_peak"], "output": out_id}


def lower_audio_op(tool: str, op: Dict[str, Any], current: Any, out_id: str) -> Dict[str, Any]:
    """IR audio operation (audio.cut / filler_remove / concat / mix / noise_reduction / gain / mono / stereo / downmix / dynamics / fade_in / fade_out)
    → audio-production/run arguments: the contract's operation type plus the allowlisted parameters copied by name (remove ranges as
    [[s, e], …]; MIX levels / duck, NOISE_REDUCTION mode / strength_db, the DYNAMICS stage objects, FILLER_REMOVE words / lexicon exactly as
    the IR holds them)."""
    spec = AUDIO_OPERATIONS[op["type"]]
    if tool != AUDIO_TOOL:
        raise CompileError(f"{op['type']} cannot be executed by {tool}; the only tool of this operation is {AUDIO_TOOL}")
    args: Dict[str, Any] = {"operation": spec["type"]}
    if op["type"] in AUDIO_PROGRAMME_OPS:   # concat / mix (ADR-063) take the inputs in order
        args["inputs"] = list(current if isinstance(current, list) else [current])
    else:
        args["input"] = current
    for k in spec["params"]:
        if op.get(k) is not None:
            args[k] = op[k]
    args["output"] = out_id
    return args


def lower_voice_op(tool: str, op: Dict[str, Any], current: Any, out_id: Any) -> Dict[str, Any]:
    """IR voice operation (ADR-073: voice.isolate / voice.dereverb on one input, voice.bleed_reduce on every mixed input at once) → the
    voice-enhance tool's typed arguments: references plus the allowlisted parameters copied by name. The tool is the plan's; each
    operation has exactly one."""
    spec = VOICE_OPERATIONS[op["type"]]
    if tool != spec["tool"]:
        raise CompileError(f"{op['type']} cannot be executed by {tool}; the only tool of this operation is {spec['tool']}")
    args: Dict[str, Any] = {"inputs": list(current), "outputs": list(out_id)} if op["type"] == "voice.bleed_reduce" else {"input": current, "output": out_id}
    for k in spec["params"]:
        if op.get(k) is not None:
            args[k] = op[k]
    return args


def color_output_format(op: Dict[str, Any], input_path: str, alpha_mode: Optional[str] = None) -> str:
    """The container a colour step writes (ADR-131). Without an alpha mode: mp4, as before. With one (the operation's `source_alpha_mode`, or the
    mode an earlier colour step on the same picture stated, `alpha_mode`): the input's own container, which must hold an alpha line
    (COLOR_ALPHA_CONTAINERS, from the pinned contract), because color-grading-skill keeps the alpha only in the source's container and never
    converts containers. An mp4 picture (e.g. after an edit) has no alpha left to keep, so the IR is refused instead of flattening it unseen."""
    mode = op.get("source_alpha_mode") or alpha_mode
    if not mode:
        return "mp4"
    ext = Path(input_path).suffix.lower().lstrip(".")
    if ext not in COLOR_ALPHA_CONTAINERS:
        raise CompileError(f"{op['type']} on {op.get('asset')}: source_alpha_mode {mode} needs a picture in a container that holds an alpha line "
                           f"({', '.join(COLOR_ALPHA_CONTAINERS)}), but its input is .{ext or '?'} (an edit before the colour step writes mp4, which has no alpha)")
    return ext


def lower_color_op(tool: str, op: Dict[str, Any], current: str, out_id: str, lut_id: Optional[str] = None, fmt: str = "mp4",
                   alpha_mode: Optional[str] = None) -> Dict[str, Any]:
    """IR colour operation → color-grading/run arguments: the contract's operation type plus the allowlisted parameters by name;
    a LUT travels as an artifact id the adapter resolves through the paths map (ADR-031). ADR-131: the source's alpha mode (the operation's
    `source_alpha_mode`, else `alpha_mode` carried from an earlier colour step on the same picture) travels as the typed `source_alpha_mode`
    argument, and `fmt` is the container color_output_format chose."""
    spec = COLOR_OPERATIONS[op["type"]]
    if tool != COLOR_TOOL:
        raise CompileError(f"{op['type']} cannot be executed by {tool}; the only tool of this operation is {COLOR_TOOL}")
    args: Dict[str, Any] = {"operation": spec["type"], "input": current, "output": out_id, "format": fmt}
    for k in spec["params"]:
        if op.get(k) is not None:
            args[k] = op[k]
    if lut_id:
        args["lut"] = lut_id
    mode = op.get("source_alpha_mode") or alpha_mode
    if mode:
        args["source_alpha_mode"] = mode
    return args


def lower_graphics_render(tool: str, op: Dict[str, Any], current: str, out_id: str, image_id: Optional[str] = None, video_id: Optional[str] = None,
                          layer_id: Optional[str] = None, theme_ids: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """IR graphics.render → motion-graphics/run arguments: the element list as planned (image / video overlay paths become artifact ids)."""
    if tool != GRAPHICS_TOOL:
        raise CompileError(f"graphics.render cannot be executed by {tool}; the only tool of this operation is {GRAPHICS_TOOL}")
    elements = []
    for e in op.get("elements") or []:
        el = {"id": e["id"], "type": e["type"], "start": float(e["start"]), "end": float(e["end"]), "parameters": {k: v for k, v in (e.get("parameters") or {}).items() if k not in ("image", "video", "layer")}}
        if e["type"] == "rendered_layer" and layer_id:   # ADR-102
            el["parameters"]["layer"] = layer_id
        for k in ("style", "fit"):
            if e.get(k) is not None:
                el[k] = e[k]
        if e["type"] == "image_overlay" and image_id:
            el["parameters"]["image"] = image_id
        if e["type"] == "video_overlay" and video_id:
            el["parameters"]["video"] = video_id
        if e.get("animation"):
            el["animation"] = {"kind": e["animation"]["kind"], "parameters": dict(e["animation"]["parameters"])}
        elements.append(el)
    args: Dict[str, Any] = {"input": current, "output": out_id, "elements": elements}
    if op.get("options"):   # ADR-102: the theme files travel as artifact ids the adapter resolves (like the images)
        o = dict(op["options"])
        if o.get("themes"):
            o["themes"] = {n: (theme_ids or {}).get(n, f) for n, f in o["themes"].items()}
        args["options"] = o
    return args


def lower_thumbnail(tool: str, op: Dict[str, Any], current: str, out_id: str) -> Dict[str, Any]:
    """IR graphics.thumbnail → the arguments of its one thumbnail-skill tool: extract_frame (a plain frame), render (frame + caption / texts / logo,
    ADR-088), and (ADR-104) render_variants / render_layers / render_batch with the same document; `avoid_faces` makes the adapter call place_text
    first. Names are copied, never invented."""
    want = THUMBNAIL_TOOL_OF[thumbnail_skill_of(op)]
    if tool != want:
        raise CompileError(f"graphics.thumbnail cannot be executed by {tool}; this operation needs {want}")
    args: Dict[str, Any] = {"input": current, "timestamp": float(op["timestamp"]), "format": op["format"]}
    if want != THUMBNAIL_BATCH_TOOL:
        args["output"] = out_id
    if want != THUMBNAIL_FRAME_TOOL:
        for k in ("width", "height", "text", "font_id", "font_size", "color", "position", "texts", "logo", "avoid_faces", "variants", "layers"):
            if op.get(k) is not None:
                args[k] = op[k]
    if want == THUMBNAIL_BATCH_TOOL:
        args["batch"] = {k: v for k, v in op["batch"].items() if k != "rows"}
        args["batch"]["outputs"] = [{k: o[k] for k in ("row", "preset", "output")} for o in op["batch"]["outputs"]]
        for k in ("width", "height", "logo", "avoid_faces"):
            args.pop(k, None)
    return args


def lower_captions(tool: str, op: Dict[str, Any], current: Optional[str], out_id: str, sidecar_id: Optional[str] = None) -> Dict[str, Any]:
    """IR captions.generate / captions.burn / captions.mux → subtitle/generate / subtitle/render arguments (the same document; the
    burn-in and the mux (ADR-063, render `mode: "mux"`) also name the video input and the sidecar it was generated from)."""
    if op["type"] == "captions.generate":
        if tool != GENERATE_TOOL:
            raise CompileError(f"captions.generate cannot be executed by {tool}; the only tool of this operation is {GENERATE_TOOL}")
        args: Dict[str, Any] = {"operation": "generate", "format": op["format"], "document_id": f"{op['asset']}_captions", "language": op["language"], "cues": list(op["cues"]), "output": out_id}
        if op.get("constraints"):
            args["constraints"] = dict(op["constraints"])
        if op.get("temporal_scope"):
            args["video_duration"] = float(op["temporal_scope"]["end"])
        if op.get("regional_profile"):   # ADR-101: opt-in regional conventions
            args["regional_profile"] = op["regional_profile"]
        return args
    if tool != RENDER_TOOL:
        raise CompileError(f"{op['type']} cannot be executed by {tool}; the only tool of this operation is {RENDER_TOOL}")
    args = {"operation": "render", "input": current, "sidecar": sidecar_id, "format": "srt", "document_id": f"{op['asset']}_captions", "language": op["_language"], "cues": list(op["_cues"]), "output": out_id}
    if op["type"] == "captions.mux":   # ADR-063: subtitle-skill render's own `mode` parameter (a soft track; nothing re-encoded)
        args["mode"] = "mux"
    for k in ("placement", "regional_profile", "caption_profile"):   # ADR-101: the render options the user asked for
        if op.get(k):
            args[k] = op[k]
    if op.get("fonts_dir"):   # ADR-107: the user's font files, for a burn only (the adapter sends the directory workspace-relative)
        if op["type"] != "captions.burn":
            raise CompileError(f"{op['type']} cannot take fonts_dir: the fonts are for a burn-in (a soft track is drawn by the player)")
        args["fonts_dir"] = op["fonts_dir"]
    if op.get("emphasis"):   # ADR-128: the entity memory's names, highlighted on a burn (subtitle-skill emphasis words)
        if op["type"] != "captions.burn":
            raise CompileError(f"{op['type']} cannot take emphasis: subtitle-skill draws it on a burn-in only")
        args["emphasis"] = op["emphasis"]
    return args


def lower_qc_check(tool: str, kind: str, input_id: str, rules: Dict[str, Any], subtitle_id: Optional[str] = None, reference_id: Optional[str] = None) -> Dict[str, Any]:
    if tool != QC_TOOL:
        raise CompileError(f"the QC gate cannot be executed by {tool}; the only tool of this operation is {QC_TOOL}")
    args: Dict[str, Any] = {"input": input_id, "kind": kind, "rules": dict(rules), "cache_policy": "bypass"}
    if subtitle_id:
        args["subtitle"] = subtitle_id
    if reference_id:
        args["reference_video"] = reference_id
    return args


def lower_qc_package(tool: str, members: List[Dict[str, Any]], rules: Dict[str, Any]) -> Dict[str, Any]:
    """ADR-065: the deliverable set → qc/check kind delivery_package; each member names its artifact (the id the report speaks of), its
    contract type and the logical input the adapter resolves to the file."""
    if tool != QC_TOOL:
        raise CompileError(f"the QC gate cannot be executed by {tool}; the only tool of this operation is {QC_TOOL}")
    return {"kind": PACKAGE_KIND, "artifacts": [{"artifact_id": m["artifact_id"], "artifact_type": m["artifact_type"], "input": m["input"]} for m in members],
            "rules": dict(rules), "cache_policy": "bypass"}


def lower_timeline_export(tool: str, op: Dict[str, Any], project_id: str, out_id: str) -> Dict[str, Any]:
    """IR `timeline.export` (ADR-052) → the timeline tool's typed arguments: the clips as records (source asset id + in / out
    seconds) the adapter writes into the tool's project document inside the workspace, that document's path id, and the
    timeline output id (its extension, chosen by the compiler from the format, selects the writer). The tool comes from the
    plan (registry-selected, single candidate); like the other reference-engine-only operations there is no pairing to check."""
    return {"project": project_id, "clips": [{"input": c["asset"], "in": float(c["in"]), "out": float(c["out"])} for c in op["clips"]],
            "output": out_id, "overwrite": True}


def lower_take_crossfade(tool: str, kind: str, rec: Dict[str, Any], out_id: str) -> Dict[str, Any]:
    """ADR-054 take-assembly crossfade records → typed tool arguments: a span is an audio-production CUT of the source (the ranges
    outside the span removed), a join is an audio-production CONCAT (with the crossfade, or 0 between runs), the mux is the
    plan's `audio_mux` tool (registry-selected, single candidate: the picture input, the replacing audio, the output; like the
    timeline export there is no pairing to check here)."""
    if kind == "mux":
        return {"input": rec["video"], "replace": rec["audio"], "output": out_id}
    if tool != AUDIO_TOOL:
        raise CompileError(f"the take-assembly audio {kind} cannot be executed by {tool}; the only tool of this operation is {AUDIO_TOOL}")
    if kind == "span":
        return {"operation": "CUT", "input": rec["asset"], "remove": [[float(x), float(y)] for x, y in rec["remove"]], "output": out_id}
    return {"operation": "CONCAT", "inputs": list(rec["inputs"]), "crossfade": float(rec["crossfade"]), "output": out_id}


def _step_tools(d: Dict[str, Any]) -> Dict[Tuple[str, str], str]:
    """(skill, asset-or-target key) → tool id, from plan.steps. The compiler never chooses tools itself."""
    out: Dict[Tuple[str, str], str] = {}
    for s in d["plan"]["steps"]:
        p = s.get("params") or {}
        key = p.get("asset") or p.get("target") or ""
        if s.get("tool"):
            out[(s["skill"], key)] = s["tool"]
    return out


def _content_key(path: str) -> str:
    """ADR-187: a small user file's sha256 as its input key, so a resume after an edit does not reuse the old output. A file that cannot be read has
    no key: the export preflight (ADR-126) and the tool report it."""
    try:
        return sha256_file(path)
    except OSError:
        return ""


def compile_ir(ir: ProjectIR, job_dir: str, tool_versions: Optional[Dict[str, str]] = None) -> Tuple[List[Operation], Dict[str, str]]:
    """Returns (operations, paths) where paths maps artifact ids to filesystem paths. `tool_versions` maps an adapter
    name (the tool id prefix) to its version; it defaults to the IR's recorded source.tool_versions."""
    d = ir.doc
    versions = tool_versions if tool_versions is not None else (d.get("source", {}).get("tool_versions") or {})
    step_tools = _step_tools(d)

    def tool_for(skill: str, key: str) -> str:
        t = step_tools.get((skill, key))
        if not t:
            raise CompileError(f"plan has no tool for skill {skill} ({key}); the plan must name a selected tool for every operation")
        return t
    ops: List[Operation] = []
    paths: Dict[str, str] = {}
    keys: Dict[str, str] = {}      # artifact id -> idempotency key of the op that produces it ("" for sources)
    job = Path(job_dir)

    # ADR-099: the inputs the user declared AI-generated, carried through every operation to whatever is made from them; a video-editing request
    # names the declaration of each of its inputs (sources[].ai_generated), so its result is marked AI_GENERATED
    ai: Dict[str, Dict[str, str]] = {aid: {"generator": v["generator"], "licence": v["licence"]} for aid, v in ((d.get("video") or {}).get("ai_generated") or {}).items()}

    def add(tool: str, args: Dict[str, Any], inputs: List[str], outputs: List[str], decision_ids: List[str], fp: str, kind: str = "transform", skill: str = "") -> Operation:
        decl = {i: ai[i] for i in inputs if i in ai}
        if decl and tool.startswith("video-editing/"):
            args = dict(args, ai_generated={i: dict(v) for i, v in decl.items()})
        if decl:
            merged = {k: " + ".join(dict.fromkeys(v[k] for v in decl.values()))[:200] for k in ("generator", "licence")}
            for out in outputs:
                ai[out] = merged
        o = Operation(tool=tool, args=args, inputs=inputs, outputs=outputs, decision_ids=decision_ids, kind=kind, skill=skill, id=_op_id(tool, args, inputs))
        if outputs:
            o.idempotency_key = stable_hash([fp, tool, args, tool_version_of(versions, tool), [keys.get(i, "") for i in inputs]])
            for out in outputs:
                keys[out] = o.idempotency_key
        ops.append(o)
        return o

    concat = next((op for op in d["video"]["operations"] if op["type"] == "video.concat"), None)
    switch = next((op for op in d["video"]["operations"] if op["type"] == "video.switch"), None)   # ADR-045: alternative to concat, mutually exclusive
    grid = next((op for op in d["video"]["operations"] if op["type"] == "video.grid"), None)        # ADR-046: alternative to concat/switch, mutually exclusive
    audio_concat = next((op for op in d["audio"]["operations"] if op["type"] in AUDIO_PROGRAMME_OPS), None)   # the audio programme: a concat, or a mix (ADR-063)
    state: Dict[str, Dict[str, Any]] = {}   # subject → {"current", "gen", "stem", "fp"}

    def edits(subject: str) -> None:
        """The single-source editing operations on a subject, chained in IR order (the IR is already in the fixed order)."""
        st = state[subject]
        for op in d["video"]["operations"]:
            if op["asset"] != subject or op["type"] not in SINGLE_SOURCE_ORDER:
                continue
            name = op["type"].split(".", 1)[1]
            st["gen"] += 1
            out_id = f"{subject}_{name}"
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_{name}" / f"{st['stem']}_{name}.mp4")
            skill = OPERATIONS[op["type"]]["skill"]
            tool = tool_for(skill, subject)
            refs: Dict[str, str] = {}
            inputs = [st["current"]]
            if op["type"] == "video.overlay":
                img_id = f"{subject}_{name}_image"
                paths[img_id] = op["image"]
                keys[img_id] = ""
                for sk, tool_name, tparams in prepare_chain(op.get("prepare") or {}):   # ADR-077: strip → resize → pad, each a new PNG in the job
                    st["gen"] += 1
                    prep_id = prepared_id(subject, tool_name)
                    paths[prep_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_overlay_{tool_name}" / f"{st['stem']}_overlay_{tool_name}.png")
                    ptool = tool_for(sk, subject)
                    add(ptool, lower_image_prepare(ptool, tool_name, tparams, img_id, prep_id), [img_id], [prep_id], list(op.get("decision_ids") or []),
                        image_fingerprint(op["image"]), skill=sk)
                    img_id = prep_id
                refs["image"] = img_id
                inputs.append(img_id)
            if op["type"] == "video.punch_in" and op.get("ranges"):   # ADR-179: one PUNCH_IN call per range, each on the last one's result; the operation's output is the last
                rgs = op["ranges"]
                cur = st["current"]
                for k, rg in enumerate(rgs, start=1):
                    k_out = out_id if k == len(rgs) else f"{out_id}_{k}"
                    if k_out != out_id:
                        paths[k_out] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_{name}" / f"{st['stem']}_{name}_{k}.mp4")
                    one = {**{kk: vv for kk, vv in op.items() if kk != "ranges"}, "start": rg["start"], "end": rg["end"], "subject": rg["subject"]}
                    args = lower_video_edit(tool, one, cur, k_out, refs)
                    add(tool, args, [cur], [k_out], list(op.get("decision_ids") or []), st["fp"], skill=skill)
                    cur = k_out
                st["current"] = out_id
                continue
            args = lower_video_edit(tool, op, st["current"], out_id, refs)
            add(tool, args, inputs, [out_id], list(op.get("decision_ids") or []), st["fp"], skill=skill)
            st["current"] = out_id
        for op in d["video"]["operations"]:   # ADR-093: one Remotion composition over the edited picture, before the finishing
            if op["asset"] != subject or op["type"] != REMOTION_SUBJECT:
                continue
            st["gen"] += 1
            tool = tool_for(REMOTION_SKILL, subject)
            if tool.split("/", 1)[-1] != "pipeline":
                raise CompileError(f"{REMOTION_SUBJECT} needs a pipeline tool, the plan names {tool}")
            out_id = op.get("output") or f"{subject}_measured_motion"
            out_dir = job / "ops" / f"{st['stem']}_{st['gen']:02d}_measured_motion"
            paths[out_id] = str(out_dir / remotion_render_name(paths[st["current"]], op["comp"]))
            args: Dict[str, Any] = {"input": st["current"]}
            ins = [st["current"]]
            for k in REMOTION_PARAMS:
                if op.get(k) is None:
                    continue
                if k in REMOTION_FILE_KEYS or k == "project":   # the user's files / project, by path like a LUT
                    ref = f"{subject}_measured_motion_{k}"
                    paths[ref], keys[ref] = op[k], ""
                    args[k] = ref
                    if k != "project":
                        ins.append(ref)
                else:
                    args[k] = op[k]
            args["output"] = out_id
            outs = [out_id]
            if op.get("layers"):   # ADR-175: pipeline.py --layers writes the manifest beside the render as <render stem>.layers.json (the layer files in <render stem>.layers/)
                paths[f"{out_id}_layers"] = str(Path(paths[out_id]).with_suffix("")) + ".layers.json"
                outs.append(f"{out_id}_layers")
            add(tool, args, ins, outs, list(op.get("decision_ids") or []), st["fp"], skill=REMOTION_SKILL)
            st["current"] = out_id
        for op in d["video"]["operations"]:   # ADR-177: the YouTube pass's sound effects, after Remotion and before the finishing
            if op["asset"] != subject or op["type"] != SFX_SUBJECT:
                continue
            st["gen"] += 1
            out_dir = job / "ops" / f"{st['stem']}_{st['gen']:02d}_sfx"
            ids = list(op.get("decision_ids") or [])
            lib_id = f"{subject}_sfx_library"
            paths[lib_id], keys[lib_id] = op["library"], ""
            lib_fp = source_fingerprint({"path": str(Path(op["library"]) / "sound-library.json"), "technical": {"file": _stat(str(Path(op["library"]) / "sound-library.json"))}})
            cur_in = st["current"]
            mixed = f"{subject}_sfx_audio"   # the picture's own sound as a WAV: what the effects are placed on
            paths[mixed] = str(out_dir / f"{st['stem']}_sfx_audio.wav")
            etool = tool_for(SFX_EXTRACT_SKILL, subject)
            add(etool, {"input": cur_in, "output": mixed}, [cur_in], [mixed], ids, st["fp"], skill=SFX_EXTRACT_SKILL)
            for k, ch in enumerate(op["chunks"]):
                sheet, mixed_out = f"{subject}_sfx_cues_{k}", f"{subject}_sfx_mix_{k}"
                paths[sheet] = str(out_dir / f"cues_{k}.json")
                paths[mixed_out] = str(out_dir / f"mix_{k}.wav")
                ctool = tool_for(SFX_CUES_SKILL, subject)
                if ctool.split("/", 1)[-1] != "sfx-cues":
                    raise CompileError(f"{SFX_SUBJECT} needs an sfx-cues tool, the plan names {ctool}")
                add(ctool, {"library": lib_id, "cuts": [float(x) for x in ch["cuts"]], "emphasis": [float(x) for x in ch["emphasis"]], "output": sheet}, [lib_id], [sheet], ids,
                    stable_hash([st["fp"], lib_fp]), skill=SFX_CUES_SKILL)
                mtool = tool_for(SFX_MIX_SKILL, subject)
                if mtool != AUDIO_TOOL:
                    raise CompileError(f"{SFX_SUBJECT} (MIX_AT) runs on {AUDIO_TOOL}, the plan names {mtool}")
                add(mtool, {"operation": "MIX_AT", "input": mixed, "cue_sheet": sheet, "output": mixed_out}, [mixed, sheet], [mixed_out], ids, st["fp"], skill=SFX_MIX_SKILL)
                mixed = mixed_out
            out_id = op.get("output") or f"{subject}_sfx"
            paths[out_id] = str(out_dir / f"{st['stem']}_sfx{Path(paths[cur_in]).suffix or '.mp4'}")
            xtool = tool_for(AUDIO_MUX_SKILL, subject)
            add(xtool, {"input": cur_in, "replace": mixed, "output": out_id}, [cur_in, mixed], [out_id], ids, st["fp"], skill=AUDIO_MUX_SKILL)
            st["current"] = out_id

    def dubs(subject: str) -> None:
        """ADR-085: the subject's picture after its edits, its dialogue replaced by dubbing-skill (before colour / graphics / subtitles / a still)."""
        st = state[subject]
        for op in (d.get("speech") or {}).get("operations") or []:
            if op["asset"] != subject or op["type"] != DUB_OP:
                continue
            st["gen"] += 1
            out_id = f"{subject}_dub"
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_dub" / f"{st['stem']}_dub.mp4")
            tool = tool_for(DUB_SKILL, subject)
            # the user's files are part of the key: an edited cue file or a replaced consent record re-runs the dub instead of reusing it
            fp = st["fp"] + "|" + "|".join(image_fingerprint(f) for f in dub_user_files(op))
            add(tool, lower_dub(tool, op, st["current"], out_id), [st["current"]], [out_id], list(op.get("decision_ids") or []), fp, skill=DUB_SKILL)
            st["current"] = out_id

    def inserts(subject: str) -> None:
        """ADR-070: a still joined to the finished picture (after the finishing, before loudness): image_insert, then concat."""
        st = state[subject]
        for op in d["video"]["operations"]:
            if op["asset"] != subject or op["type"] != IMAGE_INSERT_OP:
                continue
            st["gen"] += 1
            still_id, out_id, img_id = f"{subject}_still", f"{subject}_image_insert", f"{subject}_image_insert_image"
            paths[img_id] = op["image"]
            keys[img_id] = ""
            paths[still_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_still" / f"{st['stem']}_still.mp4")
            st["gen"] += 1
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_image_insert" / f"{st['stem']}_image_insert.mp4")
            tool, join_tool = tool_for(IMAGE_INSERT_SKILL, subject), tool_for(IMAGE_JOIN_SKILL, subject)
            still, join = lower_image_insert(tool, join_tool, op, img_id, still_id, st["current"], out_id)
            ids = list(op.get("decision_ids") or [])
            add(tool, still, [img_id], [still_id], ids, st["fp"], skill=IMAGE_INSERT_SKILL)
            add(join_tool, join, list(join["inputs"]), [out_id], ids, st["fp"], skill=IMAGE_JOIN_SKILL)
            st["current"] = out_id

    def loudness(subject: str) -> None:
        st = state[subject]
        for op in d["audio"]["operations"]:
            if op["asset"] != subject or op["type"] != "audio.loudness":
                continue
            st["gen"] += 1
            out_id = f"{subject}_loudnorm"
            skill = "audio_normalize" if "input" in op else "loudness_normalization"
            tool = tool_for(skill, subject)
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_loudness" / f"{st['stem']}_loudnorm.{'wav' if tool == AUDIO_TOOL else 'mp4'}")
            args = lower_audio_loudness(tool, op, st["current"], out_id)
            add(tool, args, [st["current"]], [out_id], list(op.get("decision_ids") or []), st["fp"], skill=skill)
            st["current"] = out_id

    def audio_edits(subject: str) -> None:
        """Audio production operations on a subject (gain → channels → fades), chained in IR order; audio-production outputs are WAV."""
        st = state[subject]
        for op in d["audio"]["operations"]:
            if op["asset"] != subject or op["type"] not in AUDIO_ORDER or op["type"] == "audio.loudness":
                continue
            name = op["type"].split(".", 1)[1]
            st["gen"] += 1
            out_id = f"{subject}_{name}"
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_{name}" / f"{st['stem']}_{name}.wav")
            skill = AUDIO_OPERATIONS[op["type"]]["skill"]
            tool = tool_for(skill, subject)
            add(tool, lower_audio_op(tool, op, st["current"], out_id), [st["current"]], [out_id], list(op.get("decision_ids") or []), st["fp"], skill=skill)
            st["current"] = out_id

    def finishing(subject: str) -> None:
        """Colour → graphics → captions (sidecar, then the burn-in) on the subject's current picture, in IR order (ADR-031)."""
        st = state[subject]
        for op in (d.get("color") or {}).get("operations") or []:
            if op["asset"] != subject or op["type"] not in COLOR_ORDER:
                continue
            name = op["type"].split(".", 1)[1]
            st["gen"] += 1
            out_id = f"{subject}_{name}"
            # ADR-131: a stated alpha mode stays with the picture (a premultiplied grade writes premultiplied colour, a straight one straight)
            fmt = color_output_format(op, paths[st["current"]], st.get("alpha_mode"))
            alpha_mode = op.get("source_alpha_mode") or st.get("alpha_mode")
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_{name}" / f"{st['stem']}_{name}.{fmt}")
            skill = COLOR_OPERATIONS[op["type"]]["skill"]
            tool = tool_for(skill, subject)
            inputs = [st["current"]]
            lut_id = None
            if op["type"] == "color.lut":
                lut_id = f"{subject}_{name}_lut"
                paths[lut_id] = op["lut"]
                keys[lut_id] = ""
                inputs.append(lut_id)
            add(tool, lower_color_op(tool, op, st["current"], out_id, lut_id, fmt, alpha_mode), inputs, [out_id], list(op.get("decision_ids") or []), st["fp"], skill=skill)
            if alpha_mode:
                st["alpha_mode"] = alpha_mode
            st["current"] = out_id
        for op in (d.get("graphics") or {}).get("operations") or []:
            if op["asset"] == subject and op["type"] == HTML_LAYER_SUBJECT:   # ADR-114: the motion.layer clip, rendered before the render that places it
                tool = tool_for(HTML_LAYER_SKILL, subject)
                if tool != HTML_LAYER_TOOL:
                    raise CompileError(f"{HTML_LAYER_SUBJECT} needs {HTML_LAYER_TOOL}, the plan names {tool}")
                out_id = op.get("output") or html_layer_id(subject)
                paths[out_id] = str(job / "ops" / f"{st['stem']}_html_layer" / f"{st['stem']}_layer.mov")
                args: Dict[str, Any] = {"output": out_id}
                ins: List[str] = []
                for k in HTML_LAYER_PARAMS:
                    if op.get(k) is None:
                        continue
                    if k in ("font", "request"):   # the user's files, by path like a LUT
                        ref = f"{subject}_html_layer_{k}"
                        paths[ref], keys[ref] = op[k], _content_key(op[k])
                        args[k] = ref
                        ins.append(ref)
                    else:
                        args[k] = op[k]
                add(tool, args, ins, [out_id], list(op.get("decision_ids") or []), st["fp"], skill=HTML_LAYER_SKILL)
                continue
            if op["asset"] != subject or op["type"] != "graphics.render":
                continue
            st["gen"] += 1
            out_id = f"{subject}_graphics"
            paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_graphics" / f"{st['stem']}_graphics.mp4")
            tool = tool_for(GRAPHICS_SKILL, subject)
            inputs = [st["current"]]
            refs: Dict[str, Optional[str]] = {"image": None, "video": None, "layer": None}   # ADR-102: the rendered layer's clip
            if op.get("layer_source"):   # ADR-114: the layer clip is this plan's own artifact (graphics.html_layer's output), already in paths
                refs["layer"] = op["layer_source"]
                inputs.append(op["layer_source"])
            for ref in refs:   # the composited files (named by the user) are inputs by path, like a LUT
                if op.get(ref):
                    refs[ref] = f"{subject}_graphics_{ref}"
                    paths[refs[ref]] = op[ref]
                    keys[refs[ref]] = ""
                    inputs.append(refs[ref])
            theme_ids: Dict[str, str] = {}
            for name, f in sorted(((op.get("options") or {}).get("themes") or {}).items()):   # ADR-102: the user's theme files, inputs by path
                theme_ids[name] = f"{subject}_graphics_theme_{name}"
                paths[theme_ids[name]], keys[theme_ids[name]] = f, ""
                inputs.append(theme_ids[name])
            args = lower_graphics_render(tool, op, st["current"], out_id, refs["image"], refs["video"], refs["layer"], theme_ids)
            outs = [out_id]
            if (args.get("options") or {}).get("layer_export") is not None:   # ADR-183: the layer files and manifest.json in a folder of this render, inside the job
                paths[f"{out_id}_layers"] = str(Path(paths[out_id]).parent / f"{out_id}_layers" / "manifest.json")
                args["options"]["layer_export"] = {"directory": f"{out_id}_layers", **args["options"]["layer_export"]}
                outs.append(f"{out_id}_layers")
            add(tool, args, inputs, outs, list(op.get("decision_ids") or []), st["fp"], skill=GRAPHICS_SKILL)
            st["current"] = out_id
        gen = next((op for op in (d.get("captions") or {}).get("operations") or [] if op["asset"] == subject and op["type"] == "captions.generate"), None)
        if gen is not None:
            sc_id = gen.get("output") or f"{subject}_captions"
            paths[sc_id] = str(job / "artifacts" / f"{st['stem']}_captions.{SIDECAR_EXTENSIONS.get(gen['format'], gen['format'])}")   # ADR-101: TTML / EBU-TT-D → .ttml
            tool = tool_for(GENERATE_SKILL, subject)
            add(tool, lower_captions(tool, gen, None, sc_id), [], [sc_id], list(gen.get("decision_ids") or []), st["fp"], skill=GENERATE_SKILL)
            burn = next((op for op in (d.get("captions") or {}).get("operations") or [] if op["asset"] == subject and op["type"] == "captions.burn"), None)
            if burn is not None:
                st["gen"] += 1
                out_id = burn.get("output") or f"{subject}_burn"
                paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_burn" / f"{st['stem']}_burn.mp4")
                tool = tool_for(BURN_SKILL, subject)
                b = dict(burn, _language=gen["language"], _cues=gen["cues"])
                add(tool, lower_captions(tool, b, st["current"], out_id, sc_id), [st["current"], sc_id], [out_id], list(burn.get("decision_ids") or []), st["fp"], skill=BURN_SKILL)
                st["current"] = out_id
            mux = next((op for op in (d.get("captions") or {}).get("operations") or [] if op["asset"] == subject and op["type"] == "captions.mux"), None)
            if mux is not None:   # ADR-063: the soft track; the container stays mp4 (mov_text, chosen by ffmpeg-skill/caption from the extension)
                st["gen"] += 1
                out_id = mux.get("output") or f"{subject}_subs"
                paths[out_id] = str(job / "ops" / f"{st['stem']}_{st['gen']:02d}_subs" / f"{st['stem']}_subs.mp4")
                tool = tool_for(MUX_SKILL, subject)
                x = dict(mux, _language=gen["language"], _cues=gen["cues"])
                add(tool, lower_captions(tool, x, st["current"], out_id, sc_id), [st["current"], sc_id], [out_id], list(mux.get("decision_ids") or []), st["fp"], skill=MUX_SKILL)
                st["current"] = out_id
        st["picture"] = st["current"]

    def thumbnail(subject: str) -> None:
        st = state[subject]
        for op in (d.get("graphics") or {}).get("operations") or []:
            if op["asset"] != subject or op["type"] != "graphics.thumbnail":
                continue
            out_id = op.get("output") or f"{subject}_thumbnail"
            ext = "png" if op["format"] == "png" else "jpg"
            art = job / "artifacts"
            outs = [out_id]
            if op.get("batch"):   # ADR-104: one directory of <name>.<ext>, the names the plan read from the table
                outs = [o["output"] for o in op["batch"]["outputs"]]
                for o in op["batch"]["outputs"]:
                    paths[o["output"]] = str(art / f"{st['stem']}_thumbnails" / f"{o['name']}.{ext}")
            elif op.get("variants"):   # thumbnail-skill names variant k <stem>-v<k>; variant 1 is the plan's thumbnail
                paths[out_id] = str(art / f"{st['stem']}_thumbnail-v1.{ext}")
                for k, vid in enumerate(op["variants"]["outputs"], start=2):
                    paths[vid] = str(art / f"{st['stem']}_thumbnail-v{k}.{ext}")
                outs += list(op["variants"]["outputs"])
            else:
                paths[out_id] = str(art / f"{st['stem']}_thumbnail.{ext}")
            if op.get("layers"):
                paths[op["layers"]["output"]] = str(art / f"{st['stem']}_thumbnail_layers" / "layers.json")
                outs.append(op["layers"]["output"])
            skill = thumbnail_skill_of(op)
            tool = tool_for(skill, subject)
            src = st.get("picture") or st["current"]
            add(tool, lower_thumbnail(tool, op, src, out_id), [src], outs, list(op.get("decision_ids") or []), st["fp"], skill=skill)

    def timeline(subject: str) -> None:
        """The subject's cut list as an editor timeline (ADR-052): reads the sources only, never an intermediate, so it depends on
        no other operation; the render project it needs is an intermediate of its own under ops/."""
        st = state[subject]
        for op in (d.get("delivery") or {}).get("timelines") or []:
            if op["asset"] != subject or op["type"] != TIMELINE_SUBJECT:
                continue
            out_id = op.get("output") or f"{subject}_timeline"
            paths[out_id] = str(job / "artifacts" / f"{st['stem']}_timeline.{TIMELINE_EXTENSIONS[op['format']]}")
            project_id = f"{out_id}_project"
            paths[project_id] = str(job / "ops" / f"{st['stem']}_timeline" / f"{st['stem']}_timeline_project.json")
            keys[project_id] = ""
            tool = tool_for(TIMELINE_SKILL, subject)
            inputs = list(dict.fromkeys(c["asset"] for c in op["clips"]))
            add(tool, lower_timeline_export(tool, op, project_id, out_id), inputs, [out_id], list(op.get("decision_ids") or []), st["fp"], skill=TIMELINE_SKILL)

    def nle(subject: str) -> None:
        """ADR-089: nle-bridge export / conform of the subject from the project IR this job executes (the service writes it as
        <job>/nle/project.json before running); the files land in one directory under artifacts/, next to the deliverables."""
        st = state[subject]
        for op in (d.get("delivery") or {}).get("nle") or []:
            if op["asset"] != subject:
                continue
            mode = op["type"].split(".", 1)[1]
            skill, want = NLE_MODES[mode]
            tool = tool_for(skill, subject)
            if tool != want:
                raise CompileError(f"{op['type']} cannot be executed by {tool}; its tool is {want}")
            paths[PROJECT_IR] = str(job / "nle" / "project.json")
            keys[PROJECT_IR] = ""
            out_id = op.get("output") or f"{subject}_nle"
            paths[out_id] = str(job / "artifacts" / f"{st['stem']}_nle_{mode}")
            args = {"project": PROJECT_IR, "subject": subject, "formats": list(op["formats"]), "output": out_id, **({"zip": bool(op.get("zip"))} if mode == "conform" else {})}
            add(tool, args, [PROJECT_IR], [out_id], list(op.get("decision_ids") or []), st["fp"] + "|ir:" + stable_hash(d.get("delivery", {}).get("timelines") or [])[:16], skill=skill)

    def qc_gate(subject: str) -> None:
        """One qc/check per delivery artifact of the subject and one for its subtitle sidecar (ADR-032): kind qa, no output, never reused."""
        qc = (d.get("qa") or {}).get("qc") or {}
        if not qc.get("enabled"):
            return
        st = state[subject]
        row = next((r for r in delivery_subjects(d) if r["id"] == subject), None)
        tol = float((d["qa"].get("thresholds") or {}).get("loudness_tolerance_lu", 2.0))
        for t in d["delivery"]["targets"]:
            art_id = f"{subject}_delivery_{t['id']}"
            # a no-preset target is never platform-checked (no delivery_check op), and a processed or genuinely-
            # untouched-but-audio-only subject has no dedicated delivery_export either (compiler.delivery() only
            # aliases or, for audio-only, does nothing) — gate directly against the subject's own current media
            # instead in those cases, same real bytes as the deliverable. A genuinely untouched subject with a
            # video stream does get a real delivery_export (the stream-copy materialization above), so `art_id`
            # is already in `paths` there and this picks it up automatically; `agent/planner.py`'s `qc_steps()`
            # plans the matching step/tool selection for every one of these cases.
            check_input = art_id if art_id in paths else subject
            if paths.get(check_input) is None:
                continue
            spec = rules_for_subject(row, t, d, tol) if row else {"kind": "delivery", "rules": {}}
            tool = tool_for(QC_SKILL, subject)
            ref_id = None
            if spec.get("reference"):   # ADR-058: the user's master, an input by path like a LUT (never produced by the plan)
                ref_id = "qc_reference"
                paths[ref_id] = spec["reference"]
                keys[ref_id] = ""
            add(tool, lower_qc_check(tool, spec["kind"], check_input, spec["rules"], reference_id=ref_id), [check_input] + ([ref_id] if ref_id else []), [],
                list(qc.get("decision_ids") or []), st["fp"], kind="qa", skill=QC_SKILL)
        for sc_id, srow in (qc.get("sidecars") or {}).items():
            if srow.get("subject") != subject or sc_id not in paths:
                continue
            spec = sidecar_rules()
            ref = srow.get("reference") if srow.get("reference") in paths else None
            tool = tool_for(QC_SKILL, subject)
            add(tool, lower_qc_check(tool, spec["kind"], sc_id, spec["rules"], reference_id=ref), [sc_id] + ([ref] if ref else []), [], list(qc.get("decision_ids") or []), st["fp"], kind="qa", skill=QC_SKILL)
        pkg = (qc.get("packages") or {}).get(subject)
        for t in d["delivery"]["targets"] if pkg else []:   # ADR-065: each target's deliverable set, checked together
            if t["id"] not in pkg.get("targets") or []:
                continue
            art_id = f"{subject}_delivery_{t['id']}"
            check_input = art_id if art_id in paths else subject
            members = [{"artifact_id": art_id, "artifact_type": PACKAGE_TYPES["audio" if row and row.get("audio_only") else "delivery"], "input": check_input}]
            members += [{"artifact_id": pkg[role], "artifact_type": PACKAGE_TYPES[role], "input": pkg[role]} for role in ("captions", "thumbnail") if pkg.get(role) in paths]
            if paths.get(check_input) is None or len(members) < 2:
                continue
            spec = package_rules([dict(m, extension=Path(paths[m["input"]]).suffix) for m in members])
            tool = tool_for(QC_SKILL, subject)
            add(tool, lower_qc_package(tool, members, spec["rules"]), [m["input"] for m in members], [], list(qc.get("decision_ids") or []), st["fp"], kind="qa", skill=QC_SKILL)

    def chunked_delivery(subject: str, t: Dict[str, Any], art_id: str, ext: str, chunked: Dict[str, Any]) -> None:
        """ADR-135: the target's export, chunk by chunk: a frame-accurate cut of each chunk of the programme, exported with the preset, then
        the exported chunks joined by stream copy into the deliverable. Each chunk's operations carry their own chained key (the range is in
        the arguments), so a resumed render reuses the chunks that are done and starts at the first unfinished one."""
        st = state[subject]
        ids = list(t.get("decision_ids") or [])
        tools = chunked.get("tools") or {}
        cut_tool, join_tool = tools.get("cut"), tools.get("join")
        if not cut_tool or not join_tool:
            raise CompileError("chunked_render names no cut / join tool; the plan must name every tool it runs")
        export_tool = tool_for("delivery_export", t["id"])
        cdir = job / "ops" / f"{st['stem']}_chunks_{t['id']}"
        parts: List[str] = []
        total = float(chunked.get("programme_seconds") or 0.0)
        for c in chunked["chunks"]:
            n = int(c["index"])
            cut_id, part_id = f"{subject}_chunk{n:03d}_cut", f"{subject}_chunk{n:03d}_{t['id']}"
            paths[cut_id] = str(cdir / f"chunk{n:03d}_cut.mp4")
            paths[part_id] = str(cdir / f"chunk{n:03d}_{t['id']}.{ext}")
            cargs: Dict[str, Any] = {"input": st["current"], "start": f"{float(c['start']):.6f}", "accurate": True, "output": cut_id}
            if c.get("end") is not None:
                cargs["end"] = f"{float(c['end']):.6f}"
            secs = (float(c["end"]) if c.get("end") is not None else total) - float(c["start"])
            o = add(cut_tool, cargs, [st["current"]], [cut_id], ids, st["fp"], skill="render_chunk")
            o.chunk, o.media_seconds = n, max(0.0, round(secs, 3))
            o = add(export_tool, {"input": cut_id, "preset": t["preset"], "no_normalize": True, "output": part_id}, [cut_id], [part_id], ids, st["fp"], skill="delivery_export")
            o.chunk, o.media_seconds = n, max(0.0, round(secs, 3))
            parts.append(part_id)
        o = add(join_tool, {"inputs": parts, "transition": "none", "copy": True, "output": art_id}, parts, [art_id], ids, st["fp"], skill="render_chunk_join")
        o.chunk_join = True

    def delivery(subject: str) -> None:
        st = state[subject]
        for t in d["delivery"]["targets"]:
            art_id = f"{subject}_delivery_{t['id']}"
            if t.get("loudness"):   # ADR-176: the finished picture with its audio set to this version's loudness (ffmpeg-skill loudness: the video stream-copied, two passes)
                ext = Path(paths[st["current"]]).suffix.lstrip(".").lower() or "mp4"
                paths[art_id] = str(job / "artifacts" / f"{st['stem']}_{t['id']}.{ext}")
                lv = t["loudness"]
                add(tool_for("loudness_normalization", t["id"]), {"input": st["current"], "lufs": lv["lufs"], "tp": lv["tp"], "output": art_id}, [st["current"]], [art_id],
                    list(t.get("decision_ids") or []), st["fp"], skill="loudness_normalization")
                add(tool_for("delivery_check", t["id"]), {"input": art_id, "platform": t.get("platform", "custom"), "lufs": lv["lufs"], "tp": lv["tp"]}, [art_id], [], list(t.get("decision_ids") or []), st["fp"],
                    kind="qa", skill="delivery_check")
            elif t.get("preset"):
                ext = {"prores": "mov", "gif": "gif"}.get(t["preset"], "mp4")
                if t.get("set"):   # ADR-162: a delivery preset's files: .mov (.webm for vp9-alpha); a key-fill export writes the key beside the fill as <fill stem>_key.mov
                    ext = dpresets.extension(t["preset"]) or ext
                paths[art_id] = str(job / "artifacts" / f"{st['stem']}_{t['id']}.{ext}")
                if t.get("key"):
                    paths[f"{art_id}_key"] = str(job / "artifacts" / f"{st['stem']}_{t['id']}_key.mov")
                chap = (d.get("delivery") or {}).get("chapters")
                chap = chap if chap and chap.get("asset") == subject and t["id"] in (chap.get("targets") or []) else None
                exp_id = f"{art_id}_nochapters" if chap else art_id   # ADR-137: the export, then the chapters written into a copy of it
                if chap:
                    paths[exp_id] = str(job / "ops" / f"{st['stem']}_chapters_{t['id']}" / f"{st['stem']}_{t['id']}_nochapters.{ext}")
                chunked = d.get("chunked_render")
                if chunked and chunked.get("subject") == subject and t["id"] in (chunked.get("targets") or []):
                    chunked_delivery(subject, t, exp_id, ext, chunked)
                else:
                    # ADR-121: the agent's own loudness decision wins over ffmpeg-skill 4.0's platform-preset normalisation; the adapter passes
                    # --no-normalize only where the checkout publishes it and the preset is a platform preset
                    args = {"input": st["current"], "preset": t["preset"], "no_normalize": True, "output": exp_id}
                    if t.get("alpha_mode"):   # ADR-162: the alpha presets state how the colour is stored (straight | premultiplied); read back by the engine
                        args["alpha_mode"] = t["alpha_mode"]
                    add(tool_for("delivery_export", t["id"]), args, [st["current"]], [exp_id] + ([f"{art_id}_key"] if t.get("key") else []), list(t.get("decision_ids") or []),
                        st["fp"], skill="delivery_export")
                if chap:
                    chap_tool = tool_for(CHAPTERS_SKILL, subject)
                    if chap_tool.rsplit("/", 1)[-1] != CHAPTERS_TOOL_NAME:
                        raise CompileError(f"{CHAPTERS_SKILL} needs the engine's {CHAPTERS_TOOL_NAME} tool, the plan names {chap_tool}")
                    file_id = f"{art_id}_chapters_txt"
                    paths[file_id] = str(job / "ops" / f"{st['stem']}_chapters_{t['id']}" / "chapters.txt")
                    margs = {"input": exp_id, "chapters": file_id, "chapter_list": [{"start": float(c["start"]), "title": c["title"]} for c in chap["chapters"]], "output": art_id}
                    add(chap_tool, margs, [exp_id], [art_id], list(chap.get("decision_ids") or []), st["fp"], skill=CHAPTERS_SKILL)
                add(tool_for("delivery_check", t["id"]), {"input": art_id, "platform": t.get("platform", "custom")}, [art_id], [], list(t.get("decision_ids") or []), st["fp"], kind="qa", skill="delivery_check")
            elif st["current"] not in d["assets"]:
                # generic profile: the last processed intermediate is the deliverable (no re-encode). Checking
                # "not a raw source asset" rather than "!= subject" matters for a concat/audio_concat programme:
                # its own subject id *is* the id of a real, already-produced (in-workspace) op output from the
                # moment it's created, so `st["current"] != subject` never fires and this alias — and therefore
                # the deliverable's own Artifact registration and QC gate — would never fire either, even though
                # real work already produced it (unlike an untouched single source, whose subject id names the
                # external, unregistrable original asset the whole way through).
                paths[art_id] = paths[st["current"]]
            elif (d["assets"][st["current"]].get("technical") or {}).get("video"):
                # generic profile, genuinely untouched: st["current"] is still a raw source asset, which
                # ArtifactStore.check_path() (ADR-022) refuses to register directly since it lives outside the
                # workspace. Materialize it with a real stream copy (ffmpeg-skill export.py --preset copy) instead
                # of aliasing the external path — same bytes, a real in-workspace file. Requires a video stream
                # (export.py dies without one); `agent/planner.py`'s `delivery_steps()` plans the matching
                # delivery_export step/tool selection for exactly this case, gated on the same condition.
                ext = Path(paths[st["current"]]).suffix.lstrip(".").lower() or "mp4"
                paths[art_id] = str(job / "artifacts" / f"{st['stem']}_{t['id']}.{ext}")
                args = {"input": st["current"], "preset": "copy", "output": art_id}
                add(tool_for("delivery_export", t["id"]), args, [st["current"]], [art_id], list(t.get("decision_ids") or []), st["fp"], skill="delivery_export")

    def mic_files(asset_id: str, asset: Dict[str, Any], mics: List[Dict[str, Any]], sr: int, ids: List[str]) -> None:
        """ADR-134: each microphone as a mono WAV at the clip's rate: a channel of the clip (--channel N), or its own file (--mono)."""
        st = state[asset_id]
        decl = {x.get("id"): x for x in asset.get("microphones") or []}
        for x in mics:
            if x["output"] in paths:
                continue
            paths[x["output"]] = str(job / "ops" / f"{st['stem']}_00_mic_{x['id']}" / f"{st['stem']}_mic_{x['id']}.wav")
            tool = tool_for(MIC_EXTRACT_SKILL, asset_id)
            if "channel" in x:
                args: Dict[str, Any] = {"input": asset_id, "channel": int(x["channel"]), "sample_rate": int(sr), "output": x["output"]}
                ins, fp = [asset_id], f"{st['fp']}|channel:{int(x['channel'])}"
            else:
                src = f"{x['output']}_source"
                paths[src], keys[src] = x["path"], ""
                args = {"input": src, "mono": True, "sample_rate": int(sr), "output": x["output"]}
                if x.get("audio_stream") is not None:
                    args["audio_stream"] = int(x["audio_stream"])
                sha = ((decl.get(x["id"]) or {}).get("source") or {}).get("sha256")
                ins, fp = [src], ("sha256:" + sha) if sha else source_fingerprint({"path": x["path"], "technical": {"file": _stat(x["path"])}})
            add(tool, args, ins, [x["output"]], ids, fp, skill=MIC_EXTRACT_SKILL)

    def automix_stage(asset_id: str, asset: Dict[str, Any], rec: Dict[str, Any]) -> str:
        st = state[asset_id]
        ids = list(rec.get("decision_ids") or [])
        mic_files(asset_id, asset, rec["microphones"], rec["sample_rate"], ids)
        out = rec["output"]
        paths[out] = str(job / "ops" / f"{st['stem']}_00_automix" / f"{st['stem']}_automix.wav")
        tool = tool_for(AUTOMIX_SKILL, asset_id)
        if tool != AUDIO_TOOL:
            raise CompileError(f"AUTOMIX runs on {AUDIO_TOOL}, the plan names {tool}")
        args: Dict[str, Any] = {"operation": "AUTOMIX", "inputs": [x["output"] for x in rec["microphones"]], "window_ms": float(rec["window_ms"]),
                                "max_gain_rate_db_per_s": float(rec["max_gain_rate_db_per_s"]), "channels": [dict(c) for c in rec["channels"]], "output": out}
        if rec.get("hold_below_dbfs") is not None:
            args["hold_below_dbfs"] = float(rec["hold_below_dbfs"])
        add(tool, args, list(args["inputs"]), [out], ids, st["fp"], skill=AUTOMIX_SKILL)
        mux = rec["mux"]
        ext = Path(asset["path"]).suffix.lower() or ".mp4"
        paths[mux["output"]] = str(job / "ops" / f"{st['stem']}_00_automix_mux" / f"{st['stem']}_automix_mux{ext}")
        mtool = tool_for(AUDIO_MUX_SKILL, asset_id)
        add(mtool, {"input": st["current"], "replace": out, "output": mux["output"]}, [st["current"], out], [mux["output"]], ids, st["fp"], skill=AUDIO_MUX_SKILL)
        return mux["output"]

    def language_tracks_stage(asset_id: str, asset: Dict[str, Any], rec: Dict[str, Any]) -> None:
        st = state[asset_id]
        tr = rec["language_tracks"]
        ids = list(tr.get("decision_ids") or []) + [i for i in rec.get("decision_ids") or [] if i not in (tr.get("decision_ids") or [])]
        mic_files(asset_id, asset, tr["microphones"], rec["sample_rate"], ids)
        ins = list(tr["inputs"])
        if tr.get("remove"):
            ctool = tool_for("audio_cut", asset_id)
            for i, c in dict.fromkeys(zip(list(ins), tr["cut"])):   # the floor (an input of every track) is cut once
                paths[c] = str(job / "ops" / f"{st['stem']}_00_language_cut" / f"{c}.wav")
                add(ctool, {"operation": "CUT", "input": i, "remove": [list(r) for r in tr["remove"]], "output": c}, [i], [c], ids, st["fp"], skill="audio_cut")
            ins = list(tr["cut"])
        out = tr["output"]
        paths[out] = str(job / "artifacts" / f"{st['stem']}_language_tracks.{tr['format']}")
        tool = tool_for(TRACKS_SKILL, asset_id)
        if tool != AUDIO_TOOL:
            raise CompileError(f"MIX_TRACKS runs on {AUDIO_TOOL}, the plan names {tool}")
        add(tool, {"operation": "MIX_TRACKS", "inputs": ins, "levels": [dict(lv) for lv in tr["levels"]],
                   "languages": [dict(l, inputs=list(l["inputs"])) for l in tr["languages"]], "format": tr["format"], "output": out}, ins, [out], ids, st["fp"], skill=TRACKS_SKILL)

    bleed = next((op for op in d["audio"]["operations"] if op["type"] == "voice.bleed_reduce"), None)
    if bleed is not None:
        # ADR-073: one voice-enhance call for every mixed input as recorded (a mixed input carries no cut); each cleaned track is written as
        # <input name>_a0.wav into one directory of the job, which is where the Skill puts it
        ins, outs = list(bleed["inputs"]), list(bleed["outputs"])
        out_dir = job / "ops" / "00_bleed_reduce"
        for a, o in zip(ins, outs):
            paths[a] = d["assets"][a]["path"]
            keys.setdefault(a, "")
            paths[o] = str(out_dir / voice_stem_name(d["assets"][a]["path"]))
        tool = tool_for(VOICE_OPERATIONS["voice.bleed_reduce"]["skill"], PROGRAMME_AUDIO)
        add(tool, lower_voice_op(tool, bleed, ins, outs), ins, outs, list(bleed.get("decision_ids") or []),
            "bleed:" + stable_hash([source_fingerprint(d["assets"][a]) for a in ins])[:16], skill=VOICE_OPERATIONS["voice.bleed_reduce"]["skill"])
    for idx, (asset_id, asset) in enumerate(d["assets"].items(), start=1):
        paths[asset_id] = asset["path"]
        keys[asset_id] = ""
        fp = source_fingerprint(asset)
        stem = f"{idx:02d}_{Path(asset['path']).stem}"  # index keeps two inputs with the same file name apart
        state[asset_id] = {"current": asset_id, "gen": 0, "stem": stem, "fp": fp}
        st = state[asset_id]
        mic = next((r for r in (d["audio"].get("automix") or []) if r.get("asset") == asset_id), None)
        if mic is not None:   # ADR-134: the microphones' automix replaces the clip's sound before anything else edits it
            st["current"] = automix_stage(asset_id, asset, mic)
        faces = next((op for op in d["video"]["operations"] if op["asset"] == asset_id and op["type"] == FACE_SUBJECT), None)
        if faces is not None:   # ADR-090: faces blurred on the source timeline, before the trim re-times it
            ids = list(faces.get("decision_ids") or [])
            seg_ids = [f"{asset_id}_faces_seg{n:02d}" for n in range(1, len(faces["regions"]) + 1)]
            blur_ids = [[f"{asset_id}_faces_blur{n:02d}_{k}" for k in range(1, len(reg["rects"]) + 1)] for n, reg in enumerate(faces["regions"], start=1)]
            out_id = faces.get("output") or f"{asset_id}_redact_faces"
            ftools = {sk: tool_for(sk, asset_id) for sk in FACE_TOOL_NAMES}
            cuts, blurs, broll = lower_redact_faces(ftools, faces, st["current"], seg_ids, blur_ids, out_id)
            st["gen"] += 1
            fdir = job / "ops" / f"{stem}_{st['gen']:02d}_redact_faces"
            for c, row in zip(cuts, blurs):
                paths[c["output"]] = str(fdir / f"{c['output']}.mp4")
                add(ftools[FACE_SEGMENT_SKILL], c, [c["input"]], [c["output"]], ids, fp, skill=FACE_SEGMENT_SKILL)
                for b in row:
                    paths[b["output"]] = str(fdir / f"{b['output']}.mp4")
                    add(ftools[FACE_BLUR_SKILL], b, [b["input"]], [b["output"]], ids, fp, skill=FACE_BLUR_SKILL)
            paths[out_id] = str(fdir / f"{stem}_redact_faces.mp4")
            add(ftools[FACE_COMPOSITE_SKILL], broll, [broll["input"]] + list(broll["insert"]), [out_id], ids, fp, skill=FACE_COMPOSITE_SKILL)
            st["current"] = out_id
        for op in d["video"]["operations"]:
            if op["asset"] != asset_id or op["type"] != "video.trim":
                continue
            st["gen"] += 1
            out_id = f"{asset_id}_trim"
            paths[out_id] = str(job / "ops" / f"{stem}_{st['gen']:02d}_trim" / f"{stem}_trim.mp4")
            trim_skill = next((sk for sk in TRIM_SKILLS if (sk, asset_id) in step_tools), "silence_cleanup")   # ADR-062 / ADR-099: the plan's step names which skill runs it
            tool = tool_for(trim_skill, asset_id)
            args = lower_video_trim(tool, op, st["current"], out_id)
            add(tool, args, [st["current"]], [out_id], list(op.get("decision_ids") or []), fp, skill=trim_skill)
            st["current"] = out_id
        if mic is not None and mic.get("language_tracks"):   # ADR-134: the interpreters' tracks, cut like the picture, as one MKV beside the programme
            language_tracks_stage(asset_id, asset, mic)
        cut = next((op for op in d["audio"]["operations"] if op["type"] == "audio.cut" and op["asset"] == asset_id), None)
        if cut is not None:   # audio production path (ADR-030): the silence decisions as one audio.cut; audio outputs are WAV
            st["gen"] += 1
            out_id = f"{asset_id}_cut"
            paths[out_id] = str(job / "ops" / f"{stem}_{st['gen']:02d}_cut" / f"{stem}_cut.wav")
            tool = tool_for("audio_cut", asset_id)
            add(tool, lower_audio_op(tool, cut, st["current"], out_id), [st["current"]], [out_id], list(cut.get("decision_ids") or []), fp, skill="audio_cut")
            st["current"] = out_id
        filler = next((op for op in d["audio"]["operations"] if op["type"] == "audio.filler_remove" and op["asset"] == asset_id), None)
        if filler is not None:   # ADR-072: the filler words at their timings on the cut audio (the planner carried them through the cut)
            st["gen"] += 1
            out_id = f"{asset_id}_filler_remove"
            paths[out_id] = str(job / "ops" / f"{stem}_{st['gen']:02d}_filler_remove" / f"{stem}_filler_remove.wav")
            tool = tool_for("audio_filler_remove", asset_id)
            add(tool, lower_audio_op(tool, filler, st["current"], out_id), [st["current"]], [out_id], list(filler.get("decision_ids") or []), fp, skill="audio_filler_remove")
            st["current"] = out_id
        if bleed is not None and asset_id in bleed["inputs"]:
            st["current"] = bleed["outputs"][bleed["inputs"].index(asset_id)]
        for vt in VOICE_PER_INPUT:   # ADR-073: dereverberation, then isolation, after the cut / filler removal (float / 48 kHz mono WAV)
            vop = next((op for op in d["audio"]["operations"] if op["type"] == vt and op["asset"] == asset_id), None)
            if vop is None:
                continue
            name, skill = vt.split(".", 1)[1], VOICE_OPERATIONS[vt]["skill"]
            st["gen"] += 1
            out_id = f"{asset_id}_{name}"
            paths[out_id] = str(job / "ops" / f"{stem}_{st['gen']:02d}_{name}" / f"{stem}_{name}.wav")
            tool = tool_for(skill, asset_id)
            add(tool, lower_voice_op(tool, vop, st["current"], out_id), [st["current"]], [out_id], list(vop.get("decision_ids") or []), fp, skill=skill)
            st["current"] = out_id
        on_audio = cut is not None or filler is not None or any(op["asset"] == asset_id and (op["type"] != "audio.loudness" or "input" in op) for op in d["audio"]["operations"]) \
            or asset_id in (audio_concat.get("inputs") or [] if audio_concat else [])
        if on_audio:
            if audio_concat is None:
                audio_edits(asset_id)
                loudness(asset_id)
                delivery(asset_id)
        elif concat is None and switch is None and grid is None:
            edits(asset_id)
            dubs(asset_id)
            finishing(asset_id)
            inserts(asset_id)
            loudness(asset_id)
            delivery(asset_id)
            timeline(asset_id)
            nle(asset_id)
            thumbnail(asset_id)
            qc_gate(asset_id)
    bgm = next((op for op in d["audio"]["operations"] if op["type"] == BGM_SUBJECT), None)
    if bgm is not None:   # ADR-092: the bed sound-design makes for the mix; the mix takes it as its last input
        lib_id = None
        if bgm.get("library"):
            lib_id = "bgm_library"
            paths[lib_id] = bgm["library"]
            keys[lib_id] = ""
        out_id = bgm["output"]
        paths[out_id] = str(job / "ops" / "00_bgm" / f"{out_id}.wav")
        sk = bgm_skill_of(bgm)
        tool = tool_for(sk, BGM_INPUT)
        add(tool, lower_bgm(tool, bgm, out_id, lib_id), [lib_id] if lib_id else [], [out_id], list(bgm.get("decision_ids") or []),
            "bgm:" + stable_hash([bgm.get(k) for k in ("mode", "library", "prompt", "tags", "mood", "file", "crossfade", "seed", "duration")])[:16], skill=sk)
        state[BGM_INPUT] = {"current": out_id, "gen": 1, "stem": "bgm", "fp": "bgm"}
    if audio_concat is not None:
        subject = audio_concat.get("output") or PROGRAMME_AUDIO
        inputs = [state[a]["current"] for a in audio_concat["inputs"]]
        fp = "concat:" + stable_hash([source_fingerprint(d["assets"][a]) if a in d["assets"] else a for a in audio_concat["inputs"]])[:16]
        state[subject] = {"current": subject, "gen": 1, "stem": subject, "fp": fp}
        name = audio_concat["type"].split(".", 1)[1]
        paths[subject] = str(job / "ops" / f"{subject}_01_{name}" / f"{subject}.wav")
        skill = AUDIO_OPERATIONS[audio_concat["type"]]["skill"]
        tool = tool_for(skill, subject)
        add(tool, lower_audio_op(tool, audio_concat, inputs, subject), inputs, [subject], list(audio_concat.get("decision_ids") or []), fp, skill=skill)
        audio_edits(subject)
        loudness(subject)
        delivery(subject)
    if concat is not None:
        # the multi-source timeline: every (trimmed) input in the decided order → one programme; the chain continues on it
        subject = concat.get("output") or PROGRAMME
        inputs = [state[a]["current"] for a in concat["inputs"]]
        fp = "concat:" + stable_hash([source_fingerprint(d["assets"][a]) for a in concat["inputs"]])[:16]
        state[subject] = {"current": subject, "gen": 1, "stem": subject, "fp": fp}
        paths[subject] = str(job / "ops" / f"{subject}_01_concat" / f"{subject}.mp4")
        tool = tool_for("video_concat", subject)
        refs: Dict[str, str] = {}
        if concat.get("stinger"):   # ADR-099: the stinger file, by artifact id like an overlay image (the adapter makes it a video source)
            refs["stinger"] = f"{subject}_stinger"
            paths[refs["stinger"]], keys[refs["stinger"]] = concat["stinger"], ""
        args = lower_video_edit(tool, concat, inputs, subject, refs)
        add(tool, args, inputs + list(refs.values()), [subject], list(concat.get("decision_ids") or []), fp, skill="video_concat")
        xf = (d["audio"].get("take_crossfade") or None)
        if xf is not None:
            # ADR-054: the programme audio with crossfaded joins, built beside the picture and muxed under it; the chain continues on the mux
            xids = list(xf.get("decision_ids") or [])
            for sp in xf["spans"]:
                if sp["output"] == sp["asset"]:
                    continue
                a_st = state[sp["asset"]]
                paths[sp["output"]] = str(job / "ops" / f"{a_st['stem']}_xfade_audio" / f"{a_st['stem']}_xfade_audio.wav")
                tool = tool_for("audio_cut", sp["asset"])
                add(tool, lower_take_crossfade(tool, "span", sp, sp["output"]), [sp["asset"]], [sp["output"]], xids, a_st["fp"], skill="audio_cut")
            for c in xf["concats"]:
                paths[c["output"]] = str(job / "ops" / f"{subject}_xfade" / f"{c['output']}.wav")
                tool = tool_for("audio_concat", c["output"])
                add(tool, lower_take_crossfade(tool, "concat", c, c["output"]), list(c["inputs"]), [c["output"]], xids, fp, skill="audio_concat")
            mux = dict(xf["mux"], video=state[subject]["current"])
            state[subject]["gen"] += 1
            paths[mux["output"]] = str(job / "ops" / f"{subject}_{state[subject]['gen']:02d}_xfade" / f"{subject}_xfade.mp4")
            tool = tool_for(AUDIO_MUX_SKILL, subject)
            add(tool, lower_take_crossfade(tool, "mux", mux, mux["output"]), [mux["video"], mux["audio"]], [mux["output"]], xids, fp, skill=AUDIO_MUX_SKILL)
            state[subject]["current"] = mux["output"]
        edits(subject)
        dubs(subject)
        finishing(subject)
        inserts(subject)
        loudness(subject)
        delivery(subject)
        timeline(subject)
        nle(subject)
        thumbnail(subject)
        qc_gate(subject)
    if switch is not None:
        # ADR-045: multicam aligns every (trimmed) input by audio then cuts between them per the decided switch list → one programme
        subject = switch.get("output") or PROGRAMME
        inputs = [state[a]["current"] for a in switch["inputs"]]
        fp = "switch:" + stable_hash([source_fingerprint(d["assets"][a]) for a in switch["inputs"]])[:16]
        state[subject] = {"current": subject, "gen": 1, "stem": subject, "fp": fp}
        paths[subject] = str(job / "ops" / f"{subject}_01_switch" / f"{subject}.mp4")
        tool = tool_for("camera_switch", subject)
        args = lower_video_edit(tool, switch, inputs, subject)
        add(tool, args, inputs, [subject], list(switch.get("decision_ids") or []), fp, skill="camera_switch")
        edits(subject)
        dubs(subject)
        finishing(subject)
        inserts(subject)
        loudness(subject)
        delivery(subject)
        thumbnail(subject)
        qc_gate(subject)
    if grid is not None:
        # ADR-046: grid.py composites every (trimmed) input side by side into one COLSxROWS programme
        subject = grid.get("output") or PROGRAMME
        inputs = [state[a]["current"] for a in grid["inputs"]]
        fp = "grid:" + stable_hash([source_fingerprint(d["assets"][a]) for a in grid["inputs"]])[:16]
        state[subject] = {"current": subject, "gen": 1, "stem": subject, "fp": fp}
        paths[subject] = str(job / "ops" / f"{subject}_01_grid" / f"{subject}.mp4")
        tool = tool_for("video_grid", subject)
        args = lower_video_edit(tool, grid, inputs, subject)
        add(tool, args, inputs, [subject], list(grid.get("decision_ids") or []), fp, skill="video_grid")
        edits(subject)
        dubs(subject)
        finishing(subject)
        inserts(subject)
        loudness(subject)
        delivery(subject)
        thumbnail(subject)
        qc_gate(subject)
    for doc in (d.get("qa") or {}).get("documents") or []:   # ADR-095: artifacts-skill verifies the document read-only; QA gates on its checks
        tool = tool_for(DOCUMENT_SKILL, "")
        if tool.rsplit("/", 1)[-1] != DOCUMENT_TOOL_NAME:
            raise CompileError(f"{DOCUMENT_SKILL} needs a verify tool, the plan names {tool}")
        paths[doc["id"]], keys[doc["id"]] = doc["path"], ""
        add(tool, {"input": doc["id"], **({"preset": doc["preset"]} if doc.get("preset") else {})}, [doc["id"]], [], list(doc.get("decision_ids") or []), "", kind="qa",
            skill=DOCUMENT_SKILL)
    return ops, paths
