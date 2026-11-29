"""Measured motion graphics (ADR-093; the Remotion Skill's roadmap step 4, agent side: SkillSpec measured_motion -> pipeline, CONFIRM): one Remotion
composition over the subject's picture, drawn by the Remotion Skill's pipeline from the media Skill's measurements, after the edits and before the
finishing.

    Requirement (`--set remotion.comp=<composition> remotion.project=<the user's Remotion project>`) → TRANSFORM `video.measured_motion` (approval floor
    CONFIRM) → IR `video.measured_motion {asset, input, output, comp, project, captions?, options?, font_file?, beats?, conform?, fast?, aspect?, fit?, width?}`
    → step `measured_motion` (the Skill's pipeline tool: analyze → render, verified; no delivery: the agent delivers)

- **Requirements** (`--set` only; a refinement without the composition, an unknown key or a value outside the contract is refused before analysis):
  `remotion.comp` -- one of the compositions that keep the source's clock (Captioned, PeakPulse, Titled, BeatMontage, Karaoke, Pip); Jumpcut and
  Highlights cut the picture to a length known only after the render and are refused (the agent's own silence cut is the jump cut it plans);
  `remotion.project` -- a Remotion project made by the Skill's init.py (a folder with package.json; the agent never runs `npm install`);
  `remotion.captions` / `.options` / `.font_file` (files the user names), `.beats` / `.conform` / `.fast` (switches). The contract's `aspect` /
  `width` / `fit` are not taken: they change the frame the agent's later steps plan on (reshape with edit.fit / edit.fill / edit.resize).
- **Decision**: on the programme or each video input, TRANSFORM `video.measured_motion` (risk MEDIUM, approval `video.measured_motion.approval` with
  floor CONFIRM: a browser render of new graphics over the picture, under Remotion's own licence -- free for individuals and companies of up to 3
  people). BLOCK: the project's Remotion is not installed (`node_modules/remotion`, the file its doctor reads: run `npm install` there), the subject
  has no video. Without the
  Skill (or Node / the media Skill missing, as its doctor says) the step is handed off naming the Skill (PACKAGE_ID)."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..models import Requirement
from ..tools.remotion.adapter import COMPOSITIONS, CUTTING_COMPOSITIONS, EMPHASIS_AUTO, EMPHASIS_STYLES, LAYERS_SCHEMA, PACKAGE_ID
from .editing import EditRequirementError

PREFIX = "remotion."
SWITCH = "remotion.comp"
SUBJECT = "video.measured_motion"
SKILL = "measured_motion"
FILE_KEYS = ("captions", "options", "font_file", "words", "emphasis")   # ADR-171: words / emphasis are the user's files (or, below, the agent's own lists)
BOOL_KEYS = ("beats", "conform", "fast", "layers")
LAYER_COMPOSITIONS = ("Captioned", "Karaoke", "Titled")   # ADR-175: the compositions of the agent's list that `--layers` can split (Emphasis / KineticType are not in the agent's list)
# ADR-171 (Emphasis, remotion-ffmpeg-skill 0.21.0): `remotion.words=transcript` takes the word timings of the transcript of this plan (the words on the delivered
# timeline), `remotion.emphasis` is a file or a list of words / {text, at?, style?}, `remotion.emphasis_auto` is numbers and / or names
WORDS_KEY, EMPHASIS_KEY, AUTO_KEY = PREFIX + "words", PREFIX + "emphasis", PREFIX + "emphasis_auto"
TRANSCRIPT = "transcript"
REQUIREMENT_KEYS = (SWITCH, "remotion.project") + tuple(PREFIX + k for k in FILE_KEYS + BOOL_KEYS) + (AUTO_KEY,)
APPROVAL_KEY = ("video.measured_motion.approval", "CONFIRM")
DATA_KEYS = ("words_data", "emphasis_data")   # the agent's own lists (the plan fills them from the transcript; never a requirement)
PARAMS = ("comp", "project") + FILE_KEYS + BOOL_KEYS + ("emphasis_auto",) + DATA_KEYS
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")


PASS_KEY = "edit.youtube_pass"   # ADR-171: with the pass on, a project alone is not an error: the pass derives the composition (agent/youtube_pass.py)


def parse_remotion_requirements(values: Dict[str, Any], pass_on: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """The composition asked for ({comp, project, ...}) or None; EditRequirementError on anything refused. `pass_on`: the YouTube pass is on (default: the values' own
    edit.youtube_pass), so `remotion.project` without a composition waits for the one the pass derives."""
    given = {k: v for k, v in (values or {}).items() if k.startswith(PREFIX) and v is not None}
    unknown = sorted(k for k in given if k not in REQUIREMENT_KEYS)
    frame = [k for k in unknown if k in ("remotion.aspect", "remotion.width", "remotion.fit")]
    if frame:
        raise EditRequirementError(f"{', '.join(frame)}: the composition is drawn in the subject's own frame (the agent's later steps plan on it); "
                                   "reshape with edit.fit / edit.fill / edit.resize or a delivery preset")
    if unknown:
        raise EditRequirementError(f"unknown requirement key(s): {', '.join(unknown)}; known: {', '.join(REQUIREMENT_KEYS)}")
    if not given:
        return None
    comp = given.get(SWITCH)
    if comp is None and set(given) == {"remotion.project"} and (pass_on if pass_on is not None else (values or {}).get(PASS_KEY) in _ON):
        return None
    if comp is None:
        raise EditRequirementError(f"{', '.join(sorted(given))} refine {SWITCH}, which is not set")
    if comp in CUTTING_COMPOSITIONS:
        raise EditRequirementError(f"{SWITCH}={comp} cuts the picture to a length known only after the render; the agent plans the jump cut itself "
                                   f"(silence removal) -- use one of {', '.join(COMPOSITIONS)}")
    if comp not in COMPOSITIONS:
        raise EditRequirementError(f"{SWITCH} must be one of {', '.join(COMPOSITIONS)}, got {comp!r}")
    out: Dict[str, Any] = {"comp": comp}
    if _on(given.get(PREFIX + "layers")) and comp not in LAYER_COMPOSITIONS:
        raise EditRequirementError(f"{PREFIX}layers: the Remotion Skill's --layers writes the graphic groups of {', '.join(LAYER_COMPOSITIONS)} (and Emphasis / KineticType, "
                                   f"which this agent does not plan); {comp} has none to split")
    proj = given.get("remotion.project")
    if not isinstance(proj, str) or not os.path.isfile(os.path.join(proj, "package.json")):
        raise EditRequirementError(f"remotion.project must name a Remotion project made by {PACKAGE_ID}'s init.py (a folder with package.json); "
                                   "the agent never creates one or runs npm install")
    out["project"] = os.path.abspath(proj)
    for k in FILE_KEYS:
        if PREFIX + k in given:
            v = given[PREFIX + k]
            if k == "words" and v == TRANSCRIPT:   # ADR-171: the transcript's own word timings, mapped through this plan's edits
                out["words_source"] = TRANSCRIPT
                continue
            if k == "emphasis" and isinstance(v, (list, tuple)):   # ADR-171: the words themselves
                out["emphasis_data"] = _emphasis_list(v)
                continue
            if not isinstance(v, str) or not os.path.isfile(v):
                raise EditRequirementError(f"{PREFIX + k} must be an existing file{' (or a list of words)' if k == 'emphasis' else ' (or the word transcript)' if k == 'words' else ''}, got {v!r}")
            out[k] = os.path.abspath(v)
    if AUTO_KEY in given:
        kinds = [x.strip() for x in str(given[AUTO_KEY]).split(",") if x.strip()]
        if not kinds or any(x not in EMPHASIS_AUTO for x in kinds) or len(set(kinds)) != len(kinds):
            raise EditRequirementError(f"{AUTO_KEY} must be {' and / or '.join(EMPHASIS_AUTO)} (comma-separated), got {given[AUTO_KEY]!r}")
        out["emphasis_auto"] = ",".join(kinds)
    emph = [k for k in ("emphasis", "emphasis_data", "emphasis_auto") if k in out]
    if comp == "Emphasis":
        if not ("words" in out or "words_source" in out):
            raise EditRequirementError(f"{SWITCH}=Emphasis needs the word timings: {WORDS_KEY}=<a transcript or word-timing JSON file> or {WORDS_KEY}=transcript (this plan's own)")
        if not emph:
            raise EditRequirementError(f"{SWITCH}=Emphasis needs the words to emphasise ({EMPHASIS_KEY}) or the kinds to find in the captions ({AUTO_KEY})")
    elif emph or "words" in out or "words_source" in out:
        raise EditRequirementError(f"{WORDS_KEY} / {EMPHASIS_KEY} / {AUTO_KEY} belong to {SWITCH}=Emphasis (it is {comp})")
    for k in BOOL_KEYS:
        if PREFIX + k in given:
            v = given[PREFIX + k]
            v = v.strip().lower() if isinstance(v, str) else v
            if v not in _ON + _OFF:
                raise EditRequirementError(f"{PREFIX + k} is a switch (true / false), got {given[PREFIX + k]!r}")
            if v in _ON:
                out[k] = True
    return out


def _on(v: Any) -> bool:
    return (v.strip().lower() if isinstance(v, str) else v) in _ON


def _emphasis_list(v: Any) -> List[Any]:
    """`remotion.emphasis` as a list: each a word or {text, at?, style?}, the shapes the Skill reads."""
    if not v or len(v) > 500:
        raise EditRequirementError("remotion.emphasis must be a file or a list of 1 to 500 words")
    out: List[Any] = []
    for i, e in enumerate(v):
        if isinstance(e, str) and e.strip():
            out.append(e.strip())
        elif (isinstance(e, dict) and not set(e) - {"text", "at", "style"} and isinstance(e.get("text"), str) and e["text"].strip()
              and (e.get("at") is None or (isinstance(e["at"], (int, float)) and not isinstance(e["at"], bool))) and (e.get("style") is None or e["style"] in EMPHASIS_STYLES)):
            out.append({k: e[k] for k in ("text", "at", "style") if e.get(k) is not None})
        else:
            raise EditRequirementError(f"remotion.emphasis[{i}] must be a word or {{text, at?, style? ({', '.join(EMPHASIS_STYLES)})}}")
    return out


def check_remotion_keys(user_requirements: Dict[str, Any]) -> None:
    parse_remotion_requirements(user_requirements)


def transcript_timed_words(analysis: Any, asset_id: str) -> List[Dict[str, Any]]:
    """The timed words of an input's transcript observation(s) on the source's timeline (ADR-171): [] when it has none (no transcript, or segments without word times)."""
    from .audio import transcript_words
    out: List[Dict[str, Any]] = []
    for o in analysis.observations:
        if o.kind == "transcript" and o.asset_id == asset_id:
            ws, _untimed, _why = transcript_words((o.data or {}).get("segments") or [])
            out += ws or []
    return out


def delivered_words(video_ops: List[Dict[str, Any]], subject: str, sources: List[str], durations: Dict[str, float], analysis: Any) -> List[Dict[str, Any]]:
    """The transcript's timed words of `sources` on the delivered timeline of `subject` (ADR-171): through the same trim / concat offset / speed as the subtitle cues
    (agent/subtitles.py), a word in removed material dropped. This is what Remotion's `--words` reads: the picture it draws on is that timeline."""
    from .subtitles import kept_ranges_of, words_on_timeline
    speed = next((float(op["factor"]) for op in video_ops if op.get("asset") == subject and op.get("type") == "video.speed"), 1.0)
    concat = next((op for op in video_ops if op.get("type") == "video.concat" and op.get("output") == subject), None)
    out: List[Dict[str, Any]] = []
    for src in sources:
        keep = kept_ranges_of(video_ops, src, durations.get(src, 0.0))
        offset = 0.0
        if concat is not None:
            seg = next((s_ for s_ in concat.get("segments") or [] if s_.get("input") == src), None)
            offset = round(float(seg["timeline_range"][0]), 3) if seg else 0.0
        out += words_on_timeline(transcript_timed_words(analysis, src), keep, offset=offset, speed=speed)
    return sorted(out, key=lambda w: (w["start"], w["end"]))


def decide_remotion(eng: Any, m: Dict[str, Requirement], subjects: List[Tuple[str, List[str]]], analysis: Any, approval_for: Callable,
                    probe_ids_of: Callable[[List[str]], List[str]], cap_block: Callable[[str, str], Any]) -> None:
    reqs = [r for k, r in sorted(m.items()) if k.startswith(PREFIX) and r.provenance == "USER"]
    if not reqs:
        return
    p = parse_remotion_requirements({r.key: r.value for r in reqs}, pass_on=m.get(PASS_KEY) is not None and m[PASS_KEY].value in _ON)
    if p is None:
        return
    installed = os.path.isfile(os.path.join(p["project"], "node_modules", "remotion", "package.json"))   # the file the Skill's doctor reads
    words = ", ".join(f"{k} {os.path.basename(str(v)) if k in FILE_KEYS + ('project',) else v}" for k, v in p.items() if k != "comp")
    if p.get("layers"):   # ADR-175
        words += " (one alpha ProRes 4444 file per graphic group and a layers@1 manifest beside the composite, for an editor)"
    for subject, sources in subjects:
        src = [a for a in analysis.assets if a.id in sources]
        ev = [r.id for r in reqs] + probe_ids_of(sources)
        if not src or not all((a.technical or {}).get("video") for a in src):
            eng.decide(subject=SUBJECT, type="BLOCK", decision=f"BLOCK: {SUBJECT} on {subject} (no video stream)", reason=f"{subject} has no video stream to draw on",
                       confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject}, requirements=reqs)
            continue
        if p.get("words_source") == TRANSCRIPT and not any(transcript_timed_words(analysis, a) for a in sources):
            eng.decide(subject=SUBJECT, type="BLOCK", decision=f"BLOCK: {SUBJECT} on {subject} (no timed words in a transcript)",
                       reason=f"{WORDS_KEY}=transcript draws each emphasised word at the time the speech engine measured it, and {subject} has no transcript with word timestamps "
                              f"(no speech recognised, or an engine that gives no word times): give {WORDS_KEY}=<a word-timing file> or transcribe with word timestamps; "
                              "a word's time is never guessed", confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK", provenance="USER", params={"asset_id": subject},
                       requirements=reqs)
            continue
        if not installed:
            eng.decide(subject=SUBJECT, type="BLOCK", decision=f"BLOCK: the Remotion project {os.path.basename(p['project'])} is not installed",
                       reason=f"node_modules/remotion is missing in {os.path.basename(p['project'])}: run `cd {p['project']} && npm install` (Remotion's browser downloads on "
                              "its first render), then plan again; the agent never installs it", confidence=1.0, evidence=ev, risk="HIGH", approval="BLOCK",
                       provenance="USER", params={"asset_id": subject}, requirements=reqs)
            continue
        eng.decide(subject=SUBJECT, type="TRANSFORM", decision=f"{SUBJECT} on {subject}: Remotion {p['comp']} ({words})",
                   reason=f"user asked for the {p['comp']} composition ({reqs[0].source}); {PACKAGE_ID} measures the picture and draws it, "
                          "verifying the render against its timeline; it runs after the edits and before the finishing. Remotion's licence: free for individuals and "
                          "companies of up to 3 people, a company licence beyond",
                   confidence=1.0, evidence=ev, risk="MEDIUM", approval=approval_for(SUBJECT, floor="CONFIRM"), provenance="USER",
                   params={"asset_id": subject, **p}, requirements=reqs, serves_intent=None)
    cap_block(SKILL, f"capability.{SKILL}")


IR_KEYS = ("type", "asset", "input", "output", "decision_ids", "temporal_scope") + PARAMS


def remotion_problems(op: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    extra = sorted(k for k in op if k not in IR_KEYS)
    if extra:
        errs.append(f"{SUBJECT}: parameters {extra} are not in the operation's vocabulary")
    if op.get("comp") not in COMPOSITIONS:
        errs.append(f"{SUBJECT}: comp {op.get('comp')!r} is not one of {', '.join(COMPOSITIONS)}")
    if not op.get("project") or not op.get("input") or op.get("output") != f"{op.get('asset')}_measured_motion":
        errs.append(f"{SUBJECT}: needs project, input and output {op.get('asset')}_measured_motion")
    if op.get("comp") == "Emphasis":   # ADR-171: the word timings (a file or the plan's own list) and what to emphasise
        if (op.get("words") is None) == (op.get("words_data") is None) or op.get("words_data") == []:
            errs.append(f"{SUBJECT}: Emphasis needs word timings: exactly one of words (a file) or words_data (not empty: every word of the transcript was cut away?)")
        if not any(op.get(k) is not None for k in ("emphasis", "emphasis_data", "emphasis_auto")):
            errs.append(f"{SUBJECT}: Emphasis needs emphasis, emphasis_data or emphasis_auto")
    elif any(op.get(k) is not None for k in ("words", "words_data", "emphasis", "emphasis_data", "emphasis_auto")):
        errs.append(f"{SUBJECT}: words / emphasis belong to the Emphasis composition (it is {op.get('comp')})")
    return errs
