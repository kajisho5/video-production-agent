"""Sound effects of the YouTube pass (ADR-177, roadmap step 27): the cue sheet (sound-design-skill `sfx-cues`) and the effects put under the delivered picture.

    `--set edit.youtube_pass=true edit.youtube_pass.sfx=true edit.youtube_pass.sfx_library=<a sound-design library of the user's own effects>`
      (or the request's words 「効果音」 / "sound effects" with the pass, and the library)
    → TRANSFORM `video.sfx` (approval floor CONFIRM) → IR `video.sfx {asset, input, output, library, chunks: [{cuts, emphasis}]}`
    → the picture's own sound as a WAV (`audio_extract`: audio-production checks a video input's audio against the container's length, and a cut picture's two
      differ by up to 0.2 s, measured: the extraction gives MIX_AT a plain audio file)
    → per chunk of at most 7 events: step `sfx_cues` (sound-design/sfx-cues: the cue sheet, its effect files copied beside it) and step `audio_mix_at`
      (audio-production MIX_AT: the programme's sound, then each cue's file at its start with its gain; read from the sheet when the step runs)
    → one `audio_mux` (the picture stream-copied, the mixed sound under it), the picture's new current.

Where the times come from (never guessed):

- **cut points**: the joins of the plan's kept ranges (the trim's internal cuts, and the joins of a concatenation), on the delivered timeline (trim → concat offset
  → speed, the subtitles' own mapping). The jump cut at the ends of the pass makes none: there is nothing to put an effect on there.
- **emphasis points**: the start of each word of the transcript that holds a digit, on the same delivered timeline (the transcript's own word times, ADR-171). The
  names the Remotion Skill finds for the emphasised captions are found by that Skill when it renders; the plan does not hold them, so no effect is put on a name.

The effects are the user's own (a library with a declared licence, recorded not cleared; `pop` for an emphasis and `whoosh` for a cut are the Skill's defaults, the
library files carry those words as tags). MIX_AT takes the programme and seven effects, so the events are cut into chunks of seven in time order and the chunks
are mixed one after the other; no event is chosen away. At most 8 chunks (56 events); more is refused for the plan by name, not shortened.

A cue that needs `file_offset` (an effect longer in front of its peak than the time before it) fails the mix by name: the Skill's cue sheet is never moved here."""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..models import Requirement

SUBJECT = "video.sfx"
CUES_SKILL, MIX_SKILL, EXTRACT_SKILL = "sfx_cues", "audio_mix_at", "audio_extract"
LIBRARY_KEY = "edit.youtube_pass.sfx_library"
APPROVAL_KEY = ("video.sfx.approval", "CONFIRM")
PER_CALL = 7            # MIX_AT: 8 inputs with the programme
MAX_CHUNKS = 8
EFFECTS = {"cut": "whoosh", "emphasis": "pop"}   # sound-design-skill's defaults: the tags the library's files carry
IR_KEYS = ("type", "asset", "input", "output", "library", "chunks", "events", "decision_ids", "temporal_scope")
_DIGIT = re.compile(r"\d")


class SfxError(ValueError):
    """The library is not what the plan needs: refused before analysis."""


def library_of(values: Dict[str, Any]) -> Optional[str]:
    """The user's sound-design library (a folder with sound-library.json), or None when not given; SfxError when given and not one."""
    lib = (values or {}).get(LIBRARY_KEY)
    if lib is None:
        return None
    if not isinstance(lib, str) or not os.path.isdir(lib):
        raise SfxError(f"{LIBRARY_KEY} must be an existing folder, got {lib!r}")
    if not os.path.isfile(os.path.join(lib, "sound-library.json")):
        raise SfxError(f"{LIBRARY_KEY} {os.path.basename(lib.rstrip(os.sep))!r} is not a sound-design library: import each effect with its licence first "
                       "(sound-design library-import <file> --library <folder> --licence <licence> --kind sfx --tags pop)")
    return os.path.abspath(lib)


def events_of(video_ops: List[Dict[str, Any]], subject: str, sources: List[str], durations: Dict[str, float], analysis: Any) -> Dict[str, Any]:
    """{cuts, emphasis, notes}: the times (seconds on the delivered timeline of `subject`) an effect is asked for."""
    from .remotion import delivered_words
    from .subtitles import kept_ranges_of
    speed = next((float(op["factor"]) for op in video_ops if op.get("asset") == subject and op.get("type") == "video.speed"), 1.0)
    concat = next((op for op in video_ops if op.get("type") == "video.concat" and op.get("output") == subject), None)
    cuts: List[float] = []
    for src in sources:
        keep = kept_ranges_of(video_ops, src, durations.get(src, 0.0))
        offset = 0.0
        if concat is not None:
            seg = next((s_ for s_ in concat.get("segments") or [] if s_.get("input") == src), None)
            offset = round(float(seg["timeline_range"][0]), 3) if seg else 0.0
            if offset > 0:
                cuts.append(round(offset / speed, 3))   # the join of two inputs
        acc = 0.0
        for s_, e_ in keep[:-1]:
            acc += float(e_) - float(s_)
            cuts.append(round((acc + offset) / speed, 3))   # the join of two kept ranges
    words = delivered_words(video_ops, subject, sources, durations, analysis)
    emphasis = sorted({round(float(w["start"]), 3) for w in words if _DIGIT.search(str(w.get("text") or ""))})
    cuts = sorted({c for c in cuts if c > 0})
    notes: List[str] = []
    if not words:
        notes.append("no transcript with word times: no emphasis point is known")
    return {"cuts": cuts, "emphasis": emphasis, "notes": notes}


def chunks_of(cuts: List[float], emphasis: List[float]) -> List[Dict[str, List[float]]]:
    """The events in time order, seven to a chunk (MIX_AT's limit); a cut and an emphasis at one time are two events."""
    ev = sorted([(t, "cuts") for t in cuts] + [(t, "emphasis") for t in emphasis])
    out: List[Dict[str, List[float]]] = []
    for i in range(0, len(ev), PER_CALL):
        chunk: Dict[str, List[float]] = {"cuts": [], "emphasis": []}
        for t, kind in ev[i:i + PER_CALL]:
            chunk[kind].append(t)
        out.append(chunk)
    return out


def ir_sfx(subject: str, current: str, library: str, chunks: List[Dict[str, List[float]]], decision_ids: List[str]) -> Dict[str, Any]:
    return {"type": SUBJECT, "asset": subject, "input": current, "output": f"{subject}_sfx", "library": library, "chunks": chunks,
            "events": sum(len(c["cuts"]) + len(c["emphasis"]) for c in chunks), "decision_ids": list(decision_ids)}


def sfx_problems(op: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    extra = sorted(k for k in op if k not in IR_KEYS)
    if extra:
        errs.append(f"{SUBJECT}: parameters {extra} are not in the operation's vocabulary")
    if not op.get("library") or not op.get("input") or op.get("output") != f"{op.get('asset')}_sfx":
        errs.append(f"{SUBJECT}: needs library, input and output {op.get('asset')}_sfx")
    chunks = op.get("chunks")
    if not isinstance(chunks, list) or not 1 <= len(chunks) <= MAX_CHUNKS:
        errs.append(f"{SUBJECT}: needs 1..{MAX_CHUNKS} chunks of events")
        return errs
    for n, c in enumerate(chunks):
        times = [t for k in ("cuts", "emphasis") for t in (c.get(k) if isinstance(c, dict) else None) or []]
        if not isinstance(c, dict) or not 1 <= len(times) <= PER_CALL or any(isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0 for t in times):
            errs.append(f"{SUBJECT}: chunk {n} needs 1..{PER_CALL} event times (cuts / emphasis), each a time of 0 s or more")
    return errs


def decide_sfx(eng: Any, m: Dict[str, Requirement], subjects: List[Tuple[str, List[str]]], analysis: Any, approval_for: Callable,
               probe_ids_of: Callable[[List[str]], List[str]], cap_block: Callable[[str, str], Any]) -> None:
    """The TRANSFORM `video.sfx` of each video subject when the pass asks for sound effects and names the library (the plan then reads the events from its own
    cuts and the transcript). A subject with no picture or no sound is BLOCKed by name (there is nothing to put an effect under)."""
    from . import youtube_pass as ytp
    if not ytp.is_on(m) or not ytp.sfx_asked(m):
        return
    lib_req = m.get(LIBRARY_KEY)
    if lib_req is None or lib_req.provenance == "DEFAULT":
        return
    library = library_of({LIBRARY_KEY: lib_req.value})
    reqs = [r for r in (m.get(ytp.KEY), m.get(ytp.SFX_KEY), lib_req) if r is not None]
    for subject, sources in subjects:
        src = [a for a in analysis.assets if a.id in sources]
        ev = [r.id for r in reqs] + probe_ids_of(sources)
        if not src or not all((a.technical or {}).get("video") and (a.technical or {}).get("audio") for a in src):
            eng.decide(subject=SUBJECT, type="BLOCK", decision=f"BLOCK: {SUBJECT} on {subject} (no picture with sound)",
                       reason=f"{subject} has no video stream with an audio stream: the sound effects are mixed into the picture's own sound",
                       confidence=1.0, evidence=ev, risk="MEDIUM", approval="BLOCK", provenance="USER", params={"asset_id": subject}, requirements=reqs)
            continue
        eng.decide(subject=SUBJECT, type="TRANSFORM",
                   decision=f"{SUBJECT} on {subject}: sound effects from the library {os.path.basename(library.rstrip(os.sep))} at the plan's cuts and at the numbers of the transcript",
                   reason=f"the YouTube pass asked for sound effects ({lib_req.source}); sound-design-skill sfx-cues makes the cue sheet from the user's own effects at the times "
                          "this plan knows (the joins of its kept ranges; the start of each word that holds a digit, from the transcript's word times), audio-production "
                          "MIX_AT places them (seven to a call), audio_mux puts the mixed sound under the picture. The library's licences are as the user declared them "
                          "(recorded, not cleared); listen before publishing",
                   confidence=1.0, evidence=ev, risk="MEDIUM", approval=approval_for(SUBJECT, floor="CONFIRM"), provenance="USER",
                   params={"asset_id": subject, "library": library}, requirements=reqs, serves_intent=None)
    from .takes import AUDIO_MUX_SKILL
    for sk in (EXTRACT_SKILL, CUES_SKILL, MIX_SKILL, AUDIO_MUX_SKILL):
        cap_block(sk, f"capability.{sk}")
