"""Punch-in on the speaker at a share of the cuts, the YouTube pass's part (ADR-179, ADR-180; roadmap step 27).

    `--set edit.youtube_pass=true` (the pass; punch-in is asked unless `edit.youtube_pass.punch_in=false`)
    → analysis kind `face_tracks` (detection-skill faces + tracks, a measurement, sampled every SAMPLE_EVERY seconds; boxes, never identities)
    → TRANSFORM `video.punch_in` (approval floor CONFIRM, params `pass: true`) → IR `video.punch_in {ranges: [{start, end, subject}], scale}`
    → one video-editing `punch_in` step per range, chained on the picture (the compiler expands the IR operation the same way)

Where the ranges come from (never guessed):

- **Cuts**: the joins of the plan's kept ranges on the picture the trims produce (a single input; the same joins `agent/sfx.py` puts a whoosh on). The picture is
  the cuts' segments, and the pass zooms every `every`-th of them (default 2: the second, the fourth, ... segment; the first stays wide). No cut, no zoom: with one
  segment there is nothing to alternate with.
- **Box**: the measured face boxes inside the segment (their source times through the kept ranges), their union. If two faces are on screen at one sample time, the
  segment is skipped and said so: which one speaks is not measured here (detection-skill `speakers` needs two or more cameras and refuses one, measured: INVALID_ARGUMENT
  "give two or more cameras"). A segment with no face sample, or shorter than MIN_RANGE, is skipped with its reason as well.
- **Scale**: `edit.youtube_pass.punch_in.scale` (default 1.25, above 1 and at most 4); video-editing-skill PUNCH_IN centres the window on the box and keeps it inside the
  frame; the frame size and the duration are unchanged (a hard cut in and out).

Everything here is vocabulary and arithmetic on measured boxes and the plan's own ranges; it measures nothing and decides no media."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from ..models import Requirement

KEY = "edit.youtube_pass.punch_in"            # false switches the part off; true (the default with the pass) asks for it
SCALE_KEY = KEY + ".scale"
EVERY_KEY = KEY + ".every"
REQUIREMENT_KEYS = (KEY, SCALE_KEY, EVERY_KEY)
SUBJECT = "video.punch_in"
SAMPLE_EVERY = 1.0                            # seconds between sampled frames (detection-skill's own default: it finds a speaker, it does not hide one)
SCALE_DEFAULT = 1.25
SCALE_RANGE = (1.0, 4.0)                      # PUNCH_IN's scale: above 1, at most 4
EVERY_DEFAULT = 2
EVERY_RANGE = (2, 8)
MIN_RANGE = 1.0                               # a zoom shorter than this is a flicker, not an edit
MAX_RANGES = 60                               # one video-editing call per range
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")


class PunchInError(ValueError):
    """A refinement without its pass, or a value out of range: refused, never corrected."""


def switched_off(m: Dict[str, Requirement]) -> bool:
    r = m.get(KEY)
    return r is not None and r.provenance != "DEFAULT" and r.value in _OFF


def check(m: Dict[str, Requirement]) -> None:
    """The values are in range (the pass itself is checked by youtube_pass.check)."""
    r = m.get(KEY)
    if r is not None and r.provenance != "DEFAULT" and r.value not in _ON + _OFF:
        raise PunchInError(f"{KEY} must be true or false, got {r.value!r}")
    if switched_off(m) and any(k in m and m[k].provenance != "DEFAULT" for k in (SCALE_KEY, EVERY_KEY)):
        raise PunchInError(f"{SCALE_KEY} / {EVERY_KEY} refine the punch-in, which {KEY}=false switches off: refusing an ambiguous request")
    scale_of(m)
    every_of(m)


def scale_of(m: Dict[str, Requirement]) -> float:
    r = m.get(SCALE_KEY)
    if r is None or r.provenance == "DEFAULT":
        return SCALE_DEFAULT
    v = r.value
    try:
        f = float(v.strip()) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        raise PunchInError(f"{SCALE_KEY} must be a number above 1 and at most 4, got {v!r}") from None
    if isinstance(v, bool) or not math.isfinite(f) or not SCALE_RANGE[0] < f <= SCALE_RANGE[1]:
        raise PunchInError(f"{SCALE_KEY} must be above 1 and at most 4 (1 is no zoom), got {v!r}")
    return round(f, 3)


def every_of(m: Dict[str, Requirement]) -> int:
    r = m.get(EVERY_KEY)
    if r is None or r.provenance == "DEFAULT":
        return EVERY_DEFAULT
    v = r.value
    try:
        n = int(v.strip()) if isinstance(v, str) else v
    except ValueError:
        n = None
    if isinstance(n, bool) or not isinstance(n, int) or not EVERY_RANGE[0] <= n <= EVERY_RANGE[1]:
        raise PunchInError(f"{EVERY_KEY} must be a whole number from {EVERY_RANGE[0]} to {EVERY_RANGE[1]} (every n-th segment between the cuts is zoomed), got {v!r}")
    return n


def wants(values: Dict[str, Any], raw: str = "") -> bool:
    """Whether the pass (from the user's own keys and words) asks for a punch-in on the speaker: the pass is on, the part is not switched off and the user did not
    ask for one zoom of their own (`edit.punch_in`). The service asks for the face measurement on this."""
    from . import youtube_pass as ytp
    on = values.get(ytp.KEY) in ytp._ON or (ytp.KEY not in values and bool(raw) and bool(ytp.PHRASE.search(raw)))
    return bool(on and values.get(KEY) not in _OFF and "edit.punch_in" not in values)


# ---- the plan's own cuts and the measured boxes -------------------------------------------------------------------------------------------------------------

def picture_segments(video_ops: List[Dict[str, Any]], asset: str, duration: float) -> Tuple[List[Tuple[float, float]], List[List[float]]]:
    """(segments, kept): the kept ranges' lengths laid end to end on the picture the trims produce, as [start, end] on that picture, and the kept ranges on the source."""
    from .subtitles import kept_ranges_of
    kept = kept_ranges_of(video_ops, asset, duration)
    out: List[Tuple[float, float]] = []
    acc = 0.0
    for s_, e_ in kept:
        out.append((round(acc, 3), round(acc + float(e_) - float(s_), 3)))
        acc += float(e_) - float(s_)
    return out, kept


def source_pieces(start: float, end: float, kept: List[List[float]]) -> List[Tuple[float, float]]:
    """A span on the trimmed picture → the pieces of the source it plays (one per kept range it touches)."""
    pieces: List[Tuple[float, float]] = []
    acc = 0.0
    for s_, e_ in kept:
        ln = float(e_) - float(s_)
        a, b = max(start, acc), min(end, acc + ln)
        if b > a:
            pieces.append((float(s_) + (a - acc), float(s_) + (b - acc)))
        acc += ln
    return pieces


def _box_union(boxes: List[List[float]], frame: Tuple[int, int]) -> Optional[Dict[str, int]]:
    if not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    x, y = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    w, h = min(frame[0], int(math.ceil(x1))) - x, min(frame[1], int(math.ceil(y1))) - y
    return {"x": x, "y": y, "width": w, "height": h} if w >= 2 and h >= 2 else None


def speaker_box(tracks: List[Dict[str, Any]], pieces: List[Tuple[float, float]], frame: Tuple[int, int]) -> Tuple[Optional[Dict[str, int]], Optional[str]]:
    """(box, why not): the union of the face boxes sampled inside the pieces, when no sample time shows two faces; a face box is never an identity."""
    at: Dict[float, List[List[float]]] = {}
    for tr in tracks or []:
        for b in tr.get("boxes") or []:
            t = float(b["t"])
            if any(p0 - 1e-6 <= t <= p1 + 1e-6 for p0, p1 in pieces):
                at.setdefault(round(t, 3), []).append([float(v) for v in b["box"]])
    if not at:
        return None, "no face was sampled inside it"
    if any(len(v) > 1 for v in at.values()):
        return None, "two faces are on screen at one sample and which one speaks is not measured (detection-skill speakers needs two or more cameras)"
    box = _box_union([v[0] for v in at.values()], frame)
    return (box, None) if box else (None, "the face box is smaller than two pixels")


def plan_ranges(video_ops: List[Dict[str, Any]], asset: Any, sources: List[str], durations: Dict[str, float], observation: Optional[Any], scale: float, every: int) -> Dict[str, Any]:
    """{ranges: [{start, end, subject}], skipped: [{start, end, why}], segments, notes}: the zoom ranges on the trimmed picture of `asset` (a single input)."""
    out: Dict[str, Any] = {"ranges": [], "skipped": [], "segments": 0, "notes": [], "scale": scale, "every": every}
    if len(sources) != 1 or asset is None:
        out["notes"].append("a programme of several inputs: the boxes are measured on each input, not on the joined picture; no zoom is planned")
        return out
    video = ((asset.technical or {}).get("video") or {})
    if (video.get("rotation") or 0) not in (0, None):
        out["notes"].append(f"{asset.id} is rotated {video.get('rotation')} degrees: the boxes are in display pixels; rotate the source first")
        return out
    segs, kept = picture_segments(video_ops, sources[0], durations.get(sources[0], 0.0))
    out["segments"] = len(segs)
    if len(segs) < 2:
        out["notes"].append("the plan has no cut point (one kept range): nothing to alternate the zoom with (a pause inside the speech becomes a cut point when the transcript is measured and the pause is confirmed removable)")
        return out
    if observation is None:
        out["notes"].append("the face measurement did not run or is not on this input")
        return out
    data = observation.data or {}
    fs = data.get("frame_size") or {}
    frame = (int(video.get("width") or 0), int(video.get("height") or 0))
    if (fs.get("width"), fs.get("height")) != frame or not all(frame):
        out["notes"].append(f"the measured frame {fs.get('width')}x{fs.get('height')} is not the probed {frame[0]}x{frame[1]}: not rescaled by guessing")
        return out
    for i, (s_, e_) in enumerate(segs):
        if i % every != every - 1:
            continue
        if e_ - s_ < MIN_RANGE:
            out["skipped"].append({"start": s_, "end": e_, "why": f"shorter than {MIN_RANGE:g} s"})
            continue
        box, why = speaker_box(data.get("tracks") or [], source_pieces(s_, e_, kept), frame)
        if box is None:
            out["skipped"].append({"start": s_, "end": e_, "why": why})
            continue
        out["ranges"].append({"start": s_, "end": e_, "subject": box})
    if len(out["ranges"]) > MAX_RANGES:
        out["notes"].append(f"{len(out['ranges'])} ranges: more than {MAX_RANGES} (one call each); ask for a larger edit.youtube_pass.punch_in.every")
        out["ranges"] = []
    return out


def ir_problems(op: Dict[str, Any]) -> List[str]:
    """The multi-range form of `video.punch_in` (ADR-179): `ranges` instead of `start` / `end` / `subject`, one shared `scale`."""
    errs: List[str] = []
    for k in ("start", "end", "subject"):
        if k in op:
            errs.append(f"video.punch_in with ranges carries each range's {k}, not one for the operation")
    rs = op.get("ranges")
    if not isinstance(rs, list) or not 1 <= len(rs) <= MAX_RANGES:
        return errs + [f"video.punch_in ranges must be a list of 1..{MAX_RANGES} ranges"]
    sc_ = op.get("scale")
    if not isinstance(sc_, (int, float)) or isinstance(sc_, bool) or not SCALE_RANGE[0] < float(sc_) <= SCALE_RANGE[1]:
        errs.append(f"video.punch_in scale {sc_!r} must be above 1 and at most 4")
    end_ = float(op["temporal_scope"]["end"]) if op.get("temporal_scope") else None
    last = 0.0
    for n, r in enumerate(rs):
        if not isinstance(r, dict) or set(r) != {"start", "end", "subject"}:
            errs.append(f"video.punch_in range {n} must be {{start, end, subject}}")
            continue
        st_, en_, box = r["start"], r["end"], r["subject"]
        if not isinstance(st_, (int, float)) or not isinstance(en_, (int, float)) or isinstance(st_, bool) or isinstance(en_, bool) or not 0 <= float(st_) < float(en_):
            errs.append(f"video.punch_in range {n} {st_!r}-{en_!r} must be a forward range")
            continue
        if float(st_) < last - 0.001:
            errs.append(f"video.punch_in range {n} starts at {float(st_):g}s, before the end of the range before it ({last:g}s): the ranges are in time order and do not overlap")
        last = float(en_)
        if end_ is not None and float(en_) > end_ + 0.001:
            errs.append(f"video.punch_in range {n} ends at {float(en_):g}s, after the end of the picture it zooms ({end_:g}s): never clamped")
        if not isinstance(box, dict) or set(box) != {"x", "y", "width", "height"} or not all(isinstance(box[k], int) and not isinstance(box[k], bool) for k in box):
            errs.append(f"video.punch_in range {n} subject must be {{x, y, width, height}} in whole pixels")
    return errs


def decide_punch_in(eng: Any, m: Dict[str, Requirement], subjects: List[Tuple[str, List[str]]], analysis: Any, approval_for: Any, probe_ids_of: Any, cap_block: Any,
                    edits: Dict[str, Any], face_missing: Optional[str]) -> None:
    """The TRANSFORM `video.punch_in` of each video subject when the pass asks for it and the face tools can run here (the user's own `edit.punch_in` decides its own).
    A measurement that failed is not a BLOCK of the pass: the zoom is one part among five, and the plan says it was not made."""
    from . import youtube_pass as ytp
    from .faces import KIND as FACE_KIND
    if not ytp.is_on(m) or switched_off(m) or SUBJECT in edits:
        return
    from .editing import OPERATIONS
    scale, every = scale_of(m), every_of(m)
    reqs = [m[k] for k in (ytp.KEY,) + REQUIREMENT_KEYS if k in m and m[k].provenance != "DEFAULT"]
    if face_missing:   # the pass's decision says why the part is not planned; nothing is blocked for it
        return
    decided = False
    for subject, sources in subjects:
        src = [a for a in analysis.assets if a.id in sources]
        if not src or not all((a.technical or {}).get("video") for a in src):
            continue
        decided = True
        o = next((x for x in analysis.observations if x.kind == FACE_KIND and x.asset_id == src[0].id), None)
        ev = [r.id for r in reqs] + ([o.id] if o is not None else []) + probe_ids_of(sources)
        eng.decide(subject=SUBJECT, type="TRANSFORM",
                   decision=f"{SUBJECT} on {subject}: x{scale:g} on the speaker's face box at every {every}-th segment between the plan's cuts",
                   reason="the YouTube pass asked for a punch-in on the speaker (" + (m[ytp.KEY].source if ytp.KEY in m else "edit.youtube_pass") + "); the zoom ranges are the plan's own "
                          "segments between its cuts (every other one) and the box is the face measured there by detection-skill (boxes, never identities; two faces on screen "
                          "make a segment skipped, since which one speaks is not measured); video-editing-skill PUNCH_IN, a hard cut in and out, the frame and the duration unchanged",
                   confidence=1.0, evidence=ev, risk=OPERATIONS[SUBJECT]["risk"], approval=approval_for(SUBJECT, floor="CONFIRM"), provenance="USER",
                   params={"asset_id": subject, "pass": True, "scale": scale, "every": every}, requirements=reqs, serves_intent=None)
    if not decided:   # nothing with a picture: the pass's decision says the part has nothing to zoom
        yd = next((x for x in eng.decisions if x.subject == "edit.youtube_pass"), None)
        if yd is not None:
            ytp.refine_punch_in(yd, {"ranges": [], "skipped": [], "notes": ["no input has a picture"], "segments": 0, "scale": scale, "every": every})
        return
    cap_block(OPERATIONS[SUBJECT]["skill"], f"capability.{OPERATIONS[SUBJECT]['skill']}")

