"""Edit view for the agent (ADR-143, roadmap step 14): one compact view of the job for the brain to read, in place of the raw transcript.

    analysis (transcript with word timings, the shot table or the engine's scenes, speech regions, speaker turns) → `edit_view@1`
      → a JSON document of at most `max_bytes` (default 12 KiB) with provenance (the observations it was built from, the rule, a hash)
      → the AI provider's request (`context.edit_view`; the observations it replaces keep their ids and kind but carry no data)
      → `video-agent view` writes it as an Artifact beside the contact sheets ffmpeg-skill `look` made for it

Vocabulary, rules and arithmetic over recorded observations only: no execution, no AI call, no media read. The same analysis and the same
parameters give the same bytes (the view is derived again on a revision, never stored as a second truth).

- **Requirements** (`--set`, explicit only): `edit_view=true`; `edit_view.max_bytes` (2048..65536, default 12288); `edit_view.pause` (seconds,
  0.1..30, default 1.0: the longest silence two segments of one speaker are merged across); `edit_view.images` (0..48, default 12: the most
  contact sheets planned, 0 = none). A refinement without the switch is refused.
- **Transcript** (`packed transcript`): the transcript's segments in order, each a row `[first_word, last_word, start, text]` (the word
  numbering of ADR-109 where the transcript has word timings, else both numbers are the segment's own ordinal and `index` says "segments"; a
  segment with no word timings has null numbers: it cannot be named). Rows are merged into groups of one speaker (`speaker_id`, or none)
  with no silence longer than `pause` between them; a group is `{t: [start, end], s: speaker, w: [first, last], f: fillers, r: rows}`. Times are
  kept (the group's span and every row's start, 0.1 s). Fillers (um, uh, えー, あのー, ... : disfluencies that are not words) are marked in the
  text as `{um}`; a `{` or `}` the recogniser wrote is removed first.
- **Fitting** (`fit`): while the document is larger than `max_bytes`, rows are omitted in a fixed order until it fits (found by bisection, so the
  result is the largest prefix of that order that fits). The order is: ordinary rows first, longest text first; then the first and last row of
  each group; last the rows the brain most needs whole: a row that repeats another (same text, or at least 0.85 alike, within 8 rows), and a row
  with a figure or a filler (a repeat or a slip is what a cut is named from). An omitted run is one row `[first, last, start, null]`: the brain
  sees that words are there, how many and when, and cannot name a cut inside them. If groups alone do not fit, `pause` is doubled (the
  value used is recorded as `pause_used`) until they do. If nothing fits, the view is refused (EditViewError), never cut off silently.
- **Shots, speech, speakers**: the shot table's shots (detection-skill `shots@1`, or the engine's scenes when that is what was measured) as
  `[start, end]`; speech regions (media-analysis-skill) as `[start, end]`; speaker turns as a count and the speakers. Each is given in full when it
  takes at most a fifth of the budget (a tenth for regions), else as its summary: per-minute counts and the longest shots / the longest
  pauses between regions. Absent measurements are absent: the view says what it was built from (`provenance.observations`), it never invents.
- **Images** (`images`): the files planned for the picture, at most `edit_view.images` (default 12): one overview contact sheet of the programme,
  then one frame at the middle of shots spread over the shot list (evenly spaced frames when no shots were measured). Planning is part of the
  view (`file` null); `Service.edit_view` makes them with ffmpeg-skill `look` and records each file with its sha256. The text view is complete without
  them. (`look` makes one sheet of the whole file or single frames at the times it is given, so a sheet "per shot" is a frame per shot here.)
- **Provenance**: `id` = `view_` + the first 12 hex of the sha256 of the document without `id` and `bytes`; `bytes` = its size; `provenance`
  names the analysis, the observations (id, kind, fingerprint), the rule and the generator. A view whose recorded observations are not in
  the IR, or whose text no longer matches its hash, is refused by `validate_plan`.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..models import Requirement
from .editing import EditRequirementError, _bool, _number
from .word_cut import WordRangeError, number_words

SCHEMA = "video-agent/edit-view@1"
RULE_VERSION = "edit_view@1"
KEY = "edit_view"
MAX_BYTES_KEY = "edit_view.max_bytes"
PAUSE_KEY = "edit_view.pause"
IMAGES_KEY = "edit_view.images"
REQUIREMENT_KEYS = (KEY, MAX_BYTES_KEY, PAUSE_KEY, IMAGES_KEY)
MAX_BYTES_DEFAULT, MAX_BYTES_RANGE = 12288, (2048, 65536)
PAUSE_DEFAULT, PAUSE_RANGE = 1.0, (0.1, 30.0)
IMAGES_DEFAULT, IMAGES_RANGE = 12, (0, 48)
FRAME_WIDTH = 640                 # px of one shot frame (ffmpeg-skill look --width; the overview sheet keeps look's own 1280)
SHOTS_SHARE, REGIONS_SHARE, IMAGES_SHARE = 0.2, 0.1, 0.1
FRAMING_SHARE = 0.3             # the groups' own bytes (a row's worth of nothing but times and numbers) may take this much before `pause` is doubled
REPEAT_WINDOW, REPEAT_SIMILARITY, REPEAT_MIN_CHARS = 8, 0.85, 8
VIEW_KINDS = ("transcript", "shot_table", "scene_detection", "speech_regions", "speaker_turns")   # observation kinds whose data the view carries
FILLERS = frozenset({"um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "hm", "mm", "mhm", "えー", "えーと", "えーっと", "ええと", "えっと", "あのー", "あのう", "うーん", "んー", "あー", "えーと、"})
FILLER_LANGS_NOSPACE = ("ja", "zh", "ko", "th")


class EditViewError(ValueError):
    """A view that cannot be made within its limits: refused, never cut off silently."""


# ---- requirements ------------------------------------------------------------------------------------------------------
def _given(m: Dict[str, Requirement], key: str) -> Optional[Requirement]:
    r = m.get(key)
    return r if r is not None and r.provenance != "DEFAULT" else None


def parse_view_requirements(m: Dict[str, Requirement]) -> Optional[Dict[str, Any]]:
    """→ {"max_bytes", "pause", "images", "requirements"} when `edit_view` is on, else None. A refinement without the switch, or a value out of
    its range, is refused (EditRequirementError)."""
    main = _given(m, KEY)
    refine = {k: _given(m, k) for k in REQUIREMENT_KEYS[1:] if _given(m, k) is not None}
    if main is None or not _bool(main.value, KEY):
        if refine:
            raise EditRequirementError(f"{next(iter(refine))} is set but {KEY} is not: refusing an ambiguous request")
        return None
    out: Dict[str, Any] = {"max_bytes": MAX_BYTES_DEFAULT, "pause": PAUSE_DEFAULT, "images": IMAGES_DEFAULT, "requirements": [main] + list(refine.values())}
    if MAX_BYTES_KEY in refine:
        v = _number(refine[MAX_BYTES_KEY].value, MAX_BYTES_KEY, *MAX_BYTES_RANGE)
        if int(v) != v:
            raise EditRequirementError(f"{MAX_BYTES_KEY} must be a whole number of bytes, got {refine[MAX_BYTES_KEY].value!r}")
        out["max_bytes"] = int(v)
    if PAUSE_KEY in refine:
        out["pause"] = float(_number(refine[PAUSE_KEY].value, PAUSE_KEY, *PAUSE_RANGE))
    if IMAGES_KEY in refine:
        v = _number(refine[IMAGES_KEY].value, IMAGES_KEY, *IMAGES_RANGE)
        if int(v) != v:
            raise EditRequirementError(f"{IMAGES_KEY} must be a whole number, got {refine[IMAGES_KEY].value!r}")
        out["images"] = int(v)
    return out


def requested(user_requirements: Dict[str, Any]) -> bool:
    v = (user_requirements or {}).get(KEY)
    return v is not None and v is not False and not (isinstance(v, str) and v.strip().lower() in ("false", "no", "off", "0"))


def check_keys(user_requirements: Dict[str, Any]) -> None:
    """The `--set` gate: known keys, each value in range (before any analysis runs). A refinement alone is fine here (a revision gives only what changed);
    the effective set is checked again when the plan is made, where a refinement without the switch is refused."""
    given = {k: v for k, v in (user_requirements or {}).items() if k == KEY or k.startswith(KEY + ".")}
    if not given:
        return
    unknown = sorted(k for k in given if k not in REQUIREMENT_KEYS)
    if unknown:
        raise ValueError(f"unknown requirement key(s): {', '.join(unknown)}; {KEY}.* keys are {', '.join(REQUIREMENT_KEYS[1:])}")
    parse_view_requirements({KEY: Requirement(key=KEY, value=True, provenance="USER", source="cli"), **{k: Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in given.items() if k != KEY}} if KEY not in given else {k: Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in given.items()})


# ---- text --------------------------------------------------------------------------------------------------------------
def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v not in (float("inf"), float("-inf")) else None


def _norm(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(c for c in s if unicodedata.category(c)[0] not in ("P", "Z", "C"))


def _is_filler(tok: str) -> bool:
    return unicodedata.normalize("NFKC", tok).strip().casefold().strip(".,;:!?、。…") in FILLERS


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("{", "").replace("}", "")).strip()


def marked_text(seg: Dict[str, Any], nospace: bool) -> Tuple[str, int]:
    """The segment's text with its filler words marked `{um}`, and how many were marked. Marking needs the segment's words (a recogniser's own
    word units); without them the text is only cleaned."""
    words = seg.get("words")
    if not isinstance(words, list) or not words:
        return _clean(seg.get("text")), 0
    toks, n = [], 0
    for w in words:
        t = _clean((w or {}).get("text") if isinstance(w, dict) else "")
        if not t:
            continue
        if _is_filler(t):
            toks.append("{" + t + "}")
            n += 1
        else:
            toks.append(t)
    text = ("" if nospace else " ").join(toks)
    return (text, n) if n else (_clean(seg.get("text")), 0)


def _t(v: float) -> float:
    return round(float(v), 1)


# ---- the transcript ----------------------------------------------------------------------------------------------------
def _segment_rows(obs: Any) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
    """The transcript's segments as numbered rows (first, last, start, end, speaker, text, fillers, text_len) → (rows, index mode, language)."""
    data = obs.data or {}
    segs = [s for s in data.get("segments") or [] if isinstance(s, dict)]
    lang = data.get("language") if isinstance(data.get("language"), str) else None
    nospace = bool(lang and lang.split("-")[0].lower() in FILLER_LANGS_NOSPACE)
    try:
        words, _ = number_words(segs)
        mode = "words"
    except WordRangeError:
        words, mode = [], "segments"
    rows: List[Dict[str, Any]] = []
    n = 0
    ordinal = 0
    for seg in segs:
        start, end = _num(seg.get("start")), _num(seg.get("end"))
        text = str(seg.get("text") or "").strip()
        has_words = isinstance(seg.get("words"), list)
        k = len(seg["words"]) if has_words else 0
        if start is None or end is None or not text:
            n += k
            continue
        marked, fillers = marked_text(seg, nospace)
        if mode == "words":
            first, last = (n, n + k - 1) if k else (None, None)
        else:
            first = last = ordinal
        n += k
        ordinal += 1
        rows.append({"first": first, "last": last, "start": start, "end": end, "spk": seg.get("speaker_id") if isinstance(seg.get("speaker_id"), str) else None,
                     "text": marked, "fillers": fillers, "norm": _norm(text)})
    return rows, mode, lang


def _repeat_flags(rows: Sequence[Dict[str, Any]]) -> List[bool]:
    """Whether each row repeats a row within REPEAT_WINDOW before or after it (same text, or alike by difflib)."""
    flags = [False] * len(rows)
    for i, r in enumerate(rows):
        if len(r["norm"]) < REPEAT_MIN_CHARS:
            continue
        for j in range(max(0, i - REPEAT_WINDOW), i):
            o = rows[j]
            if len(o["norm"]) < REPEAT_MIN_CHARS:
                continue
            if o["norm"] == r["norm"] or difflib.SequenceMatcher(None, o["norm"], r["norm"], autojunk=False).ratio() >= REPEAT_SIMILARITY:
                flags[i] = flags[j] = True
    return flags


_NUMBER_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million half".split())
_UNITS = frozenset("mg mcg g kg ml l iu units unit mmol percent percentage milligrams milligram grams gram tablets tablet capsules capsule doses dose times hours minutes seconds dollars euros yen".split())


def _has_figure(text: str) -> bool:
    """A figure the brain must read whole: a digit, or a number word right before a unit (\"five mg\")."""
    t = unicodedata.normalize("NFKC", text)
    if any(unicodedata.category(c) == "Nd" for c in t):
        return True
    toks = [x.strip(".,;:!?()\"'").casefold() for x in t.split()]
    return any(a in _NUMBER_WORDS and b in _UNITS for a, b in zip(toks, toks[1:]))


def _groups(rows: Sequence[Dict[str, Any]], pause: float) -> List[List[int]]:
    """Row indices merged into groups: the same speaker and no silence longer than `pause` between one row's end and the next row's start."""
    groups: List[List[int]] = []
    for i, r in enumerate(rows):
        if groups:
            p = rows[groups[-1][-1]]
            if p["spk"] == r["spk"] and r["start"] - p["end"] <= pause + 1e-9:
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


def _transcript_doc(rows: Sequence[Dict[str, Any]], groups: Sequence[Sequence[int]], omit: set) -> Dict[str, Any]:
    out_groups: List[Dict[str, Any]] = []
    for g in groups:
        rs: List[List[Any]] = []
        i = 0
        while i < len(g):
            r = rows[g[i]]
            if g[i] in omit:
                j = i
                while j + 1 < len(g) and g[j + 1] in omit:
                    j += 1
                last_row = rows[g[j]]
                firsts = [rows[x]["first"] for x in g[i:j + 1] if rows[x]["first"] is not None]
                lasts = [rows[x]["last"] for x in g[i:j + 1] if rows[x]["last"] is not None]
                rs.append([min(firsts) if firsts else None, max(lasts) if lasts else None, _t(r["start"]), None])
                i = j + 1
                continue
            rs.append([r["first"], r["last"], _t(r["start"]), r["text"]])
            i += 1
        firsts = [rows[x]["first"] for x in g if rows[x]["first"] is not None]
        lasts = [rows[x]["last"] for x in g if rows[x]["last"] is not None]
        out_groups.append({"t": [_t(rows[g[0]]["start"]), _t(rows[g[-1]]["end"])], "s": rows[g[0]]["spk"], "w": [min(firsts), max(lasts)] if firsts else None,
                           "f": sum(rows[x]["fillers"] for x in g), "r": rs})
    return {"groups": out_groups}


def _size(doc: Any) -> int:
    return len(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# ---- shots, regions, speakers, images ----------------------------------------------------------------------------------
def _spans(items: Any, a: str = "start", b: str = "end") -> List[List[float]]:
    out = []
    for x in items or []:
        if isinstance(x, dict) and _num(x.get(a)) is not None and _num(x.get(b)) is not None and float(x[b]) >= float(x[a]):
            out.append([float(x[a]), float(x[b])])
    return sorted(out)


def _per_minute(spans: Sequence[Sequence[float]], duration: float) -> List[int]:
    n = max(1, int(duration // 60) + (1 if duration % 60 else 0))
    counts = [0] * n
    for s, _ in spans:
        counts[min(n - 1, int(s // 60))] += 1
    return counts


def shots_doc(obs: Any, duration: float, budget: int) -> Optional[Dict[str, Any]]:
    """The shot table's (or the engine's scenes') shots as [start, end]: all of them when they fit `budget` bytes, else per-minute counts and the longest shots."""
    if obs is None:
        return None
    d = obs.data or {}
    spans = _spans(d.get("shots") if obs.kind == "shot_table" else d.get("scenes"))
    if not spans:
        return None
    full = {"id": obs.id, "kind": obs.kind, "n": len(spans), "list": [[_t(a), _t(b)] for a, b in spans]}
    if _size(full) <= budget:
        return full
    longest = sorted(range(len(spans)), key=lambda i: (-(spans[i][1] - spans[i][0]), i))[:8]
    return {"id": obs.id, "kind": obs.kind, "n": len(spans), "per_minute": _per_minute(spans, duration),
            "longest": [[i, _t(spans[i][0]), _t(spans[i][1])] for i in sorted(longest)]}


def regions_doc(obs: Any, budget: int) -> Optional[Dict[str, Any]]:
    """Speech regions as [start, end]: all when they fit, else the speech seconds and the longest pauses between regions."""
    if obs is None:
        return None
    spans = _spans((obs.data or {}).get("regions"))
    if not spans:
        return None
    full = {"id": obs.id, "n": len(spans), "list": [[_t(a), _t(b)] for a, b in spans]}
    if _size(full) <= budget:
        return full
    gaps = sorted(((spans[i + 1][0] - spans[i][1], i) for i in range(len(spans) - 1)), key=lambda x: (-x[0], x[1]))[:8]
    return {"id": obs.id, "n": len(spans), "speech_s": round(sum(b - a for a, b in spans), 1),
            "longest_pauses": [[_t(spans[i][1]), _t(spans[i + 1][0])] for _, i in sorted(gaps, key=lambda x: x[1])]}


def speakers_doc(obs: Any) -> Optional[Dict[str, Any]]:
    if obs is None:
        return None
    d = obs.data or {}
    turns = d.get("turns") if isinstance(d.get("turns"), list) else []
    speakers = d.get("speakers")
    names = sorted({str(t.get("speaker")) for t in turns if isinstance(t, dict) and t.get("speaker") is not None}) if turns else []
    return {"id": obs.id, "turns": len(turns), "speakers": speakers if isinstance(speakers, int) else len(names), **({"names": names[:12]} if names else {})}


def plan_images(spans: Sequence[Sequence[float]], duration: float, limit: int) -> List[Dict[str, Any]]:
    """The files to make with ffmpeg-skill `look`, at most `limit`: one overview contact sheet of the whole programme, then one frame at the middle
    of shots spread evenly over the shot list (or evenly spaced frames when no shots were measured). `file` is null until they are made."""
    if limit <= 0 or duration <= 0:
        return []
    out: List[Dict[str, Any]] = [{"id": "sheet", "kind": "sheet", "tiles": "4x3", "tool": "ffmpeg-skill/look", "file": None}]
    n = limit - 1
    if n <= 0:
        return out
    if spans:
        k = min(n, len(spans))
        idx = sorted({int(i * len(spans) / k) for i in range(k)})
        out += [{"id": f"shot_{i + 1:03d}", "kind": "frame", "shot": i, "at": round((spans[i][0] + spans[i][1]) / 2.0, 2), "width": FRAME_WIDTH, "tool": "ffmpeg-skill/look", "file": None} for i in idx]
    else:
        out += [{"id": f"frame_{i + 1:03d}", "kind": "frame", "shot": None, "at": round(duration * (i + 0.5) / n, 2), "width": FRAME_WIDTH, "tool": "ffmpeg-skill/look", "file": None} for i in range(n)]
    return out


# ---- the view ----------------------------------------------------------------------------------------------------------
def _first(analysis: Any, kind: str, asset_id: str) -> Optional[Any]:
    for o in getattr(analysis, "observations", []) or []:
        if o.kind == kind and o.asset_id == asset_id and getattr(o, "provenance", "OBSERVED") == "OBSERVED":
            return o
    return None


def _transcript_of(analysis: Any, asset_id: str) -> Optional[Any]:
    best = None
    for o in getattr(analysis, "observations", []) or []:
        if o.kind == "transcript" and o.asset_id == asset_id:
            if any(isinstance(s, dict) and isinstance(s.get("words"), list) for s in (o.data or {}).get("segments") or []):
                return o
            best = best or o
    return best


def _elision_order(rows: Sequence[Dict[str, Any]], groups: Sequence[Sequence[int]]) -> List[int]:
    """Row indices in the order they are omitted: ordinary rows (longest text first), then group edges, then repeats / figures / fillers."""
    repeats = _repeat_flags(rows)
    edge = {g[0] for g in groups} | {g[-1] for g in groups}
    tier = []
    for i, r in enumerate(rows):
        t = 2 if (repeats[i] or r["fillers"] or _has_figure(r["text"])) else (1 if i in edge else 0)
        tier.append((t, -len(r["text"]), i))
    return [i for _, _, i in sorted(tier)]


def view_for(analysis: Any, m: Dict[str, Requirement]) -> Optional[Dict[str, Any]]:
    """The view the effective requirements ask for (None when `edit_view` is off): the same analysis and requirements always give the same document."""
    req = parse_view_requirements(m)
    return None if req is None else build_view(analysis, {k: req[k] for k in ("max_bytes", "pause", "images")})


def build_view(analysis: Any, params: Optional[Dict[str, Any]] = None, analysis_id: Optional[str] = None) -> Dict[str, Any]:
    """The edit view of an analysis (see the module doc). `params`: max_bytes, pause, images. Raises EditViewError when nothing fits."""
    p = {"max_bytes": MAX_BYTES_DEFAULT, "pause": PAUSE_DEFAULT, "images": IMAGES_DEFAULT, **(params or {})}
    max_bytes = int(p["max_bytes"])
    assets = [a for a in getattr(analysis, "assets", []) or []]
    used: List[Dict[str, Any]] = []
    per_asset: List[Dict[str, Any]] = []
    transcripts = [(a, _transcript_of(analysis, a.id)) for a in assets]
    with_text = [(a, t) for a, t in transcripts if t is not None]
    if not with_text and not any(_first(analysis, k, a.id) for a in assets for k in ("shot_table", "scene_detection", "speech_regions")):
        raise EditViewError("nothing to build a view from: no transcript, shot table, scenes or speech regions was measured")
    n_assets = max(1, len(assets))
    for a in assets:
        dur = float((a.technical or {}).get("duration") or 0.0)
        shots_obs = _first(analysis, "shot_table", a.id) or _first(analysis, "scene_detection", a.id)
        shots = shots_doc(shots_obs, dur, int(max_bytes * SHOTS_SHARE / n_assets))
        regions = regions_doc(_first(analysis, "speech_regions", a.id), int(max_bytes * REGIONS_SHARE / n_assets))
        spk = speakers_doc(_first(analysis, "speaker_turns", a.id))
        spans = _spans((shots_obs.data or {}).get("shots" if shots_obs.kind == "shot_table" else "scenes")) if shots_obs is not None else []
        imgs = plan_images(spans, dur, int(p["images"]))
        while len(imgs) > 1 and _size(imgs) > max_bytes * IMAGES_SHARE / n_assets:
            imgs = imgs[:-1]   # the planned list is cut from the end: fewer frames, never a different list
        rec: Dict[str, Any] = {"asset": a.id, "name": str(a.path).replace("\\", "/").split("/")[-1], "duration": round(dur, 1)}
        for o in (shots_obs, _first(analysis, "speech_regions", a.id), _first(analysis, "speaker_turns", a.id)):
            if o is not None:
                used.append(o)
        if shots:
            rec["shots"] = shots
        if regions:
            rec["speech"] = regions
        if spk:
            rec["speakers"] = spk
        if imgs:
            rec["images"] = imgs
        per_asset.append(rec)
    tr_state: List[Tuple[Dict[str, Any], Any, List[Dict[str, Any]], str, Optional[str]]] = []
    for rec, (a, t) in zip(per_asset, transcripts):
        if t is None:
            continue
        rows, mode, lang = _segment_rows(t)
        if not rows:
            continue
        used.append(t)
        tr_state.append((rec, t, rows, mode, lang))

    def assemble(pause: float, omit_count: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        info: Dict[str, Any] = {}
        for rec, t, rows, mode, lang in tr_state:
            groups = _groups(rows, pause)
            order = _elision_order(rows, groups)
            k = min(len(order), omit_count) if omit_count >= 0 else 0
            omit = set(order[:k])
            doc = _transcript_doc(rows, groups, omit)
            rec["transcript"] = {"id": t.id, "index": mode, **({"lang": lang} if lang else {}), "segments": len(rows), "omitted": len(omit), "groups": doc["groups"]}
            info[rec["asset"]] = {"order": order, "n": len(rows), "groups": len(groups)}
        return _wrap(per_asset, used, p, pause, analysis_id, analysis), info

    pause = float(p["pause"])
    if tr_state:
        # groups first: when their own framing exceeds a third of the budget the pause is doubled (more merging) until it does not
        base = _wrap(per_asset, used, p, pause, analysis_id, analysis)["bytes"]   # the sections that are not the transcript (and the document's own frame)
        while True:
            doc, info = assemble(pause, len(max((s[2] for s in tr_state), key=len)))   # every row omitted: the groups' framing alone
            if doc["bytes"] - base <= max_bytes * FRAMING_SHARE or pause >= PAUSE_RANGE[1] * 8:
                break
            pause *= 2.0
        total = sum(v["n"] for v in info.values())
        full, _ = assemble(pause, 0)
        if full["bytes"] > max_bytes:
            lo, hi = 0, max(len(s[2]) for s in tr_state)   # bisection on the number of rows omitted (the same count on every asset's own order)
            while lo < hi:
                mid = (lo + hi) // 2
                cand, _ = assemble(pause, mid)
                if cand["bytes"] <= max_bytes:
                    hi = mid
                else:
                    lo = mid + 1
            full, _ = assemble(pause, lo)
        doc = full
    else:
        doc = _wrap(per_asset, used, p, pause, analysis_id, analysis)
    if doc["bytes"] > max_bytes:
        raise EditViewError(f"the view takes {doc['bytes']} bytes with every transcript row omitted, over edit_view.max_bytes {max_bytes}: raise the limit or drop the shots / images")
    return doc


def _wrap(per_asset: List[Dict[str, Any]], used: Sequence[Any], p: Dict[str, Any], pause: float, analysis_id: Optional[str], analysis: Any) -> Dict[str, Any]:
    seen, obs_rows = set(), []
    for o in used:
        if o.id not in seen:
            seen.add(o.id)
            obs_rows.append({"id": o.id, "kind": o.kind, "asset": o.asset_id, **({"fingerprint": o.fingerprint[:16]} if getattr(o, "fingerprint", None) else {})})
    body = {"schema": SCHEMA, "rule": RULE_VERSION, "limits": {"max_bytes": int(p["max_bytes"]), "pause": float(p["pause"]), "pause_used": pause, "images": int(p["images"])},
            "assets": json.loads(json.dumps(per_asset, ensure_ascii=False)),
            "provenance": {"analysis_id": analysis_id or getattr(analysis, "analysis_id", None) or (getattr(analysis, "analyses", None) or [{}])[0].get("analysis_id"),
                           "observations": obs_rows, "generator": "video_agent.agent.edit_view"}}
    return seal(body)


def seal(body: Dict[str, Any]) -> Dict[str, Any]:
    """Put the id (a hash of the document without id and bytes) and the size on a view. The size is that of the final document."""
    core = {k: v for k, v in body.items() if k not in ("id", "bytes", "made")}
    vid = "view_" + hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    doc = {**core, "id": vid, "bytes": 0}
    n = _size(doc)
    for _ in range(3):   # the size has digits of its own
        doc["bytes"] = n
        m = _size(doc)
        if m == n:
            break
        n = m
    doc["bytes"] = n
    return doc


# ---- what the AI gets --------------------------------------------------------------------------------------------------
def stub_observations(observations: List[Dict[str, Any]], view: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The observation summaries of an AI request with the data the view carries replaced by a pointer to it (id, kind and asset stay: they are
    what a recommendation cites)."""
    in_view = {o["id"] for o in (view.get("provenance") or {}).get("observations") or []}
    out = []
    for o in observations:
        if o.get("id") in in_view and o.get("kind") in VIEW_KINDS:
            out.append({**{k: v for k, v in o.items() if k != "data"}, "data": {"in_edit_view": view["id"]}})
        else:
            out.append(o)
    return out


def stub_events(events: List[Dict[str, Any]], view: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The event summaries of an AI request without the events that only restate what the view carries (a speech event of a transcript segment, a
    speaker turn): an event is dropped when every observation it cites is one of the view's."""
    in_view = {o["id"] for o in (view.get("provenance") or {}).get("observations") or []}
    return [e for e in events if not (e.get("evidence") and set(e["evidence"]) <= in_view)]


def omitted_words(view: Dict[str, Any], asset_id: str) -> List[List[int]]:
    """The word ranges the view shows no text for (an omitted run): a cut inside them would decide about words the brain did not see."""
    out: List[List[int]] = []
    for a in view.get("assets") or []:
        if a.get("asset") != asset_id:
            continue
        for g in (a.get("transcript") or {}).get("groups") or []:
            for r in g["r"]:
                if r[3] is None and r[0] is not None:
                    out.append([r[0], r[1]])
    return out


def shown_segments(view: Dict[str, Any], asset_id: str) -> List[List[Any]]:
    """[first_word, last_word, start, text] of every row the view shows whole, in order."""
    out: List[List[Any]] = []
    for a in view.get("assets") or []:
        if a.get("asset") == asset_id:
            for g in (a.get("transcript") or {}).get("groups") or []:
                out += [r for r in g["r"] if r[3] is not None]
    return out


def ai_context(view: Dict[str, Any]) -> Dict[str, Any]:
    """The AI's context entry: the view and how to read it."""
    return {"edit_view": {"view": view, "how_to_read": (
        "groups[].r rows are [first_word, last_word, start_seconds, text]; text null = an omitted run of words (they exist, you cannot name a cut inside them); "
        "{um} marks a filler. Name cuts by word numbers (first_word..last_word of the rows you can read), never by seconds. shots / speech / speakers are measurements; "
        "images are contact sheets of the shots (files named in the artifact).")}}


# ---- validation --------------------------------------------------------------------------------------------------------
def check_view(doc: Dict[str, Any], observation_ids: Sequence[str] = ()) -> List[str]:
    """Problems of a stored view: its schema and rule, its hash and size, its budget, rows in order with times and word numbers that do not run
    backwards, groups of one speaker, and (when `observation_ids` is given) provenance that names only recorded observations."""
    errs: List[str] = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("rule") != RULE_VERSION:
        return [f"edit view: schema / rule is not {SCHEMA} / {RULE_VERSION}"]
    core = {k: v for k, v in doc.items() if k not in ("id", "bytes", "made")}   # `made`: the files an artifact adds (what the AI read is the rest)
    again = seal(core)
    if again["id"] != doc.get("id"):
        errs.append(f"edit view {doc.get('id')}: its text does not match its hash ({again['id']})")
    elif again["bytes"] != doc.get("bytes"):
        errs.append(f"edit view {doc.get('id')}: it records {doc.get('bytes')} bytes, it is {again['bytes']}")
    limit = (doc.get("limits") or {}).get("max_bytes")
    text = {k: v for k, v in doc.items() if k != "made"}
    if not isinstance(limit, int) or _size(text) > limit:
        errs.append(f"edit view {doc.get('id')}: {_size(text)} bytes is over its limit {limit}")
    for a in doc.get("assets") or []:
        prev_start, prev_word = -1.0, -1
        for g in (a.get("transcript") or {}).get("groups") or []:
            for r in g["r"]:
                if not (isinstance(r, list) and len(r) == 4):
                    errs.append(f"edit view {doc.get('id')}: a row is not [first, last, start, text]")
                    continue
                if r[2] < prev_start - 1e-9:
                    errs.append(f"edit view {doc.get('id')}: rows run backwards in time at {r[2]}s")
                prev_start = r[2]
                if r[0] is not None:
                    if r[0] <= prev_word or r[1] < r[0]:
                        errs.append(f"edit view {doc.get('id')}: word numbers {r[0]}-{r[1]} do not follow {prev_word}")
                    prev_word = r[1]
    if observation_ids:
        known = set(observation_ids)
        for o in (doc.get("provenance") or {}).get("observations") or []:
            if o.get("id") not in known:
                errs.append(f"edit view {doc.get('id')}: observation {o.get('id')} is not in the plan")
    return errs
