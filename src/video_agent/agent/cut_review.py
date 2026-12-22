"""Self-review at cut boundaries (ADR-144, roadmap step 15): after a render, look at every cut of the delivered file, let the brain judge each one,
move the cuts it rejects through a plan revision, and render again. At most three rounds; what stays rejected is reported, never hidden.

    plan → render → deliverable
      → boundaries (this module): every trim gap, head / tail edge and join of the delivered timeline, with its delivered time, from the IR
      → facts per boundary: the words either side and whether a cut point falls inside a word (the recorded transcript), the nearest shot boundary
        (the recorded shot table), the frames either side (the engine's `look` on the delivered file), the level either side and whether the cut is a
        visible cut where the plan put it (qc-skill `audio.loop_seam` / `video.cuts_match_expected` on the delivered file), the edit view of the job
      → the brain (the AI provider, intent `cut_review`) judges each boundary: ok, or reject with a fault (mid_word, jump_in_framing, flash_frame,
        loudness_jump) and a reason; it names no seconds
      → for each rejection the agent can fix, `cut_nudge@1` derives a new position for the cut point from the recorded observations
      → a plan revision with one CONFIRM `cut.nudge` decision per moved point (the evidence on it), a person approves, the plan is rendered again
        (completed steps are reused), and the next round looks at the new file

Vocabulary, rules and arithmetic only here: the render, the look, the qc calls and the AI call are the service's, and this module never runs them.

- **Boundaries** (`boundaries`): per delivered subject (the concat programme, or each asset) from `timeline_of` (the trim's kept ranges, the concat's
  offsets, a speed change, a still before): a *gap* between two kept ranges of one source, a *head* (the picture starts after the source's start), a
  *tail* (it ends before the source's end), a *join* between two inputs of a concat. Each has the source time of its `out` point (the end of what is
  kept before it) and its `in` point (the start of what is kept after it) and its delivered time. A subject whose other edits move time (freeze,
  reverse, a camera switch / grid, filler removal), an audio-only subject and a concat join that is not a hard cut are listed under `not_reviewed`
  with the reason, never guessed at.
- **Facts**: all of them measurements or arithmetic on recorded ones, and said so (`measured`). A cut point is *inside a word* when it lies strictly
  between that word's start and end in the recorded transcript (word timings only; without them the fact is absent, not "fine"). The qc checks use
  the limit given (`max_level_diff_db`, default 6.0 dB over `window_sec` 0.5 s each side: chosen here, qc-skill gives none, ADR-025) and run only
  when qc-skill is installed; a check that did not run is `null`, not a pass.
- **Verdicts** (`parse_verdicts`): the AI answers `recommendations` of intent `cut_review`, each `params {boundary, verdict: ok | reject, fault?, reason}`
  and nothing else (never a time, a tool, an approval). A boundary it gave no verdict for is *not judged*, a verdict for a boundary that was not asked
  about, a fault outside the vocabulary or a reject without a fault is dropped with the reason. Nothing a verdict says edits anything by itself.
- **Fixes** (`plan_nudges`, rule `cut_nudge@1`): only where the agent's own measurement confirms the fault and a defined fix exists.
  `mid_word`: the cut point is inside a word → the midpoint of the nearest silent gap between words (at least 40 ms wide) within 0.6 s.
  `jump_in_framing` / `flash_frame`: the nearest shot boundary within 1.0 s that is not inside a word. Of the candidates, the nearest one not tried
  in an earlier round for that point. `loudness_jump` has no fix here (it is reported). A rejection the measurement does not confirm, or with no
  candidate left, is not fixable: it stays rejected and is reported with that reason. Only the points of the rejected boundary move.
- **Rounds** (`MAX_ROUNDS` = 3): the first look is of the first render; each revision + re-render is a round and is looked at again. The loop stops when
  nothing is rejected (zero revisions for a clean edit), when nothing rejected can be fixed, or after round 3 with what is still rejected listed.
- **Moving a point** (`apply_nudges`, used by the planner): a kept range's edge equal to the nudge's `base` moves to `to`; the result must keep every
  range at least 40 ms long and in order, else the nudge is not applied (and the plan says so). `removed` is then the complement of what is kept.
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .editing import delivery_subjects
from .transcript_verify import _to_output, timeline_of
from .word_cut import WordRangeError, number_words

RULE_VERSION = "cut_review@1"
NUDGE_RULE = "cut_nudge@1"
AI_INTENT = "cut_review"
SUBJECT = "cut.nudge"
REQ_KEY = "review.cut_nudges"
APPROVAL_KEY = ("cut.nudge.approval", "CONFIRM")
MAX_ROUNDS = 3
FAULTS = ("mid_word", "jump_in_framing", "flash_frame", "loudness_jump")
FIX_KIND = {"mid_word": "word_gap", "jump_in_framing": "shot_boundary", "flash_frame": "shot_boundary"}
MAX_SHIFT = {"word_gap": 0.6, "shot_boundary": 1.0}
MIN_GAP = 0.04              # the narrowest silence between two words a cut is put in (one frame at 25 fps)
MIN_RANGE = 0.04            # a kept range left shorter than this by a nudge is not accepted
EDGE_EPS = 2e-3             # a kept range's edge is "at" a time within this
FRAME_OFFSET = 0.12         # seconds either side of a cut the frames are taken at
LEVEL_LIMIT_DEFAULT = 6.0   # dB: the level difference either side of a cut the check allows (chosen here; qc-skill has no default)
LEVEL_WINDOW = 0.5          # seconds of audio each side the level is measured over
CUT_WINDOW = 0.5            # qc video.cuts_match_expected: how far from a planned cut a detected one still counts
CUT_ERROR_FRAMES = 1.0
MAX_BOUNDARIES = 60         # reviewed in one pass; the rest are listed as not reviewed
CONTEXT_WORDS = 5
REVIEWABLE_EDITS = frozenset({"video.concat", "video.speed", "video.resize", "video.fit", "video.fill", "video.rotate", "video.crop", "video.overlay", "video.redact", "video.deinterlace",
                              "video.stabilize", "video.punch_in", "video.image_insert"})
VIEW_KINDS = ("shot_table", "scene_detection")


class ReviewError(ValueError):
    """A review that cannot be run or an answer that cannot be read: refused, never guessed."""


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v not in (float("inf"), float("-inf")) else None


# ---- boundaries --------------------------------------------------------------------------------------------------------
def boundaries(doc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """→ (boundaries, not_reviewed): every cut of every delivered subject of the plan on its timeline, and what was left out with why."""
    out: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    vops = (doc.get("video") or {}).get("operations") or []
    aops = (doc.get("audio") or {}).get("operations") or []
    for subj in delivery_subjects(doc):
        if subj.get("audio_only"):
            skipped.append({"subject": subj["id"], "why": "an audio-only deliverable has no picture to look at"})
            continue
        bad = sorted({e for e in subj.get("edits") or [] if e not in REVIEWABLE_EDITS})
        if bad or any(op.get("type") in ("video.switch", "video.grid") and op.get("output") == subj["id"] for op in vops) or subj.get("filler_sources") \
                or any(op.get("type") == "audio.filler_remove" for op in aops):
            skipped.append({"subject": subj["id"], "why": "its timeline is moved by " + (", ".join(bad) if bad else "a camera switch / grid or filler removal") + ": the cuts' delivered times are not the trim's"})
            continue
        tl = timeline_of(doc, subj)
        concat = next((op for op in vops if op.get("type") == "video.concat" and (op.get("output") or "programme") == subj["id"]), None)
        speed, lead = tl["speed"], tl["lead"]
        names = list(tl["inputs"])
        for n, src in enumerate(names):
            m = tl["inputs"][src]
            keep = m["keep"]
            dur = float((((doc.get("assets") or {}).get(src) or {}).get("technical") or {}).get("duration") or 0.0)
            if not keep:
                continue

            def at(t: float) -> float:
                v = _to_output(t, keep, m["offset"], speed, lead)
                return float(v) if v is not None else round(lead + m["offset"] / speed, 3)
            if keep[0][0] > MIN_RANGE and n == 0:
                out.append({"subject": subj["id"], "kind": "head", "delivered": at(keep[0][0]), "out": None, "in": {"asset": src, "t": keep[0][0]}})
            for i in range(len(keep) - 1):
                out.append({"subject": subj["id"], "kind": "gap", "delivered": at(keep[i][1]), "out": {"asset": src, "t": keep[i][1]}, "in": {"asset": src, "t": keep[i + 1][0]}})
            if n + 1 < len(names):   # a join with the next input of the concat
                nxt = names[n + 1]
                tr = (concat or {}).get("transition") or {}
                if tr and str(tr.get("type") or "cut") not in ("cut", "none"):
                    skipped.append({"subject": subj["id"], "boundary": f"join {src} -> {nxt}", "why": f"the join is a {tr.get('type')} (a stinger's cut point is qc-skill's own check, ADR-112; a crossfade has no single cut)"})
                else:
                    out.append({"subject": subj["id"], "kind": "join", "delivered": at(keep[-1][1]), "out": {"asset": src, "t": keep[-1][1]},
                                "in": {"asset": nxt, "t": tl["inputs"][nxt]["keep"][0][0]}})
            elif keep[-1][1] < dur - MIN_RANGE:
                out.append({"subject": subj["id"], "kind": "tail", "delivered": at(keep[-1][1]), "out": {"asset": src, "t": keep[-1][1]}, "in": None})
    moved = [d["params"]["nudge"] for d in doc.get("decisions") or [] if d.get("subject") == SUBJECT and d.get("type") == "TRANSFORM" and d.get("status") != "REJECTED"
             and isinstance((d.get("params") or {}).get("nudge"), dict)]
    for n, b in enumerate(out, 1):
        b["id"] = f"cb_{n:03d}"
        b["delivered"] = round(b["delivered"], 3)
        for role in ("out", "in"):   # a point an earlier round moved keeps the position the plan first gave it (the key a later round's nudge is merged by)
            p = b.get(role)
            nd = next((x for x in moved if x["asset"] == p["asset"] and x["role"] == role and abs(float(x["to"]) - p["t"]) <= EDGE_EPS), None) if p else None
            if nd is not None:
                p["base"] = round(float(nd["base"]), 3)
    if len(out) > MAX_BOUNDARIES:
        skipped.append({"subject": None, "why": f"{len(out) - MAX_BOUNDARIES} further boundaries after the first {MAX_BOUNDARIES} (the cap of one pass)"})
        out = out[:MAX_BOUNDARIES]
    return out, skipped


# ---- facts -------------------------------------------------------------------------------------------------------------
def words_of(observations: Sequence[Dict[str, Any]], asset_id: str) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """The numbered words (with times) of the asset's transcript → (words, observation id), or (None, None) without word timings."""
    for o in observations:
        if o.get("kind") == "transcript" and o.get("asset_id") == asset_id:
            segs = (o.get("data") or {}).get("segments") or []
            if any(isinstance(s, dict) and isinstance(s.get("words"), list) for s in segs):
                try:
                    words, _ = number_words(segs)
                except WordRangeError:
                    return None, None
                return [w for w in words if w.get("start") is not None and w.get("end") is not None], o.get("id")
    return None, None


def shot_edges(observations: Sequence[Dict[str, Any]], asset_id: str) -> Tuple[Optional[List[float]], Optional[str]]:
    """The measured shot boundaries (the start of every shot but the first) of the asset → (seconds, observation id), or (None, None)."""
    for kind in VIEW_KINDS:
        for o in observations:
            if o.get("kind") == kind and o.get("asset_id") == asset_id:
                d = o.get("data") or {}
                spans = d.get("shots") if kind == "shot_table" else d.get("scenes")
                starts = sorted({float(s["start"]) for s in spans or [] if isinstance(s, dict) and _num(s.get("start")) is not None and float(s["start"]) > 0.0})
                if starts:
                    return starts, o.get("id")
    return None, None


def inside_word(words: Optional[Sequence[Dict[str, Any]]], t: float) -> Optional[Dict[str, Any]]:
    """The word a time lies strictly inside (more than a millisecond from both its ends), or None."""
    for w in words or []:
        if w["start"] + 1e-3 < t < w["end"] - 1e-3:
            return w
    return None


def word_gaps(words: Sequence[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Silences between consecutive words at least MIN_GAP wide: (end of one, start of the next)."""
    return [(a["end"], b["start"]) for a, b in zip(words, words[1:]) if b["start"] - a["end"] >= MIN_GAP]


def point_facts(words: Optional[Sequence[Dict[str, Any]]], edges: Optional[Sequence[float]], t: float, role: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {"role": role, "t": round(t, 3)}
    if words is not None:
        w = inside_word(words, t)
        f["inside_word"] = None if w is None else {"index": w["index"], "text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3), "into_s": round(t - w["start"], 3)}
        prev = [x for x in words if x["end"] <= t + 1e-3][-CONTEXT_WORDS:]
        nxt = [x for x in words if x["start"] >= t - 1e-3][:CONTEXT_WORDS]
        f["words_before"] = " ".join(x["text"] for x in prev)
        f["words_after"] = " ".join(x["text"] for x in nxt)
    if edges:
        d = min(edges, key=lambda e: (abs(e - t), e))
        f["nearest_shot_boundary"] = {"t": round(d, 3), "distance_s": round(abs(d - t), 3)}
    return f


def facts(b: Dict[str, Any], observations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The measured and derived facts of one boundary (see the module doc). `measured` lists what was and was not available."""
    pts, used, measured = [], [], {"words": False, "shots": False}
    for role in ("out", "in"):
        p = b.get(role)
        if not p:
            continue
        words, wid = words_of(observations, p["asset"])
        edges, sid = shot_edges(observations, p["asset"])
        measured["words"] = measured["words"] or words is not None
        measured["shots"] = measured["shots"] or edges is not None
        used += [x for x in (wid, sid) if x]
        pts.append(point_facts(words, edges, p["t"], role))
    return {"id": b["id"], "subject": b["subject"], "kind": b["kind"], "delivered_s": b["delivered"], "points": pts, "measured": measured, "observations": sorted(set(used))}


# ---- the AI's side -----------------------------------------------------------------------------------------------------
RESULT_SCHEMA = {"recommendations": [{"intent": AI_INTENT, "statement": "<one sentence>", "confidence": "0..1", "evidence": ["<boundary id>"],
                                      "params": {"boundary": "<boundary id>", "verdict": "ok | reject", "fault": " | ".join(FAULTS) + " (with reject)", "reason": "<what you saw or heard>"}}]}

INSTRUCTIONS = ("You review the cuts of a rendered video. For every boundary in `boundaries` give one recommendation of intent cut_review with params "
                "{boundary, verdict, fault, reason}. verdict is ok or reject. A reject needs a fault: mid_word (a cut point falls inside a word: see "
                "points[].inside_word, the words before and after, the frames), jump_in_framing (the picture jumps in framing / position across the cut), "
                "flash_frame (a frame or two of another shot at the cut), loudness_jump (the level changes across the cut: see qc.level). Judge from the facts, "
                "the frames named in `frames` (read the files) and the audio; do not guess what is not shown. Never give seconds, tools or approvals: the agent moves "
                "a rejected cut itself, only where its own measurement confirms your fault. Cite the boundary id in evidence.")


def parse_verdicts(result: Any, boundary_ids: Sequence[str]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """The AI's answer → ({boundary id: {verdict, fault?, reason, confidence}}, dropped: why each unusable item was dropped). Only the vocabulary is read."""
    recs = result.get("recommendations") if isinstance(result, dict) else None
    if not isinstance(recs, list):
        return {}, ["the answer has no recommendations list"]
    known, out, dropped = set(boundary_ids), {}, []
    for i, r in enumerate(recs):
        if not isinstance(r, dict) or r.get("intent") != AI_INTENT:
            dropped.append(f"item {i}: not a {AI_INTENT} recommendation")
            continue
        p = r.get("params")
        if not isinstance(p, dict) or set(p) - {"boundary", "verdict", "fault", "reason"}:
            dropped.append(f"item {i}: params must be {{boundary, verdict, fault?, reason}} and nothing else (never a time)")
            continue
        bid = p.get("boundary")
        if bid not in known:
            dropped.append(f"item {i}: boundary {bid!r} was not asked about")
            continue
        if bid in out:
            dropped.append(f"item {i}: a second verdict for {bid} (the first stands)")
            continue
        verdict, fault = p.get("verdict"), p.get("fault")
        if verdict not in ("ok", "reject"):
            dropped.append(f"item {i}: verdict {verdict!r} is not ok or reject")
            continue
        if verdict == "reject" and fault not in FAULTS:
            dropped.append(f"item {i}: a reject needs a fault of {', '.join(FAULTS)}, got {fault!r}")
            continue
        if verdict == "ok" and fault is not None:
            dropped.append(f"item {i}: an ok has no fault")
            continue
        reason = unicodedata.normalize("NFKC", str(p.get("reason") or "")).strip()[:300]
        conf = _num(r.get("confidence"))
        out[bid] = {"verdict": verdict, **({"fault": fault} if fault else {}), "reason": reason, **({"confidence": min(1.0, max(0.0, conf))} if conf is not None else {})}
    return out, dropped


# ---- the fix -----------------------------------------------------------------------------------------------------------
def candidates(kind: str, t: float, words: Optional[Sequence[Dict[str, Any]]], edges: Optional[Sequence[float]], duration: float) -> List[float]:
    """The positions a cut point at `t` may move to, nearest first, for a fix of this kind (see the module doc). Empty without the measurement."""
    lim = MAX_SHIFT[kind]
    if kind == "word_gap":
        if not words:
            return []
        pos = [round((a + b) / 2.0, 3) for a, b in word_gaps(words)]
    else:
        if not edges:
            return []
        pos = [round(e, 3) for e in edges if inside_word(words, e) is None]
    pos = [p for p in pos if 0.0 < p < duration and abs(p - t) <= lim + 1e-9 and abs(p - t) > EDGE_EPS]
    return sorted(set(pos), key=lambda p: (abs(p - t), p))


def plan_nudges(rejections: Sequence[Dict[str, Any]], observations: Sequence[Dict[str, Any]], tried: Dict[str, List[float]], durations: Dict[str, float], round_no: int
                ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rejected boundaries → (nudges, unfixable). Each rejection: {boundary (the boundaries() record), fault, reason}. `tried` maps "asset|role|base" to the
    positions already used. A nudge: {asset, role, base, from, to, kind, fault, boundary, round, rule}; an unfixable one says why."""
    nudges: List[Dict[str, Any]] = []
    unfixable: List[Dict[str, Any]] = []
    for rj in rejections:
        b, fault = rj["boundary"], rj["fault"]
        kind = FIX_KIND.get(fault)
        if kind is None:
            unfixable.append({"boundary": b["id"], "fault": fault, "why": f"{fault} has no fix the agent can make (it is reported)"})
            continue
        got = 0
        reasons: List[str] = []
        for role in ("out", "in"):
            p = b.get(role)
            if not p:
                continue
            words, _ = words_of(observations, p["asset"])
            edges, _ = shot_edges(observations, p["asset"])
            if fault == "mid_word":
                if words is None:
                    reasons.append("no transcript with word timings, so a cut inside a word cannot be measured")
                    continue
                if inside_word(words, p["t"]) is None:
                    continue   # this point is between words: nothing to confirm there
            elif not edges:
                reasons.append("no shot table or scenes were measured")
                continue
            base = p.get("base", p["t"])
            key = f"{p['asset']}|{role}|{round(base, 3)}"
            done = {round(x, 3) for x in tried.get(key, [])}
            options = [c for c in candidates(kind, p["t"], words, edges, durations.get(p["asset"], 0.0)) if round(c, 3) not in done]
            if not options:
                reasons.append(f"no {'silent gap between words' if kind == 'word_gap' else 'shot boundary outside a word'} within {MAX_SHIFT[kind]:g}s that was not already tried")
                continue
            nudges.append({"asset": p["asset"], "role": role, "base": round(base, 3), "from": round(p["t"], 3), "to": options[0], "kind": kind, "fault": fault,
                           "boundary": b["id"], "round": round_no, "rule": NUDGE_RULE})
            got += 1
        if not got:
            unfixable.append({"boundary": b["id"], "fault": fault, "why": "; ".join(dict.fromkeys(reasons)) or f"the measurement does not confirm {fault} at this cut"})
    return nudges, unfixable


def merge_nudges(old: Sequence[Dict[str, Any]], new: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The nudges of every round so far, one per (asset, role, base): a later round's replaces an earlier one's (its `from` is where the earlier left the point)."""
    keyed: Dict[Tuple[str, str, float], Dict[str, Any]] = {}
    for n in list(old) + list(new):
        keyed[(n["asset"], n["role"], round(float(n["base"]), 3))] = n
    return [keyed[k] for k in sorted(keyed)]


def tried_positions(history: Sequence[Dict[str, Any]]) -> Dict[str, List[float]]:
    """"asset|role|base" → every position a point was put at (and where it started), from all rounds' nudges."""
    out: Dict[str, List[float]] = {}
    for n in history:
        key = f"{n['asset']}|{n['role']}|{round(float(n['base']), 3)}"
        out.setdefault(key, [float(n["base"])])
        out[key].append(float(n["to"]))
    return out


def check_nudge_shape(n: Any) -> Optional[str]:
    """Why a recorded nudge is not one (None when it is): the vocabulary only, finite numbers, a role and a kind, the rule."""
    if not isinstance(n, dict) or set(n) - {"asset", "role", "base", "from", "to", "kind", "fault", "boundary", "round", "rule", "reason"}:
        return "a nudge is {asset, role, base, from, to, kind, fault, boundary, round, rule}"
    if n.get("rule") != NUDGE_RULE or n.get("role") not in ("out", "in") or n.get("kind") not in MAX_SHIFT or n.get("fault") not in FAULTS or not isinstance(n.get("asset"), str):
        return f"a nudge names its asset, a role (out | in), a kind (word_gap | shot_boundary), a fault and the rule {NUDGE_RULE}"
    if any(_num(n.get(k)) is None for k in ("base", "from", "to")) or isinstance(n.get("round"), bool) or not isinstance(n.get("round"), int) or not 1 <= n["round"] <= MAX_ROUNDS:
        return f"a nudge has finite base / from / to and a round of 1..{MAX_ROUNDS}"
    if abs(float(n["to"]) - float(n["base"])) > MAX_SHIFT[n["kind"]] + 1e-6 * 10 or abs(float(n["to"]) - float(n["base"])) <= EDGE_EPS:
        return f"a nudge moves a point at most {MAX_SHIFT[n['kind']]:g}s from where the plan put it, and not by nothing"
    return None


# ---- the planner's side ------------------------------------------------------------------------------------------------
def apply_nudges(keep: Sequence[Sequence[float]], nudges: Sequence[Dict[str, Any]], duration: float) -> Tuple[List[List[float]], List[Dict[str, Any]], List[str]]:
    """Move the kept ranges' edges as the nudges say → (new keep, nudges applied, problems). A nudge whose base is not an edge is skipped (problem);
    if the moved ranges are not in order or shorter than MIN_RANGE, the whole set is not applied."""
    new = [[float(a), float(b)] for a, b in keep]
    applied: List[Dict[str, Any]] = []
    problems: List[str] = []
    for n in sorted(nudges, key=lambda x: (float(x["base"]), x["role"])):
        i = next((i for i, r in enumerate(new) if abs(r[1 if n["role"] == "out" else 0] - float(n["base"])) <= EDGE_EPS), None)
        if i is None:
            problems.append(f"no kept range has its {'end' if n['role'] == 'out' else 'start'} at {float(n['base']):.3f}s")
            continue
        new[i][1 if n["role"] == "out" else 0] = round(float(n["to"]), 3)
        applied.append(n)
    ok = all(r[1] - r[0] >= MIN_RANGE - 1e-9 and 0.0 <= r[0] and r[1] <= duration + 1e-6 for r in new) and all(new[k][1] <= new[k + 1][0] + 1e-9 for k in range(len(new) - 1))
    if not ok:
        return [list(map(float, r)) for r in keep], [], problems + ["the moved ranges would overlap, leave less than 40 ms, or leave the media: no nudge of this source is applied"]
    return [[round(a, 3), round(b, 3)] for a, b in new], applied, problems


def complement(keep: Sequence[Sequence[float]], duration: float) -> List[List[float]]:
    """What is not kept, within 0..duration, as ranges."""
    out, t = [], 0.0
    for a, b in keep:
        if a > t + 1e-9:
            out.append([round(t, 3), round(a, 3)])
        t = max(t, b)
    if t < duration - 1e-9:
        out.append([round(t, 3), round(duration, 3)])
    return out


def candidate_set(n: Dict[str, Any], observations: Sequence[Dict[str, Any]], durations: Dict[str, float]) -> Tuple[List[float], Optional[str]]:
    """The positions the rule allows for a nudge's point now (from its base), and the observation they came from; used to check a recorded nudge."""
    words, wid = words_of(observations, n["asset"])
    edges, sid = shot_edges(observations, n["asset"])
    return candidates(n["kind"], float(n["base"]), words, edges, durations.get(n["asset"], 0.0)), (wid if n["kind"] == "word_gap" else sid)


def check_cut_nudges(doc: Dict[str, Any]) -> List[str]:
    """IR check: every live `cut.nudge` is a nudge by the vocabulary, lies on a position `cut_nudge@1` allows from its base (an earlier round's position,
    for a point moved twice), and the asset's trim has an edge there."""
    errs: List[str] = []
    obs = (doc.get("analysis") or {}).get("observations") or []
    durations = {aid: float(((a.get("technical") or {}).get("duration")) or 0.0) for aid, a in (doc.get("assets") or {}).items()}
    for d in doc.get("decisions") or []:
        if d.get("subject") != SUBJECT or d.get("type") != "TRANSFORM" or d.get("status") == "REJECTED":
            continue
        n = (d.get("params") or {}).get("nudge")
        why = check_nudge_shape(n)
        if why:
            errs.append(f"decision {d['id']}: {why}")
            continue
        allowed, _ = candidate_set(n, obs, durations)
        if not any(abs(a - float(n["to"])) <= 1e-3 for a in allowed):
            errs.append(f"decision {d['id']}: {float(n['to']):.3f}s is not a position {NUDGE_RULE} allows for the {n['role']} point at {float(n['base']):.3f}s ({n['kind']})")
            continue
        trim = next((o for o in (doc.get("video") or {}).get("operations") or [] if o.get("type") == "video.trim" and o.get("asset") == n["asset"]), None)
        edges = [r[1 if n["role"] == "out" else 0] for r in (trim or {}).get("keep") or []]
        if trim is not None and not any(abs(e - float(n["to"])) <= 2e-3 for e in edges):
            errs.append(f"decision {d['id']}: the trim of {n['asset']} has no {'end' if n['role'] == 'out' else 'start'} at {float(n['to']):.3f}s")
    return errs


# ---- the report --------------------------------------------------------------------------------------------------------
def summarise(rounds: Sequence[Dict[str, Any]], status: str) -> List[str]:
    """Lines for a person: what was looked at, what was moved, what stays rejected and why."""
    lines: List[str] = []
    for r in rounds:
        judged = [b for b in r["boundaries"] if b.get("verdict")]
        rej = [b for b in judged if b["verdict"] == "reject"]
        lines.append(f"look {r['look']} (plan v{r['plan_version']}): {len(r['boundaries'])} boundaries, {len(judged)} judged, {len(rej)} rejected"
                     + (f", {len([b for b in r['boundaries'] if not b.get('verdict')])} not judged" if len(judged) != len(r["boundaries"]) else "")
                     + ("; the model was not shown the pictures" if (r.get("ai") or {}).get("images_sent") == 0 else f"; {r['ai']['images_sent']} picture(s) sent to the model" if (r.get("ai") or {}).get("images_sent") else ""))
        for b in rej:
            lines.append(f"  {b['id']} @ {b['delivered_s']}s {b.get('fault')}: {b.get('reason') or '-'}" + (f" -> moved: {b['fix']}" if b.get("fix") else f" -> stays: {b.get('stays')}" if b.get("stays") else ""))
    lines.append(f"status: {status}")
    return lines


def finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---- the decision ------------------------------------------------------------------------------------------------------
def decide_cut_nudges(eng: Any, m: Dict[str, Any], analysis: Any, approval_for: Any) -> int:
    """The nudges the self-review recorded (`review.cut_nudges`, from the project's request) → one `cut.nudge` decision per moved point: TRANSFORM, CONFIRM at
    least, the AI's rejection and the measurement that confirms it as evidence; or a KEEP with the reason a recorded nudge is not one `cut_nudge@1` allows.
    Returns how many were made."""
    req = m.get(REQ_KEY)
    if req is None or not isinstance(req.value, list):
        return 0
    obs = [o.to_dict() for o in analysis.observations]
    durations = {a.id: float((a.technical or {}).get("duration") or 0.0) for a in analysis.assets}
    made = 0
    for n in req.value:
        asset = n.get("asset") if isinstance(n, dict) else None
        why = check_nudge_shape(n)
        if why is None and asset not in durations:
            why = f"asset {asset!r} is not in this plan"
        if why is None:
            allowed, src = candidate_set(n, obs, durations)
            if not any(abs(a - float(n["to"])) <= 1e-3 for a in allowed):
                why = f"{float(n['to']):.3f}s is not a position {NUDGE_RULE} allows for the {n['role']} point at {float(n['base']):.3f}s"
        if why is not None:
            eng.decide(subject=SUBJECT, type="KEEP", decision=f"keep the cut point as planned: a recorded nudge was refused",
                       reason=f"refused ({NUDGE_RULE}): {why}; a nudge is never corrected", confidence=1.0, evidence=[req.id], risk="LOW", approval="AUTO", provenance="AI_GENERATED",
                       params={"asset_id": asset if isinstance(asset, str) else None, "refused": why, "rule": NUDGE_RULE}, requirements=[req])
            continue
        eng.decide(subject=SUBJECT, type="TRANSFORM",
                   decision=f"move the {'end' if n['role'] == 'out' else 'start'} of a kept range of {asset} from {float(n['from']):.3f}s to {float(n['to']):.3f}s ({n['fault'].replace('_', ' ')})",
                   reason=f"the self-review's brain rejected the cut {n['boundary']} as {n['fault']} (round {n['round']}); the agent's own measurement confirms it and "
                          f"{NUDGE_RULE} puts the point at the {'middle of the nearest silence between words' if n['kind'] == 'word_gap' else 'nearest shot boundary'} "
                          f"({float(n['to']) - float(n['base']):+.3f}s from where the plan first put it, {src}); a person confirms every move",
                   confidence=0.8, evidence=[req.id] + ([src] if src else []), risk="MEDIUM", approval=approval_for(SUBJECT, floor="CONFIRM", keys={SUBJECT: APPROVAL_KEY}),
                   provenance="AI_GENERATED", params={"asset_id": asset, "nudge": {k: n[k] for k in ("asset", "role", "base", "from", "to", "kind", "fault", "boundary", "round", "rule")},
                                                      "suppress_key": f"{n['role']}@{float(n['base']):.3f}", "source_observation": src}, requirements=[req])
        made += 1
    return made
