"""Retake candidates (ADR-160, roadmap step 35): video-editing-skill computes them, this repository presents each one and records the approval.

    `video-editing propose` (repeats, restarts, fragments, fillers; silent / static spans)      <- the only place a candidate is computed
      → the proposals file (`video-editing/proposals@1`, applied false) written by `video-agent retakes` / `propose`
      → the list shown to the user: every candidate with its quoted words, its time, the Skill's rule, reason and confidence
      → `--set edit.retakes=<file>` → one `video.retake` CONFIRM decision per candidate, the quoted words in the decision
      → `approve <id>` records who approved it and when (the IR's review record); `reject <id>` + `revise` leaves that candidate in the picture
      → the approved candidates are cut by video-editing-skill CONDENSE, before every other edit

Nothing here finds, scores, merges or trims a candidate: the document's spans are taken as the Skill gave them (a span is refused, never clamped
or snapped), `edit.retakes.only` only narrows which of the Skill's candidates are put to the user. Everything in this module is vocabulary,
file checks and the wording of what the user is asked.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from ..tools.base import ToolError
from ..tools.video_editing.adapter import check_proposals, proposal_seconds

KEY = "edit.retakes"                # the proposals file `video-agent retakes` (or `propose`) wrote
ONLY_KEY = "edit.retakes.only"      # optional: put only these candidate ids to the user ("p1,p3" or a list)
SUBJECT = "video.retake"            # one decision per candidate
APPROVAL_KEY = ("edit.semantic_deletion.approval", "CONFIRM")   # removing speech: the profile's policy (conference: BLOCK), CONFIRM at least
RISK = "HIGH"
QUOTE_MAX = 120
NOTHING_SAID = "(no words: a measured span, not speech)"


class RetakesError(ValueError):
    """A proposals file or a plan that cannot carry the candidates: refused, never corrected."""


def _seconds(v: Any) -> float:
    try:
        return round(proposal_seconds(v), 3)
    except ToolError as e:
        raise RetakesError(str(e))


def quote(text: Any) -> str:
    """The words of a candidate as shown to the user (the Skill's `text`, whitespace collapsed, shortened with an ellipsis)."""
    t = " ".join(str(text or "").split())
    if not t:
        return NOTHING_SAID
    return f"\"{t}\"" if len(t) <= QUOTE_MAX else f"\"{t[:QUOTE_MAX - 1]}…\""


def candidates_of(doc: Dict[str, Any], only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Every candidate of a proposals document as the Skill gave it (id, kind, rule, label, start, end, text, reason, confidence), in time order."""
    by_id = {pr["id"]: pr for pr in doc["proposals"]}
    ids = list(only) if only is not None else [pr["id"] for pr in doc["proposals"]]
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise RetakesError(f"{ONLY_KEY}: {', '.join(unknown)} not in the proposals file (ids: {', '.join(sorted(by_id)) or 'none'})")
    out = []
    for i in ids:
        pr = by_id[i]
        out.append({"id": i, "kind": str(pr.get("kind") or ""), "rule": str(pr.get("rule") or ""), "label": pr["label"], "start": _seconds(pr["start"]), "end": _seconds(pr["end"]),
                    "text": " ".join(str(pr.get("text") or "").split()), "reason": str(pr.get("reason") or ""), "confidence": float(pr.get("confidence") or 0.0)})
    return sorted(out, key=lambda c: (c["start"], c["end"], c["id"]))


def lines(doc: Dict[str, Any], path: str = "") -> List[str]:
    """What the user is asked, one line per candidate: id, time, the Skill's label, the quoted words, the Skill's reason and confidence."""
    out = []
    for c in candidates_of(doc):
        out.append(f"{c['id']:5s} {c['label']:10s} {c['start']:8.2f}-{c['end']:8.2f}s  {quote(c['text'])}  -- {c['reason']} (confidence {c['confidence']:.2f})")
    return out


def parse_requirement(path: Any, only: Any = None) -> Dict[str, Any]:
    """`edit.retakes` (the proposals file) and `edit.retakes.only` (a subset of its ids) → {proposals, sha256, only, candidates, source}. A file that is not a
    proposals document, one that says it was applied, an unknown id and a file with no candidate are refused."""
    if not isinstance(path, str) or not path.strip() or "\n" in path or "\x00" in path or any(x == ".." for x in path.replace("\\", "/").split("/")):
        raise RetakesError(f"{KEY} must be the path of the proposals file video-agent retakes wrote")
    ids: Optional[List[str]] = None
    if only is not None:
        ids = [x.strip() for x in only.split(",")] if isinstance(only, str) else list(only) if isinstance(only, list) else None
        if not ids or not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids):
            raise RetakesError(f"{ONLY_KEY} must list distinct candidate ids (\"p1,p3\" or a list), got {only!r}")
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise RetakesError(f"{KEY}: cannot read the proposals file: {e}")
    errs = check_proposals(doc)
    if errs:
        raise RetakesError(f"{KEY} is not a proposals document: " + "; ".join(errs[:3]))
    cands = candidates_of(doc, ids)
    if not cands:
        raise RetakesError(f"{KEY}: the proposals file has no candidate")
    src = next((i for i in doc.get("inputs") or [] if isinstance(i, dict) and i.get("role") == "source"), None)
    if src is None and isinstance((doc.get("video_agent") or {}).get("source"), str):   # a transcript-only file: the video `video-agent retakes` was given
        src = {"path": doc["video_agent"]["source"], "sha256": ""}
    return {"proposals": os.path.abspath(path), "sha256": hashlib.sha256(raw).hexdigest(), "only": ids, "candidates": cands,
            "source": {"path": str(src.get("path") or ""), "sha256": str(src.get("sha256") or "")} if src else None}


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return False


def decide_retakes(eng: Any, edit: Dict[str, Any], analysis: Any, approval_for: Any, probe_ids_of: Any, cap_block: Any, condense_skill: str) -> None:
    """`edit.retakes` → one `video.retake` TRANSFORM per candidate on the source the proposals were measured on (CONFIRM at least: removing speech is a
    semantic deletion), or one BLOCK naming why not. The decision quotes the candidate's words; approving it is the cut, rejecting it keeps the
    passage. A span past the source's end is refused, never clamped."""
    req = edit["requirements"]
    p = edit["params"]
    ev = [r.id for r in req] + probe_ids_of([a.id for a in analysis.assets])
    videos = [a for a in analysis.assets if (a.technical or {}).get("video")]
    src = p.get("source")
    target = None
    why = None
    if src:
        target = next((a for a in videos if (src.get("sha256") and a.hash == src["sha256"]) or (src.get("path") and _same_file(a.path, src["path"]))), None)
        if target is None:
            why = f"the candidates were found on {os.path.basename(src.get('path') or '?')}, which is not a video input of this plan (matched by sha256 / path)"
    elif len(videos) != 1:
        why = f"the proposals name no source (transcript only) and this plan has {len(videos)} video inputs: which one they are for is not guessed"
    else:
        target = videos[0]
    if target is not None and why is None:
        dur = float((target.technical or {}).get("duration") or 0.0)
        late = [c["id"] for c in p["candidates"] if dur and c["end"] > dur + 0.001]
        if late:
            why = f"candidate(s) {', '.join(late)} end after {target.id} ({dur:.3f}s): a span is never clamped"
    words = ", ".join(f"{c['id']} {c['start']:.2f}-{c['end']:.2f}s" for c in p["candidates"])
    if why is not None:
        eng.decide(subject=SUBJECT, type="BLOCK", decision=f"BLOCK: {KEY} ({words})", reason=why, confidence=1.0, evidence=ev, risk=RISK, approval="BLOCK", provenance="USER",
                   params={"asset_id": target.id if target is not None else None, **{k: v for k, v in p.items() if k != "candidates"}}, requirements=req)
        return
    name = os.path.basename(p["proposals"])
    approval = approval_for(SUBJECT, floor="CONFIRM", keys={SUBJECT: APPROVAL_KEY})
    for c in p["candidates"]:
        eng.decide(subject=SUBJECT, type="TRANSFORM",
                   decision=f"cut {c['id']} ({c['label']}) {c['start']:.2f}-{c['end']:.2f}s of {target.id}: {quote(c['text'])}",
                   reason=f"video-editing-skill propose found this candidate ({c['rule'] or c['kind']}, confidence {c['confidence']:.2f}: {c['reason']}); it is in {name}, "
                          f"not computed here. Approving it cuts {c['end'] - c['start']:.2f}s by video-editing-skill CONDENSE before every other edit; rejecting it keeps the passage",
                   confidence=c["confidence"], evidence=ev, risk=RISK, approval=approval, provenance="USER",
                   params={"asset_id": target.id, "candidate": c["id"], "span": {"id": c["id"], "start": c["start"], "end": c["end"], "label": c["label"]},
                           "kind": c["kind"], "rule": c["rule"], "text": c["text"], "reason": c["reason"], "proposals": p["proposals"], "sha256": p["sha256"]},
                   requirements=req, serves_intent=None)
    cap_block(condense_skill, f"capability.{condense_skill}")
