"""The running side of the self-review at cut boundaries (ADR-144): what `Service.self_review` does with a render's deliverable.

`cut_review.py` holds the vocabulary and the arithmetic; this module asks the engine and qc-skill for what they measure and the AI for its judgement:

- `deliverables`: the delivered video of each subject of the plan, from the render's artifacts.
- `take_frames`: the engine's `look` on the delivered file, one frame a little before and one a little after every cut (a failed frame is recorded with its reason).
- `qc_checks`: qc-skill on the delivered file (when it is installed): `audio.loop_seam` with the cuts as seams and the level limit (the level either side of each
  cut), and `video.cuts_match_expected` with the joins as expected cuts (is a visible cut where the plan put it). A check that did not run is `null`.
- `ask_brain`: one AI call per look (intent `cut_review`), through the same budgeted, audited reasoner as every other AI call; the answer is read by
  `cut_review.parse_verdicts` and nothing else in it is used.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..models import Operation
from ..providers import AIProviderError, AIRequest
from ..tools.skill_process import sha256_file
from . import cut_review as cr
from . import edit_view as edit_view_task
from .ai_reasoning import AIReasoner
from .qc import admit

VIDEO_TYPES = ("MASTER", "WEB", "YOUTUBE", "SOCIAL")


def deliverables(doc: Dict[str, Any], artifacts: List[Dict[str, Any]]) -> Dict[str, str]:
    """{subject id: path of its first delivered video} from a render's artifacts (the first target of the subject, a file that exists)."""
    from .editing import delivery_subjects
    out: Dict[str, str] = {}
    for subj in delivery_subjects(doc):
        for a in artifacts or []:
            if a.get("type") in VIDEO_TYPES and str(a.get("logical_name") or "").startswith(f"{subj['id']}_delivery_") and a.get("path") and os.path.isfile(a["path"]):
                out[subj["id"]] = a["path"]
                break
    return out


def take_frames(router: Any, executor: Any, look_tool: Optional[str], workspace: str, folder: Path, path: str, bds: List[Dict[str, Any]], timeout: Optional[float] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Frames either side of every boundary of one delivered file → {boundary id: [{side, at, file (workspace-relative), sha256} | {side, at, error}]}."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    folder.mkdir(parents=True, exist_ok=True)
    for b in bds:
        rows: List[Dict[str, Any]] = []
        for side, t in (("before", b["delivered"] - cr.FRAME_OFFSET), ("after", b["delivered"] + cr.FRAME_OFFSET)):
            if (side == "before" and b["kind"] == "head") or (side == "after" and b["kind"] == "tail") or t < 0:
                continue
            row: Dict[str, Any] = {"side": side, "at": round(t, 3)}
            try:
                if not look_tool:
                    raise ValueError("no tool for visual_inspection (look) is available here")
                target = folder / f"{b['id']}_{side}.png"
                op = Operation(tool=look_tool, args={"input": path, "at": [f"{t:g}"], "width": 640, "output": str(target)}, inputs=[], outputs=[], kind="transform",
                               id=f"op_review_{b['id']}_{side}")
                res = executor(router, max_attempts=1, timeout=timeout).run([op], {})
                r = res.results[-1] if res.results else None
                files = [x for x in ((r.data or {}).get("outputs") or [] if r is not None else []) if x and os.path.isfile(x)]
                if r is None or not r.ok or not files:
                    raise ValueError(((r.stderr_tail if r is not None else "") or "look made no file")[:200])
                row.update({"file": os.path.relpath(files[0], workspace), "sha256": sha256_file(files[0])})
            except Exception as e:   # noqa: BLE001 -- a frame is evidence, never a reason to stop the review
                row["error"] = str(e)[:200]
            rows.append(row)
        out[b["id"]] = rows
    return out


def _qc_run(tools: Dict[str, str], router: Any, args: Dict[str, Any], sha: str, kind: str) -> Tuple[Optional[Dict[str, Any]], str]:
    tool = tools.get("qc_check")
    if not tool:
        return None, "qc-skill is not installed or not usable here"
    r = router.measure(tool, args)
    data = r.data if isinstance(r.data, dict) else {}
    if not r.ok:
        err = data.get("error") or {}
        return None, f"{err.get('code')}: {str(err.get('message') or '')[:200]}"
    problems = admit(data, sha, kind)
    return (None, "; ".join(problems)) if problems else (data, "")


def _check_of(data: Dict[str, Any], check_id: str) -> Optional[Dict[str, Any]]:
    return next((c for c in data.get("checks") or [] if c.get("check_id") == check_id), None)


def qc_checks(router: Any, tools: Dict[str, str], path: str, bds: List[Dict[str, Any]], level_limit: float) -> Dict[str, Dict[str, Any]]:
    """qc-skill on one delivered file → {boundary id: {"level": {...} | None, "cut": {...} | None}}. Seams are the delivered times of the gap and join
    boundaries (a head or tail is the file's own edge); expected cuts are the joins (two inputs: a visible cut). Each entry says what it measured."""
    out: Dict[str, Dict[str, Any]] = {b["id"]: {"level": None, "cut": None} for b in bds}
    sha = sha256_file(path)
    seams = [b for b in bds if b["kind"] in ("gap", "join")]
    if seams:
        args = {"input": path, "kind": "audio", "rules": {"audio": {"loop_seam": {"seams": [b["delivered"] for b in seams], "include_wrap": False, "max_level_diff_db": float(level_limit),
                                                                              "window_sec": cr.LEVEL_WINDOW}}}}
        data, why = _qc_run(tools, router, args, sha, "audio")
        for b in seams:
            if data is None:
                out[b["id"]]["level"] = {"measured": False, "why": why}
                continue
            chk = _check_of(data, "audio.loop_seam_level_within_limit")
            if chk is None:
                out[b["id"]]["level"] = {"measured": False, "why": "the report has no level check"}
            elif chk.get("status") == "UNKNOWN":
                out[b["id"]]["level"] = {"measured": False, "why": str(chk.get("reason") or "UNKNOWN")[:200]}
            else:
                hits = [f for f in data.get("findings") or [] if f.get("code") == "AUDIO_LOOP_SEAM_LEVEL_MISMATCH" and isinstance(f.get("timestamp"), (int, float))]
                here = [f for f in hits if abs(float(f["timestamp"]) - b["delivered"]) <= 0.01]
                bad = bool(here) or (chk.get("status") in ("FAIL", "WARN") and not hits)
                out[b["id"]]["level"] = {"measured": True, "limit_db": float(level_limit), "window_s": cr.LEVEL_WINDOW, "within_limit": not bad,
                                         **({"finding": str(here[0].get("message") or "")[:200]} if here else {"unlocated": True} if bad else {}), "report": data.get("report_id")}
    joins = [b for b in bds if b["kind"] == "join"]
    if joins:
        args = {"input": path, "kind": "video", "rules": {"video": {"expected_cuts": [b["delivered"] for b in joins], "cut_match_window_sec": cr.CUT_WINDOW,
                                                                    "max_cut_error_frames": cr.CUT_ERROR_FRAMES, "allow_extra_cuts": True}}}
        data, why = _qc_run(tools, router, args, sha, "video")
        for b in joins:
            if data is None:
                out[b["id"]]["cut"] = {"measured": False, "why": why}
                continue
            chk = _check_of(data, "video.cuts_match_expected")
            if chk is None:
                out[b["id"]]["cut"] = {"measured": False, "why": "the report has no planned-cut check"}
            elif chk.get("status") == "UNKNOWN":
                out[b["id"]]["cut"] = {"measured": False, "why": str(chk.get("reason") or "UNKNOWN")[:200]}
            else:
                hits = [f for f in data.get("findings") or [] if f.get("code") == "VIDEO_CUT_MISMATCH" and isinstance(f.get("timestamp"), (int, float))]
                here = [f for f in hits if abs(float(f["timestamp"]) - b["delivered"]) <= max(0.01, cr.CUT_WINDOW)]
                bad = bool(here) or (chk.get("status") in ("FAIL", "WARN") and not hits)
                out[b["id"]]["cut"] = {"measured": True, "planned_s": b["delivered"], "window_s": cr.CUT_WINDOW, "max_error_frames": cr.CUT_ERROR_FRAMES, "matches_plan": not bad,
                                       **({"finding": str(here[0].get("message") or "")[:200]} if here else {"unlocated": True} if bad else {}), "report": data.get("report_id")}
    return out


def build_request(look_no: int, boundaries_facts: List[Dict[str, Any]], skipped: List[Dict[str, Any]], view: Optional[Dict[str, Any]], level_limit: float,
                  workspace: str = "") -> AIRequest:
    """The brain's request: the facts of every boundary (and the frame files to read), the job's edit view, the rule and the answer's shape. `images` lists the
    frames that were made, for a provider that may send them (ADR-186)."""
    ctx: Dict[str, Any] = {"cut_review": {"rule": cr.RULE_VERSION, "look": look_no, "faults": list(cr.FAULTS), "level_limit_db": level_limit, "instructions": cr.INSTRUCTIONS}}
    if view is not None:
        ctx.update(edit_view_task.ai_context(view))
    images = [{"label": f"boundary {b['id']}, {f['side']} the cut ({f['at']}s)", "path": os.path.join(workspace, f["file"])} for b in boundaries_facts for f in b.get("frames") or [] if f.get("file")]
    return AIRequest(task_type="production_recommendation", inputs={"boundaries": boundaries_facts, "not_reviewed": skipped}, schema=cr.RESULT_SCHEMA, context=ctx, images=images)


def ask_brain(provider: Any, calls: List[Dict[str, Any]], request: AIRequest, boundary_ids: List[str], budget: int, timeout: Optional[float] = 60.0) -> Dict[str, Any]:
    """One audited call → {"verdicts": {...}, "dropped": [...], "ai": {provider, model, response_hash} | None, "error": str | None}. The provider's failure is the AI
    domain's (recorded in the calls, never an engine incident): the look then has no verdicts and says why."""
    reasoner = AIReasoner(provider, max_calls=len(calls) + budget, calls=calls, timeout=timeout)
    try:
        resp = reasoner.ask(request)
    except AIProviderError as e:
        return {"verdicts": {}, "dropped": [], "ai": None, "error": f"{e.kind}: {str(e)[:200]}"}
    verdicts, dropped = cr.parse_verdicts(resp.result, boundary_ids)
    return {"verdicts": verdicts, "dropped": dropped, "ai": {"provider": resp.provider, "model": resp.model, "response_hash": resp.response_hash(),
                                                                **({"images_sent": resp.metadata["images_sent"]} if "images_sent" in resp.metadata else {})}, "error": None}
