"""Relative revisions and references (ADR-181 / ADR-182; roadmap step 20): `revise --feedback` reads relative words ("もっと速く",
"色を落ち着かせて", "bigger") against the previous plan version's own values, and references ("さっきの", "2つ前の", "v1", a render's job id)
against the project's plan versions and renders. Vocabulary and arithmetic only: the result is `--set` keys (and keys to drop) plus a record of
how each was derived, which `Service.revise` applies and stores on the feedback item; nothing here runs a tool.

Relative words (rule `relative_feedback@1`), each one bounded step, applied to the values the previous version has (its recorded preferences,
brief and explicit keys; a colour value the plan does not set starts from the contract's "unchanged" value):

    speed   速く / テンポ(を)上げ / faster / quicker      durations x 0.8: `edit.concat.transition_duration` x 0.8 (the 0.5 s default when the
            遅く / ゆっくり / slower                    plan names a transition without one), `edit.speed` / 0.8; slower is the inverse (x 1.25)
    colour  落ち着かせ / 抑え / 地味 / muted / calmer     `color.saturation` - 0.15
            鮮やか / 派手 / vivid / more saturated       `color.saturation` + 0.15
            明るく / brighter                           `color.exposure` + 0.25 (stops)
            暗く / darker                               `color.exposure` - 0.25
    size    大きく / bigger / larger                    every `*.font_size` the plan sets x 1.2 (rounded to a whole size)
            小さく / smaller                            every `*.font_size` / 1.2

"かなり" / "much" doubles the step, "少し" / "ちょっと" / "a bit" / "slightly" halves it. Every result is clamped to the key's range; a value back
at its "unchanged" default is dropped (the plan then has no such operation, as before it was asked for). A word whose target the previous
version does not have (faster with no transition and no speed change, bigger with no font size) and a position word are questions back.

References (rule `plan_reference@1`), resolved to a plan version:

    さっきの / 前の / the previous one / the one before / the last one     the latest earlier version that was rendered (what the person last
                                                                         watched); with no earlier render, the version just before
    N つ前の / N versions ago                                            version n - N
    最初の / 元の / 元に / the first one / the original                    version 1
    v3 / 版3 / 3版 / バージョン3 / version 3                               that version
    job_<hex> (a render's job id)                                        the version that job rendered

With a revert verb (戻して / 戻す / back to / revert / undo) the revision takes the referenced version's requirements and request text exactly,
so its plan hash is that version's again; when a completed render of the same plan hash exists, the revision names it and `render` reuses its
operations (the existing per-operation reuse of `render --resume`). A reference to a version that does not exist, to the current one, or a
revert verb with no referent is a question back. Relative words after a revert apply to the reverted values."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

RULE = "relative_feedback@1"
REFERENCE_RULE = "plan_reference@1"

SPEED_STEP = 0.8           # "もっと速く" = durations x 0.8
SATURATION_STEP = 0.15
EXPOSURE_STEP = 0.25
SIZE_STEP = 1.2
TRANSITION_DEFAULT = 0.5   # editing.parse_edit_requirements: a transition named without a duration lasts 0.5 s
TRANSITION_RANGE = (0.05, 5.0)
SPEED_RANGE = (0.25, 4.0)

# (pattern, axis, direction). Japanese stems are matched inside a sentence; English words on word boundaries.
_WORDS: List[Tuple[str, str, int]] = [
    (r"速く|(?:もっと|少し|ちょっと)早く|速め|早め|テンポ(?:を)?(?:上げ|速)|スピード(?:を)?上げ|\bfaster\b|\bquicker\b|\bspeed (?:it )?up\b|\bsnappier\b", "speed", +1),
    (r"遅く|ゆっくり|テンポ(?:を)?(?:下げ|落と)|スピード(?:を)?(?:下げ|落と)|\bslower\b|\bslow (?:it )?down\b", "speed", -1),
    (r"落ち着(?:か|け|い)|(?:色|彩度)を?抑え|地味|くすま|\bmuted\b|\bcalmer\b|\bless saturat\w*|\bdesaturat\w*|\btone (?:it |the colou?rs? )?down\b", "saturation", -1),
    (r"鮮やか|派手|(?:色|彩度)を?(?:上げ|強め|濃く)|\bvivid\b|\bmore saturat\w*|\bpunchier\b|\bmore colou?rful\b", "saturation", +1),
    (r"明るく|明るめ|\bbrighter\b|\bbrighten\b|\blighter\b", "exposure", +1),
    (r"暗く|暗め|\bdarker\b|\bdarken\b", "exposure", -1),
    (r"(?<!音を)(?<!声を)(?<!音)(?<!声)(?<!量を)(?<!量)(?:大きく|大きめ|でかく)|\bbigger\b|\blarger\b", "size", +1),
    (r"(?<!音を)(?<!声を)(?<!音)(?<!声)(?<!量を)(?<!量)(?:小さく|小さめ)|\bsmaller\b", "size", -1),
    (r"(?:上|下|左|右|端)(?:に|へ)(?:寄せ|移動|動か|ずら|上げ|下げ)|\bmove (?:it |the \w+ )?(?:up|down|left|right)\b", "position", 0),
]
_MUCH = re.compile(r"かなり|ずっと|もっともっと|大幅|\bmuch\b|\ba lot\b|\bway\b", re.I)
_LITTLE = re.compile(r"少し|ちょっと|やや|心持ち|\ba (?:little )?bit\b|\bslightly\b|\ba touch\b", re.I)

_REVERT = re.compile(r"戻して|戻す|戻る|戻そう|戻し|元に|\bback to\b|\brevert\w*\b|\bgo back\b|\bundo\b|\brestore\b", re.I)
_KANJI_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "ひと": 1, "ふた": 2, "み": 3, "よ": 4, "いつ": 5}
_REFS: List[Tuple[str, str]] = [
    (r"(?<![A-Za-z0-9_])job_[0-9a-f]{6,}(?![0-9a-f])", "job"),
    (r"([0-9]+|一|二|三|四|五|ひと|ふた|み|よ|いつ)\s*つ\s*前", "back"),
    (r"([0-9]+)\s*(?:回|個)\s*前", "back"),
    (r"\b([0-9]+) versions? (?:ago|back|before)\b", "back"),
    (r"(?<![A-Za-z])v([0-9]+)(?![0-9])|\bversion\s*([0-9]+)(?![0-9])|バージョン\s*([0-9]+)|第?\s*([0-9]+)\s*版|版\s*([0-9]+)", "explicit"),
    (r"最初|元の|元に|一番目の版|\bthe first (?:one|version|cut)\b|\bthe original\b", "first"),
    (r"さっき|先ほど|(?<![名手以午直事])前の|前回|\bthe previous (?:one|version|cut)\b|\bthe one before\b|\bthe last one\b|\bthe earlier one\b|\bearlier version\b", "previous"),
]


class RelativeResult:
    """What a feedback text resolved to: keys to set, keys to drop, a version to revert to, and the record of each step; or questions."""

    def __init__(self) -> None:
        self.set: Dict[str, Any] = {}
        self.unset: List[str] = []
        self.revert_to: Optional[int] = None
        self.changes: List[Dict[str, Any]] = []
        self.reference: Optional[Dict[str, Any]] = None
        self.questions: List[Dict[str, Any]] = []
        self.set_aside_words: List[Dict[str, Any]] = []
        self.carry: Dict[str, Any] = {}   # the unchanged keys a changed refinement goes with (its operation's switch), sent with it as they are

    @property
    def matched(self) -> bool:
        return bool(self.changes or self.reference or self.questions or self.set_aside_words)

    def set_aside(self, questions: List[Dict[str, Any]]) -> None:
        """Questions not asked because the same revision gives explicit `--set` keys: kept as words that were not applied."""
        self.set_aside_words = self.set_aside_words + [{"phrase": q["phrase"], "axis": q.get("axis")} for q in questions]
        self.questions = [q for q in self.questions if q not in questions]

    def record(self) -> Dict[str, Any]:
        """What the feedback item keeps (`revision.feedback[].relative`)."""
        return {"rule": RULE, "changes": list(self.changes), **({"reference": dict(self.reference)} if self.reference else {}),
                **({"set": dict(self.set)} if self.set else {}), **({"unset": list(self.unset)} if self.unset else {}),
                **({"not_applied": list(self.set_aside_words)} if self.set_aside_words else {})}


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _intensity(text: str) -> Tuple[float, Optional[str]]:
    if _MUCH.search(text):
        return 2.0, _MUCH.search(text).group(0)
    if _LITTLE.search(text):
        return 0.5, _LITTLE.search(text).group(0)
    return 1.0, None


def _color_spec(name: str) -> Dict[str, Any]:
    from .finishing import COLOR_CORRECTION_PARAMS
    return COLOR_CORRECTION_PARAMS[name]


def find_words(text: str) -> List[Tuple[str, int, str]]:
    """(axis, direction, phrase) for every relative word in the text, in order, each axis once."""
    out: List[Tuple[str, int, str]] = []
    seen = set()
    hits = []
    for pat, axis, d in _WORDS:
        for m in re.finditer(pat, text, re.I):
            hits.append((m.start(), axis, d, m.group(0)))
    for _, axis, d, phrase in sorted(hits):
        if axis not in seen:
            seen.add(axis)
            out.append((axis, d, phrase))
    return out


def find_reference(text: str) -> Optional[Tuple[str, Optional[str], str]]:
    """(kind, argument, phrase) of the first plan reference in the text, by the order of _REFS (a job id and a count first)."""
    for pat, kind in _REFS:
        m = re.search(pat, text, re.I)
        if m:
            arg = next((g for g in m.groups() if g), None) if m.groups() else None
            if kind == "job":
                arg = m.group(0)
            return kind, arg, m.group(0)
    return None


def _rendered_versions(runs: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """plan version -> its latest completed render run."""
    out: Dict[int, Dict[str, Any]] = {}
    for r in runs or []:
        if r.get("status") == "COMPLETED" and isinstance(r.get("plan_version"), int):
            out[r["plan_version"]] = r
    return out


def resolve_reference(kind: str, arg: Optional[str], phrase: str, current: int, runs: List[Dict[str, Any]]) -> Tuple[Optional[int], Dict[str, Any]]:
    """A reference → (version, record) or (None, question)."""
    rendered = _rendered_versions(runs)
    rec: Dict[str, Any] = {"rule": REFERENCE_RULE, "phrase": phrase, "kind": kind, "current_version": current}
    v: Optional[int] = None
    if kind == "job":
        run = next((r for r in reversed(runs or []) if r.get("job_id") == arg), None)
        if run is None:
            return None, {"phrase": phrase, "question": f"「{phrase}」: no render of this project has that job id; which plan version do you mean (v1-v{current})?",
                          "kind": "reference"}
        v = int(run["plan_version"])
        rec["job_id"] = arg
    elif kind == "back":
        n = _KANJI_NUM.get(str(arg)) or int(arg)
        v = current - n
        rec["steps_back"] = n
    elif kind == "explicit":
        v = int(arg)
    elif kind == "first":
        v = 1
    elif kind == "previous":
        earlier = sorted(k for k in rendered if k < current)
        if earlier:
            v = earlier[-1]
            rec["why"] = f"the latest earlier version that was rendered (v{v}, job {rendered[v].get('job_id')}): what was last watched"
        else:
            v = current - 1
            rec["why"] = "no earlier version was rendered: the version just before"
    if v is None or v < 1 or v > current:
        return None, {"phrase": phrase, "kind": "reference",
                      "question": f"「{phrase}」 names a plan version this project does not have (it has v1-v{current}); which one do you mean?"}
    if v == current:
        return None, {"phrase": phrase, "kind": "reference",
                      "question": f"「{phrase}」 is the current version v{current}; which earlier version (v1-v{current - 1}) do you mean?"}
    rec["version"] = v
    if v in rendered:
        rec["render"] = {"job_id": rendered[v].get("job_id"), "plan_hash": rendered[v].get("plan_hash")}
    return v, rec


def _step_speed(base: Dict[str, Any], d: int, k: float, phrase: str, res: RelativeResult) -> bool:
    factor = SPEED_STEP ** k if d > 0 else (1.0 / SPEED_STEP) ** k
    applied = False
    if "edit.concat.transition" in base and "edit.concat.stinger" not in base:
        cur = _num(base.get("edit.concat.transition_duration", TRANSITION_DEFAULT))
        if cur is not None:
            new = round(_clamp(cur * factor, *TRANSITION_RANGE), 3)
            res.set["edit.concat.transition_duration"] = new
            res.carry.update({k: base[k] for k in ("edit.concat", "edit.concat.transition") if k in base})
            res.changes.append({"phrase": phrase, "axis": "speed", "key": "edit.concat.transition_duration", "from": cur, "to": new,
                                "step": f"duration x {round(factor, 4)}", **({"from_default": True} if "edit.concat.transition_duration" not in base else {})})
            applied = True
    if "edit.speed" in base:
        cur = _num(base["edit.speed"])
        if cur is not None:
            new = round(_clamp(cur / factor, *SPEED_RANGE), 4)
            if new == 1.0:
                res.unset.append("edit.speed")
            else:
                res.set["edit.speed"] = new
            res.changes.append({"phrase": phrase, "axis": "speed", "key": "edit.speed", "from": cur, "to": None if new == 1.0 else new,
                                "step": f"playback speed / {round(factor, 4)} (durations x {round(factor, 4)})"})
            applied = True
    return applied


def _step_color(base: Dict[str, Any], name: str, delta: float, phrase: str, axis: str, res: RelativeResult) -> bool:
    spec = _color_spec(name)
    key = f"color.{name}"
    default = float(spec.get("default"))
    cur = _num(base.get(key, default))
    if cur is None:
        return False
    new = round(_clamp(cur + delta, float(spec["min"]), float(spec["max"])), 4)
    if new == default:
        res.unset.append(key)
    else:
        res.set[key] = new
    res.changes.append({"phrase": phrase, "axis": axis, "key": key, "from": cur, "to": None if new == default else new,
                        "step": f"{'+' if delta >= 0 else ''}{round(delta, 4)}", **({"from_default": True} if key not in base else {})})
    return True


def _step_size(base: Dict[str, Any], d: int, k: float, phrase: str, res: RelativeResult) -> bool:
    factor = SIZE_STEP ** k if d > 0 else (1.0 / SIZE_STEP) ** k
    applied = False
    for key in sorted(x for x in base if x.endswith(".font_size")):
        cur = _num(base[key])
        if cur is None:
            continue
        new = max(1, int(round(cur * factor)))
        res.set[key] = new
        res.changes.append({"phrase": phrase, "axis": "size", "key": key, "from": cur, "to": new, "step": f"x {round(factor, 4)}"})
        applied = True
    return applied


def resolve(text: str, base: Dict[str, Any], current: int, runs: List[Dict[str, Any]],
            version_requirements: Any = None) -> RelativeResult:
    """The feedback text against the previous version's values (`base`: its recorded preferences, brief and explicit keys). `version_requirements(v)`
    returns version v's effective values (needed only when the text reverts). Returns a RelativeResult; `.matched` is False when the text has no
    relative word and no reference (the feedback then goes on as free text, as before)."""
    res = RelativeResult()
    text = text or ""
    ref = find_reference(text)
    revert = _REVERT.search(text)
    work = dict(base)
    if ref is not None:
        v, rec = resolve_reference(ref[0], ref[1], ref[2], current, runs)
        if v is None:
            res.questions.append(rec)
            return res
        if revert:
            rec["action"] = "revert"
            rec["verb"] = revert.group(0)
            res.revert_to = v
            if version_requirements is not None:
                work = dict(version_requirements(v))
        else:
            rec["action"] = "named"
        res.reference = rec
    elif revert:
        res.questions.append({"phrase": revert.group(0), "kind": "reference",
                              "question": f"「{revert.group(0)}」: back to which version? Name it (v1-v{current - 1}, さっきの, 2つ前の, 最初の)."})
        return res
    k, modifier = _intensity(text)
    for axis, d, phrase in find_words(text):
        label = phrase + (f" ({modifier})" if modifier else "")
        if axis == "speed":
            if not _step_speed(work, d, k, label, res):
                res.questions.append({"phrase": phrase, "kind": "relative", "axis": "speed",
                                      "question": f"「{phrase}」: the previous version has no duration to change (no edit.concat.transition, no edit.speed); "
                                                  f"say which, e.g. --set edit.speed=1.25 or --set edit.concat.transition=dissolve"})
        elif axis == "saturation":
            _step_color(work, "saturation", d * SATURATION_STEP * k, label, "colour", res)
        elif axis == "exposure":
            _step_color(work, "exposure", d * EXPOSURE_STEP * k, label, "brightness", res)
        elif axis == "size":
            if not _step_size(work, d, k, label, res):
                res.questions.append({"phrase": phrase, "kind": "relative", "axis": "size",
                                      "question": f"「{phrase}」: the previous version sets no font size to change; which element and what size (e.g. --set motion.text.font_size=72)?"})
        elif axis == "position":
            res.questions.append({"phrase": phrase, "kind": "relative", "axis": "position",
                                  "question": f"「{phrase}」: a relative position is not resolved by this rule; give the element's position with --set (e.g. motion.text.y=...)"})
    return res


def default_of(key: str) -> Optional[Any]:
    """The "unchanged" value of a key a relative step can drop (a colour parameter's contract default); None when there is none."""
    if key.startswith("color."):
        from .finishing import COLOR_CORRECTION_PARAMS
        spec = COLOR_CORRECTION_PARAMS.get(key[len("color."):])
        return None if spec is None else spec.get("default")
    return None


_DECISION_ID = re.compile(r"^dec_[0-9a-f]{10}$")


def _strip_decision_ids(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip_decision_ids(v) for k, v in x.items() if k not in ("decision_ids", "decision_id")}
    if isinstance(x, list):
        return [_strip_decision_ids(v) for v in x]
    if isinstance(x, str) and _DECISION_ID.match(x):
        return "dec"
    return x


def content_hash(doc: Dict[str, Any]) -> str:
    """ADR-182: the plan hash with the decision ids left out. Every plan version mints new decision ids, so two versions that execute the same
    operations on the same assets never share a plan hash; they share this one. (The operations' idempotency keys do not hold decision ids either.)"""
    from ..models import stable_hash
    from ..project.hashing import OPTIONAL_PLAN_SECTIONS, PLAN_SECTIONS
    return stable_hash(_strip_decision_ids({k: doc.get(k) for k in PLAN_SECTIONS + tuple(k for k in OPTIONAL_PLAN_SECTIONS if doc.get(k))}))
