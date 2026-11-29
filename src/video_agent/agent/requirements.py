"""Request → Requirements. Phase 1 has no LLM: requirements come from structured CLI arguments (USER), the
profile (PROFILE), and defaults (DEFAULT). A small keyword pass over free text produces USER requirements
only for unambiguous phrases; anything else is left for the user to state explicitly. A second, narrower
pass (NUMERIC_KEYWORDS) extracts an explicit numeric target from an otherwise-unambiguous phrase (e.g. "-16
LUFS") -- without it, "normalize loudness to -16 LUFS" only set the boolean intent (audio.normalize=True)
and silently fell back to the profile's own default target, which can make an explicitly-requested
normalization look like "nothing to do" if the source happens to already be within tolerance of that
unrelated default (found via a real `video-agent plan --request` run, not assumed)."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from ..models import Request, Requirement
from ..policy.rules import RuleSet
from ..profiles.loader import Profile
from . import youtube_pass as ytp
from . import delivery_presets as dp
from .microphones import AUTOMIX_KEY, AUTOMIX_PHRASES, MICS_KEY, TRACKS_KEY, TRACKS_PHRASES, preset_requirements

KEYWORDS = [
    (re.compile(r"(remove|trim|cut)\s+(the\s+)?(leading|opening|initial)\s+silence|先頭の無音|冒頭の無音", re.I), "edit.trim_leading_silence", True),
    (re.compile(r"(remove|trim|cut)\s+(the\s+)?(trailing|ending)\s+silence|末尾の無音", re.I), "edit.trim_trailing_silence", True),
    (re.compile(r"normali[sz]e|loudness|LUFS|音量.*(揃|正規化)", re.I), "audio.normalize", True),
    (re.compile(r"\byoutube\b", re.I), "delivery.platform", "youtube"),
    (re.compile(r"frame.?accurate|フレーム単位", re.I), "edit.precision", "frame"),
]

# Same "only unambiguous phrases" discipline as KEYWORDS above, but the captured group becomes the
# requirement's value (cast by the third element) instead of a fixed True/string.
NUMERIC_KEYWORDS = [
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*LUFS", re.I), "audio.loudness.target_lufs", float),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*dB\s*TP", re.I), "audio.loudness.true_peak", float),
]


def extract_requirements(request: Request, profile: Profile, rules: RuleSet) -> List[Requirement]:
    reqs: List[Requirement] = []
    args = request.args or {}
    # explicit CLI arguments are USER requirements
    for key, value in (args.get("requirements") or {}).items():
        reqs.append(Requirement(key=key, value=value, provenance="USER", source="cli"))
    # the brief's keys (ADR-061): validated like --set when the plan was made; an explicit --set key wins
    from .brief import requirements_of
    reqs += requirements_of(args.get("brief") or {}, (args.get("requirements") or {}).keys())
    # ADR-111: the stored preferences this plan recorded (global < channel), under the brief and the explicit keys; never the user's word
    # for this video (provenance PREFERENCE: a CONFIRM is not waived by them)
    prefs = args.get("preferences") or {}
    if prefs:
        from ..preferences import source_of
        taken = {r.key for r in reqs}
        for key in prefs.get("applied") or []:
            if key not in taken and key in (prefs.get("values") or {}):
                reqs.append(Requirement(key=key, value=prefs["values"][key], provenance="PREFERENCE", source=source_of(prefs, key)))
    # ADR-128: the entity memory this plan recorded: a value it rewrote (the canonical spelling of a lower third's name, subtitle.emphasis=entities
    # → the names) keeps the user's provenance; a value it adds (the lower third's title, the dub's pronunciation dictionary) is PREFERENCE
    ents = args.get("entities") or {}
    if ents:
        for r in reqs:
            rw = (ents.get("rewrites") or {}).get(r.key)
            if rw is not None and r.value == rw["from"]:
                r.value = rw["to"]
                r.source = f"{r.source}+entities" + (f":{rw['entity']}" if rw.get("entity") else "")
        taken = {r.key for r in reqs}
        for key, add in (ents.get("requirements") or {}).items():
            if key not in taken:
                reqs.append(Requirement(key=key, value=add["value"], provenance="PREFERENCE", source=f"entities:{add.get('entity') or ''}"))
    # ADR-144: the cut points the self-review moved (round by round): an AI judgement the agent's own measurement confirmed, never the user's word
    rv = args.get("review") or {}
    if rv.get("nudges"):
        reqs.append(Requirement(key="review.cut_nudges", value=[dict(n) for n in rv["nudges"]], provenance="AI_GENERATED", source=f"self-review:{rv.get('rounds', '')}"))
    # keyword pass on the raw text (only unambiguous phrases)
    seen = {r.key for r in reqs}
    for rx, key, value in KEYWORDS:
        if request.raw and rx.search(request.raw) and key not in seen:
            reqs.append(Requirement(key=key, value=value, provenance="USER", source="request-text"))
            seen.add(key)
    # ADR-161: the YouTube editing pass (opt-in): the requirements it derives (a key the user gave stays theirs), from its key or phrase
    for r in ytp.expand(reqs, request.raw or ""):
        reqs.append(r)
        seen.add(r.key)
    # ADR-162: 「キーフィルで2本」 / 「レイヤー別」 name a delivery preset; the user's own delivery.preset wins
    named = dp.phrases(request.raw or "")
    if named and dp.KEY not in seen:
        reqs.append(Requirement(key=dp.KEY, value=named if len(named) > 1 else named[0], provenance="USER", source="request-text"))
        seen.add(dp.KEY)
    # ADR-175: `nle-layers` implies the Remotion Skill's layers on the composition the user named and the editor timeline of the cut (a key the user gave stays theirs)
    for r in dp.derived(reqs):
        reqs.append(r)
        seen.add(r.key)
    # ADR-134: "automix" / 「自動ミックス」 / "interpreter tracks" / 「通訳トラック」 in the request text, only for a clip whose microphones are declared
    # (without them the phrase names nothing the plan could do, and is left alone)
    if request.raw and MICS_KEY in seen:
        for rx, key in ((AUTOMIX_PHRASES, AUTOMIX_KEY), (TRACKS_PHRASES, TRACKS_KEY)):
            if key not in seen and rx.search(request.raw):
                reqs.append(Requirement(key=key, value=True, provenance="USER", source="request-text"))
                seen.add(key)
    # numeric target extraction (e.g. "-16 LUFS"): takes priority over the profile/rules default
    # for the same key, since seen already includes it once matched here
    for rx, key, cast in NUMERIC_KEYWORDS:
        if request.raw and key not in seen:
            m = rx.search(request.raw)
            if m:
                reqs.append(Requirement(key=key, value=cast(m.group(1)), provenance="USER", source="request-text"))
                seen.add(key)
    # ADR-134: the automix preset's values (profile `automix_presets`), as PROFILE requirements the plan records; a value the request gives wins
    for r in preset_requirements(reqs, profile.name, profile.data):
        reqs.append(r)
        seen.add(r.key)
    # profile-level requirements
    reqs.append(Requirement(key="delivery.targets", value=profile.delivery_targets, provenance="PROFILE", source=f"profile:{profile.name}"))
    for key in ("audio.loudness.target_lufs", "audio.loudness.true_peak", "silence.leading.min_seconds", "silence.threshold_db"):
        if key not in seen and key in rules.effective:
            reqs.append(Requirement(key=key, value=rules.get(key), provenance=rules.provenance(key) or "PROFILE", source=rules.effective[key].source))
            seen.add(key)
    # defaults
    defaults: Dict[str, Any] = {"edit.trim_leading_silence": "auto", "edit.trim_trailing_silence": "auto", "audio.normalize": "auto", "edit.precision": "keyframe-ok"}
    for k, v in defaults.items():
        if k not in seen:
            reqs.append(Requirement(key=k, value=v, provenance="DEFAULT", source="defaults"))
    return reqs


def requirement_map(reqs: List[Requirement]) -> Dict[str, Requirement]:
    out: Dict[str, Requirement] = {}
    order = {"USER": 3, "PROFILE": 2, "SYSTEM": 2, "DEFAULT": 1, "OBSERVED": 0, "INFERRED": 0, "AI_GENERATED": 0}
    for r in reqs:
        cur = out.get(r.key)
        if cur is None or order.get(r.provenance, 0) >= order.get(cur.provenance, 0):
            out[r.key] = r
    return out
