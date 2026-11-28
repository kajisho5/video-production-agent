"""The YouTube editing pass (ADR-161, roadmap step 27): one opt-in requirement set for the common YouTube style, every choice listed in the plan with its reason.

    `--set edit.youtube_pass=true` (or the request's words "YouTube風の編集" / "YouTube-style editing")
      → derived requirements, each marked with the pass in its `source` and with the user's own keys winning: the silence trims (jump cut at the ends;
        internal pauses stay the CONFIRM `silence.internal` decisions) and the end-screen area kept free (`motion.reserved_regions`, motion-graphics-skill)
      → one KEEP decision `edit.youtube_pass` that lists every part: what is planned and why, what is not planned and which Skill step it waits for

Parts whose Skill step is not in the pins are NOT planned and are said so in the decision (a part is never faked):

- punch-in "at a share of the cuts": video-editing-skill PUNCH_IN is pinned, but the Project IR holds one `video.punch_in` range and the speaker's box is the
  user's (nothing here measures it); `edit.punch_in` stays the explicit way to ask for one zoom.
- emphasis captions: remotion-ffmpeg-skill's Emphasis composition and `analyze --emphasis / --emphasis-auto` are pinned (0.19.0), but its `pipeline` (the one
  tool this agent calls) takes neither option, so no plan can ask for them.
- sound effects at the cuts and at the emphasis: sound-design-skill `sfx-cues` (the cue sheet) is pinned, but audio-production-skill MIX / MIX_TRACKS (1.5.1)
  takes no start time per input, so a cue cannot be placed at its time. Asked only with `edit.youtube_pass.sfx=true` or the words 「効果音」 / "sound effects";
  a request without them plans none either way.
- filler cuts: audio-production-skill FILLER_REMOVE works on the audio-only path (the picture is not delivered); the picture's fillers are the candidates of
  `video-agent retakes` (video-editing-skill `propose`, CONFIRM each, ADR-160).

Everything here is vocabulary and the wording of what the plan did; it measures and decides nothing about the media.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..models import Requirement

KEY = "edit.youtube_pass"
SFX_KEY = "edit.youtube_pass.sfx"
FILLER_KEY = "edit.youtube_pass.filler"
END_SCREEN_KEY = "edit.youtube_pass.end_screen"
REQUIREMENT_KEYS = (KEY, FILLER_KEY, SFX_KEY, END_SCREEN_KEY)
SUBJECT = "edit.youtube_pass"
PHRASE = re.compile(r"YouTube(?:風|らしい|の定番)の?(?:編集|カット)|youtube[- ]style\s+edit(?:ing)?|youtube\s+editing\s+pass", re.I)
SFX_PHRASE = re.compile(r"効果音|sound\s+effects?|\bsfx\b", re.I)
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")
END_SCREEN_MODES = ("refuse", "report")

NOT_PLANNED = {
    "punch_in": "video-editing-skill PUNCH_IN is pinned, but the Project IR holds one video.punch_in range and the speaker's box is the user's (nothing here measures it): "
                "ask for one zoom with edit.punch_in (+ .scale, .subject); a share of the cuts needs several ranges in the IR, which it does not have",
    "emphasis": "remotion-ffmpeg-skill's Emphasis composition and analyze --emphasis / --emphasis-auto are pinned (0.19.0), but its pipeline tool, the one this agent calls, "
                "takes neither option: it waits for them there",
    "sfx": "sound-design-skill sfx-cues (the cue sheet) is pinned, but audio-production-skill MIX / MIX_TRACKS (1.5.1) takes no start time per input, so a cue cannot be "
           "placed at its time: it waits for that in audio-production-skill",
    "filler": "audio-production-skill FILLER_REMOVE works on the audio-only path (the picture would not be delivered); the picture's fillers are the candidates of "
              "video-agent retakes (video-editing-skill propose), each a CONFIRM decision",
}


class YoutubePassError(ValueError):
    """A refinement without the pass, or a value outside what it takes: refused, never corrected."""


def _flag(v: Any, key: str) -> bool:
    if v in _ON:
        return True
    if v in _OFF:
        return False
    raise YoutubePassError(f"{key} must be true or false, got {v!r}")


def is_on(m: Dict[str, Requirement]) -> bool:
    r = m.get(KEY)
    return r is not None and r.provenance != "DEFAULT" and _flag(r.value, KEY)


def check(m: Dict[str, Requirement]) -> None:
    """The refinements need the pass; their values are in range."""
    given = [k for k in REQUIREMENT_KEYS[1:] if k in m and m[k].provenance != "DEFAULT"]
    if given and (KEY not in m or m[KEY].provenance == "DEFAULT"):
        raise YoutubePassError(f"{given[0]} is set but {KEY} is not: refusing an ambiguous request")
    if KEY in m and m[KEY].provenance != "DEFAULT":
        _flag(m[KEY].value, KEY)
    if SFX_KEY in m:
        _flag(m[SFX_KEY].value, SFX_KEY)
    if FILLER_KEY in m:
        _flag(m[FILLER_KEY].value, FILLER_KEY)
    if END_SCREEN_KEY in m:
        v = m[END_SCREEN_KEY].value
        if v not in _ON + _OFF + END_SCREEN_MODES:
            raise YoutubePassError(f"{END_SCREEN_KEY} must be true, false, refuse or report, got {v!r}")


def end_screen_mode(v: Any) -> Optional[str]:
    if v in _OFF:
        return None
    return v if v in END_SCREEN_MODES else "refuse"


def expand(reqs: List[Requirement], raw: str) -> List[Requirement]:
    """The requirements the pass derives, to be appended to `reqs` (a key the user already gave is never replaced). Also turns the pass on from its phrase and
    the sound effects on from 「効果音」 when the pass is on. Raises YoutubePassError for a refinement without the pass."""
    m = {r.key: r for r in reqs}
    out: List[Requirement] = []
    if raw and KEY not in m and PHRASE.search(raw):
        out.append(Requirement(key=KEY, value=True, provenance="USER", source="request-text"))
        m[KEY] = out[-1]
    if raw and KEY in m and SFX_KEY not in m and SFX_PHRASE.search(raw):
        out.append(Requirement(key=SFX_KEY, value=True, provenance="USER", source="request-text"))
        m[SFX_KEY] = out[-1]
    check(m)
    if not is_on(m):
        return out
    src = f"{KEY}"
    for key, why in (("edit.trim_leading_silence", "the leading silence is cut: a YouTube video starts on the first word"),
                     ("edit.trim_trailing_silence", "the trailing silence is cut: it ends on the last word")):
        if key not in m or m[key].provenance == "DEFAULT":
            out.append(Requirement(key=key, value=True, provenance=m[KEY].provenance, source=f"{src}: {why}"))
    es = end_screen_mode(m[END_SCREEN_KEY].value) if END_SCREEN_KEY in m else "refuse"
    from .finishing import parse_motion_requirements
    if es is not None and "motion.reserved_regions" not in m and parse_motion_requirements(m):   # the Skill takes reserved regions only with graphics to guard
        out.append(Requirement(key="motion.reserved_regions", value={"end_screen": True, "on_overlap": es}, provenance=m[KEY].provenance,
                               source=f"{src}: the last seconds are kept free for YouTube's end screen (motion-graphics-skill reserved region, overlaps {es})"))
    return out


def parts(m: Dict[str, Requirement], mg_planned: bool = False) -> List[Dict[str, Any]]:
    """Every part of the pass with its status and reason, in the order the plan lists them."""
    def derived(key: str) -> Optional[Requirement]:
        r = m.get(key)
        return r if r is not None and r.source.startswith(KEY) else None
    out: List[Dict[str, Any]] = []
    lead, tail = derived("edit.trim_leading_silence"), derived("edit.trim_trailing_silence")
    out.append({"part": "jump_cut", "status": "planned",
                "keys": [k for k, r in (("edit.trim_leading_silence", lead), ("edit.trim_trailing_silence", tail)) if r is not None] or ["(set by the user)"],
                "reason": "the leading and trailing silences are trimmed (the user's own edit.trim_* values win); a pause inside the speech stays a silence.internal "
                          "decision that a person confirms, because it is content-adjacent"})
    out.append({"part": "punch_in", "status": "not_planned", "reason": NOT_PLANNED["punch_in"]})
    out.append({"part": "emphasis_captions", "status": "not_planned", "reason": NOT_PLANNED["emphasis"]})
    sfx = m.get(SFX_KEY)
    if sfx is not None and sfx.provenance != "DEFAULT" and _flag(sfx.value, SFX_KEY):
        out.append({"part": "sound_effects", "status": "not_planned", "asked": True, "reason": NOT_PLANNED["sfx"]})
    else:
        out.append({"part": "sound_effects", "status": "not_asked", "reason": "no 効果音 / sound effects in the request: none planned"})
    es = derived("motion.reserved_regions")
    if es is not None:
        out.append({"part": "end_screen_free", "status": "planned", "keys": ["motion.reserved_regions"], "reason": es.source.split(": ", 1)[1] + (
            "" if mg_planned else "; nothing is drawn by this plan, so the region only guards graphics added later")})
    elif END_SCREEN_KEY in m and end_screen_mode(m[END_SCREEN_KEY].value) is None:
        out.append({"part": "end_screen_free", "status": "not_asked", "reason": f"{END_SCREEN_KEY}=false"})
    elif "motion.reserved_regions" in m:
        out.append({"part": "end_screen_free", "status": "user_set", "reason": "motion.reserved_regions was given by the user: kept as given"})
    else:
        out.append({"part": "end_screen_free", "status": "nothing_to_guard", "reason": "this plan draws no motion-graphics element, so nothing can cover the end-screen area; "
                                                                                        "with one (motion.*) the pass reserves the last seconds and refuses an overlap"})
    if FILLER_KEY in m and m[FILLER_KEY].provenance != "DEFAULT" and _flag(m[FILLER_KEY].value, FILLER_KEY):
        out.append({"part": "filler_cuts", "status": "not_planned", "asked": True, "reason": NOT_PLANNED["filler"]})
    return out


def decide(eng: Any, m: Dict[str, Requirement], mg_planned: bool = False) -> None:
    """One KEEP decision listing every part of the pass with its reason (evidence: the requirements that switched it on)."""
    if not is_on(m):
        return
    ps = parts(m, mg_planned)
    planned = [p["part"] for p in ps if p["status"] == "planned"]
    waiting = [p["part"] for p in ps if p["status"] == "not_planned"]
    ev = [m[KEY].id] + [m[k].id for k in REQUIREMENT_KEYS[1:] if k in m]
    ev += [r.id for r in m.values() if r.source.startswith(KEY) and r.id not in ev]
    eng.decide(subject=SUBJECT, type="KEEP",
               decision=f"YouTube editing pass: planned {', '.join(planned) or 'nothing'}" + (f"; not planned (a Skill step it needs is not there): {', '.join(waiting)}" if waiting else ""),
               reason="; ".join(f"{p['part']} [{p['status']}]: {p['reason']}" for p in ps), confidence=1.0, evidence=ev, risk="LOW", approval="AUTO", provenance="USER",
               params={"parts": ps})
