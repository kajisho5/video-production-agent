"""The YouTube editing pass (ADR-161, roadmap step 27): one opt-in requirement set for the common YouTube style, every choice listed in the plan with its reason.

    `--set edit.youtube_pass=true` (or the request's words "YouTube風の編集" / "YouTube-style editing")
      → derived requirements, each marked with the pass in its `source` and with the user's own keys winning: the silence trims (jump cut at the ends;
        internal pauses stay the CONFIRM `silence.internal` decisions) and the end-screen area kept free (`motion.reserved_regions`, motion-graphics-skill)
      → one KEEP decision `edit.youtube_pass` that lists every part: what is planned and why, what is not planned and which Skill step it waits for

ADR-171 (this file's second half): emphasis captions are planned when the user names the Remotion project (`remotion.project`, installed by them: the agent never makes
or installs one) -- the pass derives `remotion.comp=Emphasis`, `remotion.words=transcript` (the transcript's own word timings on the delivered timeline) and
`remotion.emphasis_auto=numbers,names`, a CONFIRM render like every Remotion step. Sound effects: ADR-177 (agent/sfx.py). Punch-in stays not planned, for three reasons.

Parts whose Skill step is not in the pins are NOT planned and are said so in the decision (a part is never faked):

- punch-in "at a share of the cuts": video-editing-skill PUNCH_IN is pinned, but the Project IR holds one `video.punch_in` range and the speaker's box is the
  user's (nothing here measures it); `edit.punch_in` stays the explicit way to ask for one zoom.
- emphasis captions: (ADR-161: not plannable, the Remotion Skill's `pipeline` took neither option; since Remotion Skill 0.21.0 it takes `--words /
  --emphasis / --emphasis-auto`, and they are planned, see above).
- sound effects at the cuts and at the numbers (ADR-177): planned when asked (`edit.youtube_pass.sfx=true` or the words 「効果音」 / "sound effects") and the user names
  their own effects library (`edit.youtube_pass.sfx_library`, a sound-design-skill library with declared licences): sound-design `sfx-cues` (the cue sheet), audio-production
  MIX_AT (7 effects a call, chained) and `audio_mux` put them under the picture (agent/sfx.py). Without the words none is planned; without the library the part says
  what it needs.
- filler cuts: audio-production-skill FILLER_REMOVE works on the audio-only path (the picture is not delivered); the picture's fillers are the candidates of
  `video-agent retakes` (video-editing-skill `propose`, CONFIRM each, ADR-160).

Everything here is vocabulary and the wording of what the plan did; it measures and decides nothing about the media.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from ..models import Requirement
from ..tools.remotion.adapter import EMPHASIS_AUTO

KEY = "edit.youtube_pass"
SFX_KEY = "edit.youtube_pass.sfx"
FILLER_KEY = "edit.youtube_pass.filler"
END_SCREEN_KEY = "edit.youtube_pass.end_screen"
EMPHASIS_KEY = "edit.youtube_pass.emphasis"   # ADR-171: false | numbers | names | numbers,names (default: numbers,names)
SFX_LIBRARY_KEY = "edit.youtube_pass.sfx_library"   # ADR-177: the user's own sound-design library of effects (kind sfx, tagged pop / whoosh)
REQUIREMENT_KEYS = (KEY, FILLER_KEY, SFX_KEY, END_SCREEN_KEY, EMPHASIS_KEY, SFX_LIBRARY_KEY)
SUBJECT = "edit.youtube_pass"
PHRASE = re.compile(r"YouTube(?:風|らしい|の定番)の?(?:編集|カット)|youtube[- ]style\s+edit(?:ing)?|youtube\s+editing\s+pass", re.I)
SFX_PHRASE = re.compile(r"効果音|sound\s+effects?|\bsfx\b", re.I)
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")
END_SCREEN_MODES = ("refuse", "report")

NOT_PLANNED = {
    "punch_in": "no zoom is planned: (1) the speaker's box has a source in the agent, detection-skill faces (analysis kind face_tracks, boxes without identities), but it is not "
                "wired to this pass: with two faces in the picture nothing says which one speaks (detection-skill speakers, mouth motion per face, is in the pinned contract "
                "but the agent's detection adapter runs faces / tracks / text / shots only), and it was not measured here (the engine's opencv / YuNet are not installed on "
                "the machine this was written on, and the fixtures have no face); (2) one video.punch_in range is what the Project IR and edit.punch_in take, a share of "
                "the cuts needs several; ask for one zoom yourself with edit.punch_in (+ .scale, .subject)",
    "emphasis_no_project": "needs remotion.project: a Remotion project made by the Remotion Skill's init.py and installed with npm install (the agent never makes or installs one, "
                           "and Remotion's licence is the user's to accept); with it the pass draws the numbers and names of the captions emphasised (Emphasis composition, "
                           "word times from the transcript)",
    "emphasis_ai": "the pass was switched on by the AI's reading of the brief, and a Remotion render is drawn only on the user's own word: give remotion.project yourself",
    "sfx_no_library": "no sound effect is planned: the effects are the user's own files with a declared licence (a sound-design library: sound-design library-import <file> "
                      "--library <folder> --licence <licence> --kind sfx --tags pop, and whoosh for the cuts), named with edit.youtube_pass.sfx_library=<folder>; the agent "
                      "never picks a licence for the user, and generate-sfx (EzAudio, trained on audio whose owners did not license it) asks its own confirmation before every use "
                      "and is not wired here",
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


def sfx_asked(m: Dict[str, Requirement]) -> bool:
    r = m.get(SFX_KEY)
    return r is not None and r.provenance != "DEFAULT" and _flag(r.value, SFX_KEY)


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
    if SFX_LIBRARY_KEY in m and m[SFX_LIBRARY_KEY].provenance != "DEFAULT":   # ADR-177
        if not sfx_asked(m):
            raise YoutubePassError(f"{SFX_LIBRARY_KEY} is set but sound effects are not asked ({SFX_KEY}=true or 「効果音」 in the request): refusing an ambiguous request")
        from .sfx import SfxError, library_of
        try:
            library_of({SFX_LIBRARY_KEY: m[SFX_LIBRARY_KEY].value})
        except SfxError as e:
            raise YoutubePassError(str(e)) from None
    if FILLER_KEY in m:
        _flag(m[FILLER_KEY].value, FILLER_KEY)
    if END_SCREEN_KEY in m:
        v = m[END_SCREEN_KEY].value
        if v not in _ON + _OFF + END_SCREEN_MODES:
            raise YoutubePassError(f"{END_SCREEN_KEY} must be true, false, refuse or report, got {v!r}")
    if EMPHASIS_KEY in m:
        emphasis_kinds(m[EMPHASIS_KEY].value)


def emphasis_kinds(v: Any) -> Optional[str]:
    """`edit.youtube_pass.emphasis`: None for false, else the kinds the captions' own words are searched for ("numbers,names" by default)."""
    if v in _OFF:
        return None
    if v in _ON:
        return ",".join(EMPHASIS_AUTO)
    kinds = [k.strip() for k in str(v).split(",") if k.strip()]
    if not kinds or any(k not in EMPHASIS_AUTO for k in kinds) or len(set(kinds)) != len(kinds):
        raise YoutubePassError(f"{EMPHASIS_KEY} must be false, true, numbers, names or numbers,names, got {v!r}")
    return ",".join(kinds)


def wants_emphasis(values: Dict[str, Any], raw: str = "") -> bool:
    """Whether the pass, from the user's own keys and words (before requirements exist), will draw emphasis captions: the pass is on, a Remotion project is named, no
    other composition is chosen, and the emphasis is not switched off. The planner asks it to measure the transcript's word timings."""
    on = values.get(KEY) in _ON or (KEY not in values and bool(raw) and bool(PHRASE.search(raw)))
    return bool(on and values.get("remotion.project") and "remotion.comp" not in values and emphasis_kinds(values.get(EMPHASIS_KEY, True)) is not None)


def wants_sfx(values: Dict[str, Any], raw: str = "") -> bool:
    """Whether the pass, from the user's own keys and words, will put sound effects on the cuts and numbers (ADR-177): the pass is on, sound effects are asked
    (the key or the words) and the library is named. The planner asks it to measure the transcript's word timings (the numbers' times)."""
    on = values.get(KEY) in _ON or (KEY not in values and bool(raw) and bool(PHRASE.search(raw)))
    asked = values.get(SFX_KEY) in _ON or (SFX_KEY not in values and bool(raw) and bool(SFX_PHRASE.search(raw)))
    return bool(on and asked and values.get(SFX_LIBRARY_KEY))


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
    kinds = emphasis_kinds(m[EMPHASIS_KEY].value) if EMPHASIS_KEY in m else ",".join(EMPHASIS_AUTO)
    proj = m.get("remotion.project")
    if kinds is not None and proj is not None and proj.provenance == "USER" and m[KEY].provenance == "USER" and "remotion.comp" not in m:
        why = f"{src}: the numbers and names of the captions are drawn emphasised (Remotion Skill Emphasis, at the word times the transcript measured)"
        out.append(Requirement(key="remotion.comp", value="Emphasis", provenance="USER", source=why))
        if "remotion.words" not in m:
            out.append(Requirement(key="remotion.words", value="transcript", provenance="USER", source=why))
        if not any(k in m for k in ("remotion.emphasis", "remotion.emphasis_auto")):
            out.append(Requirement(key="remotion.emphasis_auto", value=kinds, provenance="USER", source=why))
    es = end_screen_mode(m[END_SCREEN_KEY].value) if END_SCREEN_KEY in m else "refuse"
    from .finishing import parse_motion_requirements
    if es is not None and "motion.reserved_regions" not in m and parse_motion_requirements(m):   # the Skill takes reserved regions only with graphics to guard
        out.append(Requirement(key="motion.reserved_regions", value={"end_screen": True, "on_overlap": es}, provenance=m[KEY].provenance,
                               source=f"{src}: the last seconds are kept free for YouTube's end screen (motion-graphics-skill reserved region, overlaps {es})"))
    return out


def _emphasis_part(m: Dict[str, Requirement], derived: Any) -> Dict[str, Any]:
    """The emphasis-captions part (ADR-171): planned (a CONFIRM Remotion render) when the pass derived it, else why not."""
    if EMPHASIS_KEY in m and emphasis_kinds(m[EMPHASIS_KEY].value) is None:
        return {"part": "emphasis_captions", "status": "not_asked", "reason": f"{EMPHASIS_KEY}=false"}
    comp = m.get("remotion.comp")
    if comp is not None and derived("remotion.comp") is None:
        return {"part": "emphasis_captions", "status": "user_set", "reason": f"remotion.comp={comp.value} was given by the user: kept as given"
                + ("" if comp.value == "Emphasis" else "; no emphasised captions are drawn by this pass")}
    proj = m.get("remotion.project")
    if proj is None or proj.provenance == "DEFAULT":
        return {"part": "emphasis_captions", "status": "not_planned", "reason": NOT_PLANNED["emphasis_no_project"]}
    if m[KEY].provenance != "USER" or proj.provenance != "USER":
        return {"part": "emphasis_captions", "status": "not_planned", "reason": NOT_PLANNED["emphasis_ai"]}
    keys = [k for k in ("remotion.comp", "remotion.words", "remotion.emphasis_auto") if derived(k) is not None] or ["remotion.comp"]
    kinds = m["remotion.emphasis_auto"].value if "remotion.emphasis_auto" in m else "the user's words"
    installed = os.path.isfile(os.path.join(str(proj.value), "node_modules", "remotion", "package.json"))
    if not installed:
        return {"part": "emphasis_captions", "status": "blocked", "keys": keys, "reason": f"the Remotion project {os.path.basename(str(proj.value))} is not installed "
                f"(run npm install in {proj.value}, then plan again): the render is blocked until it is"}
    return {"part": "emphasis_captions", "status": "planned", "keys": keys, "reason": f"the captions' own {kinds} are drawn emphasised (Remotion Skill 0.21.0 Emphasis; the word "
            "times are the transcript's, mapped through this plan's cuts, never guessed); a CONFIRM decision: a browser render under Remotion's own licence"}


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
    out.append(_emphasis_part(m, derived))
    if sfx_asked(m):
        lib = m.get(SFX_LIBRARY_KEY)
        if lib is None or lib.provenance == "DEFAULT":
            out.append({"part": "sound_effects", "status": "not_planned", "asked": True, "reason": NOT_PLANNED["sfx_no_library"]})
        else:
            out.append({"part": "sound_effects", "status": "planned", "asked": True, "keys": [SFX_LIBRARY_KEY],
                        "reason": "sound-design-skill sfx-cues makes the cue sheet from the user's own effects (a pop at each number of the transcript, a whoosh at each cut) at times "
                                  "the plan knows (the joins of its kept ranges and the transcript's word times, never guessed); audio-production MIX_AT places them (seven to a "
                                  "call) and the mixed sound goes under the picture (audio_mux). Names are not given an effect: the Remotion Skill finds them when it renders. "
                                  "A CONFIRM decision: the library's licences are as the user declared them; the plan has no step when it has no cut and no number"})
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
    waiting = [p["part"] for p in ps if p["status"] in ("not_planned", "blocked")]
    ev = [m[KEY].id] + [m[k].id for k in REQUIREMENT_KEYS[1:] if k in m]
    ev += [r.id for r in m.values() if r.source.startswith(KEY) and r.id not in ev]
    eng.decide(subject=SUBJECT, type="KEEP",
               decision=f"YouTube editing pass: planned {', '.join(planned) or 'nothing'}" + (f"; not planned (a Skill step it needs is not there): {', '.join(waiting)}" if waiting else ""),
               reason="; ".join(f"{p['part']} [{p['status']}]: {p['reason']}" for p in ps), confidence=1.0, evidence=ev, risk="LOW", approval="AUTO", provenance="USER",
               params={"parts": ps})
