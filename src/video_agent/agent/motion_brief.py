"""Motion brief slots (ADR-150; roadmap step 19): the typed slots of a production with no source media, read from a brief and checked against
what the renderers' own contracts publish.

    motion.style      a style preset name the renderer lists (hyperframes-skill: the `template` tool's style presets; the Remotion Skill:
                      `pipeline --style`'s enum). With footage, `motion.style` stays motion-graphics-skill's preset (ADR-102).
    motion.duration   seconds, 1-600 (no default: a missing duration is a question)
    motion.bpm        beats per minute, 60-180 (the style templates' range); hyperframes-skill locks every layer start to the beat grid
    aspect            9:16 (1080x1920), 1:1 (1080x1080), 16:9 (1920x1080); the Remotion Skill's `--aspect` enum adds 4:5 (1080x1350) and 4:3 (1440x1080)
    loop              a loopable clip: hyperframes-skill's IN / LOOP / OUT segments, the seam measured (no music: an audio layer cannot loop)
    alpha             a clip with an alpha channel (ProRes 4444, straight alpha): hyperframes-skill only
    brand.kit         a brand kit file (Velisa kit@1 / brand.json): a file path, so `--set` only, never a brief's
    font              a font file (.otf / .ttf / .woff2): a file path, so `--set` only, never a brief's

The slots are `--set` keys that plan a production with no source media (`video-agent plan` with no input, ADR-151); with footage they are refused
with the reason (the same ideas there are `edit.fit`, `motion.layer` and the delivery presets). A value the contract does not list is refused with
the accepted ones, and what the brief does not say (a duration, a style the contract does not know, a kit or a font named without its file) is a
question back, never a guess."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .editing import EditRequirementError

STYLE_KEY = "motion.style"
SLOT_KEYS = ("motion.duration", "motion.bpm", "aspect", "loop", "alpha", "brand.kit", "font")
PATH_SLOT_KEYS = ("brand.kit", "font")
PREFIXES = ("aspect", "loop", "alpha", "brand.", "font")      # the namespaces REQUIREMENT_PREFIXES gains: only the exact slot keys are known in them
BRIEF_SLOT_KEYS = (STYLE_KEY, "motion.duration", "motion.bpm", "aspect", "loop", "alpha")   # what a brief of a production with no media may yield
DURATION_RANGE = (1.0, 600.0)
BPM_RANGE = (60.0, 180.0)
FONT_EXTENSIONS = (".otf", ".ttf", ".woff2")
KIT_EXTENSIONS = (".json",)
# frame sizes of the aspects (the roadmap: 縦型 -> 9:16 1080x1920, 正方形 -> 1:1); hyperframes-skill's style templates take landscape / portrait /
# square (their `aspect` choice), the Remotion Skill's pipeline takes its `--aspect` enum (read from the pinned contract below)
ASPECT_SIZES: Dict[str, Tuple[int, int]] = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "4:3": (1440, 1080)}
HYPERFRAMES_ASPECTS = ("16:9", "9:16", "1:1")
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")
_STYLE_PRESETS_RE = re.compile(r"style presets:\s*([a-z0-9, -]+)")

# a style named in the brief's own words → the preset the contracts publish (a word that is not a preset is a question, never the nearest one)
STYLE_WORDS: Dict[str, str] = {"neon": "neon", "ネオン": "neon", "minimal": "minimal", "ミニマル": "minimal", "シンプル": "minimal", "swiss": "swiss", "スイス": "swiss",
                               "glitch": "glitch", "グリッチ": "glitch", "corporate": "corporate", "コーポレート": "corporate", "企業": "corporate",
                               "wafu": "wafu", "和風": "wafu", "和": "wafu", "news": "news", "ニュース": "news"}


def hyperframes_styles() -> Tuple[str, ...]:
    """The style presets hyperframes-skill's `template` tool lists in its pinned contract (`style presets: style-swiss, style-minimal, ...`)."""
    from ..tools.hyperframes.adapter import TOOL_RENDER, _tool, pinned_contract  # noqa: F401
    desc = str(_tool(pinned_contract(), "hyperframes-skill/template").get("description") or "")
    m = _STYLE_PRESETS_RE.search(desc)
    names = [x.strip() for x in (m.group(1) if m else "").split(",")]
    return tuple(n[len("style-"):] for n in names if n.startswith("style-") and len(n) > len("style-"))


def _remotion_prop(name: str) -> Dict[str, Any]:
    from ..tools.remotion.adapter import pinned_contract
    tool = next((t for t in pinned_contract().get("tools") or [] if isinstance(t, dict) and t.get("name") == "pipeline"), {})
    return ((tool.get("inputSchema") or {}).get("properties") or {}).get(name) or {}


def remotion_styles() -> Tuple[str, ...]:
    return tuple(str(x) for x in _remotion_prop("style").get("enum") or ())


def remotion_aspects() -> Tuple[str, ...]:
    return tuple(a for a in (_remotion_prop("aspect").get("enum") or ()) if a in ASPECT_SIZES)


def published(engine: Optional[str] = None) -> Dict[str, Any]:
    """The values the renderer contracts publish: {engine: {styles, aspects}} (both engines when `engine` is None; the union is what a brief may name)."""
    both = {"hyperframes": {"styles": hyperframes_styles(), "aspects": HYPERFRAMES_ASPECTS},
            "remotion": {"styles": remotion_styles(), "aspects": remotion_aspects()}}
    return both[engine] if engine else both


def union(kind: str) -> Tuple[str, ...]:
    out: List[str] = []
    for e in published().values():
        out += [x for x in e[kind] if x not in out]
    return tuple(out)


def _num(v: Any, key: str, lo: float, hi: float, unit: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise EditRequirementError(f"{key} must be a number of {unit} from {lo:g} to {hi:g}, got {v!r}")
    try:
        x = float(v)
    except ValueError:
        raise EditRequirementError(f"{key} must be a number of {unit} from {lo:g} to {hi:g}, got {v!r}")
    if not lo <= x <= hi:
        raise EditRequirementError(f"{key} must be from {lo:g} to {hi:g} {unit}, got {x:g}")
    return x


def _switch(v: Any, key: str) -> bool:
    s = v.strip().lower() if isinstance(v, str) else v
    if s in _ON:
        return True
    if s in _OFF:
        return False
    raise EditRequirementError(f"{key} is a switch (true / false), got {v!r}")


def _file(v: Any, key: str, exts: Tuple[str, ...]) -> str:
    if not isinstance(v, str) or not v.strip() or "\n" in v or "\x00" in v:
        raise EditRequirementError(f"{key} must be a file path")
    if any(part == ".." for part in v.replace("\\", "/").split("/")):
        raise EditRequirementError(f"{key} path contains '..' (traversal)")
    if os.path.splitext(v)[1].lower() not in exts:
        raise EditRequirementError(f"{key} must be one of {', '.join(exts)}")
    if not os.path.isfile(v):
        raise EditRequirementError(f"{key} file not found: {v}")
    return os.path.abspath(v)


def slots_given(values: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in (values or {}).items() if v is not None and (k in SLOT_KEYS or k.startswith(PREFIXES))}


def unknown_slot_keys(values: Dict[str, Any]) -> List[str]:
    return sorted(k for k in slots_given(values) if k not in SLOT_KEYS)


def refuse_with_footage(values: Dict[str, Any]) -> None:
    """The slots plan a production with no source media; with footage the same ideas have their own keys."""
    given = sorted(k for k in slots_given(values) if k in SLOT_KEYS or k in unknown_slot_keys(values))
    if not given:
        return
    raise EditRequirementError(
        f"{', '.join(given)}: these slots plan a production with no source media (plan with no input file, ADR-151). With footage the programme keeps its own "
        "length and frame: use edit.fit / edit.fill for the shape, motion.layer for an animated layer, and the delivery presets")


def parse_slots(values: Dict[str, Any], engine: Optional[str] = None) -> Dict[str, Any]:
    """The checked slots {duration?, bpm?, aspect?, loop?, alpha?, kit?, font?, style?} of a production with no source media; EditRequirementError
    names the accepted values of whatever is refused. `engine` (hyperframes / remotion) narrows style and aspect to that renderer's contract."""
    given = slots_given(values)
    unk = unknown_slot_keys(values)
    if unk:
        raise EditRequirementError(f"unknown requirement key(s): {', '.join(unk)}; known slots: {', '.join(SLOT_KEYS)}")
    out: Dict[str, Any] = {}
    if "motion.duration" in given:
        out["duration"] = _num(given["motion.duration"], "motion.duration", *DURATION_RANGE, "seconds")
    if "motion.bpm" in given:
        out["bpm"] = _num(given["motion.bpm"], "motion.bpm", *BPM_RANGE, "BPM")
    if "aspect" in given:
        a = given["aspect"]
        ok = published(engine)["aspects"] if engine else union("aspects")
        if not isinstance(a, str) or a not in ok:
            raise EditRequirementError(f"aspect must be one of {', '.join(ok)}" + (f" ({engine}'s contract)" if engine else " (the renderers' contracts)") + f", got {a!r}")
        out["aspect"] = a
    for k in ("loop", "alpha"):
        if k in given:
            out[k] = _switch(given[k], k)
    if "brand.kit" in given:
        out["kit"] = _file(given["brand.kit"], "brand.kit", KIT_EXTENSIONS)
    if "font" in given:
        out["font"] = _file(given["font"], "font", FONT_EXTENSIONS)
    return out


def parse_style(values: Dict[str, Any], engine: Optional[str] = None) -> Optional[str]:
    v = (values or {}).get(STYLE_KEY)
    if v is None:
        return None
    ok = published(engine)["styles"] if engine else union("styles")
    if not isinstance(v, str) or v.strip().lower() not in ok:
        raise EditRequirementError(f"{STYLE_KEY} must be one of {', '.join(ok)}" + (f" ({engine}'s contract)" if engine else " (the renderers' contracts)") + f", got {v!r}")
    return v.strip().lower()


def check_blank(values: Dict[str, Any], engine: Optional[str] = None) -> Dict[str, Any]:
    """The `--set` gate of a production with no source media: the slots and the style, each against the renderer's contract."""
    out = parse_slots(values, engine)
    st = parse_style(values, engine)
    if st is not None:
        out["style"] = st
    return out


def check_conflicts(slots: Dict[str, Any], engine: str, music: bool) -> None:
    """Combinations the renderers cannot make, refused with the reason."""
    if slots.get("alpha") and engine != "hyperframes":
        raise EditRequirementError("alpha: the Remotion Skill's pipeline draws on an opaque background and delivers an h264 file; a clip with alpha is "
                                   "hyperframes-skill's (ProRes 4444): leave out remotion.comp, or drop alpha")
    if slots.get("loop") and engine != "hyperframes":
        raise EditRequirementError("loop: the loop seam is hyperframes-skill's (render --segments measures it); the Remotion Skill has no loop")
    if slots.get("loop") and music:
        raise EditRequirementError("loop with music: hyperframes-skill's audio layer cannot play through a seamless loop segment; give a loop or music, not both")


def questions_for(values: Dict[str, Any], blank: bool, copy_given: bool, engine: Optional[str] = None) -> List[Dict[str, Any]]:
    """What a plan with no source media cannot do without: each is a question back (what to answer it with), never a guess."""
    if not blank:
        return []
    qs: List[Dict[str, Any]] = []
    if (values or {}).get("motion.duration") is None:
        qs.append({"slot": "motion.duration", "question": "How many seconds long is it?", "answer_with": "--set motion.duration=<seconds> (%g-%g)" % DURATION_RANGE})
    if engine != "remotion" and (values or {}).get(STYLE_KEY) is None:
        qs.append({"slot": STYLE_KEY, "question": "Which style?", "choices": list(hyperframes_styles()), "answer_with": "--set motion.style=<one of the choices>"})
    if not copy_given:
        qs.append({"slot": "copy", "question": "What text is on screen?", "answer_with": "--copy <lines.txt | rows.csv> (one line per card; a CSV has title[,subtitle])"})
    return qs


# ---- the brief's words (rule-based reading; blank mode of agent/brief.py) -------------------------------------------------------------------------
_BPM = [re.compile(r"(\d+(?:\.\d+)?)\s*(?:bpm|ビーピーエム)", re.I), re.compile(r"\bbpm\s*[:=]?\s*(\d+(?:\.\d+)?)", re.I), re.compile(r"テンポ\s*[:=]?\s*(\d+(?:\.\d+)?)")]
_LOOP = re.compile(r"\b(?:seamless(?:ly)?\s+)?loop(?:ed|ing|able)?\b|ループ", re.I)
_NO_LOOP = re.compile(r"\b(?:no|without|non)[- ]loop|ループ\s*(?:なし|無し|しない|不要)", re.I)
_ALPHA = re.compile(r"\balpha\b|\btransparent\b|\btransparency\b|透過|透明背景|アルファ|背景なし", re.I)
_NO_ALPHA = re.compile(r"\b(?:no|without)\s+(?:alpha|transparen\w*)|透過\s*(?:なし|無し|しない|不要)", re.I)
_KIT = re.compile(r"\bbrand[- ]?kit\b|ブランドキット|\bkit\b", re.I)
_FONT = re.compile(r"\bfont\b|フォント|書体", re.I)
_STYLE_NAMED = [re.compile(r"(?P<w>[A-Za-z][A-Za-z-]{2,20})\s*[- ]?(?:style|look|vibe)\b", re.I), re.compile(r"\bstyle\s*[:=]?\s*(?P<w>[A-Za-z][A-Za-z-]{2,20})", re.I),
                re.compile(r"(?P<w>[ァ-ヶー一-龥々]{1,10})\s*(?:風|スタイル|調|系|っぽい)")]


def _style_of(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """(preset, phrase, unknown word): a style word of the table found in the text, or the word the brief calls a style that the table does not know."""
    low = text.lower()
    for word in sorted(STYLE_WORDS, key=len, reverse=True):
        w = word.lower()
        if re.fullmatch(r"[a-z]+", w):
            m = re.search(r"\b" + re.escape(w) + r"\b", low)
        else:
            m = re.search(re.escape(w), text) if len(w) > 1 else re.search(r"(?<![ぁ-んァ-ヶー一-龥])和(?:風|の|テイスト)", text)
        if m:
            return STYLE_WORDS[word], m.group(0), None
    for rx in _STYLE_NAMED:
        m = rx.search(text)
        if m and m.group("w").lower() not in ("the", "this", "that", "any", "a", "my", "your", "our", "same", "visual", "art", "text", "video", "font", "caption"):
            return None, m.group(0), m.group("w")
    return None, None, None


def read_brief_slots(text: str, duration_candidates: List[Tuple[str, float]], aspect: Optional[Tuple[str, str]], aspect_conflict: Optional[str]
                     ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The rule-based reading of a production-with-no-media brief: (candidates [{key, value, phrase}], unmapped [{phrase, reason}], questions).
    Only unambiguous phrases. `text` is NFKC-normalised by the caller, who also found the duration and aspect matches (agent/brief.py's own readers)."""
    out: List[Dict[str, Any]] = []
    unmapped: List[Dict[str, Any]] = []
    qs: List[Dict[str, Any]] = []
    secs = sorted({round(s, 3) for _, s in duration_candidates})
    if len(secs) == 1:
        out.append({"key": "motion.duration", "value": int(secs[0]) if secs[0] == int(secs[0]) else secs[0], "phrase": duration_candidates[0][0].strip()})
    elif len(secs) > 1:
        phrases = ", ".join(p.strip() for p, _ in duration_candidates)
        unmapped.append({"phrase": phrases, "reason": f"several lengths named ({', '.join('%g' % s for s in secs)} s): not guessed"})
        qs.append({"slot": "motion.duration", "question": f"Which length: {', '.join('%g s' % s for s in secs)}?", "answer_with": "--set motion.duration=<seconds>"})
    if aspect:
        out.append({"key": "aspect", "value": aspect[0], "phrase": aspect[1]})
    elif aspect_conflict:
        qs.append({"slot": "aspect", "question": aspect_conflict, "choices": list(union("aspects")), "answer_with": "--set aspect=<ratio>"})
    for rx in _BPM:
        m = rx.search(text)
        if m:
            n = float(m.group(1))
            out.append({"key": "motion.bpm", "value": int(n) if n == int(n) else n, "phrase": m.group(0).strip()})
            break
    preset, phrase, unknown = _style_of(text)
    if preset is not None:
        out.append({"key": STYLE_KEY, "value": preset, "phrase": phrase})
    elif unknown is not None:
        qs.append({"slot": STYLE_KEY, "phrase": phrase, "question": f"\u201c{unknown}\u201d is not a style the renderers publish. Which one?", "choices": list(union("styles")),
                   "answer_with": "--set motion.style=<one of the choices>"})
    loop, no_loop = _LOOP.search(text), _NO_LOOP.search(text)
    if loop and not no_loop:
        out.append({"key": "loop", "value": True, "phrase": loop.group(0)})
    alpha, no_alpha = _ALPHA.search(text), _NO_ALPHA.search(text)
    if alpha and not no_alpha:
        out.append({"key": "alpha", "value": True, "phrase": alpha.group(0)})
    for rx, slot, what in ((_KIT, "brand.kit", "brand kit"), (_FONT, "font", "font")):
        m = rx.search(text)
        if m:
            qs.append({"slot": slot, "phrase": m.group(0), "question": f"Which {what} file? A brief never names a file: give it with --set.",
                       "answer_with": f"--set {slot}=<path{'.json' if slot == 'brand.kit' else ' to a .otf / .ttf / .woff2'}>"})
    return out, unmapped, qs


def questions_of_refused(refused: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A slot value the brief named and the contracts do not list (an AI's reading, or a style word such as `news`) is a question with the accepted
    values, not an error and not the nearest value."""
    out: List[Dict[str, Any]] = []
    for r in refused:
        key = r.get("key")
        if key not in BRIEF_SLOT_KEYS:
            continue
        choices = list(union("styles") if key == STYLE_KEY else union("aspects") if key == "aspect" else ())
        out.append({"slot": key, "phrase": r.get("phrase", ""), "question": f"{key}={json.dumps(r.get('value'), ensure_ascii=False)}: {r.get('reason')}",
                    **({"choices": choices} if choices else {}), "answer_with": f"--set {key}=<value>"})
    return out
