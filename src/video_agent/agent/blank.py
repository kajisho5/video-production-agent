"""A production with no source media (ADR-151 hyperframes-skill, ADR-152 the Remotion Skill; roadmap step 18): a text-only PV, an opening, a loop.

    video-agent plan --request "ネオンで、120BPM、15秒、縦型" --copy lines.txt [--music bgm.wav] [--set brand.kit=kit.json font=NotoSansJP.otf loop=true alpha=true]
      → no input file: the brief's motion slots (agent/motion_brief.py, ADR-150) and the copy → ONE TRANSFORM `video.blank_scene` (always CONFIRM) and ONE step
      → a plan whose project.kind is `blank` (like the card offload, ADR-066, it is its own plan: there is no footage to analyse, edit or measure)
      → render (after the approval): the step makes the clip, then the agent probes the file itself (the media engine's probe) against what was planned

Two engines, one plan (the user's `remotion.*` keys decide, never the agent):
- **hyperframes-skill** (default): `template style-<name>` fills a style preset (title, subtitle, colours, bpm, aspect, kit, font), the request it writes is
  stretched to the length and the copy (tools/hyperframes/retime.py: one card per copy line, boundaries on the beat grid, the beat lock moves every start to a
  beat, music as an audio layer, IN / LOOP / OUT for a loop), then `scene` and `render` (h264, or ProRes 4444 for alpha). SkillSpec `html_scene_render`
  (ADR-153: a handoff before, an adapter now).
- **the Remotion Skill** (`--set remotion.comp=Captioned|Titled remotion.project=<the user's project>`): `pipeline --blank <seconds> --size WxH`, the copy as
  the SRT / chapter cues the composition reads, music and its beat grid on request. SkillSpec `measured_motion` (ADR-093) with no input.

What is asked and what is not guessed: a missing duration, a missing style (hyperframes), a missing copy, a style the contracts do not list, a kit or a
font named without a file come back as questions (`NeedsAnswers`), and nothing is written. Every number in the plan is the user's (length, bpm, aspect,
copy, music) or a contract's (sizes, presets, codecs); the defaults the plan does use (16:9 when no shape is named, h264 when there is no alpha) say so."""
from __future__ import annotations

import csv
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from ..models import Requirement
from . import motion_brief
from .editing import EditRequirementError

PROJECT_KIND = "blank"
SUBJECT = "video.blank_scene"
STEP_ID = "step_blank_scene"
OP_ID = "op_blank_scene"
OUT_ID = "blank_scene"
HYPERFRAMES_SKILL = "html_scene_render"
REMOTION_SKILL = "measured_motion"
COPY_KEY = "copy"
MUSIC_KEY = "music"
MAX_COPY_BYTES = 65536
MAX_CARDS = 30
TITLE_MAX, SUBTITLE_MAX = 40, 60       # the style templates' own limits (`template --list`)
MIN_CARD_SECONDS = 1.0
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus")
HEADER_TITLE = ("title", "タイトル", "text", "テキスト", "見出し")
HEADER_SUBTITLE = ("subtitle", "サブタイトル", "sub", "副題", "サブ")
ASPECT_NAMES = {"16:9": "landscape", "9:16": "portrait", "1:1": "square"}   # the style templates' `aspect` choice
DEFAULT_ASPECT = "16:9"
REMOTION_KEYS = ("remotion.comp", "remotion.project", "remotion.font_file", "remotion.beats")
_CJK = re.compile(r"[぀-ヿ㐀-鿿豈-﫿ｦ-ﾟ가-힯]")


class NeedsAnswers(ValueError):
    """The plan cannot be made until these are answered (`questions`: [{slot, question, choices?, answer_with}]); nothing is written."""

    def __init__(self, questions: List[Dict[str, Any]]):
        self.questions = questions
        super().__init__("; ".join(f"{q['slot']}: {q['question']}" + (f" ({', '.join(q['choices'])})" if q.get("choices") else "") + f" -> {q['answer_with']}" for q in questions))


def _read_text(path: str, what: str) -> str:
    if not isinstance(path, str) or not os.path.isfile(path):
        raise EditRequirementError(f"{what} file not found: {path}")
    if any(part == ".." for part in path.replace("\\", "/").split("/")):
        raise EditRequirementError(f"{what} path contains '..' (traversal)")
    if os.path.getsize(path) > MAX_COPY_BYTES:
        raise EditRequirementError(f"{what} {os.path.basename(path)} is larger than {MAX_COPY_BYTES} bytes")
    with open(path, "rb") as fh:
        raw = fh.read()
    for enc in ("utf-8-sig", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise EditRequirementError(f"{what} {os.path.basename(path)} is not UTF-8 (or Shift_JIS) text")


def read_copy(path: str) -> List[Dict[str, str]]:
    """The copy: a text file (one card per non-empty line; a tab splits a subtitle off) or a CSV (title[,subtitle], with or without a header row)."""
    text = _read_text(path, "copy")
    rows: List[Tuple[str, str]] = []
    if path.lower().endswith(".csv"):
        table = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
        if not table:
            raise EditRequirementError(f"copy {os.path.basename(path)} has no rows")
        head = [c.strip().lower() for c in table[0]]
        ti = next((i for i, c in enumerate(head) if c in HEADER_TITLE), None)
        if ti is not None:
            si = next((i for i, c in enumerate(head) if c in HEADER_SUBTITLE), None)
            table = table[1:]
        else:
            ti, si = 0, 1 if len(table[0]) > 1 else None
        for r in table:
            rows.append((r[ti].strip() if ti < len(r) else "", r[si].strip() if si is not None and si < len(r) else ""))
    else:
        for line in text.splitlines():
            if not line.strip():
                continue
            t, _, sub = line.partition("\t")
            rows.append((t.strip(), sub.strip()))
    cards = [{"title": t, **({"subtitle": s} if s else {})} for t, s in rows if t]
    if not cards:
        raise EditRequirementError(f"copy {os.path.basename(path)} has no text")
    if len(cards) > MAX_CARDS:
        raise EditRequirementError(f"copy has {len(cards)} cards; at most {MAX_CARDS}")
    for i, c in enumerate(cards, 1):
        if len(c["title"]) > TITLE_MAX or len(c.get("subtitle", "")) > SUBTITLE_MAX or "\x00" in c["title"] + c.get("subtitle", ""):
            raise EditRequirementError(f"copy card {i}: a title is at most {TITLE_MAX} characters and a subtitle {SUBTITLE_MAX} (the style layouts' own limits)")
    return cards


def has_cjk(cards: List[Dict[str, str]]) -> bool:
    return any(_CJK.search(c["title"] + c.get("subtitle", "")) for c in cards)


def _music(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    if not isinstance(path, str) or not os.path.isfile(path):
        raise EditRequirementError(f"music file not found: {path}")
    if os.path.splitext(path)[1].lower() not in AUDIO_EXTENSIONS:
        raise EditRequirementError(f"music must be one of {', '.join(AUDIO_EXTENSIONS)}")
    return os.path.abspath(path)


def engine_of(values: Dict[str, Any]) -> str:
    return "remotion" if any(k.startswith("remotion.") for k in values) else "hyperframes"


def parse_blank(values: Dict[str, Any], copy_path: Optional[str], music_path: Optional[str]) -> Dict[str, Any]:
    """The checked spec of a blank production: {engine, duration, aspect, size, style?, bpm?, loop, alpha, kit?, font?, music?, cards, codec, expected, defaults,
    warnings} or NeedsAnswers / EditRequirementError. The values are `--set` keys (brief keys already merged by the caller); each is checked against the
    contract of the engine that will make the clip."""
    values = dict(values or {})
    engine = engine_of(values)
    questions = motion_brief.questions_for(values, True, bool(copy_path), engine)
    if questions:
        raise NeedsAnswers(questions)
    slots = motion_brief.parse_slots(values, engine)
    style = motion_brief.parse_style(values, engine)
    music = _music(music_path)
    motion_brief.check_conflicts(slots, engine, music is not None)
    cards = read_copy(copy_path)
    defaults: List[str] = []
    aspect = slots.get("aspect")
    if aspect is None:
        aspect = DEFAULT_ASPECT
        defaults.append(f"aspect {DEFAULT_ASPECT} (none named: the renderers' own default shape)")
    width, height = motion_brief.ASPECT_SIZES[aspect]
    duration = float(slots["duration"])
    warnings: List[str] = []
    n = len(cards)
    if duration / n < MIN_CARD_SECONDS:
        raise EditRequirementError(f"{n} cards in {duration:g} s leave less than {MIN_CARD_SECONDS:g} s a card: give fewer lines or a longer length")
    spec: Dict[str, Any] = {"engine": engine, "duration": duration, "aspect": aspect, "width": width, "height": height, "loop": bool(slots.get("loop")),
                            "alpha": bool(slots.get("alpha")), "cards": cards, "defaults": defaults}
    if slots.get("kit"):
        spec["kit"] = slots["kit"]
    if slots.get("font"):
        spec["font"] = slots["font"]
    if music:
        spec["music"] = music
    if "bpm" in slots:
        spec["bpm"] = slots["bpm"]
    if spec["loop"]:
        warnings.append("loop: hyperframes-skill refuses a style whose layers animate inside the loop and measures the seam when it renders; not every style can loop "
                        "(measured with 0.15.0: wafu and corporate do), and its reason is the failure's reason")
    if has_cjk(cards) and not slots.get("font") and not slots.get("kit"):
        warnings.append("the copy has Japanese / CJK text and no font file was given (--set font=<.otf / .ttf / .woff2>): the machine's own fonts draw it, which may differ "
                        "from the Japanese glyph forms you mean")
    if engine == "hyperframes":
        for k in values:
            if k.startswith("remotion."):
                raise EditRequirementError(f"{k} belongs to a Remotion production")
        spec.update(style=style, template=f"style-{style}", codec="prores" if spec["alpha"] else "h264")
        tv: Dict[str, Any] = {"title": cards[0]["title"], "aspect": ASPECT_NAMES[aspect]}
        if cards[0].get("subtitle"):
            tv["subtitle"] = cards[0]["subtitle"]
        if "bpm" in slots:
            tv["bpm"] = slots["bpm"]
        if spec["alpha"]:
            tv["background"] = "transparent"
        spec["values"] = tv
        if "bpm" not in slots:
            defaults.append("bpm: the style template's own tempo (none named)")
    else:
        spec.update(_remotion_part(values, slots, aspect))
        spec["style"] = style
        spec["codec"] = "h264"
    spec["expected"] = {"width": width, "height": height, "duration": duration, "codec": spec["codec"], "alpha": spec["alpha"], "audio": music is not None}
    spec["warnings"] = warnings
    return spec


def _remotion_part(values: Dict[str, Any], slots: Dict[str, Any], aspect: str) -> Dict[str, Any]:
    unknown = sorted(k for k in values if k.startswith("remotion.") and k not in REMOTION_KEYS)
    if unknown:
        raise EditRequirementError(f"{', '.join(unknown)}: with no source media the captions come from the copy; known for a blank production: {', '.join(REMOTION_KEYS)}")
    from ..tools.remotion.adapter import BLANK_COMPOSITIONS
    comp, project = values.get("remotion.comp"), values.get("remotion.project")
    if comp not in BLANK_COMPOSITIONS:
        raise EditRequirementError(f"remotion.comp must be one of {', '.join(BLANK_COMPOSITIONS)} for a production with no source media (the copy is its captions or its chapter cards), got {comp!r}")
    if not isinstance(project, str) or not os.path.isfile(os.path.join(project, "package.json")):
        raise EditRequirementError("remotion.project must name a Remotion project made by the Remotion Skill's init.py (a folder with package.json); the agent never creates one or runs npm install")
    out: Dict[str, Any] = {"comp": comp, "project": os.path.abspath(project), "size": "%dx%d" % motion_brief.ASPECT_SIZES[aspect]}
    if values.get("remotion.font_file") is not None:
        out["font_file"] = motion_brief._file(values["remotion.font_file"], "remotion.font_file", motion_brief.FONT_EXTENSIONS)
    if values.get("remotion.beats") is not None:
        v = values["remotion.beats"]
        v = v.strip().lower() if isinstance(v, str) else v
        out["beats"] = v in (True, "true", "yes", "on", "1")
    if slots.get("font") and "font_file" not in out:
        out["font_file"] = slots["font"]
    if slots.get("kit"):
        raise EditRequirementError("brand.kit: hyperframes-skill's template takes a brand kit; the Remotion Skill's pipeline takes a brand.json (not planned here)")
    if slots.get("bpm"):
        raise EditRequirementError("motion.bpm: the beat grid of a Remotion blank production is measured from its music (remotion.beats=true); a tempo is not an argument of the pipeline")
    return out


def describe(spec: Dict[str, Any]) -> str:
    eng = "hyperframes-skill" if spec["engine"] == "hyperframes" else f"the Remotion Skill ({spec['comp']})"
    what = [f"{spec['duration']:g} s", f"{spec['aspect']} ({spec['width']}x{spec['height']})"]
    if spec.get("style"):
        what.append(f"style {spec['style']}")
    if spec.get("bpm"):
        what.append(f"{spec['bpm']:g} BPM")
    what += [x for x, on in (("loop", spec["loop"]), ("alpha", spec["alpha"])) if on]
    if spec.get("music"):
        what.append(f"music {os.path.basename(spec['music'])}")
    return f"{', '.join(what)}; {len(spec['cards'])} card(s) of copy; {eng}"


def step_params(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The step's params (the plan's record of what will run): the spec without the copy's text beyond its length (the cards are in the op)."""
    p = {k: v for k, v in spec.items() if k not in ("cards", "warnings", "defaults", "values")}
    p["cards"] = len(spec["cards"])
    return p


def op_args(spec: Dict[str, Any], output: str = OUT_ID) -> Dict[str, Any]:
    """The tool call of the step: what the adapter's `blank` object takes, nothing else."""
    if spec["engine"] == "hyperframes":
        b = {"template": spec["template"], "values": spec["values"], "duration": spec["duration"], "cards": spec["cards"], "loop": spec["loop"], "alpha": spec["alpha"],
             "codec": spec["codec"], "width": spec["width"], "height": spec["height"]}
        for k in ("bpm", "music", "kit", "font"):
            if spec.get(k) is not None:
                b[k] = spec[k]
        return {"blank": b, "output": output}
    b = {"comp": spec["comp"], "project": spec["project"], "duration": spec["duration"], "size": spec["size"], "cards": spec["cards"]}
    for k in ("music", "beats", "style", "font_file"):
        if spec.get(k) is not None:
            b[k] = spec[k]
    return {"blank": b, "output": output}


def problems(spec: Dict[str, Any]) -> List[str]:
    """What the validator checks of the recorded spec (a plan edited by hand is refused, not repaired)."""
    errs: List[str] = []
    if spec.get("engine") not in ("hyperframes", "remotion"):
        errs.append(f"{SUBJECT}: engine must be hyperframes or remotion")
    if not isinstance(spec.get("duration"), (int, float)) or not 1 <= float(spec["duration"]) <= 600:
        errs.append(f"{SUBJECT}: duration must be 1-600 seconds")
    if not isinstance(spec.get("width"), int) or not isinstance(spec.get("height"), int) or spec.get("aspect") not in motion_brief.ASPECT_SIZES \
            or motion_brief.ASPECT_SIZES[spec["aspect"]] != (spec.get("width"), spec.get("height")):
        errs.append(f"{SUBJECT}: width x height is not the size of aspect {spec.get('aspect')!r}")
    ex = spec.get("expected") or {}
    if not isinstance(spec.get("cards"), (int, list)) or not spec.get("cards"):
        errs.append(f"{SUBJECT}: needs the copy's cards")
    if spec.get("alpha") and spec.get("engine") != "hyperframes":
        errs.append(f"{SUBJECT}: alpha is hyperframes-skill's")
    if spec.get("loop") and (spec.get("engine") != "hyperframes" or spec.get("music")):
        errs.append(f"{SUBJECT}: a loop is hyperframes-skill's, without music")
    for k in ("width", "height", "duration", "codec"):
        if k in ex and ex[k] != spec.get({"width": "width", "height": "height", "duration": "duration", "codec": "codec"}[k]):
            errs.append(f"{SUBJECT}: expected.{k} differs from the plan's {k}")
    return errs


def verify_probe(spec: Dict[str, Any], facts: Dict[str, Any]) -> List[str]:
    """The agent's own check of the file the step made, against what was planned: the probe's video stream (size, duration, codec, alpha pixel format) and
    the audio stream when music was asked. Empty: the file is what the plan said."""
    ex, why = spec["expected"], []
    v = facts.get("video") if isinstance(facts.get("video"), dict) else None
    if not v:
        return ["the file has no video stream"]
    if (int(v.get("width") or 0), int(v.get("height") or 0)) != (ex["width"], ex["height"]):
        why.append(f"size {v.get('width')}x{v.get('height')} is not the planned {ex['width']}x{ex['height']}")
    got = float(facts.get("duration") or v.get("duration") or 0)
    tol = max(0.1, 2.0 / float(v.get("fps") or 30))
    if abs(got - ex["duration"]) > tol:
        why.append(f"duration {got:.3f} s is not the planned {ex['duration']:g} s (tolerance {tol:.3f} s)")
    names = {"h264": ("h264",), "prores": ("prores",), "vp9": ("vp9",)}[ex["codec"]]
    if str(v.get("codec")) not in names:
        why.append(f"video codec {v.get('codec')!r} is not the planned {ex['codec']}")
    pix = str(v.get("pix_fmt") or "")
    has_alpha = any(a in pix for a in ("yuva", "rgba", "argb", "bgra", "gbra", "ya8", "ya16"))
    if ex["alpha"] and not has_alpha:
        why.append(f"pixel format {pix!r} has no alpha plane although alpha was asked for")
    if not ex["alpha"] and has_alpha:
        why.append(f"pixel format {pix!r} has an alpha plane although none was asked for")
    if ex["audio"] and not facts.get("audio"):
        why.append("music was asked for but the file has no audio stream")
    if not ex["audio"] and facts.get("audio"):
        why.append("the file has an audio stream although no music was asked for")
    return why
