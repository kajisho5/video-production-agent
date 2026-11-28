"""The scene request of a production with no source media (ADR-151): a style template's request (hyperframes-skill `template style-<name>`, 4 s, one
title and one subtitle) stretched to the length the user asked for and given the copy as one card per slot.

The template's layout is kept as it is ("only the values change; the layout is the template's"): the layers that run to the template's end now run to
the new end, the title and subtitle layers are copied once per card, the card boundaries lie on the beat grid, and the beat lock (the request's own
`beat`) then moves every start to a beat. An audio layer is added for music. Nothing is invented: every number here is the user's (duration, bpm, the
cards, the music) or the template's (offsets inside a card, transitions). A request this cannot be applied to (no title layer, a card too short for
its transition) is a ValueError that says why; the Skill's own `scene` then checks the result and refuses what it cannot lay out."""
from __future__ import annotations

import copy
import math
from fractions import Fraction
from math import gcd, lcm
from typing import Any, Dict, List, Optional

MIN_CARD_SECONDS = 1.0
AUDIO_FADE_IN = 0.5
AUDIO_FADE_OUT = 1.0
EPS = 1e-6


def _r(x: float) -> float:
    return round(float(x), 6)


def _text_layer(layers: List[Dict[str, Any]], lid: str) -> Optional[Dict[str, Any]]:
    return next((l for l in layers if isinstance(l, dict) and l.get("type") == "text" and l.get("id") == lid), None)


def card_bounds(duration: float, n: int, bpm: Optional[float]) -> List[float]:
    """n + 1 boundaries from 0 to `duration`: equal shares, each inner boundary moved to the nearest beat when a tempo is known (so a card starts on a
    beat). The first is 0 and the last the duration itself."""
    if n < 1:
        raise ValueError("at least one card")
    share = duration / n
    step = 60.0 / bpm if bpm else None
    out = [0.0]
    for k in range(1, n):
        b = k * share
        if step:
            b = round(b / step) * step
        out.append(_r(b))
    out.append(_r(duration))
    for a, b in zip(out, out[1:]):
        if b - a < MIN_CARD_SECONDS:
            raise ValueError(f"{n} cards in {duration:g} s leave a card of {b - a:.2f} s (less than {MIN_CARD_SECONDS:g} s): give fewer lines or a longer length")
    return out


def retime_request(req: Dict[str, Any], duration: float, cards: List[Dict[str, str]], bpm: Optional[float] = None, music: Optional[str] = None,
                   music_seconds: Optional[float] = None, segments: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """The template's request for `duration` seconds with `cards` ([{title, subtitle?}]); `bpm` is the tempo of the request's beat lock (read from
    the request when not given)."""
    out = copy.deepcopy(req)
    layers = out.get("layers")
    if not isinstance(layers, list):
        raise ValueError("the template's request has no layers")
    t0 = float(out.get("duration") or 0)
    if t0 <= 0:
        raise ValueError("the template's request has no numeric duration")
    title, sub = _text_layer(layers, "title"), _text_layer(layers, "subtitle")
    if title is None:
        raise ValueError("the template has no title layer to carry the copy")
    beat = out.get("beat") if isinstance(out.get("beat"), dict) else {}
    tempo = float(bpm) if bpm else (float(beat["bpm"]) if isinstance(beat.get("bpm"), (int, float)) else None)
    if bpm and isinstance(out.get("beat"), dict):
        out["beat"]["bpm"] = float(bpm) if float(bpm) != int(bpm) else int(bpm)
    bounds = card_bounds(duration, len(cards), tempo)
    out["duration"] = _r(duration) if duration != int(duration) else int(duration)
    decor = [l for l in layers if l is not title and l is not sub]
    for l in decor:   # a layer that ran to the template's end runs to the new end; one that ended earlier keeps its own end
        if float(l.get("start") or 0) + float(l.get("duration") or 0) >= t0 - EPS:
            l["duration"] = _r(duration - float(l.get("start") or 0))
    t_off = float(title.get("start") or 0)
    s_off = float(sub.get("start") or 0) if sub is not None else 0.0
    copies: List[Dict[str, Any]] = []
    for k, card in enumerate(cards):
        a, b = bounds[k], bounds[k + 1]
        slot = b - a
        for proto, off, text, tag in ((title, t_off, card.get("title"), "title"), (sub, s_off, card.get("subtitle"), "subtitle")):
            if proto is None or not text:
                continue
            start = a + min(off, 0.4 * slot) if k else a + off
            if b - start < 0.4:
                raise ValueError(f"card {k + 1} ({tag}) has {b - start:.2f} s on screen: give fewer lines or a longer length")
            l = copy.deepcopy(proto)
            l["id"] = tag if len(cards) == 1 else f"{tag}_{k + 1}"
            l["text"] = text
            l["start"] = _r(start)
            l["duration"] = _r(b - start)
            copies.append(l)
    out["layers"] = decor + copies
    if music:
        play = min(duration, music_seconds) if music_seconds else duration
        out["layers"].append({"type": "audio", "id": "music", "start": 0, "duration": _r(play), "src": music, "volume": 1,
                              "fade_in": AUDIO_FADE_IN, "fade_out": min(AUDIO_FADE_OUT, play / 2)})
    if segments:
        out["segments"] = {k: float(segments[k]) for k in ("in", "loop", "out")}
    return out


def _units(layer: Dict[str, Any], kind: str) -> int:
    text = str(layer.get("text") or "")
    if kind == "words":
        return max(1, len(text.split()))
    if kind == "chars":
        return max(1, len("".join(text.split())))
    return max(1, text.count("\n") + 1)


def intro_seconds(req: Dict[str, Any], bpm: Optional[float] = None) -> float:
    """When every layer has started and finished entering (the Skill's loop segment may contain neither a start nor an entry transition): each
    layer's start plus its transition_in, a unit transition (words / chars / lines) counting its stagger rounded to whole beats (at least one) as the
    beat lock does. Words are counted at spaces, so a language without them is an estimate: the Skill's own refusal then names the layer."""
    fps = float(req.get("fps") or 30)
    tempo = bpm or ((req.get("beat") or {}).get("bpm") if isinstance(req.get("beat"), dict) else None)
    beat = 60.0 / float(tempo) if tempo else None
    end = 0.0
    for l in req.get("layers") or []:
        if not isinstance(l, dict):
            continue
        end = max(end, float(l.get("start") or 0))
        t = l.get("transition_in")
        if not isinstance(t, dict):
            continue
        span = float(t.get("duration") or 0)
        if t.get("type") in ("words", "chars", "lines"):
            n = _units(l, str(t["type"]))
            stagger = float(t.get("stagger") or 0)
            if beat:
                stagger = max(1, round(stagger / beat)) * beat
            span += stagger * (n - 1)
        end = max(end, float(l.get("start") or 0) + span)
    return (int(-(-end * fps // 1)) + 2) / fps   # up to a whole frame, and two frames of margin


def pattern_period(req: Dict[str, Any]) -> Optional[Fraction]:
    """The shortest time after which every repeating layer shows the picture it started with: the least common multiple of each moving pattern's
    1 / speed and each layer's loop animation period (a speed of 0 does not move). None when nothing repeats."""
    out: Optional[Fraction] = None
    periods: List[Fraction] = []
    for l in req.get("layers") or []:
        if not isinstance(l, dict):
            continue
        if l.get("type") == "pattern" and float(l.get("speed") or 0) > 0:
            periods.append(1 / Fraction(str(l["speed"])))
        la = l.get("loop_animation")
        if isinstance(la, dict) and isinstance(la.get("period"), (int, float)) and float(la["period"]) > 0:
            periods.append(Fraction(str(la["period"])))
    for p in periods:
        p = p.limit_denominator(1000)
        out = p if out is None else Fraction(lcm(out.numerator, p.numerator), gcd(out.denominator, p.denominator))
    return out


def loop_segments(req: Dict[str, Any], bpm: Optional[float] = None) -> Dict[str, float]:
    """IN = the intro (everything has started and entered), LOOP = a whole number of the patterns' cycles ending at the end, OUT = 0: a clip that can
    be repeated from its IN on. The Skill measures the seam and refuses what cannot loop (an exit transition, a layer that ends inside it)."""
    dur = float(req.get("duration") or 0)
    fps = float(req.get("fps") or 30)
    t_in = intro_seconds(req, bpm)
    period = pattern_period(req)
    room = dur - t_in
    if period is None:
        loop = math.floor(room * fps) / fps
    else:
        k = int(room // float(period))
        loop = float(k * period)
    if loop < 1.0 - EPS:
        raise ValueError(f"the intro takes {t_in:g} s of {dur:g} s and the patterns repeat every {float(period) if period else 0:g} s: no loop of at least 1 s is left; "
                         "give a longer length, fewer words or no loop")
    return {"in": dur - loop, "loop": loop, "out": 0.0}   # whole frames, written unrounded: the Skill checks them as frame counts
