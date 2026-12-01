"""Delivery presets for broadcast and NLE (ADR-162, roadmap step 21): "key and fill as two files", "one file per layer", "an editing master", "the three
aspects" named in one request instead of an export per platform.

    `--set delivery.preset=key-fill` (or the request's words 「キーフィルで2本」 / "key and fill")
      → one delivery target per file set (an additive `delivery.targets` entry: id, preset = the media engine's export preset, platform custom, and what the preset
        adds: `set`, `alpha_mode`, `key`, `qc`), decided like every delivery target (`delivery.<id>`, AUTO)
      → media-engine export calls (`delivery_export`) and `delivery_check`, as for a platform target; a key-fill target writes two files from one decode
        (<name>.mov and <name>_key.mov, the same frames) and is checked by qc-skill's `video.key_fill_match` after the render
      → what the engine cannot make is a BLOCK decision that names it (`delivery_preset.<name>`), never a dropped part

| preset | plans (the engine's export preset) | qc-skill checks named |
|---|---|---|
| `key-fill` | `key-fill`: the fill and the key (alpha extracted as a ProRes 422 HQ gray picture), premultiplied by default (a shaped fill), straight on request, stated in the plan | `video.key_fill_match`, `video.alpha_mode_consistent` |
| `alpha-master` | `prores4444` (default), `prores4444xq`, `qtrle`, `vp9-alpha`, `hap-alpha` (`delivery.preset.codec`), alpha mode stated | `video.alpha_mode_consistent`, `video.alpha_edge_clean` |
| `intermediate` | `dnxhr-hq` (default), `dnxhr-lb` / `-sq` / `-hqx` / `-444`, `prores` | `video.codec_matches_expected`, `video.frame_rate_is_constant` |
| `aspect-set` | `youtube` 16:9, `shorts` 9:16, `linkedin` 1:1 (`delivery.preset.aspects`, default all three), padded (never cropped) | `video.aspect_ratio_matches_expected`, `video.resolution_matches_expected` |
| `nle-layers` | not an export of its own: the Remotion Skill's `pipeline --layers` (ADR-175) on the user's Remotion project (`remotion.comp` Captioned / Karaoke / Titled, `remotion.project`) and, with no Remotion project needed, motion-graphics-skill's `options.layer_export` of the plan's own graphics elements (`motion.layer_export`, ADR-183), plus the editor timeline of the cut (`delivery.timeline=otio`, `delivery.nle=export`, ADR-089) | the layers manifest read back (`nle_layers`, `nle_layers_composite`; for the element layers also `nle_layers_frames`, each layer probed against the composite) |
| `loudness-set` | one delivery target per version (ADR-176): the engine's `loudness -I <lufs> --tp <tp>` of the finished picture (the video is stream-copied, the audio normalised in two passes), `streaming` -14 LUFS, `ebu-r128` -23 LUFS, `broadcast-jp` -24 LUFS, all -1 dBTP (`delivery.preset.loudness` picks) | the engine's `check --lufs --tp` per version (measured) |

ADR-184: a graphic delivered as a loop or a stinger (`delivery.preset.loop_seam=<max seam ratio>`, `delivery.preset.stinger=<cut point s>` [`.cover=<start-end>`])
names qc-skill's material checks on the delivered files and QA runs them: `video.loop_seam_within_limit` (key-fill fill, alpha master, intermediate) and
`video.stinger_opaque_at_cut_point` / `video.stinger_cut_point_in_cover` (the alpha master: the fill of a key-fill pair has no alpha plane).

Not made by this agent yet, said in the plan as a BLOCK that names the missing step (the pins decide what may be named):
- `nle-layers` with neither graphics elements nor a Remotion project and composition (the agent never makes one) is a BLOCK naming the keys of both; a 3D layer
  (blender-skill `--transparent`, `--alpha-mode`, `--passes`, handed off with `job.render_3d`) is not part of the set and is named in the plan's decision.
- A PNG sequence for `alpha-master` (no engine call writes one: asked of the media engine, its issue 841), and the interlaced scan itself (the plan keeps 29.97 fps whole frames: "1080i59.94"
  is its frame rate, not a field order).

Everything here is vocabulary and the wording of what the plan does; it measures nothing about the media.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..models import Requirement
from ..tools.color_grading.adapter import ALPHA_PIX_FMT_RE
from ..skills.engine_name import ENGINE   # the media engine's name, as printed to a person

KEY = "delivery.preset"
ALPHA_MODE_KEY = "delivery.preset.alpha_mode"
CODEC_KEY = "delivery.preset.codec"
ASPECTS_KEY = "delivery.preset.aspects"
LOUDNESS_KEY = "delivery.preset.loudness"
# ADR-184: the graphic delivered is a loop (its last frame runs into its first) or a stinger (opaque at its cut point): qc-skill's material checks on each file
LOOP_SEAM_KEY = "delivery.preset.loop_seam"           # the largest seam step allowed, as a multiple of the median step inside the loop (qc-skill gives no default)
STINGER_KEY = "delivery.preset.stinger"               # the cut point, seconds on the graphic's own timeline (the stinger maker's statement)
STINGER_COVER_KEY = "delivery.preset.stinger.cover"   # "start-end" seconds in which the maker states the graphic covers the picture
REQUIREMENT_KEYS = (KEY, ALPHA_MODE_KEY, CODEC_KEY, ASPECTS_KEY, LOUDNESS_KEY, LOOP_SEAM_KEY, STINGER_KEY, STINGER_COVER_KEY)
LOOP_SEAM_PRESETS = ("key-fill", "alpha-master", "intermediate")   # the graphic itself delivered (a padded aspect version or a loudness copy is not checked as material)
LOOP_SEAM_RANGE = (0.1, 100.0)
LOOP_SEAM_CHECKS = ("video.loop_seam_within_limit",)
LOOP_SEAM_FINDINGS = ("VIDEO_LOOP_SEAM_JUMP",)
STINGER_CHECKS = ("video.stinger_opaque_at_cut_point", "video.stinger_cut_point_in_cover")
STINGER_FINDINGS = ("VIDEO_STINGER_NOT_OPAQUE", "VIDEO_STINGER_CUT_POINT_OUTSIDE_COVER")
STINGER_MAX_SECONDS = 600.0
# ADR-176: the loudness versions of one master: name -> (integrated LUFS, true-peak ceiling dBTP), the engine's own names for its `loudness --versions` targets
LOUDNESS_VERSIONS: Dict[str, Tuple[float, float]] = {"streaming": (-14.0, -1.0), "ebu-r128": (-23.0, -1.0), "broadcast-jp": (-24.0, -1.0)}
NAMES = ("key-fill", "alpha-master", "nle-layers", "intermediate", "loudness-set", "aspect-set")
ALPHA_MODES = ("straight", "premultiplied")
ALPHA_CODECS = ("prores4444", "prores4444xq", "qtrle", "vp9-alpha", "hap-alpha")   # the engine's export presets that keep the source's alpha
INTERMEDIATE_CODECS = ("dnxhr-hq", "dnxhr-lb", "dnxhr-sq", "dnxhr-hqx", "dnxhr-444", "prores")
ASPECTS: Dict[str, Tuple[str, str, str]] = {"16:9": ("youtube", "youtube", "16:9"), "9:16": ("shorts", "shorts", "9:16"), "1:1": ("linkedin", "linkedin", "1:1")}   # → (export preset, check platform, aspect)
MOV_PRESETS = ("key-fill",) + ALPHA_CODECS + INTERMEDIATE_CODECS   # the container each writes; a platform preset (the aspect set) keeps its own (.mp4)
# ADR-184: the engine writes no image sequence (`export` writes one file; its `sequence` turns images into a video, the other way): asked of the engine
# (its issue 841); until then a PNG sequence is named in the plan, never replaced by another codec
_NO_PNG_SEQUENCE = f"a PNG sequence is not made by {ENGINE} (its export writes one file, and its `sequence` makes a video from images, not images from a video; asked of the media engine in its issue 841); pick one of " + ", ".join(ALPHA_CODECS)
REFUSED_CODECS = {"png-sequence": _NO_PNG_SEQUENCE, "png": _NO_PNG_SEQUENCE}
PHRASES = ((re.compile(r"キーフィル|キー\s*(?:と|＆|&)\s*フィル|key\s*(?:and|&|\+|/)\s*fill|key[- ]?fill", re.I), "key-fill"),
           (re.compile(r"レイヤー別|レイヤーごと|one\s+file\s+per\s+layer|per[- ]layer\s+files?|layers?\s+separately", re.I), "nle-layers"))
_ON = (True, "true", "yes", "on", "1")

NLE_LAYERS_NOT_IN_SET = ("a 3D layer (blender-skill --transparent / --alpha-mode / --passes, handed off with job.render_3d) is not part of the layers made here")
_OFF = (False, "false", "no", "off", "0")


def _asked(r: Optional[Requirement]) -> bool:
    return r is not None and r.provenance != "DEFAULT" and (r.value.strip().lower() if isinstance(r.value, str) else r.value) not in _OFF


class DeliveryPresetError(ValueError):
    """A preset or refinement outside what this module takes: refused before analysis, never corrected."""


def phrases(raw: str) -> List[str]:
    """The presets a request names in its own words (only these two phrases are unambiguous)."""
    return [name for rx, name in PHRASES if raw and rx.search(raw)]


def _names(v: Any, key: str) -> List[str]:
    items = [x.strip() for x in v.split(",")] if isinstance(v, str) else list(v) if isinstance(v, list) else None
    if not items or not all(isinstance(x, str) and x for x in items) or len(set(items)) != len(items):
        raise DeliveryPresetError(f"{key} must name distinct values (\"a,b\" or a list), got {v!r}")
    return items


def parse(m: Dict[str, Requirement]) -> Optional[Dict[str, Any]]:
    """{names: [...], alpha_mode, codec, aspects, requirements: [...]} for the presets asked for, or None. Refinements need the switch; values are checked."""
    main = m.get(KEY)
    given = [m[k] for k in REQUIREMENT_KEYS[1:] if k in m and m[k].provenance != "DEFAULT"]
    if main is None or main.provenance == "DEFAULT":
        if given:
            raise DeliveryPresetError(f"{given[0].key} is set but {KEY} is not: refusing an ambiguous request")
        return None
    names = _names(main.value, KEY)
    bad = [n for n in names if n not in NAMES]
    if bad:
        raise DeliveryPresetError(f"{KEY}: {', '.join(bad)} is not a delivery preset; known: {', '.join(NAMES)}")
    out: Dict[str, Any] = {"names": names, "alpha_mode": None, "codec": None, "aspects": None, "loudness": None, "loop_seam": None, "stinger": None, "requirements": [main] + given}
    if ALPHA_MODE_KEY in m:
        v = m[ALPHA_MODE_KEY].value
        if v not in ALPHA_MODES:
            raise DeliveryPresetError(f"{ALPHA_MODE_KEY} must be one of {', '.join(ALPHA_MODES)}, got {v!r}")
        if not {"key-fill", "alpha-master"} & set(names):
            raise DeliveryPresetError(f"{ALPHA_MODE_KEY} needs key-fill or alpha-master in {KEY}")
        out["alpha_mode"] = v
    if CODEC_KEY in m:
        v = m[CODEC_KEY].value
        if not isinstance(v, str):
            raise DeliveryPresetError(f"{CODEC_KEY} must be a codec name, got {v!r}")
        if "alpha-master" in names and "intermediate" in names:
            raise DeliveryPresetError(f"{CODEC_KEY} names one codec: ask for alpha-master and intermediate in separate plans, or leave it unset for each one's default")
        if v in REFUSED_CODECS:
            out["codec"] = v   # a BLOCK decision names it (decide)
        elif "alpha-master" in names and v not in ALPHA_CODECS or "intermediate" in names and "alpha-master" not in names and v not in INTERMEDIATE_CODECS:
            raise DeliveryPresetError(f"{CODEC_KEY} must be one of {', '.join(ALPHA_CODECS if 'alpha-master' in names else INTERMEDIATE_CODECS)}, got {v!r}")
        elif not {"alpha-master", "intermediate"} & set(names):
            raise DeliveryPresetError(f"{CODEC_KEY} needs alpha-master or intermediate in {KEY}")
        else:
            out["codec"] = v
    if ASPECTS_KEY in m:
        asp = _names(m[ASPECTS_KEY].value, ASPECTS_KEY)
        if "aspect-set" not in names:
            raise DeliveryPresetError(f"{ASPECTS_KEY} needs aspect-set in {KEY}")
        unknown = [a for a in asp if a not in ASPECTS]
        if unknown:
            raise DeliveryPresetError(f"{ASPECTS_KEY}: {', '.join(unknown)} is not one of {', '.join(ASPECTS)}")
        out["aspects"] = asp
    if LOUDNESS_KEY in m:
        ver = _names(m[LOUDNESS_KEY].value, LOUDNESS_KEY)
        if "loudness-set" not in names:
            raise DeliveryPresetError(f"{LOUDNESS_KEY} needs loudness-set in {KEY}")
        unknown = [v for v in ver if v not in LOUDNESS_VERSIONS]
        if unknown:
            raise DeliveryPresetError(f"{LOUDNESS_KEY}: {', '.join(unknown)} is not one of {', '.join(LOUDNESS_VERSIONS)}")
        out["loudness"] = ver
    if LOOP_SEAM_KEY in m:   # ADR-184
        if not set(LOOP_SEAM_PRESETS) & set(names):
            raise DeliveryPresetError(f"{LOOP_SEAM_KEY} checks the delivered graphic's loop seam: it needs one of {', '.join(LOOP_SEAM_PRESETS)} in {KEY}")
        out["loop_seam"] = {"max_seam_ratio": _number(m[LOOP_SEAM_KEY].value, LOOP_SEAM_KEY, *LOOP_SEAM_RANGE)}
    if STINGER_COVER_KEY in m and STINGER_KEY not in m:
        raise DeliveryPresetError(f"{STINGER_COVER_KEY} is set but {STINGER_KEY} is not: the cover is the stinger's")
    if STINGER_KEY in m:   # ADR-184: qc-skill reads the alpha of the delivered file at the cut point, so only an alpha master carries it
        if "alpha-master" not in names:
            raise DeliveryPresetError(f"{STINGER_KEY} checks the alpha of the delivered stinger at its cut point: it needs alpha-master in {KEY} (a key-fill fill has no alpha plane)")
        st: Dict[str, Any] = {"cut_point": _number(m[STINGER_KEY].value, STINGER_KEY, 0.0, STINGER_MAX_SECONDS)}
        if STINGER_COVER_KEY in m:
            st["cover"] = _cover(m[STINGER_COVER_KEY].value)
        out["stinger"] = st
    return out


def _number(v: Any, key: str, lo: float, hi: float) -> float:
    try:
        x = float(v) if not isinstance(v, bool) else float("nan")
    except (TypeError, ValueError):
        x = float("nan")
    if not lo <= x <= hi:   # (NaN fails too)
        raise DeliveryPresetError(f"{key} must be a number from {lo:g} to {hi:g}, got {v!r}")
    return round(x, 6)


def _cover(v: Any) -> Dict[str, float]:
    """`delivery.preset.stinger.cover`: "start-end" seconds (or {start, end}), end after start."""
    raw = v if isinstance(v, dict) else dict(zip(("start", "end"), str(v).split("-", 1))) if isinstance(v, str) and "-" in v else None
    if not isinstance(raw, dict) or set(raw) != {"start", "end"}:
        raise DeliveryPresetError(f"{STINGER_COVER_KEY} must be \"start-end\" seconds, got {v!r}")
    c = {k: _number(raw[k], f"{STINGER_COVER_KEY}.{k}", 0.0, STINGER_MAX_SECONDS) for k in ("start", "end")}
    if not c["start"] < c["end"]:
        raise DeliveryPresetError(f"{STINGER_COVER_KEY} must end after it starts, got {v!r}")
    return c


def names_of(value: Any) -> List[str]:
    """The preset names a `delivery.preset` value holds (a comma string or a list), or [] when it is neither."""
    items = [x.strip() for x in value.split(",")] if isinstance(value, str) else list(value) if isinstance(value, list) else []
    return [x for x in items if isinstance(x, str) and x]


def derived(reqs: List[Requirement]) -> List[Requirement]:
    """ADR-175: what `nle-layers` implies when the request leaves it open: the Remotion Skill's `--layers` on the composition the user named (`remotion.layers`), and the
    editor timeline of the cut (`delivery.timeline=otio`, `delivery.nle=export`, ADR-089). A key the user gave is never touched (not even `none`)."""
    main = next((r for r in reqs if r.key == KEY and r.provenance == "USER"), None)
    if main is None or "nle-layers" not in names_of(main.value):
        return []
    have = {r.key for r in reqs}
    out = []
    for key, value, needs in (("remotion.layers", True, "remotion.comp"), ("delivery.timeline", "otio", None), ("delivery.nle", "export", None)):
        if key not in have and (needs is None or needs in have):
            out.append(Requirement(key=key, value=value, provenance="USER", source=f"{KEY}=nle-layers"))
    if "motion.layer_export" not in have and motion_elements(reqs):   # ADR-183: the graphics elements asked for, each alone on a transparent picture
        out.append(Requirement(key="motion.layer_export", value=True, provenance="USER", source=f"{KEY}=nle-layers"))
    return out


def motion_elements(reqs: List[Requirement]) -> List[str]:
    """ADR-183: the motion-graphics element keys a request asks for (`motion.title`, `motion.lower_third`, ...; a switch element set false is not one)."""
    from .finishing import MOTION_BASE   # (finishing imports the requirement machinery this module is part of)
    bases = {b for b, _ in MOTION_BASE.values()}
    return sorted(r.key for r in reqs if r.key in bases and _asked(r))


def has_alpha(technical: Dict[str, Any]) -> bool:
    return bool(ALPHA_PIX_FMT_RE.match(str(((technical or {}).get("video") or {}).get("pix_fmt") or "")))


def extension(preset: str) -> Optional[str]:
    """The container a preset of this module writes (.webm for vp9-alpha, .mov for the others), or None for a platform preset."""
    if preset == "vp9-alpha":
        return "webm"
    return "mov" if preset in MOV_PRESETS else None


def targets(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The delivery targets the presets make (ids are unique; every target carries the preset's name in `set` and the qc-skill checks it names in `qc`)."""
    out: List[Dict[str, Any]] = []
    for n in p["names"]:
        # a key / fill pair is shaped (premultiplied: the fill is black where the key is 0, which is what qc-skill's key_fill_match reads); an alpha master keeps the
        # colour as the source stores it (straight); either is changed by delivery.preset.alpha_mode
        mode = p["alpha_mode"] or ("premultiplied" if n == "key-fill" else "straight")
        if n == "key-fill":
            out.append(_material(p, {"id": "key_fill", "preset": "key-fill", "platform": "custom", "artifact_type": "MASTER", "set": n, "alpha_mode": mode, "key": True,
                                     "qc": ["video.key_fill_match", "video.alpha_mode_consistent"], "needs_alpha": True}))
        elif n == "alpha-master" and p["codec"] not in REFUSED_CODECS:
            codec = p["codec"] or "prores4444"
            out.append(_material(p, {"id": "alpha_master", "preset": codec, "platform": "custom", "artifact_type": "MASTER", "set": n, "alpha_mode": mode,
                                     "qc": ["video.alpha_mode_consistent", "video.alpha_edge_clean"], "needs_alpha": True}))
        elif n == "intermediate":
            codec = p["codec"] if p["codec"] in INTERMEDIATE_CODECS else "dnxhr-hq"
            out.append(_material(p, {"id": "intermediate", "preset": codec, "platform": "custom", "artifact_type": "MASTER", "set": n,
                                     "qc": ["video.codec_matches_expected", "video.frame_rate_is_constant"], "needs_alpha": False}))
        elif n == "loudness-set":
            for v in p["loudness"] or list(LOUDNESS_VERSIONS):
                lufs, tp = LOUDNESS_VERSIONS[v]
                out.append({"id": "loudness_" + v.replace("-", "_"), "preset": None, "platform": "custom", "artifact_type": "MASTER", "set": n, "loudness": {"name": v, "lufs": lufs, "tp": tp},
                            "qc": [f"{ENGINE} check --lufs {lufs:g} --tp {tp:g}"], "needs_audio": True})
        elif n == "aspect-set":
            for a in p["aspects"] or list(ASPECTS):
                preset, platform, aspect = ASPECTS[a]
                out.append({"id": f"aspect_{a.replace(':', 'x')}", "preset": preset, "platform": platform, "artifact_type": "WEB", "set": n, "aspect": aspect,
                            "qc": ["video.aspect_ratio_matches_expected", "video.resolution_matches_expected"], "needs_alpha": False})
    return out


def _material(p: Dict[str, Any], t: Dict[str, Any]) -> Dict[str, Any]:
    """ADR-184: a graphic delivered as a loop or a stinger names (and QA runs) qc-skill's material checks on the delivered file: the loop's seam (its last frame into its
    first) on every file of the graphic itself, the stinger's alpha at its cut point (and the cut point inside the stated cover) on the alpha master."""
    if p.get("loop_seam") and t["set"] in LOOP_SEAM_PRESETS:
        t["loop_seam"] = dict(p["loop_seam"])
        t["qc"] = list(t["qc"]) + list(LOOP_SEAM_CHECKS)
    if p.get("stinger") and t["set"] == "alpha-master":
        t["stinger"] = json_copy(p["stinger"])
        t["qc"] = list(t["qc"]) + [c for c in STINGER_CHECKS if c != "video.stinger_cut_point_in_cover" or "cover" in p["stinger"]]
    return t


def json_copy(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}


def unsupported(p: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(preset, what is not made and which step it waits for) for every part of the request this agent cannot plan."""
    out: List[Tuple[str, str]] = []
    if "alpha-master" in p["names"] and p["codec"] in REFUSED_CODECS:
        out.append(("alpha-master", f"{CODEC_KEY}={p['codec']}: {REFUSED_CODECS[p['codec']]}"))
    return out


def decide(eng: Any, m: Dict[str, Requirement], analysis: Any, approval_for: Any, cap_block: Any, probe_ids_of: Any, intent_serves: Any) -> List[Dict[str, Any]]:
    """The delivery decisions of the presets: one DELIVER `delivery.<id>` per target (AUTO, like a platform target), one BLOCK `delivery_preset.<name>` per
    part that cannot be made (naming it), and one BLOCK when a preset that keeps alpha is asked of a source without alpha. Returns the targets planned."""
    p = parse(m)
    if p is None:
        return []
    req = p["requirements"]
    ev = [r.id for r in req]
    for name, why in unsupported(p):
        eng.decide(subject=f"delivery_preset.{name}", type="BLOCK", decision=f"BLOCK: delivery preset {name} is not made here",
                   reason=why + "; the part is named here, not dropped", confidence=1.0, evidence=ev, risk="MEDIUM", approval="BLOCK", provenance=req[0].provenance, requirements=req)
    if "nle-layers" in p["names"]:   # ADR-175 / ADR-183: the layers are the Remotion step's (`remotion.layers`) and motion-graphics-skill's (`motion.layer_export`), derived from this preset
        from .remotion import LAYER_COMPOSITIONS
        comp, proj = m.get("remotion.comp"), m.get("remotion.project")
        remotion_ok = not (comp is None or comp.provenance != "USER" or proj is None or proj.provenance != "USER" or comp.value not in LAYER_COMPOSITIONS)
        graphics_ok = _asked(m.get("motion.layer_export")) and bool(motion_elements(list(m.values())))
        if not remotion_ok and not graphics_ok:
            eng.decide(subject="delivery_preset.nle-layers", type="BLOCK", decision="BLOCK: delivery preset nle-layers has no graphic layer to write",
                       reason="one alpha file per graphic layer with a manifest is made by two Skills here, and neither is asked for: motion-graphics-skill's options.layer_export of the "
                              "graphics elements of this plan (ask for an element, e.g. --set motion.lower_third=<name> or motion.title=<text>; motion.layer_export is then derived"
                              + (", and it is set to false here" if m.get("motion.layer_export") is not None and not _asked(m.get("motion.layer_export")) else "") + "), or the Remotion Skill's "
                              f"pipeline --layers on a Remotion project of yours (the agent never makes one): --set remotion.comp=<{' | '.join(LAYER_COMPOSITIONS)}> remotion.project=<the project made by init.py>"
                              + (f" (remotion.comp is {comp.value!r})" if comp is not None and comp.value not in LAYER_COMPOSITIONS else "")
                              + f". {NLE_LAYERS_NOT_IN_SET}", confidence=1.0, evidence=ev, risk="MEDIUM", approval="BLOCK", provenance=req[0].provenance, requirements=req)
    planned: List[Dict[str, Any]] = []
    videos = [a for a in analysis.assets if (a.technical or {}).get("video")]
    for t in targets(p):
        spec = dict(t)
        if spec.pop("needs_audio", False):   # ADR-176
            silent = [a.id for a in videos if not (a.technical or {}).get("audio")]
            if not videos or silent:
                eng.decide(subject=f"delivery_preset.{t['set']}", type="BLOCK", decision=f"BLOCK: {t['set']} needs a source with an audio stream",
                           reason=(f"{', '.join(silent)} has no audio stream, so there is no loudness to set" if videos else "the plan has no video input"), confidence=1.0,
                           evidence=ev + probe_ids_of([a.id for a in videos]), risk="MEDIUM", approval="BLOCK", provenance=req[0].provenance, requirements=req)
                continue
        if spec.pop("needs_alpha", False):
            no_alpha = [a.id for a in videos if not has_alpha(a.technical)]
            if not videos or no_alpha:
                eng.decide(subject=f"delivery_preset.{t['set']}", type="BLOCK", decision=f"BLOCK: {t['set']} needs a source with an alpha channel",
                           reason=(f"{', '.join(no_alpha)} has no alpha plane (its pixel format is "
                                   f"{', '.join(str(((a.technical or {}).get('video') or {}).get('pix_fmt')) for a in videos if a.id in no_alpha)}); {ENGINE} export "
                                   f"--preset {t['preset']} refuses a source without alpha, so no key or alpha master is made from a flat picture" if videos else "the plan has no video input"),
                           confidence=1.0, evidence=ev + probe_ids_of([a.id for a in videos]), risk="MEDIUM", approval="BLOCK", provenance=req[0].provenance, requirements=req)
                continue
        lv = t.get("loudness") or {"name": "", "lufs": 0.0, "tp": 0.0}   # (the words below are all built, one is used)
        words = {"key-fill": f"the fill and the key as two files of the same frames, alpha {t.get('alpha_mode')}", "alpha-master": f"an alpha master ({t['preset']}), alpha {t.get('alpha_mode')}",
                 "intermediate": f"an editing intermediate ({t['preset']})", "aspect-set": f"the {t.get('aspect')} version ({t['preset']})",
                 "loudness-set": f"the {lv['name']} version, {lv['lufs']:g} LUFS / {lv['tp']:g} dBTP (the picture stream-copied, the audio normalised in two passes)"}[t["set"]]
        how = f"{ENGINE} loudness -I {t['loudness']['lufs']:g} --tp {t['loudness']['tp']:g}, then {ENGINE} check --lufs {t['loudness']['lufs']:g} --tp {t['loudness']['tp']:g} (measured)" if t.get("loudness") \
            else f"{ENGINE} export --preset {t['preset']}, then {ENGINE} check and the named qc-skill checks after the render"
        eng.decide(subject=f"delivery.{t['id']}", type="DELIVER", decision=(f"loudness version: {words}; checks: {', '.join(t['qc'])}" if t.get("loudness") else f"export preset '{t['preset']}': {words}; qc-skill checks: {', '.join(t['qc'])}"),
                   reason=f"delivery preset {t['set']} asked for ({req[0].source}); {how}",
                   confidence=1.0, evidence=ev, risk="LOW", approval=approval_for("delivery.export"), provenance=req[0].provenance, params=spec, requirements=req,
                   serves_intent=intent_serves(f"delivery.{t['id']}"))
        cap_block("loudness_normalization" if t.get("loudness") else "delivery_export", f"capability.{'loudness_normalization' if t.get('loudness') else 'delivery_export'}.{t['id']}")
        planned.append(spec)
    return planned
