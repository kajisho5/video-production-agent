"""Pinned contracts of the Skills a handed-off job names (ADR-080, on ADR-057): what the agent tells the host to run, and nothing it runs.

ADR-057 declared one phase-2 SkillSpec per ecosystem job with a tool id named after the job (`blender/render`), because no adapter had
read the owning Skill's contract yet. For a job listed here the SkillSpec cites the Skill's own `skill_id` and the `provides[].tool_id`
of a contract pinned in `skills/pins/<skill_id>_<version>.json` (the Skill's `contract --json` from its main, keys sorted, one line), and
the job takes typed parameters, `job.<skill>.<name>`, whose vocabulary (enum values) is read from that pin. The plan step still has no
tool and the plan is still BLOCKED: there is no adapter, so the agent never starts the Skill, never writes its output and never admits
the result into the Project IR. What changes is the handoff: it names the exact tool, the arguments by the contract's own names, what
is still missing, and where the output goes next in this agent's pipeline.

Each parameter is checked before analysis (a value outside the pinned vocabulary, a file that is not there, a parameter without the
`job.<skill>=true` switch is refused, never guessed). File / folder parameters are resolved to absolute paths; nothing is read from them
beyond their existence (and, for a scene folder, its index.html)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PINS_DIR = Path(__file__).with_name("pins")
_ON = (True, "true", "yes", "on", "1")
_OFF = (False, "false", "no", "off", "0")


class HandoffParameterError(ValueError):
    pass


def load_pin(name: str) -> Dict[str, Any]:
    return json.loads((PINS_DIR / name).read_text(encoding="utf-8"))


def _tool_entry(contract: Dict[str, Any], tool: str) -> Dict[str, Any]:
    """The contract's entry for a tool id (blender-skill names it `tool_id`, hyperframes-skill `id`)."""
    for t in contract.get("tools") or []:
        if isinstance(t, dict) and tool in (t.get("tool_id"), t.get("id")):
            return t
    raise KeyError(f"pinned contract has no tool {tool}")


@dataclass(frozen=True)
class HandoffParam:
    name: str                                   # requirement key suffix: job.<skill>.<name>
    arg: str                                    # the contract's name for it (input_schema property, or the flag / positional it documents)
    kind: str                                   # file | dir | enum | enum_list (comma-separated enum values) | bool
    choices: Callable[[Dict[str, Any]], Tuple[str, ...]] = lambda c: ()   # enum values, read from the pinned contract
    suffixes: Tuple[str, ...] = ()              # file: accepted extensions (lower case)
    marker: Optional[str] = None                # dir: a file that must be inside it
    required: bool = False                      # the tool cannot run without it (the handoff lists it as missing when not given)
    doc: str = ""
    withheld: Tuple[str, ...] = ()              # enum values the pinned contract declares but this agent does not hand off yet (refused, never guessed)


@dataclass(frozen=True)
class HandoffPin:
    skill: str                                  # the agent's SkillSpec name
    package: str                                # the Skill's own skill_id (prefix of its tool ids)
    version: str                                # the pinned contract's version
    pin_file: str                               # skills/pins/<file>
    source: str                                 # where the pin was read from
    tool: str                                   # provides[].tool_id the job is
    params: Tuple[HandoffParam, ...]
    next_step: Callable[[Dict[str, Any]], str]  # where the output goes next in this agent, given the parameters asked for
    note: str = ""

    def contract(self) -> Dict[str, Any]:
        return load_pin(self.pin_file)

    def param(self, name: str) -> Optional[HandoffParam]:
        return next((p for p in self.params if p.name == name), None)

    def provides(self) -> Dict[str, Any]:
        c = self.contract()
        return next(p for p in c.get("provides") or [] if p.get("tool_id") == self.tool)


def _blender_presets(c: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(_tool_entry(c, "blender-skill/render")["options"]["--resolution-preset"]["choices"])


def _blender_render_option(c: Dict[str, Any], opt: str) -> Dict[str, Any]:
    return _tool_entry(c, "blender-skill/render")["options"][opt]


def _blender_alpha_modes(c: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(_blender_render_option(c, "--alpha-mode")["choices"])


def _blender_passes(c: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(_blender_render_option(c, "--passes")["choices"])


def _hyperframes_codecs(c: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(_tool_entry(c, "hyperframes-skill/render")["input_schema"]["properties"]["codec"]["enum"])


def _render_3d_next(args: Dict[str, Any]) -> str:
    if args.get("transparent"):
        return ("a B-roll layer with alpha (ProRes 4444 .mov, or an RGBA PNG sequence whose `sequence` block is ffmpeg-skill/sequence's interface) "
                "to composite over the programme with ffmpeg-skill/overlay; .mp4 / .jpg are refused with transparent")
    return "a B-roll clip (turntable .mp4) or still (.png) to place over the programme with ffmpeg-skill/overlay"


def _html_scene_next(args: Dict[str, Any]) -> str:
    if args.get("codec") == "prores":
        return "a ProRes 4444 .mov with alpha to composite over the programme with ffmpeg-skill/overlay"
    return "an opaque clip (.mp4 h264 / .webm vp9) to join before or after the programme with video-editing/concat (edit.concat)"


# blender-skill's own list of the 3D files it reads (SKILL.md description: glb/gltf, fbx, obj, stl, usd/usdz, ply, abc, .blend)
_BLENDER_MODELS = (".glb", ".gltf", ".fbx", ".obj", ".stl", ".usd", ".usda", ".usdc", ".usdz", ".ply", ".abc", ".blend")

PINS: Dict[str, HandoffPin] = {p.skill: p for p in (
    HandoffPin(
        skill="render_3d", package="blender-skill", version="0.32.0", pin_file="blender-skill_0.32.0.json",
        source="kajisho5/blender-skill blender-skill-v0.32.0 tag 80fee84 (contract/contract.json, = `python3 scripts/_contract.py --json`)",
        tool="blender-skill/render",
        params=(
            HandoffParam("model", "file", "file", suffixes=_BLENDER_MODELS, required=True, doc="the 3D file to render (positional FILE)"),
            HandoffParam("preset", "--resolution-preset", "enum", choices=_blender_presets, doc="frame size by name (the contract's resolution presets)"),
            HandoffParam("transparent", "--transparent", "bool", doc="render with alpha for compositing (SKILL.md: RGBA PNG or ProRes 4444 .mov)"),
            # ADR-162: blender-skill 0.32.0 (pinned): how the alpha's colour is stored (a layer for a key / fill or an NLE), and the render passes
            HandoffParam("alpha_mode", "--alpha-mode", "enum", choices=_blender_alpha_modes, doc="how the colour is stored with alpha: straight or premultiplied (needs transparent)"),
            HandoffParam("passes", "--passes", "enum_list", choices=_blender_passes, doc="render passes, comma-separated (one engine must offer them all): a multilayer .exr or one PNG per pass"),
        ),
        next_step=_render_3d_next,
        note="needs Blender 4.2+ on the machine (the contract's external_tools.required); `python3 scripts/_contract.py doctor --json` says whether it is found"),
    HandoffPin(
        skill="html_scene_render", package="hyperframes-skill", version="0.15.2", pin_file="hyperframes-skill_0.15.2.json",
        source="kajisho5/hyperframes-skill v0.15.2 tag e71726f (contract/contract.json, = `node bin/hyperframes-skill.mjs contract --json`)",
        tool="hyperframes-skill/render",
        params=(
            HandoffParam("scene", "scene_dir", "dir", marker="index.html", required=True, doc="the scene directory with index.html"),
            HandoffParam("codec", "codec", "enum", choices=_hyperframes_codecs, doc="h264 (.mp4), vp9 (.webm) or prores (.mov, ProRes 4444 with alpha)",
                         withheld=("png",)),   # 0.8.0's PNG sequence (ADR-107 addendum 12): pinned, not handed off yet
        ),
        next_step=_html_scene_next,
        note="needs Node.js 22+, HyperFrames and a headless Chromium (the contract's render capabilities); the render records the argv of every "
             "process it starts (execution.argv_recorder) and cross-checks its output with ffmpeg-skill/probe when a checkout is present"),
)}


def pin(skill: str) -> Optional[HandoffPin]:
    return PINS.get(skill)


def parse_param(p: HandoffPin, name: str, value: Any) -> Any:
    """The checked value of `job.<skill>.<name>` (a path made absolute, a bool, an enum value), or HandoffParameterError naming the
    accepted values. Enum values come from the pinned contract, never from this module."""
    key = f"job.{p.skill}.{name}"
    hp = p.param(name)
    if hp is None:
        raise HandoffParameterError(f"unknown parameter {key!r}; {p.skill} takes " + ", ".join(f"job.{p.skill}.{x.name}" for x in p.params))
    if hp.kind == "bool":
        v = value.strip().lower() if isinstance(value, str) else value
        if v in _ON:
            return True
        if v in _OFF:
            return False
        raise HandoffParameterError(f"{key} is a switch (true / false), got {value!r}")
    if not isinstance(value, str) or not value.strip():
        raise HandoffParameterError(f"{key} must be a non-empty string, got {value!r}")
    if hp.kind == "enum_list":   # ADR-162: "a,b" -> the checked "a,b"; the pinned contract says which engines offer each value, and one must offer them all
        choices = tuple(hp.choices(p.contract()))
        items = [x.strip() for x in value.split(",")]
        if not all(items) or len(set(items)) != len(items):
            raise HandoffParameterError(f"{key} must be distinct values separated by commas, got {value!r}")
        bad = [x for x in items if x not in choices]
        if bad:
            raise HandoffParameterError(f"{key}: {', '.join(bad)} is not one of {', '.join(choices)} ({p.package} {p.version} contract)")
        engines = (_blender_render_option(p.contract(), "--passes").get("engines") or {}) if p.skill == "render_3d" else {}
        common = set.intersection(*[set(engines.get(x) or []) for x in items]) if engines else {"any"}
        if not common:
            raise HandoffParameterError(f"{key}: {', '.join(items)} are not all offered by one render engine ({'; '.join(f'{x}: ' + '/'.join(engines.get(x) or []) for x in items)}), "
                                        f"so one render cannot make them")
        return ",".join(items)
    if hp.kind == "enum":
        choices = tuple(c for c in hp.choices(p.contract()) if c not in hp.withheld)
        if value in hp.withheld:
            raise HandoffParameterError(f"{key}={value} is in the {p.package} {p.version} contract but is not handed off by this agent yet; "
                                        f"use one of {', '.join(choices)}")
        if value not in choices:
            raise HandoffParameterError(f"{key} must be one of {', '.join(choices)} ({p.package} {p.version} contract), got {value!r}")
        return value
    path = Path(value).expanduser()
    if hp.kind == "file":
        if not path.is_file():
            raise HandoffParameterError(f"{key}: no such file {value!r}")
        if hp.suffixes and path.suffix.lower() not in hp.suffixes:
            raise HandoffParameterError(f"{key}: {path.name} is not a file {p.package} reads ({', '.join(hp.suffixes)})")
    else:
        if not path.is_dir():
            raise HandoffParameterError(f"{key}: no such folder {value!r}")
        if hp.marker and not (path / hp.marker).is_file():
            raise HandoffParameterError(f"{key}: {value!r} has no {hp.marker}")
    return str(path.resolve())


def handoff_request(skill: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The handoff's `contract` block: the pinned Skill, the tool, the arguments by the contract's names, what the tool still needs, and
    where its output goes next here. None for a job without a pin. Data for the host; the agent runs nothing."""
    if skill == LAYER_SKILL:
        return layer_handoff_request(params)
    if skill == "html_scene_render":   # ADR-153: no longer a `job.` handoff; a plan with no source media whose renderer is not installed names the same pinned tool
        return blank_handoff_request(params)
    p = PINS.get(skill)
    if p is None:
        return None
    prov = p.provides()
    args = {hp.arg: params[hp.name] for hp in p.params if hp.name in params}
    missing = [f"job.{skill}.{hp.name} ({hp.doc})" for hp in p.params if hp.required and hp.name not in params]
    return {"package": p.package, "version": p.version, "source": p.source, "tool": p.tool, "capability": prov.get("id"), "lifecycle": prov.get("lifecycle"),
            "args": args, "missing": missing, "output": "chosen by whoever runs the tool, never the input; the agent does not admit it into the plan",
            "next": p.next_step(params), "note": p.note}


# ADR-114: the motion.layer clip (skill html_scene_layer) has an adapter; without hyperframes-skill installed (or able to render) its step is handed
# off with the same pinned tool, named the way the adapter would have run it
LAYER_SKILL = "html_scene_layer"


def layer_handoff_request(params: Dict[str, Any]) -> Dict[str, Any]:
    """The handoff's `contract` block for the motion.layer clip: template → scene → render --codec prores [--segments], and where the file goes."""
    p = PINS["html_scene_render"]
    prov = p.provides()
    seg = params.get("segments")
    font = f" --font {params['font']}" if params.get("template") and params.get("font") is not None else ""   # a font fills a template only
    inject = ([f"add \"segments\": {{\"in\": {seg['in']:g}, \"loop\": {seg['loop']:g}, \"out\": {seg['out']:g}}} to request.json (as the adapter does)"]
              if seg and params.get("template") else [])   # the template's request has no segments; a scene request given by the user carries its own
    steps = ([f"hyperframes-skill/template {params['template']} --values <the values>{font} --output request.json"] if params.get("template") else []) + inject \
        + [f"hyperframes-skill/scene {'request.json' if params.get('template') else params.get('request')} --output scene",
           "hyperframes-skill/render scene --output layer.mov --codec prores" + (" --segments" if seg else "")]
    args: Dict[str, Any] = {"codec": "prores"}
    for k in ("template", "values", "font", "request"):
        if params.get(k) is not None:
            args[k] = params[k]
    if seg:
        args["segments"] = dict(seg)   # the planned IN / LOOP / OUT seconds, which the rendered pieces must match (not only that there are segments)
    timing = (f"in_duration {seg['in']:g}, out_duration {seg['out']:g}, loop true" if seg else "in_duration 0, out_duration 0, loop false")
    planned = (f" (planned segments: in {seg['in']:g} s, loop {seg['loop']:g} s, out {seg['out']:g} s)" if seg else "")
    return {"package": p.package, "version": p.version, "source": p.source, "tool": p.tool, "capability": prov.get("id"), "lifecycle": prov.get("lifecycle"),
            "args": args, "steps": steps, "missing": [],
            "output": "a ProRes 4444 .mov with alpha (and with --segments its .in / .loop / .out pieces next to it)",
            "next": f"give the .mov as motion.layer=<file> with motion.layer.{timing.replace(', ', ' / motion.layer.')}: motion-graphics-skill's rendered_layer places it" + planned,
            "note": p.note}


def blank_handoff_request(params: Dict[str, Any]) -> Dict[str, Any]:
    """The handoff's `contract` block for a plan with no source media (ADR-151) whose renderer is not installed or cannot render here: the pinned tool and
    the codec the plan asked for; the clip is made by hyperframes-skill's template -> scene -> render, which the adapter runs once it is."""
    p = PINS["html_scene_render"]
    prov = p.provides()
    args = {k: params[k] for k in ("template", "style", "codec", "duration", "width", "height") if params.get(k) is not None}
    return {"package": p.package, "version": p.version, "source": p.source, "tool": p.tool, "capability": prov.get("id"), "lifecycle": prov.get("lifecycle"), "args": args,
            "steps": [f"hyperframes-skill/template {params.get('template') or 'style-<name>'} --values <title, subtitle, bpm, aspect>", "hyperframes-skill/scene <the request stretched to the length and the copy>",
                      f"hyperframes-skill/render <scene> --output clip --codec {params.get('codec') or 'h264'}"], "missing": [],
            "output": "a video file (.mp4 h264, or .mov ProRes 4444 with alpha), probed by the agent against the plan once it is rendered here",
            "next": "install hyperframes-skill (Node.js 22+, a headless Chromium) and plan again: the agent runs these steps itself", "note": p.note}


def check_pin_against(contract: Dict[str, Any], p: HandoffPin) -> List[str]:
    """What the handoff relies on in a live contract (a sibling checkout's): the identity, the tool in provides[], and every enum read
    from the pin. Non-empty: the pin is stale and must be taken again."""
    errs: List[str] = []
    sid = contract.get("skill_id") or (contract.get("skill") or {}).get("id")
    if sid != p.package:
        errs.append(f"skill_id {sid!r} != {p.package}")
    if not any(isinstance(x, dict) and x.get("tool_id") == p.tool for x in contract.get("provides") or []):
        errs.append(f"provides[] has no {p.tool}")
    pinned = p.contract()
    for hp in p.params:
        if hp.kind == "enum":
            try:
                live = hp.choices(contract)
            except (KeyError, TypeError) as e:
                errs.append(f"{hp.name}: not in the live contract ({e})")
                continue
            if live != hp.choices(pinned):
                errs.append(f"{hp.name}: pinned {hp.choices(pinned)} != live {live}")
    return errs
