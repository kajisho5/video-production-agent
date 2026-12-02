"""RemotionAdapter: the agent's boundary to remotion-ffmpeg-skill (ADR-093; remotion-ffmpeg-skill roadmap step 4, agent side: SkillSpec measured_motion ->
pipeline, CONFIRM).

    video-production-agent ─(plan step measured_motion)─→ RemotionAdapter ─(argv list, never a shell)─→
        `python <checkout>/scripts/pipeline.py <video> --project=<the user's Remotion project> --comp=<composition> [--captions=F] [--options=F]
         [--beats] [--conform] [--fast] [--aspect=A] [--fit=F] --out-dir=<job>/ops/<…>_motion --json --timeout=T`
          → analyze (ffmpeg-skill measurements) → render (Remotion, verified frame count / fps / size / audio) ; no --platform: the agent delivers

Protocol (remotion-ffmpeg-skill's own contract, `python scripts/_contract.py --json`, pinned from the v0.14.0 release tag in contract_0.21.1.json):
pipeline's inputSchema / flags / output (`timeline`, `render`, `look`, `verified`, `warnings`, `steps`), the shared output (`status`
completed | failed, `output`), the failure shape (`status: failed`, `error`, `kind` input | missing_tool | timeout | failed, exit 2 / 3 / 4 / 1).
doctor (`scripts/doctor.py --json [--project DIR]`) → `ok` and `checks[]` {check, ok, value, fix} (python, node, npm, ffmpeg-skill, ffmpeg and,
with --project, the project's Remotion install).

ADR-171 (remotion-ffmpeg-skill 0.21.0): the Emphasis composition takes `--words` (word timings), `--emphasis` (the words to emphasise) and `--emphasis-auto`
(`numbers`, `names`); the agent sends them as files the user names or as lists of its own (written next to the render, in the step's folder).

What the agent sends is only what the contract's inputSchema lists for pipeline, minus what the agent owns: no `platform` / `brand` / `chapters`
(delivery is the agent's), no `aspect` / `width` / `fit` (the frame stays the subject's), no `overwrite` (a fresh directory per job), no `input` list of several files (one subject's current picture). Every
value is checked before the process starts (the source and the user's files inside the allowed roots, the project a folder with a package.json, the
out dir inside the workspace, enums from the contract). The result is admitted only when it is about this request: status completed,
`verified` true, the render in the planned place on disk (`<stem>_<comp>.mp4`), its step list ending with the draw. Failures keep the Skill's
`kind` with the agent's recovery class."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...models import Operation, ToolResult
from ...skills.contract import SkillPackage, ToolSpec
from ..base import ToolAdapter, ToolError
from ..ffmpeg_skill.adapter import run_process_group
from ..color_grading.adapter import ALPHA_PIX_FMT_RE
from ..skill_process import ContractError, as_dict, breaking_drift as _breaking_drift, drift_report, one_json_document, same_file
from .locate import PACKAGE_ID, RemotionSkill, locate_remotion  # noqa: F401  (re-exported)

SKILL_ID = PACKAGE_ID
PREFIX = SKILL_ID + "/"
TOOL_PIPELINE = "remotion-ffmpeg-skill/pipeline"
# 0.15.0 (https://github.com/kajisho5/remotion-ffmpeg-skill v0.15.0, automatic re-pin 2026-11-27, ADR-117): si contract-diff additive; the gate takes 0.15.
# 0.19.0 (https://github.com/kajisho5/remotion-ffmpeg-skill v0.19.0, automatic re-pin 2026-11-28, ADR-117): si contract-diff additive; the gate takes 0.19.
# 0.21.0 (https://github.com/kajisho5/remotion-ffmpeg-skill v0.21.0, automatic re-pin 2026-11-29, ADR-117): si contract-diff additive; the gate takes 0.21.
SUPPORTED_SKILL_VERSIONS = ("0.12.", "0.13.", "0.14.", "0.15.", "0.19.", "0.21.")   # 0.13.0 (remotion-ffmpeg-skill #18, v0.13.0 d135b3b; ADR-107 addendum 14): analyze --emphasis /
                                              # --emphasis-auto, the timeline key `emphasis` and the Emphasis composition. Additive; the agent
                                              # does not plan Emphasis (it is not in COMPOSITIONS) and sends neither option
                                              # 0.14.0 (v0.14.0 e34a10d; ADR-107 addendum 31): per-tool `deterministic` / `idempotency_hint` and a
                                              # top-level `determinism` block. Additive; the agent reads neither
# the compositions that keep the source's clock (the agent's later steps and QA expect the length it planned); Jumpcut and Highlights cut the
# picture (their length is known only after the render) and are not planned here
COMPOSITIONS = ("Captioned", "PeakPulse", "Titled", "BeatMontage", "Karaoke", "Pip", "Emphasis")   # ADR-171: Emphasis (remotion-ffmpeg-skill 0.21.0 --words / --emphasis / --emphasis-auto) draws on the source's clock too
LAYER_COMPOSITIONS = ("Captioned", "Karaoke", "Titled")   # ADR-175: the compositions of this list that `--layers` splits (the Skill adds Emphasis and KineticType, which are not planned here)
CUTTING_COMPOSITIONS = ("Jumpcut", "Highlights")
# the inputSchema keys the agent may send; not aspect / width / fit (they change the frame the agent's later steps plan on)
SENT = ("project", "comp", "captions", "options", "beats", "conform", "fast", "font_file")
# ADR-175 (remotion-ffmpeg-skill 0.19.0+): `--layers`, one transparent ProRes 4444 file per graphic group and a layers@1 manifest beside the render. Sent only when a plan
# asks for it, so an older supported checkout (0.12 - 0.15) that has no such flag still passes the contract check and refuses only that request
OPTIONAL_SENT = ("layers",)
LAYERS_SCHEMA = "remotion-ffmpeg-skill/layers@1"
FILE_KEYS = ("captions", "options", "font_file")
# ADR-171: the emphasis options (0.21.0). Not in SENT: an older Skill has none of them, so they are checked against the live contract when they are used.
#   words / emphasis        -- the user's files; words_data / emphasis_data -- the same, as the agent's own lists (written as a file in the step's folder)
#   emphasis_auto           -- "numbers", "names" or "numbers,names": the captions' own numbers and capitalised / katakana names
EMPHASIS_ARGS = ("words", "emphasis", "emphasis_auto", "words_data", "emphasis_data")
EMPHASIS_FILE_KEYS = ("words", "emphasis")
EMPHASIS_AUTO = ("numbers", "names")
EMPHASIS_STYLES = ("pop", "color", "box")
MAX_WORDS = 20000
# the contract's failure kinds (conventions.errors) → the agent's recovery class
ERROR_CLASSES: Dict[str, str] = {"input": "INVALID_ARGS", "missing_tool": "TOOL_MISSING", "timeout": "TIMEOUT", "failed": "SKILL_ERROR"}
AGENT_ERRORS: Dict[str, str] = {"INVALID_REQUEST": "INVALID_ARGS", "INVALID_OUTPUT": "SKILL_ERROR", "TIMEOUT": "TIMEOUT"}
DEFAULT_TIMEOUT = 1800.0   # the contract's per-step default
PROCESS_MARGIN = 300.0
DRIFT_KEYS = ("skill_id", "version", "contract_version", "provides", "dependencies", "timeline_schema", "depends_on", "roles", "output_shared", "output_failure", "conventions")
DRIFT_TOOL_KEYS = ("role", "inputSchema", "flags", "output", "dry_run")
FATAL_DRIFT_KEYS = ("skill_id", "contract_version", "output_failure", "conventions")
FATAL_DRIFT_TOOL_KEYS = ("role", "flags", "output")
PINNED_CONTRACT_PATH = Path(__file__).with_name("contract_0.21.1.json")


def pinned_contract() -> Dict[str, Any]:
    return json.loads(PINNED_CONTRACT_PATH.read_text(encoding="utf-8"))


def recovery_class(code: str) -> str:
    return ERROR_CLASSES.get(code) or AGENT_ERRORS.get(code) or "SKILL_ERROR"


def _tool(contract: Dict[str, Any], name: str) -> Dict[str, Any]:
    return next((t for t in contract.get("tools") or [] if isinstance(t, dict) and t.get("name") == name), {})


def check_contract(contract: Any) -> List[str]:
    """What the adapter relies on, refused (never patched) when it does not hold: identity, contract and Skill version, pipeline as an orchestration
    whose inputSchema and flags carry every key the agent sends (and the composition enum it allows), whose result names the render and its
    verification, the shared failure shape and its exit codes, and doctor."""
    errs: List[str] = []
    if not isinstance(contract, dict):
        return ["contract is not an object"]
    if contract.get("skill_id") != SKILL_ID:
        errs.append(f"skill_id {contract.get('skill_id')!r} != {SKILL_ID}")
    if not str(contract.get("contract_version") or "").startswith("1."):
        errs.append(f"contract_version {contract.get('contract_version')!r} is not 1.x")
    ver = str(contract.get("version") or "")
    if not ver.startswith(SUPPORTED_SKILL_VERSIONS):
        errs.append(f"skill version {ver!r} not in supported range {SUPPORTED_SKILL_VERSIONS}")
    p = _tool(contract, "pipeline")
    if not p:
        return errs + ["contract lacks tool pipeline"]
    if p.get("role") != "orchestration":
        errs.append("pipeline must declare role orchestration")
    props = as_dict(as_dict(p.get("inputSchema")).get("properties"))
    flags = as_dict(p.get("flags"))
    missing = [k for k in SENT + ("out_dir", "timeout", "json") if k not in flags or (k not in props and k != "json")]
    if missing:
        errs.append(f"pipeline lacks {missing} in its inputSchema / flags")
    result = as_dict(as_dict(p.get("output")).get("result"))
    if not all(k in result for k in ("render", "verified", "steps")):
        errs.append("pipeline's result does not name render / verified / steps")
    fail = as_dict(contract.get("output_failure"))
    if not all(k in fail for k in ("status", "error", "kind")):
        errs.append("output_failure must carry status / error / kind")
    codes = as_dict(as_dict(contract.get("conventions")).get("errors"))
    for k in ERROR_CLASSES:
        if not isinstance(codes.get(k), int):
            errs.append(f"conventions.errors lacks {k}")
    if not _tool(contract, "doctor"):
        errs.append("contract lacks tool doctor")
    return errs


def _used(c: Dict[str, Any]) -> Dict[str, Any]:
    return dict(c, tools=[t for t in c.get("tools") or [] if isinstance(t, dict) and t.get("name") in ("pipeline", "doctor")])


def drift(live: Dict[str, Any], pinned: Optional[Dict[str, Any]] = None) -> List[str]:
    return drift_report(_used(live), _used(pinned or pinned_contract()), DRIFT_KEYS, "tools", "name", DRIFT_TOOL_KEYS)


def breaking_drift(live: Dict[str, Any], pinned: Optional[Dict[str, Any]] = None) -> List[str]:
    return _breaking_drift(_used(live), _used(pinned or pinned_contract()), FATAL_DRIFT_KEYS, "tools", "name", FATAL_DRIFT_TOOL_KEYS)


PACKAGE = SkillPackage(
    skill_id=SKILL_ID, name="remotion-ffmpeg-skill", version="",
    description="Motion graphics on real footage with Remotion, timed from ffmpeg-skill measurements (captions, pulses on peaks / beats, picture-in-picture, "
                "titles); every render verified against its timeline (EXPERIMENTAL; Remotion's own licence applies to companies over 3 people)",
    capabilities=["remotion-ffmpeg-skill"],
    tools=[ToolSpec(TOOL_PIPELINE, SKILL_ID, description="Measure (analyze) then draw (render) one composition over a video, verified", required_capabilities=["remotion-ffmpeg-skill:PIPELINE"],
                    inputs=["input"], produces_output=True, deterministic=False, result_keys=["render", "timeline", "look", "verified", "warnings", "steps"])],
    repository="kajisho5/remotion-ffmpeg-skill", role="measurement-driven Remotion compositions over the footage")


# a production with no source media (ADR-152): the compositions that draw the copy from nothing, and what the blank run takes of the contract's pipeline
BLANK_COMPOSITIONS = ("Captioned", "Titled")
BLANK_ARGS = ("comp", "project", "duration", "size", "cards", "music", "beats", "style", "font_file")


def blank_name(comp: str) -> str:
    """Where pipeline.py writes a blank render with no music (its own rule: `<out-dir>/blank_<comp>.mp4`; with music the music's stem leads instead)."""
    return f"blank_{comp}.mp4"


def srt_of(cards: List[Dict[str, Any]], duration: float) -> str:
    """The cards as an SRT, each card on screen for its equal share of the length (the cue file Captioned reads; text kept as written)."""
    def ts(x: float) -> str:
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    n = len(cards)
    rows = []
    for k, c in enumerate(cards):
        a, b = duration * k / n, duration * (k + 1) / n
        text = str(c.get("title") or "") + (("\n" + str(c["subtitle"])) if c.get("subtitle") else "")
        rows.append(f"{k + 1}\n{ts(a)} --> {ts(b)}\n{text}\n")
    return "\n".join(rows)


def chapters_of(cards: List[Dict[str, Any]], duration: float) -> str:
    """The cards as `TIME TITLE` lines (YouTube's chapter format, the file Titled reads), one card per equal share."""
    n = len(cards)
    rows = []
    for k, c in enumerate(cards):
        t = int(round(duration * k / n))
        rows.append(f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d} {c.get('title')}" if t >= 3600 else f"{t // 60}:{t % 60:02d} {c.get('title')}")
    return "\n".join(rows) + "\n"


def render_name(input_path: str, comp: str) -> str:
    """Where pipeline.py writes the render (its own rule: `<out-dir>/<input stem>_<comp>.mp4`)."""
    return f"{Path(input_path).stem}_{comp}.mp4"


class RemotionAdapter(ToolAdapter):
    def __init__(self, skill: RemotionSkill, workspace: Optional[str] = None, allowed_inputs: Optional[List[str]] = None, path_policy: Any = None,
                 timeout: float = DEFAULT_TIMEOUT):
        self.skill = skill
        self.name = SKILL_ID
        self.workspace = os.path.realpath(os.path.abspath(workspace)) if workspace else None
        self.allowed_inputs = [os.path.realpath(os.path.abspath(p)) for p in (allowed_inputs or [])]
        self.policy = path_policy
        self.default_timeout = float(timeout)
        self.contract = self._fetch_contract()
        errs = check_contract(self.contract)
        if errs:
            raise ContractError("incompatible remotion-ffmpeg-skill contract: " + "; ".join(errs))
        self.version = str(self.contract.get("version"))
        self.tools = {TOOL_PIPELINE: True}
        self.enums = {k: list(v.get("enum") or []) for k, v in as_dict(as_dict(_tool(self.contract, "pipeline").get("inputSchema")).get("properties")).items()
                      if isinstance(v, dict) and v.get("enum")}
        self._doctor: Optional[Dict[str, Any]] = None

    def _call(self, script: str, argv: List[str], timeout: Optional[float]) -> Tuple[int, str, str]:
        return run_process_group(self.skill.script(script) + list(argv), timeout=timeout)

    def _fetch_contract(self) -> Dict[str, Any]:
        code, out, err = self._call("_contract", ["--json"], 60.0)
        if code != 0:
            raise ContractError(f"remotion-ffmpeg-skill _contract.py --json failed (exit {code}): {err.strip()[-300:]}")
        return one_json_document(out, "remotion-ffmpeg-skill contract")

    def doctor(self) -> Dict[str, Any]:
        """`doctor.py --json` (no project: the machine): ok when python / node / npm / ffmpeg-skill / ffmpeg all check; `status` ok or fail."""
        if self._doctor is not None:
            return self._doctor
        code, out, err = self._call("doctor", ["--json"], 300.0)
        try:
            doc = one_json_document(out, "remotion-ffmpeg-skill doctor")
        except ToolError as e:
            doc = {"ok": False, "checks": [], "problems": [f"doctor produced no document (exit {code}): {e} {err.strip()[-200:]}"]}
        bad = [c for c in doc.get("checks") or [] if isinstance(c, dict) and not c.get("ok")]
        self._doctor = dict(doc, status="ok" if doc.get("ok") is True and not bad else "fail",
                            problems=[str(p) for p in doc.get("problems") or []] + [f"{c.get('check')}: {c.get('value')} ({c.get('fix')})" for c in bad])
        return self._doctor

    def operation_status(self, doc: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        return {"PIPELINE": "supported" if (doc or self.doctor()).get("status") == "ok" else "unavailable"}

    def operation_evidence(self, doc: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
        doc = doc or self.doctor()
        bad = [c for c in doc.get("checks") or [] if isinstance(c, dict) and not c.get("ok")]
        ev: Dict[str, Any] = {"ready": doc.get("status") == "ok"}
        if bad:
            ev.update(code="missing_tool", install=" ".join(str(c.get("fix") or "") for c in bad)[:600], detail="; ".join(f"{c.get('check')}: {c.get('value')}" for c in bad)[:300])
        return {"PIPELINE": ev}

    def project_status(self, project: str) -> Dict[str, Any]:
        """`doctor.py --json --project DIR`: whether that Remotion project is installed (its own check and fix line)."""
        code, out, _ = self._call("doctor", ["--json", f"--project={project}"], 300.0)
        try:
            doc = one_json_document(out, "remotion-ffmpeg-skill doctor --project")
        except ToolError as e:
            return {"ok": False, "fix": str(e)}
        c = next((c for c in doc.get("checks") or [] if isinstance(c, dict) and c.get("check") == "remotion project"), None)
        return {"ok": bool(c and c.get("ok")), "fix": (c or {}).get("fix") or "", "value": (c or {}).get("value")}

    def drift(self) -> List[str]:
        return drift(self.contract)

    def breaking_drift(self) -> List[str]:
        return breaking_drift(self.contract)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version, "skill": self.skill.describe(), "tools": [TOOL_PIPELINE], "drift": self.drift()}

    def package(self) -> SkillPackage:
        return SkillPackage(PACKAGE.skill_id, PACKAGE.name, self.version, PACKAGE.description, list(PACKAGE.capabilities),
                            [ToolSpec(**{**t.__dict__, "version": self.version}) for t in PACKAGE.tools], PACKAGE.repository, PACKAGE.role)

    def supports(self, tool: str) -> bool:
        return tool in self.tools

    def measure(self, tool: str, args: Dict[str, Any], paths: Optional[Dict[str, str]] = None, timeout: Optional[float] = None) -> ToolResult:
        return self._fail(Operation(tool=tool, args=args, inputs=[], outputs=[], kind="measure"), 1, False, time.time(), 2, "INVALID_REQUEST",
                          "remotion-ffmpeg-skill is a plan step (it renders), never a measurement")

    def _within(self, root: str, p: str) -> bool:
        return os.path.normcase(p) == os.path.normcase(root) or os.path.normcase(p).startswith(os.path.normcase(root).rstrip(os.sep) + os.sep)

    def _user_path(self, raw: Any, what: str, paths: Dict[str, str], directory: bool = False) -> str:
        p = paths.get(raw, raw) if isinstance(raw, str) else raw
        if not isinstance(p, str) or not p.strip() or "\x00" in p or "\n" in p:
            raise ToolError(f"{what} must be a non-empty single-line path")
        resolved = os.path.realpath(os.path.abspath(p))
        roots = self.allowed_inputs + ([self.workspace] if self.workspace else [])
        if roots and not any(self._within(r, resolved) for r in roots):
            raise ToolError(f"{what} is outside the allowed input roots: {os.path.basename(p)}")
        if (directory and not os.path.isdir(resolved)) or (not directory and not os.path.isfile(resolved)):
            raise ToolError(f"{what} not found: {os.path.basename(p)}")
        return resolved

    def build(self, op: Operation, paths: Dict[str, str], timeout: Optional[float] = None) -> Dict[str, Any]:
        args = dict(op.args)
        if op.tool != TOOL_PIPELINE:
            raise ToolError(f"{SKILL_ID} adapter does not support {op.tool}")
        if "blank" in args:   # ADR-152: a production with no source media
            return self._build_blank(args, paths, timeout)
        unknown = sorted(k for k in args if k not in SENT + OPTIONAL_SENT + EMPHASIS_ARGS + ("input", "output"))
        if unknown:
            raise ToolError(f"unknown pipeline argument(s) {unknown} (the agent sends only {', '.join(SENT + EMPHASIS_ARGS)}: delivery, brand and chapters are its own)")
        src = self._user_path(args.get("input"), "input", paths)
        comp = args.get("comp")
        if comp not in COMPOSITIONS:
            raise ToolError(f"comp {comp!r} is not one of {', '.join(COMPOSITIONS)}" + (" (it cuts the picture: its length is not known before the render)" if comp in CUTTING_COMPOSITIONS else ""))
        project = self._user_path(args.get("project"), "project", paths, directory=True)
        if not os.path.isfile(os.path.join(project, "package.json")):
            raise ToolError(f"project {os.path.basename(project)} is not a Remotion project (no package.json: make it with init.py)")
        out = paths.get(args.get("output"), args.get("output")) if isinstance(args.get("output"), str) else None
        if not out:
            raise ToolError("output missing")
        out = os.path.realpath(os.path.abspath(out))
        if not self.workspace or not self._within(self.workspace, out):
            raise ToolError(f"output is outside the workspace: {os.path.basename(out)}")
        if os.path.basename(out) != render_name(src, comp):
            raise ToolError(f"output {os.path.basename(out)} is not where pipeline.py writes the render ({render_name(src, comp)})")
        if self.policy is not None:
            self.policy.check_output(out, [src])
        argv = [src, f"--project={project}", f"--comp={comp}"]
        for k in FILE_KEYS:
            if args.get(k) is not None:
                argv.append(f"--{k.replace('_', '-')}={self._user_path(args[k], k, paths)}")
        for k in ("beats", "conform", "fast", "layers"):
            if args.get(k) is not None:
                if not isinstance(args[k], bool):
                    raise ToolError(f"{k} must be true / false")
                if args[k]:
                    if k in OPTIONAL_SENT and k not in _pipeline_props(self.contract):
                        raise ToolError(f"the installed remotion-ffmpeg-skill ({self.version}) has no pipeline --{k}, which this step needs (0.19.0 or later)")
                    argv.append(f"--{k}")
        inline = self._emphasis_argv(args, argv, os.path.dirname(out), paths, comp)
        t = max(1.0, min(86400.0, float(timeout or self.default_timeout)))
        argv += [f"--out-dir={os.path.dirname(out)}", "--json", f"--timeout={t:g}"]
        layers = None
        if args.get("layers") is True:
            if comp not in LAYER_COMPOSITIONS:
                raise ToolError(f"layers: {comp} has no graphic groups to split ({', '.join(LAYER_COMPOSITIONS)} do)")
            layers = {"manifest": str(Path(out).with_suffix("")) + ".layers.json", "directory": str(Path(out).with_suffix("")) + ".layers"}   # where pipeline.py / render.py write them
        return {"argv": argv, "output": out, "timeout": t, "comp": comp, "layers": layers, "inline_files": inline}

    def _emphasis_argv(self, args: Dict[str, Any], argv: List[str], out_dir: str, paths: Dict[str, str], comp: str) -> Dict[str, str]:
        """ADR-171: --words / --emphasis / --emphasis-auto (remotion-ffmpeg-skill 0.21.0), added to `argv`; returns {path: text} of the files the agent writes itself
        (word timings and emphasised words it holds as lists), written by run() only when the step really runs. Every value is checked before a process starts: the
        Skill's own refusals (an emphasised word that is not a whole, timed word of a caption cue) are kept as its own."""
        given = [k for k in EMPHASIS_ARGS if args.get(k) is not None]
        if not given and comp != "Emphasis":
            return {}
        props = as_dict(_pipeline_props(self.contract))
        if any(k not in props for k in ("words", "emphasis", "emphasis_auto")):
            raise ToolError(f"remotion-ffmpeg-skill {self.version} has no --words / --emphasis / --emphasis-auto (0.21 and later)")
        if comp != "Emphasis":
            raise ToolError(f"{', '.join(given)}: only the Emphasis composition draws emphasised words (comp is {comp})")
        if (args.get("words") is None) == (args.get("words_data") is None):
            raise ToolError("Emphasis needs the word timings: exactly one of words (a file) or words_data (a list)")
        if args.get("emphasis") is not None and args.get("emphasis_data") is not None:
            raise ToolError("give emphasis (a file) or emphasis_data (a list), not both")
        if args.get("emphasis") is None and args.get("emphasis_data") is None and args.get("emphasis_auto") is None:
            raise ToolError("Emphasis needs the words to emphasise (emphasis / emphasis_data) or the kinds to find in the captions (emphasis_auto)")
        inline: Dict[str, str] = {}
        if args.get("words") is not None:
            argv.append(f"--words={self._user_path(args['words'], 'words', paths)}")
        else:
            wd = args["words_data"]
            if not isinstance(wd, list) or not wd or len(wd) > MAX_WORDS:
                raise ToolError(f"words_data must be a list of 1 to {MAX_WORDS} timed words")
            prev = -1.0
            for i, w in enumerate(wd):
                ok = (isinstance(w, dict) and set(w) <= {"text", "start", "end"} and isinstance(w.get("text"), str) and w["text"].strip() and "\x00" not in w["text"]
                      and all(isinstance(w.get(k), (int, float)) and not isinstance(w.get(k), bool) for k in ("start", "end")))
                if not ok or not 0 <= float(w["start"]) < float(w["end"]) or float(w["start"]) < prev:
                    raise ToolError(f"words_data[{i}] must be {{text, start, end}} in seconds, in time order, ending after it starts")
                prev = float(w["start"])
            path = os.path.join(out_dir, "emphasis.words.json")
            inline[path] = json.dumps([{"text": w["text"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)} for w in wd], ensure_ascii=False)
            argv.append(f"--words={path}")
        if args.get("emphasis") is not None:
            argv.append(f"--emphasis={self._user_path(args['emphasis'], 'emphasis', paths)}")
        elif args.get("emphasis_data") is not None:
            ed = args["emphasis_data"]
            if not isinstance(ed, list) or not ed or len(ed) > 500:
                raise ToolError("emphasis_data must be a list of 1 to 500 words")
            for i, e in enumerate(ed):
                if isinstance(e, str):
                    if not e.strip():
                        raise ToolError(f"emphasis_data[{i}] is empty")
                    continue
                if (not isinstance(e, dict) or set(e) - {"text", "at", "style"} or not isinstance(e.get("text"), str) or not e["text"].strip()
                        or (e.get("at") is not None and (isinstance(e["at"], bool) or not isinstance(e["at"], (int, float))))
                        or (e.get("style") is not None and e["style"] not in EMPHASIS_STYLES)):
                    raise ToolError(f"emphasis_data[{i}] must be a word or {{text, at?, style? ({', '.join(EMPHASIS_STYLES)})}}")
            path = os.path.join(out_dir, "emphasis.words-to-emphasise.json")
            inline[path] = json.dumps(ed, ensure_ascii=False)
            argv.append(f"--emphasis={path}")
        if args.get("emphasis_auto") is not None:
            kinds = [k.strip() for k in str(args["emphasis_auto"]).split(",") if k.strip()]
            if not kinds or any(k not in EMPHASIS_AUTO for k in kinds) or len(set(kinds)) != len(kinds):
                raise ToolError(f"emphasis_auto must be {' and / or '.join(EMPHASIS_AUTO)} (comma-separated), got {args['emphasis_auto']!r}")
            argv.append(f"--emphasis-auto={','.join(kinds)}")
        return inline

    def _build_blank(self, args: Dict[str, Any], paths: Dict[str, str], timeout: Optional[float]) -> Dict[str, Any]:
        b = args.get("blank")
        extra = sorted(k for k in args if k not in ("blank", "output"))
        if not isinstance(b, dict) or extra:
            raise ToolError(f"a blank production takes blank / output, got {extra or 'no blank object'}")
        unknown = sorted(k for k in b if k not in BLANK_ARGS)
        if unknown:
            raise ToolError(f"unknown blank argument(s) {unknown}; known: {', '.join(BLANK_ARGS)}")
        comp = b.get("comp")
        if comp not in BLANK_COMPOSITIONS:
            raise ToolError(f"comp {comp!r} cannot draw from nothing here: one of {', '.join(BLANK_COMPOSITIONS)}")
        dur = b.get("duration")
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not 1 <= float(dur) <= 600:
            raise ToolError(f"duration must be 1-600 seconds, got {dur!r}")
        size = b.get("size")
        if not isinstance(size, str) or not re.match(r"^\d{3,4}x\d{3,4}$", size) or any(int(x) % 2 for x in size.split("x")):
            raise ToolError(f"size must be WxH with even sides (e.g. 1080x1920), got {size!r}")
        cards = b.get("cards")
        if not isinstance(cards, list) or not cards or any(not isinstance(c, dict) or not str(c.get("title") or "").strip() for c in cards):
            raise ToolError("cards must be a non-empty list of {title, subtitle?}")
        project = self._user_path(b.get("project"), "project", paths, directory=True)
        if not os.path.isfile(os.path.join(project, "package.json")):
            raise ToolError(f"project {os.path.basename(project)} is not a Remotion project (no package.json: make it with init.py)")
        out = paths.get(args.get("output"), args.get("output")) if isinstance(args.get("output"), str) else None
        if not out:
            raise ToolError("output missing")
        out = os.path.realpath(os.path.abspath(out))
        if not self.workspace or not self._within(self.workspace, out):
            raise ToolError(f"output is outside the workspace: {os.path.basename(out)}")
        out_dir = os.path.dirname(out)
        argv = [f"--blank={float(dur):g}", f"--size={size}", f"--project={project}", f"--comp={comp}"]
        cue_file = os.path.join(out_dir, "blank.cards.srt" if comp == "Captioned" else "blank.chapters.txt")
        argv.append(f"--{'captions' if comp == 'Captioned' else 'chapters'}={cue_file}")
        if b.get("style") is not None:
            if b["style"] not in as_dict(_pipeline_props(self.contract).get("style")).get("enum", []):
                raise ToolError(f"style {b['style']!r} is not one of the contract's: {as_dict(_pipeline_props(self.contract).get('style')).get('enum')}")
            argv.append(f"--style={b['style']}")
        music = self._user_path(b["music"], "music", paths) if b.get("music") is not None else None
        if music:
            argv.append(f"--music={music}")
        if b.get("beats") is True:
            if not music:
                raise ToolError("beats measure the music's beat grid: give the music")
            argv.append("--beats")
        if b.get("font_file") is not None:
            argv.append(f"--font-file={self._user_path(b['font_file'], 'font_file', paths)}")
        t = max(1.0, min(86400.0, float(timeout or self.default_timeout)))
        argv += [f"--out-dir={out_dir}", "--json", f"--timeout={t:g}"]
        if self.policy is not None:
            self.policy.check_output(out, [p for p in (music,) if p])
        return {"blank": True, "argv": argv, "out_dir": out_dir, "timeout": t, "comp": comp, "cue_file": cue_file, "duration": float(dur), "cards": cards, "size": size,
                "music": music, "output": out}

    def preview(self, op: Operation, paths: Dict[str, str]) -> List[str]:
        try:
            return [" ".join(["pipeline.py"] + self.build(op, paths)["argv"])]
        except ToolError as e:
            return [f"<refused: {e}>"]

    def _run_blank(self, op: Operation, b: Dict[str, Any], t0: float, dry_run: bool, attempt: int) -> ToolResult:
        command = " ".join(["pipeline.py"] + b["argv"])
        if dry_run:
            return ToolResult(op.id, op.tool, True, 0, None, {"skill": {"id": SKILL_ID, "version": self.version}, "status": "dry_run", "commands": [command]},
                              [command], "", round(time.time() - t0, 3), attempt, True)
        if "blank" not in as_dict(_pipeline_props(self.contract)):
            return self._fail(op, attempt, dry_run, t0, 127, "missing_tool", f"remotion-ffmpeg-skill {self.version} has no --blank (0.19 and later)")
        Path(b["out_dir"]).mkdir(parents=True, exist_ok=True)
        # the cue file is the agent's own intermediate (the cards as written), in the step's job folder
        Path(b["cue_file"]).write_text(srt_of(b["cards"], b["duration"]) if b["comp"] == "Captioned" else chapters_of(b["cards"], b["duration"]), encoding="utf-8")
        code, out, err = self._call("pipeline", b["argv"], b["timeout"] * 3 + PROCESS_MARGIN)
        tail = "\n".join(err.strip().splitlines()[-12:])
        if code == 124:
            return self._fail(op, attempt, dry_run, t0, 124, "TIMEOUT", "remotion-ffmpeg-skill pipeline exceeded its time limit", retryable=True)
        try:
            doc = one_json_document(out, "remotion-ffmpeg-skill pipeline")
        except ToolError as e:
            return self._fail(op, attempt, dry_run, t0, code if code else 9, "INVALID_OUTPUT", f"{e} (exit {code}) {tail[-300:]}".strip())
        if doc.get("status") != "completed":
            kind = str(doc.get("kind") or "failed")
            return self._fail(op, attempt, dry_run, t0, code if code else 1, kind if kind in ERROR_CLASSES else "failed", str(doc.get("error") or tail or "")[:1200], retryable=kind == "timeout")
        render = str(doc.get("render") or "")
        why: List[str] = []
        if doc.get("verified") is not True:
            why.append("the render is not verified against its timeline")
        if not render or os.path.dirname(os.path.realpath(render)) != os.path.realpath(b["out_dir"]) or not os.path.basename(render).endswith(f"_{b['comp']}.mp4"):
            why.append(f"render {os.path.basename(render)!r} is not a {b['comp']} render in the step's folder")
        elif not os.path.isfile(render) or os.path.getsize(render) == 0:
            why.append("the render is missing or empty although the Skill reported success")
        steps = [as_dict(s).get("step") for s in doc.get("steps") or []]
        if steps[-1:] != ["draw"]:
            why.append(f"the steps {steps} do not end with the draw")
        if why or code != 0:
            return self._fail(op, attempt, dry_run, t0, code if code else 9, "INVALID_OUTPUT", "remotion-ffmpeg-skill result not admitted: " + "; ".join(why or [f"exit {code} with a completed result"]))
        data = {"skill": {"id": SKILL_ID, "version": self.version}, "status": "ok", "blank": True, "comp": b["comp"], "output": os.path.realpath(render), "render": os.path.realpath(render),
                "verified": True, "look": doc.get("look"), "timeline": doc.get("timeline"), "size": b["size"], "duration": b["duration"], "cards": len(b["cards"]),
                "warnings": [str(w)[:600] for w in doc.get("warnings") or []], "steps": [{k: as_dict(s).get(k) for k in ("step", "status")} for s in doc.get("steps") or []],
                "commands": [command]}
        return ToolResult(op.id, op.tool, True, 0, os.path.realpath(render), data, [command], tail, round(time.time() - t0, 3), attempt, False)

    def _fail(self, op: Operation, attempt: int, dry_run: bool, t0: float, exit_code: int, code: str, message: str, retryable: bool = False) -> ToolResult:
        data: Dict[str, Any] = {"skill": {"id": SKILL_ID, "version": self.version}, "status": "failed",
                                "error": {"code": code, "message": message[:1200], "retryable": bool(retryable), "exit_code": exit_code, "recovery_class": recovery_class(code)}}
        return ToolResult(op.id, op.tool, False, exit_code, None, data, [], f"{SKILL_ID} [{code}] {message[:600]}", round(time.time() - t0, 3), attempt, dry_run)

    def run(self, op: Operation, paths: Dict[str, str], timeout: Optional[float] = None, dry_run: bool = False, attempt: int = 1) -> ToolResult:
        t0 = time.time()
        try:
            b = self.build(op, paths, timeout)
        except ToolError as e:
            return self._fail(op, attempt, dry_run, t0, 2, "INVALID_REQUEST", str(e))
        if b.get("blank"):
            return self._run_blank(op, b, t0, dry_run, attempt)
        command = " ".join(["pipeline.py"] + b["argv"])
        if dry_run:
            return ToolResult(op.id, op.tool, True, 0, None, {"skill": {"id": SKILL_ID, "version": self.version}, "status": "dry_run", "commands": [command]},
                              [command], "", round(time.time() - t0, 3), attempt, True)
        Path(b["output"]).parent.mkdir(parents=True, exist_ok=True)
        for path, text in (b.get("inline_files") or {}).items():   # ADR-171: the agent's own word lists, in the step's folder
            Path(path).write_text(text, encoding="utf-8")
        code, out, err = self._call("pipeline", b["argv"], b["timeout"] * 3 + PROCESS_MARGIN)   # measure + draw, each within its own --timeout
        tail = "\n".join(err.strip().splitlines()[-12:])
        if code == 124:
            return self._fail(op, attempt, dry_run, t0, 124, "TIMEOUT", "remotion-ffmpeg-skill pipeline exceeded its time limit", retryable=True)
        try:
            doc = one_json_document(out, "remotion-ffmpeg-skill pipeline")
        except ToolError as e:
            return self._fail(op, attempt, dry_run, t0, code if code else 9, "INVALID_OUTPUT", f"{e} (exit {code}) {tail[-300:]}".strip())
        if doc.get("status") != "completed":
            kind = str(doc.get("kind") or "failed")
            return self._fail(op, attempt, dry_run, t0, code if code else 1, kind if kind in ERROR_CLASSES else "failed", str(doc.get("error") or tail or "")[:1200],
                              retryable=kind == "timeout")
        why: List[str] = []
        if doc.get("verified") is not True:
            why.append("the render is not verified against its timeline")
        if not same_file(str(doc.get("render") or ""), b["output"]) or not same_file(str(doc.get("output") or ""), b["output"]):
            why.append(f"render {os.path.basename(str(doc.get('render') or ''))!r} is not the planned {os.path.basename(b['output'])} (no delivery was asked)")
        if not os.path.isfile(b["output"]) or os.path.getsize(b["output"]) == 0:
            why.append("the render is missing or empty although the Skill reported success")
        steps = [as_dict(s).get("step") for s in doc.get("steps") or []]
        if steps[-1:] != ["draw"]:
            why.append(f"the steps {steps} do not end with the draw")
        if why or code != 0:
            return self._fail(op, attempt, dry_run, t0, code if code else 9, "INVALID_OUTPUT", "remotion-ffmpeg-skill result not admitted: " + "; ".join(why or [f"exit {code} with a completed result"]))
        layers = None
        if b.get("layers"):
            layers, lwhy = self._admit_layers(doc.get("layers"), b)
            if lwhy:
                return self._fail(op, attempt, dry_run, t0, code if code else 9, "INVALID_OUTPUT", "remotion-ffmpeg-skill layers not admitted: " + "; ".join(lwhy))
        data = {"skill": {"id": SKILL_ID, "version": self.version}, "status": "ok", "comp": b["comp"], "render": b["output"], "verified": True,
                "look": doc.get("look"), "warnings": [str(w)[:600] for w in doc.get("warnings") or []],
                "steps": [{k: as_dict(s).get(k) for k in ("step", "status")} for s in doc.get("steps") or []], "commands": [command]}
        if layers is not None:
            data["layers"] = layers
        return ToolResult(op.id, op.tool, True, 0, b["output"], data, [command], tail, round(time.time() - t0, 3), attempt, False)

    def _admit_layers(self, got: Any, b: Dict[str, Any]) -> "Tuple[Optional[Dict[str, Any]], List[str]]":
        """ADR-175: the layers a `--layers` run reports, read back from the files: the manifest is the planned `<render>.layers.json` and a layers@1 document of
        this composition; every layer file is a ProRes 4444 .mov with an alpha plane inside `<render>.layers/`, and all of them (and the manifest) agree on the frame
        count; the manifest's frames equal the composite's. A claim the files do not bear out is refused, never repaired."""
        why: List[str] = []
        got = as_dict(got)
        want = b["layers"]
        man = str(got.get("manifest") or "")
        files = [str(f) for f in got.get("files") or []]
        if not same_file(man, want["manifest"]) or not os.path.isfile(want["manifest"]):
            return None, [f"the manifest {os.path.basename(man) or '(none)'!r} is not the planned {os.path.basename(want['manifest'])}"]
        try:
            doc = as_dict(json.loads(Path(want["manifest"]).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None, [f"{os.path.basename(want['manifest'])} is not JSON"]
        rows = [as_dict(x) for x in doc.get("layers") or []]
        # ADR-183 (measured on 0.21.0, Titled): a group with nothing on screen in this timeline is listed with no file and its reason (`skipped`); it is not a layer
        skipped = [r for r in rows if r.get("file") is None and isinstance(r.get("skipped"), str) and r["skipped"] and not r.get("times")]
        rows = [r for r in rows if not any(r is x for x in skipped)]
        if doc.get("schema") != LAYERS_SCHEMA:
            why.append(f"manifest schema {doc.get('schema')!r} is not {LAYERS_SCHEMA}")
        if doc.get("composition") != b["comp"]:
            why.append(f"manifest composition {doc.get('composition')!r} is not {b['comp']}")
        if not rows:
            why.append("the manifest names no layer")
        if sorted(os.path.realpath(f) for f in files) != sorted(os.path.realpath(str(r.get("file") or "")) for r in rows):
            why.append("the files the Skill reported are not the files its manifest names")
        frames = doc.get("frames")
        for r in rows:
            f = str(r.get("file") or "")
            if not os.path.isfile(f) or os.path.getsize(f) == 0:
                why.append(f"layer file {os.path.basename(f)!r} is missing or empty")
            elif not self._within(want["directory"], f):
                why.append(f"layer file {os.path.basename(f)!r} is outside {os.path.basename(want['directory'])}")
            if r.get("frames") != frames:
                why.append(f"layer {r.get('group')!r} has {r.get('frames')} frames, the manifest {frames}")
            if "prores" not in str(r.get("codec") or "").lower() or not ALPHA_PIX_FMT_RE.match(str(r.get("pix_fmt") or "")):
                why.append(f"layer {r.get('group')!r} is {r.get('codec')!r} {r.get('pix_fmt')!r}, not ProRes with an alpha plane")
        out = {"manifest": want["manifest"], "directory": want["directory"], "files": [str(r.get("file")) for r in rows], "groups": [r.get("group") for r in rows],
               "frames": frames, "fps": doc.get("fps"), "width": doc.get("width"), "height": doc.get("height"), "codec": sorted({str(r.get("codec")) for r in rows}),
               "pix_fmt": sorted({str(r.get("pix_fmt")) for r in rows}), "composite": doc.get("composite"),
               "skipped": [{"group": r.get("group"), "reason": r.get("skipped")} for r in skipped]}
        return out, why


def _pipeline_props(contract: Dict[str, Any]) -> Dict[str, Any]:
    tool = next((t for t in contract.get("tools") or [] if isinstance(t, dict) and t.get("name") == "pipeline"), {})
    return as_dict(as_dict(tool.get("inputSchema")).get("properties"))


def comp_ok(comp: Any) -> bool:
    return isinstance(comp, str) and re.match(r"^[A-Za-z][A-Za-z0-9]{0,63}$", comp) is not None and comp in COMPOSITIONS
