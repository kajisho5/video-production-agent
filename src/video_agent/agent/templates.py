"""Pipeline templates (roadmap step 16, ADR-170).

    approved plan  --save-->  <workspace>/templates/<name>.json  --plan --template <name> <inputs>-->  a new plan for other media

A template is what made one approved plan good, without the media it was made from:

- **requirements**: the `--set` keys the plan was made with (the explicit keys, the brief's keys and the stored preferences that applied),
  each value either a literal or a parameter (`{"$param": "name"}`). A value that is a media path, or holds one, is always a parameter and
  never saved; the plan's inputs are never saved. Any other key can be made a parameter by name when the template is saved.
- **steps**: the plan's step order as `skill | tool | target` signatures. A plan made from the template is compared with it and says where
  it differs (a measurement can legitimately change the plan: a clip already on target needs no loudness step). The difference is reported,
  never hidden, and never corrected.
- **approval floors**: the decision subjects whose approval was CONFIRM. A plan made from the template never has a weaker approval for
  them than the template. A floor only raises AUTO to CONFIRM; it never lowers anything and never makes a BLOCK.

Using a template validates it against the contracts as they are now (`validate`): the schema of the file, no media path in it, every
step's skill is still a skill of the registry, the profile exists, and every requirement it would send passes the same gate as `--set`
(`service._check_requirement_keys`: a key or parameter a Skill's contract no longer has is refused with that gate's reason). Nothing is
planned when a template is refused.

What a plan made from a template records: `request.args.template` (name, revision, digest, floors, expected steps; so `revise` applies the
same floors to every later version without reading the store again) and `provenance.template` (the parameters used, the keys overridden by
`--set`, the floors that raised a decision, the step comparison).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..models import now_iso

SCHEMA = "video-agent/pipeline-template@1"
PURPOSES = ("conference-talk", "interview", "vertical-short", "event-recap", "other")
LEVELS = ("AUTO", "CONFIRM")   # a floor is AUTO (no floor) or CONFIRM; BLOCK is the planner's alone
_RANK = {"AUTO": 0, "CONFIRM": 1, "BLOCK": 2}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PARAM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
ENV_DIR = "VIDEO_AGENT_TEMPLATES_DIR"
PARAM_TYPES = ("path", "string", "number", "boolean", "json")
_PATH_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf", ".ts", ".m4v", ".wav", ".mp3", ".aac", ".flac", ".m4a", ".ogg", ".aif", ".aiff", ".png", ".jpg", ".jpeg",
                  ".gif", ".webp", ".tif", ".tiff", ".exr", ".svg", ".pdf", ".pptx", ".key", ".srt", ".vtt", ".ass", ".txt", ".json", ".csv", ".xml", ".edl", ".otio", ".cube",
                  ".3dl", ".ttf", ".otf", ".woff", ".woff2", ".html", ".md"}


class TemplateError(ValueError):
    """A template that cannot be saved, read, validated or used (nothing is written or planned)."""


# ---- the store
def store_dir(workspace: Any) -> Path:
    env = os.environ.get(ENV_DIR)
    return Path(env) if env else Path(str(workspace)) / "templates"


def check_name(name: Any) -> str:
    n = str(name or "").strip()
    if not NAME_RE.match(n):
        raise TemplateError(f"template name must be 1..64 letters, digits, '.', '_' or '-' (a name, never a path), got {name!r}")
    return n


def _path_of(workspace: Any, name: str) -> Path:
    return store_dir(workspace) / f"{check_name(name)}.json"


def digest(tpl: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in tpl.items() if k != "digest"}, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def _write(path: Path, tpl: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tpl-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(tpl, indent=2, ensure_ascii=False, sort_keys=False, default=str) + "\n")
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load(workspace: Any, name: str) -> Dict[str, Any]:
    p = _path_of(workspace, name)
    if not p.is_file():
        have = ", ".join(t["name"] for t in listing(workspace)) or "none saved"
        raise TemplateError(f"no template named {name!r} in {p.parent} ({have})")
    try:
        tpl = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise TemplateError(f"template {name!r} is not readable JSON: {e}")
    check_structure(tpl, expect_name=name)
    return tpl


def listing(workspace: Any) -> List[Dict[str, Any]]:
    d = store_dir(workspace)
    out: List[Dict[str, Any]] = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
            out.append({"name": t.get("name", p.stem), "purpose": t.get("purpose"), "revision": t.get("revision"), "steps": len(t.get("steps") or []),
                        "params": sorted((t.get("params") or {})), "saved_at": t.get("saved_at"), "path": str(p)})
        except (OSError, ValueError, AttributeError):
            out.append({"name": p.stem, "error": "unreadable", "path": str(p)})
    return out


def delete(workspace: Any, name: str) -> Dict[str, Any]:
    p = _path_of(workspace, name)
    if not p.is_file():
        raise TemplateError(f"no template named {name!r} in {p.parent}")
    p.unlink()
    return {"deleted": name, "path": str(p)}


# ---- what is a media path
def has_path(v: Any) -> bool:
    """True when the value is, or holds anywhere inside it, something that names a file or folder (never saved in a template)."""
    if isinstance(v, str):
        s = v.strip()
        if not s or "\n" in s:
            return False
        if os.path.isabs(s) or s.startswith(("/", "./", "../", "~", ".\\", "..\\")) or re.match(r"^[A-Za-z]:[\\/]", s) or re.match(r"^[a-z][a-z0-9+.-]*://", s):
            return True
        if " " not in s and Path(s).suffix.lower() in _PATH_SUFFIXES:
            return True
        return False
    if isinstance(v, dict):
        return any(has_path(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(has_path(x) for x in v)
    return False


def _type_of(v: Any) -> str:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "path" if has_path(v) else "string"
    return "json"


def _param_name(key: str) -> str:
    n = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_")
    return n if PARAM_RE.match(n or "") else "p_" + n


# ---- save
def step_signature(step: Dict[str, Any]) -> str:
    t = (step.get("params") or {}).get("target")
    return f"{step.get('skill')}|{step.get('tool') or '-'}" + (f"|{t}" if isinstance(t, str) else "")


def steps_of(doc: Dict[str, Any]) -> List[str]:
    return [step_signature(s) for s in sorted((doc.get("plan") or {}).get("steps") or [], key=lambda s: int(s.get("order", 0)))]


def diff_steps(expected: List[str], planned: List[str]) -> Dict[str, Any]:
    missing = sorted((Counter(expected) - Counter(planned)).elements())
    extra = sorted((Counter(planned) - Counter(expected)).elements())
    match = expected == planned
    return {"match": match, "expected": len(expected), "planned": len(planned), "missing": missing, "extra": extra,
            "reordered": bool(not missing and not extra and not match)}


def _subject_pattern(subject: str) -> str:
    return re.sub(r"(asset|inp|in)_[0-9a-f]{6,}", "*", subject)


def recorded_requirements(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The keys the plan was made with: stored preferences that applied, then the brief's keys, then the explicit ones (the order plan() used)."""
    from . import brief as brief_task
    args = (doc.get("request") or {}).get("args") or {}
    prefs = args.get("preferences") or {}
    stored = {k: (prefs.get("values") or {})[k] for k in prefs.get("applied") or [] if k in (prefs.get("values") or {})}
    return {**stored, **brief_task.values_of(args.get("brief")), **(args.get("requirements") or {})}


def extract(doc: Dict[str, Any], name: str, purpose: str = "other", description: str = "", param_keys: Optional[List[str]] = None,
            floors: Optional[Dict[str, str]] = None, who: str = "", skill_versions: Optional[Dict[str, str]] = None, plan_state: Optional[str] = None) -> Dict[str, Any]:
    """The template of one plan. `param_keys`: `KEY` or `KEY=NAME` entries, requirement keys that become parameters (a key holding a path always does).
    `plan_state` is the plan's current status (derived by the caller); only an APPROVED plan is saved."""
    name = check_name(name)
    if purpose not in PURPOSES:
        raise TemplateError(f"purpose must be one of {' | '.join(PURPOSES)}, got {purpose!r}")
    if doc.get("project", {}).get("kind") == "offload":
        raise TemplateError("the plan of a card offload is not a pipeline: plan the edit on the verified copies, then save that plan")
    st = plan_state or (doc.get("plan") or {}).get("status")
    if st != "APPROVED":
        raise TemplateError(f"only an approved plan is saved as a template; this plan is {st} (approve its decisions with `video-agent approve`, or save the version you approved)")
    reqs = recorded_requirements(doc)
    wanted: Dict[str, str] = {}
    for entry in param_keys or []:
        k, _, n = str(entry).partition("=")
        k = k.strip()
        if k not in reqs:
            raise TemplateError(f"--param {k}: the plan has no such requirement key (it has: {', '.join(sorted(reqs)) or 'none'})")
        wanted[k] = (n.strip() or _param_name(k))
    template_reqs: Dict[str, Any] = {}
    params: Dict[str, Dict[str, Any]] = {}
    for k in sorted(reqs):
        v = reqs[k]
        if k in wanted or has_path(v):
            pn = wanted.get(k) or _param_name(k)
            if not PARAM_RE.match(pn) or pn in params:
                raise TemplateError(f"parameter name {pn!r} for {k} is not a unique identifier (letters, digits, '_'; start with a letter)")
            spec: Dict[str, Any] = {"key": k, "type": _type_of(v)}
            if has_path(v):
                spec["required"] = True   # a path is never a default
                if spec["type"] != "path":
                    spec["type"] = "json"
            else:
                spec.update(required=False, default=v)
            params[pn] = spec
            template_reqs[k] = {"$param": pn}
        else:
            template_reqs[k] = v
    out_floors: Dict[str, str] = {}
    for d in doc.get("decisions") or []:
        if d.get("approval") == "CONFIRM" and d.get("status") != "REJECTED" and d.get("subject"):
            out_floors[_subject_pattern(str(d["subject"]))] = "CONFIRM"
    for subj, lvl in (floors or {}).items():
        if lvl not in LEVELS:
            raise TemplateError(f"floor {subj}={lvl}: a floor is AUTO or CONFIRM (BLOCK is never set by a template)")
        if lvl == "AUTO":
            out_floors.pop(subj, None)
        else:
            out_floors[subj] = lvl
    steps = steps_of(doc)
    reg = skill_versions or {}
    tpl = {"schema": SCHEMA, "name": name, "revision": 1, "purpose": purpose, "description": description or "",
           "saved_at": now_iso(), "saved_by": who or "", "profile": (doc.get("project") or {}).get("profile", {}).get("name") or "generic",
           "requirements": template_reqs, "params": params, "steps": steps, "approval_floors": dict(sorted(out_floors.items())),
           "skills": {s.split("|", 1)[0]: reg[s.split("|", 1)[0]] for s in steps if s.split("|", 1)[0] in reg},
           "source": {"plan_version": (doc.get("plan") or {}).get("version"), "plan_hash": (doc.get("provenance") or {}).get("plan_hash"),
                      "inputs": len((doc.get("plan") or {}).get("inputs") or [])}}
    check_structure(tpl)
    return tpl


def save(workspace: Any, tpl: Dict[str, Any], replace: bool = False) -> Dict[str, Any]:
    check_structure(tpl)
    p = _path_of(workspace, tpl["name"])
    if p.is_file():
        if not replace:
            raise TemplateError(f"template {tpl['name']!r} already exists ({p}); save with --replace to write revision {json.loads(p.read_text(encoding='utf-8')).get('revision', 1) + 1}")
        try:
            tpl = dict(tpl, revision=int(json.loads(p.read_text(encoding="utf-8")).get("revision", 1)) + 1)
        except (OSError, ValueError, TypeError):
            raise TemplateError(f"the existing template {tpl['name']!r} is not readable; delete it first")
    tpl = dict(tpl, digest=digest(tpl))
    _write(p, tpl)
    return {"saved": tpl["name"], "path": str(p), "revision": tpl["revision"], "digest": tpl["digest"], "template": tpl}


# ---- structure and validation against the current contracts
def check_structure(tpl: Any, expect_name: Optional[str] = None) -> None:
    """The file's own shape, and the rule that a template holds no media path. A hand edit that breaks either is refused."""
    if not isinstance(tpl, dict) or tpl.get("schema") != SCHEMA:
        raise TemplateError(f"not a pipeline template ({SCHEMA}): schema is {tpl.get('schema') if isinstance(tpl, dict) else type(tpl).__name__!r}")
    check_name(tpl.get("name"))
    if expect_name is not None and tpl["name"] != expect_name:
        raise TemplateError(f"the file for {expect_name!r} holds a template named {tpl['name']!r}")
    if tpl.get("purpose") not in PURPOSES:
        raise TemplateError(f"purpose must be one of {' | '.join(PURPOSES)}, got {tpl.get('purpose')!r}")
    if not isinstance(tpl.get("revision"), int) or tpl["revision"] < 1:
        raise TemplateError("revision must be a positive integer")
    if not isinstance(tpl.get("profile"), str) or not tpl["profile"]:
        raise TemplateError("profile must be a profile name")
    reqs, params = tpl.get("requirements"), tpl.get("params")
    if not isinstance(reqs, dict) or not isinstance(params, dict):
        raise TemplateError("requirements and params must be objects")
    if not (isinstance(tpl.get("steps"), list) and all(isinstance(s, str) and s for s in tpl["steps"])):
        raise TemplateError("steps must be a list of step signatures")
    floors = tpl.get("approval_floors")
    if not isinstance(floors, dict) or any(v not in LEVELS or not isinstance(k, str) or not k for k, v in floors.items()):
        raise TemplateError(f"approval_floors must map a decision subject to {' | '.join(LEVELS)}")
    used = set()
    for k, v in reqs.items():
        if isinstance(v, dict) and set(v) == {"$param"}:
            pn = v["$param"]
            if pn not in params or params[pn].get("key") != k:
                raise TemplateError(f"requirement {k} names parameter {pn!r}, which the template does not declare for it")
            used.add(pn)
        elif has_path(v):
            raise TemplateError(f"requirement {k} holds a media path ({v!r}); a template keeps no path: make it a parameter")
    for pn, spec in params.items():
        if not PARAM_RE.match(pn) or not isinstance(spec, dict) or spec.get("type") not in PARAM_TYPES or not isinstance(spec.get("key"), str):
            raise TemplateError(f"parameter {pn!r} is not {{key, type in {'|'.join(PARAM_TYPES)}, required | default}}")
        if pn not in used:
            raise TemplateError(f"parameter {pn!r} is declared but no requirement uses it")
        if "default" in spec and has_path(spec["default"]):
            raise TemplateError(f"parameter {pn!r} has a media path as its default; a path is always given at planning time")
        if not spec.get("required") and "default" not in spec:
            raise TemplateError(f"parameter {pn!r} is neither required nor has a default")


def resolve_params(tpl: Dict[str, Any], given: Dict[str, Any]) -> Dict[str, Any]:
    """The value of every parameter: the one given, else its default. Unknown, missing or ill-typed ones are refused with the reason."""
    params = tpl["params"]
    unknown = sorted(set(given) - set(params))
    if unknown:
        raise TemplateError(f"template {tpl['name']!r} has no parameter {', '.join(unknown)}; its parameters: {', '.join(sorted(params)) or 'none'}")
    missing = sorted(p for p, s in params.items() if p not in given and s.get("required"))
    if missing:
        raise TemplateError("template %r needs parameter(s) %s (give each as --param NAME=VALUE)" % (tpl["name"], ", ".join(f"{m} ({params[m]['type']}, for {params[m]['key']})" for m in missing)))
    out: Dict[str, Any] = {}
    for pn, spec in params.items():
        v = given[pn] if pn in given else spec["default"]
        t = spec["type"]
        ok = {"path": isinstance(v, str) and bool(v.strip()), "string": isinstance(v, str), "boolean": isinstance(v, bool),
              "number": isinstance(v, (int, float)) and not isinstance(v, bool), "json": True}[t]
        if not ok:
            raise TemplateError(f"parameter {pn} (for {spec['key']}) must be a {t}, got {v!r}")
        if t == "path":
            v = os.path.abspath(os.path.expanduser(v))
            if not os.path.exists(v):
                raise TemplateError(f"parameter {pn} (for {spec['key']}): not found: {v}")
        out[pn] = v
    return out


def requirements_for(tpl: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (values[v["$param"]] if isinstance(v, dict) and set(v) == {"$param"} else v) for k, v in tpl["requirements"].items()}


def validate(svc: Any, tpl: Dict[str, Any], requirements: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate the template against the contracts as they are now. `requirements`: the resolved keys (default: the template's literals and
    its parameters' defaults, without the parameters that have no default). Raises TemplateError listing every problem with its reason."""
    from ..profiles import load_profile
    from ..service import _check_requirement_keys
    problems: List[str] = []
    try:
        check_structure(tpl)
    except TemplateError as e:
        raise TemplateError(f"template {tpl.get('name')!r} is not valid: {e}")
    names = set(svc.registry.names())
    gone = sorted({s.split("|", 1)[0] for s in tpl["steps"]} - names)
    for s in gone:
        problems.append(f"step skill {s!r} is no longer a skill here (known skills: {', '.join(sorted(names))})")
    try:
        load_profile(tpl["profile"])
    except Exception as e:  # noqa: BLE001 -- the loader's own reason
        problems.append(f"profile {tpl['profile']!r}: {e}")
    reqs = requirements
    if reqs is None:   # no values given: the literals and the parameters that have a default
        reqs = {}
        for k, v in tpl["requirements"].items():
            if isinstance(v, dict) and set(v) == {"$param"}:
                if "default" in tpl["params"][v["$param"]]:
                    reqs[k] = tpl["params"][v["$param"]]["default"]
            else:
                reqs[k] = v
    try:
        _check_requirement_keys(reqs)
        svc._check_provider_requirements(reqs)
    except ValueError as whole:
        found = False
        for k, v in reqs.items():
            try:
                _check_requirement_keys({k: v})
                svc._check_provider_requirements({k: v})
            except ValueError as e:
                found = True
                pn = next((p for p, s in tpl["params"].items() if s["key"] == k), None)
                problems.append(f"requirement {k}" + (f" (parameter {pn})" if pn else "") + f": {e}")
        if not found:
            problems.append(str(whole))
    if problems:
        raise TemplateError(f"template {tpl['name']!r} (revision {tpl['revision']}) no longer fits the current contracts: " + "; ".join(problems))
    cur = {s.name: s.version for s in svc.registry.all()}
    moved = {k: {"saved": v, "now": cur.get(k)} for k, v in (tpl.get("skills") or {}).items() if cur.get(k) != v}
    return {"valid": True, "skills_moved": moved}


# ---- use
def prepare(svc: Any, name: str, params: Dict[str, Any], explicit: Dict[str, Any], profile: str = "generic", inputs: Optional[List[str]] = None) -> Dict[str, Any]:
    """Everything `plan --template` needs before the plan is made: the validated requirements (the template's, then the explicit --set keys
    over them), the profile, and the record `finish` writes. Raises TemplateError, planning nothing."""
    tpl = load(svc.workspace, name)
    values = resolve_params(tpl, params)
    base = requirements_for(tpl, values)
    if profile not in (None, "", "generic") and profile != tpl["profile"]:
        raise TemplateError(f"template {name!r} is for profile {tpl['profile']!r}; --profile {profile} asks for another (leave it out, or save a template for that profile)")
    merged = {**base, **explicit}
    check = validate(svc, tpl, merged)
    overridden = sorted(k for k in explicit if k in base and explicit[k] != base[k])
    record = {"name": tpl["name"], "revision": tpl["revision"], "digest": tpl.get("digest") or digest(tpl), "purpose": tpl["purpose"],
              "floors": dict(tpl["approval_floors"]), "steps": list(tpl["steps"]), "params": {k: values[k] for k in sorted(values)},
              "overridden": overridden, "skills_moved": check["skills_moved"]}
    if inputs is not None and tpl["source"].get("inputs") and len(inputs) != tpl["source"]["inputs"]:
        record["inputs_differ"] = {"saved": tpl["source"]["inputs"], "now": len(inputs)}
    return {"requirements": merged, "profile": tpl["profile"], "record": record, "template": tpl}


def apply_record(ir: Any, rec: Dict[str, Any]) -> Dict[str, Any]:
    """Raise the approvals the template's floors ask for and compare the steps. Used by `finish` and by every revision of the plan."""
    doc = ir.doc
    raised: List[Dict[str, Any]] = []
    for d in doc.get("decisions") or []:
        if d.get("status") == "REJECTED":
            continue
        for pat, lvl in (rec.get("floors") or {}).items():
            if fnmatch.fnmatchcase(str(d.get("subject", "")), pat) and _RANK.get(lvl, 0) > _RANK.get(d.get("approval"), 0) and d.get("approval") != "BLOCK":
                raised.append({"decision": d["id"], "subject": d["subject"], "from": d["approval"], "to": lvl, "floor": pat})
                d["approval"] = lvl
                d.setdefault("basis", {})["template_floor"] = {"template": rec["name"], "revision": rec["revision"], "floor": pat, "from": raised[-1]["from"], "to": lvl}
                break
    ir.refresh_plan_status()
    cmp_ = diff_steps(list(rec.get("steps") or []), steps_of(doc))
    prov = {k: rec[k] for k in ("name", "revision", "digest", "purpose", "params", "overridden", "skills_moved", "inputs_differ") if k in rec}
    prov.update(floors_raised=raised, steps=cmp_)
    doc["provenance"]["template"] = prov
    summary = doc["plan"].setdefault("summary", [])
    summary[:] = [x for x in summary if not str(x).startswith("Template ")]
    summary.append(f"Template {rec['name']} rev {rec['revision']} ({rec['purpose']}): " + (
        f"the {cmp_['planned']} steps are the template's" if cmp_["match"] else
        f"steps differ ({cmp_['planned']} planned, {cmp_['expected']} in the template" + (f"; not planned: {', '.join(cmp_['missing'])}" if cmp_["missing"] else "")
        + (f"; added: {', '.join(cmp_['extra'])}" if cmp_["extra"] else "") + ("; same steps in another order" if cmp_["reordered"] else "") + ")"))
    if raised:
        summary.append("Template approval floors raised: " + ", ".join(f"{r['subject']} {r['from']} -> {r['to']}" for r in raised))
    if not cmp_["match"]:
        doc["analysis"].setdefault("warnings", []).append(f"template {rec['name']}: the plan's steps differ from the template's (not planned: {', '.join(cmp_['missing']) or 'none'}; added: {', '.join(cmp_['extra']) or 'none'})")
    return prov


def finish(ir: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    ir.doc["request"].setdefault("args", {})["template"] = record
    prov = apply_record(ir, record)
    ir.finalize_hash()
    return prov


def reapply(ir: Any) -> None:
    """Revision hook: the plan's recorded template (never the store's current one) applies to the new version too."""
    rec = ((ir.doc.get("request") or {}).get("args") or {}).get("template")
    if rec:
        apply_record(ir, rec)
