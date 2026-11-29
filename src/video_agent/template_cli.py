"""`video-agent template ...` and the `plan --template` options (roadmap step 16, ADR-170). The logic is in agent/templates.py; this is the command line."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

from .agent import templates as tpl_task
from .agent.templates import TemplateError
from .project import load_ir


def _kv_json(pairs: List[str], what: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in pairs or []:
        if "=" not in p:
            raise TemplateError(f"{what} expects NAME=VALUE, got {p}")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def add_plan_args(p: Any) -> None:
    p.add_argument("--template", metavar="NAME", help="plan with a saved pipeline template: its --set keys, validated against the current contracts, with its approval floors; "
                   "the inputs are the media of this plan (ADR-170)")
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a value for one of the template's parameters (repeatable; see `video-agent template show`)")


def plan_options(args: Any, svc: Any, explicit: Dict[str, Any]) -> Any:
    """For cmd_plan: None without --template; else the prepared template (raises TemplateError)."""
    name = getattr(args, "template", None)
    if not name:
        if getattr(args, "param", None):
            raise TemplateError("--param belongs to --template: name the template")
        return None
    return tpl_task.prepare(svc, name, _kv_json(getattr(args, "param", None) or [], "--param"), explicit, profile=getattr(args, "profile", "generic"), inputs=list(args.inputs))


def register(sub: Any) -> None:
    p = sub.add_parser("template", help="pipeline templates: save an approved plan's --set keys, step order and approval floors as a named template, and plan other media with it (ADR-170)")
    t = p.add_subparsers(dest="tpl_cmd", required=True)
    q = t.add_parser("save", help="save an approved plan as a template (no media path is kept: every path becomes a required parameter)")
    q.add_argument("project", help="the approved project.json"); q.add_argument("--name", required=True)
    q.add_argument("--purpose", default="other", choices=list(tpl_task.PURPOSES)); q.add_argument("--description", default="")
    q.add_argument("--param", action="append", metavar="KEY[=NAME]", help="make this requirement key a parameter (a key holding a path always is)")
    q.add_argument("--floor", action="append", metavar="SUBJECT=CONFIRM|AUTO", help="an approval floor on top of the plan's own CONFIRM decisions (a subject may end in *)")
    q.add_argument("--replace", action="store_true", help="write the next revision of an existing template"); q.add_argument("--by")
    q = t.add_parser("list", help="the saved templates")
    q = t.add_parser("show", help="one template"); q.add_argument("name")
    q = t.add_parser("check", help="validate a template against the current contracts (what plan --template does first); plans nothing"); q.add_argument("name")
    q = t.add_parser("delete", help="remove a template"); q.add_argument("name")
    p.set_defaults(fn=cmd_template)


def cmd_template(args: Any, svc: Any) -> int:
    try:
        if args.tpl_cmd == "save":
            ir = load_ir(args.project)
            floors = {}
            for f in args.floor or []:
                s, _, lvl = f.partition("=")
                floors[s] = lvl.strip().upper()
            who = args.by or _who()
            tpl = tpl_task.extract(ir.doc, args.name, args.purpose, args.description, args.param, floors, who,
                                   {s.name: s.version for s in svc.registry.all()}, plan_state=ir.refresh_plan_status())
            tpl_task.validate(svc, tpl)   # a template that does not fit the current contracts is refused, not saved
            out = tpl_task.save(svc.workspace, tpl, replace=args.replace)
        elif args.tpl_cmd == "list":
            out = {"templates": tpl_task.listing(svc.workspace)}
        elif args.tpl_cmd == "show":
            out = tpl_task.load(svc.workspace, args.name)
        elif args.tpl_cmd == "check":
            out = dict(tpl_task.validate(svc, tpl_task.load(svc.workspace, args.name)), name=args.name)
        else:
            out = tpl_task.delete(svc.workspace, args.name)
    except TemplateError as exc:
        print(json.dumps({"error": str(exc)}) if args.json else f"error: {exc}", file=sys.stderr if not args.json else sys.stdout)
        return 2
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
        return 0
    if args.tpl_cmd == "save":
        t = out["template"]
        print(f"Template {t['name']} rev {t['revision']} ({t['purpose']}): {out['path']}")
        print(f"  {len(t['steps'])} step(s), {len(t['requirements'])} requirement key(s), {len(t['params'])} parameter(s), {len(t['approval_floors'])} approval floor(s)")
        for pn, s in t["params"].items():
            print(f"  --param {pn}=...   {s['type']} for {s['key']}" + (" (required)" if s.get("required") else f" (default {json.dumps(s['default'], ensure_ascii=False)})"))
    elif args.tpl_cmd == "list":
        for t in out["templates"]:
            print(f"  {t['name']:24s} {t.get('purpose') or '?':16s} rev {t.get('revision')}  {t.get('steps')} step(s)  params: {', '.join(t.get('params') or []) or '-'}"
                  + (f"  [{t['error']}]" if t.get("error") else ""))
        if not out["templates"]:
            print("  no templates saved")
    elif args.tpl_cmd == "show":
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.tpl_cmd == "check":
        print(f"Template {args.name}: valid against the current contracts")
        for k, v in out["skills_moved"].items():
            print(f"  note: {k} was {v['saved']} when saved, now {v['now']}")
    else:
        print(f"Deleted {out['deleted']}")
    return 0


def _who() -> str:
    try:
        import getpass
        return f"user:{getpass.getuser()}"
    except Exception:  # noqa: BLE001
        return "user"
