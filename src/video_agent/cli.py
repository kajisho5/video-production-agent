"""video-agent CLI (MASTER_SPEC §46): analyze, plan, validate, render [--dry-run], check, doctor, explain."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .agent.ingest import IngestError, IngestRecord, fetch_url, is_url, url_fetch_handoff
from .agent import offload as offload_task
from .capabilities import CapabilityResolver
from .project import default_plan_path, load_ir, save_ir
from . import template_cli
from .agent import templates as templates_task
from .project.ir import default_blank_plan_path
from .service import Service


def _print(obj: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    elif isinstance(obj, str):
        print(obj)
    else:
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _kv(pairs: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--set expects key=value, got {p}")
        k, v = p.split("=", 1)
        try:
            val = json.loads(v)
        except ValueError:
            val = v
        if k == offload_task.KEY_DEST and k in out:   # ADR-066: `--set ingest.dest=A --set ingest.dest=B`, like ingest's own --dest A --dest B
            prev = out[k] if isinstance(out[k], list) else offload_task._destinations(out[k])
            out[k] = prev + (val if isinstance(val, list) else offload_task._destinations(val))
            continue
        out[k] = val
    return out


def _resolve_url_inputs(inputs: List[str], workspace: str) -> Dict[str, IngestRecord]:
    """Rewrite any URL in `inputs` into a locally downloaded file, in place, before analysis ever sees it (issue #50
    Task 1): everything past this point -- svc.analyze/plan, the naming below that reads args.inputs[0] -- deals
    only with local files, exactly like any other input. The download is ingest-skill's `ingest fetch` (ADR-059).
    Returns the download provenance keyed by the resolved local path, threaded into svc.analyze/plan so it is
    recorded as an OBSERVED Observation on the right asset."""
    records: Dict[str, IngestRecord] = {}
    for i, raw in enumerate(inputs):
        if is_url(raw):
            record = fetch_url(raw, workspace)
            inputs[i] = record.path
            records[record.path] = record
    return records


def _url_inputs_or_handoff(args, svc: Service) -> Tuple[Optional[Dict[str, IngestRecord]], Optional[int]]:
    """(records, None), or (None, exit code 3) after printing the ADR-051 handoff when nothing installed here can download a
    URL input (ingest-skill absent, or without its fetch extra): the URL is handed over, never a crash (ADR-059)."""
    try:
        return _resolve_url_inputs(args.inputs, svc.workspace), None
    except IngestError as e:
        if e.kind != "ENGINE_MISSING":
            raise
        handoff = url_fetch_handoff([u for u in args.inputs if is_url(u)], str(e), svc.workspace)
    if getattr(args, "json", False):
        _print({"status": "BLOCKED", "handoff": handoff}, True)
    else:
        print("Not executable here (URL input: no installed skill downloads it; BLOCKED until ingest-skill is installed, or download it outside the OS):")
        for h in handoff:
            print(f"  {h['step']}  {h['skill']}: {h['job']} -- {h['reason']}; provided by {', '.join(h['repositories'])}")
            for c in h["install"]:
                print(f"      install: {c}")
    return None, 3


def cmd_doctor(args, svc: Service) -> int:
    caps = svc.caps.resolve(refresh=True)
    if args.json:
        _print({k: v.to_dict() for k, v in caps.items()}, True)
    else:
        width = max(len(k) for k in caps)
        for k, c in caps.items():
            print(f"{c.status:9s} {k:{width}s}  {c.detail}")
    hard = [k for k in ("python", "ffmpeg", "ffprobe", "ffmpeg-skill") if caps[k].status == "MISSING"]
    return 1 if hard else 0


def cmd_skills(args, svc: Service) -> int:
    if getattr(args, "check_provides", False):
        findings = svc.check_provides()
        if args.json:
            _print({"findings": [f.to_dict() for f in findings]}, True)
            return 0
        width = max((len(f.status) for f in findings), default=len("PROVIDES_MISMATCH"))
        print("Provides/Capability consumption diagnostic (read-only; never affects tool selection):")
        for f in findings:
            print(f"  {f.status:{width}s}  {f.skill_id:16s} {f.capability_id or '(no id)':32s} {f.tool_id or '(no tool id)':28s}  {f.detail}")
        return 0
    rows = svc.skills()
    pkgs = svc.packages()
    if args.json:
        _print({"packages": pkgs, "skills": rows}, True)
        return 0
    print("Skill packages (implemented in this codebase):")
    for pk in pkgs:
        state = "AVAILABLE" if pk["available"] else "UNAVAILABLE"
        print(f"  {state:11s} {pk['skill_id']}  v{pk['version']}  {pk['repository'] or ''}  {pk['role']}")
        print(f"              tools {len(pk['usable_tools'])}/{len(pk['tools'])} usable" + ("" if pk["available"] else f"  ({pk['reason']})"))
    print("Production skills (DECLARED = NOT_IMPLEMENTED; AVAILABLE = a tool was selected here):")
    w = max(len(r["skill"]) for r in rows)
    for r in rows:
        print(f"  {r['status']:15s} {r['skill']:{w}s}  v{r['version']}  phase {r['phase']}  tool={r['tool'] or '-'}" + ("" if r["status"] == "AVAILABLE" else f"  ({r['reason']})"))
    return 0


def cmd_transcribe(args, svc: Service) -> int:
    """Speech recognition through transcription-skill as an analysis of kind `transcript` (+ the core kinds): typed options only;
    the result is an Observation and SpeechEvents, never a decision, a subtitle or a command."""
    params = {"language": args.language, "engine": args.engine, "model": args.model, "word_timestamps": True if args.word_timestamps else None,
              "offline": True if args.offline else None, "initial_prompt": args.initial_prompt, "beam_size": args.beam_size, "timeout": args.timeout,
              "max_audio_seconds": args.max_audio_seconds}
    args.kinds = ["transcript"] + list(args.kinds or [])
    profile, rules, analysis = svc.analyze(args.inputs, args.profile, hash_sources=not args.no_hash, strategy=args.strategy, use_cache=not args.no_cache, kinds=args.kinds,
                                           params=params, allowed_inputs=args.allowed_inputs)
    if args.json:
        _print(analysis.to_dict(), True)
        return 0
    args.kinds = None
    return _print_analysis(analysis)


def cmd_propose(args, svc: Service) -> int:
    """ADR-099: cut proposals with reasons through video-editing-skill `propose`. Nothing is cut: the proposals file is written and listed; the
    user approves ids and plans them with --set edit.condense=<file> --set edit.condense.approve=p1,p3."""
    silence = None
    if args.silence or args.silence_threshold is not None or args.silence_min is not None:
        silence = {k: v for k, v in (("threshold_db", args.silence_threshold), ("min_seconds", args.silence_min)) if v is not None}
    combine = {"mode": args.combine} if args.combine else None
    if not (args.transcript or silence is not None or args.static):
        raise ValueError("propose: ask for at least one of --transcript (retakes), --silence, --static")
    res = svc.propose(args.input, transcript=args.transcript, profile=args.language, min_confidence=args.min_confidence, silence=silence, static=args.static,
                      combine=combine, output=args.output)
    doc = res["document"]
    if args.json:
        _print({"path": res["path"], **doc}, True)
        return 0
    props = doc.get("proposals") or []
    print(f"{len(props)} proposal(s) for {args.input} (nothing is cut; written to {res['path']}):")
    for pr in props:
        s_, e_ = pr["start"], pr["end"]
        s_ = s_.get("seconds") if isinstance(s_, dict) else s_
        e_ = e_.get("seconds") if isinstance(e_, dict) else e_
        print(f"  {pr['id']:5s} {pr['label']:16s} {float(s_):8.2f}-{float(e_):8.2f}s  conf {float(pr['confidence']):.2f}  {pr.get('text') or ''}  -- {pr['reason']}")
    if props:
        print(f"Approve what to cut: video-agent plan {args.input} --set edit.condense={res['path']} --set edit.condense.approve={','.join(p['id'] for p in props[:2])}")
    return 0


def cmd_retakes(args, svc: Service) -> int:
    """ADR-160: retake candidates, each with its quoted words, for the user's approval. video-editing-skill `propose` computes them; nothing is cut here.
    After the user's yes: plan --set edit.retakes=<file>, then approve (or reject) each video.retake decision."""
    from .agent import retakes as rt
    silence = None
    if args.silence or args.silence_threshold is not None or args.silence_min is not None:
        silence = {k: v for k, v in (("threshold_db", args.silence_threshold), ("min_seconds", args.silence_min)) if v is not None}
    combine = {"mode": args.combine} if args.combine else None
    if not (args.transcript or silence is not None or args.static):
        raise ValueError("retakes: ask for at least one of --transcript (repeats, restarts, fillers), --silence, --static")
    res = svc.retakes(args.input, transcript=args.transcript, profile=args.language, min_confidence=args.min_confidence, silence=silence, static=args.static,
                      combine=combine, output=args.output)
    if args.json:
        _print({"path": res["path"], "lines": res["lines"], "next": res["next"], **res["document"]}, True)
        return 0
    print(f"Nothing is cut yet. {len(res['lines'])} retake candidate(s) video-editing-skill found in {args.input} (written to {res['path']}):")
    for line in res["lines"]:
        print("  " + line)
    if res["lines"]:
        print(f"After the user says yes: video-agent plan {args.input} --set {rt.KEY}={res['path']}  (then approve each {rt.SUBJECT} decision they accept; reject the rest and revise)")
    return 0


def cmd_selects(args, svc: Service) -> int:
    """ADR-124: batch selects -- every shot of 1-50 clips kept or rejected with its reasons and the total duration. Nothing is rendered: the
    selects file is written for the user to approve, then `plan <clips> --set edit.selects=<file>`."""
    opts = {"min_shot": args.min_shot, "max_blur": args.max_blur, "max_jitter": args.max_jitter, "under_luma": args.under_luma, "over_luma": args.over_luma,
            "min_score": args.min_score, "max_duration": args.max_duration, "reject_dead_air": True if args.reject_dead_air else None}
    res = svc.selects(args.inputs, {k: v for k, v in opts.items() if v is not None}, output=args.output)
    if args.json:
        _print({"path": res["path"], "lines": res["lines"], "next": res["next"], **res["document"]}, True)
        return 0
    print(f"Nothing is rendered yet. The selects (written to {res['path']}):")
    for line in res["lines"]:
        print("  " + line)
    print(res["next"])
    return 0


def cmd_pacing(args, svc: Service) -> int:
    result = svc.pacing(args.input, args.output, args.reference,
                   args.profile, args.protect_ranges, args.apply, args.confirm)
    _print(result, args.json)
    return 3 if result["status"] == "NEEDS_REVIEW" else 0


def cmd_transcript_edit(args, svc: Service) -> int:
    """ADR-123: preview a transcript edit (the user's words / sentences to remove or keep) through transcription-skill select and video-editing-skill
    ripple. Nothing is cut: the transcript-edit file is written and the cuts are listed for the user to approve."""
    from .agent import transcript_edit as te
    modes = [m for m, given in (("remove", args.remove_words or args.remove_segments), ("keep", args.keep_words or args.keep_segments)) if given]
    if len(modes) != 1:
        raise ValueError("transcript-edit: give what to remove (--remove-words / --remove-segments) or what to keep (--keep-words / --keep-segments), not both")
    mode = modes[0]
    try:
        w = args.remove_words if mode == "remove" else args.keep_words
        s = args.remove_segments if mode == "remove" else args.keep_segments
        words = te.parse_word_ranges(w) if w else None
        segments = te.parse_segment_ids(s) if s else None
    except te.TranscriptEditError as e:
        raise ValueError(f"transcript-edit: {e}")
    res = svc.transcript_edit(args.input, args.transcript, mode, words=words, segments=segments, overlap="include" if args.include_overlap else "refuse",
                              subtitles=args.subtitles or [], output=args.output, silence=not args.no_silence)
    if args.json:
        _print({"path": res["path"], "lines": res["lines"], "next": res["next"], **res["document"]}, True)
        return 0
    print(f"Nothing is cut yet. These are the cuts for {args.input} (written to {res['path']}):")
    for line in res["lines"]:
        print("  " + line)
    print(f"After the user says yes: video-agent plan {args.input} --set {te.KEY}={res['path']}  (then approve the {te.SUBJECT} decision)")
    return 0


def cmd_analyze(args, svc: Service) -> int:
    ingest, blocked = _url_inputs_or_handoff(args, svc)
    if blocked is not None:
        return blocked
    profile, rules, analysis = svc.analyze(args.inputs, args.profile, hash_sources=not args.no_hash, strategy=args.strategy, use_cache=not args.no_cache, kinds=args.kinds,
                                           ingest_records=ingest)
    doc = analysis.to_dict()
    if args.json:
        _print(doc, True)
        return 0
    return _print_analysis(analysis)


def _print_analysis(analysis) -> int:
    for a in analysis.assets:
        t = a.technical
        v, au = t.get("video") or {}, t.get("audio") or {}
        line = f"{a.path}\n  type {a.type} ({a.classification.get('confidence')}), {t.get('duration')}s, "
        line += f"video {v.get('codec')} {v.get('width')}x{v.get('height')} @ {v.get('fps')}fps" if v else "no video"
        line += (" VFR?" if v.get("variable_frame_rate_suspected") else "") + (f" [{v.get('hdr_format')}]" if v.get("hdr") else "")
        line += f", audio {au.get('codec')} {au.get('channels')}ch" if au else ", no audio"
        print(line)
    for o in analysis.observations:
        ext = f"  skill {o.skill}@{o.skill_version}  ext {o.external_id}  cache {o.cache.get('status')}" if o.skill_version else ""
        print(f"  observation {o.id}  {o.kind:15s} {o.source}{ext}")
        if o.kind == "sync":
            d = o.data
            drift = d.get("drift") or {}
            print(f"    sync {d.get('target_asset_id')} vs reference {d.get('reference_asset_id')}: offset {d.get('offset_seconds'):+.3f}s (target starts later when positive)  "
                  f"confidence {d.get('confidence')}" + (f"  drift {drift.get('drift_ppm'):+.1f} ppm" if drift.get("drift_ppm") is not None else "") + f"  applied_to_timeline {d.get('applied_to_timeline')}")
        if o.kind == "transcript":
            tr = o.data
            prov = tr.get("provenance") or {}
            print(f"    transcript {tr.get('id')}  language {tr.get('language')} ({tr.get('language_source')})  {len(tr.get('segments') or [])} segment(s)  "
                  f"engine {tr.get('engine')}@{tr.get('engine_version')} {prov.get('execution_mode')}  model {prov.get('model')}  "
                  + (f"speaker_id from diarization-skill turns ({len((tr.get('speaker_assignment') or {}).get('speakers') or [])} anonymous speaker(s), ADR-096)"
                     if isinstance(tr.get("speaker_assignment"), dict) else "speaker_id null (recognition only)"))
            for seg in (tr.get("segments") or [])[:20]:
                print(f"      {seg['start']:8.3f}-{seg['end']:8.3f}  " + (f"[{seg['speaker_id']}] " if seg.get("speaker_id") else "") + f"{seg.get('text', '')[:100]}")
            if len(tr.get("segments") or []) > 20:
                print(f"      … {len(tr['segments']) - 20} more segment(s)")
    for e in analysis.timeline.query():
        r = e.range
        print(f"  {e.kind:8s} {e.type:16s} {r['start']:8.3f}-{(r['end'] if r['end'] is not None else r['start']):8.3f}  {json.dumps(e.metadata, default=str)[:80]}")
    for w in analysis.warnings:
        print("  warning:", w)
    for an in analysis.analyses:
        rows = an["rows"]
        hits = sum(1 for r in rows if r.get("cache_hit"))
        print(f"  analysis {an['analysis_id']} {an['request']['strategy']} by {an['analyzer']}: {len(rows)} measurement(s), {hits} from cache, "
              f"{an['budget']['calls']} tool call(s) in {an['budget']['seconds']}s, status {an['status']}")
        for r in rows:
            if r["status"] != "OK":
                print(f"    {r['kind']:12s} {r['status']:8s} {(r.get('error') or {}).get('kind', r.get('reason', ''))}")
    return 0


def _print_handoff(handoff: List[Dict[str, Any]]) -> None:
    print("Not executable here (no installed skill; the step is BLOCKED until one is installed, or done outside the OS):")
    for h in handoff:
        print(f"  {h['step']}  {h['skill']}: {h['job']} -- {h['reason']}; provided by {', '.join(h['repositories'])}")
        for c in h["install"]:
            print(f"      install: {c}")
        k = h.get("contract")   # ADR-080: the pinned Skill's tool, its arguments and what it still needs
        if k:
            print(f"      tool: {k['tool']} ({k['package']} {k['version']}, {k['lifecycle']}) args {json.dumps(k['args'], ensure_ascii=False)}")
            for miss in k["missing"]:
                print(f"      missing: {miss}")
            print(f"      next: {k['next']}")


def cmd_plan_offload(args, svc: Service) -> int:
    """ADR-066: a card / recorder folder as the input → the plan of its verified offload (nothing copied until it is approved and rendered)."""
    if len(args.inputs) != 1:
        print("error: a card folder is planned on its own (one folder, no other input); plan the edit on the verified copies afterwards", file=sys.stderr)
        return 2
    if getattr(args, "brief", None) or getattr(args, "ai_brief", False) or getattr(args, "request", None):
        print("error: a card offload takes no brief or request text: name the destinations with --set ingest.dest=<dir>", file=sys.stderr)
        return 2
    try:
        ir = svc.plan_offload(args.inputs[0], _kv(getattr(args, "set", None)), project_name=getattr(args, "name", None))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = getattr(args, "output", None) or default_plan_path(svc.workspace, args.inputs[:1])
    save_ir(ir, out)
    rep = svc.validate(ir)
    handoff = svc.handoffs(ir)
    dec = next(d for d in ir.doc["decisions"] if d["type"] == "TRANSFORM")
    nxt = f"video-agent approve {out} --decision {dec['id']}  then  video-agent render {out}"
    if args.json:
        _print({"project": out, "kind": "offload", "summary": ir.doc["plan"]["summary"], "decisions": ir.doc["decisions"], "observations": ir.doc["analysis"]["observations"],
                "warnings": ir.doc["analysis"]["warnings"], "validation": rep.to_dict(), "handoff": handoff, **({} if handoff else {"next": nxt})}, True)
    else:
        print(f"Offload plan: {out}")
        for line in ir.doc["plan"]["summary"]:
            print("  " + line)
        print("Decisions:")
        for d in ir.doc["decisions"]:
            print(f"  [{d['approval']:7s} {d['risk']:6s}] {d['id']}  {d['subject']}: {d['decision']}")
        for w in ir.doc["analysis"]["warnings"]:
            print("  warning:", w)
        if handoff:
            _print_handoff(handoff)
        else:
            print("Nothing is copied until you confirm:", nxt)
    return 3 if handoff else (0 if rep.ok else 2)


def _print_questions(qs, as_json: bool) -> None:
    if as_json:
        _print({"status": "needs_answers", "questions": qs}, True)
        return
    print("Not planned: the brief leaves these open (nothing is guessed). Answer them and plan again:")
    for q in qs:
        print(f"  ? [{q['slot']}] {q['question']}" + (f"  ({', '.join(q['choices'])})" if q.get("choices") else ""))
        print(f"      answer with: {q['answer_with']}")


def cmd_plan_blank(args, svc: Service) -> int:
    """ADR-151 / ADR-152: no input file = a production with no source media (text-only PV, opening, loop): the brief's motion slots and the copy."""
    from .agent.blank import NeedsAnswers
    if args.ai_brief:   # the chat model reads the brief (host provider, ADR-050); the result carries host_request until it has answered
        from .providers.host import HostProvider
        svc.provider = HostProvider(model=args.ai_model or "host-chat")
    try:
        ir = svc.plan_blank(args.request or "", _kv(args.set), copy=getattr(args, "copy", None), music=getattr(args, "music", None), brief=args.brief or "",
                            brief_answer=_brief_answer(args), ai_model=args.ai_model or "host-chat", project_name=args.name)
    except NeedsAnswers as e:
        _print_questions(e.questions, args.json)
        return 4
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = args.output or default_blank_plan_path(svc.workspace, ir.doc["project"]["name"])
    save_ir(ir, out)
    rep = svc.validate(ir)
    brief = (ir.doc["request"].get("args") or {}).get("brief")
    handoff = svc.handoffs(ir)
    dec = next(d for d in ir.doc["decisions"] if d["type"] == "TRANSFORM")
    nxt = f"video-agent approve {out} --decision {dec['id']}  then  video-agent render {out}"
    if args.json:
        _print({"project": out, "kind": "blank", "summary": ir.doc["plan"]["summary"], "decisions": ir.doc["decisions"], "spec": {k: v for k, v in ir.doc["execution"]["blank"].items() if k != "cards"},
                "validation": rep.to_dict(), "handoff": handoff, **({"brief": brief} if brief else {}), **({} if handoff else {"next": nxt})}, True)
    else:
        print(f"Project IR: {out}")
        if brief:
            _print_brief(brief)
        _print_plan(ir.doc)
        print("Decisions:")
        for d in ir.doc["decisions"]:
            print(f"  [{d['approval']:7s} {d['risk']:6s}] {d['id']}  {d['subject']}: {d['decision']}")
        for w in rep.warnings:
            print("  -", w)
        for e_ in rep.errors:
            print("  error:", e_)
        if handoff:
            _print_handoff(handoff)
        else:
            print("Nothing is rendered until you confirm:", nxt)
    return 3 if handoff else (0 if rep.ok else 2)


def cmd_plan(args, svc: Service) -> int:
    if not args.inputs:
        return cmd_plan_blank(args, svc)
    if getattr(args, "copy", None) or getattr(args, "music", None):
        print("error: --copy and --music belong to a plan with no input file (a production with no source media); with footage use the subtitle and audio keys", file=sys.stderr)
        return 2
    if any(offload_task.is_card_input(i) for i in args.inputs):
        return cmd_plan_offload(args, svc)
    host = None
    if args.ai_brief:   # ADR-050: the chat model the agent runs in is the reasoning step; this is its brief
        from .providers.host import HostProvider
        host = HostProvider(model=args.ai_model or "host-chat")
        svc.provider = host
    ingest, blocked = _url_inputs_or_handoff(args, svc)
    if blocked is not None:
        return blocked
    answer = _brief_answer(args)
    try:
        tpl = template_cli.plan_options(args, svc, _kv(args.set))   # ADR-170: --template NAME: validated against the current contracts before anything is planned
    except templates_task.TemplateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    ir = svc.plan(args.inputs, tpl["profile"] if tpl else args.profile, request_text=args.request or "", user_requirements=tpl["requirements"] if tpl else _kv(args.set), project_name=args.name, hash_sources=not args.no_hash,
                  strategy=args.strategy, use_cache=not args.no_cache, kinds=args.kinds, params={"language": args.language, "offline": True if args.offline else None},
                  ingest_records=ingest, brief=args.brief or "", brief_answer=answer, ai_model=args.ai_model or "host-chat",
                  channel=getattr(args, "channel", None), use_preferences=not getattr(args, "no_preferences", False),
                  entity_project=getattr(args, "entity_project", None), use_entities=not getattr(args, "no_entities", False),
                  chunk_seconds=getattr(args, "chunk_seconds", None))
    if tpl:
        templates_task.finish(ir, tpl["record"])
    if getattr(args, "deadline", None):
        try:
            svc.apply_deadline(ir, args.deadline)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    brief = (ir.doc["request"].get("args") or {}).get("brief")
    out = args.output or str(Path(args.inputs[0]).with_suffix("")) + ".project.json"
    if not args.output and not args.allow_source_dir:
        out = default_plan_path(svc.workspace, args.inputs, args.profile)
    save_ir(ir, out)
    rep = svc.validate(ir)
    ai: Dict[str, Any] = {"ai_brief": dict(host.brief() or {}, next=f"write the answer as JSON, then: video-agent revise {out} --ai-recommendations <file>")} if host else {}
    handoff = svc.handoffs(ir)   # ADR-051: steps no installed skill can run here
    if args.json:
        _print({"project": out, "summary": ir.doc["plan"]["summary"], "decisions": ir.doc["decisions"], "validation": rep.to_dict(), "handoff": handoff, **ai,
                **({"brief": brief} if brief else {}), **({"deadline": ir.doc["deadline"]} if ir.doc.get("deadline") else {})}, True)
    else:
        print(f"Project IR: {out}")
        if brief:
            _print_brief(brief)
        _print_plan(ir.doc)
        dl = ir.doc.get("deadline")
        if dl:
            print(f"Deadline {dl['deadline']}: estimated {dl['estimated_seconds']:.0f} s of {dl['budget_seconds']:.0f} s ({dl['status']})")
            for d in dl["dropped"]:
                print(f"  dropped {d['group']}: {d['reason']}")
            if dl.get("defaults"):
                print(f"  no measured speed here yet for {', '.join(dl['defaults'])}: default estimate")
            if dl.get("warning"):
                print(f"  AT RISK: {dl['warning']}")
        print("Decisions:")
        for d in ir.doc["decisions"]:
            print(f"  [{d['approval']:7s} {d['risk']:6s}] {d['id']}  {d['subject']}: {d['decision']}")
        if rep.warnings:
            print("Warnings:")
            for w in rep.warnings:
                print("  -", w)
        if not rep.ok:
            print("Validation errors:")
            for e in rep.errors:
                print("  -", e)
        if handoff:
            print("Not executable here (no installed skill; the step is BLOCKED until one is installed, or done outside the OS):")
            for h in handoff:
                print(f"  {h['step']}  {h['skill']}: {h['job']} -- {h['reason']}; provided by {', '.join(h['repositories'])}")
                for c in h["install"]:
                    print(f"      install: {c}")
        if ai.get("ai_brief"):
            print("AI brief (answer it as JSON, then `video-agent revise <project> --ai-recommendations FILE`):")
            print(json.dumps(ai["ai_brief"], indent=2, ensure_ascii=False, default=str))
    return 0 if rep.ok else 2


def _brief_answer(args) -> Any:
    """--brief-requirements FILE: the chat model's answer to the brief (ADR-061), read as JSON; None when not given."""
    if not getattr(args, "brief_requirements", None):
        return None
    if not getattr(args, "brief", None):
        raise SystemExit("--brief-requirements answers a brief: give the brief with --brief too")
    return json.loads(Path(args.brief_requirements).read_text(encoding="utf-8"))


def _print_brief(b: Dict[str, Any]) -> None:
    who = f"{b['method']}" + (f" ({b['provider']}/{b['model']})" if b.get("provider") else "")
    print(f"Brief read by {who}" + (f" -- {b['fallback']}" if b.get("fallback") else "") + ":")
    for a in b.get("accepted") or []:
        print(f"  + {a['key']}={json.dumps(a['value'], ensure_ascii=False)}   \"{a.get('phrase', '')}\"  [{a['provenance']}]")
    for o in b.get("overridden") or []:
        print(f"  = {o['key']}: explicit --set {json.dumps(o['explicit'], ensure_ascii=False)} wins over the brief's {json.dumps(o['value'], ensure_ascii=False)}")
    for r in b.get("refused") or []:
        print(f"  - {r['key']}={json.dumps(r.get('value'), ensure_ascii=False)} refused: {r['reason']}")
    for u in b.get("unmapped") or []:
        print(f"  ? \"{u.get('phrase', '')}\" not applied: {u.get('reason', '')}")
    for w in b.get("warnings") or []:
        print(f"  ! {w}")
    for q in b.get("questions") or []:
        print(f"  ? [{q['slot']}] {q['question']}" + (f"  ({', '.join(q['choices'])})" if q.get("choices") else "") + f"  -> {q['answer_with']}")
    if b.get("host_request"):
        print("Brief for the chat model (answer it as JSON, then plan again with --brief-requirements FILE):")
        print(json.dumps(b["host_request"], indent=2, ensure_ascii=False, default=str))


def cmd_brief(args, svc: Service) -> int:
    """ADR-061: read a brief into `--set` keys without analysing any media (what `plan --brief` would apply)."""
    if args.ai_brief and args.brief_requirements is None:
        from .providers.host import HostProvider
        svc.provider = HostProvider(model=args.ai_model or "host-chat")
    answer = json.loads(Path(args.brief_requirements).read_text(encoding="utf-8")) if args.brief_requirements else None
    try:
        rec = svc.extract_brief(args.text, _kv(args.set), args.profile, answer=answer, ai_model=args.ai_model or "host-chat", blank=getattr(args, "blank", False))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    merged = {**{a["key"]: a["value"] for a in rec["accepted"]}, **_kv(args.set)}
    if args.json:
        _print({**rec, "requirements": merged}, True)
    else:
        _print_brief(rec)
        print("As --set: " + (" ".join(f"--set {k}={json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}" for k, v in sorted(merged.items())) or "(nothing)"))
    return 0


def cmd_view(args, svc: Service) -> int:
    """ADR-143: the edit view of a plan as an Artifact (the compact text the AI reads, and the contact sheet and shot frames made with ffmpeg-skill look)."""
    ir = load_ir(args.project)
    res = svc.edit_view(ir, args.project, images=not args.no_images, output=args.output, max_bytes=args.max_bytes, pause=args.pause, image_limit=args.images)
    if args.json:
        _print({k: v for k, v in res.items() if k != "view"} | {"view": res["view"]}, True)
        return 0
    print(f"edit view {res['view_id']}: {res['bytes']} of {res['limit']} bytes -> {res['path']} (artifact {res['artifact_id']}); images made {res['images_made']}")
    for f in res["images_failed"]:
        print(f"  image {f['id']} not made: {f['error']}")
    return 0


def cmd_validate(args, svc: Service) -> int:
    ir = load_ir(args.project)
    rep = svc.validate(ir, check_paths=not args.no_paths)
    _print(rep.to_dict(), True) if args.json else print("\n".join([f"ok: {rep.ok}"] + [f"error: {e}" for e in rep.errors] + [f"warning: {w}" for w in rep.warnings]))
    return 0 if rep.ok else 2


def _print_preflight(res: Dict[str, Any], indent: str = "") -> None:
    print(f"{indent}preflight: {'ok' if res['ok'] else 'FAILED'} ({sum(1 for p in res['problems'] if p['severity'] == 'error')} error(s), "
          f"{sum(1 for p in res['problems'] if p['severity'] == 'warning')} warning(s))")
    for p in res["problems"]:
        print(f"{indent}  {p['severity']:<7} {p['code']}  {p['field']}\n{indent}          {p['message']}")
    est = res.get("estimates") or {}
    if "output_bytes" in est:
        print(f"{indent}  estimate: writes ~{est['output_bytes']} bytes, needs {est.get('required_bytes')} (x{est.get('margin')}), free {est.get('free_bytes')} on {est.get('volume')}")
    for d in est.get("deliverables") or []:
        print(f"{indent}  deliverable {d['id']}: ~{d['duration_s']} s, ~{d['bytes']} bytes, {d['platform']} limits {json.dumps(d['limits'])}")
    for u in res.get("unverified") or []:
        print(f"{indent}  unverified {u.get('artifact') or u.get('target') or ''} {u['field']}: {u['reason']}")


def cmd_preflight(args, svc: Service) -> int:
    """ADR-126: the export preflight of a plan -- every problem at once, nothing encoded."""
    res = svc.preflight(load_ir(args.project))
    if args.json:
        _print(res, True)
    else:
        _print_preflight(res)
    return 0 if res["ok"] else 2


def _render_exit(status: str) -> int:
    """render's exit code for a job status (also `follow --render`, ADR-136)."""
    return {"COMPLETED": 0, "WAITING_FOR_APPROVAL": 4, "BLOCKED": 3, "REVIEW": 5, "CANCELLED": 130}.get(status, 1)


def cmd_render(args, svc: Service) -> int:
    ir = load_ir(args.project)
    approve = [x.strip() for x in args.approve.split(",")] if args.approve else None
    if args.dry_run:
        plan = svc.dry_run(ir)
        if args.json:
            _print(plan, True)
        else:
            print("Dry run — operations:")
            for op in plan["operations"]:
                print(f"  {op['op']} {op['tool']} ({op['kind']})\n    $ {op['command'][0]}")
            print("Required capabilities:", json.dumps(plan["required_capabilities"]))
            print("Expected outputs:", *plan["expected_outputs"], sep="\n  ")
            for k in ("risks", "warnings"):
                if plan[k]:
                    print(f"{k.capitalize()}:", *plan[k], sep="\n  - ")
            if plan["pending_confirmations"]:
                print("Pending confirmations:", ", ".join(plan["pending_confirmations"]))
            if plan["blocked"]:
                print("Blocked decisions:", ", ".join(plan["blocked"]))
            print("Estimate:", json.dumps(plan["estimate"]))
        return 0 if not plan["blocked"] else 3
    out = svc.render(ir, args.project, approve=approve, timeout=args.timeout, resume=args.resume, skip_preflight=args.skip_preflight)
    if args.json:
        _print(out, True)
    else:
        print(f"Job {out['job']['id']}: {out['status']}")
        if out.get("resume"):
            r = out["resume"]
            print(f"  resumed from {r['resumed_from']} ({r['prior_state']}); plan {'CHANGED' if r['plan_changed'] else 'unchanged'}; reused {len(out['execution']['skipped'])} of {r['candidate_ops']} completed operation(s)")
        ch = out.get("chunks")
        if ch:   # ADR-135: the chunked render's state, also in <job>/chunks.json
            print(f"  chunks: {ch['done']} of {ch['total']} done" + (f", {ch['reused']} reused from the earlier job, rendering started at chunk {ch['started_at']}" if ch["reused"] else ""))
        if out["status"] == "WAITING_FOR_APPROVAL":
            for d in out.get("pending", []):
                print(f"  CONFIRM {d['id']}  {d['subject']}: {d['decision']}\n    {d['reason']}")
            if out.get("hint"):
                print("  " + out["hint"])
            elif "plan_status" in out:
                print(f"  plan is {out['plan_status']}; re-run 'plan' or check for a BLOCK decision")
        if (out.get("preflight") or {}).get("problems"):
            _print_preflight(out["preflight"], "  ")
        if out["status"] == "BLOCKED":
            for d in out.get("blocked", []):
                print(f"  BLOCKED {d['id']} {d['subject']}: {d['reason']}")
            for did, reason in (out.get("rejected") or {}).items():
                print(f"  REJECTED {did}: {reason}")
            if out.get("hint"):
                print("  " + out["hint"])
        if out.get("validation") and not out["validation"]["ok"]:
            print("  validation:", *out["validation"]["errors"], sep="\n    ")
        off = out.get("offload")
        if off:   # ADR-066: the card offload's outcome, per destination
            for dd in (off.get("summary") or {}).get("destinations") or []:
                print(f"  {dd['root']}: copied {dd['copied']}, identical {dd['skipped_identical']}, conflicts {dd['conflicts']}, failed {dd['failed']}"
                      + (f", ASC MHL {dd['mhl']}" if dd.get("mhl") else "") + ("" if dd.get("ok") else "  INCOMPLETE"))
                for pr in dd.get("problems") or []:
                    print(f"    {pr['code']}: {pr['detail']}")
                for ff in dd.get("failed_files") or []:
                    print(f"    failed {ff['path']}: {ff['detail']}")
            if off.get("error"):
                print(f"  error {off['error'].get('code')}/{off['error'].get('kind')}: {off['error'].get('message')}")
            if off.get("asset_ids"):
                print(f"  {len(off['asset_ids'])} verified copy file(s) → assets ({off.get('clip_count')} recording(s), reel {(off.get('reel') or {}).get('id')})")
                print("  next:", off.get("next"))
            if out.get("hint") and out["status"] not in ("BLOCKED", "WAITING_FOR_APPROVAL"):
                print("  " + out["hint"])
        for a in out.get("artifacts", []):
            print(f"  {a['type']}: {a['path']}  qa={a['qa_status']} stage={a['stage']}")
        if out.get("qa"):
            print(f"  QA {out['qa']['status']}: {sum(1 for i in out['qa']['items'] if i['status'] == 'PASS')} pass, {len(out['qa']['incidents'])} incident(s)")
            tv = out["qa"].get("transcript_verification")
            if tv:   # ADR-110: where to listen (never a verdict)
                print(f"  listen and check ({tv['status']}): " + ", ".join(f"{v} {k}" for k, v in tv["counts"].items()))
                for w in tv.get("warnings") or []:
                    print(f"    warning: {w}")
                for dv in tv.get("deliverables") or []:
                    print(f"    {dv.get('artifact')}: {dv.get('status')}" + "".join(f"\n      note: {n}" for n in dv.get("notes") or []))
                    for it in dv.get("items") or []:
                        print(f"    {it['kind']:<14} {it['output']['start']:8.2f}-{it['output']['end']:.2f}s  {it['text']}")
        if out.get("report"):
            print("  report:", out["report"])
        ex = out.get("execution") or {}
        for r in ex.get("recovery", []):
            print(f"  recovery: op {r['op']} {r['class']} → {r['action']}: {r['reason']}")
        if ex.get("failed_op"):
            hits = [x for x in ex["results"] if x["op_id"] == ex["failed_op"]]
            if hits:
                print("  failed:", hits[-1]["tool"], "\n   ", hits[-1]["stderr_tail"].replace("\n", "\n    "))
    return _render_exit(out["status"])


def _ids(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def cmd_approve(args, svc: Service) -> int:
    ir = load_ir(args.project)
    try:
        out = svc.approve(ir, args.project, _ids(args.decision), who=args.by, reason=args.reason or "")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    if args.json:
        _print(out, True)
    else:
        print(f"approved {len(out['approved'])} decision(s) on plan v{out['plan_version']}: {', '.join(out['approved']) or '-'}")
        if out["pending"]:
            print("still pending:", ", ".join(out["pending"]))
        print("renderable:", out["renderable"], f"(approved_plan_version={out['approved_plan_version']})")
    return 0 if out["renderable"] else 4


def cmd_reject(args, svc: Service) -> int:
    ir = load_ir(args.project)
    try:
        out = svc.reject(ir, args.project, _ids(args.decision), reason=args.reason, who=args.by)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print(out, True)
    else:
        print(f"rejected {len(out['rejected'])} decision(s) on plan v{out['plan_version']} by {out['by']}: {', '.join(out['rejected'])}")
        print(f"reason: {out['reason']}")
        print(f"{out['cited_operations']} operation(s) still cite rejected decisions; {out['hint']}")
    return 0


def cmd_review(args, svc: Service) -> int:
    """ADR-144: look at every cut of the render, let the brain judge them, move the cuts it rejects (a confirmed plan revision each round, at most three)."""
    ir = load_ir(args.project)
    try:
        recs = None
        if args.ai_recommendations:   # the chat model's answer to the brief a WAITING_FOR_AI call returned
            from .providers.host import load_recommendations
            recs = load_recommendations(json.loads(Path(args.ai_recommendations).read_text(encoding="utf-8")))
        out = svc.self_review(ir, args.project, rounds=args.rounds, level_limit=args.level_limit, ai_recommendations=recs, ai_model=args.ai_model or "host-chat", who=args.by,
                              images=not args.no_images)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print(out, True)
    else:
        print("\n".join(out["lines"]))
        print(out["reason"])
        if out["status"] == "WAITING_FOR_APPROVAL":
            print(f"approve: video-agent approve {args.project} --decision all, then run review again")
    return {"CLEAN": 0, "NOT_REVIEWABLE": 0, "STOPPED": 6, "WAITING_FOR_APPROVAL": 5, "WAITING_FOR_AI": 5, "NOT_JUDGED": 6}.get(out["status"], 2)


def cmd_revise(args, svc: Service) -> int:
    ir = load_ir(args.project)
    try:
        recs = None
        if args.ai_recommendations:   # ADR-050: the chat model's answer to `plan --ai-brief`
            from .providers.host import load_recommendations
            recs = load_recommendations(json.loads(Path(args.ai_recommendations).read_text(encoding="utf-8")))
        out = svc.revise(ir, args.project, feedback=args.feedback or "", user_requirements=_kv(args.set), who=args.by,
                         ai_recommendations=recs, ai_model=args.ai_model or "host-chat", editor_timeline=args.editor_timeline, editor_subject=args.subject,
                         scope=args.scope, scope_by=args.scope_by, channel=args.channel)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print(out, True)
        return 0 if out["created"] else 5
    if out.get("ai"):
        print(f"AI recommendations ({out['ai']['model']}): {len(out['ai']['accepted'])} accepted, {len(out['ai']['dropped'])} dropped")
        for w in out["ai"]["dropped"]:
            print("  -", w)
    if out.get("editor"):   # ADR-098
        e = out["editor"]
        print(f"editor's timeline {Path(e['returned']['file']).name} ({e['returned']['format']}) read back for {e['subject']}: "
              f"{', '.join(e['changed_sources']) or 'no source'} changed; markers +{e['markers']['added']} -{e['markers']['removed']} ~{e['markers']['changed']}")
        for w in e["warnings"]:
            print(f"  - {w['code']}: {w['message']}")
    if out.get("status") == "needs_answers":   # ADR-181 / ADR-182: a relative word or a reference this plan cannot resolve
        print(f"no new plan version (still v{out['version']}): answer first")
        for q in out["questions"]:
            print(f"  ? {q['question']}")
        return 5
    if not out["created"]:
        print(f"no new plan version: {out['reason']} (still v{out['version']})")
        return 5
    print(f"plan v{out['version']} written to {args.project}; previous version preserved at {out['snapshot']}")
    rel = out.get("relative") or {}
    if rel.get("reference"):
        r = rel["reference"]
        print(f"「{r['phrase']}」 = v{r['version']}" + (f" ({r['why']})" if r.get("why") else "") + (f"; {r['action']} to v{r['version']}" if r.get("action") == "revert" else ""))
    for c in rel.get("changes") or []:
        print(f"「{c['phrase']}」: {c['key']} {c['from']} -> {c['to'] if c['to'] is not None else 'unset'} ({c['step']})")
    if out.get("render_reuse"):
        print(f"render reuses job {out['render_reuse']['job_id']} (v{out['render_reuse']['plan_version']}): the same operations, each output checked when it is reused")
    _print_diff(out["diff"])
    if out.get("dropped_proposals"):
        print("suppressed (rejected earlier):", "; ".join(f"{d['subject']}@{d['asset_id']}: {d['decision']}" for d in out["dropped_proposals"]))
    print(out["hint"])
    return 0


def _pron_args(args) -> Optional[List[Dict[str, Any]]]:
    """--pronunciation LANG=READING (repeatable), with --ipa LANG=IPA / --accent LANG=N for the same language."""
    from .entities import EntityError
    def pairs(vals, what):
        out = {}
        for v in vals or []:
            if "=" not in v:
                raise EntityError(f"--{what} takes LANG=VALUE, not {v!r}")
            k, x = v.split("=", 1)
            out[k.strip()] = x.strip()
        return out
    reading, ipa, accent = pairs(args.pronunciation, "pronunciation"), pairs(args.ipa, "ipa"), pairs(args.accent, "accent")
    stray = sorted((set(ipa) | set(accent)) - set(reading))
    if stray:
        raise EntityError(f"--ipa / --accent for {', '.join(stray)} need --pronunciation for that language")
    if not reading:
        return None
    return [{"lang": k, "reading": v, **({"ipa": ipa[k]} if k in ipa else {}), **({"accent": accent[k]} if k in accent else {})} for k, v in reading.items()]


def _speaker_args(args) -> Optional[Dict[str, Any]]:
    from .entities import check_voiceprint
    sp = {}
    if args.speaker_id:
        sp["speaker_id"] = args.speaker_id
    if args.voiceprint:
        sp["voiceprint"] = check_voiceprint(args.voiceprint)
    return sp or None


def cmd_entities(args, svc: Service) -> int:
    """ADR-128: the entity memory (global, or a project's store with --project). A refusal is exit 2 with the reason; nothing is written."""
    from . import entities as ent
    try:
        store = ent.EntityStore(svc.workspace, args.project)
        c = args.ent_cmd
        if c == "list":
            items = store.list(args.type)
            out: Any = {"store": store.name, "path": str(store.path), "entities": items}
        elif c == "add":
            raw = {"id": args.id, "canonical": args.canonical, "type": args.type, "aliases": args.alias or [], "title": args.title,
                   "pronunciation": _pron_args(args), "speaker": _speaker_args(args), "note": args.note}
            out = {"store": store.name, "added": store.add(raw)}
        elif c == "edit":
            changes: Dict[str, Any] = {}
            for k in ("canonical", "type", "title", "note"):
                if getattr(args, k) is not None:
                    changes[k] = getattr(args, k)
            pr = _pron_args(args)
            if pr is not None:
                changes["pronunciation"] = pr
            sp = _speaker_args(args)
            if sp is not None:
                changes["speaker"] = sp
            for k in args.clear or []:
                changes[k] = None
            out = {"store": store.name, "edited": store.edit(args.ref, changes, add_aliases=args.add_alias or [], remove_aliases=args.remove_alias or [])}
        elif c == "remove":
            out = {"store": store.name, "removed": store.remove(args.ref)}
        elif c == "import":
            text = Path(args.file).read_text(encoding="utf-8-sig")
            if args.file.lower().endswith(".json"):   # merged as validated, never through CSV (whose normalization would change spellings)
                try:
                    out = store.import_doc(json.loads(text), replace=args.replace)
                except ent.EntityError as e:
                    raise ent.EntityError(f"{args.file}: {e}") from None
            else:
                out = store.import_csv(text, replace=args.replace)
        elif c == "export":
            body = store.export_csv() if args.format == "csv" else json.dumps(store.load(), indent=1, ensure_ascii=False) + "\n"
            if args.output:
                if Path(args.output).resolve() == store.path.resolve():
                    raise ent.EntityError(f"refusing to export over the store itself ({store.path}): choose another file")
                Path(args.output).write_text(body, encoding="utf-8")
                out = {"store": store.name, "exported": len(store.list()), "file": args.output, "format": args.format}
            else:
                sys.stdout.write(body)
                return 0
        else:   # suggest
            doc = load_ir(args.project_file).doc
            trs = [o.get("data") or {} for o in (doc.get("analysis") or {}).get("observations") or [] if o.get("kind") == "transcript"]
            known = (ent.snapshot(svc.workspace, args.project) or {}).get("entities") or []
            out = {"store": store.name, "transcripts": len(trs), "candidates": ent.suggest(trs, known, min_count=args.min_count),
                   "next": "add the ones you want: video-agent entities add <canonical> --type <type> [--alias ...] (nothing is added automatically)"}
    except (ValueError, OSError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print(out, True)
        return 0
    if args.ent_cmd == "list":
        print(f"{out['store']} ({out['path']}): {len(out['entities'])} entit{'y' if len(out['entities']) == 1 else 'ies'}")
        for e in out["entities"]:
            extra = [f"aka {', '.join(e['aliases'])}"] if e.get("aliases") else []
            extra += [e["title"]] if e.get("title") else []
            print(f"  {e['id']:<24} {e['type']:<12} {e['canonical']}" + (f"  ({'; '.join(extra)})" if extra else ""))
    elif args.ent_cmd == "suggest":
        print(f"{len(out['candidates'])} candidate(s) from {out['transcripts']} transcript(s):")
        for c_ in out["candidates"]:
            print(f"  {c_['text']:<32} x{c_['count']}  {', '.join(c_['reasons'])}")
        print(out["next"])
    elif args.ent_cmd in ("add", "edit", "remove"):
        verb = {"add": "added", "edit": "edited", "remove": "removed"}[args.ent_cmd]
        e = out[verb]
        print(f"{verb} {e['id']} ({e['type']}: {e['canonical']}) in {out['store']}")
    elif args.ent_cmd == "import":
        print(f"{out['store']}: {len(out['added'])} added, {len(out['updated'])} updated, {len(out['unchanged'])} unchanged, {len(out['removed'])} removed")
    else:
        print(f"{out['exported']} entities of {out['store']} written to {out['file']} ({out['format']})")
    return 0


def cmd_preferences(args, svc: Service) -> int:
    """ADR-111: the preference stores. A refusal (PreferenceError, ValueError) is exit 2 with the reason."""
    try:
        if args.pref_cmd == "promote":
            out = svc.promote_feedback(load_ir(args.project), args.project, args.feedback, who=args.by, confirm_scope=args.confirm_scope, reason=args.reason)
        elif args.pref_cmd == "list":
            out = svc.preference_history(args.channel)
        elif args.pref_cmd == "show":
            out = svc.preference_show(args.channel, args.version)
        elif args.pref_cmd == "diff":
            out = svc.preference_diff(args.channel, args.from_v, args.to_v)
        else:
            out = svc.preference_rollback(args.channel, args.to_v, who=args.by, reason=args.reason)
    except ValueError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print(out, True)
        return 0
    if args.pref_cmd == "promote":
        print(f"feedback {out['feedback_id']} ({out['scope']}) → {out['store']} v{out['version']} (was v{out['previous']}): {', '.join(out['rules'])}")
    elif args.pref_cmd == "list":
        print(f"{out['store']} ({out['path']}), current v{out['current']}:")
        for v in out["versions"]:
            print(f"  {'*' if v['current'] else ' '} v{v['version']} {v['action']:<8} {v['at'] or '':<26} {v['by'] or '':<12} {', '.join(v['keys']) or '-'}  {v.get('reason') or ''}")
    elif args.pref_cmd == "show":
        print(f"{out['store']} v{out['version']} ({out['action']}):")
        for k, r in sorted(out["rules"].items()):
            print(f"  {k} = {json.dumps(r['value'], ensure_ascii=False)}  (by {r.get('by')}, feedback {r.get('feedback_id')})")
    elif args.pref_cmd == "diff":
        print(f"{out['store']} v{out['from']} → v{out['to']}:")
        for k, v in out["added"].items():
            print(f"  + {k} = {json.dumps(v, ensure_ascii=False)}")
        for k, v in out["removed"].items():
            print(f"  - {k} = {json.dumps(v, ensure_ascii=False)}")
        for k, v in out["changed"].items():
            print(f"  ~ {k}: {json.dumps(v['before'], ensure_ascii=False)} → {json.dumps(v['after'], ensure_ascii=False)}")
    else:
        print(f"{out['store']} v{out['version']}: the rules of v{out['rolled_back_to']} (was v{out['previous']})")
    return 0


def cmd_corrections(args, svc: Service) -> int:
    out = svc.corrections(load_ir(args.project), args.project)
    if args.json:
        _print(out, True)
        return 0
    for r in out["versions"]:
        ch = r.get("change_from_previous")
        print(f"  v{r['plan_version']}: {r['feedback']} correction(s) / {r['delivered_minutes']:.2f} min = {r['cpm'] if r['cpm'] is not None else '-'} per minute"
              + (f" ({ch:+.3f} from the previous version)" if ch is not None else ""))
    if out.get("channel_recent_average"):
        a = out["channel_recent_average"]
        print(f"  channel {out['channel']}: recent average {a['cpm']} per minute over {a['projects']} project(s)"
              + (f"; this project {out['change_from_channel_average']:+.3f}" if out.get("change_from_channel_average") is not None else ""))
    print("  " + out["note"])
    return 0


def _print_diff(diff: Dict[str, Any]) -> None:
    print(f"PlanDiff v{diff['from_version']} → v{diff['to_version']}:" + (" (no changes)" if diff["empty"] else ""))
    for line in diff["summary"]:
        print("  ", line)


def cmd_diff(args, svc: Service) -> int:
    from video_agent.project.diff import plan_diff
    from video_agent.project.ir import snapshot_path
    cur = load_ir(args.project)
    to_doc = cur.doc
    if args.to is not None and args.to != cur.version:
        to_doc = load_ir(snapshot_path(args.project, args.to)).doc
    from_v = args.__dict__["from"] if args.__dict__.get("from") is not None else to_doc["plan"]["version"] - 1
    if from_v < 1:
        print("nothing to compare: this is plan v1", file=sys.stderr)
        return 2
    from_doc = load_ir(snapshot_path(args.project, from_v)).doc if from_v != cur.version else cur.doc
    diff = plan_diff(from_doc, to_doc)
    hist = next((h for h in to_doc["revision"]["history"] if h["version"] == to_doc["plan"]["version"]), None)
    if hist:
        for did, reason in (hist.get("rejection_reasons") or {}).items():
            dec = next((d for d in to_doc["decisions"] if d["id"] == did), None)
            diff["summary"].insert(0, f"REJECTED {dec['subject'] if dec else did}: {dec['decision'] if dec else ''} — {reason}")
    _print(diff, True) if args.json else _print_diff(diff)
    return 0


def cmd_check(args, svc: Service) -> int:
    out = svc.check(args.output, args.platform, qc=bool(getattr(args, "qc", False)))
    if args.json:
        _print(out, True)
    else:
        p = out["probe"]
        v, a = p.get("video") or {}, p.get("audio") or {}
        print(f"{args.output}: {p.get('duration')}s, {v.get('codec')} {v.get('width')}x{v.get('height')} @ {v.get('fps')}fps, " + (f"audio {a.get('codec')} {a.get('channels')}ch" if a else "no audio"))
        for r in out["check"].get("checks", []):
            print(f"  {r['status']:4s} {r['check']:14s} {r['value']}  (expected {r['expected']})" + (f"  -> {r['fix']}" if r["status"] != "PASS" and r.get("fix") else ""))
        if out.get("qc"):
            q = out["qc"]
            print(f"  qc   {q.get('verdict') or 'not admitted'}  report {q.get('report_id') or '-'}" + (f"  problems: {'; '.join(q['problems'])}" if q.get("problems") else ""))
            for c in q.get("checks") or []:
                if c.get("status") != "PASS":
                    print(f"       {c.get('status'):4s} {c.get('check_id')}  {', '.join(c.get('finding_codes') or [])}")
    ok = bool(out["check"].get("ok")) and (not out.get("qc") or out["qc"].get("verdict") in ("PASS", "WARN"))
    return 0 if ok else 1


def _print_plan(doc) -> None:
    pl = doc["plan"]
    print(f"Production plan {pl.get('id', '-')} v{pl['version']}  status {pl.get('status', '-')}  objective: {pl.get('objective', '')}")
    for line in pl["summary"]:
        print("  -", line)
    if pl.get("steps"):
        print("Steps (deterministic order):")
        for st in pl["steps"]:
            scope = st.get("temporal_scope")
            sc = f"  scope {scope['start']:.3f}-{scope['end']:.3f}" if scope and scope.get("end") is not None else ""
            deps = f"  after {','.join(st['depends_on'])}" if st.get("depends_on") else ""
            print(f"  {st['order']:2d}. {st['id']:28s} {st['skill']:22s} -> {st.get('tool') or '-':22s} [{st.get('status', '?')}]{sc}{deps}  evidence {len(st.get('evidence') or [])}")
    if pl.get("outputs"):
        print("Planned outputs:")
        for o in pl["outputs"]:
            print(f"  {o['role']:10s} {o['logical']}  format={o['format']}  expected={json.dumps(o.get('expected') or {}, default=str)}")


def _art_line(a) -> str:
    return f"{a['id']}  {a.get('type', ''):9s} {a.get('logical_name', '')}  v{a.get('plan_version', '?')}  qa={a.get('qa_status')}  {a.get('stage')}/{a.get('delivery_status')}  sha256={(a.get('hash') or '')[:12]}  {a.get('name', '')}"


def cmd_artifacts(args, svc: Service) -> int:
    ir = load_ir(args.project) if args.project else None
    rows = svc.artifacts(ir, job_id=args.job)
    if args.json:
        _print(rows, True)
        return 0
    for a in rows:
        print(_art_line(a))
    if not rows:
        print("no registered artifacts")
    return 0


def cmd_status(args, svc: Service) -> int:
    """ADR-140: a job's state, its progress (step, percent, ETA, chunk) and its error class."""
    st = svc.status(args.job)
    if args.json:
        _print(st, True)
        return 0
    pr = st.get("progress") or {}
    step = pr.get("step") or {}
    print(f"job {st['job']}  {st['state']}" + (f"  {pr.get('percent', 0):.1f}%  step {step.get('index')}/{pr.get('total')} {step.get('tool', '')}"
                                               + (f"  chunk {pr['chunk']}" if pr.get("chunk") is not None else "")
                                               + (f"  ETA {pr.get('eta_seconds', 0):.0f} s" if pr.get("eta_seconds") is not None else "") if pr else ""))
    if st.get("error"):
        e = st["error"]
        print(f"  error: {e.get('error_class')} ({e.get('code') or e.get('recovery_class') or '-'}); retry helps: {'yes' if e.get('retry_helps') else 'no'}")
        if e.get("fix"):
            print(f"  fix: {e['fix']}")
    return 0


def cmd_artifact(args, svc: Service) -> int:
    a = svc.artifact(args.artifact_id)
    if args.json:
        _print(a, True)
        return 0
    print(_art_line(a))
    print(f"  path      : {a['path']}\n  size      : {a['size']}  format {a['format']}  tool {a['tool']}@{a['tool_version']}")
    print(f"  plan      : {a['plan_id']} v{a['plan_version']}  step {a.get('step_id')}  decisions {','.join(a.get('decision_ids') or [])}")
    print(f"  jobs      : {','.join(a['jobs'])}  operations {','.join(a.get('operations') or [])}")
    print(f"  qa        : {a['qa'].get('status')} (pass {a['qa'].get('pass')} warn {a['qa'].get('warn')} fail {a['qa'].get('fail')})")
    print(f"  integrity : {'ok' if a['integrity']['ok'] else a['integrity']['error']}")
    for h in a.get("delivery_history") or []:
        print(f"  history   : {h}")
    return 0


def cmd_deliver(args, svc: Service) -> int:
    try:
        a = svc.promote_artifact(args.artifact_id, "final", who=args.by, reason=args.reason or "", channel=args.channel)
    except Exception as e:  # noqa: BLE001 — surfaced as exit code 3 with the lifecycle reason
        print(f"error: {e}", file=sys.stderr)
        return 3
    _print(a, True) if args.json else print(_art_line(a))
    return 0


def cmd_publish(args, svc: Service) -> int:
    """ADR-087: the one upload of a delivered artifact with the dry run's confirmation token -- for a human to type (not an MCP tool)."""
    try:
        res = svc.publish(args.artifact_id, args.confirm, who=args.by)
    except Exception as e:  # noqa: BLE001 — every refusal is reported, nothing was uploaded
        print(f"error: {e}", file=sys.stderr)
        return 3
    _print(res, True)
    return 0 if res.get("uploaded") else 4


def cmd_archive(args, svc: Service) -> int:
    if args.artifact_id:
        try:
            a = svc.archive_artifact(args.artifact_id, who=args.by, reason=args.reason or "")
        except Exception as e:  # noqa: BLE001
            print(f"error: {e}", file=sys.stderr)
            return 3
        _print(a, True) if args.json else print(_art_line(a))
        return 0
    ir = load_ir(args.project)
    idx = svc.artifact_store().archive_index(ir.doc["project"]["id"])
    if args.json:
        _print(idx, True)
        return 0
    for e in idx["entries"]:
        print(f"{e['artifact_id']}  {e['logical_name']}  plan {e['plan_id']} v{e['plan_version']}  jobs {','.join(e['jobs'])}  qa={e['qa_status']}  sha256={e['sha256'][:12]}  archived {e['archived_at']}")
    if not idx["entries"]:
        print("archive is empty for this project")
    return 0


def cmd_events(args, svc: Service) -> int:
    ir = load_ir(args.project)
    events = ir.doc["timeline"].get("events") or []
    if args.json:
        _print(events, True)
        return 0
    for e in events:
        r = e["range"]
        end = "" if r.get("end") is None else f"-{r['end']:.3f}"
        print(f"{e['id']}  {e.get('event_type', ''):16s} {e.get('subtype', ''):12s} {r['start']:8.3f}{end:<10s} {e.get('provenance') or e['kind']:12s} asset={e.get('asset_id') or '-'}  evidence={','.join(e.get('evidence') or [])}")
    return 0


def cmd_context(args, svc: Service) -> int:
    """The production situation recorded in an IR: per timeline scope, which kinds of events are active (references only)."""
    from video_agent.context import contexts_at, contexts_between
    ir = load_ir(args.project)
    ctxs = Service.contexts_of(ir.doc)
    if args.at is not None:
        ctxs = contexts_at(ctxs, args.at, args.timeline)
    elif args.between:
        ctxs = contexts_between(ctxs, args.between[0], args.between[1], args.timeline)
    elif args.timeline:
        ctxs = [c for c in ctxs if c.timeline_id == args.timeline]
    if args.json:
        _print([c.to_dict() for c in ctxs], True)
        return 0
    for c in ctxs:
        tracks = ", ".join(f"{t['event_type']}/{t['subtype']}×{len(t['event_ids'])}" for t in c.tracks) or "nothing observed"
        print(f"{c.id}  {c.timeline_id:24s} {c.scope['start']:8.3f}-{c.scope['end']:8.3f}  {tracks}  obs={len(c.observation_ids)} inf={len(c.inference_ids)}")
    return 0


def cmd_sessions(args, svc: Service) -> int:
    ir = load_ir(args.project)
    sessions = ir.doc["timeline"].get("sessions") or []
    if args.json:
        _print(sessions, True)
        return 0
    for x in sessions:
        print(f"{x['id']}  {x['name']}  {x['range']['start']:.3f}-{x['range']['end']:.3f}  assets={','.join(x['asset_ids'])}  events={len(x['event_ids'])}  {x.get('provenance', '')}")
    return 0


def cmd_explain(args, svc: Service) -> int:
    if not getattr(args, "artifact", None) and not args.project:
        raise ValueError("PROJECT is required for --decision / --step / --context / --observation / --pipeline (only --artifact does not need one)")
    if getattr(args, "pipeline", False):
        ir = load_ir(args.project)
        job = prov = None
        arts = svc.artifacts(ir)
        runs = ir.doc.get("provenance", {}).get("runs") or []
        if runs:
            from video_agent.jobs import JobStore
            j = JobStore(svc.workspace).load(runs[-1]["job_id"])
            if j is not None:
                job = j.to_dict()
                pp = Path(j.dir) / "provenance.json"
                if pp.exists():
                    prov = json.loads(pp.read_text(encoding="utf-8"))
        info = svc.explain_pipeline(ir.doc, job=job, provenance=prov, artifacts=arts)
        if args.json:
            _print(info, True)
            return 0
        print("  ".join(f"{lv} {info['counts'][lv]}" for lv in info["levels"]))
        for row in info["rows"]:
            refs = row.get("evidence") or row.get("decisions") or row.get("depends_on") or []
            print(f"{row['level']:12s} {str(row.get('id'))[:44]:44s} {str(row.get('detail') or '')[:110]}" + (f"  ← {','.join(str(x) for x in refs)[:80]}" if refs else ""))
        print(f"boundary: {info['boundary']}")
        return 0
    if getattr(args, "artifact", None):
        info = svc.explain_artifact(args.artifact)
        if args.json:
            _print(info, True)
            return 0
        a = info["artifact"]
        print(f"Artifact {a['id']}  {a['logical_name']}  sha256 {a['hash']}  qa {a['qa_status']}  {a['stage']}/{a['delivery_status']}")
        print(f"  jobs {','.join(info['jobs'])}  plan {a['plan_id']} v{a['plan_version']}")
        for op in info["operations"]:
            print(f"  operation {op.get('what')}  skill {op.get('skill')}  decisions {','.join(op.get('decision') or [])}")
        if info.get("step"):
            st = info["step"]["step"]
            print(f"  step {st['id']}  {st['skill']} -> {st.get('tool')}")
            for row in info["step"]["chain"]:
                print(f"{'  ' * (row['level'] + 2)}{row['kind']:11s} {row['id']}  {row.get('provenance') or ''}  {row.get('detail') or ''}" + (f"  source {row['source']}" if row.get("source") else ""))
        return 0
    ir = load_ir(args.project)
    if getattr(args, "context", None):
        try:
            info = svc.explain_context(ir.doc, args.context)
        except KeyError:
            print("no such context", file=sys.stderr)
            return 1
        if args.json:
            _print(info, True)
            return 0
        for row in info["chain"]:
            extra = f"  source {row['source']}" if row.get("source") else ""
            extra += f"  [{row['generator']}]" if row.get("generator") else ""
            extra += f"  {row['approval']}/{row['status']}" if row.get("approval") else ""
            print(f"{'  ' * row['level']}{row['kind']:11s} {row['id']}  {row.get('provenance') or ''}  {row.get('detail') or ''}{extra}")
        print(f"boundary: {info['boundary']}")
        return 0
    if getattr(args, "observation", None):
        try:
            info = svc.explain_observation(ir.doc, args.observation)
        except KeyError:
            print("no such observation", file=sys.stderr)
            return 1
        if args.json:
            _print(info, True)
            return 0
        o = info["observation"]
        print(f"Observation {o['id']}  {o['kind']}  {o['source']}  provenance {o.get('provenance')}")
        for row in info["chain"]:
            print(f"{'  ' * (row['level'] + 1)}{row['kind']:11s} {row['id']}  {row.get('provenance') or ''}  {row.get('detail') or ''}" + (f"  source {row['source']}" if row.get("source") else ""))
        print(f"  boundary: {info['boundary']}")
        return 0
    if getattr(args, "step", None):
        from video_agent.agent.production_plan import explain_step
        try:
            info = explain_step(ir.doc, args.step)
        except KeyError:
            print("no such step", file=sys.stderr)
            return 1
        if args.json:
            _print(info, True)
            return 0
        st = info["step"]
        print(f"Step {st['id']}  {st['skill']} -> {st.get('tool') or '-'}  status {st.get('status')}  scope {st.get('temporal_scope')}")
        for row in info["chain"]:
            extra = ""
            if row.get("ai"):
                extra = f"  AI {row['ai'].get('provider')}/{row['ai'].get('model')} hash={(row['ai'].get('response_hash') or '')[:12]}"
            if row.get("source"):
                extra += f"  source {row['source']}"
            print(f"{'  ' * row['level']}{row['kind']:11s} {row['id']}  {row.get('provenance') or ''}  {row.get('detail') or ''}{extra}")
        return 0
    decs = ir.doc["decisions"]
    if args.decision:
        try:
            infos = svc.explain_decision(ir.doc, args.decision)
        except KeyError:
            print("no such decision", file=sys.stderr)
            return 1
        if args.json:
            _print(infos, True)
            return 0
        for info in infos:
            d = info["decision"]
            print(f"{d['id']}  {d['subject']}  [{d.get('type') or '-'}]\n  decision : {d['decision']}\n  why      : {d['reason']}\n  confidence {d['confidence']:.2f}  risk {d['risk']}  approval {d['approval']}  status {d['status']}  provenance {d['provenance']}  executable {'yes' if info['executable'] else 'no'}")
            rv = info.get("review")
            if rv:
                print(f"  review   : {rv['action']} by {rv['by']} at {rv['at']} (plan v{rv['plan_version']})" + (f" — {rv['reason']}" if rv.get("reason") else ""))
            print("  basis:")
            for b in info["basis"]:
                extra = f"  [{b['rule_id']}]" if b.get("rule_id") else ""
                extra += "  (constraint)" if b.get("hard") else ""
                extra += f"  source {b['source']}" if b.get("source") else ""
                print(f"    {b['kind']:11s} {b.get('key') or '-'} = {json.dumps(b.get('value'), default=str, ensure_ascii=False)}  {b.get('provenance') or ''}{extra}")
                for n in b.get("notes") or []:
                    print(f"                {n}")
            print("  evidence:")
            for row in info["evidence"]:
                print(f"{'  ' * (row['level'] + 1)}{row['kind']:11s} {row['id']}  {row.get('provenance') or ''}  {row.get('detail') or ''}" + (f"  source {row['source']}" if row.get("source") else ""))
            for alt in d.get("alternatives") or []:
                print(f"    alternative: {alt['decision']} — {alt['reason']}" + (f" (cost: {alt['cost']})" if alt.get("cost") else ""))
            if info["plan"]["steps"] or info["plan"]["operations"]:
                print("  plan:")
                for st in info["plan"]["steps"]:
                    print(f"    step {st['id']}  {st['skill']} -> {st.get('tool') or '-'}  status {st.get('status')}  params {json.dumps(st.get('params'), default=str)}")
                for op in info["plan"]["operations"]:
                    print(f"    ir   {op['section']}.{op['type']}  " + json.dumps({k: v for k, v in op.items() if k not in ('section', 'type') and v is not None}, default=str))
            else:
                print("  plan: no step / operation cites this decision (it is not executed)")
            print(f"  boundary : {info['boundary']}")
        return 0
    evidence = {o["id"]: o for o in ir.doc["analysis"]["observations"]}
    evidence.update({i["id"]: i for i in ir.doc["analysis"]["inferences"]})
    evidence.update({e["id"]: e for e in ir.doc["timeline"]["events"]})
    evidence.update({r["id"]: r for r in ir.doc["requirements"]})
    if args.json:
        _print([{**d, "evidence_detail": [evidence.get(e, e) for e in d["evidence"]]} for d in decs], True)
        return 0
    reviews = ir.doc["execution"].get("reviews") or {}
    for d in decs:
        print(f"{d['id']}  {d['subject']}  [{d.get('type') or '-'}]\n  decision : {d['decision']}\n  why      : {d['reason']}\n  confidence {d['confidence']:.2f}  risk {d['risk']}  approval {d['approval']}  status {d['status']}  provenance {d['provenance']}")
        rv = reviews.get(d["id"])
        if rv:
            print(f"  review   : {rv['action']} by {rv['by']} at {rv['at']} (plan v{rv['plan_version']})" + (f" — {rv['reason']}" if rv.get("reason") else ""))
        for e in d["evidence"]:
            ev = evidence.get(e)
            if isinstance(ev, dict):
                kind = ev.get("kind") or ev.get("type") or ev.get("key")
                detail = ev.get("statement") or json.dumps(ev.get("data") or ev.get("metadata") or ev.get("value"), default=str)[:120]
                print(f"    evidence {e} [{kind}] {detail}")
            else:
                print(f"    evidence {e}")
        for alt in d.get("alternatives", []):
            print(f"    alternative: {alt['decision']} — {alt['reason']}" + (f" (cost: {alt['cost']})" if alt.get("cost") else ""))
    calls = ir.doc["provenance"].get("ai_calls") or []
    if calls:
        prov = ir.doc["provenance"].get("ai_provider") or {}
        print(f"AI: provider {prov.get('provider', '?')} model {prov.get('model', '?')}, {len(calls)} call(s); recommendations are proposals (AI_GENERATED), never execution authority")
        for c in calls:
            print(f"  {c['at']}  {c['task_type']}  {'ok' if c['ok'] else 'FAILED ' + (c.get('error') or {}).get('kind', '')}  hash={(c.get('response_hash') or '-')[:12]}  latency={c.get('latency_s')}s")
    return 0


def cmd_follow(args, svc: Service) -> int:
    """ADR-136: follow a recording still being written (media-analysis-skill follow) until it is complete, then plan it (and render)."""
    from .agent import follow as follow_task
    from .agent.deadline import DeadlineError
    try:
        if args.deadline_after:
            follow_task.parse_after(args.deadline_after)   # refused before the wait, not hours later
        reqs = _kv(args.set)
        svc.check_plan_options(reqs, args.chunk_seconds)   # the plan's own refusals of the keys, before the wait too
        if args.output and Path(args.recording).exists() and (Path(args.output).resolve() == Path(args.recording).resolve()
                                                              or (Path(args.output).exists() and os.path.samefile(args.output, args.recording))):
            raise ValueError(f"-o {args.output} is the recording itself; the project must be written to another file")
    except (DeadlineError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    emit = (lambda line: print(line, file=sys.stderr, flush=True)) if args.json else (lambda line: print(line, flush=True))
    if not args.json:
        print(f"Following {args.recording} every {args.interval:g} s (complete on " + ", ".join(
            x for x in (("--final" if args.final else ""), (f"marker {args.complete_marker}" if args.complete_marker else ""), f"{args.settle:g} s unchanged") if x) + ")")
    try:
        max_wait = follow_task.parse_after(args.max_wait) if args.max_wait else None
        rec = svc.follow_recording(args.recording, interval=args.interval, settle=args.settle, marker=args.complete_marker, final=args.final,
                                   kind=args.kind, max_wait=max_wait, once=args.once, emit=emit)
    except (follow_task.FollowError, DeadlineError) as e:
        code = getattr(e, "code", "INVALID_REQUEST")
        if args.json:
            _print({"status": "FAILED", "error": {"code": code, "message": str(e)}}, True)
        else:
            print(f"error ({code}): {e}", file=sys.stderr)
        return 3 if code in ("SKILL_MISSING", "SKILL_TOO_OLD") else 1
    if not rec.get("complete"):
        if args.json:
            _print({"status": "GROWING", "follow": rec}, True)
        return 0
    ir = svc.plan([rec["recording"]], args.profile, request_text=args.request or "", user_requirements=reqs, project_name=args.name,
                  params={"language": args.language}, chunk_seconds=args.chunk_seconds)
    ir.doc["provenance"]["follow"] = rec
    if args.deadline_after:
        dl = svc.apply_deadline_after(ir, args.deadline_after, rec)
    else:
        dl = None
    out = args.output or default_plan_path(svc.workspace, [rec["recording"]], args.profile)
    if Path(out).resolve() == Path(rec["recording"]).resolve() or (Path(out).exists() and os.path.samefile(out, rec["recording"])):
        print(f"error: {out} is the recording itself; the project is not written over it", file=sys.stderr)   # preserve the original media
        return 2
    save_ir(ir, out)
    rep = svc.validate(ir)
    result: Dict[str, Any] = {"status": "PLANNED", "project": out, "follow": rec, "summary": ir.doc["plan"]["summary"], "validation": rep.to_dict(),
                              **({"deadline": dl} if dl else {})}
    if not args.json:
        print(f"Project IR: {out}")
        _print_plan(ir.doc)
        if dl:
            print(f"Deadline {dl['deadline']} (detected {rec['detected_at']}): estimated {dl['estimated_seconds']:.0f} s of {dl['budget_seconds']:.0f} s left ({dl['status']})")
            for d in dl["dropped"]:
                print(f"  dropped {d['group']}: {d['reason']}")
            if dl.get("warning"):
                print(f"  AT RISK: {dl['warning']}")
    if args.render and rep.ok:
        approve = [a for x in (args.approve or []) for a in x.split(",") if a]
        r = svc.render(load_ir(out), out, approve=approve or None)
        result.update(status=r["status"], render={"job": r["job"]["id"], "status": r["status"], **({"chunks": r["chunks"]} if r.get("chunks") else {}),
                                                  **({"pending": [d["id"] for d in r.get("pending") or []]} if r.get("pending") else {})})
        if not args.json:
            print(f"Job {r['job']['id']}: {r['status']}")
            for d in r.get("pending") or []:
                print(f"  CONFIRM {d['id']}  {d['subject']}: {d['decision']}")
    if args.json:
        _print(result, True)
    if not rep.ok:
        return 2
    return _render_exit(result["render"]["status"]) if "render" in result else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="video-agent", description="AI video production orchestrator (ffmpeg-skill as the execution engine)")
    ap.add_argument("--version", action="version", version=f"video-agent {__version__}")
    ap.add_argument("--workspace", help="workspace root (default $VIDEO_AGENT_WORKSPACE or ./video-agent-work)")
    ap.add_argument("--ffmpeg-skill-dir", help="path to an ffmpeg-skill checkout (default $VIDEO_AGENT_FFMPEG_SKILL_DIR or ~/.claude/skills/ffmpeg-skill)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("doctor", help="inspect the environment (AVAILABLE / MISSING / DEGRADED / UNKNOWN)")
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("skills", help="list skills with their status here (AVAILABLE / UNAVAILABLE / NOT_IMPLEMENTED) and the selected tool")
    p.add_argument("--check-provides", action="store_true",
                   help="read-only diagnostic: does each Skill's Capability Contract provides[] match what this Agent "
                        "recognizes and a production SkillSpec consumes? (PROVIDES_VALID / PROVIDES_MISMATCH / "
                        "CAPABILITY_UNCONSUMED / CAPABILITY_MISSING / UNKNOWN). Never affects tool selection.")
    p.set_defaults(fn=cmd_skills)
    p = sub.add_parser("analyze", help="probe media and list observed events")
    p.add_argument("inputs", nargs="+"); p.add_argument("--profile", default="generic"); p.add_argument("--no-hash", action="store_true", help="skip sha256 of sources (faster on huge files)")
    p.add_argument("--strategy", choices=["FULL", "TARGETED", "CACHED_ONLY"], help="analysis strategy (default: profile policy analysis.strategy, else FULL)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the observation cache")
    p.add_argument("--kind", action="append", dest="kinds", help="analysis kind(s) to run in addition to the core kinds (e.g. duration, integrity, scene_detection)")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("transcribe", help="speech recognition through transcription-skill → transcript Observation + SpeechEvents (recognition only)")
    p.add_argument("inputs", nargs="+"); p.add_argument("--profile", default="generic"); p.add_argument("--no-hash", action="store_true", help="skip sha256 of sources")
    p.add_argument("--language", help="ISO 639-1 code (ja, en, …); default: the engine detects it")
    p.add_argument("--engine", help="engine id declared by the Skill's contract (default: the Skill's default engine)")
    p.add_argument("--model", help="model name for the engine (never a path)")
    p.add_argument("--offline", action="store_true", help="hard constraint: no remote engine, no model download (missing model → unavailable)")
    p.add_argument("--word-timestamps", action="store_true", help="also record per-word timestamps")
    p.add_argument("--initial-prompt", help="vocabulary hint passed to the decoder (names, terms); not an instruction")
    p.add_argument("--beam-size", type=int); p.add_argument("--timeout", type=float, help="budget: seconds the engine may run"); p.add_argument("--max-audio-seconds", type=float)
    p.add_argument("--allowed-input", action="append", dest="allowed_inputs", metavar="DIR", help="input roots for the Skills' path policy (repeatable; default: the inputs' directories)")
    p.add_argument("--strategy", choices=["FULL", "TARGETED", "CACHED_ONLY"]); p.add_argument("--no-cache", action="store_true", help="do not read or write caches (the Skill's included)")
    p.add_argument("--kind", action="append", dest="kinds", help="additional analysis kind(s)")
    p.set_defaults(fn=cmd_transcribe)
    p = sub.add_parser("propose", help="cut proposals with reasons (retakes, silent / static spans) through video-editing-skill; nothing is cut (ADR-099)")
    p.add_argument("input"); p.add_argument("--transcript", help="JSON {words: [{word, start, end}]} of the input: propose retakes (repeats, restarts, fragments, fillers)")
    p.add_argument("--language", help="the transcript's language profile (en default, ja)"); p.add_argument("--min-confidence", type=float)
    p.add_argument("--silence", action="store_true", help="propose silent spans"); p.add_argument("--silence-threshold", type=float, help="dB (-90..-5)")
    p.add_argument("--silence-min", type=float, help="seconds (>= 0.05)"); p.add_argument("--static", action="store_true", help="propose spans without motion")
    p.add_argument("--combine", choices=["and", "or"], help="silence and static together: both (and) or either (or)")
    p.add_argument("-o", "--output", help="where to write the proposals (default <workspace>/proposals/<stem>.proposals.json)")
    p.set_defaults(fn=cmd_propose)
    p = sub.add_parser("retakes", help="retake candidates with their quoted words, found by video-editing-skill `propose`, for the user to approve one by one; nothing is cut (ADR-160)")
    p.add_argument("input"); p.add_argument("--transcript", help="JSON {words: [{word, start, end}]} of the input: propose retakes (repeats, restarts, fragments, fillers)")
    p.add_argument("--language", help="the transcript's language profile (en default, ja)"); p.add_argument("--min-confidence", type=float)
    p.add_argument("--silence", action="store_true", help="propose silent spans"); p.add_argument("--silence-threshold", type=float, help="dB (-90..-5)")
    p.add_argument("--silence-min", type=float, help="seconds (>= 0.05)"); p.add_argument("--static", action="store_true", help="propose spans without motion")
    p.add_argument("--combine", choices=["and", "or"], help="silence and static together: both (and) or either (or)")
    p.add_argument("-o", "--output", help="where to write the proposals (default <workspace>/proposals/<stem>.proposals.json)")
    p.set_defaults(fn=cmd_retakes)
    p = sub.add_parser("selects", help="batch selects: keep or reject every shot of 1-50 clips with the reasons; nothing is rendered (ADR-124)")
    p.add_argument("inputs", nargs="+", help="a folder of clips or the clips (1-50)")
    p.add_argument("--min-shot", type=float, help="shortest usable shot in seconds (default 1.0)")
    p.add_argument("--max-blur", type=float, help="soft above this blurdetect value (default: 1.3 x the batch's 25th percentile)")
    p.add_argument("--max-jitter", type=float, help="shaky above this camera jitter, %% of the width (default 1.0)")
    p.add_argument("--under-luma", type=float, help="under-exposed below this mean luma (default 40)")
    p.add_argument("--over-luma", type=float, help="over-exposed above this mean luma (default 210)")
    p.add_argument("--min-score", type=float, help="reject usable shots scoring below this (0-100)")
    p.add_argument("--max-duration", type=float, help="keep the best-scored usable shots that fit this many seconds (then source order)")
    p.add_argument("--reject-dead-air", action="store_true", help="reject silent / speechless shots (default: flagged only)")
    p.add_argument("-o", "--output", help="where to write the selects file (default <workspace>/selects/selects.json)")
    p.set_defaults(fn=cmd_selects)
    p = sub.add_parser("pacing", help="preview or apply a reference-derived pacing profile and verify the delivery")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True, help="new MKV or MP4 in the workspace")
    p.add_argument("--reference", action="append", default=[], help="completed reference video (repeatable)")
    p.add_argument("--profile", help="preset or reviewed profile; fallback when a reference is uncertain")
    p.add_argument("--protect-ranges", help="upstream source-clock protect-ranges@1 JSON")
    p.add_argument("--apply", action="store_true", help="execute the approved edit (needs --confirm)")
    p.add_argument("--confirm", help="the confirm_token the preview printed, passed only after the user approved its cuts")
    p.set_defaults(fn=cmd_pacing)

    p = sub.add_parser("transcript-edit", help="preview cutting the words / sentences you choose from the transcript (ripple delete); nothing is cut (ADR-123)")
    p.add_argument("input"); p.add_argument("--transcript", required=True, help="the input's transcript (transcription-skill transcript JSON with word timings)")
    p.add_argument("--remove-words", help="word index ranges to remove, e.g. 12-40,55"); p.add_argument("--remove-segments", help="sentences (segment ids) to remove")
    p.add_argument("--keep-words", help="word index ranges to keep (everything else goes)"); p.add_argument("--keep-segments", help="sentences (segment ids) to keep")
    p.add_argument("--include-overlap", action="store_true", help="also remove kept words that overlap the removed speech (default: refuse)")
    p.add_argument("--subtitles", action="append", help="SRT / VTT of the input to retime (repeatable)")
    p.add_argument("--no-silence", action="store_true", help="do not move cut edges onto measured silence")
    p.add_argument("-o", "--output", help="where to write the transcript-edit file (default <workspace>/transcript_edits/<stem>.transcript-edit.json)")
    p.set_defaults(fn=cmd_transcript_edit)
    p = sub.add_parser("plan", help="analyze, decide and write a Project IR (with no input file: a production with no source media, ADR-151)")
    p.add_argument("inputs", nargs="*", help="media files; none = a text-only PV / opening / loop made from --copy and the request's motion slots")
    p.add_argument("--copy", metavar="FILE", help="no input file: the text on screen, a .txt (one card per line, a tab adds a subtitle) or a .csv (title[,subtitle]) (ADR-151)")
    p.add_argument("--music", metavar="FILE", help="no input file: music under the clip (at least as long as it; not with loop) (ADR-151)")
    p.add_argument("--profile", default="generic"); p.add_argument("--request", help="free-text request (only unambiguous phrases are used); with no input file it is the brief of motion slots (ADR-150)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="explicit USER requirement, e.g. audio.loudness.target_lufs=-16 or edit.trim_leading_silence=true")
    p.add_argument("--name"); p.add_argument("-o", "--output", help="where to write project.json (default: <workspace>/plans/<name>.project.json)")
    p.add_argument("--allow-source-dir", action="store_true", help="write project.json next to the source (default keeps source directories untouched)")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--strategy", choices=["FULL", "TARGETED", "CACHED_ONLY"], help="analysis strategy (default: profile policy analysis.strategy, else FULL)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the observation cache")
    p.add_argument("--kind", action="append", dest="kinds", help="additional analysis kind(s) to record in the IR (e.g. transcript, duration)")
    p.add_argument("--language", help="transcript kind: ISO 639-1 code for recognition (default: detected by the engine)")
    p.add_argument("--offline", action="store_true", help="transcript kind: no remote engine, no model download")
    p.add_argument("--ai-brief", action="store_true", help="the chat model this runs in (Claude Code, Claude Desktop) is the AI: output what it should read, then answer with `revise --ai-recommendations` (ADR-050)")
    p.add_argument("--ai-model", help="name of the chat model, recorded in provenance (default host-chat)")
    p.add_argument("--brief", help="the brief in the user's own words, read into --set keys (AI provider, else rule-based; explicit --set wins; ADR-061)")
    p.add_argument("--brief-requirements", metavar="FILE", help="the chat model's JSON answer to the brief (host provider, ADR-061)")
    p.add_argument("--channel", help="the channel / brand / series this video belongs to: its stored preferences apply, and channel-scoped feedback goes there (ADR-111)")
    p.add_argument("--no-preferences", action="store_true", help="plan without the stored preferences (global and channel)")
    p.add_argument("--entity-project", help="the entity memory's project store to apply on top of the global one (default: --channel) (ADR-128)")
    p.add_argument("--no-entities", action="store_true", help="plan without the entity memory")
    p.add_argument("--chunk-seconds", type=float, metavar="S", help="render the delivery in chunks of S seconds on whole frames (ADR-135; default: 600 s chunks "
                   "for a programme of 30 min or more; 0: never chunk); render --resume restarts at the first unfinished chunk")
    p.add_argument("--deadline", help="deadline mode (撮って出し, ADR-133): 30m, 1h30m, 90s, minutes, or HH:MM; optional finishing that would miss it is dropped, and the plan says so")
    template_cli.add_plan_args(p)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("follow", help="follow a recording still being written (MKV / MPEG-TS / fragmented MP4) until it is complete, then plan it (ADR-136)")
    p.add_argument("recording")
    p.add_argument("--profile", default="generic")
    p.add_argument("--interval", type=float, default=10.0, help="seconds between looks (default 10)")
    p.add_argument("--settle", type=float, default=30.0, help="complete when size and mtime are unchanged this many seconds (default 30, ingest-skill's rule)")
    p.add_argument("--complete-marker", help="complete when this file exists (the recorder or a person creates it when the recording ends)")
    p.add_argument("--final", action="store_true", help="the recording has already ended: measure to the end now")
    p.add_argument("--kind", default="silence", choices=["silence", "scene_detection"], help="what media-analysis-skill measures as the file grows (default silence)")
    p.add_argument("--max-wait", help="give up when not complete after this long (e.g. 9h); the follow state is kept")
    p.add_argument("--once", action="store_true", help="look once, report, and exit (0 while it grows)")
    p.add_argument("--deadline-after", help="deadline mode (ADR-133) counted from the end of the recording: e.g. 30m after the completion was detected")
    p.add_argument("--render", action="store_true", help="render the plan once it is made (CONFIRM decisions still wait for --approve)")
    p.add_argument("--approve", action="append", help="decision ids (or all) to approve for --render")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE"); p.add_argument("--request"); p.add_argument("--language"); p.add_argument("--name")
    p.add_argument("--chunk-seconds", type=float, metavar="S", help="as plan --chunk-seconds (ADR-135)")
    p.add_argument("-o", "--output")
    p.set_defaults(fn=cmd_follow)
    p = sub.add_parser("brief", help="read a brief into --set keys (no media analysed): what plan --brief would apply (ADR-061)")
    p.add_argument("text"); p.add_argument("--profile", default="generic")
    p.add_argument("--blank", action="store_true", help="the brief of a production with no source media: the motion slots (style, duration, bpm, aspect, loop, alpha); what it leaves open comes back as questions (ADR-150)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="explicit requirements: they win over the brief")
    p.add_argument("--ai-brief", action="store_true", help="output the brief for the chat model this runs in (host provider)")
    p.add_argument("--brief-requirements", metavar="FILE", help="the chat model's JSON answer to the brief")
    p.add_argument("--ai-model", help="name of the chat model, recorded in provenance (default host-chat)")
    p.set_defaults(fn=cmd_brief)
    p = sub.add_parser("view", help="write the plan's edit view (the compact text the AI reads, with contact sheet and shot frames) as an artifact (ADR-143)")
    p.add_argument("project"); p.add_argument("--no-images", action="store_true", help="the text only: do not run ffmpeg-skill look")
    p.add_argument("--max-bytes", type=int, help="size limit of the text (default: the plan's edit_view.max_bytes, else 12288)")
    p.add_argument("--pause", type=float, help="seconds of silence one speaker's segments are merged across (default 1.0)")
    p.add_argument("--images", type=int, help="the most image files to make (default 12; 0 = none)")
    p.add_argument("-o", "--output", help="where to write the view (default <workspace>/edit_views/<view id>/<view id>.edit-view.json)")
    p.set_defaults(fn=cmd_view)
    p = sub.add_parser("validate", help="validate a Project IR (schema, semantics, capabilities)")
    p.add_argument("project"); p.add_argument("--no-paths", action="store_true", help="do not require asset paths to exist")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("render", help="execute a Project IR through ffmpeg-skill, then QA")
    p.add_argument("project"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--approve", help="comma separated decision ids, or 'all'")
    p.add_argument("--timeout", type=float, help="per-operation timeout in seconds")
    p.add_argument("--resume", metavar="JOB_ID|last", help="reuse completed operations of a previous job (outputs are reused only when their chained key and file still match)")
    p.add_argument("--skip-preflight", action="store_true", help="render even when the export preflight finds errors (the skip is recorded in the run, ADR-126)")
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("preflight", help="check an approved plan's deliverables before rendering: output dir, disk space, formats and platform limits, inputs, fonts / sidecars, tools; nothing is encoded (ADR-126)")
    p.add_argument("project"); p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("approve", help="approve CONFIRM decisions; approves the plan version when nothing is pending")
    p.add_argument("project"); p.add_argument("--decision", required=True, help="comma separated decision ids, or 'all'"); p.add_argument("--reason", help="optional note"); p.add_argument("--by", help="actor (default: OS user)")
    p.set_defaults(fn=cmd_approve)
    p = sub.add_parser("reject", help="reject decisions with a reason; the plan must then be revised")
    p.add_argument("project"); p.add_argument("--decision", required=True, help="comma separated decision ids, or 'all'"); p.add_argument("--reason", required=True); p.add_argument("--by")
    p.set_defaults(fn=cmd_reject)
    p = sub.add_parser("review", help="self-review at the cuts of the render: look at each, let the brain judge, move the rejected cut points through a confirmed revision (at most 3 rounds, ADR-144)")
    p.add_argument("project"); p.add_argument("--rounds", type=int, help="at most 3 (default 3); fixed when the review starts")
    p.add_argument("--level-limit", type=float, dest="level_limit", help="dB of level difference either side of a cut qc-skill allows (default 6.0; fixed when the review starts)")
    p.add_argument("--ai-recommendations", metavar="FILE", help="the chat model's answer to the brief a WAITING_FOR_AI call returned (JSON, one cut_review recommendation per boundary)")
    p.add_argument("--ai-model"); p.add_argument("--by"); p.add_argument("--no-images", action="store_true", help="do not take the frames either side of each cut")
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("revise", help="produce the next plan version from rejections and feedback (previous version is preserved)")
    p.add_argument("project"); p.add_argument("--feedback", help="free-text feedback (only unambiguous phrases are interpreted; relative words such as もっと速く / 色を落ち着かせて and references such as さっきのに戻して / 2つ前の resolve against the plan versions, ADR-181 / ADR-182)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="structured feedback, e.g. audio.loudness.target_lufs=-16"); p.add_argument("--by")
    p.add_argument("--ai-recommendations", metavar="FILE", help="the chat model's answer to `plan --ai-brief` (JSON); validated like any provider's (ADR-050)")
    p.add_argument("--ai-model", help="name of the chat model that answered, recorded in provenance (default host-chat)")
    p.add_argument("--editor-timeline", metavar="FILE", help="the timeline an NLE gave back (.otio / FCP7 .xml / .edl): its changed cuts become CONFIRM decisions "
                                                             "of the next version (nle-bridge diff, ADR-098)")
    p.add_argument("--subject", help="which timeline of the plan the returned file is (default: the plan's only one)")
    p.add_argument("--scope", choices=["this_video", "channel", "all_videos"], help="what the feedback is about (default this_video); a wider scope is stored only by `preferences promote` (ADR-111)")
    p.add_argument("--scope-by", choices=["user", "ai"], help="who chose the scope (default user); an AI's wider scope is a candidate a person confirms at promotion")
    p.add_argument("--channel", help="name the project's channel / brand / series (once; needed for --scope channel)")
    p.set_defaults(fn=cmd_revise)
    p = sub.add_parser("preferences", help="the versioned preference stores (global, per channel): promote feedback, list, show, diff, roll back (ADR-111)")
    psub = p.add_subparsers(dest="pref_cmd", required=True)
    q = psub.add_parser("promote", help="store a feedback item's --set keys (scope channel → the channel's store, all_videos → global); a new store version")
    q.add_argument("project"); q.add_argument("--feedback", required=True, help="feedback id (revision.feedback[].id)"); q.add_argument("--by")
    q.add_argument("--confirm-scope", choices=["channel", "all_videos"], help="confirm the wider scope an AI proposed"); q.add_argument("--reason", default="")
    for name, hlp in (("list", "the store's versions"), ("show", "one version's rules (default current)")):
        q = psub.add_parser(name, help=hlp); q.add_argument("--channel", help="the channel's store (default: global)")
        if name == "show":
            q.add_argument("--version", type=int)
    q = psub.add_parser("diff", help="rules added / removed / changed between two versions"); q.add_argument("--channel")
    q.add_argument("--from", type=int, dest="from_v", required=True); q.add_argument("--to", type=int, dest="to_v", required=True)
    q = psub.add_parser("rollback", help="a new version whose rules are those of an earlier one (nothing is deleted)"); q.add_argument("--channel")
    q.add_argument("--to", type=int, dest="to_v", required=True); q.add_argument("--by"); q.add_argument("--reason", default="")
    p.set_defaults(fn=cmd_preferences)
    template_cli.register(sub)
    p = sub.add_parser("entities", help="the entity memory: people and proper nouns applied to transcription, subtitles, lower thirds and dubbing (ADR-128)")
    esub = p.add_subparsers(dest="ent_cmd", required=True)

    def _ent_common(q, fields=True):
        q.add_argument("--project", help="a project's store (an event, a series); default: the global store")
        if fields:
            q.add_argument("--title", help="role / title for a lower third"); q.add_argument("--note")
            q.add_argument("--pronunciation", action="append", metavar="LANG=READING", help="how to say it, in the language's own script (dubbing)")
            q.add_argument("--ipa", action="append", metavar="LANG=IPA"); q.add_argument("--accent", action="append", metavar="LANG=N", help="accent nucleus in morae (VOICEVOX)")
            q.add_argument("--speaker-id", help="diarization-skill's anonymous id (SPEAKER_00, ...)")
            q.add_argument("--voiceprint", help="a diarization-skill/voiceprint@1 file of this person's enrolled voice")
    q = esub.add_parser("list", help="the store's entities"); _ent_common(q, False); q.add_argument("--type", choices=["person", "organization", "product", "place", "term"])
    q = esub.add_parser("add", help="add an entity"); q.add_argument("canonical", help="the spelling to use"); _ent_common(q)
    q.add_argument("--type", required=True, choices=["person", "organization", "product", "place", "term"]); q.add_argument("--id", help="default: a slug of the spelling")
    q.add_argument("--alias", action="append", help="another spelling or a common mis-hearing (repeatable)")
    q = esub.add_parser("edit", help="change an entity (by id, spelling or alias)"); q.add_argument("ref"); _ent_common(q)
    q.add_argument("--canonical"); q.add_argument("--type", choices=["person", "organization", "product", "place", "term"])
    q.add_argument("--add-alias", action="append"); q.add_argument("--remove-alias", action="append")
    q.add_argument("--clear", action="append", choices=["aliases", "title", "pronunciation", "speaker", "note"], help="remove a field (repeatable)")
    q = esub.add_parser("remove", help="remove an entity (by id, spelling or alias)"); q.add_argument("ref"); _ent_common(q, False)
    q = esub.add_parser("import", help="merge a CSV (or an entity store JSON) into the store: by id, new ones added, existing ones replaced")
    q.add_argument("file"); _ent_common(q, False); q.add_argument("--replace", action="store_true", help="the store becomes exactly the file's entities")
    q = esub.add_parser("export", help="the store as CSV (default) or JSON"); _ent_common(q, False)
    q.add_argument("--format", choices=["csv", "json"], default="csv"); q.add_argument("-o", "--output")
    q = esub.add_parser("suggest", help="candidate entities from a plan's transcripts (nothing is added: confirm each with `add`)")
    q.add_argument("project_file", metavar="project"); _ent_common(q, False); q.add_argument("--min-count", type=int, default=2)
    p.set_defaults(fn=cmd_entities)
    from .agent import rename as rename_task   # ADR-129: smart rename (its own module; registered here)
    rename_task.add_parser(sub, rename_task.cmd_rename)
    p = sub.add_parser("corrections", help="corrections per minute of a project: feedback per delivered minute per plan version, vs. the previous and the channel's recent average (report only)")
    p.add_argument("project"); p.set_defaults(fn=cmd_corrections)
    p = sub.add_parser("diff", help="show the PlanDiff between two plan versions (default: previous → current)")
    p.add_argument("project"); p.add_argument("--from", type=int, dest="from"); p.add_argument("--to", type=int)
    p.set_defaults(fn=cmd_diff)
    p = sub.add_parser("check", help="probe + platform compliance of an output file")
    p.add_argument("output"); p.add_argument("--platform", default="custom"); p.add_argument("--qc", action="store_true", help="also run the qc-skill report (admitted only for the file's own sha256)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("events", help="temporal events recorded in a Project IR (canonical order)")
    p.add_argument("project"); p.set_defaults(fn=cmd_events)
    p = sub.add_parser("context", help="production contexts (situations) recorded in a Project IR: what is observed when")
    p.add_argument("project"); p.add_argument("--at", type=float, help="the situation at this second"); p.add_argument("--between", type=float, nargs=2, metavar=("START", "END"))
    p.add_argument("--timeline", help="asset:<id> or master"); p.set_defaults(fn=cmd_context)
    p = sub.add_parser("sessions", help="temporal sessions recorded in a Project IR")
    p.add_argument("project"); p.set_defaults(fn=cmd_sessions)
    p = sub.add_parser("explain", help="why was this decided? show reason, evidence, alternatives")
    p.add_argument("project", nargs="?"); p.add_argument("--decision", help="decision id or subject: type, rationale, risk / approval, basis (policy / preference / constraint / intent), evidence chain, plan steps"); p.add_argument("--step", help="production step id: show its evidence chain")
    p.add_argument("--artifact", help="artifact id: show artifact -> job -> operations -> step -> decisions -> evidence")
    p.add_argument("--observation", help="observation id (or the Skill's external id, e.g. a transcript id): observation -> skill -> tool -> engine/model -> asset -> events")
    p.add_argument("--context", help="context id: context -> tracks -> events -> observations, plus the inferences / decisions resting on it")
    p.add_argument("--pipeline", action="store_true", help="the whole chain of the project: request -> requirements -> observations -> events -> inferences -> decisions -> plan -> IR -> skill -> capability -> tool -> execution -> QA -> artifacts")
    p.set_defaults(fn=cmd_explain)
    p = sub.add_parser("artifacts", help="registered artifacts (of a project IR, or all)")
    p.add_argument("project", nargs="?"); p.add_argument("--job"); p.set_defaults(fn=cmd_artifacts)
    p = sub.add_parser("status", help="a render job's state, progress (step, percent, ETA, chunk) and error class (input / environment / engine / policy / transient)")
    p.add_argument("job", nargs="?", default="last", help="a job id, or last (default)"); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("artifact", help="one artifact manifest with an integrity check")
    p.add_argument("artifact_id"); p.set_defaults(fn=cmd_artifact)
    p = sub.add_parser("deliver", help="promote a QA-passed artifact of an approved plan to DELIVERED (recorded; no upload)")
    p.add_argument("artifact_id"); p.add_argument("--by"); p.add_argument("--reason"); p.add_argument("--channel", default="local"); p.set_defaults(fn=cmd_deliver)
    p = sub.add_parser("publish", help="upload a delivered, QC-passed artifact to the platform its approved plan names, with the dry run's --confirm token (once; never retried)")
    p.add_argument("artifact_id"); p.add_argument("--confirm", required=True, help="the confirm_token render printed for this artifact"); p.add_argument("--by"); p.set_defaults(fn=cmd_publish)
    p = sub.add_parser("archive", help="archive an artifact, or list a project's archive index")
    p.add_argument("project", nargs="?"); p.add_argument("--artifact", dest="artifact_id"); p.add_argument("--by"); p.add_argument("--reason"); p.set_defaults(fn=cmd_archive)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):   # statements carry Unicode (≥, →, Japanese); a cp1252 console must not turn a report into a crash
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, AttributeError):
                pass
    args = build_parser().parse_args(argv)
    try:
        svc = Service(workspace=args.workspace, ffmpeg_skill_dir=args.ffmpeg_skill_dir)
        return args.fn(args, svc)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
