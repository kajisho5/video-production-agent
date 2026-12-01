#!/usr/bin/env python3
"""Evals (separate from unit tests): each case describes an input scenario and the intent / decisions /
warnings / plan characteristics the agent must produce. Cases run against the FakeAdapter (deterministic)
unless "media" points at a real file. Usage: python3 evals/run.py [--case NAME]"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from fake_adapter import FakeAdapter  # noqa: E402
from fake_ai_provider import FakeAIProvider  # noqa: E402
from pinned_versions import pinned_version  # noqa: E402
from test_unit import FakeCaps  # noqa: E402
from video_agent.service import Service  # noqa: E402


def _engine_checks(d: dict, subjects: dict, eng) -> list:
    """PR #16: every decision typed and grounded with a recorded basis; policy provenance; explain chain; IR invariants."""
    if not eng:
        return []
    from video_agent.agent.decision_engine import DECISION_TYPES, EXECUTABLE_TYPES, check_decisions
    failures = []
    for x in d["decisions"]:
        if x.get("type") not in DECISION_TYPES or not x.get("basis") or not x.get("evidence"):
            failures.append(f"decision {x['subject']} lacks type / basis / evidence")
        if x.get("basis", {}).get("approval", {}).get("resolved") != x["approval"] or x["basis"].get("risk", {}).get("independent_of_confidence") is not True:
            failures.append(f"decision {x['subject']}: basis does not match approval / risk")
    failures += [f"IR invariant: {e}" for e in check_decisions(d)]
    cited = {did for s in d["plan"]["steps"] for did in s["decision_ids"]}
    if any(x["id"] in cited and x["type"] not in EXECUTABLE_TYPES for x in d["decisions"]):
        failures.append("a non-executable decision type is cited by a plan step")
    for subj, want in (eng.get("basis") or {}).items():
        got = subjects.get(subj)
        if got is None:
            failures.append(f"missing decision {subj}")
            continue
        b = got["basis"]
        checks = {"approval_provenance": b["approval"].get("provenance"), "approval_key": b["approval"].get("key"), "served": b["intent"].get("served"),
                  "evidence_classes": b.get("evidence_classes"), "settings": {s["key"]: s["provenance"] for s in b.get("settings") or []}}
        for k, v in want.items():
            if k == "note_contains":
                if not any(v in n for n in b["approval"].get("notes") or []):
                    failures.append(f"{subj}: approval note lacks {v!r}: {b['approval'].get('notes')}")
            elif k == "settings":
                for key, prov in v.items():
                    if checks["settings"].get(key) != prov:
                        failures.append(f"{subj}: setting {key} provenance {checks['settings'].get(key)!r} != {prov!r}")
            elif checks.get(k) != v:
                failures.append(f"{subj}.basis.{k} {checks.get(k)!r} != {v!r}")
    if eng.get("explain"):
        info = Service.explain_decision(d, eng["explain"])[0]
        kinds = {r["kind"] for r in info["evidence"]}
        for k in eng.get("explain_kinds") or ("inference", "event", "observation", "asset"):
            if k not in kinds:
                failures.append(f"explain --decision {eng['explain']} lacks {k} in {sorted(kinds)}")
        bkinds = {r["kind"] for r in info["basis"]}
        for k in ("approval", "intent", "risk"):
            if k not in bkinds:
                failures.append(f"explain --decision basis lacks {k}")
        if "executable" in eng and info["executable"] != eng["executable"]:
            failures.append(f"explain executable {info['executable']} != {eng['executable']}")
        if json.dumps(info).count("argv") or "ffmpeg -" in json.dumps(info):
            failures.append("explain output carries command material")
    return failures


def _takes_checks(d: dict, exp: dict) -> list:
    """ADR-053: the expected take per line (by input file name, in line order), every pick carrying the scores of every take of its
    line with the measurement each factor was read from, and the joins on supported beats of the recorded beat measurement."""
    failures = []
    name = {aid: Path(a["path"]).name for aid, a in d["assets"].items()}
    picks = sorted((x for x in d["decisions"] if x["subject"] == "takes.pick" and x["type"] == "TRANSFORM"), key=lambda x: x["params"]["line"])
    if "picks" in exp and [name[x["params"]["asset_id"]] for x in picks] != exp["picks"]:
        failures.append(f"picks {[name[x['params']['asset_id']] for x in picks]} != {exp['picks']}")
    if "lines" in exp and [sorted(name[t["asset_id"]] for t in x["params"]["takes"]) for x in picks] != [sorted(ln) for ln in exp["lines"]]:
        failures.append(f"lines {[[name[t['asset_id']] for t in x['params']['takes']] for x in picks]} != {exp['lines']}")
    if exp.get("every_pick_scored"):
        obs = {o["id"] for o in d["analysis"]["observations"]}
        for x in picks:
            for t in x["params"]["takes"]:
                if "score" not in t or not t.get("factors") or any(not f.get("evidence") or not set(f["evidence"]) <= obs for f in t["factors"]):
                    failures.append(f"take {name[t['asset_id']]} of line {x['params']['line']} lacks a score or a measured basis for a factor")
            if not set(x["evidence"]) & obs or not x["params"].get("unmeasured"):
                failures.append(f"pick of line {x['params']['line']} does not cite its measurements / name the unmeasured factors")
    for want_name, factors in (exp.get("take_factors") or {}).items():
        t = next((t for x in picks for t in x["params"]["takes"] if name[t["asset_id"]] == want_name), None)
        got = {f["factor"]: f["value"] for f in (t or {}).get("factors") or []}
        for k, v in factors.items():
            if got.get(k) != v:
                failures.append(f"take {want_name}: factor {k} {got.get(k)!r} != {v!r}")
    if "joins_on_beats" in exp:
        sn = next((x for x in d["decisions"] if x["subject"] == "takes.beat_snap" and x["type"] == "TRANSFORM"), None)
        if sn is None:
            failures.append("no beat snap decision")
        else:
            o = next((o for o in d["analysis"]["observations"] if o["kind"] == "beats" and o["asset_id"] == sn["params"]["music"]), None)
            beats = (o or {}).get("data", {}).get("supported_beats") or []
            snapped = [j for j in sn["params"]["joins"] if j["snapped"]]
            if len(snapped) != exp["joins_on_beats"] or any(not any(abs(j["to"] - b) <= 0.001 for b in beats) for j in snapped):
                failures.append(f"joins {sn['params']['joins']} are not {exp['joins_on_beats']} join(s) on measured beats")
            if o is None or o["id"] not in sn["evidence"]:
                failures.append("the beat snap does not cite the beat measurement")
    if "crossfade" in exp:
        # ADR-054: the join crossfades -- which joins got one (the rest keep a hard cut, with the reason), the picture's cut list left as the picks
        # decided it, and the A/V sync rebuilt from the IR by the validator's own check
        from video_agent.project.validator import check_take_crossfade
        want = exp["crossfade"]
        x = next((x for x in d["decisions"] if x["subject"] == "takes.crossfade"), None)
        rec = (d.get("audio") or {}).get("take_crossfade")
        if want.get("decision") is None:
            if x is not None or rec is not None:
                failures.append("a crossfade was decided / planned although none was expected")
        elif x is None:
            failures.append("no takes.crossfade decision")
        else:
            for k, v in (want.get("decision") or {}).items():
                if x.get(k) != v:
                    failures.append(f"takes.crossfade.{k} {x.get(k)!r} != {v!r}")
            if want.get("reason_contains") and want["reason_contains"] not in x["reason"]:
                failures.append(f"takes.crossfade reason lacks {want['reason_contains']!r}: {x['reason'][:300]}")
            joins = (rec or {}).get("joins") or x["params"].get("joins") or []
            if "joins" in want and [j["crossfaded"] for j in joins] != want["joins"]:
                failures.append(f"crossfaded joins {[j['crossfaded'] for j in joins]} != {want['joins']}")
            if want.get("hard_cut_why") and any(want["hard_cut_why"] not in (j.get("why") or "") for j in joins if not j["crossfaded"]):
                failures.append(f"a hard-cut join does not say {want['hard_cut_why']!r}: {[j.get('why') for j in joins]}")
            if "planned" in want and bool(rec) != want["planned"]:
                failures.append(f"crossfade record planned {bool(rec)} != {want['planned']}")
            if "concats" in want and [[len(c["inputs"]), c["crossfade"]] for c in (rec or {}).get("concats") or []] != want["concats"]:
                failures.append(f"audio joins {[[len(c['inputs']), c['crossfade']] for c in (rec or {}).get('concats') or []]} != {want['concats']}")
            if rec:
                picks = {p["params"]["asset_id"]: p["params"]["keep"] for p in d["decisions"] if p["subject"] == "takes.pick" and p["type"] == "TRANSFORM"}
                for op in (o for o in d["video"]["operations"] if o["type"] == "video.trim" and o["asset"] in picks):
                    if op["keep"] != [picks[op["asset"]]] or not op["accurate"]:
                        failures.append(f"the picture of {name[op['asset']]} is {op['keep']} (accurate {op['accurate']}), not its pick {picks[op['asset']]} cut frame-accurately")
                failures += [f"sync: {e}" for e in check_take_crossfade(d)]
    if "timeline_clips" in exp:
        tl = next(iter((d.get("delivery") or {}).get("timelines") or []), None)
        got = [[name[c["asset"]], c["in"], c["out"]] for c in (tl or {}).get("clips") or []]
        if got != exp["timeline_clips"]:
            failures.append(f"timeline clips {got} != {exp['timeline_clips']}")
    return failures


def _brief_case(case: dict, provider) -> dict:
    """ADR-061: a brief in the user's words → validated `--set` keys (rules without a provider, the fake AI's answer with one), the
    refused / overridden / unmapped parts with their reasons, the recorded reading decision and the decisions resting on the keys."""
    from pipeline_harness import clear_modes, fake_media, pipeline_service
    clear_modes()
    ptmp = tempfile.mkdtemp()
    svc = pipeline_service(ptmp)
    if provider is not None:
        svc.provider = provider
    exp = case["expect"]
    ir = svc.plan([fake_media(ptmp)], case.get("profile", "youtube"), user_requirements=case.get("requirements"), params={"language": "ja"}, brief=case["brief"])
    d = ir.doc
    rec = d["request"]["args"]["brief"]
    failures = []
    got = {"method": rec["method"], "accepted": {a["key"]: a["value"] for a in rec["accepted"]}, "refused": sorted(r["key"] for r in rec["refused"]),
           "overridden": sorted(o["key"] for o in rec["overridden"]), "unmapped_seconds": [u["seconds"] for u in rec["unmapped"] if "seconds" in u]}
    for k in ("method", "accepted", "refused", "overridden", "unmapped_seconds"):
        if k in exp and got[k] != exp[k]:
            failures.append(f"brief {k} {got[k]!r} != {exp[k]!r}")
    prov = {r["key"]: r["provenance"] for r in d["requirements"]}
    for key, want in (exp.get("requirement_provenance") or {}).items():
        if prov.get(key) != want:
            failures.append(f"requirement {key} provenance {prov.get(key)!r} != {want!r}")
    subjects = {x["subject"]: x for x in d["decisions"]}
    for subj, want in (exp.get("decisions") or {}).items():
        x = subjects.get(subj)
        if x is None:
            failures.append(f"missing decision {subj}")
            continue
        for k, v in want.items():
            if x.get(k) != v:
                failures.append(f"decision {subj}.{k} {x.get(k)!r} != {v!r}")
    failures += _engine_checks(d, subjects, {"basis": {}})   # every decision typed, grounded, basis = approval; IR invariants
    rep = svc.validate(ir)
    if not rep.ok:
        failures.append(f"IR invalid: {rep.errors}")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _blank_briefs_case(case: dict) -> dict:
    """ADR-150 (roadmap step 19): briefs of a production with no source media (Japanese and English) -> the motion slots each states, and the questions that
    come back for what it does not state or names wrongly (an unstated duration or style is asked, not invented; an unknown style is a question; a kit or a
    font needs a file). Rule-based reading, no media."""
    from video_agent.agent import motion_brief
    svc = Service(workspace=tempfile.mkdtemp())
    failures = []
    for row in case["blank_briefs"]:
        rec = svc.extract_brief(row["brief"], blank=True)
        got = {a["key"]: a["value"] for a in rec["accepted"]}
        asked = sorted({q["slot"] for q in rec["questions"]} | {q["slot"] for q in motion_brief.questions_for(got, True, True, "hyperframes")})
        if got != row["slots"]:
            failures.append(f"{row['brief']!r}: slots {got} != {row['slots']}")
        if asked != row["questions"]:
            failures.append(f"{row['brief']!r}: questions {asked} != {row['questions']}")
        if rec["refused"] and not {r["key"] for r in rec["refused"]} <= {q["slot"] for q in rec["questions"]}:
            failures.append(f"{row['brief']!r}: refused without a question {rec['refused']}")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def on_trimmed(keep: list, t: float) -> float:
    """A source time on the picture the trim's kept ranges make (the delivered timeline of a plan with no retime)."""
    acc = 0.0
    for a_, b_ in keep:
        if a_ <= t <= b_:
            return round(acc + t - a_, 3)
        acc += b_ - a_
    return round(acc, 3)


def _relative_case(case: dict) -> dict:
    """ADR-181 / ADR-182 (roadmap step 20): rounds of `revise --feedback` in relative words and references on the fake engine + fake Skills. Each round's
    plan version, explicit keys, concat transition duration and colour saturation in the IR, the reference it resolved and the render it names for reuse;
    an unresolvable word or reference comes back as questions with no new version; the last render reuses the named render's operations."""
    from pipeline_harness import clear_modes, fake_media, pipeline_service
    from video_agent.project import load_ir, save_ir
    clear_modes()
    rc = case["relative"]
    failures: list = []
    tmp = tempfile.mkdtemp()
    inputs = [fake_media(tmp, f"in{n}.mp4") for n in range(int(rc.get("inputs", 1)))]
    svc = pipeline_service(tmp)
    ir = svc.plan(inputs, case.get("profile", "youtube"), user_requirements=rc.get("requirements") or {}, params={"language": "ja"})
    path = str(Path(tmp) / "rel.project.json")
    save_ir(ir, path)
    first_job = None
    if rc.get("render_v1"):
        r = svc.render(load_ir(path), path, approve=["all"])
        if r["status"] != "COMPLETED":
            return {"case": case["name"], "ok": False, "failures": [f"v1 render {r['status']}"]}
        first_job = r["job"]["id"]

    def ir_values(doc: dict) -> dict:
        concat = next((o for o in doc["video"]["operations"] if o["type"] == "video.concat"), None)
        pc = next((o for o in (doc.get("color") or {}).get("operations") or [] if o["type"] == "color.primary_correction"), None)
        return {"transition_duration": ((concat or {}).get("transition") or {}).get("duration"), "saturation": (pc or {}).get("saturation"),
                "exposure": (pc or {}).get("exposure"), "speed": next((o.get("factor") for o in doc["video"]["operations"] if o["type"] == "video.speed"), None)}
    for n, rd in enumerate(rc["rounds"], 1):
        out = svc.revise(load_ir(path), path, feedback=rd["feedback"], user_requirements=rd.get("set"))
        doc = load_ir(path).doc
        tag = f"round {n} ({rd['feedback']})"
        if rd.get("questions"):
            if out.get("status") != "needs_answers" or out.get("created"):
                failures.append(f"{tag}: expected questions, got created={out.get('created')} status={out.get('status')}")
            elif not all(any(w in q["question"] for q in out["questions"]) for w in rd["questions"]):
                failures.append(f"{tag}: questions {[q['question'] for q in out['questions']]} lack {rd['questions']}")
            if doc["plan"]["version"] != rd.get("version", doc["plan"]["version"]):
                failures.append(f"{tag}: version moved to {doc['plan']['version']}")
            continue
        if not out.get("created"):
            failures.append(f"{tag}: no new version ({out.get('reason') or out.get('questions')})")
            continue
        if out["version"] != rd["version"]:
            failures.append(f"{tag}: version {out['version']} != {rd['version']}")
        req = doc["request"]["args"]["requirements"]
        if "requirements" in rd and req != rd["requirements"]:
            failures.append(f"{tag}: requirements {req} != {rd['requirements']}")
        got = ir_values(doc)
        for k, v in (rd.get("ir") or {}).items():
            if got.get(k) != v:
                failures.append(f"{tag}: IR {k} {got.get(k)!r} != {v!r}")
        rel = out.get("relative") or {}
        if "changes" in rd and [[c["key"], c["from"], c["to"]] for c in rel.get("changes") or []] != rd["changes"]:
            failures.append(f"{tag}: changes {[[c['key'], c['from'], c['to']] for c in rel.get('changes') or []]} != {rd['changes']}")
        if "reference_version" in rd and (rel.get("reference") or {}).get("version") != rd["reference_version"]:
            failures.append(f"{tag}: reference {(rel.get('reference') or {})} is not v{rd['reference_version']}")
        if "render_reuse_version" in rd:
            rr = out.get("render_reuse") or {}
            if rr.get("plan_version") != rd["render_reuse_version"] or (first_job and rr.get("job_id") != first_job):
                failures.append(f"{tag}: render reuse {rr} is not v{rd['render_reuse_version']}'s job {first_job}")
        fb_ids = doc["revision"]["history"][-1].get("feedback_ids") or []
        fb = next((f for f in doc["revision"]["feedback"] if f["id"] in fb_ids), {})
        if not fb.get("relative"):
            failures.append(f"{tag}: the feedback item does not record how it was resolved")
        errs = svc.validate(load_ir(path)).errors
        if errs:
            failures.append(f"{tag}: IR invalid: {errs[:2]}")
    want = rc.get("render_last")
    if want:
        r = svc.render(load_ir(path), path, approve=["all"])
        ex = r.get("execution") or {}
        if r["status"] != want.get("status", "COMPLETED"):
            failures.append(f"last render {r['status']}")
        if want.get("resumed_from_v1") and ((r.get("resume") or {}).get("resumed_from") != first_job):
            failures.append(f"last render resumed from {(r.get('resume') or {}).get('resumed_from')}, not v1's job {first_job}")
        if "reused_ops" in want and len(ex.get("skipped") or []) != want["reused_ops"]:
            failures.append(f"last render reused {len(ex.get('skipped') or [])} operation(s), not {want['reused_ops']}")
        if "ran_ops" in want and len(ex.get("results") or []) != want["ran_ops"]:
            failures.append(f"last render ran {len(ex.get('results') or [])} operation(s), not {want['ran_ops']}")
    clear_modes()
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _youtube_pass_case(case: dict) -> dict:
    """ADR-171 (roadmap step 27): the YouTube editing pass on a 5-minute talking-head fixture (a fake file carrying its speech as segments and timed words, a motion
    graphic so the end-screen area has something to guard, a Remotion project installed by the user, a fake remotion-ffmpeg-skill): which of the five parts the plan
    carries (planned / not planned with its reason), whether any sound-effect tool is in the plan, and the emphasised words' times on the delivered timeline."""
    import os
    from pipeline_harness import clear_modes, fake_media, pipeline_service
    from test_remotion import MODES, RfCaps, project, rf_adapter, rf_capabilities
    from video_agent.tools.remotion.adapter import PINNED_CONTRACT_PATH
    yp = case["youtube_pass"]
    clear_modes()
    from test_face_redaction import MODES as DET_MODES
    saved = {k: os.environ.get(k) for k in tuple(MODES) + tuple(DET_MODES)}
    for k in tuple(MODES) + tuple(DET_MODES):
        os.environ.pop(k, None)
    os.environ["FAKE_RF_PIN"] = str(PINNED_CONTRACT_PATH)
    tmp = os.path.realpath(tempfile.mkdtemp())
    failures = []
    try:
        # 5 minutes: 3 s of silence, then a sentence every 10 s (24 words each 0.4 s), a number in every third and a name in every fourth
        segs, words = [], []
        for i in range(29):
            t0 = 3.0 + 10.0 * i
            toks = ("so today we talk about %s and the %s" % ("%d percent" % (10 + i) if i % 3 == 0 else "growth", "Tokyo office" if i % 4 == 0 else "team")).split()
            for k, w in enumerate(toks):
                words.append([round(t0 + 0.4 * k, 3), round(t0 + 0.4 * k + 0.35, 3), (" " if k else "") + w])
            segs.append([t0, round(words[-1][1], 3), " ".join(toks)])
        silences = [[0.0, 3.0], [296.0, None]]
        if yp.get("pauses"):   # ADR-179: a measured pause after every n-th sentence (about 5 s of silence between two sentences): the cut points the zoom alternates on
            n = int(yp["pauses"])
            silences = [[0.0, 3.0]] + [[round(segs[i][1] + 0.3, 3), round(segs[i + 1][0] - 0.3, 3)] for i in range(len(segs) - 1) if i % n == n - 1] + [[296.0, None]]
        extra_caps: dict = {}
        if yp.get("faces"):   # ADR-179: detection-skill's face boxes through the fake `detection` process: a face on screen the whole talk
            from test_face_redaction import det_adapter, det_capabilities
            extra_caps = det_capabilities(lambda: det_adapter(tmp))
        if yp.get("sfx_library"):   # ADR-177: the user's own effects library, a fake sound-design-skill (sfx-cues), audio-production with MIX_AT
            from pipeline_harness import AUDIO_PRODUCTION_CAPS
            from test_bgm import sd_adapter, sd_capabilities
            from test_sfx import effects_library
            caps = RfCaps({**rf_capabilities(tmp), **sd_capabilities(lambda: sd_adapter(tmp)), **extra_caps}, extra=AUDIO_PRODUCTION_CAPS + ["audio-production:MIX_AT"])
            svc = pipeline_service(tmp, caps=caps)
            svc._adapter.register(sd_adapter(tmp))
        else:
            svc = pipeline_service(tmp, caps=RfCaps({**rf_capabilities(tmp), **extra_caps}))
        svc._adapter.register(rf_adapter(tmp))
        if yp.get("faces"):
            svc._adapter.register(det_adapter(tmp))
        svc.adapter([])
        media = fake_media(tmp, duration=300.0, segments=segs, words=words, silences=silences,
                           **({"faces": [{"start": 0.0, "end": 300.0, "box": [500.0, 200.0, 200.0, 240.0]}]} if yp.get("faces") else {}))
        reqs = dict(case.get("requirements") or {})
        if yp.get("sfx_library"):
            reqs["edit.youtube_pass.sfx_library"] = effects_library(tmp, name="lib")
        if yp.get("remotion_project"):
            reqs["remotion.project"] = project(tmp)
        ir = svc.plan([media], "youtube", request_text=case.get("request", ""), user_requirements=reqs, params={"language": "en"})
        d = ir.doc
        errs = svc.validate(ir).errors
        if errs:
            failures.append(f"IR invalid: {errs}")
        dec = next((x for x in d["decisions"] if x["subject"] == "edit.youtube_pass"), None)
        parts = {p["part"]: p["status"] for p in (dec or {}).get("params", {}).get("parts") or []}
        if parts != yp["parts"]:
            failures.append(f"parts {parts} != {yp['parts']}")
        tools = [s["tool"] for s in d["plan"]["steps"] if s["tool"]]
        for fragment in yp.get("no_tools_containing") or []:
            if any(fragment in t for t in tools):
                failures.append(f"a tool containing {fragment!r} is in the plan: {tools}")
        for fragment in yp.get("tools_containing") or []:
            if not any(fragment in t for t in tools):
                failures.append(f"no tool containing {fragment!r} in the plan: {tools}")
        op = next((o for o in d["video"]["operations"] if o["type"] == "video.measured_motion"), None)
        if yp.get("emphasis_words") is not None:
            trim = next(o for o in d["video"]["operations"] if o["type"] == "video.trim")
            shift = trim["keep"][0][0]
            got = (op or {}).get("words_data") or []
            if len(got) != len(words) or any(abs(g["start"] - on_trimmed(trim["keep"], w[0])) > 0.002 for g, w in zip(got, words)):
                failures.append(f"the planned words are not the transcript's on the trimmed timeline (shift {shift}): {len(got)} of {len(words)}")
            if (op or {}).get("comp") != "Emphasis" or (op or {}).get("emphasis_auto") != yp["emphasis_words"]:
                failures.append(f"measured_motion {(op or {}).get('comp')!r} / {(op or {}).get('emphasis_auto')!r} != Emphasis / {yp['emphasis_words']!r}")
        elif op is not None and op.get("comp") == "Emphasis":
            failures.append("an Emphasis step is planned although none was expected")
        if yp.get("sfx") is not None:   # ADR-177: the numbers the transcript holds (one in every third sentence) are where the effects go, on the trimmed timeline
            sx = next((o for o in d["video"]["operations"] if o["type"] == "video.sfx"), None)
            want = [w[0] for w in words if any(ch.isdigit() for ch in w[2])]
            trim_ = next(o for o in d["video"]["operations"] if o["type"] == "video.trim")
            got_t = sorted(t for c in (sx or {}).get("chunks") or [] for t in c["emphasis"])
            if sx is None or len(got_t) != len(want) or any(abs(g - on_trimmed(trim_["keep"], w)) > 0.002 for g, w in zip(got_t, want)):
                failures.append(f"the effects are not at the transcript's numbers on the trimmed timeline: {got_t} of {want}")
            if [len(c["cuts"]) + len(c["emphasis"]) for c in (sx or {}).get("chunks") or []] != yp["sfx"]["chunks"]:
                failures.append(f"chunks {[len(c['cuts']) + len(c['emphasis']) for c in (sx or {}).get('chunks') or []]} != {yp['sfx']['chunks']}")
            skills = [s_["skill"] for s_ in d["plan"]["steps"]]
            if [k for k in skills if k in ("sfx_cues", "audio_mix_at")] != ["sfx_cues", "audio_mix_at"] * len(yp["sfx"]["chunks"]):
                failures.append(f"the cue sheet / mix steps are not one pair per chunk: {skills}")
            if skills.count("audio_mux") != 1:
                failures.append("the mixed sound is not put under the picture with exactly one audio_mux")
            if not any(x["subject"] == "video.sfx" and x["type"] == "TRANSFORM" and x["approval"] == "CONFIRM" for x in d["decisions"]):
                failures.append("no CONFIRM video.sfx decision")
        if yp.get("punch_in") is not None:   # ADR-179 / ADR-180: the zoom ranges are the plan's own segments (every second one), on the measured face box
            pi = next((o for o in d["video"]["operations"] if o["type"] == "video.punch_in"), None)
            keep = next(o for o in d["video"]["operations"] if o["type"] == "video.trim")["keep"]
            starts = [0.0]
            for a_, b_ in keep:
                starts.append(round(starts[-1] + b_ - a_, 3))
            want_r = [[starts[i], starts[i + 1]] for i in range(1, len(starts) - 1, 2)]
            got_r = [[r["start"], r["end"]] for r in (pi or {}).get("ranges") or []]
            if len(keep) != yp["punch_in"]["segments"] or got_r != want_r or len(got_r) != yp["punch_in"]["ranges"]:
                failures.append(f"punch-in ranges {got_r} are not every second segment of the {len(keep)} {want_r} (expected {yp['punch_in']})")
            if any(r["subject"] != {"x": 500, "y": 200, "width": 200, "height": 240} for r in (pi or {}).get("ranges") or []):
                failures.append(f"a zoom is not on the measured face box: {(pi or {}).get('ranges')}")
            k_steps = [s_ for s_ in d["plan"]["steps"] if s_["skill"] == "video_punch_in"]
            if len(k_steps) != yp["punch_in"]["ranges"] or not any(x["subject"] == "video.punch_in" and x["type"] == "TRANSFORM" and x["approval"] == "CONFIRM" for x in d["decisions"]):
                failures.append(f"{len(k_steps)} punch-in step(s) / no CONFIRM video.punch_in decision")
        if yp.get("reason_contains"):
            part = next((p for p in (dec or {}).get("params", {}).get("parts") or [] if p["part"] == yp["reason_contains"]["part"]), {})
            for frag in yp["reason_contains"]["text"]:
                if frag not in part.get("reason", ""):
                    failures.append(f"{part.get('part')} reason lacks {frag!r}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _faces_case(case: dict) -> dict:
    """ADR-090: `edit.redact_faces` → detection-skill's face tracks (the analysis kind face_tracks, through the fake `detection` process) → a CONFIRM
    video.redact_faces whose regions are the measured rectangles over their spans, executed after approval by cut / redact / broll on the fake engine;
    or, without detection-skill, a BLOCKED plan whose handoff names it."""
    import os
    from test_face_redaction import MODES, det_service
    from pipeline_harness import clear_modes, fake_media
    from video_agent.project import load_ir, save_ir
    fc = case["faces"]
    clear_modes()
    for k in MODES:
        os.environ.pop(k, None)
    tmp = os.path.realpath(tempfile.mkdtemp())
    exp, failures = case["expect"], []
    try:
        svc = det_service(tmp, installed=fc.get("installed", True), skills=["video-editing"])
        media = fake_media(tmp, duration=16.0, faces=fc.get("faces") or [])
        ir = svc.plan([media], "generic", user_requirements=case.get("requirements") or {})
        d = ir.doc
        dec = next((x for x in d["decisions"] if x["subject"] == "video.redact_faces"), None)
        got = {"plan_status": d["plan"]["status"], "decision": [dec["type"], dec["approval"]] if dec else None,
               "regions": [[r["start"], r["end"], len(r["rects"])] for r in (dec or {}).get("params", {}).get("regions") or []],
               "handoffs": [[h["skill"], h["repositories"]] for h in svc.handoffs(ir)]}
        if exp.get("rendered_tools") is not None and dec is not None:
            p = str(Path(tmp) / "p.json")
            save_ir(ir, p)
            svc.approve(load_ir(p), p, [dec["id"]])
            out = svc.render(load_ir(p), p, approve=["all"])
            got["rendered_tools"] = sorted({r["tool"] for r in (out.get("execution") or {}).get("results") or [] if r["tool"] in ("ffmpeg-skill/cut", "ffmpeg-skill/redact", "ffmpeg-skill/broll")})
            got["status"] = out["status"]
        for k, v in exp.items():
            if got.get(k) != v:
                failures.append(f"{k} {got.get(k)!r} != {v!r}")
        errs = svc.validate(ir).errors
        if d["plan"]["status"] != "BLOCKED" and errs:
            failures.append(f"IR invalid: {errs}")
    finally:
        for k in MODES:
            os.environ.pop(k, None)
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _semantic_case(case: dict) -> dict:
    """ADR-142: `edit.semantic_delete` → the AI's cuts (a fake provider names word ranges, a kind and the words it means) → one `words.cut` decision per cut
    with its quote, the protected words measured by the agent and the approval policy applied; or a KEEP that says why a cut was refused. Nothing is decoded."""
    import os
    from pipeline_harness import clear_modes, fake_media, pipeline_service
    from test_semantic_delete import ROWS, SEGMENTS, _Cuts
    from video_agent.agent.semantic_delete import check_semantic_cuts
    sc = case["semantic"]
    clear_modes()
    tmp = os.path.realpath(tempfile.mkdtemp())
    exp, failures = case["expect"], []
    svc = pipeline_service(tmp)
    svc.provider = _Cuts(sc["cuts"])
    media = fake_media(tmp, "talk.mp4", duration=14.0, segments=SEGMENTS, words=[list(r) for r in ROWS], silences=[[0.0, 0.4], [13.6, None]])
    ir = svc.plan([media], case.get("profile", "youtube"), user_requirements=case.get("requirements") or {}, params={"language": "en"})
    d = ir.doc
    cuts = [x for x in d["decisions"] if x["subject"] == "words.cut" and x["type"] == "TRANSFORM"]
    keeps = [x for x in d["decisions"] if x["subject"] == "words.cut" and x["type"] == "KEEP"]
    got = [[c["params"]["semantic"]["kind"], c["approval"], c["status"], c["params"]["semantic"]["quote"]] for c in cuts]
    if "cuts" in exp and got != exp["cuts"]:
        failures.append(f"cuts {got} != {exp['cuts']}")
    for want in exp.get("keeps_contain") or []:
        if not any(want in k["reason"] for k in keeps):
            failures.append(f"no refusal says {want!r}: {[k['reason'][:160] for k in keeps]}")
    if "nothing_cut" in exp and bool(cuts) == exp["nothing_cut"]:
        failures.append(f"cuts made {len(cuts)} although nothing_cut is {exp['nothing_cut']}")
    for want in exp.get("evidence_has") or []:
        if not all(any(e.startswith(want) for e in c["evidence"]) for c in cuts):
            failures.append(f"a cut's evidence lacks {want}*")
    for want in exp.get("protected") or []:
        found = [p_ for x in cuts + keeps for p_ in (x["params"].get("semantic") or {}).get("protected") or x["params"].get("protected") or []]
        if not any(p_["kind"] == want[0] and p_["text"] == want[1] for p_ in found):
            failures.append(f"no protected span {want}: {found}")
    if exp.get("removed") is not None:
        trim = [r for s_ in d["plan"]["steps"] if s_["id"].startswith("step_trim_") for r in s_["params"].get("removed") or []]
        for r in exp["removed"]:
            if r not in trim:
                failures.append(f"{r} is not removed by the trim: {trim}")
    errs = svc.validate(ir).errors
    if d["plan"]["status"] != "BLOCKED" and errs:
        failures.append(f"IR invalid: {errs}")
    failures += [f"semantic check: {e}" for e in check_semantic_cuts(d)]
    if exp.get("plan_status") and d["plan"]["status"] != exp["plan_status"]:
        failures.append(f"plan status {d['plan']['status']} != {exp['plan_status']}")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _view_case(case: dict) -> dict:
    """ADR-143: the edit view of a 30-minute talk (hundreds of KB of transcript, a shot table, speech regions) is at most 12 KB with provenance, keeps the
    repeated sentences and the figures whole, plans its images, and a brain reading it names the same repeated sentences as one reading the full transcript."""
    from test_edit_view import REPEATS, analysis_of, repeat_cuts, rows_of
    from video_agent.agent import edit_view as ev
    vc = case["view"]
    an, segments = analysis_of(minutes=int(vc.get("minutes", 30)))
    exp, failures = case["expect"], []
    view = ev.build_view(an, vc.get("params") or {})
    raw = len(json.dumps(segments, ensure_ascii=False).encode("utf-8"))
    if view["bytes"] > exp["max_bytes"]:
        failures.append(f"the view is {view['bytes']} bytes, over {exp['max_bytes']}")
    if raw < exp.get("raw_at_least", 0):
        failures.append(f"the fixture's transcript is only {raw} bytes")
    first = 0
    full_rows = []
    for s in segments:
        k = len(s["words"])
        full_rows.append((first, first + k - 1, s["text"]))
        first += k
    shown = [(r[0], r[1], r[3]) for r in rows_of(view) if r[3] is not None]
    want, got = repeat_cuts(full_rows), repeat_cuts(shown)
    if want != got or len(want) != len(REPEATS):
        failures.append(f"cuts from the view {got} != cuts from the full transcript {want}")
    errs = ev.check_view(view, [o.id for o in an.observations])
    if errs:
        failures.append(f"view invalid: {errs}")
    if json.dumps(ev.build_view(an, vc.get("params") or {}), sort_keys=True) != json.dumps(view, sort_keys=True):
        failures.append("the view is not deterministic")
    kinds = sorted({o["kind"] for o in view["provenance"]["observations"]})
    if kinds != exp.get("provenance_kinds", kinds):
        failures.append(f"provenance kinds {kinds} != {exp['provenance_kinds']}")
    if len(view["assets"][0].get("images") or []) < exp.get("images_planned_at_least", 0):
        failures.append("fewer images planned than expected")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _review_case(case: dict) -> dict:
    """ADR-144: self-review at the cuts of a render. A fake brain judges each cut from the measured facts; the agent moves the points it can (a CONFIRM decision each, a person
    approves it here by `approve all`), renders again, and stops after at most three rounds with what stays rejected listed. Fake engine, fake Skills, nothing decoded."""
    from test_cut_review import Scenario, _Brain
    rv = case["review"]
    exp, failures = case["expect"], []
    sc = Scenario(rv["trim"], _Brain(**(rv.get("brain") or {})), shots=rv.get("shots", True))
    out = sc.review()
    for _ in range(8):
        if out["status"] != "WAITING_FOR_APPROVAL":
            break
        sc.approve_all()
        out = sc.review()
    ir = sc.ir()
    got = {"status": out["status"], "rounds": out["rounds"], "looks": out["looks"], "plan_version": ir.version,
           "nudges_to": [[d["params"]["nudge"]["to"] for d in sc.nudges(ir) if d["status"] != "REJECTED" and d["type"] == "TRANSFORM"]],
           "still_rejected": sorted({b["fault"] for b in out["still_rejected"]}), "trim_keep": sc.trim_keep(ir)}
    for k, v in exp.items():
        if k == "reason_contains":
            if v not in out["reason"]:
                failures.append(f"reason {out['reason']!r} lacks {v!r}")
        elif k == "nudges_to":
            if got[k][0] != v:
                failures.append(f"nudges_to {got[k][0]} != {v}")
        elif got.get(k) != v:
            failures.append(f"{k} {got.get(k)!r} != {v!r}")
    errs = sc.svc.validate(ir).errors
    if errs:
        failures.append(f"IR invalid: {errs}")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _offload_case(case: dict) -> dict:
    """ADR-066: a card folder → an offload plan that copies nothing and waits for a CONFIRM, then (approved) ingest-skill's copy to the
    named destinations through the fake `ingest` process, and the copy's inventory as new assets with OBSERVED observations; or, when
    the copy fails, its kind named and no asset admitted."""
    import os
    from test_offload import FAKE, MODES, make_card
    from video_agent.project import load_ir, save_ir
    from video_agent.tools import ToolRouter
    from video_agent.tools.ingest import IngestAdapter
    from video_agent.tools.skill_process import CliSkill
    for k in MODES:
        os.environ.pop(k, None)
    tmp = Path(tempfile.mkdtemp())
    off = case["offload"]
    card = make_card(tmp)
    dests = [tmp / f"SSD{i + 1}" for i in range(int(off.get("destinations", 2)))]
    for dd in dests:
        dd.mkdir()
    svc = Service(workspace=str(tmp / "ws"), adapter=ToolRouter([FakeAdapter(), IngestAdapter(CliSkill("ingest", [sys.executable, FAKE], None, {}))]), caps=FakeCaps(extra=["ingest"]))
    exp, failures = case["expect"], []
    ir = svc.plan_offload(str(card), {"ingest.dest": [str(x) for x in dests], **(off.get("requirements") or {})})
    path = str(tmp / "off.project.json")
    save_ir(ir, path)
    dec = next(x for x in ir.doc["decisions"] if x["subject"] == "ingest.offload")
    for k, v in ((exp.get("plan") or {}).get("decision") or {}).items():
        if dec.get(k) != v:
            failures.append(f"decision {k} {dec.get(k)!r} != {v!r}")
    step = ir.doc["plan"]["steps"][0]
    for k, v in ((exp.get("plan") or {}).get("step") or {}).items():
        if step.get(k) != v:
            failures.append(f"step {k} {step.get(k)!r} != {v!r}")
    if not svc.validate(ir).ok:
        failures.append(f"IR invalid: {svc.validate(ir).errors}")
    early = svc.render(load_ir(path), path)
    if early["status"] != "WAITING_FOR_APPROVAL" or any(any(dd.iterdir()) for dd in dests):
        failures.append(f"render before approval {early['status']} or something was copied")
    for k, v in (off.get("modes") or {}).items():
        os.environ[k] = v
    svc.approve(load_ir(path), path, [dec["id"]])
    out = svc.render(load_ir(path), path)
    for k in MODES:
        os.environ.pop(k, None)
    d = load_ir(path).doc
    want = exp.get("render") or {}
    got = {"status": out["status"], "assets": sum(1 for a in d["assets"].values() if a["status"] == "ingested"),
           "clip_observations": sum(1 for o in d["analysis"]["observations"] if o["kind"] == "ingest_clip" and o["provenance"] == "OBSERVED"),
           "spanned_clips": len({o["data"]["clip_id"] for o in d["analysis"]["observations"] if o["kind"] == "ingest_clip" and o["data"]["spanned"]}),
           "error_kind": ((d["execution"].get("offload") or {}).get("error") or {}).get("kind")}
    for k, v in want.items():
        if got.get(k) != v:
            failures.append(f"render {k} {got.get(k)!r} != {v!r}")
    return {"case": case["name"], "ok": not failures, "failures": failures}


def _speakers_case(case: dict) -> dict:
    """ADR-086: `speakers.diarize` → diarization-skill's turns as the analysis kind speaker_turns (OBSERVED observation + SpeakerEvents)
    through the fake `diarization` process; or, when DIARIZE cannot run (not installed / not ready), a BLOCKED plan with a handoff."""
    import os
    from test_diarization import MODES, dia_service
    from pipeline_harness import clear_modes, fake_media
    sp = case["speakers"]
    clear_modes()
    for k in MODES:
        os.environ.pop(k, None)
    for k, v in (sp.get("modes") or {}).items():
        os.environ[k] = v
    tmp = os.path.realpath(tempfile.mkdtemp())
    exp, failures = case["expect"], []
    try:
        svc = dia_service(tmp, installed=sp.get("installed", True))
        media = fake_media(tmp, duration=16.0, **({"turns": sp["turns"]} if sp.get("turns") else {}))
        try:
            ir = svc.plan([media], case.get("profile", "youtube"), user_requirements=case.get("requirements") or {})
        except ValueError as e:
            if exp.get("refused") and exp["refused"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"refused: {e}"]}
        if exp.get("refused"):
            failures.append("not refused")
        d = ir.doc
        obs = [o for o in d["analysis"]["observations"] if o["kind"] == "speaker_turns"]
        events = [e for e in d["timeline"]["events"] if e["type"] == "SPEAKER"]
        got = {"observations": len(obs), "speakers": obs[0]["data"]["speakers"] if obs else None, "events": [[e["range"]["start"], e["metadata"]["speaker_id"]] for e in events],
               "plan_status": d["plan"]["status"], "handoffs": [[h["skill"], h["repositories"]] for h in svc.handoffs(ir)],
               "blocked_codes": sorted({x["params"].get("code") for x in d["decisions"] if x["subject"] == "speakers.diarize" and x["type"] == "BLOCK" and x["params"].get("code")}),
               "provenance": sorted({o["provenance"] for o in obs} | {e["provenance"] for e in events})}
        for k, v in exp.items():
            if k != "refused" and got.get(k) != v:
                failures.append(f"{k} {got.get(k)!r} != {v!r}")
        errs = svc.validate(ir).errors
        if d["plan"]["status"] != "BLOCKED" and errs:
            failures.append(f"IR invalid: {errs}")
        if got["handoffs"] and not any("has no selected tool" in e for e in errs):   # a handoff step is what the validator refuses to run
            failures.append(f"handoff step not reported by the validator: {errs}")
    finally:
        for k in MODES:
            os.environ.pop(k, None)
    return {"case": case["name"], "ok": not failures, "failures": failures}


def run_case(case: dict) -> dict:
    tmp = tempfile.mkdtemp()
    fake = case.get("fake", {})
    src = Path(tmp) / "src" / "in.mp4"
    src.parent.mkdir(parents=True)
    if case.get("media_facts"):   # a self-describing fake file: what the fake engine measures on it (e.g. ADR-060 "crop" / "crop_confidence")
        src.write_bytes(json.dumps({"fake": True, "duration": 16.0, **case["media_facts"]}).encode())
    else:
        src.write_bytes(b"0" * 16)
    provider = FakeAIProvider(**case["ai"]) if case.get("ai") else None
    ma = case.get("media_analysis")
    failures = []
    exp = case["expect"]
    if ma:
        # external observation Skill (ADR-023) through the fake media-analysis process: contract discovery, lifting, provenance, failures
        import os
        from video_agent.tools import ToolRouter
        from video_agent.tools.media_analysis import ContractError, MediaAnalysisAdapter, MediaAnalysisSkill
        from video_agent.tools.base import ToolError
        os.environ.pop("FAKE_MA_MODE", None); os.environ.pop("FAKE_MA_CACHE", None)
        if ma.get("mode"):
            os.environ["FAKE_MA_MODE"] = ma["mode"]
        if ma.get("cache"):
            os.environ["FAKE_MA_CACHE"] = ma["cache"]
        skill = MediaAnalysisSkill([sys.executable, str(ROOT / "tests" / "fake_media_analysis.py")], None, {})
        try:
            ad = MediaAnalysisAdapter(skill, workspace=tmp)
        except ContractError as e:
            ad = None
            if exp.get("contract_refused") and (exp["contract_refused"] in str(e)):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"contract refused: {e}"]}
        if exp.get("contract_refused"):
            return {"case": case["name"], "ok": False, "failures": ["an incompatible contract was accepted"]}
        adapters = [ad] if ma.get("only") else [FakeAdapter(**fake), ad]
        caps = FakeCaps(case.get("missing_capabilities", ()), extra=[] if ma.get("no_capability") else ["media-analysis"])
        svc = Service(workspace=tmp, adapter=ToolRouter(adapters), caps=caps, provider=provider)
        if ma.get("prefer", True):
            for name, tool in (("media_probe", "media-analysis/probe"), ("silence_analysis", "media-analysis/silence"), ("loudness_analysis", "media-analysis/loudness")):
                svc.registry.get(name).tools = [tool]
        tools = svc.tools_for()
        for sk in exp.get("unavailable_skills", []):
            if sk in tools:
                failures.append(f"skill {sk} unexpectedly available")
        for sk, tool in (exp.get("selected_tools") or {}).items():
            if tools.get(sk) != tool:
                failures.append(f"skill {sk} tool {tools.get(sk)} != {tool}")
        if exp.get("analysis_error"):
            from video_agent.media import AnalysisError
            try:
                svc.analyze([str(src)], case.get("profile", "generic"), kinds=ma.get("kinds"))
                failures.append("analysis succeeded although the Skill result is invalid")
            except (AnalysisError, RuntimeError) as e:
                if exp["analysis_error"] not in str(e):
                    failures.append(f"analysis error {e!s:.120} does not mention {exp['analysis_error']}")
            os.environ.pop("FAKE_MA_MODE", None); os.environ.pop("FAKE_MA_CACHE", None)
            return {"case": case["name"], "ok": not failures, "failures": failures}
        _, _, an = svc.analyze([str(src)], case.get("profile", "generic"), kinds=ma.get("kinds"))
        obs = {o.kind: o for o in an.observations}
        for kind, want in (exp.get("observations") or {}).items():
            o = obs.get(kind)
            if o is None:
                failures.append(f"missing observation {kind}")
                continue
            got = {"skill": o.skill, "skill_version": o.skill_version, "tool": o.tool, "provenance": o.provenance, "source": o.source, "cache_status": (o.cache or {}).get("status"),
                   "external": bool(o.external_id and o.external_id != o.id), "fingerprint": o.fingerprint}
            for k, v in want.items():
                if got.get(k) != v:
                    failures.append(f"observation {kind}.{k} {got.get(k)!r} != {v!r}")
        if exp.get("shared_fingerprint") and len({o.fingerprint for o in an.observations}) != 1:
            failures.append("observations of one asset carry different fingerprints")
        ev = sorted({e.type for e in an.timeline.events})
        for t in exp.get("events", []):
            if t not in ev:
                failures.append(f"missing event {t} in {ev}")
        for e in an.timeline.events:
            if any(k in json.dumps(e.to_dict()) for k in ("argv", "command", "ffmpeg ")):
                failures.append(f"event {e.type} carries command-like content")
        if "measure_calls" in exp and an.analyses[0]["budget"]["calls"] != exp["measure_calls"]:
            failures.append(f"measure calls {an.analyses[0]['budget']['calls']} != {exp['measure_calls']}")
        if exp.get("agent_cache_untouched") and (an.analyses[0]["cache"]["hits"] + an.analyses[0]["cache"]["misses"]):
            failures.append("the agent's own cache was consulted for Skill-owned measurements")
        os.environ.pop("FAKE_MA_MODE", None); os.environ.pop("FAKE_MA_CACHE", None)
        if not exp.get("intent") and not exp.get("production_plan") and not exp.get("decisions"):
            return {"case": case["name"], "ok": not failures, "failures": failures}
    if case.get("offload") is not None:   # ADR-066: a card offload is its own plan (no media file input)
        return _offload_case(case)
    if case.get("semantic") is not None:   # ADR-142: semantic deletion through a fake AI provider
        return _semantic_case(case)
    if case.get("view") is not None:   # ADR-143: the edit view of a long talk
        return _view_case(case)
    if case.get("review") is not None:   # ADR-144: self-review at the cuts of a render
        return _review_case(case)
    if case.get("youtube_pass") is not None:   # ADR-171: the YouTube editing pass on a 5-minute talking head
        return _youtube_pass_case(case)
    if case.get("faces") is not None:   # ADR-090: face tracks through the fake detection-skill, blurred after approval
        return _faces_case(case)
    if case.get("speakers") is not None:   # ADR-086: speaker turns through the fake diarization-skill
        return _speakers_case(case)
    if case.get("relative") is not None:   # ADR-181 / ADR-182: relative revisions and references (roadmap step 20)
        return _relative_case(case)
    if case.get("blank_briefs") is not None:   # ADR-150: motion slots of a production with no source media
        return _blank_briefs_case(case)
    if case.get("brief") is not None:
        return _brief_case(case, provider)
    pipe = case.get("pipeline")
    if pipe is not None:
        # ADR-031 / ADR-032: the integrated pipeline on the fake engine + fake Skills (tests/pipeline_harness.py): requirements → decisions → plan →
        # IR finishing sections → compiler → the fake Skills → QA with the QC gate → artifact stages; refusals and BLOCKs; determinism; explain chain
        import os
        import re
        from pipeline_harness import PipelineCaps, clear_modes, fake_media, pipeline_service
        from video_agent.project import load_ir, save_ir
        clear_modes()
        ptmp = tempfile.mkdtemp()
        # per-file facts of a take (ADR-053): its transcript segments, silences, true peak, and a music bed's beat grid
        take_facts = ("segments", "silences", "true_peak", "lufs", "beat_interval", "beat_phase", "beat_confidence", "beat_usable")
        inputs = [fake_media(ptmp, spec.get("name", f"in{n}.mp4"), duration=spec.get("duration", 16.0), video=spec.get("video", True), channels=spec.get("channels", 2), hdr=spec.get("hdr", False),
                             **{k: spec[k] for k in take_facts if k in spec})
                  for n, spec in enumerate(pipe.get("inputs") or [{}])]
        for k, v in (pipe.get("modes") or {}).items():
            os.environ[k] = v
        caps = PipelineCaps(missing=pipe.get("missing_capabilities") or (), unknown=pipe.get("unknown_capabilities") or (), extra=pipe.get("extra_capabilities") or ())
        svc = pipeline_service(ptmp, caps=caps, transcription=pipe.get("transcription", True), silences=fake.get("silences", [[0.0, 3.0], [13.7, None]]), lufs=fake.get("lufs", -11.0))
        try:
            ir = svc.plan(inputs, case.get("profile", "youtube"), user_requirements=case.get("requirements"), params={"language": "ja"})
        except (ValueError, RuntimeError) as e:
            clear_modes()
            if exp.get("plan_error") and exp["plan_error"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"plan refused: {e!s:.200}"]}
        if exp.get("plan_error"):
            clear_modes()
            return {"case": case["name"], "ok": False, "failures": ["an invalid request was planned"]}
        d = ir.doc
        skills = [s_["skill"] for s_ in d["plan"]["steps"]]
        if "steps" in exp and skills != exp["steps"]:
            failures.append(f"plan steps {skills} != {exp['steps']}")
        if "packages" in exp and sorted({(s_.get("tool") or "").split("/")[0] for s_ in d["plan"]["steps"] if s_.get("tool")}) != sorted(exp["packages"]):
            failures.append(f"packages {sorted({(s_.get('tool') or '').split('/')[0] for s_ in d['plan']['steps'] if s_.get('tool')})} != {exp['packages']}")
        for sec in ("captions", "graphics", "color"):
            if f"{sec}_ops" in exp and [op["type"] for op in (d.get(sec) or {}).get("operations") or []] != exp[f"{sec}_ops"]:
                failures.append(f"{sec} operations {[op['type'] for op in (d.get(sec) or {}).get('operations') or []]} != {exp[f'{sec}_ops']}")
        if "cues" in exp:
            gen = next((op for op in (d.get("captions") or {}).get("operations") or [] if op["type"] == "captions.generate"), None)
            got = [[c["start"], c["end"]] for c in (gen or {}).get("cues") or []]
            if got != exp["cues"]:
                failures.append(f"cues {got} != {exp['cues']}")
        if "qc_enabled" in exp and bool((d["qa"].get("qc") or {}).get("enabled")) != exp["qc_enabled"]:
            failures.append(f"qc gate {bool((d['qa'].get('qc') or {}).get('enabled'))} != {exp['qc_enabled']}")
        if "blocked" in exp and bool(ir.blocked()) != exp["blocked"]:
            failures.append(f"blocked {bool(ir.blocked())} != {exp['blocked']} ({[b['subject'] for b in ir.blocked()]})")
        if exp.get("blocked_subjects") and sorted({b["subject"] for b in ir.blocked()}) != sorted(exp["blocked_subjects"]):
            failures.append(f"blocked subjects {sorted({b['subject'] for b in ir.blocked()})} != {exp['blocked_subjects']}")
        subjects = {x["subject"]: x for x in d["decisions"]}
        for subj, want in (exp.get("decisions") or {}).items():
            got = subjects.get(subj)
            if got is None:
                failures.append(f"missing decision {subj}")
                continue
            for k, v in want.items():
                if got.get(k) != v:
                    failures.append(f"decision {subj}.{k} {got.get(k)!r} != {v!r}")
        if "plan_status" in exp and d["plan"]["status"] != exp["plan_status"]:
            failures.append(f"plan status {d['plan']['status']} != {exp['plan_status']}")
        failures += _takes_checks(d, exp)
        rep = svc.validate(ir)
        if not rep.ok and not exp.get("blocked"):
            failures.append(f"IR invalid: {rep.errors}")
        failures += _engine_checks(d, subjects, case.get("engine"))
        if exp.get("deterministic"):
            ir2 = pipeline_service(ptmp, caps=caps, transcription=pipe.get("transcription", True), silences=fake.get("silences", [[0.0, 3.0], [13.7, None]]), lufs=fake.get("lufs", -11.0)) \
                .plan(inputs, case.get("profile", "youtube"), user_requirements=case.get("requirements"), params={"language": "ja"})

            def norm(doc):
                s_ = json.dumps({k: doc[k] for k in ("video", "audio", "captions", "graphics", "color", "delivery", "qa")})
                for i, aid in enumerate(doc["assets"]):
                    s_ = s_.replace(aid, f"A{i}")
                return json.dumps(json.loads(re.sub(r"(dec|obs|inf|evt)_[0-9a-f]{10}", r"\1", s_)), sort_keys=True)
            if norm(d) != norm(ir2.doc):
                failures.append("the same request planned different operations twice")
        if exp.get("render"):
            ir_path = str(Path(ptmp) / "pipe.json"); save_ir(ir, ir_path)
            rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
            want = exp["render"]
            if want.get("status") and rr.get("status") != want["status"]:
                failures.append(f"render status {rr.get('status')} != {want['status']}")
            if want.get("execution_status") and (rr.get("execution") or {}).get("status") != want["execution_status"]:
                failures.append(f"execution status {(rr.get('execution') or {}).get('status')} != {want['execution_status']}")
            if want.get("qa_status") and (rr.get("qa") or {}).get("status") != want["qa_status"]:
                failures.append(f"qa {(rr.get('qa') or {}).get('status')} != {want['qa_status']}")
            if want.get("tools") is not None and [r_["tool"] for r_ in (rr.get("execution") or {}).get("results") or []] != want["tools"]:
                failures.append(f"executed tools {[r_['tool'] for r_ in (rr.get('execution') or {}).get('results') or []]} != {want['tools']}")
            if want.get("artifacts") is not None and {a["type"]: a["stage"] for a in rr.get("artifacts") or []} != want["artifacts"]:
                failures.append(f"artifacts {({a['type']: a['stage'] for a in rr.get('artifacts') or []})} != {want['artifacts']}")
            if want.get("failed_tool") and not any(not r_["ok"] and r_["tool"] == want["failed_tool"] for r_ in (rr.get("execution") or {}).get("results") or []):
                failures.append(f"no failure on {want['failed_tool']}")
            if want.get("recovery_classes") is not None and [r_["class"] for r_ in (rr.get("execution") or {}).get("recovery") or []] != want["recovery_classes"]:
                failures.append(f"recovery {[r_['class'] for r_ in (rr.get('execution') or {}).get('recovery') or []]} != {want['recovery_classes']}")
            if (rr.get("execution") or {}).get("status") == "COMPLETED":
                prov = json.loads((Path(svc.workspace) / "jobs" / rr["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
                for e in prov["operations"]:
                    blob = json.dumps(e["args"]).lower()
                    if any(k in blob for k in ('"argv"', '"command"', '"filter"', '"executable"', '"shell"', "ffmpeg -")):
                        failures.append("provenance args carry command material")
                    if not e.get("decision"):
                        failures.append(f"provenance of {e['skill']} lacks its decision")
                info = Service.explain_pipeline(d, provenance=prov, artifacts=rr.get("artifacts") or [])
                missing_levels = [lv for lv in info["levels"] if info["counts"][lv] == 0]
                if missing_levels:
                    failures.append(f"explain --pipeline lacks levels {missing_levels}")
                if want.get("resume"):
                    rr2 = svc.render(load_ir(ir_path), ir_path, resume=rr["job"]["id"])
                    n_transform = len([o for o in (rr.get("execution") or {}).get("results") or [] if o["ok"] and o.get("output")])
                    if (rr2.get("execution") or {}).get("status") != "COMPLETED" or len(rr2["execution"]["skipped"]) != n_transform:
                        failures.append(f"resume reused {len((rr2.get('execution') or {}).get('skipped') or [])} of {n_transform} transforms")
        clear_modes()
        return {"case": case["name"], "ok": not failures, "failures": failures}
    ap = case.get("audio_production")
    if ap:
        # ADR-030: the audio production path (audio.production + audio.* requirements → decisions → plan → IR audio operations → compiler →
        # the fake audio-production process); requirement refusals, decision BLOCKs (conflict / no audio / impossible layout / resample /
        # preset), capability BLOCK (missing / UNKNOWN), contract drift BLOCK, execution failures never a success, provenance chain
        import os
        from video_agent.capabilities.resolver import Capability
        from video_agent.tools import ToolRouter
        from video_agent.tools.audio_production import AudioProductionAdapter, AudioProductionSkill, ContractError
        from video_agent.project import load_ir, save_ir
        os.environ.pop("FAKE_AP_MODE", None)
        inputs = []
        for n, spec in enumerate(ap.get("inputs") or [{"channels": 2}]):
            f = src.parent / (f"in{n}." + ("mp4" if spec.get("video") else "wav"))
            f.write_bytes(json.dumps({"fake": True, "duration": spec.get("duration", 16.0), "lufs": -11.0, "video": bool(spec.get("video", False)), "channels": spec.get("channels", 2),
                                      **{k: spec[k] for k in ("segments", "words", "sample_rate") if k in spec}}, ensure_ascii=False).encode("utf-8"))   # ADR-072: what the fake recogniser hears; ADR-073: the rate
            inputs.append(str(f))
        if ap.get("contract_mode"):
            os.environ["FAKE_AP_MODE"] = ap["contract_mode"]
        skill = AudioProductionSkill([sys.executable, str(ROOT / "tests" / "fake_audio_production.py")], None, {})
        try:
            ad = AudioProductionAdapter(skill, workspace=tmp, allowed_inputs=[str(src.parent)], ffmpeg_skill_dir=tmp)
        except ContractError as e:
            os.environ.pop("FAKE_AP_MODE", None)
            if exp.get("contract_refused") and exp["contract_refused"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"contract refused: {e!s:.200}"]}
        drift = ad.drift()
        os.environ.pop("FAKE_AP_MODE", None)
        extra = [] if ap.get("no_capability") else ["audio-production"] + [f"audio-production:{t}" for t in ("CUT", "NORMALIZE", "GAIN", "MONO", "STEREO", "DOWNMIX", "FADE_IN", "FADE_OUT", "CONCAT", "MIX", "NOISE_REDUCTION", "DYNAMICS", "VOICE_CLEANUP", "FILLER_REMOVE")]
        if drift:
            extra = []   # what the resolver does with a drifted contract: the capability is MISSING
        adapters = [ad]
        if ap.get("transcription"):   # ADR-072: filler removal needs the transcript's word timings (the fake recogniser reads the input's own words)
            from video_agent.tools.transcription import TranscriptionAdapter, TranscriptionSkill
            adapters.append(TranscriptionAdapter(TranscriptionSkill([sys.executable, str(ROOT / "tests" / "fake_transcription.py")], None, {}), workspace=str(Path(tmp) / "cache" / "transcription")))
            extra = extra + ["transcription"]
        caps = FakeCaps(case.get("missing_capabilities", ()), extra=extra)
        ve = ap.get("voice_enhance")
        for k in ("FAKE_VOICE_ENGINES", "FAKE_VOICE_RESAMPLE", "FAKE_VOICE_MODE"):
            os.environ.pop(k, None)
        if ve is not None:
            # ADR-073: the fake voice-enhance process, with the capabilities the resolver derives from its doctor (the Skill's own codes on a missing engine)
            from test_voice_enhance import voice_capabilities
            from video_agent.tools.skill_process import CliSkill
            from video_agent.tools.voice_enhance import VoiceEnhanceAdapter
            if ve.get("engines"):
                os.environ["FAKE_VOICE_ENGINES"] = ve["engines"]
            if ve.get("resample"):
                os.environ["FAKE_VOICE_RESAMPLE"] = "1"

            def _voice():
                return VoiceEnhanceAdapter(CliSkill("voice-enhance", [sys.executable, str(ROOT / "tests" / "fake_voice_enhance.py")], None, {}), workspace=tmp,
                                           allowed_inputs=[str(src.parent)], ffmpeg_skill_dir=tmp)
            adapters.append(_voice())
            voice_caps, fake_caps = voice_capabilities(_voice), caps

            class _VoiceCaps:
                def resolve(self, refresh=False):
                    c = dict(fake_caps.resolve()); c.update(voice_caps); return c
            caps = _VoiceCaps()
        if ap.get("unknown_capability"):
            base_caps = caps.resolve()
            class _Caps:
                def resolve(self, refresh=False):
                    c = dict(base_caps); c[ap["unknown_capability"]] = Capability(ap["unknown_capability"], "UNKNOWN", "doctor unknown", {}); return c
            caps = _Caps()
        fake_engine = FakeAdapter(**fake)
        svc = Service(workspace=tmp, adapter=ToolRouter([fake_engine] + adapters), caps=caps, provider=provider)
        try:
            ir = svc.plan(inputs, case.get("profile", "generic"), user_requirements=case.get("requirements"))
        except ValueError as e:
            if exp.get("plan_error") and exp["plan_error"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"plan refused: {e!s:.200}"]}
        if exp.get("plan_error"):
            return {"case": case["name"], "ok": False, "failures": ["an invalid request was planned"]}
        d = ir.doc
        types = [op["type"] for op in d["audio"]["operations"]]
        if "ir_ops" in exp and types != exp["ir_ops"]:
            failures.append(f"IR audio operations {types} != {exp['ir_ops']}")
        skills = [s["skill"] for s in d["plan"]["steps"]]
        if "steps" in exp and skills != exp["steps"]:
            failures.append(f"plan steps {skills} != {exp['steps']}")
        if "blocked" in exp and bool(ir.blocked()) != exp["blocked"]:
            failures.append(f"blocked {bool(ir.blocked())} != {exp['blocked']} ({[b['subject'] for b in ir.blocked()]})")
        if exp.get("blocked_subjects") and sorted({b["subject"] for b in ir.blocked()}) != sorted(exp["blocked_subjects"]):
            failures.append(f"blocked subjects {sorted({b['subject'] for b in ir.blocked()})} != {exp['blocked_subjects']}")
        if "plan_status" in exp and d["plan"]["status"] != exp["plan_status"]:
            failures.append(f"plan status {d['plan']['status']} != {exp['plan_status']}")
        rep = svc.validate(ir)
        if exp.get("validate_error"):
            if not any(exp["validate_error"] in e for e in rep.errors):
                failures.append(f"validator did not report {exp['validate_error']!r}: {rep.errors}")
        elif not rep.ok:
            failures.append(f"IR invalid: {rep.errors}")
        for s_ in d["plan"]["steps"]:
            if s_["skill"].startswith("audio_") and s_.get("tool") and s_["tool"] != "audio-production/run":
                failures.append(f"step {s_['id']} selected a non audio-production tool {s_['tool']}")
            if s_["skill"].startswith("audio_") and s_.get("tool") is None and not exp.get("blocked"):
                failures.append(f"step {s_['id']} has no tool")
        if exp.get("render"):
            if ap.get("run_mode"):
                os.environ["FAKE_AP_MODE"] = ap["run_mode"]
            ir_path = str(Path(tmp) / "ap.json"); save_ir(ir, ir_path)
            if exp["render"].get("pending") is not None:   # ADR-073: the CONFIRM decisions waiting before any approval
                pend = sorted({x["subject"] for x in ir.pending_confirmations()})
                if pend != sorted(exp["render"]["pending"]):
                    failures.append(f"pending confirmations {pend} != {sorted(exp['render']['pending'])}")
            rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
            os.environ.pop("FAKE_AP_MODE", None)
            want = exp["render"]
            if want.get("status") and rr.get("status") != want["status"]:
                failures.append(f"render status {rr.get('status')} != {want['status']}")
            if want.get("execution_status") and (rr.get("execution") or {}).get("status") != want["execution_status"]:
                failures.append(f"execution status {(rr.get('execution') or {}).get('status')} != {want['execution_status']}")
            results = (rr.get("execution") or {}).get("results") or []
            used = [(r.get("data") or {}).get("operation_type") for r in results if r["tool"] == "audio-production/run"]
            if want.get("operations") is not None and used != want["operations"]:
                failures.append(f"audio-production operations {used} != {want['operations']}")
            if want.get("recovery_classes") is not None and [r["class"] for r in (rr.get("execution") or {}).get("recovery") or []] != want["recovery_classes"]:
                failures.append(f"recovery {[r['class'] for r in (rr.get('execution') or {}).get('recovery') or []]} != {want['recovery_classes']}")
            if want.get("voice_operations") is not None:   # ADR-073: what voice-enhance ran, in order
                ran = [(r.get("data") or {}).get("op") for r in results if str(r["tool"]).startswith("voice-enhance/") and r.get("ok")]
                if ran != want["voice_operations"]:
                    failures.append(f"voice-enhance operations {ran} != {want['voice_operations']}")
            if want.get("qa_status") and (rr.get("qa") or {}).get("status") != want["qa_status"]:
                failures.append(f"qa {(rr.get('qa') or {}).get('status')} != {want['qa_status']}")
            if want.get("duration") is not None:
                item = next((i for i in (rr.get("qa") or {}).get("items") or [] if i["name"] == "duration"), None)
                if not item or abs(float(item["observed"]) - float(want["duration"])) > 0.01:
                    failures.append(f"delivered duration {item and item['observed']} != {want['duration']}")
            if any(o.tool.startswith("ffmpeg-skill/") and o.tool.split("/")[1] in ("cut", "loudness", "audio") and (o.args or {}).get("output") for o in fake_engine.calls):
                failures.append("the reference engine processed audio although the audio path was selected (fallback)")   # QA measurements (no output) are the engine's business
            if (rr.get("execution") or {}).get("status") == "COMPLETED":
                prov = json.loads((Path(tmp) / "jobs" / rr["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
                for e in prov["operations"]:
                    if e["tool"] == "audio-production/run":
                        blob = json.dumps(e["args"]).lower()
                        if any(k in blob for k in ('"argv"', '"command"', '"filter"', '"executable"', '"shell"', "ffmpeg -")):
                            failures.append("provenance args carry command material")
                        if not e.get("decision") or not (e.get("skill_result") or {}).get("artifact", {}).get("sha256"):
                            failures.append(f"provenance of {e['skill']} lacks the decision / the Skill's artifact hash")
                if want.get("skill_observations") is not None and [o["kind"] for o in prov.get("skill_observations") or []] != want["skill_observations"]:
                    failures.append(f"skill observations {[o['kind'] for o in prov.get('skill_observations') or []]}")
        for k in ("FAKE_VOICE_ENGINES", "FAKE_VOICE_RESAMPLE", "FAKE_VOICE_MODE"):
            os.environ.pop(k, None)
        return {"case": case["name"], "ok": not failures, "failures": failures}
    vo = case.get("video_editing_ops")
    if vo:
        # ADR-029: editing operations (concat / speed / resize / fit / fill / overlay) from explicit requirements through Decision → plan →
        # IR → compiler → the fake video-editing process; refusals (invalid parameter, path violation, conflicting or unsupported
        # request), capability gating, and output failures are never a success
        import os
        from video_agent.tools import ToolRouter
        from video_agent.tools.video_editing import VideoEditingAdapter, VideoEditingSkill
        from video_agent.project import load_ir, save_ir
        os.environ.pop("FAKE_VE_MODE", None)
        inputs = [str(src)]
        for n in range(1, int(vo.get("inputs", 1))):
            extra = src.parent / f"in{n}.mp4"; extra.write_bytes(b"0" * (16 + n)); inputs.append(str(extra))
        reqs = dict(case.get("requirements") or {})
        if vo.get("image"):
            img = Path(tmp) / ("outside" if vo["image"] == "outside" else "src") / "logo.png"
            img.parent.mkdir(parents=True, exist_ok=True); img.write_bytes(b"\x89PNG fake")
            reqs["edit.overlay"] = str(img) if vo["image"] != "traversal" else str(img.parent / ".." / "src" / "logo.png")
        if vo.get("still"):   # ADR-070: edit.image_insert's still -- a PNG, or a video renamed .png (refused at planning: not an image asset)
            still = src.parent / "card.png"
            still.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32 if vo["still"] == "png" else b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
            reqs["edit.image_insert"] = str(still)
        skill = VideoEditingSkill([sys.executable, str(ROOT / "tests" / "fake_video_editing.py")], None, {})
        ad = VideoEditingAdapter(skill, workspace=tmp, allowed_inputs=[str(src.parent)], ffmpeg_skill_dir=tmp)
        caps = FakeCaps(case.get("missing_capabilities", ()), extra=([] if vo.get("no_capability") else ["video-editing", "encoder:aac"])
                        + (["imagemagick-skill", "imagemagick-skill:RESIZE", "imagemagick-skill:PAD", "imagemagick-skill:STRIP"] if vo.get("imagemagick") == "installed" else []))
        fake_engine = FakeAdapter(**fake)
        adapters = [fake_engine, ad]
        if vo.get("imagemagick") == "installed":   # ADR-077: a fake imagemagick-skill checkout, launched like the real scripts
            import fake_imagemagick
            from video_agent.tools.imagemagick import ImageMagickAdapter, locate_imagemagick
            adapters.append(ImageMagickAdapter(locate_imagemagick(fake_imagemagick.make_checkout(str(Path(tmp) / "imagemagick-skill"))), workspace=tmp,
                                               allowed_inputs=[str(src.parent)]))
        svc = Service(workspace=tmp, adapter=ToolRouter(adapters), caps=caps, provider=provider)
        try:
            ir = svc.plan(inputs, case.get("profile", "generic"), user_requirements=reqs)
        except ValueError as e:
            if exp.get("plan_error") and exp["plan_error"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"plan refused: {e!s:.200}"]}
        if exp.get("plan_error"):
            return {"case": case["name"], "ok": False, "failures": ["an invalid request was planned"]}
        d = ir.doc
        types = [op["type"] for op in d["video"]["operations"] if op["type"] != "video.trim"]
        if "ir_ops" in exp and types != exp["ir_ops"]:
            failures.append(f"IR operations {types} != {exp['ir_ops']}")
        if "blocked" in exp and bool(ir.blocked()) != exp["blocked"]:
            failures.append(f"blocked {bool(ir.blocked())} != {exp['blocked']} ({[b['subject'] for b in ir.blocked()]})")
        if exp.get("blocked_subjects") and sorted({b["subject"] for b in ir.blocked()}) != sorted(exp["blocked_subjects"]):
            failures.append(f"blocked subjects {sorted({b['subject'] for b in ir.blocked()})} != {exp['blocked_subjects']}")
        if "plan_status" in exp and d["plan"]["status"] != exp["plan_status"]:
            failures.append(f"plan status {d['plan']['status']} != {exp['plan_status']}")
        rep = svc.validate(ir)
        if exp.get("validate_error"):
            if not any(exp["validate_error"] in e for e in rep.errors):
                failures.append(f"validator did not report {exp['validate_error']!r}: {rep.errors}")
        elif not rep.ok:
            failures.append(f"IR invalid: {rep.errors}")
        for s_ in d["plan"]["steps"]:
            if s_["skill"].startswith("video_") and s_.get("tool") and not s_["tool"].startswith("video-editing/"):
                failures.append(f"step {s_['id']} selected a non video-editing tool {s_['tool']}")
        if exp.get("steps") is not None:   # ADR-077: (skill, tool) of the steps, in plan order, for the skills named
            got = [[s_["skill"], s_.get("tool")] for s_ in d["plan"]["steps"] if s_["skill"] in {x[0] for x in exp["steps"]}]
            if got != exp["steps"]:
                failures.append(f"steps {got} != {exp['steps']}")
        if exp.get("handoffs") is not None:
            got = [[h["skill"], h["repositories"], [c for c in h["install"] if "imagemagick" in c]] for h in svc.handoffs(ir)]
            if got != exp["handoffs"]:
                failures.append(f"handoffs {got} != {exp['handoffs']}")
        if exp.get("render"):
            if vo.get("run_mode"):
                os.environ["FAKE_VE_MODE"] = vo["run_mode"]
            ir_path = str(Path(tmp) / "vo.json"); save_ir(ir, ir_path)
            rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
            os.environ.pop("FAKE_VE_MODE", None)
            want = exp["render"]
            if want.get("status") and rr.get("status") != want["status"]:
                failures.append(f"render status {rr.get('status')} != {want['status']}")
            if want.get("execution_status") and (rr.get("execution") or {}).get("status") != want["execution_status"]:
                failures.append(f"execution status {(rr.get('execution') or {}).get('status')} != {want['execution_status']}")
            results = (rr.get("execution") or {}).get("results") or []
            used = [r["tool"] for r in results if r["tool"].startswith("video-editing/")]
            if want.get("tools") is not None and used != want["tools"]:
                failures.append(f"video-editing tools {used} != {want['tools']}")
            prepared = [r["tool"] for r in results if r["tool"].startswith("imagemagick-skill/") and r.get("ok")]
            if want.get("image_tools") is not None and prepared != want["image_tools"]:
                failures.append(f"imagemagick-skill tools {prepared} != {want['image_tools']}")
            if want.get("overlay_image") is not None:   # the artifact id the overlay composited (the last preparation's output)
                prov_ops = json.loads((Path(tmp) / "jobs" / rr["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))["operations"] if rr.get("job") else []
                row = next((e for e in prov_ops if e["tool"] == "video-editing/overlay"), None)
                if not row or not any(str(i).endswith(want["overlay_image"]) for i in row["input"]):
                    failures.append(f"the overlay did not composite {want['overlay_image']}: {row and row['input']}")
            if want.get("recovery_classes") is not None and [r["class"] for r in (rr.get("execution") or {}).get("recovery") or []] != want["recovery_classes"]:
                failures.append(f"recovery {[r['class'] for r in (rr.get('execution') or {}).get('recovery') or []]} != {want['recovery_classes']}")
            if want.get("qa_status") and (rr.get("qa") or {}).get("status") != want["qa_status"]:
                failures.append(f"qa {(rr.get('qa') or {}).get('status')} != {want['qa_status']}")
            if want.get("duration") is not None:
                item = next((i for i in (rr.get("qa") or {}).get("items") or [] if i["name"] == "duration"), None)
                if not item or abs(float(item["observed"]) - float(want["duration"])) > 0.01:
                    failures.append(f"delivered duration {item and item['observed']} != {want['duration']}")
            if (rr.get("execution") or {}).get("status") == "COMPLETED":
                prov = json.loads((Path(tmp) / "jobs" / rr["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
                for e in prov["operations"]:
                    if e["tool"].startswith("video-editing/"):
                        blob = json.dumps(e["args"]).lower()
                        if any(k in blob for k in ('"argv"', '"command"', '"filter"', '"executable"', '"shell"', "ffmpeg -")):
                            failures.append(f"provenance args of {e['tool']} carry command material")
                        if not e.get("decision"):
                            failures.append(f"provenance of {e['tool']} cites no decision")
                if want.get("sources") is not None and sorted(len(a["source"]) for a in rr.get("artifacts") or []) != sorted(want["sources"]):
                    failures.append(f"artifact sources {[a['source'] for a in rr.get('artifacts') or []]}")
        return {"case": case["name"], "ok": not failures, "failures": failures}
    ve = case.get("video_editing")
    if ve:
        # PR #18 (ADR-028): video-editing-skill behind its CLI (fake process): selection by registry / capability, lowering, execution, provenance, failures
        import os
        from video_agent.tools import ToolRouter
        from video_agent.tools.video_editing import ContractError, VideoEditingAdapter, VideoEditingSkill
        from video_agent.project import load_ir, save_ir
        os.environ.pop("FAKE_VE_MODE", None)
        if ve.get("contract_mode"):
            os.environ["FAKE_VE_MODE"] = ve["contract_mode"]
        skill = VideoEditingSkill([sys.executable, str(ROOT / "tests" / "fake_video_editing.py")], None, {})
        try:
            ad = VideoEditingAdapter(skill, workspace=tmp, allowed_inputs=[str(src.parent)], ffmpeg_skill_dir=tmp)
        except ContractError as e:
            os.environ.pop("FAKE_VE_MODE", None)
            if exp.get("contract_refused") and exp["contract_refused"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"contract refused: {e}"]}
        if exp.get("contract_refused"):
            return {"case": case["name"], "ok": False, "failures": ["an incompatible contract was accepted"]}
        caps = FakeCaps(case.get("missing_capabilities", ()), extra=[] if ve.get("no_capability") else ["video-editing"])
        fake_engine = FakeAdapter(**fake)
        svc = Service(workspace=tmp, adapter=ToolRouter([fake_engine, ad]), caps=caps, provider=provider)
        if ve.get("prefer", True):
            # Both cuts are usable here, so the collision policy decides (docs/CAPABILITY_MODEL.md): the workspace default-provider
            # policy picks video-editing, as a deployment that prefers it would.
            (Path(tmp) / "providers.json").write_text(json.dumps({"silence_cleanup": "video-editing"}), encoding="utf-8")
        ir = svc.plan([str(src)], case.get("profile", "generic"), user_requirements=case.get("requirements"))
        d = ir.doc
        step = next((s for s in d["plan"]["steps"] if s["skill"] == "silence_cleanup"), None)
        if "selected_tool" in exp and (step or {}).get("tool") != exp["selected_tool"]:
            failures.append(f"silence_cleanup tool {(step or {}).get('tool')} != {exp['selected_tool']}")
        if "blocked" in exp and bool(ir.blocked()) != exp["blocked"]:
            failures.append(f"blocked {bool(ir.blocked())} != {exp['blocked']}")
        if not svc.validate(ir).ok:
            failures.append(f"IR invalid: {svc.validate(ir).errors}")
        if ve.get("run_mode"):
            os.environ["FAKE_VE_MODE"] = ve["run_mode"]
        if exp.get("render"):
            ir_path = str(Path(tmp) / "ve.json"); save_ir(ir, ir_path)
            rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
            want = exp["render"]
            if want.get("execution_status") and (rr.get("execution") or {}).get("status") != want["execution_status"]:
                failures.append(f"execution status {(rr.get('execution') or {}).get('status')} != {want['execution_status']}")
            results = (rr.get("execution") or {}).get("results") or []
            cut = next((r for r in results if r["tool"] == "video-editing/cut"), None)
            if want.get("cut_ok") is not None and bool(cut and cut["ok"]) != want["cut_ok"]:
                failures.append(f"video-editing/cut ok {bool(cut and cut['ok'])} != {want['cut_ok']}")
            if cut and cut["ok"]:
                if not cut["data"].get("artifact", {}).get("sha256") or cut["data"].get("observation", {}).get("provenance") != "OBSERVED" or not cut["data"].get("timeline"):
                    failures.append("artifact / observation / timeline not mapped from the Skill response")
                if sorted(cut["data"]["operation"]["parameters"]) != ["keep", "precision"]:
                    failures.append("lowering did not produce the contract's CUT parameters")
            if want.get("recovery_classes") is not None and [r["class"] for r in (rr.get("execution") or {}).get("recovery") or []] != want["recovery_classes"]:
                failures.append(f"recovery {[r['class'] for r in (rr.get('execution') or {}).get('recovery') or []]} != {want['recovery_classes']}")
            if any(o.tool == "ffmpeg-skill/cut" for o in fake_engine.calls):
                failures.append("the reference cut ran although video-editing was the selected tool (fallback)")
            if cut is not None and (rr.get("execution") or {}).get("status") == "COMPLETED":
                prov = json.loads((Path(tmp) / "jobs" / rr["job"]["id"] / "provenance.json").read_text(encoding="utf-8"))
                trim = next(e for e in prov["operations"] if e["skill"] == "silence_cleanup")
                if trim["skill_package"] != "video-editing" or not (trim.get("skill_result") or {}).get("artifact"):
                    failures.append("provenance lacks the Skill's package / result facts")
                blob = json.dumps(trim["args"])
                if any(k in blob for k in ("argv", "command", "filter", "ffmpeg -")):
                    failures.append("provenance args carry command material")
        os.environ.pop("FAKE_VE_MODE", None)
        return {"case": case["name"], "ok": not failures, "failures": failures}
    ts = case.get("transcription")
    if ts:
        # external recognition Skill (ADR-024) through the fake transcription process: contract, lifting, provenance, SpeechEvents, refusals
        import os
        from video_agent.tools import ToolRouter
        from video_agent.tools.transcription import ContractError, TranscriptionAdapter, TranscriptionSkill
        for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE"):
            os.environ.pop(k, None)
        if ts.get("mode"):
            os.environ["FAKE_TS_MODE"] = ts["mode"]
        if ts.get("cache"):
            os.environ["FAKE_TS_CACHE"] = ts["cache"]
        if ts.get("segments"):
            os.environ["FAKE_TS_SEGMENTS"] = json.dumps(ts["segments"])
        skill = TranscriptionSkill([sys.executable, str(ROOT / "tests" / "fake_transcription.py")], None, {})
        roots = [str(src.parent)] if ts.get("roots", True) else None
        try:
            ad = TranscriptionAdapter(skill, workspace=str(Path(tmp) / "cache" / "transcription"), allowed_inputs=roots, offline=bool(ts.get("offline")))
        except ContractError as e:
            os.environ.pop("FAKE_TS_MODE", None)
            if exp.get("contract_refused") and exp["contract_refused"] in str(e):
                return {"case": case["name"], "ok": True, "failures": []}
            return {"case": case["name"], "ok": False, "failures": [f"contract refused: {e}"]}
        if exp.get("contract_refused"):
            return {"case": case["name"], "ok": False, "failures": ["an incompatible contract was accepted"]}
        caps = FakeCaps(case.get("missing_capabilities", ()), extra=[] if ts.get("no_capability") else ["transcription"])
        svc = Service(workspace=tmp, adapter=ToolRouter([FakeAdapter(**fake), ad]), caps=caps, provider=provider)
        tools = svc.tools_for()
        for sk in exp.get("unavailable_skills", []):
            if sk in tools:
                failures.append(f"skill {sk} unexpectedly available")
        for sk, tool in (exp.get("selected_tools") or {}).items():
            if tools.get(sk) != tool:
                failures.append(f"skill {sk} tool {tools.get(sk)} != {tool}")
        if exp.get("path_refused"):
            outside = Path(tmp) / "outside" / "x.mp4"
            outside.parent.mkdir(exist_ok=True); outside.write_bytes(b"0" * 16)
            link = src.parent / "link.mp4"
            try:
                link.symlink_to(outside)
                targets = {"outside_allowed_roots": str(outside), "symlink_escape": str(link), "traversal": str(src.parent / ".." / "outside" / "x.mp4")}
            except OSError:
                targets = {"outside_allowed_roots": str(outside), "traversal": str(src.parent / ".." / "outside" / "x.mp4")}
            for reason, path in targets.items():
                r = ad.measure("transcription/transcribe", {"input": path, "asset_id": "a"})
                if r.ok or r.data["error"]["code"] != "INVALID_INPUT" or reason not in r.data["error"]["message"]:
                    failures.append(f"{reason}: not refused ({r.data.get('error')})")
            if not ad.measure("transcription/transcribe", {"input": str(src), "asset_id": "a"}).ok:
                failures.append("input inside the allowed root was refused")
            os.environ.pop("FAKE_TS_MODE", None)
            return {"case": case["name"], "ok": not failures, "failures": failures}
        kinds = ts.get("kinds") or ["transcript"]
        params = ts.get("params") or {}
        if exp.get("analysis_error") or exp.get("transcript_failed"):
            try:
                _, _, an = svc.analyze([str(src)], case.get("profile", "generic"), kinds=kinds, params=params)
            except (RuntimeError, Exception) as e:   # noqa: BLE001 — the eval records what happened
                if exp.get("analysis_error") and exp["analysis_error"] in str(e):
                    os.environ.pop("FAKE_TS_MODE", None)
                    return {"case": case["name"], "ok": True, "failures": []}
                os.environ.pop("FAKE_TS_MODE", None)
                return {"case": case["name"], "ok": False, "failures": [f"unexpected error {e!s:.160}"]}
            row = next((r for r in an.analyses[0]["rows"] if r["kind"] == "transcript"), None)
            tf = exp.get("transcript_failed") or {}
            if not row or row["status"] != "FAILED":
                failures.append(f"transcript row not FAILED: {row}")
            elif tf.get("kind") and row["error"]["kind"] != tf["kind"]:
                failures.append(f"failure kind {row['error']['kind']} != {tf['kind']}")
            elif tf.get("skill_error") and row["error"].get("skill_error") != tf["skill_error"]:
                failures.append(f"skill error {row['error'].get('skill_error')} != {tf['skill_error']}")
            elif tf.get("availability") and (row["error"].get("skill_details") or {}).get("availability") != tf["availability"]:
                failures.append(f"model availability {(row['error'].get('skill_details') or {}).get('availability')} != {tf['availability']}")
            if any(o.kind == "transcript" for o in an.observations) or an.timeline.query(type="SPEECH"):
                failures.append("a failed recognition still produced a transcript observation or SpeechEvents")
            os.environ.pop("FAKE_TS_MODE", None)
            return {"case": case["name"], "ok": not failures, "failures": failures}
        cx = exp.get("context")
        if cx:
            # PR #15: situations from events, generic inference, provenance; never a decision / step / command by themselves
            from video_agent.context import build_contexts, contexts_at
            ir = svc.plan([str(src)], case.get("profile", "generic"), kinds=kinds, params=params)
            d = ir.doc
            ctxs = d["analysis"]["contexts"]
            if "min_contexts" in cx and len(ctxs) < cx["min_contexts"]:
                failures.append(f"contexts {len(ctxs)} < {cx['min_contexts']}")
            for at, sig in (cx.get("at") or {}).items():
                got = [c for c in Service.contexts_of(d) if c.scope["start"] - 1e-6 <= float(at) < c.scope["end"] - 1e-6]
                if len(got) != 1 or got[0].signature != sig:
                    failures.append(f"situation at {at}: {[g.signature for g in got]} != {sig}")
            if any(c["provenance"] != "DERIVED" for c in ctxs):
                failures.append("a context is not DERIVED")
            infs = d["analysis"]["inferences"]
            kinds_count = {}
            for i in infs:
                kinds_count[i["kind"]] = kinds_count.get(i["kind"], 0) + 1
            for k, n in (cx.get("inferences") or {}).items():
                if kinds_count.get(k, 0) != n:
                    failures.append(f"inference {k}: {kinds_count.get(k, 0)} != {n}")
            ev_ids = {e["id"] for e in d["timeline"]["events"]}
            for i in infs:
                if i["kind"] in ("source_activity", "source_inactivity", "transition", "conflict"):
                    if not i["evidence"] or not set(i["evidence"]) <= ev_ids or i["provenance"] != "INFERRED" or i["data"].get("generator") != "context_inference@1.0":
                        failures.append(f"generic inference {i['id']} lacks event evidence / provenance / generator")
            generic_ids = {i["id"] for i in infs if i["kind"] in ("source_activity", "source_inactivity", "transition")}
            if any(set(x["evidence"]) & generic_ids for x in d["decisions"]):
                failures.append("a decision rests directly on a situation inference")
            blob = json.dumps({"plan": d["plan"], "video": d["video"], "audio": d["audio"], "delivery": d["delivery"]})
            if any(k in blob for k in ("ctx_", "SPEECH", "transition", "argv", "command")):
                failures.append("context / event material reached the plan or operations")
            if cx.get("conflict_untouched"):
                conf = [i for i in infs if i.kind == "conflict"] if False else [i for i in infs if i["kind"] == "conflict"]
                if not conf:
                    failures.append("expected a conflict")
                for c in conf:
                    for eid in c["evidence"]:
                        e = next(x for x in d["timeline"]["events"] if x["id"] == eid)
                        if e["provenance"] != "OBSERVED":
                            failures.append("a conflicting event was rewritten")
            if not svc.validate(ir).ok:
                failures.append(f"IR invalid: {svc.validate(ir).errors}")
            if cx.get("explain"):
                target = next((c for c in ctxs if c["scope"]["start"] == cx["explain"]), None)
                if not target:
                    failures.append("explain target context missing")
                else:
                    kinds_seen = {r["kind"] for r in Service.explain_context(d, target["id"])["chain"]}
                    for k in ("context", "track", "event", "observation"):
                        if k not in kinds_seen:
                            failures.append(f"explain --context lacks {k}")
            if cx.get("deterministic"):
                ir2 = svc.plan([str(src)], case.get("profile", "generic"), kinds=kinds, params=params)
                sig = lambda doc: [(c["scope"]["start"], c["scope"]["end"], sorted(t["event_type"] + "/" + t["subtype"] for t in c["tracks"])) for c in doc["analysis"]["contexts"]]  # noqa: E731
                if sig(d) != sig(ir2.doc):
                    failures.append("contexts differ between two plans of the same media")
            for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE", "FAKE_TS_SEGMENTS"):
                os.environ.pop(k, None)
            return {"case": case["name"], "ok": not failures, "failures": failures}
        sp_exp = exp.get("speech")
        if sp_exp:
            # PR #14: SpeechEvent → Inference → Decision → ProductionPlan → IR, reviewable and traceable; never AUTO for a removal
            from video_agent.agent.production_plan import executable_steps, explain_step
            from video_agent.project import load_ir, save_ir
            ir = svc.plan([str(src)], case.get("profile", "generic"), kinds=kinds, params=params, user_requirements=case.get("requirements"))
            d = ir.doc
            infs = d["analysis"]["inferences"]
            by_kind = {}
            for i in infs:
                by_kind.setdefault(i["kind"], []).append(i)
            for kind, n in (sp_exp.get("inferences") or {}).items():
                if len(by_kind.get(kind, [])) != n:
                    failures.append(f"inference {kind}: {len(by_kind.get(kind, []))} != {n}")
            if any(i["data"].get("speaker_id") is not None for i in infs) or any(i["provenance"] != "INFERRED" for i in infs if i["kind"].startswith(("speech_", "internal_silence_removable"))):
                failures.append("speech inference carries a speaker id or a non-INFERRED provenance")
            cands = [x for x in d["decisions"] if x["subject"].startswith("silence.internal.")]
            if "candidates" in sp_exp and len(cands) != sp_exp["candidates"]:
                failures.append(f"removal candidates {len(cands)} != {sp_exp['candidates']}")
            if any(x["approval"] == "AUTO" for x in cands):
                failures.append("a removal candidate is AUTO")
            for x in cands:
                if x["approval"] != sp_exp.get("candidate_approval", "CONFIRM"):
                    failures.append(f"candidate approval {x['approval']} != {sp_exp.get('candidate_approval', 'CONFIRM')}")
            if "plan_status" in sp_exp and d["plan"]["status"] != sp_exp["plan_status"]:
                failures.append(f"plan status {d['plan']['status']} != {sp_exp['plan_status']}")
            trim = next((s for s in d["plan"]["steps"] if s["skill"] == "silence_cleanup"), None)
            if "keep" in sp_exp and (trim or {}).get("params", {}).get("keep") != sp_exp["keep"]:
                failures.append(f"trim keep {(trim or {}).get('params', {}).get('keep')} != {sp_exp['keep']}")
            if trim and cands and trim["id"] in executable_steps(d):
                failures.append("the trim executes while a removal candidate is unconfirmed")
            if not svc.validate(ir).ok:
                failures.append(f"IR invalid: {svc.validate(ir).errors}")
            if trim and sp_exp.get("chain"):
                want = {("decision", "silence.internal."), ("inference", "candidate"), ("event", "SpeechEvent"), ("event", "AudioEvent"), ("observation", "transcript")}
                for k, frag in want:
                    if not any(kk == k and frag in det for kk, det in {(r["kind"], r.get("detail") or "") for r in explain_step(d, trim["id"])["chain"]}):
                        failures.append(f"explain chain lacks {k} {frag!r}")
            for x in d["decisions"]:
                if x["subject"] in sp_exp.get("confirm_subjects", []) and x["approval"] != "CONFIRM":
                    failures.append(f"{x['subject']} should be CONFIRM, is {x['approval']}")
            for subj, typ in (sp_exp.get("types") or {}).items():
                hit = [x for x in d["decisions"] if x["subject"] == subj or x["subject"].startswith(subj)]
                if not hit or any(x["type"] != typ for x in hit):
                    failures.append(f"{subj} type {[x.get('type') for x in hit]} != {typ}")
            failures += _engine_checks(d, {x["subject"]: x for x in d["decisions"]}, sp_exp.get("engine"))
            for c in cands:
                if "candidate_status" in sp_exp and c["status"] != sp_exp["candidate_status"]:
                    failures.append(f"candidate status {c['status']} != {sp_exp['candidate_status']}")
                if "candidate_approval_provenance" in sp_exp and c["basis"]["approval"]["provenance"] != sp_exp["candidate_approval_provenance"]:
                    failures.append(f"candidate approval provenance {c['basis']['approval']['provenance']} != {sp_exp['candidate_approval_provenance']}")
            if sp_exp.get("conflict_decision"):
                cd = next((x for x in d["decisions"] if x["subject"] == sp_exp["conflict_decision"]), None)
                if not cd or cd["approval"] != "CONFIRM" or cd["type"] != "KEEP" or "never overridden" not in cd["reason"]:
                    failures.append(f"constraint conflict decision {sp_exp['conflict_decision']} missing or not CONFIRM/KEEP with reason")
            if sp_exp.get("render_blocked"):
                ir_path = str(Path(tmp) / "blk.json"); save_ir(ir, ir_path)
                rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
                if rr["status"] != "BLOCKED" or rr.get("execution"):
                    failures.append(f"a BLOCK policy still rendered: {rr['status']}")
            blob = json.dumps({"plan": d["plan"], "video": d["video"]})
            if any(k in blob for k in ("SPEECH", "speaker", "transcription", "argv", "command")):
                failures.append("plan / operations carry event, speaker, transcript or command material")
            if sp_exp.get("approve_then") or sp_exp.get("reject_then"):
                ir_path = str(Path(tmp) / "sp.json"); save_ir(ir, ir_path)
                if sp_exp.get("approve_then"):
                    svc.approve(load_ir(ir_path), ir_path, ["all"])
                    st = load_ir(ir_path).doc["plan"]["status"]
                    if st != sp_exp["approve_then"]:
                        failures.append(f"after approve: {st} != {sp_exp['approve_then']}")
                if sp_exp.get("reject_then") and cands:
                    svc.reject(load_ir(ir_path), ir_path, [cands[0]["id"]], reason="eval")
                    r = load_ir(ir_path)
                    if r.doc["plan"]["status"] != "REJECTED" or svc.render(r, ir_path)["status"] != "BLOCKED":
                        failures.append("a rejected candidate still renders")
                    svc.revise(load_ir(ir_path), ir_path)
                    v2 = load_ir(ir_path)
                    if [x for x in v2.doc["decisions"] if x["subject"].startswith("silence.internal.") and x["status"] != "REJECTED"]:
                        failures.append("the rejected candidate was proposed again")
                    t2 = next((s for s in v2.doc["plan"]["steps"] if s["skill"] == "silence_cleanup"), None)
                    if sp_exp["reject_then"].get("keep") is not None and (t2 or {}).get("params", {}).get("keep") != sp_exp["reject_then"]["keep"]:
                        failures.append(f"after revise keep {(t2 or {}).get('params', {}).get('keep')} != {sp_exp['reject_then']['keep']}")
            for k in ("FAKE_TS_MODE", "FAKE_TS_CACHE", "FAKE_TS_SEGMENTS"):
                os.environ.pop(k, None)
            return {"case": case["name"], "ok": not failures, "failures": failures}
        _, _, an = svc.analyze([str(src)], case.get("profile", "generic"), kinds=kinds, params=params)
        t = next((o for o in an.observations if o.kind == "transcript"), None)
        if t is None:
            failures.append("no transcript observation")
        else:
            got = {"skill": t.skill, "skill_version": t.skill_version, "tool": t.tool, "provenance": t.provenance, "source": t.source, "cache_status": (t.cache or {}).get("status"),
                   "cache_owner": (t.cache or {}).get("owner"), "external": bool(t.external_id and t.external_id != t.id and t.external_id == t.data.get("id")),
                   "engine": t.parameters.get("engine"), "execution_mode": t.parameters.get("execution_mode"), "model": t.parameters.get("model"),
                   "language": t.data.get("language"), "segments": len(t.data.get("segments") or []), "schema": t.data.get("schema")}
            for k, v in (exp.get("transcript") or {}).items():
                if got.get(k) != v:
                    failures.append(f"transcript.{k} {got.get(k)!r} != {v!r}")
            if exp.get("shared_asset") and not (t.asset_id == an.assets[0].id and t.fingerprint == an.assets[0].hash and len(an.assets) == 1):
                failures.append("transcript does not share the asset identity (asset id / fingerprint)")
            if exp.get("speaker_null") and any(s.get("speaker_id") is not None for s in t.data.get("segments") or []):
                failures.append("a segment carries a speaker id")
            sp = an.timeline.query(type="SPEECH")
            if "speech_events" in exp and len(sp) != exp["speech_events"]:
                failures.append(f"speech events {len(sp)} != {exp['speech_events']}")
            for e in sp:
                if e.provenance != "OBSERVED" or e.evidence != [t.id] or e.metadata.get("speaker_id") is not None or e.event_type != "SpeechEvent":
                    failures.append(f"speech event {e.id} malformed: {e.provenance} {e.evidence} {e.metadata.get('speaker_id')} {e.event_type}")
                if any(k in json.dumps(e.to_dict()) for k in ("argv", "command", "ffmpeg ", "speaker_name", "camera")):
                    failures.append(f"speech event {e.id} carries command / identity content")
            if exp.get("agent_cache_untouched") and any(r.get("kind") == "transcript" and (r.get("produced_by") or r.get("cache_owner") != "transcription") for r in an.analyses[0]["rows"]):
                failures.append("the agent's own cache took part in recognition")
        if exp.get("no_speech_decisions"):
            ir = svc.plan([str(src)], case.get("profile", "generic"), kinds=kinds, params=params)
            d = ir.doc
            sp_ids = {e["id"] for e in d["timeline"]["events"] if e["type"] == "SPEECH"}
            blob = json.dumps({"plan": d["plan"], "video": d["video"], "audio": d["audio"], "delivery": d["delivery"]})
            if any(x in blob for x in ("SPEECH", "transcription", "speaker")) or any(i in blob for i in sp_ids):
                failures.append("SpeechEvents / transcript / speaker material reached the plan or its operations")
            reasoning = json.dumps({"decisions": d["decisions"], "inferences": d["analysis"]["inferences"]})
            if "speaker_name" in reasoning or "camera" in reasoning or any(i.get("data", {}).get("speaker_id") is not None for i in d["analysis"]["inferences"]):
                failures.append("speaker identity appeared in inferences / decisions")
            if not svc.validate(ir).ok:
                failures.append(f"IR with transcript is invalid: {svc.validate(ir).errors}")
        os.environ.pop("FAKE_TS_MODE", None); os.environ.pop("FAKE_TS_CACHE", None)
        return {"case": case["name"], "ok": not failures, "failures": failures}
    elif case.get("crop_through_video_editing"):
        # ADR-079: the crop runs through video-editing-skill's CROP, so a case that plans one adds the fake video-editing process
        from video_agent.tools import ToolRouter
        from video_agent.tools.video_editing import VideoEditingAdapter, VideoEditingSkill
        skill = VideoEditingSkill([sys.executable, str(ROOT / "tests" / "fake_video_editing.py")], None, {})
        ad = VideoEditingAdapter(skill, workspace=tmp, allowed_inputs=[str(src.parent)], ffmpeg_skill_dir=tmp)
        svc = Service(workspace=tmp, adapter=ToolRouter([FakeAdapter(**fake), ad]), caps=FakeCaps(case.get("missing_capabilities", ()), extra=["video-editing"]), provider=provider)
    else:
        svc = Service(workspace=tmp, adapter=FakeAdapter(**fake), caps=FakeCaps(case.get("missing_capabilities", ())), provider=provider)
    ir = svc.plan([str(src)], case.get("profile", "generic"), request_text=case.get("request", ""), user_requirements=case.get("requirements"), kinds=case.get("kinds"))
    d = ir.doc
    if "crop" in exp:
        # ADR-060: the measured rectangle a CONFIRM video.crop proposal carries (null: nothing proposed), citing the crop_rectangle observation
        want = exp["crop"]
        prop = next((x for x in d["decisions"] if x["subject"] == "video.crop" and x["type"] == "TRANSFORM"), None)
        got = {k: prop["params"][k] for k in ("x", "y", "width", "height")} if prop else None
        if got != want.get("rect"):
            failures.append(f"proposed crop {got} != {want.get('rect')}")
        obs = next((o for o in d["analysis"]["observations"] if o["kind"] == "crop_rectangle"), None)
        if obs is None or obs["provenance"] != "OBSERVED":
            failures.append("no OBSERVED crop_rectangle observation")
        if prop is not None and (prop["approval"] != "CONFIRM" or obs is None or obs["id"] not in prop["evidence"]):
            failures.append(f"the crop proposal is {prop['approval']} / does not cite the measurement")
        if want.get("reason_contains"):
            keep = next((x for x in d["decisions"] if x["subject"] == "video.crop" and x["type"] == "KEEP"), None)
            if keep is None or want["reason_contains"] not in keep["reason"]:
                failures.append(f"no KEEP video.crop saying {want['reason_contains']!r}: {keep and keep['reason']}")
    if "intent" in exp and d["intent"]["primary"] != exp["intent"]:
        failures.append(f"intent {d['intent']['primary']} != {exp['intent']}")
    subjects = {x["subject"]: x for x in d["decisions"]}
    for subj, want in (exp.get("decisions") or {}).items():
        got = subjects.get(subj)
        if got is None:
            failures.append(f"missing decision {subj}")
            continue
        for k, v in want.items():
            if k == "decision_startswith":
                if not got["decision"].startswith(v):
                    failures.append(f"{subj}.decision {got['decision']!r} !startswith {v!r}")
            elif got.get(k) != v:
                failures.append(f"{subj}.{k} {got.get(k)!r} != {v!r}")
    for subj in exp.get("no_decisions", []):
        if subj in subjects:
            failures.append(f"unexpected decision {subj}")
    failures += _engine_checks(d, subjects, exp.get("engine"))
    for key, prov in (exp.get("requirement_provenance") or {}).items():
        r = [x for x in d["requirements"] if x["key"] == key]
        top = sorted(r, key=lambda x: {"USER": 3, "PROFILE": 2, "DEFAULT": 1}.get(x["provenance"], 0))[-1] if r else None
        if not top or top["provenance"] != prov:
            failures.append(f"requirement {key} provenance {top and top['provenance']} != {prov}")
    plan = exp.get("plan") or {}
    if "video_ops" in plan and len(d["video"]["operations"]) != plan["video_ops"]:
        failures.append(f"video ops {len(d['video']['operations'])} != {plan['video_ops']}")
    if "audio_ops" in plan and len(d["audio"]["operations"]) != plan["audio_ops"]:
        failures.append(f"audio ops {len(d['audio']['operations'])} != {plan['audio_ops']}")
    if "blocked" in exp and bool(ir.blocked()) != exp["blocked"]:
        failures.append(f"blocked {bool(ir.blocked())} != {exp['blocked']}")
    pp = exp.get("production_plan") or {}
    steps = d["plan"]["steps"]
    if "steps" in pp and [st["skill"] for st in steps] != pp["steps"]:
        failures.append(f"plan steps {[st['skill'] for st in steps]} != {pp['steps']}")
    if "status" in pp and d["plan"]["status"] != pp["status"]:
        failures.append(f"plan status {d['plan']['status']} != {pp['status']}")
    for sk in pp.get("no_step_skills", []):
        if any(st["skill"] == sk for st in steps):
            failures.append(f"unexpected step {sk}")
    if pp.get("tools_from_registry") and any(st["tool"] not in svc.registry.get(st["skill"]).tools for st in steps):
        failures.append("a step tool is not a registry candidate")
    for bad in pp.get("must_not_contain", []):
        if bad in json.dumps(d["plan"]):
            failures.append(f"plan contains {bad!r}")
    if pp.get("validate") and not svc.validate(ir).ok:
        failures.append(f"validation errors {svc.validate(ir).errors}")
    if "render_status" in pp:
        from video_agent.project import save_ir, load_ir
        ir_path = str(Path(tmp) / "eval.json")
        save_ir(ir, ir_path)
        if pp.get("reject_first"):
            svc.reject(load_ir(ir_path), ir_path, [d["plan"]["steps"][0]["decision_id"]], reason="eval")
            if load_ir(ir_path).doc["plan"]["status"] != "REJECTED":
                failures.append("rejecting a step decision did not mark the plan REJECTED")
        rr = svc.render(load_ir(ir_path), ir_path, approve=pp.get("approve"))
        if rr["status"] != pp["render_status"]:
            failures.append(f"render status {rr['status']} != {pp['render_status']}")
        if pp["render_status"] in ("BLOCKED", "WAITING_FOR_APPROVAL") and rr.get("execution"):
            failures.append("execution happened although the plan is not approved")
    ar = exp.get("artifact") or {}
    if ar:
        import os
        from video_agent.project import save_ir, load_ir
        from video_agent.artifacts import ArtifactError, artifact_id, safe_filename
        ir_path = str(Path(tmp) / "art.json")
        save_ir(ir, ir_path)
        if ar.get("reject_first"):
            svc.reject(load_ir(ir_path), ir_path, [d["plan"]["steps"][0]["decision_id"]], reason="eval")
        rr = svc.render(load_ir(ir_path), ir_path, approve=["all"])
        arts = rr.get("artifacts") or []
        if ar.get("count") is not None and len(arts) != ar["count"]:
            failures.append(f"artifacts {len(arts)} != {ar['count']}")
        a = arts[0] if arts else None
        if a:
            if a["id"] != artifact_id(d["project"]["id"], d["plan"]["id"], a["logical_name"], a["hash"]):
                failures.append("artifact id is not the deterministic identity")
            if ar.get("qa") and a["qa_status"] != ar["qa"]:
                failures.append(f"artifact qa {a['qa_status']} != {ar['qa']}")
            if ar.get("delivery_status") and a["delivery_status"] != ar["delivery_status"]:
                failures.append(f"delivery {a['delivery_status']} != {ar['delivery_status']}")
            if ar.get("provenance"):
                info = svc.explain_artifact(a["id"])
                if not (info["jobs"] == [rr["job"]["id"]] and info["operations"] and info["step"] and info["step"]["chain"] and info["step"]["chain"][0]["kind"] == "decision"):
                    failures.append("artifact provenance chain incomplete")
            if ar.get("deliver") is not None:
                try:
                    r2 = svc.promote_artifact(a["id"], "final", who="eval")
                    ok = r2["delivery_status"] == "DELIVERED"
                except ArtifactError:
                    ok = False
                if ok != ar["deliver"]:
                    failures.append(f"deliverable {ok} != {ar['deliver']}")
            if ar.get("archive"):
                try:
                    if svc.archive_artifact(a["id"], who="eval")["delivery_status"] != "ARCHIVED":
                        failures.append("archive did not mark ARCHIVED")
                    idx = svc.artifact_store().archive_index(d["project"]["id"])
                    if not any(e["artifact_id"] == a["id"] and e["sha256"] == a["hash"] for e in idx["entries"]):
                        failures.append("archive index misses the artifact")
                except ArtifactError as e:
                    failures.append(f"archive failed: {e}")
            if ar.get("hash_mismatch"):
                Path(a["path"]).write_bytes(b"tampered")
                if svc.artifact(a["id"])["integrity"]["error"] != "ARTIFACT_HASH_MISMATCH":
                    failures.append("hash mismatch not detected")
                try:
                    svc.promote_artifact(a["id"], "final", who="eval"); failures.append("tampered artifact was delivered")
                except ArtifactError:
                    pass
            if ar.get("resume_reuse"):
                from fake_adapter import FakeAdapter as _FA
                svc2 = Service(workspace=tmp, adapter=_FA(**fake), caps=FakeCaps(case.get("missing_capabilities", ())))
                r3 = svc2.render(load_ir(ir_path), ir_path, resume=rr["job"]["id"])
                b = (r3.get("artifacts") or [{}])[0]
                if b.get("id") != a["id"] or b.get("jobs") != [rr["job"]["id"], r3["job"]["id"]]:
                    failures.append("resume did not reuse the artifact identity")
            if ar.get("revision_separation"):
                svc.reject(load_ir(ir_path), ir_path, [d["plan"]["steps"][0]["decision_id"]], reason="eval")
                svc.revise(load_ir(ir_path), ir_path); svc.approve(load_ir(ir_path), ir_path, ["all"])
                from fake_adapter import FakeAdapter as _FA
                r4 = Service(workspace=tmp, adapter=_FA(**fake), caps=FakeCaps(case.get("missing_capabilities", ()))).render(load_ir(ir_path), ir_path)
                b = (r4.get("artifacts") or [{}])[0]
                if b.get("id") == a["id"] or b.get("plan_id") == a["plan_id"] or not svc.artifact(a["id"])["integrity"]["ok"]:
                    failures.append("revision artifacts not separated or v1 damaged")
            if ar.get("deterministic_metadata"):
                keep = {k: a[k] for k in ("id", "logical_name", "type", "format", "name", "plan_id", "step_id", "decision_ids")}
                from fake_adapter import FakeAdapter as _FA
                r5 = Service(workspace=tmp, adapter=_FA(**fake), caps=FakeCaps(case.get("missing_capabilities", ()))).render(load_ir(ir_path), ir_path)
                b = (r5.get("artifacts") or [{}])[0]
                if {k: b.get(k) for k in keep} != keep:
                    failures.append("artifact metadata differs between two executions of the same plan")
        if ar.get("path_traversal"):
            st = svc.artifact_store()
            for bad in (str(Path(tmp) / ".." / "x.mp4"), "/etc/passwd", "rel.mp4"):
                try:
                    st.check_path(bad); failures.append(f"path accepted: {bad}")
                except ArtifactError:
                    pass
            if safe_filename("../../evil") != "evil" or safe_filename("CON") != "_CON":
                failures.append("unsafe file name accepted")
    if pp.get("deterministic"):
        ir2 = svc.plan([str(src)], case.get("profile", "generic"), request_text=case.get("request", ""), user_requirements=case.get("requirements"))
        shape = lambda x: [(st["skill"], st["params"].get("keep"), len(st["depends_on"])) for st in x.doc["plan"]["steps"]]  # noqa: E731
        if shape(ir) != shape(ir2):
            failures.append("plan shape differs between two runs on the same inputs")
    return {"case": case["name"], "ok": not failures, "failures": failures}


PINNED_RE = re.compile(r"\{pinned:([a-z-]+)\}")


def expand_pinned(x):
    """A case names a sibling's pinned release as `{pinned:<sibling>}` (ADR-117 addendum 1: read from the pin file, so a re-pin moves
    no case): `"media-analysis/silence@{pinned:media-analysis}"`."""
    if isinstance(x, dict):
        return {k: expand_pinned(v) for k, v in x.items()}
    if isinstance(x, list):
        return [expand_pinned(v) for v in x]
    return PINNED_RE.sub(lambda m: pinned_version(m.group(1)), x) if isinstance(x, str) else x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    args = ap.parse_args()
    results = []
    for p in sorted((ROOT / "evals" / "cases").glob("*.json")):
        case = expand_pinned(json.loads(p.read_text(encoding="utf-8")))
        if args.case and case["name"] != args.case:
            continue
        results.append(run_case(case))
    for r in results:
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['case']}" + ("" if r["ok"] else "  " + "; ".join(r["failures"])))
    passed = sum(1 for r in results if r["ok"])
    print(f"{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
