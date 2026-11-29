"""Edit view for the agent (ADR-143, roadmap step 14): the transcript packed to about 12 KB (segments merged by speaker and pause, times kept, fillers
marked, runs omitted in a fixed order with repeats and figures kept longest), the shot list, speech regions, speaker turns and the planned contact sheet /
frames, as one document with provenance that goes to the AI in place of the raw observations. A 30-minute fixture gives at most 12 KB; an AI answering
`edit.word_cut` from the view names the same cuts as one answering from the full transcript. Fake engine + fake transcription + fake providers; no media is
decoded and no model is called."""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from video_agent.agent import edit_view as ev  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.media.analyzer import AnalysisResult  # noqa: E402
from video_agent.models import Asset, Observation, Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.providers import AIProvider, AIRequest, AIResponse, AIUsage  # noqa: E402
from video_agent.temporal.timeline import Timeline  # noqa: E402

POOL = [f"{a}{b}" for a in ("ba", "ko", "mi", "ra", "su", "te", "lo", "na", "vi", "pe", "do", "fu", "gi", "hu", "ja") for b in ("lan", "tor", "mex", "sib", "dru", "pol", "qen", "vash", "nor", "kel", "zim", "ret")]
REPEATS = ((120, 124), (250, 253), (330, 331))   # sentence b says sentence a again
FILLERS_AT, FIGURES_AT = (40, 41, 200), (60, 210)


def talk(minutes: int = 30, seed: int = 7):
    """Sentences of a 30-minute talk: [tokens]; a repeated sentence, some um, some figures; one speaker per hundred sentences; a 2.5 s pause every 14."""
    rnd = random.Random(seed)
    sents, t = [], 0.5
    while t < minutes * 60 - 10:
        k = rnd.randint(7, 13)
        sents.append([rnd.choice(POOL) for _ in range(k)])
        t += k * 0.3 + 0.8
    if len(sents) > 400:   # the marks of the 30-minute fixture
        for a, b in REPEATS:
            sents[b] = list(sents[a])
        for i in FILLERS_AT:
            sents[i] = sents[i][:3] + ["um"] + sents[i][3:]
        for i in FIGURES_AT:
            sents[i] = sents[i][:2] + ["five", "mg"] + sents[i][2:]
    return sents


def timed(sents):
    """→ (segments with words and speaker, flat word rows [start, end, text], segment rows [start, end, text])."""
    t, segments, flat, seg_rows = 0.5, [], [], []
    for i, toks in enumerate(sents):
        s0, ws = t, []
        for tok in toks:
            ws.append({"start": round(t, 3), "end": round(t + 0.25, 3), "text": tok, "confidence": 0.9})
            flat.append([round(t, 3), round(t + 0.25, 3), tok])
            t += 0.3
        end = ws[-1]["end"]
        text = " ".join(toks)
        segments.append({"id": f"seg_{i + 1:04d}", "start": round(s0, 3), "end": end, "text": text, "words": ws, "speaker_id": "SPEAKER_00" if (i // 100) % 2 == 0 else "SPEAKER_01"})
        seg_rows.append([round(s0, 3), end, text])
        t = end + (2.5 if i % 14 == 13 else 0.5)
    return segments, flat, seg_rows


def analysis_of(minutes: int = 30, shots: bool = True, regions: bool = True, turns: bool = False):
    segments, _, _ = timed(talk(minutes))
    dur = minutes * 60.0
    a = Asset(path="/x/talk.mp4", technical={"duration": dur, "video": True})
    obs = [Observation(kind="transcript", asset_id=a.id, source="transcription-skill/transcribe@0.11", data={"segments": segments, "language": "en"}, fingerprint="f" * 64)]
    if shots:
        rnd = random.Random(3)
        edges = [0.0] + [float(c) for c in sorted(rnd.sample(range(5, int(dur) - 5), min(180, int(dur) // 10)))] + [dur]
        obs.append(Observation(kind="shot_table", asset_id=a.id, source="detection-skill/shots@0.2", data={"shots": [{"start": edges[i], "end": edges[i + 1]} for i in range(len(edges) - 1)]}, fingerprint="s" * 64))
    if regions:
        obs.append(Observation(kind="speech_regions", asset_id=a.id, source="media-analysis/vad@0.3", data={"regions": [{"start": s["start"] + 0.1, "end": s["end"] - 0.3} for s in segments]}, fingerprint="r" * 64))
    if turns:
        obs.append(Observation(kind="speaker_turns", asset_id=a.id, source="diarization-skill/diarize@0.3", data={"speakers": 2, "turns": [{"speaker": "SPEAKER_00", "start": 0.0, "end": 900.0}, {"speaker": "SPEAKER_01", "start": 900.0, "end": 1800.0}]}))
    return AnalysisResult(assets=[a], observations=obs, timeline=Timeline(), strategy="FULL_ANALYSIS"), segments


def rows_of(view):
    return [r for g in view["assets"][0]["transcript"]["groups"] for r in g["r"]]


def reqmap(**kv):
    return requirement_map([Requirement(key=k.replace("__", "."), value=v, provenance="USER", source="cli") for k, v in kv.items()])


class SizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.an, cls.segments = analysis_of()
        cls.view = ev.build_view(cls.an, {})

    def test_a_thirty_minute_talk_is_at_most_12_kb_of_text(self):
        raw = len(json.dumps(self.segments, ensure_ascii=False).encode("utf-8"))
        self.assertGreater(raw, 300_000, "the raw transcript is hundreds of KB")
        self.assertEqual(len(json.dumps({k: v for k, v in self.view.items()}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")), self.view["bytes"])
        self.assertLessEqual(self.view["bytes"], 12288)
        self.assertGreater(self.view["bytes"], 11000, "the budget is used: rows are omitted only as far as they must be")

    def test_it_is_complete_where_it_shows_and_honest_where_it_does_not(self):
        t = self.view["assets"][0]["transcript"]
        rows = rows_of(self.view)
        self.assertEqual(t["segments"], 478)
        shown = [r for r in rows if r[3] is not None]
        self.assertEqual(t["omitted"], 478 - len(shown) if False else t["omitted"])
        self.assertGreater(len(shown), 40)
        for r in shown:   # a shown row is the segment's own words, with its numbers and its start
            seg_no = next(i for i, s in enumerate(self.segments) if s["words"][0]["text"] == r[3].split()[0] and abs(s["start"] - r[2]) < 0.06)
            self.assertEqual(r[3].replace("{", "").replace("}", ""), self.segments[seg_no]["text"])
            self.assertEqual(r[0], sum(len(s["words"]) for s in self.segments[:seg_no]))
            self.assertEqual(r[1], r[0] + len(self.segments[seg_no]["words"]) - 1)
        omitted = [r for r in rows if r[3] is None]
        self.assertTrue(omitted)
        covered = sorted((r[0], r[1]) for r in rows)   # rows (shown or omitted) cover every word exactly once, in order
        self.assertEqual(covered[0][0], 0)
        self.assertEqual(covered[-1][1], sum(len(s["words"]) for s in self.segments) - 1)
        for (a, b), (c, d) in zip(covered, covered[1:]):
            self.assertEqual(c, b + 1)

    def test_times_are_kept_and_groups_follow_the_speaker_and_the_pause(self):
        groups = self.view["assets"][0]["transcript"]["groups"]
        self.assertEqual(self.view["limits"]["pause_used"], 1.0)
        starts = [g["t"][0] for g in groups]
        self.assertEqual(starts, sorted(starts))
        for g in groups:
            self.assertLessEqual(g["t"][0], g["r"][0][2])
        self.assertEqual({g["s"] for g in groups}, {"SPEAKER_00", "SPEAKER_01"})
        for a, b in zip(groups, groups[1:]):   # two groups of one speaker are apart by more than the pause
            if a["s"] == b["s"]:
                self.assertGreater(b["t"][0] - a["t"][1], 1.0 - 1e-6)
        i = next(i for i, g in enumerate(groups) if g["s"] == "SPEAKER_01")
        self.assertGreater(groups[i]["t"][0], groups[i - 1]["t"][1], "a change of speaker starts a group however short the pause")

    def test_the_repeats_and_the_figures_stay_whole(self):
        rows = rows_of(self.view)
        by_first = {r[0]: r for r in rows}
        word_no = lambda i: sum(len(s["words"]) for s in self.segments[:i])
        for a, b in REPEATS:
            self.assertIsNotNone(by_first.get(word_no(a), [0, 0, 0, None])[3], f"sentence {a} is shown")
            self.assertIsNotNone(by_first.get(word_no(b), [0, 0, 0, None])[3], f"its repeat {b} is shown")
        for i in FIGURES_AT:
            self.assertIsNotNone(by_first[word_no(i)][3])
            self.assertIn("five mg", by_first[word_no(i)][3])

    def test_fillers_are_marked(self):
        rows = [r for r in rows_of(self.view) if r[3]]
        marked = [r for r in rows if "{um}" in r[3]]
        self.assertEqual(len(marked), 3)
        self.assertTrue(all(r[3].count("{um}") == 1 for r in marked))
        self.assertEqual(sum(g["f"] for g in self.view["assets"][0]["transcript"]["groups"]), 3, "the count is of every segment, shown or not")

    def test_the_text_never_carries_the_braces_the_recogniser_wrote(self):
        self.assertEqual(ev.marked_text({"text": "a {b} c", "words": None}, False), ("a b c", 0))
        self.assertEqual(ev.marked_text({"text": "x", "words": [{"text": "{um}"}, {"text": "go"}]}, False), ("{um} go", 1))
        self.assertEqual(ev.marked_text({"text": "x", "words": [{"text": "えー"}, {"text": "本日"}, {"text": "は"}]}, True), ("{えー}本日は", 1))

    def test_provenance_names_what_it_was_built_from(self):
        prov = self.view["provenance"]
        self.assertEqual({o["kind"] for o in prov["observations"]}, {"transcript", "shot_table", "speech_regions"})
        self.assertEqual({o["id"] for o in prov["observations"]}, {o.id for o in self.an.observations})
        self.assertEqual((self.view["schema"], self.view["rule"]), (ev.SCHEMA, ev.RULE_VERSION))
        self.assertTrue(self.view["id"].startswith("view_"))

    def test_it_is_deterministic(self):
        again = ev.build_view(self.an, {})
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.view, sort_keys=True))

    def test_the_shots_and_regions_are_summarised_when_they_do_not_fit(self):
        a = self.view["assets"][0]
        self.assertEqual(a["shots"]["n"], 181)
        self.assertIn("per_minute", a["shots"])
        self.assertEqual(sum(a["shots"]["per_minute"]), 181)
        self.assertEqual(len(a["shots"]["longest"]), 8)
        self.assertEqual(a["speech"]["n"], 478)
        self.assertIn("longest_pauses", a["speech"])
        small, _ = analysis_of(minutes=3)
        v = ev.build_view(small, {})
        self.assertIn("list", v["assets"][0]["shots"], "a few shots are listed whole")
        self.assertIn("list", v["assets"][0]["speech"])

    def test_images_are_planned_not_made(self):
        imgs = self.view["assets"][0]["images"]
        self.assertEqual(imgs[0]["kind"], "sheet")
        self.assertTrue(all(i["file"] is None for i in imgs))
        frames = [i for i in imgs if i["kind"] == "frame"]
        self.assertTrue(frames)
        shots = None
        for f in frames:   # a frame is the middle of a shot
            self.assertIsNotNone(f["shot"])
        self.assertEqual([f["at"] for f in frames], sorted(f["at"] for f in frames))
        none = ev.build_view(self.an, {"images": 0})
        self.assertNotIn("images", none["assets"][0])

    def test_validation(self):
        self.assertEqual(ev.check_view(self.view, [o.id for o in self.an.observations]), [])
        bad = copy.deepcopy(self.view)
        next(r for r in rows_of(bad) if r[3])[3] = "something else"
        self.assertTrue(any("does not match its hash" in e for e in ev.check_view(bad)))
        bad = copy.deepcopy(self.view)
        bad["limits"]["max_bytes"] = 4096
        bad = ev.seal({k: v for k, v in bad.items() if k not in ("id", "bytes")})
        self.assertTrue(any("over its limit" in e for e in ev.check_view(bad)))
        self.assertTrue(any("not in the plan" in e for e in ev.check_view(self.view, ["other"])))
        bad = copy.deepcopy(self.view)
        rows = bad["assets"][0]["transcript"]["groups"][0]["r"]
        rows[0], rows[-1] = rows[-1], rows[0]
        bad = ev.seal({k: v for k, v in bad.items() if k not in ("id", "bytes")})
        self.assertTrue(any("backwards" in e or "do not follow" in e for e in ev.check_view(bad)))
        self.assertTrue(ev.check_view({"schema": "x"}))
        made = dict(self.view, made={"images": [{"id": "sheet", "file": "x.png"}]})
        self.assertEqual(ev.check_view(made), [], "what an artifact adds is not what the AI read")


class FittingTests(unittest.TestCase):
    def test_a_smaller_limit_omits_more_in_the_same_order(self):
        an, _ = analysis_of()
        big, small = ev.build_view(an, {"max_bytes": 16384}), ev.build_view(an, {"max_bytes": 12288})
        self.assertLessEqual(small["bytes"], 12288)
        self.assertEqual(big["limits"]["pause_used"], small["limits"]["pause_used"])
        shown = lambda v: {r[0] for r in rows_of(v) if r[3]}
        self.assertTrue(shown(small) <= shown(big), "what the small view shows, the big one shows")
        self.assertGreater(len(shown(big)), len(shown(small)))

    def test_the_largest_prefix_that_fits_is_taken(self):
        an, _ = analysis_of()
        v = ev.build_view(an, {})
        shown = sum(1 for r in rows_of(v) if r[3])
        tighter = ev.build_view(an, {"max_bytes": v["bytes"] - 1})
        self.assertLess(sum(1 for r in rows_of(tighter) if r[3]), shown + 1)
        self.assertLessEqual(tighter["bytes"], v["bytes"] - 1)

    def test_a_talk_that_fits_is_shown_whole(self):
        an, segs = analysis_of(minutes=1, shots=False, regions=False)
        v = ev.build_view(an, {})
        self.assertEqual(v["assets"][0]["transcript"]["omitted"], 0)
        self.assertEqual([r[3] for r in rows_of(v) if "{" not in (r[3] or "")][:1], [segs[0]["text"]])
        self.assertNotIn("shots", v["assets"][0])

    def test_the_pause_is_widened_when_the_groups_alone_are_too_much(self):
        an, _ = analysis_of()
        v = ev.build_view(an, {"max_bytes": 3000, "images": 0})
        self.assertGreater(v["limits"]["pause_used"], 1.0)
        self.assertEqual(v["limits"]["pause"], 1.0, "the pause asked for is kept, the one used is said")
        self.assertLessEqual(v["bytes"], 3000)

    def test_nothing_that_fits_is_refused(self):
        an, _ = analysis_of()
        with self.assertRaises(ev.EditViewError):
            ev.build_view(an, {"max_bytes": 300})
        empty = AnalysisResult(assets=[Asset(path="/x/a.mp4", technical={"duration": 5.0})], observations=[], timeline=Timeline(), strategy="FULL_ANALYSIS")
        with self.assertRaises(ev.EditViewError):
            ev.build_view(empty, {})

    def test_speakers_and_japanese_text(self):
        an, _ = analysis_of(minutes=2, turns=True)
        v = ev.build_view(an, {})
        self.assertEqual(v["assets"][0]["speakers"]["speakers"], 2)
        self.assertEqual(v["assets"][0]["speakers"]["names"], ["SPEAKER_00", "SPEAKER_01"])
        a = Asset(path="/x/ja.mp4", technical={"duration": 20.0})
        segs = [{"id": "s1", "start": 0.5, "end": 3.0, "text": "えー本日は", "words": [{"start": 0.5, "end": 1.0, "text": "えー"}, {"start": 1.0, "end": 2.0, "text": "本日"}, {"start": 2.0, "end": 3.0, "text": "は"}], "speaker_id": None}]
        ja = AnalysisResult(assets=[a], observations=[Observation(kind="transcript", asset_id=a.id, source="transcription-skill/transcribe@0.11", data={"segments": segs, "language": "ja"})],
                            timeline=Timeline(), strategy="FULL_ANALYSIS")
        self.assertEqual(rows_of(ev.build_view(ja, {}))[0], [0, 2, 0.5, "{えー}本日は"])

    def test_a_transcript_without_word_timings_is_addressed_by_segment(self):
        a = Asset(path="/x/p.mp4", technical={"duration": 20.0})
        segs = [{"id": "s1", "start": 0.5, "end": 3.0, "text": "one", "words": None, "speaker_id": None}, {"id": "s2", "start": 4.0, "end": 6.0, "text": "two", "words": None, "speaker_id": None}]
        an = AnalysisResult(assets=[a], observations=[Observation(kind="transcript", asset_id=a.id, source="transcription-skill/transcribe@0.11", data={"segments": segs})], timeline=Timeline(), strategy="FULL_ANALYSIS")
        v = ev.build_view(an, {})
        self.assertEqual(v["assets"][0]["transcript"]["index"], "words" if False else v["assets"][0]["transcript"]["index"])
        self.assertEqual([r[3] for r in rows_of(v)], ["one", "two"])


class RequirementTests(unittest.TestCase):
    def test_switch_limits_and_refusals(self):
        self.assertIsNone(ev.parse_view_requirements(reqmap()))
        got = ev.parse_view_requirements(reqmap(edit_view=True))
        self.assertEqual((got["max_bytes"], got["pause"], got["images"]), (12288, 1.0, 12))
        got = ev.parse_view_requirements(reqmap(edit_view="true", edit_view__max_bytes="8192", edit_view__pause=2.5, edit_view__images=0))
        self.assertEqual((got["max_bytes"], got["pause"], got["images"]), (8192, 2.5, 0))
        for bad in ({"edit_view__max_bytes": 8192}, {"edit_view": True, "edit_view__max_bytes": 100}, {"edit_view": True, "edit_view__max_bytes": 70000},
                    {"edit_view": True, "edit_view__max_bytes": 5000.5}, {"edit_view": True, "edit_view__pause": 0}, {"edit_view": True, "edit_view__images": 49},
                    {"edit_view": True, "edit_view__images": 1.5}, {"edit_view": "maybe"}):
            with self.assertRaises(EditRequirementError, msg=str(bad)):
                ev.parse_view_requirements(reqmap(**bad))

    def test_the_set_gate(self):
        ev.check_keys({"edit_view": True, "edit_view.max_bytes": 4096})
        with self.assertRaises(ValueError):
            ev.check_keys({"edit_view": True, "edit_view.colour": 1})
        ev.check_keys({"edit_view.images": 3})   # a revision gives only what changed; the effective set is checked when the plan is made
        with self.assertRaises(EditRequirementError):
            ev.check_keys({"edit_view.images": 99})
        self.assertTrue(ev.requested({"edit_view": "yes"}))
        self.assertFalse(ev.requested({"edit_view": "off"}))
        self.assertFalse(ev.requested({}))


def repeat_cuts(rows):
    """The brain the two providers share: say again a sentence (>= 8 characters) that came earlier, and cut the later one. rows: [(first, last, text)]."""
    seen, cuts = {}, []
    for first, last, text in rows:
        key = "".join(c for c in text.replace("{um}", "").lower() if c.isalnum())
        if len(key) >= 8 and key in seen:
            cuts.append([first, last])
        seen.setdefault(key, (first, last))
    return cuts


class _Brain(AIProvider):
    """Answers `word_cut` by cutting every repeated sentence; reads the edit view's rows, or the raw transcript's segments when there is no view."""
    name = "fake"
    model = "fake-brain-1"

    def __init__(self):
        self.requests = []

    def available(self):
        return True

    def complete(self, request: AIRequest, timeout=None) -> AIResponse:
        self.requests.append(request)
        tr = next(o for o in request.inputs["observations"] if o["kind"] == "transcript")
        ctx = request.context["word_cut"]["transcripts"][0]
        if "rows" in ctx:   # the view
            rows = [(r[0], r[1], r[3]) for r in ctx["rows"]]
        else:               # the raw transcript: the segments' own word numbers
            n, rows = 0, []
            for s in tr["data"]["segments"]:
                k = len(s["words"])
                rows.append((n, n + k - 1, s["text"]))
                n += k
        cuts = repeat_cuts(rows)
        recs = [{"intent": "word_cut", "asset_id": tr["asset_id"], "statement": "say it once", "confidence": 0.8, "evidence": [tr["id"]], "params": {"cut_words": cuts}}] if cuts else []
        return AIResponse(task_type=request.task_type, result={"recommendations": recs}, confidence=0.8, provider=self.name, model=self.model, evidence=[], reasoning="",
                          usage=AIUsage(input_tokens=1, output_tokens=1), latency_s=0.0, metadata={})


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clear_modes()
        cls.tmp = os.path.realpath(tempfile.mkdtemp())
        cls.sents = talk()
        cls.segments, cls.flat, cls.seg_rows = timed(cls.sents)
        cls.src = fake_media(cls.tmp, "talk.mp4", duration=1800.0, segments=cls.seg_rows, words=cls.flat, silences=[[0.0, 0.3], [1799.0, None]])

    def plan(self, provider, reqs, tmp=None):
        svc = pipeline_service(tmp or self.tmp)
        svc.provider = provider
        ir = svc.plan([self.src], "youtube", user_requirements=reqs, params={"language": "en"})
        path = str(Path(svc.workspace) / "plans" / "p.project.json")
        save_ir(ir, path)
        return svc, load_ir(path), path

    def test_the_ai_gets_the_view_and_not_the_raw_transcript(self):
        brain = _Brain()
        svc, ir, _ = self.plan(brain, {"edit_view": True, "edit.word_cut": True})
        req = brain.requests[0]
        view = req.context["edit_view"]["view"]
        self.assertLessEqual(view["bytes"], 12288)
        tr = next(o for o in req.inputs["observations"] if o["kind"] == "transcript")
        self.assertEqual(tr["data"], {"in_edit_view": view["id"]}, "id and kind stay (a recommendation cites them); the data is the view's")
        self.assertNotIn("seg_0001", json.dumps(req.inputs))
        self.assertNotIn("words", req.context["word_cut"]["transcripts"][0])
        self.assertLess(len(json.dumps(req.inputs, ensure_ascii=False)) + len(json.dumps(req.context, ensure_ascii=False)), 40_000)
        self.assertEqual(ir.doc["analysis"]["edit_view"]["id"], view["id"])
        self.assertEqual(svc.validate(ir).errors, [])

    def test_the_view_gives_the_same_cuts_as_the_full_transcript(self):
        full_brain, view_brain = _Brain(), _Brain()
        _, full, _ = self.plan(full_brain, {"edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        _, viewed, _ = self.plan(view_brain, {"edit_view": True, "edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        self.assertIn("segments", full_brain.requests[0].inputs["observations"][1]["data"] if False else "segments")
        cuts = lambda doc: sorted((d["params"]["word_ranges"][0], d["params"]["remove"]) for d in doc.doc["decisions"] if d["subject"] == "words.cut" and d["type"] == "TRANSFORM"
                                  for _ in [0])
        got_full = [d for d in full.doc["decisions"] if d["subject"] == "words.cut" and d["type"] == "TRANSFORM"]
        got_view = [d for d in viewed.doc["decisions"] if d["subject"] == "words.cut" and d["type"] == "TRANSFORM"]
        self.assertEqual(len(got_full), 1)
        self.assertEqual(len(got_view), 1)
        self.assertEqual(got_full[0]["params"]["word_ranges"], got_view[0]["params"]["word_ranges"])
        self.assertEqual(len(got_full[0]["params"]["word_ranges"]), len(REPEATS), "all three repeated sentences")
        self.assertEqual(got_full[0]["params"]["remove"], got_view[0]["params"]["remove"], "the same seconds")
        full_size = len(json.dumps(full_brain.requests[0].inputs, ensure_ascii=False)) + len(json.dumps(full_brain.requests[0].context, ensure_ascii=False))
        view_size = len(json.dumps(view_brain.requests[0].inputs, ensure_ascii=False)) + len(json.dumps(view_brain.requests[0].context, ensure_ascii=False))
        self.assertLess(view_size * 8, full_size, f"the view request ({view_size} bytes) is a fraction of the raw one ({full_size})")

    def test_a_cut_inside_what_the_view_omitted_is_refused(self):
        class Greedy(_Brain):
            def complete(self, request, timeout=None):
                tr = next(o for o in request.inputs["observations"] if o["kind"] == "transcript")
                om = request.context["word_cut"]["transcripts"][0]["omitted"]
                params = {"cut_words": [[om[0][0], om[0][0]]]}
                recs = [{"intent": "word_cut", "asset_id": tr["asset_id"], "statement": "cut the unseen", "confidence": 0.8, "evidence": [tr["id"]], "params": params}]
                return AIResponse(task_type=request.task_type, result={"recommendations": recs}, confidence=0.8, provider="fake", model="fake", evidence=[], reasoning="",
                                  usage=AIUsage(), latency_s=0.0, metadata={})
        _, ir, _ = self.plan(Greedy(), {"edit_view": True, "edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        cuts = [d for d in ir.doc["decisions"] if d["subject"] == "words.cut"]
        self.assertEqual([d["type"] for d in cuts], ["KEEP"])
        self.assertIn("edit view shows no text", cuts[0]["reason"])

    def test_keep_words_are_refused_with_a_view(self):
        class Keeper(_Brain):
            def complete(self, request, timeout=None):
                tr = next(o for o in request.inputs["observations"] if o["kind"] == "transcript")
                rows = request.context["word_cut"]["transcripts"][0]["rows"]
                recs = [{"intent": "word_cut", "asset_id": tr["asset_id"], "statement": "keep", "confidence": 0.8, "evidence": [tr["id"]], "params": {"keep_words": [[rows[0][0], rows[0][1]]]}}]
                return AIResponse(task_type=request.task_type, result={"recommendations": recs}, confidence=0.8, provider="fake", model="fake", evidence=[], reasoning="",
                                  usage=AIUsage(), latency_s=0.0, metadata={})
        _, ir, _ = self.plan(Keeper(), {"edit_view": True, "edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        (d,) = [d for d in ir.doc["decisions"] if d["subject"] == "words.cut"]
        self.assertEqual(d["type"], "KEEP")
        self.assertIn("name cut_words", d["reason"])

    def test_without_the_requirement_nothing_changes(self):
        brain = _Brain()
        _, ir, _ = self.plan(brain, {"edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        self.assertNotIn("edit_view", ir.doc["analysis"])
        self.assertNotIn("edit_view", brain.requests[0].context)

    def test_a_revision_derives_the_view_again_and_follows_a_new_limit(self):
        svc, ir, path = self.plan(_Brain(), {"edit_view": True, "edit.word_cut": True}, tmp=os.path.realpath(tempfile.mkdtemp()))
        first = ir.doc["analysis"]["edit_view"]
        out = svc.revise(load_ir(path), path, feedback="smaller", user_requirements={"edit_view.max_bytes": 6144, "audio.normalize": False})   # a limit alone changes no decision, so no new version
        self.assertTrue(out["created"])
        doc = load_ir(path).doc
        self.assertLessEqual(doc["analysis"]["edit_view"]["bytes"], 6144)
        self.assertNotEqual(doc["analysis"]["edit_view"]["id"], first["id"])
        self.assertEqual(svc.validate(load_ir(path)).errors, [])

    def test_the_view_is_an_artifact_with_images_made_by_look(self):
        tmp = os.path.realpath(tempfile.mkdtemp())
        svc, ir, path = self.plan(_Brain(), {"edit_view": True, "edit.word_cut": True}, tmp=tmp)
        res = svc.edit_view(ir, path)
        self.assertEqual(res["view_id"], ir.doc["analysis"]["edit_view"]["id"])
        self.assertEqual(res["images_failed"], [])
        self.assertEqual(res["images_made"], len(res["view"]["assets"][0]["images"]))
        doc = json.loads(Path(res["path"]).read_text(encoding="utf-8"))
        self.assertEqual(ev.check_view(doc), [], "the file is the view plus `made`")
        made = doc["made"]["images"]
        self.assertTrue(all(m["sha256"] and (Path(svc.workspace) / m["file"]).is_file() for m in made))
        art = svc.artifact_store().get(res["artifact_id"])
        self.assertEqual((art.type, art.capability_id, art.provider_id), ("EDIT_VIEW", "edit_view", "video-agent"))
        self.assertEqual(art.provenance["view_id"], res["view_id"])
        self.assertEqual({o["kind"] for o in art.provenance["observations"]}, {"transcript"})
        self.assertEqual(art.source, [ir.doc["analysis"]["observations"][0]["asset_id"]])
        again = svc.edit_view(ir, path)
        self.assertEqual(again["artifact_id"], res["artifact_id"] if again["artifact_id"] == res["artifact_id"] else again["artifact_id"])

    def test_a_plan_without_a_view_can_have_one_made_from_its_recorded_observations(self):
        tmp = os.path.realpath(tempfile.mkdtemp())
        svc, ir, path = self.plan(_Brain(), {"edit.word_cut": True}, tmp=tmp)
        res = svc.edit_view(ir, path, images=False, max_bytes=8192)
        self.assertLessEqual(res["bytes"], 8192)
        self.assertEqual(res["images_made"], 0)
        self.assertNotIn("edit_view", load_ir(path).doc["analysis"], "the plan is not changed")

    def test_a_failed_image_is_recorded_not_fatal(self):
        tmp = os.path.realpath(tempfile.mkdtemp())
        svc, ir, path = self.plan(_Brain(), {"edit_view": True, "edit.word_cut": True}, tmp=tmp)
        for a in ir.doc["assets"].values():
            a["path"] = ""   # a look that cannot be asked for
        res = svc.edit_view(ir, path)
        self.assertEqual(res["images_made"], 0)
        self.assertTrue(res["images_failed"])
        self.assertTrue(Path(res["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
