"""Semantic deletion (ADR-142, roadmap step 13): the AI names off-topic, repeated and flubbed words by their number, with the words it means; the
agent checks the quote against the transcript (rule semantic_delete@1), measures the PROTECTED words (numbers with their unit, drug names, people's
names, the user's own terms), derives the seconds with word_ranges@1 and records one CONFIRM decision per cut. A cut over protected words is never made
without the user's own instruction; the conference profile's BLOCK_UNLESS_EXPLICIT blocks every cut the user did not ask for. Fake engine + fake
transcription + a fake AI provider; no media is decoded and no model is called."""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_harness import clear_modes, fake_media, pipeline_service  # noqa: E402
from video_agent.agent import semantic_delete as sd  # noqa: E402
from video_agent.agent.editing import EditRequirementError  # noqa: E402
from video_agent.agent.requirements import requirement_map  # noqa: E402
from video_agent.models import Requirement  # noqa: E402
from video_agent.project import load_ir, save_ir  # noqa: E402
from video_agent.providers import AIProvider, AIRequest, AIResponse, AIUsage  # noqa: E402

ROWS = [(0.5, 0.9, "Welcome"), (1.0, 1.5, "everyone"), (1.6, 1.7, "the"), (1.8, 2.1, "dose"), (2.2, 2.3, "is"), (2.4, 2.7, "five"), (2.8, 3.0, "mg"), (3.1, 3.5, "daily"),
        (4.0, 4.2, "The"), (4.3, 4.7, "weather"), (4.8, 4.9, "was"), (5.0, 5.4, "lovely"), (5.5, 6.0, "yesterday"),
        (7.0, 7.4, "Sleep"), (7.5, 8.0, "matters"), (8.1, 8.2, "for"), (8.3, 8.8, "health"),
        (9.5, 9.9, "Sleep"), (10.0, 10.5, "matters"), (10.6, 10.7, "for"), (10.8, 11.3, "health"),
        (12.0, 12.5, "Thanks"), (12.6, 12.7, "for"), (12.8, 13.4, "listening")]
SEGMENTS = [[0.5, 3.5, "Welcome everyone the dose is five mg daily"], [4.0, 6.0, "The weather was lovely yesterday"], [7.0, 8.8, "Sleep matters for health"],
            [9.5, 11.3, "Sleep matters for health"], [12.0, 13.4, "Thanks for listening"]]
WORDS = [{"index": i, "text": t} for i, (_, _, t) in enumerate(ROWS)]

REPEAT = {"words": [17, 20], "kind": "repeated", "quote": "Sleep matters for health", "repeat_of": [13, 16]}
WEATHER = {"words": [8, 12], "kind": "off_topic", "quote": "The weather was lovely yesterday"}
DOSE = {"words": [3, 7], "kind": "flubbed", "quote": "dose is five mg daily"}


def reqmap(**kv):
    return requirement_map([Requirement(key=k.replace("__", "."), value=v, provenance="USER", source="cli") for k, v in kv.items()])


class _Cuts(AIProvider):
    """Recommends semantic cuts for the first transcript it is shown."""
    name = "fake"
    model = "fake-semantic-1"

    def __init__(self, cuts, copies=1, params=None):
        self.cuts, self.copies, self.params, self.requests = cuts, copies, params, []

    def available(self):
        return True

    def complete(self, request: AIRequest, timeout=None) -> AIResponse:
        self.requests.append(request)
        tr = next(o for o in request.inputs["observations"] if o["kind"] == "transcript")
        params = self.params if self.params is not None else {"cuts": self.cuts}
        recs = [{"intent": "semantic_delete", "asset_id": tr["asset_id"], "statement": "the talk repeats itself", "confidence": 0.8, "evidence": [tr["id"]], "params": params}] * self.copies
        return AIResponse(task_type=request.task_type, result={"recommendations": recs}, confidence=0.8, provider=self.name, model=self.model, evidence=[], reasoning="",
                          usage=AIUsage(input_tokens=1, output_tokens=1), latency_s=0.0, metadata={})


def numbered():
    return [dict(w, start=r[0], end=r[1]) for w, r in zip(WORDS, ROWS)]


class ProtectedTests(unittest.TestCase):
    def spans(self, texts, terms=()):
        return sd.protected_spans([{"index": i, "text": t} for i, t in enumerate(texts)], terms)

    def test_a_number_and_its_unit_are_one_span(self):
        got = self.spans("take five mg daily".split())
        self.assertEqual([(s["first"], s["last"], s["kind"], s["text"]) for s in got], [(1, 2, "number", "five mg")])
        got = self.spans(["Take", "250", "mg", "twice"])
        self.assertEqual([(s["first"], s["last"]) for s in got], [(1, 2)])
        self.assertEqual(self.spans(["Take", "0.5mg", "now"])[0]["first"], 1)

    def test_japanese_numbers_and_units(self):
        got = self.spans(["一日", "三", "回", "服用", "してください", "五十", "ミリグラム"])
        self.assertEqual([(s["first"], s["last"]) for s in got], [(0, 2), (5, 6)])   # 一日 三 回: once a day, three times
        self.assertEqual(self.spans(["一緒に", "行きます"]), [], "a numeral inside another word is not a number")

    def test_drug_names_by_stem(self):
        got = self.spans(["He", "was", "given", "metformin", "and", "atorvastatin", "or", "adalimumab"])
        self.assertEqual([(s["first"], s["kind"]) for s in got], [(3, "drug"), (5, "drug"), (7, "drug")])
        self.assertEqual(self.spans(["the", "pattern", "continues"]), [], "an ordinary word is not a drug")
        self.assertEqual([s["kind"] for s in self.spans(["ロキソニン", "ではなく", "ワーファリン"])], [])

    def test_names_by_title_and_honorific(self):
        got = self.spans(["Dr.", "Tanaka", "said", "hello"])
        self.assertEqual([(s["first"], s["last"], s["kind"]) for s in got], [(0, 1, "name")])
        got = self.spans(["田中先生", "は", "言いました", "佐藤", "さん", "も"])
        self.assertEqual([(s["first"], s["last"]) for s in got], [(0, 0), (3, 4)])

    def test_the_users_terms_across_words(self):
        got = self.spans(["the", "Zeta", "protocol", "is", "new"], ["zeta protocol"])
        self.assertEqual([(s["first"], s["last"], s["kind"]) for s in got], [(1, 2, "term")])
        got = self.spans(["ワル", "ファリン", "です"], ["ワルファリン"])
        self.assertEqual([(s["first"], s["last"]) for s in got], [(0, 1)])

    def test_overlap(self):
        spans = self.spans("take five mg daily".split())
        self.assertTrue(sd.overlapping(spans, 0, 1))
        self.assertFalse(sd.overlapping(spans, 3, 3))


class RuleTests(unittest.TestCase):
    def test_a_good_repeated_cut(self):
        got = sd.check_cut(REPEAT, numbered(), sd.KINDS)
        self.assertEqual((got["first"], got["last"], got["kind"], got["quote"]), (17, 20, "repeated", "Sleep matters for health"))
        self.assertEqual(got["repeat_of"]["quote"], "Sleep matters for health")
        self.assertEqual(got["repeat_of"]["similarity"], 1.0)

    def test_refusals_are_never_corrected(self):
        w = numbered()
        bad = [
            (dict(REPEAT, quote="Sleep is good for you"), "not the words"),
            (dict(REPEAT, words=[17, 99]), "outside"),
            (dict(REPEAT, words=[20, 17]), "reversed"),
            (dict(REPEAT, words=[17.5, 20]), "whole numbers"),
            (dict(REPEAT, kind="boring"), "not one of"),
            (dict(REPEAT, repeat_of=None), "names the earlier"),
            (dict(REPEAT, repeat_of=[18, 21]), "not before"),
            (dict(REPEAT, repeat_of=[8, 12]), "do not repeat"),
            (dict(WEATHER, repeat_of=[0, 1]), "belongs to a repeated"),
            (dict(WEATHER, start=1.0), "never times"),
            (dict(WEATHER, quote=""), "quotes the words"),
            ("cut it", "an object"),
        ]
        for cut, why in bad:
            with self.assertRaises(sd.SemanticCutError, msg=str(cut)) as e:
                sd.check_cut(cut, w, sd.KINDS)
            self.assertIn(why, str(e.exception))
        with self.assertRaises(sd.SemanticCutError) as e:
            sd.check_cut(WEATHER, w, ["repeated"])
        self.assertIn("not asked for", str(e.exception))

    def test_the_quote_is_compared_without_case_or_punctuation(self):
        got = sd.check_cut(dict(WEATHER, quote="the weather, was lovely - yesterday!"), numbered(), sd.KINDS)
        self.assertEqual(got["quote"], "The weather was lovely yesterday", "the agent writes the quote from the transcript")

    def test_params_are_cuts_and_nothing_else(self):
        self.assertEqual(len(sd.recommendation_cuts({"cuts": [WEATHER]})), 1)
        for bad in ({}, {"cuts": []}, {"cuts": [WEATHER], "keep_words": [[0, 1]]}, [WEATHER], None):
            with self.assertRaises(sd.SemanticCutError):
                sd.recommendation_cuts(bad)

    def test_explicit_phrase_must_be_inside_the_cut(self):
        self.assertEqual(sd.explicit_match("The weather was lovely yesterday", ["weather was lovely", "dose"]), "weather was lovely")
        self.assertIsNone(sd.explicit_match("Sleep matters for health", ["the dose"]))
        self.assertIsNone(sd.explicit_match("anything", []))


class RequirementTests(unittest.TestCase):
    def test_switch_refinements_and_refusals(self):
        self.assertIsNone(sd.parse_semantic_requirements(reqmap()))
        got = sd.parse_semantic_requirements(reqmap(edit__semantic_delete=True))
        self.assertEqual((got["kinds"], got["protect"], got["explicit"]), (list(sd.KINDS), [], []))
        got = sd.parse_semantic_requirements(reqmap(edit__semantic_delete="true", edit__semantic_delete__kinds="repeated, flubbed",
                                                    edit__semantic_delete__protect="zeta protocol,Tanaka", edit__semantic_delete__explicit="the weather|a b"))
        self.assertEqual((got["kinds"], got["protect"], got["explicit"], got["explicit_provenance"]), (["repeated", "flubbed"], ["zeta protocol", "Tanaka"], ["the weather", "a b"], "USER"))
        for bad in ({"edit__semantic_delete__kinds": "repeated"}, {"edit__semantic_delete": True, "edit__semantic_delete__kinds": "boring"},
                    {"edit__semantic_delete": True, "edit__semantic_delete__kinds": "repeated,repeated"}, {"edit__semantic_delete": "maybe"},
                    {"edit__semantic_delete": True, "edit__word_cut": True}, {"edit__semantic_delete": True, "edit__semantic_delete__explicit": ""}):
            with self.assertRaises(EditRequirementError, msg=str(bad)):
                sd.parse_semantic_requirements(reqmap(**bad))

    def test_the_set_gate_knows_the_keys(self):
        sd.check_keys({"edit.semantic_delete": True, "edit.semantic_delete.kinds": "repeated"})
        with self.assertRaises(ValueError):
            sd.check_keys({"edit.semantic_delete": True, "edit.semantic_delete.volume": 3})
        with self.assertRaises(ValueError):
            sd.check_keys({"edit.semantic_delete.kinds": "repeated"})
        self.assertTrue(sd.requested({"edit.semantic_delete": "yes"}))
        self.assertFalse(sd.requested({"edit.semantic_delete": "off"}))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        clear_modes()
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.src = fake_media(self.tmp, "talk.mp4", duration=14.0, segments=SEGMENTS, words=[list(r) for r in ROWS], silences=[[0.0, 0.4], [13.6, None]])

    def plan(self, provider, reqs=None, profile="youtube", requirements=True):
        svc = pipeline_service(self.tmp)
        svc.provider = provider
        ur = dict({"edit.semantic_delete": True} if requirements else {}, **(reqs or {}))
        ir = svc.plan([self.src], profile, user_requirements=ur, params={"language": "en"})
        path = str(Path(svc.workspace) / "plans" / "p.project.json")
        save_ir(ir, path)
        return svc, load_ir(path), path

    @staticmethod
    def cuts(doc, kind="TRANSFORM"):
        return [d for d in doc["decisions"] if d["subject"] == "words.cut" and d["type"] == kind]

    def test_a_repeated_sentence_is_proposed_with_its_words_and_waits_for_a_person(self):
        prov = _Cuts([REPEAT])
        svc, ir, _ = self.plan(prov)
        ctx = prov.requests[0].context["semantic_delete"]
        self.assertEqual(ctx["rule"], sd.RULE_VERSION)
        self.assertEqual(ctx["transcripts"][0]["words"][17], [17, "Sleep"])
        self.assertEqual(ctx["transcripts"][0]["sentences"][3], [17, 20, "Sleep matters for health"])
        self.assertIn("never give seconds", ctx["instructions"].lower())
        self.assertEqual(svc.validate(ir).errors, [])
        (d,) = self.cuts(ir.doc)
        self.assertEqual((d["type"], d["approval"], d["risk"], d["provenance"], d["status"]), ("TRANSFORM", "CONFIRM", "HIGH", "AI_GENERATED", "PROPOSED"))
        p = d["params"]
        self.assertEqual(p["semantic"]["quote"], "Sleep matters for health")
        self.assertEqual((p["semantic"]["kind"], p["semantic"]["repeat_of"]["first"], p["semantic"]["protected"], p["semantic"]["explicit"]), ("repeated", 13, [], None))
        self.assertEqual((p["mode"], p["word_ranges"], p["rule"]), ("cut", [[17, 20]], "word_ranges@1"))
        self.assertEqual(p["remove"], [[9.0, 11.9]])
        self.assertIn("“Sleep matters for health”", d["decision"])
        self.assertTrue(any(i for i in d["evidence"] if i.startswith("inf_") or i.startswith("obs_")), d["evidence"])
        trim = next(s for s in ir.doc["plan"]["steps"] if s["id"].startswith("step_trim_"))
        self.assertIn(d["id"], trim["decision_ids"])
        self.assertIn([9.0, 11.9], trim["params"]["removed"])
        self.assertEqual(ir.doc["plan"]["status"], "REVIEW")

    def test_render_waits_and_an_approved_cut_is_executed(self):
        svc, ir, path = self.plan(_Cuts([REPEAT]))
        self.assertEqual(svc.render(ir, path)["status"], "WAITING_FOR_APPROVAL")
        did = self.cuts(ir.doc)[0]["id"]
        svc.approve(load_ir(path), path, [did])
        out = svc.render(load_ir(path), path)
        self.assertEqual(out["status"], "COMPLETED", out)

    def test_each_cut_is_its_own_decision_with_its_own_quote(self):
        _, ir, _ = self.plan(_Cuts([WEATHER, REPEAT]))
        got = self.cuts(ir.doc)
        self.assertEqual([d["params"]["semantic"]["kind"] for d in got], ["off_topic", "repeated"])
        self.assertEqual(len({d["id"] for d in got}), 2)
        self.assertTrue(all(d["approval"] == "CONFIRM" for d in got))
        trim = next(s for s in ir.doc["plan"]["steps"] if s["id"].startswith("step_trim_"))
        self.assertTrue(all(d["id"] in trim["decision_ids"] for d in got))

    def test_a_span_with_a_dosage_is_never_cut_without_an_explicit_request(self):
        _, ir, _ = self.plan(_Cuts([DOSE]))
        self.assertEqual(self.cuts(ir.doc), [])
        (k,) = self.cuts(ir.doc, "KEEP")
        self.assertIn("protected", k["reason"])
        self.assertIn("never cut without an explicit request", k["reason"])
        self.assertEqual(k["params"]["protected"][0]["kind"], "number")
        self.assertEqual(k["params"]["protected"][0]["text"], "five mg")
        trim = [s for s in ir.doc["plan"]["steps"] if s["id"].startswith("step_trim_")]
        self.assertFalse(any([2.4, 3.0] == r or r[0] < 3.0 < r[1] for s in trim for r in s["params"].get("removed") or [] if r[0] > 1.0))

    def test_an_explicit_request_makes_the_protected_cut_a_confirm_with_the_spans_listed(self):
        _, ir, _ = self.plan(_Cuts([DOSE]), {"edit.semantic_delete.explicit": "dose is five mg"})
        (d,) = self.cuts(ir.doc)
        self.assertEqual(d["approval"], "CONFIRM")
        self.assertEqual(d["params"]["semantic"]["explicit"], "dose is five mg")
        self.assertEqual([s["kind"] for s in d["params"]["semantic"]["protected"]], ["number"])
        self.assertIn("asked for explicitly", d["reason"])

    def test_an_instruction_that_is_not_the_users_is_ignored(self):
        svc = pipeline_service(self.tmp)
        svc.provider = _Cuts([DOSE])
        ir = svc.plan([self.src], "youtube", user_requirements={"edit.semantic_delete": True}, params={"language": "en"})
        for r in ir.doc["requirements"]:
            if r["key"] == "edit.semantic_delete":
                r["provenance"] = "AI_GENERATED"   # the shape a brief's reading gives
        self.assertEqual(self.cuts(ir.doc), [])
        # the same through the planner: a brief-provenance instruction
        from video_agent.agent.requirements import requirement_map as rm_
        m = rm_([Requirement(key="edit.semantic_delete", value=True, provenance="USER", source="cli"),
                 Requirement(key="edit.semantic_delete.explicit", value="dose is five mg", provenance="AI_GENERATED", source="brief")])
        got = sd.parse_semantic_requirements(m)
        self.assertEqual(got["explicit_provenance"], "AI_GENERATED")

    def test_protected_user_terms(self):
        cut = {"words": [13, 16], "kind": "flubbed", "quote": "Sleep matters for health"}
        _, ir, _ = self.plan(_Cuts([cut]), {"edit.semantic_delete.protect": "matters for"})
        self.assertEqual(self.cuts(ir.doc), [])
        self.assertEqual(self.cuts(ir.doc, "KEEP")[0]["params"]["protected"][0]["kind"], "term")

    def test_conference_blocks_a_cut_the_user_did_not_ask_for(self):
        _, ir, _ = self.plan(_Cuts([WEATHER]), profile="conference")
        (d,) = self.cuts(ir.doc)
        self.assertEqual((d["approval"], d["status"]), ("BLOCK", "BLOCKED"))
        self.assertEqual(ir.doc["plan"]["status"], "BLOCKED")

    def test_conference_relaxes_to_confirm_only_for_the_words_the_user_named(self):
        _, ir, _ = self.plan(_Cuts([WEATHER, REPEAT]), {"edit.semantic_delete.explicit": "the weather was lovely"}, profile="conference")
        by_kind = {d["params"]["semantic"]["kind"]: d for d in self.cuts(ir.doc)}
        self.assertEqual((by_kind["off_topic"]["approval"], by_kind["off_topic"]["status"]), ("CONFIRM", "PROPOSED"))
        self.assertTrue(any("BLOCK_UNLESS_EXPLICIT → CONFIRM" in n for n in by_kind["off_topic"]["basis"]["approval"]["notes"]))
        self.assertEqual(by_kind["repeated"]["approval"], "BLOCK", "the other cut was not asked for")

    def test_conference_protected_dosage_without_a_request_is_not_cut_at_all(self):
        _, ir, _ = self.plan(_Cuts([DOSE]), profile="conference")
        self.assertEqual(self.cuts(ir.doc), [])
        self.assertEqual(len(self.cuts(ir.doc, "KEEP")), 1)

    def test_bad_cuts_are_refused_one_by_one_and_the_good_ones_stay(self):
        bad = dict(WEATHER, quote="something else entirely")
        _, ir, _ = self.plan(_Cuts([bad, REPEAT]))
        self.assertEqual([d["params"]["semantic"]["kind"] for d in self.cuts(ir.doc)], ["repeated"])
        (k,) = self.cuts(ir.doc, "KEEP")
        self.assertIn("not the words", k["reason"])

    def test_overlapping_cuts_keep_the_first(self):
        _, ir, _ = self.plan(_Cuts([REPEAT, dict(REPEAT, words=[19, 20], quote="for health", kind="flubbed", repeat_of=None)]))
        self.assertEqual(len(self.cuts(ir.doc)), 1)
        self.assertIn("overlap", self.cuts(ir.doc, "KEEP")[0]["reason"])

    def test_two_recommendations_or_times_in_params_are_refused(self):
        _, ir, _ = self.plan(_Cuts([REPEAT], copies=2))
        self.assertEqual(self.cuts(ir.doc), [])
        self.assertIn("not guessed", self.cuts(ir.doc, "KEEP")[0]["reason"])
        _, ir, _ = self.plan(_Cuts(None, params={"cuts": [REPEAT], "start": 9.4}))
        self.assertEqual(self.cuts(ir.doc), [])

    def test_without_a_provider_nothing_is_cut_and_the_requirement_is_recorded(self):
        svc = pipeline_service(self.tmp)
        ir = svc.plan([self.src], "youtube", user_requirements={"edit.semantic_delete": True}, params={"language": "en"})
        (k,) = self.cuts(ir.doc, "KEEP")
        self.assertIn("no AI semantic-deletion recommendation", k["decision"])
        self.assertEqual(self.cuts(ir.doc), [])

    def test_without_the_requirement_the_recommendation_is_dropped(self):
        svc = pipeline_service(self.tmp)
        svc.provider = _Cuts([REPEAT])
        ir = svc.plan([self.src], "youtube", user_requirements={}, kinds=["transcript"], params={"language": "en", "word_timestamps": True})
        self.assertEqual(self.cuts(ir.doc) + self.cuts(ir.doc, "KEEP"), [])

    def test_revise_reuses_the_recorded_cuts_and_the_same_seconds(self):
        svc, ir, path = self.plan(_Cuts([REPEAT]))
        first = self.cuts(ir.doc)[0]["params"]["remove"]
        svc.revise(load_ir(path), path, feedback="check again")
        doc = load_ir(path).doc
        self.assertEqual([d["params"]["remove"] for d in self.cuts(doc) if d["status"] != "REJECTED"], [first])

    def test_the_diff_tells_one_cut_from_another_of_the_same_source(self):
        from video_agent.project.diff import _dkey, plan_diff
        _, ir, _ = self.plan(_Cuts([WEATHER, REPEAT]))
        a, b = self.cuts(ir.doc)
        self.assertNotEqual(_dkey(a), _dkey(b))
        new = copy.deepcopy(ir.doc)
        new["decisions"] = [d for d in new["decisions"] if d["id"] != b["id"]]
        diff = plan_diff(ir.doc, new)
        self.assertFalse(diff["empty"])
        self.assertTrue(any("removed" in str(v) or v for v in diff["decisions"].values()))

    def test_a_rejected_cut_is_not_executed(self):
        svc, ir, path = self.plan(_Cuts([WEATHER, REPEAT]))
        weather = next(d for d in self.cuts(ir.doc) if d["params"]["semantic"]["kind"] == "off_topic")
        svc.reject(load_ir(path), path, [weather["id"]], reason="keep the weather")
        svc.revise(load_ir(path), path)
        doc = load_ir(path).doc
        live = [d for d in self.cuts(doc) if d["status"] != "REJECTED"]
        self.assertEqual([d["params"]["semantic"]["kind"] for d in live], ["repeated"])

    def test_validation_reads_the_quote_and_the_protection_again(self):
        svc, ir, _ = self.plan(_Cuts([DOSE]), {"edit.semantic_delete.explicit": "dose is five mg"})
        self.assertEqual(svc.validate(ir).errors, [])
        doc = copy.deepcopy(ir.doc)
        d = self.cuts(doc)[0]
        d["params"]["semantic"]["quote"] = "dose is ten mg daily"
        self.assertTrue(any("quote" in e for e in sd.check_semantic_cuts(doc)))
        doc = copy.deepcopy(ir.doc)
        d = self.cuts(doc)[0]
        d["params"]["semantic"]["protected"] = []
        self.assertTrue(any("protected words" in e for e in sd.check_semantic_cuts(doc)))
        doc = copy.deepcopy(ir.doc)
        for r in doc["requirements"]:
            if r["key"] == sd.EXPLICIT_KEY:
                r["provenance"] = "AI_GENERATED"
        self.assertTrue(any("explicit request" in e for e in sd.check_semantic_cuts(doc)))
        doc = copy.deepcopy(ir.doc)
        self.cuts(doc)[0]["approval"] = "AUTO"
        self.assertTrue(any("CONFIRM at least" in e for e in sd.check_semantic_cuts(doc)))

    def test_a_repeat_that_is_not_earlier_in_the_record_is_an_error(self):
        svc, ir, _ = self.plan(_Cuts([REPEAT]))
        doc = copy.deepcopy(ir.doc)
        self.cuts(doc)[0]["params"]["semantic"]["repeat_of"]["quote"] = "something said once"
        self.assertTrue(any("repeated words" in e for e in sd.check_semantic_cuts(doc)))


if __name__ == "__main__":
    unittest.main()
