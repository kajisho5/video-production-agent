"""Semantic deletion (ADR-142, roadmap step 13): cuts proposed from the meaning of the transcript, one decision per cut, each with the quoted words.

    transcript observation (word timings) → numbered words (ADR-109 numbering) and sentences
      → AI recommendation (intent `semantic_delete`, params cuts = [{words: [first, last], kind, quote, repeat_of?}, ...])
      → per cut: the quote is checked against the words it names (rule `semantic_delete@1`), the PROTECTED spans are measured, the seconds are
        derived with `word_ranges@1` (the same conversion as `edit.word_cut`)
      → one `words.cut` decision per cut (a KEEP with the reason when the cut is refused)
      → removed ranges of the asset's trim step → Project IR → compiler (nothing new downstream: the planner already cuts `words.cut` ranges)

Vocabulary, rules and arithmetic only, no execution and no AI call:

- **Requirements** (`--set`, or a brief for the first two): `edit.semantic_delete=true` asks for it; `.kinds` (comma list of `off_topic`,
  `repeated`, `flubbed`; default all three) limits what the AI may name; `.protect` (comma list) adds the user's own PROTECTED terms;
  `.explicit` (phrases separated by `|`) is the user's own instruction to remove those words. `.explicit` is the user's word only: a value
  that came from a brief, a preference or the AI is not an instruction and is ignored (with the reason in the decision). Not together with
  `edit.word_cut` (two ways to say which words go: which one is meant is not guessed).
- **What the AI reads** (`ai_context`): per transcript, its sentences as [first_word, last_word, text] and its words as [index, text]. It
  answers with word ranges, a kind and the words it means; never seconds.
- **Rule `semantic_delete@1`** (`check_cut`): a cut is two whole word indices inside the transcript; its `kind` is one the requirement
  allows; its `quote` is the cut's own words (NFKC, case folded, punctuation and spaces removed, then equal: a quote that is not the words it
  numbers is refused, never corrected); a `repeated` cut also names `repeat_of`, an
  earlier, non-overlapping range whose words read the same (similarity at least 0.85 on the normalised text, difflib), so "repeated" is a
  property of the transcript, not of the AI's say-so. Cuts must not overlap each other. The agent writes the quote itself from the transcript.
- **PROTECTED spans** (`protected_spans`, ARCHITECTURE_REVIEW §49): words that carry a number (digits, number words, kanji numerals) and the unit
  that follows it (mg, ml, %, 錠, ...), drug names (a list of stems of international non-proprietary names: -mab, -nib, -pril, -statin, ...;
  a heuristic, not a drug database), people's names (a title before a name: Dr., Prof., ... or a honorific on it: 先生, さん, ...), and the user's
  `.protect` terms. A cut that overlaps one is **never made without an explicit request**: without `.explicit` naming it, the cut is a KEEP
  that says which span it would have removed. With it, the cut is CONFIRM at least, whatever the profile says, and the spans are listed on
  the decision.
- **Approval**: every cut is CONFIRM at least (an AI chose to remove speech), with the quoted words and the AI's evidence on the decision.
  The profile's `edit.semantic_deletion.approval` can raise it: the conference profile's `BLOCK_UNLESS_EXPLICIT` is BLOCK for a cut the user
  did not ask for, and CONFIRM (never lower) for a cut that contains words the user named in `.explicit`. A plain `BLOCK` is BLOCK.
- **Determinism**: each decision records the word range, the quote, the kind, the protected spans, the matched instruction and the derived seconds
  with `word_ranges@1`; `check_semantic_cuts` (run by `validate_plan`) reads the quote and the spans again from the recorded transcript and
  refuses an IR that disagrees, or a protected cut that is not CONFIRM or stricter, or one made without its instruction.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..media.analysis import _scrub
from ..models import Requirement
from .editing import EditRequirementError, _bool
from .takes import PICK_SUBJECT
from .word_cut import (MAX_CONTEXT_WORDS, POST_ROLL_DEFAULT, PRE_ROLL_DEFAULT, SUBJECT as WORD_CUT_SUBJECT, WordRangeError, _kept_window, _transcript_of,
                       derive_ranges, untimed_speech, word_index_of)

RULE_VERSION = "semantic_delete@1"
KEY = "edit.semantic_delete"
KINDS_KEY = "edit.semantic_delete.kinds"
PROTECT_KEY = "edit.semantic_delete.protect"
EXPLICIT_KEY = "edit.semantic_delete.explicit"
REQUIREMENT_KEYS = (KEY, KINDS_KEY, PROTECT_KEY, EXPLICIT_KEY)
SUBJECT = WORD_CUT_SUBJECT          # the planner cuts every `words.cut` TRANSFORM; a semantic cut is one of them
AI_INTENT = "semantic_delete"
KINDS = ("off_topic", "repeated", "flubbed")
APPROVAL_KEY = ("edit.semantic_deletion.approval", "CONFIRM")
BLOCK_UNLESS_EXPLICIT = "BLOCK_UNLESS_EXPLICIT"
RISK = "HIGH"
REPEAT_SIMILARITY = 0.85
MAX_CUTS = 200
MAX_QUOTE = 400
MAX_TERMS = 50
MAX_SENTENCE_TEXT = 300


class SemanticCutError(ValueError):
    """A cut that breaks semantic_delete@1: refused, never corrected."""


# ---- requirements ------------------------------------------------------------------------------------------------------
def _given(m: Dict[str, Requirement], key: str) -> Optional[Requirement]:
    r = m.get(key)
    return r if r is not None and r.provenance != "DEFAULT" else None


def _list(value: Any, key: str, sep: str) -> List[str]:
    if isinstance(value, (list, tuple)):
        items = [str(x) for x in value]
    elif isinstance(value, str):
        items = value.split(sep)
    else:
        raise EditRequirementError(f"{key} must be a list written with '{sep}' between the items, got {value!r}")
    out = [x.strip() for x in items if str(x).strip()]
    if not out or len(out) > MAX_TERMS or any(len(x) > MAX_QUOTE or any(ord(c) < 32 for c in x) for x in out):
        raise EditRequirementError(f"{key} needs 1..{MAX_TERMS} items of at most {MAX_QUOTE} printable characters")
    return out


def parse_semantic_requirements(m: Dict[str, Requirement]) -> Optional[Dict[str, Any]]:
    """→ {"kinds", "protect", "explicit", "explicit_provenance", "requirements"} when `edit.semantic_delete` is on, else None. A refinement
    without the switch, an unknown kind, or both this and `edit.word_cut` is refused (EditRequirementError)."""
    main = _given(m, KEY)
    refinements = [r for r in (_given(m, k) for k in REQUIREMENT_KEYS[1:]) if r is not None]
    if main is None or not _bool(main.value, KEY):
        if refinements:
            raise EditRequirementError(f"{refinements[0].key} is set but {KEY} is not: refusing an ambiguous request")
        return None
    from .word_cut import KEY as WORD_CUT_KEY
    wc = _given(m, WORD_CUT_KEY)
    if wc is not None and _bool(wc.value, WORD_CUT_KEY):
        raise EditRequirementError(f"{KEY} and {WORD_CUT_KEY} are two ways to name the words that go; set one of them")
    by = {r.key: r for r in refinements}
    out: Dict[str, Any] = {"kinds": list(KINDS), "protect": [], "explicit": [], "explicit_provenance": None, "requirements": [main] + refinements}
    if KINDS_KEY in by:
        kinds = [k.lower() for k in _list(by[KINDS_KEY].value, KINDS_KEY, ",")]
        bad = [k for k in kinds if k not in KINDS]
        if bad or len(set(kinds)) != len(kinds):
            raise EditRequirementError(f"{KINDS_KEY} takes {', '.join(KINDS)} (each once), got {by[KINDS_KEY].value!r}")
        out["kinds"] = kinds
    if PROTECT_KEY in by:
        out["protect"] = _list(by[PROTECT_KEY].value, PROTECT_KEY, ",")
    if EXPLICIT_KEY in by:
        out["explicit"] = _list(by[EXPLICIT_KEY].value, EXPLICIT_KEY, "|")
        out["explicit_provenance"] = by[EXPLICIT_KEY].provenance
    return out


def requested(user_requirements: Dict[str, Any]) -> bool:
    v = (user_requirements or {}).get(KEY)
    return v is not None and v is not False and not (isinstance(v, str) and v.strip().lower() in ("false", "no", "off", "0"))


def check_keys(user_requirements: Dict[str, Any]) -> None:
    """The `--set` gate: known keys, a switch, kinds from the vocabulary (before any analysis runs)."""
    given = {k: v for k, v in (user_requirements or {}).items() if k == KEY or k.startswith(KEY + ".")}
    if not given:
        return
    unknown = sorted(k for k in given if k not in REQUIREMENT_KEYS)
    if unknown:
        raise ValueError(f"unknown requirement key(s): {', '.join(unknown)}; {KEY}.* keys are {', '.join(REQUIREMENT_KEYS[1:])}")
    parse_semantic_requirements({k: Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in given.items()})


# ---- text --------------------------------------------------------------------------------------------------------------
def normalise(text: Any) -> str:
    """NFKC, case folded, every punctuation (P*), separator (Z*) and control / format (C*) character removed."""
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(c for c in s if unicodedata.category(c)[0] not in ("P", "Z", "C"))


def words_text(words: Sequence[Dict[str, Any]], a: int, b: int) -> str:
    return " ".join(str(words[i].get("text") or "").strip() for i in range(a, b + 1)).strip()


def quote_of(words: Sequence[Dict[str, Any]], a: int, b: int) -> str:
    """The words of a range as the transcript spells them, at most MAX_QUOTE characters."""
    t = words_text(words, a, b)
    return t if len(t) <= MAX_QUOTE else t[:MAX_QUOTE].rstrip() + "…"


def _sentences(segments: Sequence[Any]) -> List[List[Any]]:
    """[first_word, last_word, text] of every segment that carries numbered words (the numbering of word_cut.number_words)."""
    out: List[List[Any]] = []
    n = 0
    for seg in segments or []:
        if not isinstance(seg, dict) or not isinstance(seg.get("words"), list):
            continue
        k = len(seg["words"])
        if k:
            out.append([n, n + k - 1, str(seg.get("text") or "").strip()[:MAX_SENTENCE_TEXT]])
        n += k
    return out


# ---- PROTECTED spans (ARCHITECTURE_REVIEW §49) --------------------------------------------------------------------------
_UNIT_WORDS = {"mg", "mcg", "ug", "μg", "µg", "g", "kg", "ml", "l", "dl", "iu", "units", "unit", "mmol", "mol", "meq", "mmhg", "bpm", "percent", "%", "milligram", "milligrams",
               "gram", "grams", "microgram", "micrograms", "milliliter", "milliliters", "tablet", "tablets", "capsule", "capsules", "dose", "doses", "drops", "drop", "times",
               "錠", "カプセル", "滴", "包", "回", "日", "単位", "ミリ", "グラム", "ミリグラム", "ミリリットル", "パーセント"}
_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                 "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "half", "quarter", "point"}
_KANJI_NUM = re.compile(r"^[〇一二三四五六七八九十百千万]+(?:点[〇一二三四五六七八九]+)?(?:錠|回|日|個|本|人|歳|度|割|倍|パーセント|ミリグラム|グラム|ミリリットル|単位|カプセル)?$")
_DRUG_STEMS = ("mab", "nib", "tinib", "ciclib", "pril", "prilat", "sartan", "statin", "olol", "dipine", "azole", "cillin", "mycin", "micin", "floxacin", "vir", "gliptin",
               "glutide", "gliflozin", "parin", "setron", "prazole", "tidine", "oxetine", "triptan", "caine", "barbital", "azepam", "terol", "formin", "vudine", "cycline", "platin",
               "taxel", "rubicin", "tecan", "zumab", "ximab", "umab", "tide", "gatran", "xaban", "afil", "lukast", "sone", "olone", "thiazide", "semide", "pamil", "zepam", "zolam")
_DRUG_KANA = ("プリル", "サルタン", "スタチン", "ロール", "ジピン", "コナゾール", "シリン", "マイシン", "フロキサシン", "ビル", "マブ", "ニブ", "グリプチン", "グルチド", "ゾール", "メトホルミン")
_TITLES = {"dr", "prof", "professor", "mr", "mrs", "ms", "miss", "nurse", "doctor", "sir"}
_HONORIFICS = ("先生", "さん", "氏", "教授", "博士", "医師", "君", "様", "くん", "ちゃん")


def _is_number(tok: str) -> bool:
    t = unicodedata.normalize("NFKC", tok).strip().casefold().strip(".,;:!?()[]\"'")
    if not t:
        return False
    if any(unicodedata.category(c) == "Nd" for c in t):
        return True
    return t in _NUMBER_WORDS or bool(_KANJI_NUM.match(t))


def _is_unit(tok: str) -> bool:
    t = unicodedata.normalize("NFKC", tok).strip().casefold().strip(".,;:!?()[]\"'")
    return t in _UNIT_WORDS


def _is_drug(tok: str) -> bool:
    t = unicodedata.normalize("NFKC", tok).strip().strip(".,;:!?()[]\"'")
    low = t.casefold()
    if len(low) >= 6 and low.isalpha() and low.isascii() and any(low.endswith(s) for s in _DRUG_STEMS):
        return True
    return len(t) >= 4 and all("゠" <= c <= "ヿ" or c == "ー" for c in t) and any(t.endswith(s) for s in _DRUG_KANA)


def _name_spans(words: Sequence[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for i, w in enumerate(words):
        tok = str(w.get("text") or "").strip()
        bare = unicodedata.normalize("NFKC", tok).casefold().strip(".,;:!?()[]\"'")
        if bare in _TITLES and i + 1 < len(words):
            out.append((i, i + 1, "name"))
        elif any(tok.endswith(h) for h in _HONORIFICS) and len(tok) > max((len(h) for h in _HONORIFICS if tok.endswith(h)), default=0):
            out.append((i, i, "name"))
        elif tok in _HONORIFICS and i > 0:
            out.append((i - 1, i, "name"))
    return out


def _term_spans(words: Sequence[Dict[str, Any]], terms: Sequence[str]) -> List[Tuple[int, int, str]]:
    """The user's own terms: consecutive words whose normalised text, put together, is the normalised term (so a term without spaces matches a
    recogniser that split it into several words, and a phrase matches its words)."""
    out: List[Tuple[int, int, str]] = []
    toks = [normalise(w.get("text")) for w in words]
    for term in terms:
        want = normalise(term)
        if not want:
            continue
        for i in range(len(toks)):
            acc = ""
            for j in range(i, min(len(toks), i + 12)):
                acc += toks[j]
                if acc == want:
                    out.append((i, j, "term"))
                    break
                if not want.startswith(acc):
                    break
    return out


def protected_spans(words: Sequence[Dict[str, Any]], terms: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """The PROTECTED spans of a numbered transcript: [{first, last, kind (number | drug | name | term), text}] merged where they touch."""
    raw: List[Tuple[int, int, str]] = []
    n = len(words)
    i = 0
    while i < n:
        tok = str(words[i].get("text") or "")
        if _is_number(tok):
            j = i
            while j + 1 < n and (_is_number(str(words[j + 1].get("text") or "")) or _is_unit(str(words[j + 1].get("text") or ""))):
                j += 1
            raw.append((i, j, "number"))
            i = j + 1
            continue
        if _is_unit(tok) and i > 0 and _is_number(str(words[i - 1].get("text") or "")):
            raw.append((i - 1, i, "number"))
        elif _is_drug(tok):
            raw.append((i, i, "drug"))
        i += 1
    raw += _name_spans(words) + _term_spans(words, terms)
    out: List[Dict[str, Any]] = []
    for a, b, kind in sorted(raw):
        if out and a <= out[-1]["last"] + 1 and kind == out[-1]["kind"]:
            out[-1]["last"] = max(out[-1]["last"], b)
        else:
            out.append({"first": a, "last": b, "kind": kind})
    for s in out:
        s["text"] = quote_of(words, s["first"], s["last"])[:120]
    return out


def overlapping(spans: Sequence[Dict[str, Any]], a: int, b: int) -> List[Dict[str, Any]]:
    return [s for s in spans if s["first"] <= b and a <= s["last"]]


# ---- the rule ----------------------------------------------------------------------------------------------------------
def _range(r: Any, n: int, what: str) -> Tuple[int, int]:
    if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in r)):
        raise SemanticCutError(f"{what} {r!r} is not [first_index, last_index] of two whole numbers (word indices, never seconds)")
    a, b = int(r[0]), int(r[1])
    if a > b or a < 0 or b >= n:
        raise SemanticCutError(f"{what} [{a}, {b}] is reversed or outside the transcript's words 0..{n - 1}")
    return a, b


def check_cut(cut: Any, words: Sequence[Dict[str, Any]], kinds: Sequence[str]) -> Dict[str, Any]:
    """One AI cut → {first, last, kind, quote (the transcript's own words), ai_quote, repeat_of?, reason?} or SemanticCutError."""
    if not isinstance(cut, dict):
        raise SemanticCutError("a cut is an object {words, kind, quote}")
    extra = sorted(k for k in cut if k not in ("words", "kind", "quote", "repeat_of", "reason"))
    if extra:
        raise SemanticCutError(f"a cut names word ranges, a kind and the words it means; it carries {', '.join(extra)} (never times)")
    n = len(words)
    a, b = _range(cut.get("words"), n, "cut words")
    kind = cut.get("kind")
    if kind not in KINDS:
        raise SemanticCutError(f"kind {kind!r} is not one of {', '.join(KINDS)}")
    if kind not in kinds:
        raise SemanticCutError(f"kind {kind} is not asked for ({KINDS_KEY} allows {', '.join(kinds)})")
    ai_quote = cut.get("quote")
    if not isinstance(ai_quote, str) or not ai_quote.strip():
        raise SemanticCutError("a cut quotes the words it removes (quote)")
    if normalise(ai_quote) != normalise(words_text(words, a, b)):
        raise SemanticCutError(f"the quote {ai_quote[:80]!r} is not the words {a}-{b} ({quote_of(words, a, b)[:80]!r}): a cut is made on the words it numbers, never on a paraphrase")
    rec: Dict[str, Any] = {"first": a, "last": b, "kind": kind, "quote": quote_of(words, a, b), "ai_quote": ai_quote[:MAX_QUOTE]}
    if isinstance(cut.get("reason"), str):
        rec["reason"] = unicodedata.normalize("NFKC", cut["reason"]).strip()[:300]
    rep = cut.get("repeat_of")
    if kind == "repeated":
        if rep is None:
            raise SemanticCutError("a repeated cut names the earlier words it repeats (repeat_of)")
        c, d = _range(rep, n, "repeat_of")
        if d >= a:
            raise SemanticCutError(f"repeat_of [{c}, {d}] is not before the cut [{a}, {b}]: only a later repeat is cut")
        ratio = difflib.SequenceMatcher(None, normalise(words_text(words, c, d)), normalise(words_text(words, a, b)), autojunk=False).ratio()
        if ratio < REPEAT_SIMILARITY:
            raise SemanticCutError(f"the words {a}-{b} do not repeat the words {c}-{d} (similarity {ratio:.2f} < {REPEAT_SIMILARITY}): they are not the same sentence")
        rec["repeat_of"] = {"first": c, "last": d, "quote": quote_of(words, c, d), "similarity": round(ratio, 3)}
    elif rep is not None:
        raise SemanticCutError(f"repeat_of belongs to a repeated cut, not to {kind}")
    return rec


def explicit_match(quote: str, phrases: Sequence[str]) -> Optional[str]:
    """The user's phrase this cut contains (the words they asked to have removed are inside the cut), or None."""
    q = normalise(quote)
    for p in phrases:
        n = normalise(p)
        if n and n in q:
            return p
    return None


def recommendation_cuts(params: Any) -> List[Any]:
    if not isinstance(params, dict) or set(params) != {"cuts"} or not isinstance(params["cuts"], list) or not params["cuts"]:
        raise SemanticCutError("params must be {cuts: [{words, kind, quote}, ...]} and nothing else")
    if len(params["cuts"]) > MAX_CUTS:
        raise SemanticCutError(f"{len(params['cuts'])} cuts: at most {MAX_CUTS} in one recommendation")
    return params["cuts"]


# ---- AI context --------------------------------------------------------------------------------------------------------
def ai_context(analysis: Any, kinds: Sequence[str] = KINDS) -> Dict[str, Any]:
    """What the AI reads to name cuts: per transcript with word timings, its sentences [first_word, last_word, text] and its words [index, text]."""
    out: List[Dict[str, Any]] = []
    for o in getattr(analysis, "observations", []) or []:
        if o.kind != "transcript":
            continue
        try:
            words, src = word_index_of(o.data or {})
        except WordRangeError:
            continue
        if not words:
            continue
        rec = {"asset_id": o.asset_id, "transcript_id": o.id, "word_count": len(words), "index_source": src,
               "sentences": _sentences((o.data or {}).get("segments") or []), "words": [[w["index"], w["text"]] for w in words[:MAX_CONTEXT_WORDS]]}
        if len(words) > MAX_CONTEXT_WORDS:
            rec["truncated_after"] = MAX_CONTEXT_WORDS
        out.append(rec)
    return {"semantic_delete": {"intent": AI_INTENT, "rule": RULE_VERSION, "kinds": list(kinds), "transcripts": out,
                                "params": {"cuts": [{"words": ["<first index>", "<last index>"], "kind": "|".join(KINDS), "quote": "<the words, as written>",
                                                     "repeat_of": ["<first index>", "<last index>"]}]},
                                "instructions": ("For intent semantic_delete give params {cuts: [...]}: each cut removes words whose meaning does not belong in the "
                                                 "edit. kind off_topic: the speaker leaves the subject; repeated: the same sentence said again (give repeat_of, the "
                                                 "earlier words, and cut the later ones); flubbed: a false start or a slip the speaker corrects. words is the inclusive "
                                                 "[first_index, last_index] of the 0-based word numbers in transcripts[].words; quote is exactly those words. Never give "
                                                 "seconds. Never cut numbers, doses, drug names or people's names unless the user asked for those words. "
                                                 "Cite the transcript_id in evidence. One semantic_delete recommendation per asset.")}}


# ---- decision ----------------------------------------------------------------------------------------------------------
def _relax(resolved: Dict[str, Any], phrase: str) -> Dict[str, Any]:
    """BLOCK_UNLESS_EXPLICIT with an instruction naming these words: CONFIRM (the instruction is not the confirmation: a person still confirms)."""
    out = dict(resolved, approval="CONFIRM", notes=list(resolved.get("notes") or []))
    out["notes"].append(f"BLOCK_UNLESS_EXPLICIT → CONFIRM: the user asked to remove {phrase!r} ({EXPLICIT_KEY}); a person still confirms")
    return out


def decide_semantic_delete(eng: Any, m: Dict[str, Requirement], analysis: Any, inferences: List[Any], approval_for: Any, ai_prefix: str) -> Optional[Dict[str, Any]]:
    """`edit.semantic_delete` + the AI's `semantic_delete` recommendations → one `words.cut` decision per cut: TRANSFORM (CONFIRM at least, the
    profile's policy on top, BLOCK for a cut the conference profile only allows on request) or KEEP with the reason the cut was refused.
    Without any recommendation, one KEEP record says nothing is cut yet. Returns the parsed requirement (None when not asked for)."""
    req = parse_semantic_requirements(m)
    if req is None:
        return None
    reqs, req_ids = req["requirements"], [r.id for r in req["requirements"]]
    recs = [i for i in inferences if i.kind == ai_prefix + AI_INTENT]
    base_common = {"rule": RULE_VERSION, "kinds": req["kinds"]}
    if not recs:
        eng.decide(subject=SUBJECT, type="KEEP", decision="keep every word: no AI semantic-deletion recommendation",
                   reason=f"{KEY} asks the AI to name off-topic, repeated and flubbed words; no recommendation was given (no provider, the provider failed, or the host has not "
                          "answered the brief yet: revise with --ai-recommendations), so nothing is cut",
                   confidence=1.0, evidence=req_ids, risk="LOW", approval="AUTO", provenance="USER", params={"asset_id": None, **base_common}, requirements=reqs)
        return req
    # the user's own words only: a value that came from a brief, a preference or the AI is not an instruction to remove anything
    explicit, explicit_note = list(req["explicit"]), None
    if explicit and req["explicit_provenance"] != "USER":
        explicit, explicit_note = [], f"{EXPLICIT_KEY} came from {req['explicit_provenance']}, not from the user: it is not an instruction and is ignored"
    by_asset: Dict[str, List[Any]] = {}
    for inf in recs:
        by_asset.setdefault(inf.asset_id, []).append(inf)
    durations = {a.id: (a.technical or {}).get("duration") for a in analysis.assets}
    for asset_id in sorted(by_asset):
        infs = by_asset[asset_id]
        tr = _transcript_of(analysis, asset_id)
        ev = [i.id for i in infs] + req_ids + ([tr.id] if tr is not None else [])
        base = {"asset_id": asset_id, **base_common, **({"transcript_id": tr.id} if tr is not None else {})}

        def keep(why: str, cut: Optional[Dict[str, Any]] = None, **more: Any) -> None:
            eng.decide(subject=SUBJECT, type="KEEP", decision=f"keep {asset_id} as it is: " + (f"the cut {cut['first']}-{cut['last']} was refused" if cut else "the AI's cuts were refused"),
                       reason=f"refused ({RULE_VERSION}): {why}; cuts are never corrected, so nothing is cut" + (f" ({explicit_note})" if explicit_note else ""),
                       confidence=1.0, evidence=ev, risk="LOW", approval="AUTO", provenance="AI_GENERATED", requirements=reqs,
                       params=_scrub({**base, "refused": why, **({"semantic": {"first": cut["first"], "last": cut["last"], "kind": cut["kind"], "quote": cut["quote"]}} if cut else {}), **more}))

        if len(infs) > 1:
            keep(f"{len(infs)} semantic_delete recommendations for {asset_id}: which one is meant is not guessed")
            continue
        if tr is None:
            keep(f"no transcript of {asset_id} with word timings: word ranges cannot be converted")
            continue
        if any(d.subject == PICK_SUBJECT and d.params.get("asset_id") == asset_id and d.type == "TRANSFORM" for d in eng.decisions):
            keep(f"{asset_id} is a take of a take assembly (edit.takes), whose join crossfades cut the audio from the pick's own span: a cut inside it is not supported")
            continue
        inf = infs[0]
        try:
            words, index_source = word_index_of(tr.data or {})
            cuts = recommendation_cuts((inf.data or {}).get("params"))
        except (WordRangeError, SemanticCutError) as e:
            keep(str(e), ai_params=(inf.data or {}).get("params"))
            continue
        duration = durations.get(asset_id)
        duration = duration if duration is not None else (tr.data or {}).get("duration")
        untimed = untimed_speech((tr.data or {}).get("segments") or [])
        spans = protected_spans(words, req["protect"])
        taken: List[Tuple[int, int]] = []
        for raw in cuts:
            try:
                cut = check_cut(raw, words, req["kinds"])
            except SemanticCutError as e:
                keep(str(e), ai_cut=_scrub(raw) if isinstance(raw, dict) else None)
                continue
            a, b = cut["first"], cut["last"]
            if len(words) > MAX_CONTEXT_WORDS and b >= MAX_CONTEXT_WORDS:
                keep(f"the AI was shown only words 0..{MAX_CONTEXT_WORDS - 1} of {len(words)}: a cut past them would decide about words it did not see", cut)
                continue
            if any(a <= y and x <= b for x, y in taken):
                keep(f"the words {a}-{b} overlap another cut of this recommendation", cut)
                continue
            hit = overlapping(spans, a, b)
            phrase = explicit_match(cut["quote"], explicit)
            cut_protected = [{k: s[k] for k in ("first", "last", "kind", "text")} for s in hit]
            if hit and phrase is None:
                keep("the words " + f"{a}-{b} contain protected words ({'; '.join(s['kind'] + ' ' + repr(s['text']) for s in hit[:4])}): "
                     f"never cut without an explicit request ({EXPLICIT_KEY} names the words)", cut, protected=cut_protected)
                continue
            try:
                derived = derive_ranges(words, [[a, b]], "cut", duration, PRE_ROLL_DEFAULT, POST_ROLL_DEFAULT, untimed=untimed)
                window = _kept_window(eng.decisions, asset_id, derived["duration"])
                if window is not None and not any(k[0] < window[1] - 1e-6 and window[0] + 1e-6 < k[1] for k in derived["keep"]):
                    raise WordRangeError(f"the words kept ({derived['keep']}) lie outside the range the other cuts keep ({window[0]}..{window[1]}s): nothing would be left")
            except WordRangeError as e:
                keep(str(e), cut)
                continue
            taken.append((a, b))
            resolved = approval_for(SUBJECT, floor="CONFIRM", keys={SUBJECT: APPROVAL_KEY})
            if resolved["approval"] == "BLOCK" and str(resolved["setting"]["value"]).upper() == BLOCK_UNLESS_EXPLICIT and phrase is not None:
                resolved = _relax(resolved, phrase)
            sem = {"kind": cut["kind"], "quote": cut["quote"], "ai_quote": cut["ai_quote"], "first": a, "last": b, "protected": cut_protected, "explicit": phrase,
                   **({"repeat_of": cut["repeat_of"]} if "repeat_of" in cut else {}), **({"reason": cut["reason"]} if "reason" in cut else {})}
            tag = {"off_topic": "off topic", "repeated": "said again", "flubbed": "flubbed"}[cut["kind"]]
            eng.decide(subject=SUBJECT, type="TRANSFORM",
                       decision=f"cut “{cut['quote'][:80]}” ({tag}) from {asset_id} (words {a}-{b})",
                       reason=f"{inf.statement}; the AI named words {a}-{b} as {tag} ({inf.data.get('provider')}/{inf.data.get('model')}) and the agent checked the quote against "
                              f"the transcript ({RULE_VERSION}); the seconds come from {derived['rule']}: {sum(e - s for s, e in derived['remove']):.3f}s removed; "
                              + ("this cut contains protected words and was asked for explicitly; " if hit else "")
                              + "removing speech an AI chose always needs confirmation" + (f" ({explicit_note})" if explicit_note else ""),
                       confidence=inf.confidence, evidence=ev, risk=RISK, approval=resolved, provenance="AI_GENERATED",
                       params={**base, "index_source": index_source, "inference_id": inf.id, "suppress_key": f"{a}-{b}", "semantic": sem, **derived}, requirements=reqs)
    return req


# ---- validation --------------------------------------------------------------------------------------------------------
def check_semantic_cuts(doc: Dict[str, Any]) -> List[str]:
    """IR check: every `words.cut` decision that carries a `semantic` record has its quote (and its repeated words) in the recorded transcript,
    its protected spans as the rule measures them, and is not a protected cut made without the user's instruction or below CONFIRM."""
    errs: List[str] = []
    obs = {o.get("id"): o for o in (doc.get("analysis") or {}).get("observations") or []}
    reqs = {r.get("key"): r for r in doc.get("requirements") or []}
    protect = []
    if PROTECT_KEY in reqs:
        try:
            protect = _list(reqs[PROTECT_KEY].get("value"), PROTECT_KEY, ",")
        except EditRequirementError:
            protect = []
    user_phrases: List[str] = []
    if EXPLICIT_KEY in reqs and reqs[EXPLICIT_KEY].get("provenance") == "USER":
        try:
            user_phrases = _list(reqs[EXPLICIT_KEY].get("value"), EXPLICIT_KEY, "|")
        except EditRequirementError:
            user_phrases = []
    for d in doc.get("decisions") or []:
        p = d.get("params") or {}
        sem = p.get("semantic")
        if d.get("subject") != SUBJECT or d.get("type") != "TRANSFORM" or not isinstance(sem, dict):
            continue
        if p.get("rule") is None or p.get("transcript_id") is None:
            continue
        tr = obs.get(p.get("transcript_id"))
        if tr is None or tr.get("kind") != "transcript":
            errs.append(f"decision {d['id']}: transcript {p.get('transcript_id')!r} is not recorded")
            continue
        try:
            words, _ = word_index_of(tr.get("data") or {})
            a, b = _range([sem.get("first"), sem.get("last")], len(words), "semantic cut")
        except (WordRangeError, SemanticCutError) as e:
            errs.append(f"decision {d['id']}: recorded semantic cut is refused by {RULE_VERSION}: {e}")
            continue
        if quote_of(words, a, b) != sem.get("quote") or normalise(sem.get("ai_quote")) != normalise(words_text(words, a, b)):
            errs.append(f"decision {d['id']}: the recorded quote is not the words {a}-{b} of the recorded transcript")
        if p.get("word_ranges") != [[a, b]]:
            errs.append(f"decision {d['id']}: the cut's word ranges {p.get('word_ranges')} are not the semantic cut [{a}, {b}]")
        want = [{k: s[k] for k in ("first", "last", "kind", "text")} for s in overlapping(protected_spans(words, protect), a, b)]
        if want != (sem.get("protected") or []):
            errs.append(f"decision {d['id']}: the protected words of {a}-{b} are {want}, the decision records {sem.get('protected')}")
        if want and not (sem.get("explicit") and explicit_match(sem.get("quote") or "", user_phrases) == sem.get("explicit")):
            errs.append(f"decision {d['id']}: the words {a}-{b} contain protected words and no instruction of the user's names them: never cut without an explicit request")
        if d.get("approval") == "AUTO":
            errs.append(f"decision {d['id']}: a semantic cut is CONFIRM at least, not AUTO")
        if sem.get("kind") == "repeated":
            rp = sem.get("repeat_of") or {}
            try:
                c, e = _range([rp.get("first"), rp.get("last")], len(words), "repeat_of")
            except SemanticCutError as ex:
                errs.append(f"decision {d['id']}: {ex}")
                continue
            if e >= a or quote_of(words, c, e) != rp.get("quote"):
                errs.append(f"decision {d['id']}: the repeated words {c}-{e} are not an earlier part of the recorded transcript")
    return errs
