"""The English model layer of Précis (0.4.6, round 3 of the English engine, lane "ner").

On an English text (the masker's language decision), Précis runs a small set of GLiNER models chosen for English
personal data, the *members*, next to the rules. The default set (``MEMBERS``):

- ``knowledgator_base``: ``knowledgator/gliner-pii-base-v1.0`` at revision 61726e0a (Apache-2.0; GLiNER span level,
  DeBERTa-v3-small encoder), with the prompt of the large PII model of the same authors;
- ``urchade_noplace``: ``urchade/gliner_multi_pii-v1`` at revision 1fcf13e8 (Apache-2.0; GLiNER span level,
  mDeBERTa-v3-base encoder, its tokenizer from ``microsoft/mdeberta-v3-base`` at a0484667, MIT), the weights of the
  bare rival run of the English bench, with a prompt of 17 plain personal-data labels of its training set (no
  "postal code", no "city"). The prompt was chosen among four plain prompts on a split of rows that no report
  scores (review fix N15, data card NER_N15_SPLIT_CARD.txt).

``CANDIDATES`` also holds ``knowledgator`` (``knowledgator/gliner-pii-large-v1.0`` at f847f54f, Apache-2.0, token
level, DeBERTa-v3-large: the weights of its bare rival run), measured and kept out of the default set for its cost.
Each member has its own label prompt (model label -> Shield kind), its own minimum scores per kind (and per label),
and reads the text in word windows that fit the encoder (256 words, 48 words of overlap, shortened when the prompt
and the words need more than 512 encoder tokens), in batches, one pass per window. A find is kept once: from the
window whose middle part holds its start.

The ensemble rule (:class:`Combine`): finds of the members that overlap and name the same kind of data are one
candidate. A candidate is kept when one member is sure enough alone (its "solo" score) or when two members find it
(each at least its "vote" score). The kept span is the one of the member with the best score, grown over the finds
of the same kind that overlap it. A value of a kept label shaped like an identity number is read as one whatever
that label says. Two kept candidates that still overlap: the one with more votes, then the better score, keeps its
range, and the other keeps the rest of its own; a candidate with another in its middle, or whose rest would be too
short to be masked alone, stays whole (``_no_overlaps``). The rule reads the real text; the members read a view of it
(``model_view``). Every candidate carries its votes: the merge (``merge.merge_ner``) turns two votes into the second signal
``vote``, so a name two models agree on is a confirmed find, masked at every mention (the masker's variants), and the
guards of the merge (protected legal text, courts and public bodies, rules win on kind, one-word names, ordinary
English words) run on top as for every model find.

Everything stays local and optional: no model files, or ``RAGBASE_SHIELD_NER_EN=off``, gives ``load_ensemble() is
None`` and the English text gets the multilingual model of Précis (``ner.load_backend``) as before. French text
never reaches this module (the masker calls it under ``lang == "en"`` only), so French output does not change.
No text is logged here: log lines carry counts and member names only.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional, Sequence

from . import ner as nr

log = logging.getLogger(__name__)

__all__ = ["MemberSpan", "EnSpan", "Member", "Combine", "MEMBERS", "COMBINE", "MERGE_KW", "english_setting",
           "member_keys", "active_members", "LOCAL_MODELS", "LOCAL_VARIANTS",
           "installed", "load_ensemble", "unload", "Ensemble", "GlinerMember", "word_windows", "combine",
           "model_view",
           "status_lines"]


class MemberSpan(NamedTuple):
    """One find of one member in text offsets: the model's label and score."""
    start: int
    end: int
    label: str
    score: float


class EnSpan(NamedTuple):
    """One kept candidate of the ensemble: ``votes`` = the members that found it."""
    start: int
    end: int
    kind: str
    label: str
    score: float
    votes: frozenset


# ---------------------------------------------------------------------------
# Members: prompts, kinds, scores
# ---------------------------------------------------------------------------

#: Kinds a member label may name. ``PLACE`` (a town, a region, a country alone) is never masked by itself: it only
#: lets an address of another member or of the rules grow over the town that touches it (``Combine.place_join``).
EN_KINDS = ("PERSON", "ORG", "ADDRESS", "EMAIL", "PHONE", "ID_CODE", "ACCOUNT_NUMBER", "USERNAME", "BIRTHDATE",
            "PLACE")


@dataclass(frozen=True)
class Member:
    """One model of the English set. ``labels``: prompt label -> Shield kind (``""`` = asked, never kept), in prompt
    order. ``solo`` / ``vote``: per kind, the minimum score of a find kept by this member alone, and of a find that
    counts as a vote with another member. ``floor`` is the threshold given to the model (at most the smallest of
    the scores above)."""
    key: str
    labels: tuple
    solo: tuple
    vote: tuple
    floor: float = 0.3
    words: int = 256
    overlap: int = 48
    max_tokens: int = 512
    batch: int = 8
    label_solo: tuple = ()   # prompt label -> solo score, over the kind's value
    label_vote: tuple = ()   # prompt label -> vote score, over the kind's value
    model: str = ""          # the ner.MODELS key of the weights ("" = ``key``): one model may serve two prompts

    @property
    def model_key(self) -> str:
        return self.model or self.key

    def label_kinds(self) -> dict[str, str]:
        return dict(self.labels)

    def solo_min(self, kind: str, label: str = "") -> float:
        if label and self.label_solo:
            v = dict(self.label_solo).get(label)
            if v is not None:
                return float(v)
        return dict(self.solo).get(kind, 2.0)

    def vote_min(self, kind: str, label: str = "") -> float:
        if label and self.label_vote:
            v = dict(self.label_vote).get(label)
            if v is not None:
                return float(v)
        return dict(self.vote).get(kind, 2.0)


# knowledgator/gliner-pii-large-v1.0: the card's "Comprehensive PII Detection" lists, in card order (the bare
# rival's prompt), then three labels the card does not list: "organization" (the card lists only medical
# facilities; the model was trained on a general label set, unie_ner1), "id card number" and "tax number". Labels of
# health data, money, age, gender and marital status are asked so that they compete with the personal-data labels,
# and dropped ("").
_K_LABELS = (
    ("name", "PERSON"), ("first name", "PERSON"), ("last name", "PERSON"), ("name medical professional", "PERSON"),
    ("dob", "BIRTHDATE"), ("age", ""), ("gender", ""), ("marital status", ""),
    ("email address", "EMAIL"), ("phone number", "PHONE"), ("ip address", "ID_CODE"), ("url", ""),
    ("location address", "ADDRESS"), ("location street", "ADDRESS"), ("location city", "PLACE"),
    ("location state", "PLACE"), ("location country", "PLACE"), ("location zip", "ADDRESS"),
    ("account number", "ACCOUNT_NUMBER"), ("bank account", "ACCOUNT_NUMBER"), ("routing number", "ACCOUNT_NUMBER"),
    ("credit card", "ID_CODE"), ("credit card expiration", ""), ("cvv", ""), ("ssn", "ID_CODE"), ("money", ""),
    ("condition", ""), ("medical process", ""), ("drug", ""), ("dose", ""), ("blood type", ""), ("injury", ""),
    ("organization medical facility", "ORG"), ("healthcare number", "ID_CODE"), ("medical code", ""),
    ("passport number", "ID_CODE"), ("driver license", "ID_CODE"), ("username", "USERNAME"), ("password", ""),
    ("vehicle id", "ID_CODE"), ("organization", "ORG"), ("id card number", "ID_CODE"), ("tax number", "ID_CODE"),
)
# urchade/gliner_multi_pii-v1: the entity types its card says it was trained on (synthetic-pii-ner-mistral-v1),
# with the three name labels of the card example ("person", "company", "full address"); "city" lets an address
# grow over its town.
_U_LABELS = (
    ("person", "PERSON"), ("organization", "ORG"), ("company", "ORG"), ("full address", "ADDRESS"),
    ("postal code", "ADDRESS"), ("email", "EMAIL"), ("phone number", "PHONE"), ("passport number", "ID_CODE"),
    ("identity card number", "ID_CODE"), ("social security number", "ID_CODE"),
    ("tax identification number", "ID_CODE"), ("driver licence", "ID_CODE"), ("credit card number", "ID_CODE"),
    ("bank account number", "ACCOUNT_NUMBER"), ("username", "USERNAME"), ("ip address", "ID_CODE"),
    ("license plate number", "ID_CODE"), ("date of birth", "BIRTHDATE"), ("city", "PLACE"),
)

_K_SOLO = (("PERSON", 0.5), ("ORG", 0.6), ("ADDRESS", 0.5), ("EMAIL", 0.5), ("PHONE", 0.5), ("ID_CODE", 0.6),
           ("ACCOUNT_NUMBER", 0.6), ("USERNAME", 0.6), ("BIRTHDATE", 0.6), ("PLACE", 0.5))
_K_VOTE = (("PERSON", 0.3), ("ORG", 0.4), ("ADDRESS", 0.3), ("EMAIL", 0.3), ("PHONE", 0.3), ("ID_CODE", 0.4),
           ("ACCOUNT_NUMBER", 0.4), ("USERNAME", 0.4), ("BIRTHDATE", 0.4), ("PLACE", 0.3))
# The scores of urchade were tuned on the development sets of round 3 (tab_dev, pii1m_dev, privacybench and
# holdout_en subsets) with the old demo prompt: companies from 0.5, addresses from 0.45, identity numbers from 0.35
# (0.3 as a vote). They were checked again for the plain prompt of the review fix N15 on the split that no report
# scores (data card NER_N15_SPLIT_CARD.txt, section 7): one score changed at a time over a grid, the whole engine in
# Précis. No value moved the split by more than 0.02 F1 or masked one more item, so by the rule of the card the
# values stay. ORG and PLACE were not checked (the split holds no company, the prompt asks no place).
_U_SOLO = (("PERSON", 0.6), ("ORG", 0.5), ("ADDRESS", 0.45), ("EMAIL", 0.6), ("PHONE", 0.6), ("ID_CODE", 0.35),
           ("ACCOUNT_NUMBER", 0.55), ("USERNAME", 0.7), ("BIRTHDATE", 0.7), ("PLACE", 0.5))
_U_VOTE = (("PERSON", 0.3), ("ORG", 0.4), ("ADDRESS", 0.3), ("EMAIL", 0.3), ("PHONE", 0.3), ("ID_CODE", 0.3),
           ("ACCOUNT_NUMBER", 0.4), ("USERNAME", 0.4), ("BIRTHDATE", 0.4), ("PLACE", 0.3))

#: Every member the English set knows. ``knowledgator`` (the large PII model), ``urchade_card`` (urchade with the
#: example prompt of its card) and ``urchade_v3`` (that prompt and four more labels, the default before the review
#: fix N15) were measured and are not in the default set; ``knowledgator_base`` reads the
#: prompt and the scores of its large sibling.
CANDIDATES: dict[str, Member] = {
    "knowledgator": Member(key="knowledgator", labels=_K_LABELS, floor=0.3, solo=_K_SOLO, vote=_K_VOTE),
    "knowledgator_base": Member(key="knowledgator_base", labels=_K_LABELS, floor=0.3, solo=_K_SOLO, vote=_K_VOTE),
    "urchade": Member(key="urchade", labels=_U_LABELS, floor=0.3, solo=_U_SOLO, vote=_U_VOTE),
}
CANDIDATES["urchade_card"] = Member(**{**CANDIDATES["urchade"].__dict__, "key": "urchade_card", "model": "urchade",
                                       "labels": (("work", ""), ("booking number", "ID_CODE"),
                                                  ("personally identifiable information", ""),
                                                  ("driver licence", "ID_CODE"), ("person", "PERSON"), ("book", ""),
                                                  ("full address", "ADDRESS"), ("company", "ORG"), ("actor", "PERSON"),
                                                  ("character", "PERSON"), ("email", "EMAIL"),
                                                  ("passport number", "ID_CODE"), ("Social Security Number", "ID_CODE"),
                                                  ("phone number", "PHONE"))})

# urchade with the example prompt of its card, then "organization" (companies of other kinds, parties, NGOs) and three
# identity numbers of its training set; no "postal code" or "city" (they cut the continental addresses of EU texts in
# pieces that the "full address" label reads whole)
CANDIDATES["urchade_v3"] = Member(**{**CANDIDATES["urchade_card"].__dict__, "key": "urchade_v3",
                                     "labels": CANDIDATES["urchade_card"].labels + (
                                         ("organization", "ORG"), ("identity card number", "ID_CODE"),
                                         ("credit card number", "ID_CODE"), ("tax identification number", "ID_CODE"))})

# Review fix (N15): prompts of plain personal-data labels only, every label one of the entity types the card of the
# model lists for its training set. No label of the card's demo sentence (work, book, actor, character, booking
# number). ``urchade`` above is the full plain prompt; the three below are its variants. The default member was chosen
# among these four on a split of 1,000 rows that no report scores (data card NER_N15_SPLIT_CARD.txt): the whole
# engine in Précis, best F1, then fewest items left readable. ``urchade_noplace`` won (no "postal code", no "city").
_U_PLAIN = tuple(x for x in _U_LABELS if x[0] not in ("postal code", "city"))
CANDIDATES["urchade_noplace"] = Member(**{**CANDIDATES["urchade"].__dict__, "key": "urchade_noplace",
                                          "model": "urchade", "labels": _U_PLAIN})
CANDIDATES["urchade_zip"] = Member(**{**CANDIDATES["urchade"].__dict__, "key": "urchade_zip", "model": "urchade",
                                      "labels": tuple(x for x in _U_LABELS if x[0] != "city")})
CANDIDATES["urchade_short"] = Member(**{**CANDIDATES["urchade"].__dict__, "key": "urchade_short", "model": "urchade",
                                        "labels": tuple(x for x in _U_PLAIN if x[0] not in (
                                            "bank account number", "username", "ip address", "license plate number",
                                            "date of birth"))})

#: 0.4.6 (round 3, fine-tune): local models, never downloaded and not published: stage 1 of the fine-tune of a member
#: of the set. Its spec lives here, not in ``ner.MODELS``, so ``ner download`` and ``ner status`` never offer it.
#: Stage 2 (``knowledgator_base_ft2``) is published and lives in ``ner.MODELS`` (0.4.5): ``ner download`` fetches it.
LOCAL_MODELS: dict[str, "nr.ModelSpec"] = {
    "knowledgator_base_ft": nr.ModelSpec(
        key="knowledgator_base_ft", repo="ragbase-local/gliner-pii-base-ft-r3", package="gliner",
        licence="Apache-2.0 (base model); fine-tuned on openpii-1m rows, CC BY 4.0, Ai4Privacy / Ai Suisse SA",
        size_mb=640, weights=("pytorch_model.bin",), config=("gliner_config.json",),
        revision="6d9a8bae466f24c50d32b70470de0cbdd20de6eb",  # first 40 hex of the SHA-256 of the weights
        licence_page="local fine-tune of knowledgator/gliner-pii-base-v1.0 at 61726e0a; data card "
                     "en_bench/dev/notes/round3/NER_FT_DATA_CARD.txt"),
}
# Stage 2 of the fine-tune (the stage 1 weights, one more epoch on 10,000 new rows, data card version 2) is
# ``ner.MODELS["knowledgator_base_ft2"]``: the same repository name and revision as the measured snapshot.
# The fine-tuned knowledgator_base: the same prompt and scores as its base, other weights
CANDIDATES["knowledgator_ft"] = Member(**{**CANDIDATES["knowledgator_base"].__dict__, "key": "knowledgator_ft",
                                          "model": "knowledgator_base_ft"})
CANDIDATES["knowledgator_ft2"] = Member(**{**CANDIDATES["knowledgator_base"].__dict__, "key": "knowledgator_ft2",
                                           "model": "knowledgator_base_ft2"})
#: A variant takes the place of its base member when its snapshot is on disk (``active_members``), the first one on
#: disk in this order; ``RAGBASE_SHIELD_NER_EN_LOCAL=off`` keeps the base member. ``ner download`` fetches
#: knowledgator_ft2 (0.4.5), so the default English set is knowledgator_ft2 + urchade_noplace.
LOCAL_VARIANTS: dict[str, tuple[str, ...]] = {"knowledgator_base": ("knowledgator_ft2", "knowledgator_ft")}

#: The English set of Précis: the small PII model of knowledgator (round 3 choice, see NER_REPORT) and urchade with
#: a prompt of plain personal-data labels (``urchade_noplace``, review fix N15). The large PII model scores more on
#: the PII rows but costs several times the time of the small one per window.
MEMBERS: tuple[Member, ...] = (CANDIDATES["knowledgator_base"], CANDIDATES["urchade_noplace"])


@dataclass(frozen=True)
class Combine:
    """The ensemble rule. ``agree``: kinds that count as the same data for a vote (a person read as a company by
    one member and as a person by the other is still one name). ``place_join``: a PLACE find that touches an
    ADDRESS find (a comma or a space between) joins it. ``id_shape``: a find of a kept label whose text has the
    shape of an identity number (``id_shaped``) is read as ID_CODE, with the ID_CODE scores of its member (the
    models often name the right value with the wrong identifier label: a passport read as a phone number). A find
    of a dropped label (kind ``""``: money, a medical code, a url) is never a candidate, whatever its shape. The
    number kinds agree too: an account number that the other member reads as an identity number, or an identity
    number read as a telephone number, is one value with two votes."""
    agree: tuple = (("PERSON", "ORG"), ("ID_CODE", "ACCOUNT_NUMBER"), ("PHONE", "ID_CODE"))
    place_join: bool = True
    min_votes: int = 2
    id_shape: bool = True


_ID_DIGIT_GROUPS_RE = re.compile(r"\d{2,}(?:[ .\-]\d{2,}){0,5}")
_ID_ALNUM_RE = re.compile(r"[A-Z0-9]{2,}(?:[.\-][A-Z0-9]{1,}){0,4}")
_DATE_LIKE_RE = re.compile(r"^(\d{1,4})[./\-](\d{1,2})[./\-](\d{1,4})$")


def _date_like(v: str) -> bool:
    m = _DATE_LIKE_RE.match(v)
    if m is None:
        return False
    a, b, c = (int(x) for x in m.groups())
    if len(m.group(1)) == 4:
        return 1 <= b <= 12 and 1 <= c <= 31
    return len(m.group(3)) in (2, 4) and 1 <= a <= 31 and 1 <= b <= 31 and (a <= 12 or b <= 12)


def id_shaped(value: str) -> bool:
    """True when ``value`` looks like an identity, card or account number: 8 to 25 characters of digits in groups
    (at least 8 digits), or one capital-and-digit code of 6 to 20 characters with at least 2 letters and 2 digits
    ("GL6436566", "7YKNHT4PDA"). A date or a year never is."""
    v = value.strip()
    if not 6 <= len(v) <= 25 or _date_like(v):
        return False
    digits = sum(c.isdigit() for c in v)
    if _ID_DIGIT_GROUPS_RE.fullmatch(v):
        return digits >= 8
    if _ID_ALNUM_RE.fullmatch(v) and len(v) <= 20:
        letters = sum(c.isalpha() for c in v)
        return letters >= 2 and digits >= 2
    return False


COMBINE = Combine()

#: Options of ``merge.merge_ner`` for the finds of the English set (the guards of the merge run on top of the
#: ensemble rule): a one-word person that two members found passes at ``vote_one_word_min`` without a context cue
#: (an ordinary English word still needs one).
MERGE_KW: dict = {"vote_one_word_min": 0.6, "sure_min": 0.9, "one_word_sure_min": 0.9}


# ---------------------------------------------------------------------------
# Settings and installed check (cheap: nothing imported or loaded)
# ---------------------------------------------------------------------------


def english_setting() -> str:
    """RAGBASE_SHIELD_NER_EN: "auto" (default: the English set when its models are cached) or "off" (the
    multilingual model of Précis reads English text too)."""
    v = os.environ.get("RAGBASE_SHIELD_NER_EN", "auto").strip().lower()
    return "off" if v in ("0", "off", "false", "no") else "auto"


def local_variants_setting() -> str:
    """``RAGBASE_SHIELD_NER_EN_LOCAL``: ``off`` keeps the base members even when a local variant is on disk."""
    v = os.environ.get("RAGBASE_SHIELD_NER_EN_LOCAL", "auto").strip().lower()
    return "off" if v in ("0", "off", "false", "no") else "auto"


def active_members() -> tuple[Member, ...]:
    """The members that run: ``MEMBERS``, each replaced by its local variant (``LOCAL_VARIANTS``) when the variant's
    snapshot is on disk at its pinned revision and the local variants are not off."""
    if local_variants_setting() == "off":
        return tuple(MEMBERS)
    out = []
    for m in MEMBERS:
        chosen = m
        for key in LOCAL_VARIANTS.get(m.key, ()):
            v = CANDIDATES.get(key)
            if v is not None and _snapshot(v.model_key) is not None:
                chosen = v
                break
        out.append(chosen)
    return tuple(out)


def member_keys() -> tuple[str, ...]:
    return tuple(m.key for m in active_members())


def _snapshot(key: str) -> Optional[Path]:
    """The cached snapshot of a member at its pinned revision (another revision is not used: the English set runs
    the weights that were measured)."""
    spec = nr.MODELS.get(key) or LOCAL_MODELS.get(key)
    if spec is None:
        return None
    return nr.snapshot_dir(spec, pinned_only=True)


def installed() -> bool:
    """True when English Précis can run its set: NER not off, the English set not off, the ``gliner`` package
    importable and every member cached at its pinned revision."""
    if nr.ner_setting() == "off" or english_setting() == "off" or not MEMBERS:
        return False
    if not nr._importable("gliner"):
        return False
    return all(_snapshot(m.model_key) is not None for m in active_members())


# ---------------------------------------------------------------------------
# Word windows
# ---------------------------------------------------------------------------


def word_windows(offsets: Sequence[tuple[int, int]], costs: Sequence[int], *, words: int, overlap: int,
                 budget: int, span_words: int = 12) -> list[tuple[int, int, int, int]]:
    """Windows over a text's words: ``[(first_word, last_word_excl, core_first, core_last_excl)]``.

    ``offsets``: (start, end) of each word; ``costs``: encoder tokens of each word; ``budget``: tokens left for the
    words once the prompt is in. A window takes at most ``words`` words and is cut shorter when its words need more
    than ``budget`` tokens (one word always fits: a word longer than the budget is a window of its own). The next
    window starts ``overlap`` words before the end (at most half of the window; fewer only when the overlap words
    and the next word do not fit in the budget together, and none only when the last word and the next one do not
    fit in one window at all). The core of a window runs from the middle of the overlap with the previous window to
    the middle of the overlap with the next one: the cores split the words without a gap, so each find is read from
    exactly one window. A short overlap (under two times ``span_words``, the longest find of a model in words) puts
    the core edge at most ``span_words`` words before the end of the earlier window, or at the start of the overlap:
    a find that starts in a short overlap is read from the later window, which holds it whole."""
    n = len(offsets)
    out: list[list[int]] = []
    first = 0
    while first < n:
        last = first
        used = 0
        while last < n and last - first < words:
            c = max(1, costs[last])
            if last > first and used + c > budget:
                break
            used += c
            last += 1
        out.append([first, last, first, last])
        if last >= n:
            break
        # at most half of the window; a window of three words still shares two with the next one
        back = min(overlap, max((last - first) // 2, min(2, last - first - 1)))
        nxt = max(1, costs[last])
        while back > 0 and sum(max(1, c) for c in costs[last - back:last]) + nxt > budget:
            back -= 1  # the overlap leaves room for at least the next new word: every window moves on
        first = last - back
    for i in range(1, len(out)):
        prev, cur = out[i - 1], out[i]
        mid = (cur[0] + prev[1] + 1) // 2  # middle of the overlap [cur.first, prev.last)
        mid = max(cur[0], min(mid, prev[1] - span_words))  # a short overlap: the later window reads its finds
        prev[3] = max(prev[2], mid)
        cur[2] = prev[3]
    return [tuple(w) for w in out]


# ---------------------------------------------------------------------------
# A GLiNER (v1 package) member
# ---------------------------------------------------------------------------


_NAME_EDGE = " \t\u00a0@#|:;,*•"
# A find never crosses a table cell ("617.555.0153 | 9825070395": a telephone and an account number of two cells; a
# tab or three spaces between two columns), nor a line break unless it is an address (a postal address often takes
# two or three lines)
_CELL_RE = re.compile(r"[ \t\u00a0]*(?:\||\t|[ \u00a0]{3,})[ \t\u00a0|]*")
_CELL_OR_LINE_RE = re.compile(r"[ \t\u00a0]*(?:\||\n|\t|[ \u00a0]{3,})[ \t\u00a0|\n]*")


def _pieces(chunk: str, s: int, e: int, kind: str) -> list[tuple[int, int]]:
    """The parts of a find between table cell signs (and line breaks, an address apart), spaces cut."""
    rx = _CELL_RE if kind in ("ADDRESS", "PLACE") else _CELL_OR_LINE_RE
    seg = chunk[s:e]
    if "|" not in seg and "\t" not in seg and "   " not in seg.replace("\u00a0", " ") \
            and ("\n" not in seg or rx is _CELL_RE):
        return [(s, e)]
    out: list[tuple[int, int]] = []
    pos = s
    for m in rx.finditer(seg):
        out.append((pos, s + m.start()))
        pos = s + m.end()
    out.append((pos, e))
    res = []
    for a, b in out:
        while a < b and chunk[a].isspace():
            a += 1
        while b > a and chunk[b - 1].isspace():
            b -= 1
        if b - a >= 2:
            res.append((a, b))
    return res


class GlinerMember:
    """One member run through the ``gliner`` package: its prompt, its windows, one pass per window, in batches."""

    def __init__(self, member: Member, model_dir: Path, *, cache_root: Optional[Path] = None):
        from gliner import GLiNER  # type: ignore  # lazy: never at import of the engine

        self.member = member
        self.key = member.key
        self.name = "gliner:" + member.key
        self.labels = [label for label, _k in member.labels]
        self.kinds = member.label_kinds()
        kw: dict = {"local_files_only": True}
        if cache_root is not None:
            kw["cache_dir"] = str(cache_root)  # urchade: its encoder tokenizer comes from this cache, offline
        try:
            model = GLiNER.from_pretrained(str(model_dir), map_location="cpu", low_cpu_mem_usage=True, **kw)
        except TypeError:  # an older gliner without low_cpu_mem_usage
            model = GLiNER.from_pretrained(str(model_dir), **kw)
        self._model = nr._to_device(model)
        try:
            self._model.eval()
        except Exception:  # noqa: BLE001
            pass
        self._proc = self._model.data_processor
        self._tok = self._proc.transformer_tokenizer
        limit = getattr(self._tok, "model_max_length", None) or member.max_tokens
        self._limit = min(member.max_tokens, int(limit)) if limit and limit < 10**6 else member.max_tokens
        self._prompt_tokens = self._count_prompt()

    def _count_prompt(self) -> int:
        """Encoder tokens of the prompt: one entity token and the words of each label, the separator token, and
        the special tokens of the encoder."""
        n = 0
        enc = self._tok([w for label in self.labels for w in label.split()], add_special_tokens=False)
        n += sum(len(ids) for ids in enc["input_ids"])
        n += len(self.labels) + 1  # <<ENT>> per label, <<SEP>>
        n += 2  # [CLS], [SEP]
        return n

    def word_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(int(s), int(e)) for _w, s, e in self._proc.words_splitter(text)]

    def word_costs(self, text: str, offsets: Sequence[tuple[int, int]]) -> list[int]:
        if not offsets:
            return []
        enc = self._tok([text[s:e] for s, e in offsets], add_special_tokens=False)
        return [len(ids) for ids in enc["input_ids"]]

    def predict_windows(self, chunks: list[str]) -> list[list[MemberSpan]]:
        """The member's finds in each chunk (chunk offsets): the model's raw finds, then the edges of the names."""
        return [self._post(chunk, found) for chunk, found in zip(chunks, self._raw_windows(chunks))]

    def _raw_windows(self, chunks: list[str]) -> list[list[MemberSpan]]:
        """The model on each chunk at the member's floor: finds in chunk offsets, checked against the chunk."""
        if not chunks:
            return []
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))  # similar lengths in one batch: less padding
        res = self._model.inference([chunks[i] for i in order], self.labels, threshold=self.member.floor,
                                    flat_ner=True, batch_size=self.member.batch)
        out: list[list[MemberSpan]] = [[] for _ in chunks]
        for i, ents in zip(order, res):
            chunk = chunks[i]
            for v in ents or []:
                if not isinstance(v, dict) or v.get("label") not in self.kinds:
                    continue
                cleaned = nr._clean_span(chunk, v.get("start"), v.get("end"), v.get("text"))
                if cleaned is None:
                    continue
                out[i].append(MemberSpan(cleaned[0], cleaned[1], str(v["label"]), float(v.get("score", 0.0) or 0.0)))
        return out

    def _post(self, chunk: str, found: list[MemberSpan]) -> list[MemberSpan]:
        """A find stops at a table cell sign or a line break (``_pieces``); a name ends at the name: "Ziman @",
        "Kestrel Dunmore:" lose the sign after them."""
        out: list[MemberSpan] = []
        for sp in found:
            kind = self.kinds.get(sp.label)
            for cs, ce in _pieces(chunk, sp.start, sp.end, kind or ""):
                if kind in ("PERSON", "ORG"):
                    while ce > cs and chunk[ce - 1] in _NAME_EDGE:
                        ce -= 1
                    while cs < ce and chunk[cs] in _NAME_EDGE:
                        cs += 1
                    if ce - cs < 2:
                        continue
                out.append(sp if (cs, ce) == (sp.start, sp.end) else sp._replace(start=cs, end=ce))
        return out

    def spans(self, text: str) -> list[MemberSpan]:
        """Every find of this member in ``text`` (text offsets), each read from the window whose core holds its
        start."""
        offsets = self.word_offsets(text)
        if not offsets:
            return []
        costs = self.word_costs(text, offsets)
        budget = max(8, self._limit - self._prompt_tokens)
        wins = word_windows(offsets, costs, words=self.member.words, overlap=self.member.overlap, budget=budget)
        chunks = [text[offsets[a][0]:offsets[b - 1][1]] for a, b, _ca, _cb in wins]
        preds = self.predict_windows(chunks)
        out: list[MemberSpan] = []
        for (a, b, ca, cb), chunk, found in zip(wins, chunks, preds):
            base = offsets[a][0]
            lo = offsets[ca][0] if ca < len(offsets) else len(text)
            hi = offsets[cb][0] if cb < len(offsets) else len(text) + 1
            for sp in found:
                s, e = base + sp.start, base + sp.end
                if not (lo <= s < hi) or text[s:e] != chunk[sp.start:sp.end]:
                    continue
                out.append(MemberSpan(s, e, sp.label, sp.score))
        out.sort()
        return out


# ---------------------------------------------------------------------------
# The ensemble rule
# ---------------------------------------------------------------------------


def _agree(k1: str, k2: str, rule: Combine) -> bool:
    if k1 == k2:
        return True
    return any({k1, k2} == set(pair) for pair in rule.agree)


def _clusters(cands: Sequence[tuple], rule: Combine) -> list[list[tuple]]:
    """The finds in groups: two finds are in one group when they overlap and agree on the kind, directly or through
    other finds of the group. Every find that overlaps is seen, however many finds lie between the two (a sweep
    over the finds sorted by start; no fixed look-back)."""
    order = sorted(range(len(cands)), key=lambda i: (cands[i][0], -cands[i][1]))
    parent = list(range(len(cands)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    active: list[int] = []  # the finds that end after the start of the current one
    for i in order:
        c = cands[i]
        active = [j for j in active if cands[j][1] > c[0]]
        for j in active:
            if _agree(cands[j][2], c[2], rule):
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[ri] = rj
        active.append(i)
    groups: dict[int, list[tuple]] = {}
    for i in order:
        groups.setdefault(root(i), []).append(cands[i])
    return list(groups.values())


def _support(c: tuple, group: Sequence[tuple], rule: Combine) -> frozenset:
    """The members with a find of ``group`` that overlaps ``c`` and agrees on its kind (``c`` itself included)."""
    return frozenset(o[5] for o in group if o[0] < c[1] and c[0] < o[1] and _agree(o[2], c[2], rule))


_PIECE_EDGE = " \t\u00a0\n,;:/|()[]-\u2013\u2014"


def _minus(k: EnSpan, taken: Sequence[tuple[int, int]], text: str) -> tuple[list[EnSpan], bool]:
    """``k`` without the ranges of ``taken``: the parts that are left, edges cut, and a flag ``short``. A part
    stands when it holds at least three letters or digits, or one digit (a house number, the first group of an
    account number). ``short`` is True when a part with a letter or a digit holds fewer than three of them: such a
    part is too short to be masked alone, whatever it holds."""
    parts = [(k.start, k.end)]
    for a, b in taken:
        nxt = []
        for s, e in parts:
            if b <= s or e <= a:
                nxt.append((s, e))
                continue
            if s < a:
                nxt.append((s, a))
            if b < e:
                nxt.append((b, e))
        parts = nxt
    if parts == [(k.start, k.end)]:
        return [k], False
    out, short = [], False
    for s, e in parts:
        while s < e and text[s] in _PIECE_EDGE:
            s += 1
        while e > s and text[e - 1] in _PIECE_EDGE:
            e -= 1
        n = sum(ch.isalnum() for ch in text[s:e])
        if n and n < 3:
            short = True
        if n >= 3 or any(ch.isdigit() for ch in text[s:e]):
            out.append(k._replace(start=s, end=e))
    return out, short


def _in_the_middle(o: EnSpan, k: EnSpan, text: str) -> bool:
    """True when ``o`` lies inside ``k`` with a letter or a digit of ``k`` on each side of it."""
    return (k.start <= o.start and o.end <= k.end and any(ch.isalnum() for ch in text[k.start:o.start])
            and any(ch.isalnum() for ch in text[o.end:k.end]))


def _no_overlaps(kept: Sequence[EnSpan], text: str) -> list[EnSpan]:
    """The kept finds without overlaps. The find with the most votes goes first, then the best score, then the
    longest. A later find that overlaps an earlier one:

    - stays whole, and the earlier finds inside it go, when they all lie inside it and one of them lies in its
      middle, or when the cut would leave a part too short to be masked alone. Nothing of the later find may
      become readable: a street word that two members also read as a name does not cut the house number and the
      town from a sure address, and a second label on a part of a number does not cut its first group;
    - otherwise it loses the shared range and keeps the rest: a name at the start or at the end of a one-vote
      address keeps its kind, and the rest of the address stays masked."""
    order = sorted(kept, key=lambda k: (-len(k.votes), -k.score, -(k.end - k.start), k.start))
    out: list[EnSpan] = []
    for k in order:
        over = [o for o in out if o.start < k.end and k.start < o.end]
        if not over:
            out.append(k)
            continue
        pieces, short = _minus(k, [(o.start, o.end) for o in over], text)
        inside = all(k.start <= o.start and o.end <= k.end for o in over)
        if inside and (short or any(_in_the_middle(o, k, text) for o in over)):
            out = [o for o in out if not (o.start < k.end and k.start < o.end)]
            out.append(k)
        else:
            out.extend(pieces)
    out.sort(key=lambda k: (k.start, k.end))
    return out


def combine(text: str, found: dict[str, list[MemberSpan]], members: Sequence[Member],
            rule: Combine = COMBINE) -> list[EnSpan]:
    """The ensemble rule over the finds of each member (see the module docstring). Returns the kept candidates,
    sorted, without overlaps."""
    by_key = {m.key: m for m in members}
    cands: list[tuple[int, int, str, str, float, str, bool]] = []  # s, e, kind, label, score, member, solo
    for key, spans in found.items():
        m = by_key.get(key)
        if m is None:
            continue
        kinds = m.label_kinds()
        for sp in spans:
            kind = kinds.get(sp.label) or ""
            if not kind:
                continue  # a dropped label is never a candidate, whatever the shape of its value
            if rule.id_shape and kind not in ("EMAIL", "ID_CODE", "ACCOUNT_NUMBER"):
                v = text[sp.start:sp.end]
                if id_shaped(v) and (kind != "PHONE" or sum(c.isalpha() for c in v) >= 2):
                    kind = "ID_CODE"  # the value looks like an identity number whatever the label says
            if sp.score < m.vote_min(kind, sp.label):
                continue
            cands.append((sp.start, sp.end, kind, f"{key}:{sp.label}", sp.score, key,
                          sp.score >= m.solo_min(kind, sp.label)))
    if not cands:
        return []
    kept: list[EnSpan] = []
    todo = _clusters(cands, rule)
    while todo:
        g = todo.pop()
        # a find is kept when its member is sure alone, or when enough members have a find that overlaps it and
        # agrees on the kind (the votes of a find are the members at its own place, not of the whole group)
        pool = [c for c in g if c[2] != "PLACE"]  # a town alone is never masked by the model
        sure = [c for c in pool if c[6]]
        voted = sure or [c for c in pool if len(_support(c, g, rule)) >= rule.min_votes]
        if not voted:
            continue
        best = max(voted, key=lambda c: (c[4], c[1] - c[0]))
        s, e = best[0], best[1]
        grown = True
        while grown:  # the finds of the same kind that overlap the best one: one mention ("John" + "John Smith")
            grown = False
            for c in pool:
                if c[2] == best[2] and c[0] < e and s < c[1] and (c[0] < s or c[1] > e):
                    s, e, grown = min(s, c[0]), max(e, c[1]), True
        label = best[3]
        if (s, e) != (best[0], best[1]):
            # the grown span takes the label of the longest find of its kind: a postcode find that won the score
            # must not turn a whole address into a postcode ("Range Road 105 1242, Langton (V0B)")
            label = max((c for c in pool if c[2] == best[2] and c[0] < e and s < c[1]),
                        key=lambda c: (c[1] - c[0], c[4]))[3]
        votes = _support((s, e, best[2]), g, rule)
        kept.append(EnSpan(s, e, best[2], label, best[4], votes))
        # the finds of the group that do not touch the kept span are judged again, among themselves: a second
        # name of the group ("Alice" and "Bob" under one long company find) is not lost with the first
        rest = [c for c in g if not (c[0] < e and s < c[1])]
        if rest:
            todo.extend(_clusters(rest, rule))
    kept.sort(key=lambda k: (k.start, k.end))
    if rule.place_join:
        kept = _join_places(text, kept, cands)
    return _no_overlaps(kept, text)


def _join_places(text: str, kept: list[EnSpan], cands: Sequence[tuple]) -> list[EnSpan]:
    """An ADDRESS candidate grows over a PLACE find (any member) that touches it: "12 Quarry Wynd" + ", Dunbrook"."""
    places = sorted((c[0], c[1]) for c in cands if c[2] == "PLACE")
    if not places:
        return kept
    out: list[EnSpan] = []
    for k in kept:
        if k.kind != "ADDRESS":
            out.append(k)
            continue
        s, e = k.start, k.end
        changed = True
        while changed:
            changed = False
            for ps, pe in places:
                if 0 <= ps - e <= 2 and text[e:ps].strip(" ,") == "" and "\n" not in text[e:ps]:
                    e, changed = pe, True
                elif 0 <= s - pe <= 2 and text[pe:s].strip(" ,") == "" and "\n" not in text[pe:s]:
                    s, changed = ps, True
        out.append(k._replace(start=s, end=e) if (s, e) != (k.start, k.end) else k)
    return out


# ---------------------------------------------------------------------------
# The loaded set
# ---------------------------------------------------------------------------


class Ensemble:
    """The loaded members of the English set and the ensemble rule."""

    def __init__(self, loaded: Sequence[GlinerMember], members: Sequence[Member], rule: Combine):
        self.loaded = list(loaded)
        self.members = list(members)
        self.rule = rule
        self.name = "en:" + "+".join(m.model_key for m in self.members)
        self._run_lock = threading.Lock()  # one text at a time: the tokenizers and the models are shared

    def run(self, text: str) -> list[EnSpan]:
        view = model_view(text)
        with self._run_lock:
            found = {lm.key: lm.spans(view) for lm in self.loaded}
        if view != text:
            kinds = {m.key: m.label_kinds() for m in self.members}
            found = {key: _split_at_escapes(text, spans, kinds.get(key, {})) for key, spans in found.items()}
        # the rule reads the real text: a literal escape is not a space for it (no town joins an address over one)
        return combine(text, found, self.members, self.rule)


# 0.4.6: a literal escape sequence of exported text (the two characters "\" and "n", "t" or "r") glues the next
# word to a letter ("\nDiana" reads as the word "nDiana"): the members read a view of the text with two spaces in
# its place (same length, so the offsets hold). Only before a capital letter, a digit, a quote, a bracket, a list
# mark or another escape: "\new" in a Windows path stays as it is.
_ESCAPE_RE = re.compile(r"\\[ntr](?=[A-Z0-9\u00c0-\u00de\"'\u201c\u2018(\[\\*\u2022-]|$)")


def model_view(text: str) -> str:
    """The text the members of the English set read: ``text`` with its literal escapes as spaces (``_ESCAPE_RE``)."""
    if "\\" not in text:
        return text
    return _ESCAPE_RE.sub("  ", text)


def _split_at_escapes(text: str, spans: Sequence[MemberSpan], kinds: dict) -> list[MemberSpan]:
    """The finds of a member on the real text: a literal escape that the view showed as spaces is a line break, so
    a find that is no address stops at it, as at a real line break (``_pieces``). An address may run over it."""
    cuts = [m.span() for m in _ESCAPE_RE.finditer(text)]
    if not cuts:
        return list(spans)
    out: list[MemberSpan] = []
    for sp in spans:
        inside = [(a, b) for a, b in cuts if a < sp.end and sp.start < b]
        if not inside or kinds.get(sp.label) in ("ADDRESS", "PLACE"):
            out.append(sp)
            continue
        pos = sp.start
        for a, b in inside + [(sp.end, sp.end)]:
            s, e = pos, min(a, sp.end)
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e - s >= 2:
                out.append(sp._replace(start=s, end=e))
            pos = b
    return out


_LOCK = threading.RLock()
_LOADED: dict[tuple, Ensemble] = {}   # at most one loaded set: a new key takes the place of the old one
_FAILED: dict[tuple, float] = {}      # key -> time.monotonic() of the last failed load
#: Seconds before a failed load is tried again. A failure is not kept for the life of the process (a file that
#: was missing or half written may be there a minute later), and it is not tried again at every text either.
RETRY_SECONDS = 60.0


def _member_cache_root(snap: Path) -> Optional[Path]:
    return snap.parents[2] if snap.parent.name == "snapshots" else None


def load_ensemble() -> Optional[Ensemble]:
    """The loaded English set (thread-safe singleton), or None when it is not installed or a member fails to load
    (logged, without text): English text then gets the multilingual model, as before. A failed load is tried again
    after ``RETRY_SECONDS``. One set is kept: when the members or their snapshots change, the new set takes the
    place of the old one. The variable ``HF_HUB_CACHE`` of the user comes back as it was."""
    if not installed():
        return None
    members = active_members()
    key = tuple((m.key, str(_snapshot(m.model_key))) for m in members) + (id(MEMBERS), id(COMBINE))
    with _LOCK:
        ens = _LOADED.get(key)
        if ens is not None:
            return ens
        failed_at = _FAILED.get(key)
        if failed_at is not None and time.monotonic() - failed_at < RETRY_SECONDS:
            return None
        had_cache = "HF_HUB_CACHE" in os.environ
        old_cache = os.environ.get("HF_HUB_CACHE")

        def restore() -> None:
            if had_cache:
                os.environ["HF_HUB_CACHE"] = old_cache or ""
            else:
                os.environ.pop("HF_HUB_CACHE", None)

        ens = None
        try:
            loaded = []
            for m in members:
                snap = _snapshot(m.model_key)
                root = _member_cache_root(snap)
                nr._offline_env(root)
                nr._set_threads()
                loaded.append(GlinerMember(m, snap, cache_root=root))
                restore()  # the hub cache hint was for this member only
            ens = Ensemble(loaded, members, COMBINE)
            log.info("RAGbase Shield: English model set %s loaded", ens.name)
        except Exception as exc:  # noqa: BLE001 - optional component: never fail the masking
            log.warning("RAGbase Shield: English model set could not be loaded (%s); multilingual model",
                        type(exc).__name__)
            ens = None
        finally:
            restore()
        _FAILED.clear()
        if ens is None:
            _FAILED[key] = time.monotonic()
            return None
        _LOADED.clear()  # the set of another key (other snapshots, other members) is let go
        _LOADED[key] = ens
        return ens


def unload() -> None:
    """Forget the loaded English set (tests; a process that wants the memory back)."""
    with _LOCK:
        _LOADED.clear()
        _FAILED.clear()


def status_lines(lang: str = "fr") -> list[tuple[str, str, str]]:
    """Lines for ``ragbase-shield doctor`` and ``ner status``: the English set of Précis."""
    fr = lang == "fr"
    label = "Modèles anglais (Précis)" if fr else "English models (Précis)"
    if english_setting() == "off":
        return [("INFO", label, "désactivés (RAGBASE_SHIELD_NER_EN=off)" if fr else "off (RAGBASE_SHIELD_NER_EN=off)")]
    members = active_members()
    missing = [m.key for m in members if _snapshot(m.model_key) is None]
    if not missing and nr._importable("gliner"):
        # review N19: this set reads English text, whatever multilingual model is chosen
        return [("OK", label, "+".join(m.key for m in members) + (
            " : lisent le texte anglais, quel que soit le modèle choisi" if fr
            else ": read English text, whatever model is chosen"))]
    what = ", ".join(missing) if missing else "gliner"
    return [("INFO", label, (f"absents ({what}) : ragbase-shield ner download ; d'ici là, le modèle choisi lit "
                             "le texte anglais" if fr
                             else f"missing ({what}): ragbase-shield ner download; until then the chosen model "
                             "reads English text"))]
