"""0.4.5 round 2 (group robust, B3): when the last canary of the service may leave an ordinary English word.

The last canary (``Service._guard_full``) replaces any registered value of any dossier that it finds in a text. When
a rule had registered an ordinary word as a one-word name ("Base" from "Base salary"), the canary replaced "base" in
every later dossier and made it a name there too, so the false name spread to every later dossier.

The rules here come from one general property of English: English writes a proper name with a capital letter.
So, in English prose, a one-word value written all in lower case that is an ordinary English word (Webster's Second
International, public domain, see ``bench/tools/build_en_dictionary.py``; minus first names and frequent surnames)
is the word, not the name. A lower-case word that is NOT an ordinary word ("tregwynt") is still a name written
informally, and is still replaced. Capitalised ordinary words at a place where English capitalises any word (start
of a sentence, of a line, of a table cell, a heading in capitals) are still replaced, but never made into a new name
of the text's dossier (so they cannot spread).

French guard: every rule asks :func:`english_text` first, which reads the TEXT (never only the dossier setting).
A text of 12 words or more must be English for the language test of ``locale.detect_language`` with French as
the default. A shorter text (a table row, a subject line) counts as English only in a dossier whose setting or
locale is English, with at least one English function word, no French function word and no French accented
letter. Both need no French text cue (``detectors_en_ids._french_text``) and no dossier setting "fr". Any other
text, French above all, keeps the 0.4.4 rule byte for byte.
"""
from __future__ import annotations

import gzip
import re
from functools import lru_cache
from importlib import resources
from typing import Optional

from . import locale as lc
from .normalize import fold_word

MIN_WORDS = 12  # under this many words the language test is too weak: keep the 0.4.4 rule
_SUBJECT = re.compile(r"(?i)(?:re|fw|fwd)\s*:")
# a list item ("- item", "* item", "• item", "1. item", "(a) item", "ii) item"): formal lists often start in lower
# case, so a list item says nothing about chat
_LIST_ITEM = re.compile(r"(?:[-*•–]\s|\(?(?:\d{1,3}|[a-z]|[ivx]{1,5})[.)]\s)")
_LEAD = " \t\"'“‘(*•-–>#"  # list marks, quotes, brackets and heading marks before the first word of a line
_SENTENCE_END = ".!?"
_CLOSERS = "\"'”’)]"


# ------------------------------------------------------------------------------------------------ the dictionary

@lru_cache(maxsize=1)
def _blob() -> bytes:
    data = resources.files("ragbase_shield.engine.lexicon").joinpath("en_dictionary.txt.gz").read_bytes()
    return b"\n" + gzip.decompress(data)


def _in_blob(word: str) -> bool:
    """Binary search of ``word`` in the sorted dictionary bytes. The bytes start and end with a newline, so every
    word stands between two newlines; the search keeps ``lo`` and ``hi`` on word starts (no set in memory)."""
    try:
        key = word.encode("ascii")
    except UnicodeEncodeError:
        return False
    blob = _blob()
    lo, hi = 1, len(blob)
    while lo < hi:
        mid = (lo + hi) // 2
        s = blob.rfind(b"\n", lo - 1, mid) + 1
        e = blob.find(b"\n", s)
        cur = blob[s:e]
        if cur == key:
            return True
        if cur < key:
            lo = e + 1
        else:
            hi = s
    return False


# British spellings and their American form in Webster ("harbour", "organise", "centre", "analyse"): the regular
# correspondences of British and American spelling (Oxford and Merriam-Webster style guides).
_UK_US = (("isation", "ization"), ("ising", "izing"), ("ised", "ized"), ("ise", "ize"), ("yse", "yze"),
          ("our", "or"), ("ours", "ors"), ("tre", "ter"), ("tres", "ters"), ("ogue", "og"), ("ence", "ense"))


def _stems(w: str) -> list[str]:
    """The base forms of a regular English plural, third person, -ing or -ed form ("partnerships", "closing"),
    also for a British spelling."""
    out = _stems_us(w)
    for uk, us in _UK_US:
        if w.endswith(uk) and len(w) > len(uk) + 2:
            out += _stems_us(w[:-len(uk)] + us)
    return out


def _stems_us(w: str) -> list[str]:
    out = [w]
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 4:
        out.append(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 4:
        out.append(w[:-1])
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            root = w[:-len(suf)]
            out += [root, root + "e"]
            if len(root) >= 2 and root[-1] == root[-2]:
                out.append(root[:-1])
            if suf == "ed" and root.endswith("i"):
                out.append(root[:-1] + "y")
    return out


@lru_cache(maxsize=4096)
def dictionary_word(folded: str) -> bool:
    """True for an ordinary English word (folded, lower case): a word of the Shield English word lists that is not
    a first name, or a Webster word (with a regular ending) that is not a first name or a frequent surname."""
    if len(folded) < 4 or not folded.isalpha():
        return False
    b = lc.bundle("en")
    if folded in b.all_first_names and folded not in b.vocab and folded not in b.stopwords:
        return False
    if (folded in b.vocab or folded in b.stopwords or folded in b.months_days or folded in b.legal_terms
            or folded in b.roles or folded in b.common_words or folded in b.org_generic):
        return True
    for stem in _stems(folded):
        if len(stem) >= 4 and stem not in b.all_first_names and _in_blob(stem):
            return True
    return False


# ------------------------------------------------------------------------------------------- the text judgement

def prose_chat(text: str) -> bool:
    """Chat-like English text. Chat markers (``<@U...>``, ``@channel``) say so at once. Otherwise only the lines
    that START a sentence are read: the first line, a line after a blank line, or a line after a line that ends a
    sentence (. ! ?). A hard-wrapped letter ("... the bonus for 2025 and\\nthe usual conditions") is therefore not
    chat. Subject prefixes ("re:", "fw:", "fwd:") and list items ("- ", "1. ", "(a) ") are skipped. Chat when at least 30 % of those lines start in
    lower case, and at least two do (one lower-case greeting is not chat), or the only one or two do."""
    if not text:
        return False
    if any(mk in text for mk in lc._CHAT_MARKERS):
        return True
    counted = lower = 0
    prev_blank = True
    prev_end = ""
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            prev_blank = True
            continue
        starts = prev_blank or prev_end in _SENTENCE_END
        prev_blank = False
        tail = ln.rstrip(_CLOSERS)
        prev_end = tail[-1:] if tail else ""
        if not starts or _SUBJECT.match(ln) or _LIST_ITEM.match(ln):
            continue
        head = ln.lstrip(_LEAD)
        if not head or not head[0].isalpha():
            continue
        counted += 1
        if head[0].islower():
            lower += 1
    if not counted:
        return False
    if counted <= 2:
        return lower >= 1
    return lower >= 2 and lower >= 0.3 * counted


def english_text(text: str, setting: Optional[str] = None, locale_en: bool = False) -> bool:
    """True when ``text`` is English (see the module text for the French guard)."""
    if not text or setting == "fr":
        return False
    letters, en, fr = lc._language_scores(text)
    if len(text.split(None, MIN_WORDS)) >= MIN_WORDS and letters >= lc._MIN_LETTERS:
        if lc.detect_language(text, default="fr") != "en":
            return False
    elif not ((setting == "en" or locale_en) and en >= 1 and fr == 0 and lc._FR_ACCENTED.isdisjoint(text)):
        return False
    from . import detectors_en_ids as dei

    return not dei._french_text(text)


def english_prose(text: str, setting: Optional[str] = None, locale_en: bool = False) -> bool:
    """English text (:func:`english_text`) that is not chat-like (:func:`prose_chat`)."""
    return english_text(text, setting, locale_en) and not prose_chat(text)


class ProseJudge:
    """The answers of :func:`english_text` and :func:`english_prose` for ONE text, each computed at its first
    question only (round 2, D6: once per canary call, never once per hit)."""

    __slots__ = ("_text", "_setting", "_locale_en", "_english", "_prose")

    def __init__(self, text: str, setting: Optional[str] = None, locale_en: bool = False) -> None:
        self._text = text
        self._setting = setting
        self._locale_en = locale_en
        self._english: Optional[bool] = None
        self._prose: Optional[bool] = None

    def english(self) -> bool:
        if self._english is None:
            self._english = english_text(self._text, self._setting, self._locale_en)
        return self._english

    def __call__(self) -> bool:
        if self._prose is None:
            self._prose = self.english() and not prose_chat(self._text)
            self._text = ""  # both answers known: no client text kept
        return self._prose


# --------------------------------------------------------------------------------------------- one hit's surface

def lower_common_word(surface: str) -> bool:
    """One word written all in lower case that is an ordinary English word ("base", "premium", not "tregwynt")."""
    if not surface or surface != surface.lower() or not surface.isalpha():
        return False
    return dictionary_word(fold_word(surface))


_LEAD_ARTICLES = frozenset({"a", "an", "the"})
_HYPHENS_RE = re.compile(r"[-‐‑]")
_POSSESSIVE_RE = re.compile(r"['’]s$")


def lower_common_phrase(surface: str) -> bool:
    """Round 3 merge: :func:`lower_common_word` for one word or more. Every word is written all in lower case and is
    an ordinary English word ("human rights", "a widowed mother's allowance", "police"; not "acme tregwynt"). A
    possessive "'s" and the parts of a hyphenated word are read as their words ("mother's", "human-rights"). A short
    function word counts only inside a phrase ("respect for human rights"), and an article only as the first word
    of a phrase of two words or more (review fix M16: "a widowed mother's allowance"; never "a" or "the" alone, and
    never as the last word). A word with an empty hyphen part ("--word--", "word-") is no ordinary word."""
    if not surface or surface != surface.lower():
        return False
    words = surface.split()
    if not words or len(words) > 8:
        return False
    stop = lc.bundle("en").stopwords
    many = len(words) > 1
    for i, w in enumerate(words):
        parts = _HYPHENS_RE.split(_POSSESSIVE_RE.sub("", w))
        if not all(parts):
            return False
        for p in parts:
            if not p.isalpha():
                return False
            f = fold_word(p)
            if dictionary_word(f):
                continue
            if many and 0 < i < len(words) - 1 and f in stop:
                continue  # a short function word only inside a phrase ("respect for human rights")
            if many and i == 0 and f in _LEAD_ARTICLES:
                continue  # review fix M16: a leading article
            return False
    return True


def capital_position(text: str, start: int, end: int) -> bool:
    """A capitalised ordinary English word at a place where English capitalises any word: the start of the text,
    of a line or of a table cell, after a sentence end or a colon, or written all in capitals (a heading, a label
    "BONUS"). Mid-sentence "Premium" is NOT such a place: there the capital says "name"."""
    surface = text[start:end]
    if not surface or not surface.isalpha() or not surface[0].isupper():
        return False
    if not dictionary_word(fold_word(surface)):
        return False
    if surface.isupper() and len(surface) > 1:
        return True
    i = start - 1
    while i >= 0 and text[i] in " \t\"'“‘(*•-–#>":
        i -= 1
    return i < 0 or text[i] in "\n\r|:.!?;"
