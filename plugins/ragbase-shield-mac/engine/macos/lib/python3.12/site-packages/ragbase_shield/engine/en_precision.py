"""0.4.6 round 3, precision step (English text only): Title Case phrases of ordinary words that are no name.

Three general readings, each from the place of the words, never from a list of values:

1. A title that goes on. English writes the names of programmes, courses, events, products and forms in Title Case
   ("Urban Garden Network Open Day", "the Spring Walk Trails feedback form"). The company rule that ends a name at a
   company word ("... Network", "... Tools", "... Management") and the person rules that start a name at a first
   name ("Spring", "Art", "Song") read a part of such a title as a name. The phrase is no name when EVERY word of it
   is an ordinary English word (the public dictionary of ``en_cross_guard``, first names and frequent surnames left
   out) and the text shows that it is a title or a thing: the title goes on with one more capitalised ordinary word
   ("Mental Health | Awareness"), an activity noun follows ("the Personal Brand Management service"), or a word
   that only a thing takes stands before it ("our", "your", "new", "annual", "upcoming").
   Before a document word ("... Services Agreement") the older rule of ``locale.suffix_not_a_name`` decides alone.
   A phrase with one distinctive word ("Brakevald Capital Partners", "Tanager Veterinary Network"), a name with a
   legal form, a name with "&", and a name before a site or street word ("The Corn Exchange Offices") keep their
   reading. A plain-word company with no such cue ("Quarry Bend Engineering visit") keeps it too: the shape alone
   proves nothing (law-firm files hold such companies).
2. A gender word alone ("Male", "Non-binary", "Genderfluid") that only a model read as a person or a company, or a
   company made of such words ("Agender and Female"): a value of a form field, no name.
3. The plural of a label word ("IDs", "Ids") is no person.

French text never reaches this module (the masker calls it for English text only).
"""
from __future__ import annotations

import re

from . import en_cross_guard as cg
from . import locale as lc
from .normalize import fold_word

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_PART_RE = re.compile(r"[-‐‑'’]")
#: the company rule and the person rules whose spans a Title Case title can hold
ORG_RULES = frozenset({"suffix"})
PERSON_RULES = frozenset({"first_name", "short_pair"})
#: nouns of an activity or a thing that is run, held or filled in: after a Title Case phrase of ordinary words they
#: say that the phrase names the activity ("the Song Identification project")
_ACTIVITY = frozenset(
    "initiative initiatives session sessions service event events workflow program programs programme programmes "
    "project projects workshop workshops seminar seminars webinar webinars course courses campaign campaigns class "
    "classes training survey surveys study exhibition festival conference series".split())
#: words before a noun phrase that a company name does not take
_THING_BEFORE = frozenset("our your my their his her its new annual upcoming proposed".split())
#: after a name these words make a place or a building of it: the name stays a name
_SITE_AFTER = lc._SITE_HEADS | frozenset(
    "office offices building buildings house court tower towers chambers plaza square hall mall arcade wharf works "
    "mill mills farm lodge hotel inn road street lane avenue drive way close place row terrace gardens hospital "
    "clinic school college university bank church station airport".split())
_GENDER = frozenset(
    "male female non-binary nonbinary bigender agender genderfluid genderqueer two-spirit androgynous transgender "
    "cisgender intersex pangender demigender transmasculine transfeminine".split())
_GENDER_JOIN = frozenset({"and", "or"})
_LABEL_PLURAL_RE = re.compile(r"I[Dd]s")
_NEXT_RE = re.compile(r"[   ]+([^\W\d_]+(?:[-‐‑'’][^\W\d_]+)*)")
_PREV_RE = re.compile(r"([^\W\d_]+)[   ]+$")


def _plain_dictionary_word(low: str) -> bool:
    """``en_cross_guard.dictionary_word`` with a stricter reading of endings: the word itself is in the public
    dictionary, or its base form of 5 letters or more is ("compounding" -> "compound", "trails" -> "trail"). A short
    base makes words of names ("Belding" -> "beld"), so it proves nothing here."""
    if not cg.dictionary_word(low):
        return False
    b = lc.bundle("en")
    if low in b.vocab or low in b.stopwords or low in b.months_days or low in b.legal_terms or low in b.roles \
            or low in b.common_words or low in b.org_generic or cg._in_blob(low):
        return True
    return any(len(stem) >= 5 and stem != low and stem not in b.all_first_names and cg._in_blob(stem)
               for stem in cg._stems(low))


def ordinary_word(word: str) -> bool:
    """An ordinary English word: a word of the public dictionary or of the Shield word lists, no first name of
    the lists (unless the lists also hold it as a word) and no frequent surname. Each part of a hyphenated word."""
    b = lc.bundle("en")
    parts = [p for p in _PART_RE.split(fold_word(word)) if p]
    if not parts:
        return False
    for p in parts:
        if p == "s":
            continue  # a possessive
        if p in b.stopwords or p in b.org_suffixes or p in b.org_generic or p in b.vocab:
            continue
        if not _plain_dictionary_word(p):
            return False
    return True


def _words(surface: str) -> list[str]:
    return _WORD_RE.findall(surface)


def _title_cue(text: str, s: int, e: int) -> bool:
    """The text around ``text[s:e]`` shows a title or a thing (see the module text, reading 1)."""
    b = lc.bundle("en")
    m = _NEXT_RE.match(text, e)
    if m is not None:
        nxt = m.group(1)
        low = fold_word(nxt)
        if nxt[:1].isupper():
            if low not in _SITE_AFTER and low not in b.org_suffixes and lc.legal_form(nxt, b) is None \
                    and low not in lc._DOCUMENT_WORDS \
                    and low not in b.all_first_names and ordinary_word(nxt) \
                    and not (nxt.isupper() and not text[s:e].isupper()):
                return True  # the title goes on: "Predictive Analytics | Integration"
        elif low in _ACTIVITY:
            return True  # "the Personal Brand Management | service"
    p = _PREV_RE.search(text, max(0, s - 24), s)
    return p is not None and p.group(1).lower() in _THING_BEFORE


def title_not_a_name(text: str, s: int, e: int, kind: str, rule: str) -> bool:
    """Reading 1: the rule candidate ``text[s:e]`` is a part of a Title Case title of ordinary words."""
    if kind == "ORG":
        if rule not in ORG_RULES:
            return False
    elif kind == "PERSON":
        if rule not in PERSON_RULES:
            return False
    else:
        return False
    surface = text[s:e]
    if "&" in surface or "\n" in surface:
        return False
    words = _words(surface)
    if len(words) < 2 or len(words) > 6 or not all(ordinary_word(w) for w in words):
        return False
    b = lc.bundle("en")
    if any(lc.legal_form(w, b) is not None for w in words):
        return False
    if kind == "PERSON" and any(fold_word(w) in b.common_words or fold_word(w) in b.all_first_names
                                for w in words[1:]):
        return False  # "Spring Walker": a surname-like word or a first name after the first word is a name
    return _title_cue(text, s, e)


def in_title_run(text: str, s: int, e: int) -> bool:
    """The capitalised word ``text[s:e]`` stands in a Title Case run: the word right after it or right before it,
    on the same line with only spaces between, is a capitalised ordinary English word that is no function word, no
    first name, no surname-like word and no place ("National Identification Number", "Documents Required", "Personal
    Information"). There the capital is the capital of a title or a label, not of a name. Mid-sentence, between
    words in lower case ("the Firth account"), the capital says "name"."""
    b = lc.bundle("en")

    def title_word(w: str) -> bool:
        low = fold_word(w)
        return w[:1].isupper() and low not in b.stopwords and low not in b.all_first_names \
            and low not in b.common_words and low not in b.places and cg.dictionary_word(low)

    m = _NEXT_RE.match(text, e)
    if m is not None and title_word(m.group(1)):
        return True
    p = _PREV_RE.search(text, max(0, s - 32), s)
    return p is not None and title_word(p.group(1))


def gender_words(surface: str) -> bool:
    """Reading 2: one gender word, or gender words joined by "and" / "or"."""
    words = [w.lower() for w in re.findall(r"[^\W\d_]+(?:[-‐‑][^\W\d_]+)*", surface)]
    if not words or len(words) > 4:
        return False
    core = [w.replace("‐", "-").replace("‑", "-") for w in words if w not in _GENDER_JOIN]
    return bool(core) and all(w in _GENDER for w in core)


def label_plural(surface: str) -> bool:
    """Reading 3: "IDs" alone."""
    return _LABEL_PLURAL_RE.fullmatch(surface.strip()) is not None


def rule_not_a_name(text: str, s: int, e: int, kind: str, rule: str) -> bool:
    """A PERSON or ORG candidate of the rules that is no name (readings 1 to 3). A gender word after a title or in
    a greeting keeps the reading of that rule: only the company rules lose it there."""
    if kind not in ("PERSON", "ORG"):
        return False
    surface = text[s:e]
    if kind == "PERSON" and label_plural(surface):
        return True
    if kind == "ORG" and gender_words(surface):
        return True
    return title_not_a_name(text, s, e, kind, rule)


def model_not_a_name(text: str, s: int, e: int, kind: str) -> bool:
    """A PERSON or ORG find of a model alone that is a gender word (reading 2) or "IDs" (reading 3)."""
    if kind not in ("PERSON", "ORG"):
        return False
    surface = text[s:e]
    return gender_words(surface) or label_plural(surface)
