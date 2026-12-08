"""Language detection, per-language lexicon bundles and the English name rules (v0.2, owner LOCALE-EN).

Three things live here (design: docs/V02_DESIGN.md sections 4.1, 4.3, 4.6):

1. :func:`detect_language` decides "fr" or "en" for one text, deterministically, with two small tables of
   function words and the accented letters of French. :func:`casual_text` says whether a text reads as chat
   (lower-case line starts, mention markers). :func:`language_setting` reads ``RAGBASE_SHIELD_LANGUAGE``.
2. :func:`bundle` returns the :class:`Bundle` of a language: every word list the name rules need, loaded once.
   The English bundle comes from the five ``en_*.txt`` files of the lexicon package, which carry sections
   (``# [section]`` lines). The French bundle is assembled from the v0.1 loaders and ``names.py`` constants, so
   that one API serves both languages. The French stop list is never applied to an English text, nor the reverse.
3. :func:`detect_names_en` finds people and companies in English text with rules only (no model): titles, first
   name + surname, "Surname, First", greetings and sign-offs, speaker labels, role words, legal forms, suffix
   words, "X & Y" firms, trigger words and possessives. :func:`protected_intervals_en` gives the intervals an
   English text must keep in clear (courts, agencies, statutes, section references, whitelist phrases).

Everything is standard library plus the sibling engine modules. No network, no model.

Integration contract (what the other owners call):

- ``detect_names_en(text) -> list[names.RuleSpan]`` replaces ``names.detect_names(text)`` when the language is
  "en" (the French rules carry the French stop list and must not run on English text).
- ``protected_intervals_en(text, folded, ftoks)`` replaces ``names.protected_intervals`` for English text.
- ``detectors.DETECTORS_EN`` (section ``# --- en ---`` of ``detectors.py``) must be run by ``detect_candidates``
  when the language is "en" (each function carries ``langs = ("en",)``).
- ``title_before_re(lang)`` / ``salute_before_re(lang)`` give the masker its ``_TITLE_BEFORE_RE`` and
  ``_SALUTE_BEFORE_RE`` for the language; ``dictionary_word(tok, lang)`` its ``_dictionary_word``.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Collection, Iterator, Optional

from . import en_orgs
from . import lexicon as lx
from .detectors import IntervalSet, blank_long_runs
from .normalize import Folded, PhraseMatcher, finditer_at, fold_word, phrase_tokens
from .protect_refs_en import legal_ref_spans_en

__all__ = [
    "LANGUAGES",
    "detect_language",
    "casual_text",
    "language_setting",
    "Bundle",
    "bundle",
    "EN_FILES",
    "read_sections",
    "is_first_name",
    "first_name_sex",
    "is_stopword",
    "is_vocab_word",
    "is_place",
    "is_acronym",
    "is_title",
    "legal_form",
    "is_name_word",
    "is_org_word",
    "is_distinctive",
    "dictionary_word",
    "detect_names_en",
    "protected_intervals_en",
    "whitelist_matcher_en",
    "own_company_vendor_setting",
    "title_before_re",
    "salute_before_re",
]

LANGUAGES = ("fr", "en")

# ---------------------------------------------------------------------------
# 1. Language detection
# ---------------------------------------------------------------------------

# Function words of each language that are NOT words of the other one ("a", "on", "me", "car", "son", "plus"
# belong to both and carry no weight). Keys are folded (no accent). Weights: 2 for the most frequent words.
_EN_WORDS: dict[str, int] = {
    "the": 2, "and": 2, "of": 2, "to": 2, "is": 2, "that": 2, "with": 2, "for": 2, "you": 2, "this": 2,
    "are": 1, "was": 1, "were": 1, "be": 1, "been": 1, "have": 1, "has": 1, "had": 1, "not": 1, "it": 1,
    "we": 1, "our": 1, "they": 1, "their": 1, "will": 1, "would": 1, "can": 1, "could": 1, "should": 1,
    "please": 1, "thanks": 1, "if": 1, "there": 1, "here": 1, "about": 1, "into": 1, "which": 1, "who": 1,
    "what": 1, "when": 1, "where": 1, "than": 1, "then": 1, "also": 1, "just": 1, "only": 1, "so": 1,
    "yes": 1, "do": 1, "does": 1, "did": 1, "get": 1, "got": 1, "know": 1, "let": 1, "my": 1, "him": 1,
    "his": 1, "her": 1, "she": 1, "he": 1, "them": 1, "up": 1, "out": 1, "some": 1, "more": 1, "most": 1,
    "other": 1, "new": 1, "over": 1, "after": 1, "before": 1, "because": 1, "while": 1, "during": 1,
    "between": 1, "under": 1, "through": 1, "your": 1, "any": 1, "all": 1, "from": 1, "by": 1, "at": 1,
    "in": 1, "an": 0, "or": 0, "on": 0, "a": 0, "as": 0, "but": 0, "me": 0, "us": 0, "no": 0,
    "hi": 1, "hello": 1, "regards": 1, "dear": 1, "email": 1, "meeting": 1, "team": 1, "need": 1,
    "make": 1, "like": 1, "want": 1, "think": 1, "see": 1, "call": 1, "send": 1, "sent": 1, "work": 1,
    "time": 1, "today": 1, "tomorrow": 1, "week": 1, "year": 1, "day": 1,
}
_FR_WORDS: dict[str, int] = {
    "le": 2, "la": 2, "les": 2, "des": 2, "du": 2, "de": 2, "et": 2, "que": 2, "qui": 2, "pour": 2,
    "dans": 2, "est": 2, "une": 2, "un": 1, "au": 1, "aux": 1, "sur": 1, "avec": 1, "par": 1, "pas": 1,
    "ne": 1, "ce": 1, "cette": 1, "ces": 1, "il": 1, "elle": 1, "ils": 1, "elles": 1, "nous": 1, "vous": 1,
    "je": 1, "tu": 1, "se": 1, "sa": 1, "ses": 1, "leur": 1, "leurs": 1, "mais": 1, "ou": 1, "donc": 1,
    "ni": 1, "ete": 1, "etre": 1, "avoir": 1, "fait": 1, "faire": 1, "tres": 1, "bien": 1, "aussi": 1,
    "comme": 1, "tout": 1, "tous": 1, "toute": 1, "toutes": 1, "cet": 1, "ont": 1, "dont": 1, "sans": 1,
    "sous": 1, "vers": 1, "chez": 1, "entre": 1, "apres": 1, "avant": 1, "depuis": 1, "pendant": 1,
    "lors": 1, "selon": 1, "ainsi": 1, "alors": 1, "ici": 1, "oui": 1, "non": 0, "bonjour": 1, "merci": 1,
    "cordialement": 1, "madame": 1, "monsieur": 1, "maitre": 1, "societe": 1, "article": 0, "contrat": 1,
    "dossier": 1, "tribunal": 1, "cour": 1, "jugement": 1, "salarie": 1, "avocat": 1, "sont": 1, "etait": 1,
    "etaient": 1, "sera": 1, "peut": 1, "doit": 1, "cela": 1, "ceci": 1, "celui": 1, "celle": 1, "ceux": 1,
    "notre": 1, "votre": 1, "nos": 1, "vos": 1, "mon": 1, "ton": 1, "mes": 1, "tes": 1, "lui": 1, "eux": 1,
    "y": 1, "en": 1, "ca": 1, "deja": 1, "encore": 1, "jamais": 1, "toujours": 1, "peu": 1, "beaucoup": 1,
    "moins": 1, "aupres": 1, "lorsque": 1, "puisque": 1, "quand": 1, "pourquoi": 1, "comment": 1,
    "demande": 1, "suite": 1, "objet": 1, "piece": 1, "pieces": 1, "jointe": 1, "jour": 1, "mois": 1,
    "annee": 1, "semaine": 1, "aujourd": 1, "demain": 1, "hier": 1, "veuillez": 1, "merci": 1,
}
_LETTER_RE = re.compile(r"[^\W\d_]+")
_FR_ACCENTED = frozenset("éèêëàâäùûüôöîïçœæÉÈÊËÀÂÄÙÛÜÔÖÎÏÇŒÆ")
_MIN_LETTERS = 40


# v0.4.5 (speed): the masker and the English id detectors score the same text one after the other (with two
# different defaults). One slot keeps the last text and its scores as ONE tuple, read once, so a thread that writes
# the slot at the same time never gives the scores of another text; the text is compared by identity ("is").
_LAST_SCORES: list = [None]


def _language_scores(text: str) -> tuple[int, float, float]:
    """(letters, English score, French score) of ``text``; see :func:`detect_language`."""
    last = _LAST_SCORES[0]
    if last is not None and last[0] is text:
        return last[1]
    if text.isascii():
        counts = Counter(_LETTER_RE.findall(text.lower()))
        letters = sum(len(w) * c for w, c in counts.items())
        en = float(sum(counts[w] * wt for w, wt in _EN_WORDS.items() if w in counts))
        fr = float(sum(counts[w] * wt for w, wt in _FR_WORDS.items() if w in counts))
        got = (letters, en, fr)
        _LAST_SCORES[0] = (text, got)
        return got
    letters = 0
    en = fr = 0.0
    en_get = _EN_WORDS.get
    fr_get = _FR_WORDS.get
    for m in _LETTER_RE.finditer(text):
        w = m.group()
        letters += len(w)
        key = w.lower() if w.isascii() else fold_word(w)
        en += en_get(key, 0)
        fr += fr_get(key, 0)
    if letters >= _MIN_LETTERS:
        fr += 0.5 * sum(text.count(ch) for ch in _FR_ACCENTED)
    got = (letters, en, fr)
    _LAST_SCORES[0] = (text, got)
    return got


def detect_language(text: str, default: str = "fr") -> str:
    """``"fr"`` or ``"en"`` for one text. Deterministic, standard library only.

    Score of a language = sum of the weights of its function words found in the text, plus 0.5 per accented
    letter for French. A language wins when its score is at least 3 and at least 1.5 times the other score.
    Otherwise, and for a text under 40 letters, ``default`` (which must be "fr" or "en").
    """
    default = "en" if str(default).lower().startswith("en") else "fr"
    if not text:
        return default
    letters, en, fr = _language_scores(text)
    if letters < _MIN_LETTERS:
        return default
    if en >= 3 and en >= 1.5 * fr:
        return "en"
    if fr >= 3 and fr >= 1.5 * en:
        return "fr"
    return default


_CHAT_MARKERS = ("<@", "@channel", "@here", "@everyone")


def casual_text(text: str) -> bool:
    """Chat-like text: at least 30 % of the non-empty lines start with a lower-case letter, or the text holds
    chat mention markers (``<@U...>``, ``@channel``). Used for the "casual" lower-case name variants."""
    if not text:
        return False
    if any(mk in text for mk in _CHAT_MARKERS):
        return True
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return False
    lower = sum(1 for ln in lines if ln[0].isalpha() and ln[0].islower())
    return lower >= 0.3 * len(lines)


def language_setting() -> str:
    """``RAGBASE_SHIELD_LANGUAGE``: "auto" (default), "fr" or "en"."""
    v = os.environ.get("RAGBASE_SHIELD_LANGUAGE", "auto").strip().lower()
    if v.startswith("fr"):
        return "fr"
    if v.startswith("en"):
        return "en"
    return "auto"


def own_company_vendor_setting() -> bool:
    """v0.4 (P1, policy option, OFF by default): ``RAGBASE_SHIELD_OWN_COMPANY_VENDOR`` "1", "true", "yes" or "on"
    masks a public tool or vendor of the whitelist ([vendors]) when it is the dossier's own company, that is the
    label of the dossier's main e-mail domain. Default "0": every vendor stays readable, as before."""
    v = os.environ.get("RAGBASE_SHIELD_OWN_COMPANY_VENDOR", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# 2. Lexicon bundles
# ---------------------------------------------------------------------------

#: English lexicon files (owner LOCALE-EN) and the sections each one carries.
EN_FILES = {
    "en_first_names.txt": ("census", "supplement", "nicknames"),
    "en_stopwords.txt": ("stopwords", "months_days", "greetings", "titles"),
    "en_common_words.txt": ("common", "vocab", "places", "acronyms"),
    "en_legal_forms.txt": ("forms", "suffix", "generic", "trigger"),
    "en_whitelist.txt": ("whitelist", "vendors", "legal_terms", "roles"),
}

_SECTION_RE = re.compile(r"^#\s*\[([a-z_]+)\]\s*$")


def read_sections(name: str) -> dict[str, list[str]]:
    """Raw entries of a lexicon file grouped by ``# [section]`` header (entries before the first header go to
    ``"default"``). Comments and blank lines are removed; entries are not folded."""
    text = resources.files(lx.__name__).joinpath(name).read_text(encoding="utf-8")
    out: dict[str, list[str]] = {}
    current = "default"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = _SECTION_RE.match(line)
            if m:
                current = m.group(1)
            continue
        out.setdefault(current, []).append(line)
    return out


def _fold_set(entries: list[str]) -> frozenset[str]:
    return frozenset(f for f in (fold_word(e) for e in entries) if f)


def _form_key(surface: str) -> tuple[str, bool]:
    """Key of a legal form: folded, inner dots removed, with a flag for a trailing dot ("L.P." -> ("lp", True))."""
    low = fold_word(surface)
    dotted = low.endswith(".")
    low = low.replace(".", "").replace(" ", "")
    return low, dotted


@dataclass(frozen=True)
class Bundle:
    """Every word list of one language, folded (lower case, no accents)."""

    lang: str
    first_names: frozenset[str]            # strong first-name signal (a person alone, with a cue)
    all_first_names: frozenset[str]        # every first name, the ambiguous ones included
    first_name_sex: dict[str, str]         # folded name -> "F" | "M" | "U"
    nicknames: dict[str, frozenset[str]]   # full first name -> its diminutives that are not prefixes
    stopwords: frozenset[str]
    months_days: frozenset[str]
    greetings: frozenset[str]
    titles: frozenset[str]
    common_words: frozenset[str]           # common words that are also surnames
    vocab: frozenset[str]                  # capitalised common words: never a name by themselves
    places: frozenset[str]
    acronyms: frozenset[str]
    legal_forms: dict[str, str]            # form key -> "strong" | "weak" ("inc", "co", "co." ...)
    legal_forms_spelled: tuple[tuple[str, ...], ...]  # multi-word forms as folded token tuples
    org_suffixes: frozenset[str]
    org_generic: frozenset[str]
    org_triggers: frozenset[str]
    whitelist_phrases: tuple[str, ...]
    legal_terms: frozenset[str]
    roles: frozenset[str]
    #: v0.4 (P1): the public tools and vendors of the whitelist ([vendors] section; a subset of
    #: ``whitelist_phrases``). English only; the French bundle has none.
    vendor_phrases: frozenset[str] = frozenset()
    #: 0.4.5 (close-out of round 2, N2): frequent surnames that are no first name and no English word of the lists
    #: (``en_surnames.txt``). English only; the French bundle has none.
    surname_role: frozenset[str] = frozenset()
    #: Fix of the round 3 review (L04): legal forms that are a form only when written in capitals or with full
    #: stops ("IKE", "SIA", "O.E."). In any other writing the word is an ordinary word or a name ("Ike", "Sia"),
    #: so these keys are NOT in ``legal_forms``. English only; the French bundle has none.
    legal_forms_caps: frozenset[str] = frozenset()

    @property
    def excluded(self) -> frozenset[str]:
        """Words that are never a name word in this language."""
        return frozenset(self.stopwords | self.months_days | self.greetings | self.titles | self.legal_terms
                         | self.roles | frozenset(self.legal_forms) | self.org_triggers)


def _load_en() -> Bundle:
    fn = read_sections("en_first_names.txt")
    sex: dict[str, str] = {}
    for sec in ("census", "supplement", "broad", "default"):  # v0.4.5: "broad" (Faker lists, MIT)
        for entry in fn.get(sec, ()):
            name, _, s = entry.partition("\t")
            name = fold_word(name.strip())
            if not name or "=" in entry:
                continue
            s = (s.strip() or "U").upper()[:1]
            sex[name] = s if s in "FMU" else "U"
    nick: dict[str, set[str]] = {}
    for entry in fn.get("nicknames", ()):
        short, sep, full = entry.partition("=")
        short, full = fold_word(short), fold_word(full)
        if sep and short and full:
            nick.setdefault(full, set()).add(short)
            sex.setdefault(short, sex.get(full, "U"))
    sw = read_sections("en_stopwords.txt")
    cw = read_sections("en_common_words.txt")
    lf = read_sections("en_legal_forms.txt")
    wl = read_sections("en_whitelist.txt")
    forms: dict[str, str] = {}
    caps_forms: set[str] = set()
    spelled: list[tuple[str, ...]] = []
    for entry in lf.get("forms", ()):
        form, _, strength = entry.partition("\t")
        form = form.strip()
        if " " in form:
            toks = phrase_tokens(form)
            if toks:
                spelled.append(toks)
            continue
        key, dotted = _form_key(form)
        strength = strength.strip().lower() or "strong"
        if strength == "caps":
            caps_forms.add(key)
            continue
        forms[key + ("." if dotted else "")] = "weak" if strength == "weak" else "strong"
    stop = _fold_set(sw.get("stopwords", []))
    months = _fold_set(sw.get("months_days", []))
    greet = _fold_set(sw.get("greetings", []))
    titles = _fold_set(sw.get("titles", []))
    common = _fold_set(cw.get("common", []))
    vocab = _fold_set(cw.get("vocab", []))
    places = _fold_set(cw.get("places", []))
    acr = _fold_set(cw.get("acronyms", []))
    suffixes = _fold_set(lf.get("suffix", []))
    generic = _fold_set(lf.get("generic", []))
    triggers = _fold_set(lf.get("trigger", []))
    legal = _fold_set(wl.get("legal_terms", []))
    roles = _fold_set(wl.get("roles", []))
    vendors = _fold_set(wl.get("vendors", []))
    whitelist = tuple(sorted(_fold_set(wl.get("whitelist", [])) | vendors))
    all_first = frozenset(sex)
    ambiguous = stop | months | greet | titles | common | vocab | places | acr | legal | roles | suffixes \
        | generic | frozenset(forms) | triggers
    strong = frozenset(n for n in all_first if n not in ambiguous and len(n) >= 3)
    sur = _fold_set(read_sections("en_surnames.txt").get("default", []))
    surname_role = frozenset(n for n in sur if n not in all_first and n not in ambiguous and len(n) >= 3)
    return Bundle(
        lang="en", first_names=strong, all_first_names=all_first, first_name_sex=sex,
        nicknames={k: frozenset(v) for k, v in nick.items()}, stopwords=stop, months_days=months,
        greetings=greet, titles=titles, common_words=common, vocab=vocab, places=places, acronyms=acr,
        legal_forms=forms, legal_forms_spelled=tuple(spelled), org_suffixes=suffixes, org_generic=generic,
        org_triggers=triggers, whitelist_phrases=whitelist, legal_terms=legal, roles=roles,
        vendor_phrases=vendors, surname_role=surname_role,
        legal_forms_caps=frozenset(k for k in caps_forms if k not in forms),
    )


def _optional_set(name: str) -> frozenset[str]:
    """A folded set from an optional lexicon file (another owner may add it later)."""
    try:
        return frozenset(f for f in (fold_word(x) for x in lx.read_lines(name)) if f)
    except (FileNotFoundError, OSError):
        return frozenset()


def _load_fr() -> Bundle:
    from . import names as nm  # local import: names.py must stay importable without this module

    forms = {k.replace(".", "") + ("." if k.endswith(".") else ""): v for k, v in nm.LEGAL_FORMS.items()}
    return Bundle(
        lang="fr", first_names=lx.first_names(), all_first_names=lx.all_first_names(), first_name_sex={},
        nicknames=lx.nicknames(), stopwords=lx.stopwords(), months_days=lx.months_days(),
        greetings=frozenset(nm._GREETINGS), titles=nm.TITLE_WORDS, common_words=lx.common_words(),
        vocab=_optional_set("vocab_fr.txt"), places=_optional_set("places_fr.txt") | frozenset(nm._PLACE_WORDS),
        acronyms=lx.acronym_stoplist() | lx.instrument_terms(), legal_forms=forms, legal_forms_spelled=(),
        org_suffixes=nm._ORG_SUFFIXES, org_generic=nm.ORG_GENERIC, org_triggers=nm.ORG_TRIGGERS,
        whitelist_phrases=lx.whitelist_phrases(), legal_terms=lx.legal_terms(), roles=nm._ROLE_WORDS,
    )


@lru_cache(maxsize=None)
def _bundle(lang: str) -> Bundle:
    return _load_en() if lang == "en" else _load_fr()


def bundle(lang: str = "fr") -> Bundle:
    """The lexicon bundle of ``lang`` ("fr" or "en"), loaded once per process."""
    if lang == "en" or lang == "fr":  # B4 (0.4.5): the two usual calls, with no string work
        return _bundle(lang)
    return _bundle("en" if str(lang).lower().startswith("en") else "fr")


# ---------------------------------------------------------------------------
# 3. Word predicates (take a surface word and a bundle)
# ---------------------------------------------------------------------------

_ACRONYM_RE = re.compile(r"^[A-Z](?:[A-Z&.]){1,5}$")
_GENERATIONAL = frozenset({"jr", "sr", "ii", "iii", "iv", "junior", "senior"})
_CIVILITY = frozenset({"mr", "mrs", "ms", "mx", "miss", "dr", "prof", "professor", "madam", "madame", "mister",
                       "sir", "dame", "rev", "reverend", "hon", "honorable", "honourable", "esq"})
_PARTICLES_EN = frozenset({"de", "da", "di", "del", "della", "der", "van", "von", "la", "le", "du", "des", "dos",
                           "das", "bin", "ibn", "al", "el", "mac", "mc", "st", "te", "ten", "ter", "y",
                           # v0.4.5: Welsh patronymics (ap, ab, ferch, verch), Dutch "den", Arabic "bint"
                           "ap", "ab", "ferch", "verch", "den", "bint"})
# v0.4.5: particles also written with a capital inside a name ("Ó Murchadha", "Ní Dhubhghaill", "St. Aubyn", "Van Dyke",
# "De Luca"), or in capitals in a name written in capitals ("IOLO AP GWYNFOR"). Inside a name only: after a first
# name, a title or another name word, and before a name word.
_CAP_PARTICLES_EN = frozenset({"ap", "ab", "ferch", "verch", "ni", "nic", "o", "ui", "mhic", "ua", "mac", "mc", "st",
                               "de", "da", "di", "del", "della", "der", "den", "van", "von", "la", "le", "du", "dos",
                               "das", "bin", "ibn", "bint", "al", "el"})
# v0.4.5: the particles that by themselves show a Welsh or Irish name, also with an unknown first name: "X ap Y"
# (Welsh "son of"), "X ferch Y" ("daughter of"), Irish "X Ní Y", "X Ó Y", "X Uí Y". The Irish ones count only with
# their accent (an "O" or "Ni" without accent is ambiguous); "Nic" and "Mac" are also first names or words.
_PATRONYMIC_EN = frozenset({"ap", "ab", "ferch", "verch"})
# v0.4.5: labels of court forms, deeds, statements and records whose value is a person, at the start of a line,
# with their colon; and the conformed signature "/s/ Name" of US electronic filings (CM/ECF practice). The labels
# of a party ("party" group: claimant, defendant, tenant, client...) also take a company ("Defendant: Halvex
# Motors"), so there the first word must be a known first name; the person-only labels (witness, deponent,
# declarant, affiant, counsel, testator, deceased, signature, /s/) also take a first name the lexicon does not know.
_LABEL_PERSON_RE = re.compile(
    r"(?i)^[ \t>*\-|]*(?:(?:(?P<party>name[ \t]+of[ \t]+(?:client|applicant|claimant|defendant|respondent)|"
    r"client(?:[ \t]+name)?|execut(?:or|rix)|beneficiary|settlor|claimant|defendant|applicant|respondent|appellant|"
    r"petitioner|plaintiff|tenant|guarantor|borrower|attention|attn)|"
    r"name(?:[ \t]+of[ \t]+(?:deponent|witness|child|deceased|testator|employee|counsel))?|full[ \t]+name|counsel|"
    r"witness|deponent|declarant|affiant|testat(?:or|rix)|deceased|patient|child|employee|"
    r"signed(?:[ \t]+by)?|signature)[ \t]*:|/s/)[ \t]*$")
_LABEL_MAX = 80  # a label line prefix longer than this is no label: the search reads at most this much
# v0.4.5: words that end the name of a place or a building, not a surname ("Hampton Wick", "Charlotte Square",
# "Warwick Castle"): the feature words of UK and US place names (Ordnance Survey Open Names local types, USPS
# Publication 28 street suffixes, English place-name elements). Words that are also frequent surnames (Hill, Green,
# Wood, Hall, Heath, Lane, Park, Marsh, Lake, Cross, Bay, Church, Lodge, Mills) are left out on purpose.
_PLACE_END_EN = frozenset({
    "castle", "wick", "abbey", "priory", "cathedral", "minster", "palace", "bridge", "quay", "wharf", "harbour",
    "harbor", "pier", "marina", "airport", "station", "junction", "reservoir", "estuary", "forest", "moor", "downs",
    "fen", "common", "vale", "valley", "gardens", "square", "crescent", "terrace", "parade", "circus", "barracks",
    "hospital", "college", "university", "school", "chapel", "village", "town", "city", "county", "borough",
    "island", "isle", "beach", "sands", "falls", "springs", "heights", "manor", "farm", "gate", "road", "avenue"})
# v0.4.5: a lower-case preposition of place right before a word ("in", "near", "into", "throughout", "across")
_PLACE_PREP_BEFORE_RE = re.compile(r"(?<![\w'’])(?:in|near|into|throughout|across)[ \t]+$")
# 0.4.5 (close-out of round 2, N2): the surname role. Verbs of a person after a surname alone ("Evans signed"),
# words of contact before it ("Call Rogers", "a letter from Simpson"), participles before "by" ("written by"),
# number words before a place ("three Rogers locations") and place words after a surname-role word.
_SURNAME_VERBS = frozenset({
    "said", "says", "signed", "signs", "agreed", "agrees", "wrote", "writes", "called", "calls", "confirmed",
    "confirms", "replied", "replies", "asked", "asks", "told", "tells", "emailed", "emails", "rang", "rings", "phoned",
    "attended", "attends", "accepted", "accepts", "refused", "refuses", "approved", "approves", "explained",
    "explains", "noted", "added", "argued", "argues", "stated", "testified", "recalled", "thinks", "thought",
    "knows", "knew", "wants", "wanted", "will", "would", "should", "can", "could", "must", "did", "does", "didn't",
    "doesn't", "won't", "can't", "has", "had", "sent", "sends", "met", "joined", "declined", "objected", "admitted",
    "denied", "claimed", "insisted", "suggested", "proposed", "prefers", "preferred", "arrived", "visited",
    "drafted", "reviewed", "checked", "witnessed", "instructed", "advised"})
_SURNAME_CUES = frozenset({"call", "ask", "tell", "email", "e-mail", "phone", "ring", "ping", "text", "cc", "bcc",
                           "thank", "thanks", "met", "meet", "inform", "remind", "chase", "contact", "from"})
_BY_VERBS = frozenset({"written", "drawn", "taken", "given", "sent", "made", "done", "seen", "sworn", "witnessed"})
_NUMBER_WORDS = frozenset({"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                           "several", "many", "both", "all", "some", "few"})
_SURNAME_PLACE_WORDS = _PLACE_END_EN | frozenset({
    "township", "parish", "county", "street", "lane", "place", "way", "drive", "close", "house", "hall", "court",
    "park", "building", "centre", "center", "plaza", "mall", "district", "region", "area", "locations", "location",
    "store", "stores", "branch", "branches", "site", "sites", "campus", "estate", "green", "hill"})
# 0.4.5 (N3): the procedures of "<office> in <procedure> of <company>" ("Trustee in Bankruptcy of")
_INSOLVENCY_PROCEDURES = frozenset({"bankruptcy", "liquidation", "administration", "receivership", "insolvency",
                                    "examinership", "sequestration"})
_PATRONYMIC_ACCENTED = frozenset({"ní", "ó", "uí"})
_NAME_CONNECT = frozenset({"&", "and", "of", "the", "for"})
# v0.4 (T3): the word of a firm name after "&" or "and" ("Halberd & Co.", "Velltry and Company")
_FIRM_WORDS = frozenset({"co", "company", "companies"})
# offices written after "Company" ("the Company Secretary"): never part of a firm name
_COMPANY_OFFICES = frozenset({"secretary", "secretaries", "director", "directors", "officer", "officers", "president",
                              "treasurer", "chairman", "chairwoman", "chairperson", "chair", "representative",
                              "representatives", "accountant", "auditor", "auditors", "seal", "stamp"})


def _low(word: str) -> str:
    return fold_word(word).rstrip(".")


def is_first_name(word: str, b: Bundle, *, strong: bool = True) -> bool:
    """``word`` is a first name of the language. ``strong=True``: one that is not also a common word, a place,
    a month or a title (a person on its own with a cue); ``strong=False``: any first name of the lexicon.
    Hyphenated first names count when every part is a first name."""
    low = _low(word)
    pool = b.first_names if strong else b.all_first_names
    if low in pool:
        return True
    if "-" in low:
        parts = [p for p in low.split("-") if p]
        return len(parts) > 1 and all(p in pool for p in parts)
    return False


def first_name_sex(word: str, b: Bundle) -> str:
    """``"F"``, ``"M"`` or ``"U"`` for a first name (``"U"`` when unknown)."""
    return b.first_name_sex.get(_low(word).split("-")[0], "U")


def is_stopword(word: str, b: Bundle) -> bool:
    return _low(word) in b.stopwords


def is_vocab_word(word: str, b: Bundle) -> bool:
    """A common word of the language (vocabulary, stop word, month, legal term): capitalised, it is still not a
    name by itself."""
    low = _low(word)
    return low in b.vocab or low in b.stopwords or low in b.months_days or low in b.legal_terms


def is_place(word: str, b: Bundle) -> bool:
    return _low(word) in b.places


def is_acronym(word: str, b: Bundle) -> bool:
    """An all-capital token of 2 to 6 letters, or a known acronym in any case: never a person."""
    w = word.rstrip(".")
    if _ACRONYM_RE.match(w) and sum(c.isalpha() for c in w) >= 2:
        return True
    return _low(word) in b.acronyms


def is_title(word: str, b: Bundle) -> bool:
    return _low(word) in b.titles


#: v0.4.5: "v." or "vs." right before a name: the name is a party of a case name (The Bluebook, OSCOLA).
_CASE_V_BEFORE_RE = re.compile(r"(?<![\w.])vs?\.?[ \t]{1,3}$")

#: v0.4.5: English legal forms also written in lower case after the name. Companies Act 2006 s.58 allows "p.l.c."
#: for "public limited company"; "Varrow Glassworks plc" is the usual style. Not an English word.
_LOWER_CASE_FORMS = frozenset({"plc"})


def legal_form(word: str, b: Bundle) -> Optional[str]:
    """``"strong"``, ``"weak"`` or ``None`` for a legal form token ("Inc.", "LLC", "Ltd", "Co.", "S.A.").
    A short weak form (2 letters: "SA", "AG", "LP", "PC", "CO") must be written in capitals or with dots."""
    if "." not in word and word.isascii() and word.isalpha():
        key = word.lower()
        strength = b.legal_forms.get(key)
        if strength is None:
            if key in b.legal_forms_caps and word.isupper():
                strength = "weak"
            else:
                return None
        if not word[0].isupper() and not (b.lang == "en" and key in _LOWER_CASE_FORMS):
            return None
        if strength == "weak" and len(key) <= 2 and not word.isupper():
            return None
        return strength
    key, dotted = _form_key(word)
    if not key:
        return None
    strength = b.legal_forms.get(key + ".") if dotted else None
    if strength is None:
        strength = b.legal_forms.get(key)
    core = word.rstrip(".")
    letters = [c for c in core if c.isalpha()]
    # repair of the fix (L04): a full stop INSIDE the form ("I.K.E."), not the full stop of a sentence ("Ike.")
    if strength is None and key in b.legal_forms_caps and letters \
            and ("." in core or all(c.isupper() for c in letters)):
        strength = "weak"  # a capitals-only form: "IKE", "SIA", "O.E."; "Ike" and "Sia" are names
    if strength is None:
        return None
    if not letters or not letters[0].isupper() and not (b.lang == "en" and key in _LOWER_CASE_FORMS):
        return None
    if strength == "weak" and len(key) <= 2 and not dotted and not all(c.isupper() for c in letters):
        return None
    return strength


def is_name_word(word: str, b: Bundle, *, kind: str = "PERSON", allow_common: bool = True,
                 allow_place: bool = True) -> bool:
    """A capitalised word that can be part of a name of ``kind``.

    PERSON: not a stop word, month, greeting, title, legal term, role, legal form, company suffix, acronym;
    a vocabulary word only when it is also a surname-like common word (``allow_common``), a place
    (``allow_place``) or a first name. ORG: not a stop word, month, greeting, title, legal form or acronym of
    2 letters; vocabulary and generic words are accepted (the company needs a distinctive word elsewhere).
    """
    core = word.rstrip(".")
    letters = sum(c.isalpha() for c in core)
    if letters < 2 or not core[:1].isupper():
        return False
    low = _low(word)
    if kind == "ORG":
        if legal_form(word, b) or low in b.legal_forms:
            return False
        if low in b.months_days or low in b.greetings or low in _CIVILITY:
            return False
        if low in b.stopwords:
            return (len(low) == 2 and core.isupper()) or low in b.org_generic  # "IT Services", "First National"
        return True
    if low in b.stopwords or low in b.months_days or low in b.greetings or low in b.titles:
        return False
    if legal_form(word, b) or low in b.legal_forms:
        return False
    if low in b.legal_terms or low in b.roles or low in b.org_suffixes or low in b.org_generic:
        return False
    if is_acronym(word, b) and "-" not in core:
        return False
    if low in b.vocab:
        if allow_common and low in b.common_words:
            return True
        if allow_place and low in b.places:
            return True
        return low in b.all_first_names
    if low in b.places and not allow_place:
        return False
    return True


def is_org_word(word: str, b: Bundle) -> bool:
    return word == "&" or is_name_word(word, b, kind="ORG")


def is_distinctive(word: str, b: Bundle) -> bool:
    """A capitalised word that can only be a proper name: not a vocabulary, common, place, generic, legal,
    stop word, not a first name, not an acronym, at least 3 letters."""
    if not is_name_word(word, b, kind="ORG"):
        return False
    low = _low(word)
    core = word.rstrip(".")
    if sum(c.isalpha() for c in core) < 3 or is_acronym(word, b):
        return False
    return not (low in b.vocab or low in b.common_words or low in b.places or low in b.org_generic
                or low in b.org_suffixes or low in b.legal_terms or low in b.roles or low in b.all_first_names
                or low in b.acronyms)


def dictionary_word(tok: str, lang: str = "fr") -> bool:
    """A common, function, legal, calendar, place or generic business word, or a first name (folded token).
    The masker's ``_dictionary_word`` for the language."""
    b = bundle(lang)
    return (tok in b.vocab or tok in b.stopwords or tok in b.months_days or tok in b.legal_terms
            or tok in b.common_words or tok in b.places or tok in b.org_generic or tok in b.all_first_names
            or tok in b.titles or tok in b.greetings or tok in b.roles)


# ---------------------------------------------------------------------------
# 4. English name rules
# ---------------------------------------------------------------------------

_TOK_RE = re.compile(r"[^\W\d_](?:[^\W_]|['’\-](?=[^\W\d_]))*\.?|\d+(?:[:.]\d+)*|&")
_TOK_ASCII_RE = re.compile(r"[A-Za-z](?:[A-Za-z0-9]|['\-](?=[A-Za-z]))*\.?|[0-9]+(?:[:.][0-9]+)*|&")
_POSS_RE = re.compile(r"['’][sS]$")
_POSS_ENDS = frozenset({"'s", "'S", "’s", "’S"})
_DOT_ABBREV = frozenset({"mr", "mrs", "ms", "mx", "dr", "prof", "jr", "sr", "st", "inc", "corp", "co", "ltd",
                         "llc", "etc", "vs", "no", "e.g", "i.e", "capt", "lt", "sgt", "col", "gen", "rev", "hon",
                         "ave", "blvd", "rd", "pl", "ste", "apt", "dept", "div", "mt", "ft"})
_GAP_RE = re.compile(r"[   \uf020\"“”«»]*,?[   \uf020\"“”«»]*")
_COLUMN_RE = re.compile(r"\t|[   ]{3,}")
_LINE_RE = re.compile(r"[ \t  ]*,?[ \t  ]*\r?\n[ \t  ]*")
# v0.4 (T8): the cell separator of the product's table readings ("|") starts a cell as a line break starts a line
_SENT_END_RE = re.compile(r"(?:^|[.!?…]|\n|\|)[\s\"“”«»()\-–—•*]*$")
_PLACE_BEFORE = frozenset({"lake", "fort", "mount", "mt", "port", "saint", "st", "san", "santa", "cape", "camp",
                           "point", "los", "las", "el", "la", "new", "north", "south", "east", "west"})
_BUSINESS_NOUNS = frozenset({
    "ceo", "cfo", "cto", "coo", "cmo", "cio", "board", "revenue", "revenues", "results", "earnings", "quarter",
    "q1", "q2", "q3", "q4", "team", "teams", "staff", "employees", "office", "offices", "headquarters", "hq",
    "shares", "stock", "ipo", "merger", "acquisition", "sales", "pipeline", "roadmap", "platform", "product",
    "products", "customers", "clients", "users", "api", "app", "website", "pricing", "contract", "contracts",
    "invoice", "invoices", "account", "policy", "policies", "management", "leadership", "founder", "founders",
    "brand", "logo", "fleet", "factory", "plant", "plants", "warehouse", "stores", "branches", "subsidiary",
    "subsidiaries", "parent", "growth", "margins", "valuation", "investors", "shareholders", "payroll",
    "servers", "data", "systems", "infrastructure", "network", "engineers", "developers", "support",
})
_TRIGGER_AT_LABELS = frozenset({"at", "joined", "joining"})
# v0.4.5 (legal): office words of job titles ("Chief Financial Officer", "Services Manager") and document words of
# document titles ("Support Services Agreement"); a clause heading line ("12. GOVERNING LAW").
_OFFICE_WORDS = frozenset({"officer", "officers", "director", "directors", "manager", "managers", "controller",
                           "counsel", "partner", "head", "lead", "coordinator", "administrator", "adviser", "advisor",
                           "consultant", "analyst", "engineer", "specialist", "supervisor", "clerk"})
_DOCUMENT_WORDS = frozenset({"agreement", "agreements", "contract", "deed", "terms", "policy", "schedule",
                             "addendum", "statement", "licence", "license", "memorandum", "plan", "letter", "notice",
                             "order", "exhibit", "annex", "appendix", "protocol", "charter", "rules"})
# Words of contract titles and job titles that the vocabulary lacks: the usual names of commercial contract types
# ("Master Services Agreement", "Data Processing Agreement" (GDPR art. 28), "Share Purchase Agreement",
# "Professional Services Agreement"; SEC Regulation S-K item 601(b)(10) exhibit titles) and of company officers
# ("Chief Executive Officer", "Vice President"). A fixed list: a word that is not here and not a dictionary word is
# distinctive, so "Orion Logistics Agreement" stays a company (an English noun ending is no proof).
_DOC_TITLE_WORDS = frozenset((
    "master framework umbrella standard general global mutual professional hosting processing implementation "
    "partnership consulting consultancy maintenance subscription distribution supply purchase sale sales lease "
    "loan settlement employment confidentiality non-disclosure nondisclosure shareholders shareholder share "
    "asset stock licensing franchise agency reseller outsourcing development marketing transfer collaboration "
    "cooperation co-operation engagement retainer indemnity guarantee security pledge facility credit separation "
    "severance release assignment novation amendment variation termination transition operating managed cloud "
    "technical technology construction installation escrow subcontract teaming services service support "
    "chief executive senior deputy assistant vice associate principal managing regional operating operations "
    "information compliance commercial human resources people product legal finance accounting procurement "
    "corporate company").split())
# Titles that are also adjectives or nouns of contract titles ("Master Services Agreement", "General Terms").
# Repair of round 2 (law_french S4): the word after "Lord" or "Lady" in the name of an office of state or of the
# bench (Lord Chief Justice, Lady Chief Justice, Lord Ordinary, Lord President, Lord Justice Clerk, Lord Advocate,
# Lord Chancellor, Lord Lyon, Lord Mayor, Lord Lieutenant, Lord Provost, Lord Chamberlain, Lord High Chancellor,
# Lord Privy Seal, Lord Speaker, Lord Commissioner, Lord Keeper, Lord Clerk Register, Lord Steward, Lord Warden).
# A judge's own name follows the next title word ("Lord Justice <name>") and is read from there.
_OFFICE_AFTER_LORD = frozenset({"chief", "ordinary", "president", "justice", "advocate", "chancellor", "lyon", "mayor",
                                "lieutenant", "provost", "chamberlain", "high", "privy", "speaker", "commissioner",
                                "keeper", "clerk", "steward", "warden", "justices", "commissioners"})
_TITLE_ADJECTIVES = frozenset({"master", "general", "major", "private", "president", "officer", "counsel"})
# Round 3 (legal lane): title words that are also ordinary adjectives or nouns ("Corporal Punishment", "Major
# Crimes", "Private Sector", "General Assembly", "Master Plan"). After one of them, ONE ordinary word of the public
# dictionary that is no first name and no surname-like common word is no person.
_RANK_TITLES_EN = frozenset({"corporal", "cpl", "major", "maj", "general", "gen", "private", "pvt", "master",
                             "captain", "capt", "colonel", "col", "sergeant", "sgt", "officer", "commander",
                             "lieutenant", "lt", "admiral", "brigadier", "marshal", "sheriff", "father", "brother",
                             "sister", "dean", "chancellor", "governor", "mayor", "president", "senator", "detective",
                             "det", "counsel"})


def _rank_noun(word: str, b: "Bundle", _nouns: frozenset = frozenset("""
    punishment punishments crime crimes offence offences offense offenses incident incidents accident accidents
    trauma injury injuries surgery works project projects shareholder shareholders hazard hazards change changes
    amendment amendments event events decision decisions issue issues concern concerns risk risks breach breaches
    defect defects default defaults repair repairs maintenance alteration alterations modification modifications
    assembly counsel meeting meetings terms conditions provisions principles partner partners manager managers
    ledger election elections data division comment comments rules regulation regulations obligations damages
    release practice order orders measures remarks background information secretary secretariat staff public
    interest licence license warranty warranties liability indemnity matters notes note overview requirements scope
    sector law life property parties party company companies limited equity placement key keys hearing session
    client clients bank banking label fund funds investment investments prosecution nuisance individuals persons
    entity entities plan agreement agreements services service copy file lease policy class schedule list record
    records franchise account accounts netting trust servicer contract contracts document documents training safety
    fees table court courts sale sales statement statements report reports duties duty powers power responsibilities
    functions function role roles position positions appointment appointments elect designate emeritus
    medicine dentistry education studies science sciences arts engineering management administration insurance
    healthcare health hospital hospitals school schools college university bedroom suite bathroom degree degrees
    thesis programme program course courses contractor contractors builder store stores merchandise league road
    hire residence wealth use room car vehicle vehicles land housing tenancy tenancies medical dental cadet
    cadets candidate candidates budget revenue expenses costs cost income tax taxes ledgers journal journals
    inspection inspections audit audits review reviews update updates discussion points enquiries
    inquiry inquiries questions feedback knowledge consensus strike strikes purpose purposes
    tier tiers level levels grade grades band bands category categories group groups team teams unit units
    department departments office offices dining planning building buildings counselling counseling nursing
    teaching trading lending funding staffing reporting accounting manufacturing marketing sentencing policing
    licensing listing pricing billing briefing filing ruling rulings findings proceedings pleadings holdings
    general principal clerk register roll member members prosecutor prosecutors command commands commanding
    commander commanders headquarters share shares roads route routes
""".split()), _suffixes: tuple = ("tion", "tions", "sion", "sions", "ment", "ments", "ness", "ship", "ism")) -> bool:
    """``word`` after a rank word makes a common phrase of legal English, no person ("Corporal Punishment", "Major
    Crimes", "Private Sector", "General Assembly", "Master Plan"). Fix of the round 3 review (L06): a closed list of
    the nouns that follow a rank word in legal and business English, and the dictionary words with the ending of an
    abstract noun ("Private Selection", "General Management": no surname has that form), in place of every word of
    the public dictionary. A surname that is also a dictionary word ("Major <surname>") is a person again; a word
    that is a first name or a surname-like common word is never such a noun."""
    low = _low(word)
    if not word[:1].isupper() or word.isupper() or low in b.all_first_names or low in b.common_words:
        return False
    if low in _nouns or low in _INSTITUTION_HEADS:
        return True  # (also the head word of a court or a public body: "General Council", "General Directorate")
    if len(low) > 6 and low.endswith(_suffixes):
        from . import en_cross_guard  # local: en_cross_guard imports this module

        return en_cross_guard.dictionary_word(low)
    return False
# 0.4.5 (close-out of round 2, N9): ordinal words that start US bank names ("Second ... Bank, N.A.")
_ORDINAL_WORDS = frozenset({"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
                            "tenth", "eleventh", "twelfth"})
# 0.4.5 (close-out of round 2, N11): the head noun of a named site after its type word ("Technology Campus",
# "Retail Park", "Industrial Estate", "Trading Estate", "Business Centre": Ordnance Survey Open Names local types of
# business and industrial sites). A site name is masked whole, never in part.
_SITE_HEADS = frozenset({"campus", "park", "estate", "centre", "center", "village", "quarter", "hub"})
# 0.4.5 (close-out of round 2, N8): the heads of member bodies of the [suffix] list (clubs, societies, associations,
# pension schemes). They make a company only with a word of their own name ("Halberton Golf Club"), never with plain
# or place words alone ("the Royal Society", "the Residents Association", "Leeds Golf Club" stays a public name).
_MEMBER_BODY_HEADS = frozenset({"club", "society", "association", "scheme"})
# 0.4.5 (close-out of round 2, N4): head words of courts, court lists, chambers and public bodies. After a title
# adjective ("General Regulatory Chamber") or after "and Companies" ("Insolvency and Companies List") they end the
# name of a body, never of a person or a firm (HMCTS court and list names; Tribunals, Courts and Enforcement Act 2007).
_COURT_LIST_HEADS = frozenset({"list", "court", "courts", "judge", "registrar", "division", "bench", "chamber"})
_INSTITUTION_HEADS = _COURT_LIST_HEADS | frozenset({
    "chambers", "tribunal", "committee", "council", "board", "office", "department", "commission", "authority",
    "agency", "service", "registry", "panel", "assembly", "synod", "directorate", "inspectorate"})
_PREPOSITIONS = frozenset({"to", "of", "for", "at", "in", "on", "by", "from", "with", "per", "into", "upon"})
_HEADING_LINE_RE = re.compile(
    r"[ \t]*(?P<num>(?:\d{1,3}(?:\.\d{1,3})*\.?|[A-Z]\.|[IVXivx]{1,5}\.|\(?[a-zA-Z0-9]{1,3}\))[ \t]+)?"
    r"(?P<h>[A-Z][A-Z'’\-&]*(?:[ \t]+(?:[A-Z][A-Z'’\-&]*|&)){0,7})[ \t]*:?[ \t]*"
)
# The next non-empty line opens with a clause number ("4.1 ", "4. ", "(a) ").
_NEXT_CLAUSE_LINE_RE = re.compile(r"(?:[ \t]*\r?\n){1,3}[ \t]*(?:\d{1,3}\.(?:\d{1,3}\.?)*|\([a-z0-9]{1,3}\))[ \t]")
# Words right after a sentence-initial first name that make it an imperative verb ("Ping me", "Bill them").
_IMPERATIVE_OBJECTS = frozenset({"me", "him", "her", "them", "us", "it", "the", "a", "an", "this", "that", "these",
                                 "those", "my", "your", "our", "his", "their", "its", "everyone", "everybody",
                                 "someone", "anyone", "all", "each", "every", "both", "yourself", "myself"})
_SPEAKER_PREFIX_RE = re.compile(r"[\s\[\]()<>*•\-–—\d:.,]*(?:[AaPp][Mm][\s\]):]*)?")
_ORG_OF_HEADS = frozenset({"bank", "university", "college", "institute", "school", "hospital", "church", "museum",
                           "society", "association", "federation", "academy", "foundation", "order", "house",
                           "brotherhood", "sisters", "friends", "guild", "chamber", "club"})
# v0.4 (T5, FM4): the two-letter postal codes of the US states, the federal district and the territories (USPS,
# public data). A code that is also a short legal form ("CO", "NV") is the state after a place name.
_US_STATE_CODES = frozenset((
    "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok "
    "or pa ri sc sd tn tx ut vt va wa wv wi wy dc pr gu vi as mp").split())
# v0.4.5 (legal): names of jurisdictions (US states, the federal district and territories: USPS Publication 28
# appendix B; the UK nations, Ireland, the Crown dependencies; Canadian provinces and territories; Australian
# states), lower case. "a Delaware corporation", "an Ontario corporation", "the laws of England and Wales": the
# place of incorporation or of the law, never the name of a company.
_JURISDICTIONS = frozenset((
    "alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|hawaii|idaho|"
    "illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    "mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|new mexico|new york|north carolina|"
    "north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|"
    "utah|vermont|virginia|washington|west virginia|wisconsin|wyoming|district of columbia|puerto rico|guam|"
    "american samoa|northern mariana islands|u.s. virgin islands|united states|england|wales|scotland|"
    "northern ireland|england and wales|ireland|isle of man|jersey|guernsey|ontario|quebec|british columbia|"
    "alberta|manitoba|saskatchewan|nova scotia|new brunswick|newfoundland and labrador|prince edward island|"
    "yukon|nunavut|northwest territories|new south wales|victoria|queensland|tasmania|western australia|"
    "south australia|cayman islands|british virgin islands|bermuda").split("|"))
_STATE_AFTER_RE = re.compile(r"[ \t ]*(?:\d{5}(?:-\d{4})?(?!\d)|/[ \t]*[A-Z]{2}(?![A-Za-z]))")
_CODE_GLUE_RE = re.compile(r"-[A-Za-z0-9]*\d")


@dataclass(slots=True)
class _Tok:
    text: str
    start: int
    end: int
    low: str
    cap: bool
    upper: bool
    initial: bool = False
    dot: bool = False
    sent_end: bool = False
    digit: bool = False
    amp: bool = False
    poss: bool = False        # an English possessive "'s" was stripped
    comma: bool = False       # a comma sits between the previous token and this one
    newline: bool = False     # a line break sits between the previous token and this one
    column: bool = False      # a column gap (tab, 3+ spaces) sits before this one
    colon_after: bool = False  # the token is directly followed by ":"
    raw_end: int = 0           # end of the token with its possessive ("'s") included
    memo: Optional[dict] = None  # cached predicate results for this token


def _tokenize(text: str) -> list[_Tok]:
    out: list[_Tok] = []
    out_append = out.append
    n_text = len(text)
    is_ascii = text.isascii()
    poss_ends = _POSS_ENDS
    dot_abbrev = _DOT_ABBREV
    tok_cls = _Tok
    col_search = _COLUMN_RE.search
    prev_raw_end = -1
    tok_re = _TOK_ASCII_RE if is_ascii else _TOK_RE
    for m in tok_re.finditer(text):
        s, e = m.span()
        raw = text[s:e]
        if is_ascii and raw.isalpha():
            if raw.islower():
                t = tok_cls(raw, s, e, raw, False, False, False, False, False, False, False, False,
                            False, False, False, e < n_text and text[e] == ":", e)
            else:
                t = tok_cls(raw, s, e, raw.lower(), raw[0].isupper(), len(raw) >= 2 and raw.isupper(),
                            False, False, False, False, False, False, False, False, False,
                            e < n_text and text[e] == ":", e)
        elif raw == "&":
            t = tok_cls(raw, s, e, "&", False, False, False, False, False, False, True, False,
                        False, False, False, False, e)
        elif raw[0].isdigit():
            t = tok_cls(raw, s, e, raw, False, False, False, False, False, True, False, False,
                        False, False, False, False, e)
        else:
            poss = False
            raw_end = e
            # speed (0.4.5 repair of round 2): the same test as _POSS_RE.search(raw), with no pattern call
            if raw[-2:] in poss_ends and len(raw) > 3 and not (e < n_text and text[e].isalnum()):
                raw, e, poss = raw[:-2], e - 2, True
            dot = raw.endswith(".")
            base = raw[:-1] if dot else raw
            if (is_ascii or base.isascii()) and base.isalpha():
                low = base.lower()
                cap = base[0].isupper()
                n_letters = len(base)
                upper = n_letters >= 2 and base.isupper()
                has_inner_dot = False
            else:
                low = fold_word(base)
                letters = [c for c in base if c.isalpha()]
                cap = base[:1].isupper()
                n_letters = len(letters)
                upper = n_letters >= 2 and all(c.isupper() for c in letters)
                has_inner_dot = "." in base
            initial = False
            tok_dot = False
            sent_end = False
            if dot:
                if n_letters == 1 and cap:
                    initial = tok_dot = True
                elif low in dot_abbrev or (n_letters <= 4 and upper and has_inner_dot):
                    tok_dot = True
                else:
                    sent_end = True
                    raw = base
                    e -= 1
                    raw_end = e
            if initial and out and out[-1].initial and text[out[-1].end:s] in ("", "-"):
                prev = out[-1]
                out[-1] = tok_cls(text[prev.start:e], prev.start, e, prev.low + low, True, False,
                                  initial=True, dot=True, comma=prev.comma, newline=prev.newline,
                                  column=prev.column, raw_end=raw_end)
                prev_raw_end = raw_end
                continue
            t = tok_cls(raw, s, e, low, cap, upper, initial=initial, dot=tok_dot, sent_end=sent_end,
                        poss=poss, colon_after=(e < n_text and text[e] == ":"), raw_end=raw_end)
        if prev_raw_end >= 0:
            if not (s == prev_raw_end + 1 and text[prev_raw_end] == " "):
                gap = text[prev_raw_end:s]
                t.comma = "," in gap
                t.newline = "\n" in gap or "\r" in gap
                # speed: a column gap is a tab or three spaces or more, so a shorter gap with no tab is none
                t.column = ("\t" in gap or len(gap) >= 3) and bool(col_search(gap))
        out_append(t)
        prev_raw_end = t.raw_end
    return out


# v0.4 (T2): a nickname between single quotes or brackets inside a name ("Ottilie 'Otti' Wrexley", "Cornelius
# (Neil) Quenby"): the quote or the bracket is a delimiter, not a run break (double quotes already are, _GAP_RE).
_NICK_PAIRS = {"'": "'’", "‘": "’'", "(": ")", "[": "]"}
_NICK_OPEN_GAP_RE = re.compile(r"[ \t ]+(['‘(\[])")
_NICK_CLOSE_GAP_RE = re.compile(r"(['’)\]])[ \t ]+")


def _nickname_open(text: str, prev: _Tok, t: _Tok) -> bool:
    """``t`` is a one-word nickname between quotes or brackets right after the name word ``prev``: a capitalised
    first name of the lexicon or a short form of ``prev`` ("Otti" of "Ottilie"), closed right after it."""
    m = _NICK_OPEN_GAP_RE.fullmatch(text[prev.raw_end:t.start])
    if m is None or not prev.cap or not t.cap or t.digit or t.amp or t.initial or t.dot or t.poss:
        return False
    close = text[t.end:t.end + 1]
    if not close or close not in _NICK_PAIRS[m.group(1)]:
        return False
    if t.end + 1 < len(text) and text[t.end + 1].isalnum():
        return False
    b = bundle("en")
    if is_first_name(t.text, b, strong=False) or (len(t.low) >= 2 and prev.low.startswith(t.low)):
        return True
    # 0.4.6 (Track 3): a bracketed maiden/middle/alias name inside a person's name ("Ms Laetitia Cardier (Sabiha)
    # Bakırcı") when non-ALL-CAPS, not a common/legal/role/acronym word, and followed by a capitalised surname.
    if m.group(1) == "(" and not t.upper and len(t.low) >= 3 \
            and t.low not in b.vocab and t.low not in b.legal_terms and t.low not in b.roles \
            and t.low not in b.org_generic and t.low not in b.org_suffixes and t.low not in b.acronyms \
            and t.low not in b.stopwords and t.low not in b.months_days:
        after = _NICK_CLOSE_GAP_RE.match(text, t.end)
        if after is not None and after.end() < len(text) and text[after.end()].isupper():
            return True
    return False


def _runs(text: str, toks: list[_Tok]) -> list[list[_Tok]]:
    """Runs of tokens separated only by spaces, quotes and commas; a sentence end, a line break, a column gap
    or any other punctuation starts a new run. v0.4 (T2): a nickname between single quotes or brackets after a
    name word stays in the run, and so does the capitalised word after its closing mark."""
    runs: list[list[_Tok]] = []
    cur: list[_Tok] = []
    nick: Optional[_Tok] = None
    for t in toks:
        if cur:
            prev = cur[-1]
            gap = text[prev.raw_end:t.start]
            # speed: one plain space is the usual gap (same answer as the full test below)
            same = gap == " " or (bool(_GAP_RE.fullmatch(gap)) and (bool(gap) or prev.dot or prev.initial)
                                  and not _COLUMN_RE.search(gap))
            if not same and not prev.sent_end:
                if _nickname_open(text, prev, t):
                    same, nick = True, t
                    cur.append(t)
                    continue
                if nick is prev and t.cap and _NICK_CLOSE_GAP_RE.fullmatch(gap) and all(
                        is_name_word(w, bundle("en"), allow_common=False, allow_place=False)
                        for w in ((t.text, t.text[:-1]) if t.low.endswith("s") and len(t.low) > 4 else (t.text,))):
                    same = True  # the family name after the nickname, never a common word or its plural ("'Otti' Logistics")
            if prev.sent_end or not same:
                runs.append(cur)
                cur = []
        nick = None
        cur.append(t)
    if cur:
        runs.append(cur)
    return runs


def _starts_sentence(text: str, pos: int) -> bool:
    return bool(_SENT_END_RE.search(text[max(0, pos - 40):pos]))


@lru_cache(maxsize=None)
def _spelled_index(lang: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    idx: dict[str, list[tuple[str, ...]]] = {}
    for phrase in bundle(lang).legal_forms_spelled:
        idx.setdefault(phrase[0], []).append(phrase)
    return {k: tuple(v) for k, v in idx.items()}


@lru_cache(maxsize=None)
def _form_keys_for(lang: str) -> frozenset[str]:
    b = bundle(lang)
    return frozenset(k.rstrip(".") for k in b.legal_forms) | b.legal_forms_caps


# 0.4.5 (close-out of round 2, N3): insolvency office-holders (Insolvency (England and Wales) Rules 2016, Insolvency
# Act 1986, US Bankruptcy Code) and other offices that act for a company or an estate, never a word of its name.
_OFFICE_HOLDERS = frozenset({
    "liquidator", "administrator", "receiver", "trustee", "nominee", "supervisor", "examiner", "conservator",
    "custodian", "executor", "executrix", "administratrix", "office-holder", "officeholder", "assignee",
    "intervenor", "intervener", "appellee", "appellant", "cross-appellant", "cross-appellee"})


# The party designations of court rules (CPR Parts 2, 19 and 20; FRCP 7, 13, 14 and 24; insolvency and family
# procedure): only these and the office-holders end the walk back over a company name. A profession in the plural
# ("Consulting Engineers", "Registered Agents", "Chartered Surveyors") is a word of the company name, not a caption.
_PARTY_ROLES = frozenset({
    "claimant", "defendant", "plaintiff", "respondent", "appellant", "appellee", "petitioner", "applicant",
    "complainant", "movant", "relator", "garnishee", "debtor", "creditor", "counterclaimant", "party", "parties"})


def _party_or_office_word(low: str, b: "Bundle") -> bool:
    parts = [p for p in re.split(r"[-/]", low) if p]
    if not parts:
        return False
    if len(parts) > 1 and parts[0] in ("counter", "cross", "third") and len(parts) == 2:
        parts = parts[1:]  # "counter-plaintiffs", "cross-appellant", "third-party" + role
    for p in parts:
        if p in ("counter", "cross"):
            continue
        sing = p[:-1] if p.endswith("s") and len(p) > 4 else p
        if not (p in _PARTY_ROLES or p in _OFFICE_HOLDERS or sing in _PARTY_ROLES or sing in _OFFICE_HOLDERS):
            return False
    return True


class _Rules:
    """One pass of the English rules over a text (holds the bundle and the output list)."""

    def __init__(self, text: str, b: Bundle):
        self.text = text
        self.b = b
        self.out: list[tuple[int, int, str, int, str]] = []
        self._form_keys: frozenset[str] = _form_keys_for(b.lang)
        self._spelled: dict[str, tuple[tuple[str, ...], ...]] = _spelled_index(b.lang)

    # --- token predicates -------------------------------------------------------------------------------

    @staticmethod
    def _memo(t: _Tok, key: str, compute):
        memo = t.memo
        if memo is None:
            memo = t.memo = {}
        v = memo.get(key)
        if v is None:
            v = memo[key] = compute()
        return v

    def person_word(self, t: _Tok, *, allow_common: bool = True, allow_place: bool = True) -> bool:
        if t.digit or t.amp or t.initial or not t.cap:
            return False
        key = f"pw{int(allow_common)}{int(allow_place)}"
        return self._memo(t, key, lambda: is_name_word(t.text, self.b, kind="PERSON", allow_common=allow_common,
                                                     allow_place=allow_place))

    def org_word(self, t: _Tok) -> bool:
        if t.digit or t.initial:
            return False
        return t.amp or self._memo(t, "ow", lambda: is_name_word(t.text, self.b, kind="ORG"))

    def party_or_office(self, t: _Tok) -> bool:
        """0.4.5 (close-out of round 2, N3): a party role or an insolvency office-holder written before a company
        name, also in the plural and as a compound ("Defendants/Counter-Plaintiffs", "Plaintiff-Appellee", "Joint
        Liquidators", "the Receivers of"): the walk back over a company name stops there, so the role stays
        readable and only the company is masked. Office-holders of the Insolvency (England and Wales) Rules 2016 and
        of the US Bankruptcy Code. Not in capitals (a heading or a name in capitals keeps the old reading)."""
        if t.upper or t.digit or t.initial or t.amp:
            return False
        return self._memo(t, "po", lambda: _party_or_office_word(t.low, self.b))

    def role_caption(self, t: _Tok) -> bool:
        """A party role written as a caption before a company, with no "of": a compound ("Defendants/Counter-
        Plaintiffs", "Plaintiff-Appellee") or the plural of a party role ("Defendants"). A single office word
        ("Trustee") may start a company name ("Trustee Savings Ltd"), so it stops the walk only before "of"."""
        if not self.party_or_office(t):
            return False
        low = t.low
        return "/" in low or "-" in low or (low.endswith("s") and low[:-1] in _PARTY_ROLES)

    def distinctive(self, t: _Tok) -> bool:
        return not (t.digit or t.amp or t.initial) and self._memo(t, "di", lambda: is_distinctive(t.text, self.b))

    def first(self, t: _Tok, *, strong: bool = True) -> bool:
        if t.digit or t.amp or t.initial or not t.cap:
            return False
        if t.low in self.b.months_days or t.low in self.b.titles:
            return False
        if strong and t.low in self.b.stopwords:
            return False
        return self._memo(t, "f1" if strong else "f0", lambda: is_first_name(t.text, self.b, strong=strong))

    def title(self, t: _Tok) -> bool:
        if t.digit or t.amp or t.initial or t.low not in self.b.titles:
            return False
        return t.cap or t.dot

    def form(self, t: _Tok) -> Optional[str]:
        if t.digit or t.amp or t.initial:
            return None
        if not t.dot and "." not in t.text and t.low not in self._form_keys:
            return None
        return self._memo(t, "lf", lambda: legal_form(t.text, self.b) or "") or None

    def dotted_form(self, run: list[_Tok], i: int) -> Optional[str]:
        """v0.4.5: a legal form written as letters with dots ("L.L.C.", "P.A.", "N.A.") is read as one initials
        token. It is a legal form when it is a listed form and no capitalised word follows it on the line (then the
        letters are the initials of a person: "Delphine P.A. Venn"). Not after a title word in the same name
        ("Lord <name> L.C.", "Sir <name> Q.C."): there the letters are an office or an honour."""
        t = run[i]
        if not t.initial or len(t.low) < 2 or self.b.lang != "en":
            return None
        k = i - 1
        while k >= 0 and k >= i - 6 and not (run[k + 1].comma or run[k + 1].newline or run[k + 1].column):
            if run[k].low in self.b.titles:
                return None
            k -= 1
        if i + 1 < len(run):
            nxt = run[i + 1]
            if nxt.cap and not (nxt.comma or nxt.newline or nxt.column):
                return None
        return legal_form(t.text, self.b)

    def state_before_form(self, run: list[_Tok], s: int, i: int) -> bool:
        """v0.4.5 (English): the only name words before the legal form ``run[i]`` are a place (a US state: "a
        Delaware LLC", "an Ohio P.A.") right after the article "a" or "an". The text names the state where a company
        is formed (US state business entity statutes), not the company."""
        if self.b.lang != "en" or s == 0 or s >= i:
            return False
        art = run[s - 1]
        if art.low not in ("a", "an"):
            return False
        words = [run[k] for k in range(s, i)]
        return all(w.cap and w.low in self.b.places for w in words) and len(words) <= 2

    def form_misread(self, run: list[_Tok], i: int) -> bool:
        """v0.4 (T5, FM4): the legal-form token ``run[i]``, written in capitals with no dot, is something else:
        the prefix of a code ("LTD-78Q4"), a US state code after a place ("Vennick Reach, CO 81099", "Vennick
        Reach CO/UT"), or one code of a list of capital codes ("HRM, LTD and payroll", "HRM, LTD, PAYX"). A form
        written in mixed
        case or with a dot ("Ltd", "Co.") is always a legal form."""
        t = run[i]
        if self.b.lang != "en" or not t.upper or t.dot:
            return False
        after = self.text[t.end:t.end + 16]
        if _CODE_GLUE_RE.match(after):
            return True
        if t.low in _US_STATE_CODES and len(t.low) == 2 and (t.comma or _STATE_AFTER_RE.match(after)):
            return True
        if i + 1 < len(run) and len(t.low) == 2 and not run[i + 1].comma and not run[i + 1].newline \
                and run[i + 1].upper and run[i + 1].low in _PREPOSITIONS and t.low in self.b.stopwords:
            # v0.4.5 (legal): "SAVE AS TO COSTS": an English word in a line of capitals, not a form. Merge: only a
            # form that is also an English word ("AS"); "<NAME> AG BY ..." keeps its legal form
            return True
        if t.comma and i > 0 and run[i - 1].upper and not self.form(run[i - 1]) and i + 1 < len(run):
            nxt = run[i + 1]
            if not nxt.newline and not nxt.column and not nxt.digit and (
                    (not nxt.cap and not nxt.amp and not nxt.comma) or (nxt.comma and nxt.upper)):
                return True
        return False

    def spelled_form_at(self, run: list[_Tok], i: int) -> int:
        """Length in tokens of a spelled-out legal form starting at ``run[i]``, else 0."""
        phrases = self._spelled.get(run[i].low)
        if not phrases:
            return 0
        n_run = len(run)
        for phrase in phrases:
            n = len(phrase)
            if i + n <= n_run and all(run[i + k].low == phrase[k] for k in range(1, n)):
                return n
        return 0

    def add(self, s: _Tok, e: _Tok, kind: str, prio: int, rule: str) -> None:
        if e.end > s.start:
            self.out.append((s.start, e.end, kind, prio, rule))

    # --- person spans ------------------------------------------------------------------------------------

    def particle(self, run: list[_Tok], k: int) -> bool:
        """``run[k]`` is a name particle: a lower-case one ("de", "van", "ap"), or v0.4.5 one written with a
        capital ("Ó", "Ní", "St.", "Van") that is followed by a capitalised word. Never a word in capitals."""
        t = run[k]
        if t.digit or t.amp or t.upper:
            return False
        if not t.cap:
            return t.low in _PARTICLES_EN and not t.initial
        # repair of round 2 (general B3): a particle followed by the same particle is no name ("Mac Mac")
        return t.low in _CAP_PARTICLES_EN and k + 1 < len(run) and run[k + 1].cap and not run[k + 1].upper \
            and not run[k + 1].comma and not run[k + 1].newline and run[k + 1].low != t.low

    def common_first(self, t: _Tok) -> bool:
        """v0.4.5: a capitalised first name of the lexicon that is also a common word, a month or a modal ("May",
        "Will", "Grant", "Hope"): a name only in a name context (after a courtesy title, before a surname)."""
        return t.cap and not t.upper and not (t.digit or t.amp or t.initial or t.poss) \
            and t.low in self.b.all_first_names and t.low not in self.b.titles

    def take_person(self, run: list[_Tok], j: int, *, max_words: int = 4, need_surname: bool = True,
                    allow_common: bool = True, lead_ok: bool = False) -> Optional[int]:
        """End index (exclusive) of a person name starting at ``run[j]``: name words, initials, particles between
        name words, a hyphenated surname, a generational suffix. ``need_surname``: at least one non-initial word.
        ``lead_ok`` (v0.4.5): the word before ``run[j]`` is a first name, so the name may start with a particle."""
        n = len(run)
        k = j
        words = 0
        last_name = -1
        while k < n and k - j < max_words + 2:
            t = run[k]
            if k > j and (t.comma or t.column or t.newline):
                break
            if t.initial and not (self.title(t)):
                k += 1
                continue
            if self.particle(run, k) and (k > j or lead_ok or (j > 0 and (
                    self.first(run[j - 1], strong=False) or self.title(run[j - 1])))):
                if t.low == "y" and words == 0:
                    break  # v0.4.5: Spanish "y" joins two surnames; right after a first name it is no particle
                m = k
                # at most 3 particle words in a row ("de la", "van der", "Mac an t-"): a longer run is no name,
                # and the walk stays linear on a long run of particles (repair of round 2, general B3)
                while m < n and m - k < 3 and self.particle(run, m) and not run[m].comma \
                        and (m == k or not run[m].newline):
                    m += 1
                if m < n and m > k and not run[m].comma and not run[m].newline and self.person_word(run[m]):
                    k = m
                    continue
                break
            if k > j and t.low in _GENERATIONAL and (t.cap or t.upper or t.dot):
                k += 1
                last_name = k
                break
            if self.person_word(t, allow_common=allow_common) and not self.title(t):
                words += 1
                k += 1
                last_name = k
                if t.poss:
                    break  # "Thurlowe's report": the possessive ends the name
                continue
            break
        if last_name < 0 or (need_surname and words == 0):
            return None
        return last_name

    def rule_titles(self, run: list[_Tok]) -> None:
        for i, t in enumerate(run):
            if not self.title(t) or i + 1 >= len(run):
                continue
            nxt = run[i + 1]
            if nxt.comma or nxt.newline:
                continue
            if self.b.lang == "en" and t.low in ("lord", "lady") and nxt.low in _OFFICE_AFTER_LORD and nxt.cap:
                continue  # repair of round 2 (law_french S4): "Lord Chief Justice", "Lord Ordinary": an office
            end = self.take_person(run, i + 1)
            if end is None and nxt.initial and i + 2 < len(run):
                end = self.take_person(run, i + 2)
            if end is None and t.low in _CIVILITY and self.common_first(nxt) and i + 2 < len(run):
                # v0.4.5: a first name that is also a common word, right after a courtesy title and before a
                # surname, is part of the name ("Mr Will Thornbury", "Mrs May de Vere")
                end = self.take_person(run, i + 2, lead_ok=True)
            if end is None:
                continue
            if self.b.lang == "en" and t.low in _TITLE_ADJECTIVES and run[end - 1].low in _INSTITUTION_HEADS \
                    and all(self.title_word(run[k]) or self.plain_word(run[k]) for k in range(i + 1, end - 1)):
                continue  # 0.4.5 (N4): "General Regulatory Chamber", "General Medical Council": a body, no person
            if self.b.lang == "en" and end == i + 2 and t.low in _RANK_TITLES_EN and _rank_noun(run[i + 1].text, self.b):
                continue  # round 3 (legal): "Corporal Punishment", "Major Crimes": a rank word and a noun, no person
            if t.low in _TITLE_ADJECTIVES and self.document_title_after(run, end) \
                    and all(self.title_word(run[k]) for k in range(i + 1, end)):
                # v0.4.5 (legal): "Master Hosting and Support Services Agreement", a contract title. Merge: only
                # when every word after the title word is a word of a title, so "Major <surname> Statement" is
                # still a person
                continue
            self.add(run[i + 1], run[end - 1], "PERSON", 5, "title")

    def document_title_after(self, run: list[_Tok], k: int) -> bool:
        """v0.4.5 (legal): capitalised words and connectors from ``run[k]`` lead to a document word."""
        for j in range(k, min(len(run), k + 6)):
            w = run[j]
            if w.comma or w.newline or w.column:
                return False
            if w.cap and w.low in _DOCUMENT_WORDS:
                return True
            if not (w.cap or w.amp or w.low in _NAME_CONNECT):
                return False
        return False

    def rule_first_particle(self, run: list[_Tok]) -> None:
        """v0.4.5: a first name that is also a month or a common word, followed by a lower-case particle and a
        surname ("May de Vere", "April van Loon"): the particle is a name context, so the pair is a person."""
        n = len(run)
        for i, t in enumerate(run):
            if i + 2 >= n or not self.common_first(t) or self.first(t, strong=False):
                continue  # the plain first names are handled by rule_first_last
            if i > 0 and (run[i - 1].digit or self.title(run[i - 1])) and not t.comma:
                continue  # "3 May van ..." is a date; after a title the title rule decides
            nxt = run[i + 1]
            if nxt.cap or nxt.comma or nxt.newline or nxt.low == "y" or nxt.low not in _PARTICLES_EN:
                continue
            end = self.take_person(run, i + 1, lead_ok=True)
            if end is not None:
                self.add(t, run[end - 1], "PERSON", 4, "first_name")

    def rule_label_person(self, run: list[_Tok]) -> None:
        """v0.4.5: a person written after a label of a legal form or record whose value is a person ("Counsel:",
        "Witness:", "Deponent:", "Name of client:") or after the conformed signature "/s/" of US court filings
        (CM/ECF practice), with a first name the lexicon does not know: 2 to 4 capitalised name words alone up to
        the end of the line, a comma or a bracket. Not a company (a legal form or a company word ends it)."""
        if not run or not run[0].cap:
            return
        start = run[0].start
        ls = self.text.rfind("\n", max(0, start - _LABEL_MAX), start)
        if ls < 0 and start > _LABEL_MAX:
            return
        label = _LABEL_PERSON_RE.search(self.text[ls + 1:start])
        if not label:
            return
        upper = run[0].upper  # v0.4.5: a value written in capitals ("WITNESS: FFION ELLERBY") is read in capitals
        n = len(run)
        k = 0
        while k < n and k < 4 and not (k and (run[k].comma or run[k].newline or run[k].column)):
            t = run[k]
            if upper:
                ok = self.name_word_as_written(t, True)
            else:
                ok = t.cap and not t.upper and not t.poss and self.person_word(t, allow_place=False)
            if not ok and not (k and not upper and self.particle(run, k)) \
                    and not (k and upper and t.low in _PATRONYMIC_EN):
                break
            k += 1
        if k < 2 or self.particle(run, k - 1) or run[k - 1].low in _PATRONYMIC_EN:
            return
        f0 = run[0].low
        first_known = f0 in self.b.all_first_names
        first_word = f0 in self.b.vocab or f0 in self.b.common_words or f0 in self.b.stopwords or f0 in self.b.places
        if label.group("party") and not first_known:
            return  # "Defendant: Halvex Motors": a party label needs a known first name
        last = run[k - 1]
        if last.low in self.b.vocab or last.low in self.b.places:
            return  # the surname must be a proper name, not a word ("Counsel: Senior Partner")
        if last.low in self.b.common_words and first_word:
            return  # "Claimant: Grace Church": a word before a surname-like word reads as a name of a place
        if k < n and not (run[k].comma or run[k].newline or run[k].column):
            return  # more words follow: a sentence or a company, not a name alone
        if self.text[run[k - 1].raw_end:run[k - 1].raw_end + 1] not in ("", "\n", "\r", ",", "(", " ", "\t", ";"):
            return
        self.add(run[0], run[k - 1], "PERSON", 4, "label_person")

    def name_word_as_written(self, t: _Tok, upper: bool) -> bool:
        """v0.4.5: a name word in the case of its name: capitalised, or in capitals inside a name written in
        capitals (the capitals then hide the word: its capitalised form must be a name word)."""
        if t.digit or t.amp or t.initial or t.poss and upper:
            return False
        if upper:
            return t.upper and t.low not in self.b.vocab and is_name_word(
                t.text[:1] + t.text[1:].lower(), self.b, allow_common=False, allow_place=False)
        return not t.upper and self.person_word(t, allow_common=False, allow_place=False) \
            and t.low not in self.b.vocab

    def rule_patronymic(self, run: list[_Tok]) -> None:
        """v0.4.5: Welsh and Irish names with a patronymic particle, also with a first name the lexicon does not
        know: "Name ap Name", "Name ferch Name", "Name Ní Name", "Name Ó Name", and the same in capitals
        ("NAME AP NAME"). The particle is never an English word in this place."""
        n = len(run)
        for i, t in enumerate(run):
            if i == 0 or i + 1 >= n or t.comma or t.newline or run[i + 1].comma or run[i + 1].newline:
                continue
            raw = t.text.lower()
            if t.low in _PATRONYMIC_EN and (not t.cap or t.upper):
                upper = t.upper
            elif raw in _PATRONYMIC_ACCENTED and t.cap:
                upper = run[i - 1].upper and run[i + 1].upper
            else:
                continue
            left, right = run[i - 1], run[i + 1]
            if self.title(left) or not self.name_word_as_written(left, upper) \
                    or not self.name_word_as_written(right, upper):
                continue
            s = i - 1
            if s > 0 and not run[s].comma and not run[s].newline and not self.title(run[s - 1]) \
                    and self.name_word_as_written(run[s - 1], upper) \
                    and (upper or self.first(run[s - 1], strong=False)):
                s -= 1  # a second given name before it ("Name Name ap Name")
            self.add(run[s], right, "PERSON", 4, "patronymic")

    def rule_first_last(self, run: list[_Tok]) -> None:
        n = len(run)
        sentence_start = _starts_sentence(self.text, run[0].start)
        for i, t in enumerate(run):
            if not self.first(t, strong=False):
                continue
            if i > 0 and (self.title(run[i - 1]) or run[i - 1].low in _PLACE_BEFORE):
                continue
            if i > 0 and not t.comma and run[i - 1].cap and self.person_word(run[i - 1]) \
                    and not self.first(run[i - 1], strong=False) and run[i - 1].low not in self.b.common_words \
                    and not (i == 1 and sentence_start):
                continue  # "Northvale Priya": a capitalised non-name word before it (a heading), left to NER
            if t.low in self.b.stopwords and (i == 0 and sentence_start or t.upper):
                continue  # "Will Smith arrive?": a modal at the sentence start
            strong = self.first(t)
            if t.poss:
                continue  # "Priya's": the possessive rule
            if self.b.lang == "en" and ((i + 1 < n and run[i + 1].low == t.low) or (i > 0 and run[i - 1].low == t.low)):
                continue  # repair of round 2 (general B3): the same word twice is no first name and surname
            if i + 1 < n and run[i + 1].initial and (i + 2 >= n or not run[i + 2].cap or run[i + 2].comma):
                if strong:
                    self.add(t, run[i + 1], "PERSON", 3, "first_initial")
                continue
            end = self.take_person(run, i + 1)
            if end is None:
                if strong:
                    self.rule_first_alone(run, i)
                continue
            if run[i + 1].comma:
                continue
            sur = [run[k] for k in range(i + 1, end) if self.person_word(run[k])]
            if not sur:
                continue
            if t.upper != sur[-1].upper and t.upper and not sur[-1].upper:
                continue  # "PRIYA Thurlowe": an acronym or a heading word, not the English name order
            if sur[-1].low in _PLACE_END_EN and not sur[-1].upper:
                continue  # v0.4.5: "Hampton Wick", "Warwick Castle": a place, not a first name and a surname
            if not strong:
                weak_sur = all(s.low in self.b.common_words or s.low in self.b.places or s.low in self.b.vocab
                               for s in sur)
                if weak_sur and sentence_start and i == 0:
                    continue
            self.add(t, run[end - 1], "PERSON", 4, "first_name")

    def rule_first_alone(self, run: list[_Tok], i: int) -> None:
        """A strong first name on its own (chat, lists): a person, low priority. Not after a place word, a
        capitalised word or a possessive org cue, not when the next word is a capitalised vocabulary word that
        reads as a product line ("Priya Analytics" is handled by the company rules)."""
        t = run[i]
        if t.upper or t.poss and False:
            return
        if i > 0 and run[i - 1].digit and not t.comma:
            return  # v0.4.5: after a number ("7 Lon y Garn", a house number) a first name alone is a street word
        if t.newline and (i + 1 >= len(run) or run[i + 1].newline) and self._after_house_number_line(t.start):
            return  # v0.4.5: the post town line under "12 Some Street" (Royal Mail address layout), not a person
        if _PLACE_PREP_BEFORE_RE.search(self.text, max(0, t.start - 16), t.start):
            return  # v0.4.5: "the farm is in Bala", "near Florence": after a place preposition a lone name is a place
        n = len(run)
        if i + 1 < n and not run[i + 1].comma and run[i + 1].cap and not run[i + 1].initial \
                and (run[i + 1].low in self.b.org_suffixes or self.form(run[i + 1])):
            return
        if i + 1 < n and run[i + 1].cap and not run[i + 1].comma and not run[i + 1].newline \
                and not run[i + 1].digit and not self.first(run[i + 1], strong=False) and not run[i + 1].initial:
            return  # "Priya Update", "Grace Period": a capitalised word follows, the pair is not a name
        if _starts_sentence(self.text, t.start):
            # an imperative verb that is also a first name: "Ping me", "Mark the file", "Bill them", "Ping @tomas"
            # (integrator, v0.2: a sentence-initial first name followed by an object pronoun, a determiner or a
            # mention is a verb, not a person)
            nxt = run[i + 1] if i + 1 < n else None
            if nxt is not None and not nxt.cap and not nxt.comma and not nxt.newline and nxt.low in _IMPERATIVE_OBJECTS:
                return
            if re.match(r"[ \t]+<?@", self.text[t.raw_end:t.raw_end + 3]):
                return
        self.add(t, t, "PERSON", 2, "first_alone")

    def rule_surname_role(self, run: list[_Tok]) -> None:
        """0.4.5 (close-out of round 2, N2): a frequent surname of ``b.surname_role`` (no first name, no English
        word) names a person where English uses a surname alone for a person: before a verb of a person ("Evans
        signed"), after a verb of contact or "from" ("Call Rogers", "a letter from Simpson", "signed by Evans"), in a
        pair before such a verb ("Hughes and Watson agreed"), or as the first word of a two-word name before a name
        word that is no English word ("Thompson Okafor-Lyle"). Never in capitals, never a place ("Dixon, IL",
        "Robinson Township", "in Holland"), never after a number ("three Rogers locations"), never before a company
        word ("Hughes & Watson LLP" is the company rules' name)."""
        sr = self.b.surname_role
        if not sr:
            return
        n = len(run)
        for i, t in enumerate(run):
            if t.low not in sr or not t.cap or t.upper or t.poss or t.digit:
                continue
            if self._surname_place(run, i):
                continue
            nxt = run[i + 1] if i + 1 < n else None
            if nxt is not None and not nxt.comma and not nxt.newline and (
                    nxt.amp or nxt.low in _NAME_CONNECT and i + 2 < n and self.form(run[i + 2])
                    or (nxt.cap and (self.form(nxt) or nxt.low in self.b.org_suffixes))):
                continue  # a company: "Hughes & Watson LLP", "Jones Lang Holdings Ltd"
            if nxt is not None and nxt.cap and not nxt.comma and not nxt.newline and not nxt.column \
                    and self._surname_given(run, i):
                self.add(t, nxt, "PERSON", 4, "surname_given")
                continue
            prev = run[i - 1] if i > 0 else None
            if nxt is not None and not nxt.cap and not nxt.comma and nxt.low in _SURNAME_VERBS:
                self.add(t, t, "PERSON", 2, "surname_alone")
            elif prev is not None and not t.comma and (prev.low in _SURNAME_CUES or (
                    prev.low == "by" and i > 1 and (run[i - 2].low.endswith("ed") or run[i - 2].low in _BY_VERBS))):
                self.add(t, t, "PERSON", 2, "surname_alone")
            elif nxt is not None and nxt.low == "and" and not nxt.cap and i + 3 < n:
                y = run[i + 2]
                after = run[i + 3]
                if y.cap and not y.upper and not y.comma and (y.low in sr or self.first(y)) \
                        and not after.cap and after.low in _SURNAME_VERBS and not self._surname_place(run, i + 2):
                    self.add(t, t, "PERSON", 2, "surname_alone")
                    if y.low in sr:
                        self.add(y, y, "PERSON", 2, "surname_alone")

    def _surname_place(self, run: list[_Tok], i: int) -> bool:
        """The surname-role word ``run[i]`` names a place: after a preposition of place or a number, before a
        comma and a US state ("Dixon, IL") or before a place word ("Robinson Township", "Rogers County")."""
        t = run[i]
        if _PLACE_PREP_BEFORE_RE.search(self.text, max(0, t.start - 16), t.start):
            return True
        if i > 0 and (run[i - 1].digit or run[i - 1].low in _NUMBER_WORDS) and not t.comma:
            return True
        if i + 1 < len(run):
            nxt = run[i + 1]
            if nxt.comma and (nxt.text in _US_STATE_CODES or nxt.low in self.b.places):
                return True
            if not nxt.comma and nxt.cap and nxt.low in _SURNAME_PLACE_WORDS:
                return True
        else:
            m = re.match(r",[ \t]*([A-Z]{2})\b", self.text[t.raw_end:t.raw_end + 6])
            if m and m.group(1) in _US_STATE_CODES:
                return True
        return False

    def _surname_given(self, run: list[_Tok], i: int) -> bool:
        """``run[i]`` (a surname-role word) and the next word are a two-word name: the next word is a name word
        that is no English word, no place and no company word, and no company word follows the pair."""
        from . import en_cross_guard  # local: en_cross_guard imports this module

        y = run[i + 1]
        if y.upper or y.initial or y.digit or y.amp or self.title(y):
            return False
        low = y.low
        if low in self.b.org_suffixes or low in self.b.org_generic or self.form(y) or low in self.b.places:
            return False
        if dictionary_word(low, "en") or en_cross_guard.dictionary_word(low) or low in _SURNAME_PLACE_WORDS:
            return False
        if not self.person_word(y, allow_common=False, allow_place=False):
            return False
        if i + 2 < len(run):
            z = run[i + 2]
            if z.cap and not z.comma and (self.form(z) or z.low in self.b.org_suffixes or z.low in self.b.org_generic):
                return False
        return True

    def _after_house_number_line(self, pos: int) -> bool:
        """v0.4.5: the line before the line of ``pos`` starts with a building number and a word ("31 Mill Row"),
        and ``pos`` is the first word of its line. Reads at most 160 characters back."""
        ls = self.text.rfind("\n", max(0, pos - 80), pos)
        if ls < 0 or self.text[ls + 1:pos].strip(" \t"):
            return False
        pls = self.text.rfind("\n", max(0, ls - 80), ls) + 1
        return bool(re.match(r"[ \t]*\d{1,5}[A-Za-z]?,?[ \t]+[^\W\d_]", self.text[pls:ls]))

    def rule_surname_first(self, run: list[_Tok]) -> None:
        """"Thurlowe, Priya" (headers, lists, signatures)."""
        n = len(run)
        for i in range(n - 1):
            t, nxt = run[i], run[i + 1]
            if not nxt.comma or nxt.newline or not self.first(nxt):
                continue
            if not self.person_word(t, allow_place=False) or self.first(t) or t.low in self.b.vocab:
                continue
            if i > 0 and not run[i].comma and self.person_word(run[i - 1]) and not self.first(run[i - 1], strong=False):
                continue  # "New York, Priya": part of a longer capitalised phrase
            if self.b.lang == "en" and i > 0 and not run[i].comma and not run[i].newline and not run[i].column \
                    and run[i - 1].cap and not run[i - 1].upper and self.first(run[i - 1], strong=False):
                # 0.4.5 (close-out of round 2, LOST_VS_BASE 3): "Charlotte Quennell, Lottie, <e-mail>": the
                # surname closes the full name before it; the given name after the comma is a mention of its own
                # (a preferred name in a table row or a list), not the "Last, First" order
                self.add(nxt, nxt, "PERSON", 2, "first_alone")
                continue
            end = i + 2
            while end < n and not run[end].comma and (run[end].initial or (self.first(run[end], strong=False)
                                                                             and not self.person_word(run[end], allow_common=False))):
                end += 1
            if end < n and run[end].cap and not run[end].comma and not run[end].initial and self.person_word(run[end]):
                continue  # "Thurlowe, Priya Ravikar": not the "Last, First" order (a list of two people)
            self.add(t, run[end - 1], "PERSON", 4, "surname_first")

    def name_after(self, run: list[_Tok], j: int) -> Optional[int]:
        """A person name starting at ``run[j]``: title + name, first + surname, a first name alone (strong, or
        ambiguous when it is followed by punctuation or the end of the line). Returns the end index or None."""
        n = len(run)
        if j >= n:
            return None
        t = run[j]
        if self.title(t):
            end = self.take_person(run, j + 1)
            return end
        if not self.first(t, strong=False):
            return None
        end = self.take_person(run, j + 1)
        if end is not None and not run[j + 1].comma:
            sur = [run[k] for k in range(j + 1, end) if self.person_word(run[k])]
            if sur:
                return end
        if j + 1 < n and run[j + 1].initial:
            return j + 2
        if self.first(t) or j + 1 >= n or run[j + 1].comma or run[j + 1].newline or not run[j + 1].cap \
                or run[j + 1].amp:
            return j + 1
        return None

    def rule_greetings(self, run: list[_Tok], toks: list[_Tok], first_index: int) -> None:
        """"Hi Priya,", "Dear Mr. Thurlowe", "Thanks Marcus", "cc Lee", and the sign-off "Best,\\nPriya"."""
        n = len(run)
        for i, t in enumerate(run):
            if t.low not in self.b.greetings or t.digit:
                continue
            j = i + 1
            if j < n and run[j].low in ("you", "all", "both", "again", "there", "everyone", "team") and not run[j].cap:
                j += 1
            if j < n and run[j].low == "you" and run[j].cap:
                continue  # "Thank You" heading
            if j < n and not run[j].newline:
                self.greeting_names(run, j)
                continue
            # sign-off at the end of a line: the name is on the next line(s)
            if i == n - 1 or run[i + 1].newline:
                k = first_index + i + 1
                if k < len(toks) and toks[k].newline and not toks[k].column:
                    gap = self.text[t.raw_end:toks[k].start]
                    if _LINE_RE.fullmatch(gap):
                        self.signoff_name(toks, k)

    def greeting_names(self, run: list[_Tok], j: int) -> None:
        n = len(run)
        count = 0
        while j < n and count < 4:
            end = self.name_after(run, j)
            if end is None and run[j].cap and run[j].low in self.b.months_days \
                    and run[j].low in self.b.all_first_names \
                    and (j + 1 >= n or run[j + 1].comma or run[j + 1].newline
                         or not run[j + 1].cap and not run[j + 1].digit):
                end = j + 1  # "Hi April," (a month name that is a first name, after a greeting)
            if end is None:
                break
            s = j + 1 if self.title(run[j]) else j
            if s < end:
                self.add(run[s], run[end - 1], "PERSON", 3, "greeting")
            count += 1
            j = end
            if j < n and (run[j].amp or run[j].low == "and") and not run[j].cap:
                j += 1
                continue
            if j < n and run[j].comma and (self.first(run[j], strong=False) or self.title(run[j])):
                continue
            break

    def signoff_name(self, toks: list[_Tok], k: int) -> None:
        """Name on the line after a sign-off word: "Best,\\nPriya Thurlowe", "Thanks,\\nP. Ravikar"."""
        line: list[_Tok] = []
        j = k
        while j < len(toks) and (j == k or not toks[j].newline) and not toks[j].column and len(line) < 5:
            if j > k and (toks[j].comma or not _GAP_RE.fullmatch(self.text[toks[j - 1].raw_end:toks[j].start])):
                break
            line.append(toks[j])
            j += 1
        if not line:
            return
        t = line[0]
        if t.initial and len(line) > 1:
            end = self.take_person(line, 1, max_words=2)
            if end:
                self.add(line[0], line[end - 1], "PERSON", 3, "signoff")
            return
        end = self.name_after(line, 0)
        if end is None:
            return
        s = 1 if self.title(line[0]) else 0
        if s < end and (end == len(line) or not line[end].cap):
            self.add(line[s], line[end - 1], "PERSON", 3, "signoff")

    def rule_speaker(self, run: list[_Tok]) -> None:
        """"Priya: can you ...", "[10:32] Marcus Lee: ..." at the start of a line (chat transcripts)."""
        n = len(run)
        i = 0
        while i < n and (run[i].digit or run[i].low in ("am", "pm")):
            i += 1
        if i >= n:
            return
        t = run[i]
        if not self.first(t, strong=False):
            return
        ls = self.text.rfind("\n", 0, t.start) + 1
        if not _SPEAKER_PREFIX_RE.fullmatch(self.text[ls:t.start]):
            return
        end = self.take_person(run, i + 1)
        if end is not None and not run[i + 1].comma:
            if run[end - 1].colon_after and all(not run[k].comma for k in range(i + 1, end)):
                self.add(t, run[end - 1], "PERSON", 3, "speaker")
            return
        if t.colon_after and self.first(t):
            self.add(t, t, "PERSON", 3, "speaker")

    def rule_roles(self, run: list[_Tok]) -> None:
        """"our manager Jane Doe", "colleague Priya", "attorney Mark Ellis": the role stays in clear."""
        n = len(run)
        for i, t in enumerate(run):
            if t.low not in self.b.roles or t.upper or i + 1 >= n or run[i + 1].comma or run[i + 1].newline:
                continue
            if self.title(t) and t.cap:
                continue  # handled by the title rule ("Judge Thurlowe")
            end = self.name_after(run, i + 1)
            if end is None:
                continue
            s = i + 2 if self.title(run[i + 1]) else i + 1
            if s >= end:
                continue
            if end < n and run[end].cap and not run[end].comma and self.person_word(run[end]):
                continue
            self.add(run[s], run[end - 1], "PERSON", 3, "role")

    def rule_possessive_first(self, run: list[_Tok]) -> None:
        """"Priya's laptop": a strong first name with a possessive is a person."""
        for i, t in enumerate(run):
            if t.poss and self.first(t) and (i == 0 or not self.person_word(run[i - 1]) or run[i - 1].comma):
                self.add(t, t, "PERSON", 3, "possessive_first")

    # --- company spans -----------------------------------------------------------------------------------

    def org_back(self, run: list[_Tok], i: int, *, max_words: int = 6) -> Optional[int]:
        """Start index of a company name whose last word is ``run[i - 1]``."""
        k = i - 1
        words = 0
        while k >= 0 and words < max_words:
            t = run[k]
            if k < i - 1 and (t.column or run[k + 1].column or run[k + 1].newline):
                break
            if k < i - 1 and run[k + 1].comma:
                break
            if t.low in _NAME_CONNECT and not t.cap:
                if t.low == "for" and k == 1 and self.b.lang == "en" and run[0].cap and not run[0].upper \
                        and len(run[0].low) > 4 and run[0].low.endswith("ed"):
                    break  # v0.4 (T5, FM4): "Drafted for Quorvel Inc.": a line-opening participle sits outside the name
                if t.low == "of" and self.b.lang == "en" and k >= 1 and (self.party_or_office(run[k - 1]) or (
                        k >= 3 and run[k - 1].low in _INSOLVENCY_PROCEDURES and run[k - 2].low == "in"
                        and self.party_or_office(run[k - 3]))):
                    break  # 0.4.5 (N3): "the Liquidators of X Ltd", "the Trustee in Bankruptcy of X Ltd"
                if k - 1 >= 0 and self.org_word(run[k - 1]) and k < i - 1:
                    k -= 1
                    continue
                break
            if t.low in _CIVILITY or not self.org_word(t) or self.b.lang == "en" and self.role_caption(t) \
                    or t.low in self.b.roles and not t.upper:
                break
            words += 1
            k -= 1
        s = k + 1
        while s < i and (run[s].low in _NAME_CONNECT and not run[s].cap):
            s += 1
        if s < i and self.b.lang == "en":
            s = self.ordinal_lead(run, s)
        return s if s < i else None

    def ordinal_lead(self, run: list[_Tok], s: int) -> int:
        """0.4.5 (close-out of round 2, N9): an ordinal word right before a company name is the first word of that
        name ("Second Harbor Bank", "Third Coastline Bank, National Association": the US bank names of the OCC
        lists start with an ordinal); never across a comma, a line break or a column gap."""
        if s > 0:
            o = run[s - 1]
            if o.low in _ORDINAL_WORDS and o.cap and not o.upper and not (run[s].comma or run[s].newline
                                                                        or run[s].column):
                return s - 1
        return s

    def org_meaningful(self, run: list[_Tok], s: int, e: int, *, strong: bool) -> bool:
        toks = [run[k] for k in range(s, e) if not run[k].amp and run[k].low not in _NAME_CONNECT]
        if not toks:
            return False
        if any(self.distinctive(t) for t in toks):
            return True
        heads = [t for t in toks if t.low in self.b.common_words or t.low in self.b.places
                 or t.low in self.b.all_first_names or t.upper]
        if heads and (len(toks) >= 2 or strong):
            return True
        return strong and len(toks) >= 2 and not all(t.low in self.b.legal_terms or t.low in self.b.stopwords
                                                     for t in toks)

    def connector_form(self, run: list[_Tok], i: int) -> bool:
        """v0.4 (T3): ``run[i]`` is the "&" or "and" of a firm name written with "Company" or "Co." after it
        ("Halberd & Co.", "Velltry and Company"): the connector and the word belong to the name."""
        if i == 0 or i + 1 >= len(run):
            return False
        t, nxt = run[i], run[i + 1]
        if not (t.amp or (t.low == "and" and not t.cap)) or t.comma or t.newline or t.column:
            return False
        if nxt.comma or nxt.newline or nxt.column or not nxt.cap or nxt.digit or nxt.poss:
            return False
        if i + 2 < len(run) and not run[i + 2].comma and not run[i + 2].newline \
                and (run[i + 2].low in self.b.roles or run[i + 2].low in _COMPANY_OFFICES):
            return False  # "and Company Secretary": an office, not a firm name
        if self.b.lang == "en" and i + 2 < len(run) and not run[i + 2].comma and not run[i + 2].newline \
                and run[i + 2].low in _COURT_LIST_HEADS:
            return False  # 0.4.5 (N4): "Insolvency and Companies List", "Insolvency and Companies Court Judge"
        return nxt.low in _FIRM_WORDS and (nxt.low != "co" or nxt.dot or nxt.upper or i + 2 >= len(run)
                                           or not run[i + 2].cap or run[i + 2].comma)

    def firm_back(self, run: list[_Tok], i: int, *, max_words: int = 4) -> Optional[int]:
        """v0.4 (T3): start index of the name before the "&" or "and" of a firm name (``run[i]``): capitalised
        company words, "&" between two of them; never a lower-case word ("Jane Doe for Halberd & Co." is two
        names), a comma, a line break or a column gap."""
        k = i - 1
        words = 0
        while k >= 0 and words < max_words:
            t = run[k]
            if k < i - 1 and (run[k + 1].comma or run[k + 1].newline or run[k + 1].column):
                break
            if t.amp:
                if k - 1 >= 0 and run[k - 1].cap and self.org_word(run[k - 1]) and k < i - 1:
                    k -= 1
                    continue
                break
            if not t.cap or not self.org_word(t) or t.low in _CIVILITY or (t.low in self.b.roles and not t.upper) \
                    or self.b.lang == "en" and self.role_caption(t):
                break
            words += 1
            k -= 1
        s = k + 1
        while s < i and run[s].amp:
            s += 1
        return s if s < i else None

    def jurisdiction_only(self, run: list[_Tok], s: int, i: int) -> bool:
        """v0.4.5 (legal): the words ``run[s:i]`` before a legal form are only the name of a jurisdiction, and the
        form is spelled out in lower case or comes after "a" or "an": the place of incorporation ("Quentavo LLC,
        a Delaware limited liability company"; US and UK drafting usage), never the company's own name."""
        words = [run[k].low for k in range(s, i)]
        if not words or _jurisdiction_at(words, 0) != len(words):
            return False
        spelled = not run[i].cap
        article = s > 0 and run[s - 1].low in ("a", "an") and not run[s - 1].cap
        return spelled or article

    def rule_legal_forms(self, run: list[_Tok]) -> None:
        n = len(run)
        i = 0
        form_keys = self._form_keys
        spelled = self._spelled
        is_en = self.b.lang == "en"
        while i < n:
            t = run[i]
            if (t.amp or (t.low == "and" and not t.cap)) and self.connector_form(run, i):
                s = self.firm_back(run, i)
                if s is not None and self.org_meaningful(run, s, i, strong=True):
                    self.add(run[s], run[i + 1], "ORG", 6, "legal_form")
                    i += 2
                    continue
            strength = (self.form(t)
                        if not (t.digit or t.amp or t.initial) and (t.dot or t.low in form_keys or "." in t.text)
                        else None)
            dotted = False
            if not strength and is_en and t.low == "chartered" and t.comma and t.cap and not t.upper \
                    and (i + 1 >= n or not run[i + 1].cap or run[i + 1].comma or run[i + 1].newline):
                strength = "strong"  # 0.4.5 (N9): "<Name>, Chartered", the US professional corporation form
            if not strength and is_en and t.initial and len(t.low) >= 2:
                strength = self.dotted_form(run, i)
                dotted = strength is not None
            width = 1
            if strength and i > 0 and self.form_misread(run, i):
                strength = None  # v0.4 (T5, FM4): a code, a state code or a list of codes, not a legal form
            if not strength and t.low in spelled:
                width = self.spelled_form_at(run, i)
                strength = "strong" if width else None
            if not strength or i == 0:
                i += 1
                continue
            s = self.org_back(run, i)
            if s is not None and self.state_before_form(run, s, i):
                s = None  # v0.4.5: "a Delaware L.L.C.", "a Texas P.A.": the state where the company is formed
            if s is not None and dotted and _CASE_V_BEFORE_RE.search(self.text, max(0, run[s].start - 6),
                                                                      run[s].start):
                s = None  # v0.4.5: "Smith v. Jones, P.A., 45 So. 3d 789": a party of a case name (The Bluebook)
            if s is not None and self.jurisdiction_only(run, s, i):
                s = None  # v0.4.5 (legal): "a Delaware corporation", "an Ontario limited partnership"
            if s is not None and self.org_meaningful(run, s, i, strong=strength == "strong"):
                words = sum(1 for k in range(s, i) if not run[k].amp and run[k].low not in _NAME_CONNECT)
                if strength == "strong" or words >= 2:
                    self.add(run[s], run[i - 1], "ORG", 6, "legal_form")
            i += width

    def suffix_not_a_name(self, run: list[_Tok], s: int, i: int) -> bool:
        """v0.4.5 (legal): the words ``run[s..i]`` that end with a company suffix word are not a company name:
        - a job title: an office word follows ("Chief Financial Officer", "Services Director");
        - a document title: a document word follows and no word is distinctive ("Master Hosting and Support
          Services Agreement");
        - a heading: words of the language in capitals ("PROFESSIONAL SERVICES"), or a line that holds only a
          clause number and these words in capitals ("12. GOVERNING LAW")."""
        n = len(run)
        nxt = run[i + 1] if i + 1 < n and not (run[i + 1].comma or run[i + 1].newline or run[i + 1].column) else None
        plain = all(self.title_word(run[k]) for k in range(s, i))  # no distinctive word before the suffix
        if nxt is not None and nxt.cap and plain and (nxt.low in _COMPANY_OFFICES or nxt.low in _OFFICE_WORDS):
            return True  # "Chief Financial Officer"; not "the Brasford Systems Director"
        if nxt is not None and nxt.cap and nxt.low in _DOCUMENT_WORDS and plain:
            return True  # "Professional Services Agreement"; not "Orion Logistics Agreement"
        if not all(run[k].upper or run[k].amp or run[k].low in _NAME_CONNECT for k in range(s, i + 1)):
            return False
        text = self.text
        # a heading line is short: look at most 120 characters each way (no scan to the text start or end)
        lo = max(0, run[s].start - 120)
        ls = text.rfind("\n", lo, run[s].start) + 1
        if ls == 0 and lo > 0:
            return False
        hi = min(len(text), run[i].end + 120)
        le = text.find("\n", run[i].end, hi)
        if le < 0:
            if hi < len(text):
                return False
            le = len(text)
        m = _HEADING_LINE_RE.fullmatch(text, ls, le)
        if m is None or m.start("h") != run[s].start:
            return False
        if m.group("num"):
            return True  # "12. GOVERNING LAW"
        # A bare line of capitals is a heading only when the next non-empty line opens with a clause number
        # ("PROFESSIONAL SERVICES" then "4.1 The Supplier ..."); a letterhead ("BLUE RIVER CONSULTING") is a name.
        if not all(run[k].amp or self.dict_word(run[k].low) or run[k].low in _DOC_TITLE_WORDS
                   for k in range(s, i + 1)):
            return False
        return bool(_NEXT_CLAUSE_LINE_RE.match(text, le))

    def title_word(self, t: _Tok) -> bool:
        """v0.4.5 (legal): a word that may stand in a contract title or a job title: a connector, a word of
        _DOC_TITLE_WORDS, or a dictionary word that is not also a first name or a place."""
        low = t.low
        if t.amp or low in _NAME_CONNECT or low in _DOC_TITLE_WORDS:
            return True
        b = self.b
        return (low in b.vocab or low in b.legal_terms or low in b.org_generic or low in b.org_suffixes) \
            and low not in b.all_first_names and low not in b.places

    def plain_word(self, t: _Tok) -> bool:
        """0.4.5 (N4): an ordinary word of the public dictionary (``en_cross_guard``), no first name of the lists."""
        return t.low not in self.b.all_first_names and _plain_en(t.low)

    def dict_word(self, low: str) -> bool:
        b = self.b
        return (low in b.vocab or low in b.legal_terms or low in b.org_generic or low in b.org_suffixes
                or low in b.stopwords or low in b.roles)

    def rule_suffixes(self, run: list[_Tok]) -> None:
        n = len(run)
        for i, t in enumerate(run):
            if i == 0 or t.low not in self.b.org_suffixes or not t.cap or t.amp or t.low in ("and",):
                continue
            if t.comma or t.newline or t.column:
                continue
            k = i - 1
            words = 0
            while k >= 0 and words < 4:
                w = run[k]
                if run[k + 1].comma or run[k + 1].column or run[k + 1].newline:
                    break
                if w.amp or (w.low == "and" and not w.cap):
                    if k - 1 >= 0 and self.org_word(run[k - 1]) and run[k - 1].cap and not run[k].comma:
                        k -= 1
                        continue
                    break
                if not w.cap or not self.org_word(w) or w.low in _CIVILITY \
                        or (w.low in self.b.stopwords and w.low not in self.b.org_generic):
                    break
                if w.low in self.b.roles and not w.upper or self.b.lang == "en" and self.role_caption(w):
                    break
                words += 1
                k -= 1
            s = k + 1
            while s < i and not run[s].cap:
                s += 1
            if s >= i:
                continue
            heads = [run[j] for j in range(s, i) if run[j].cap]
            if self.b.lang == "en":
                s = self.ordinal_lead(run, s)  # 0.4.5 (N9): "Second Harbor Bank"
            # 0.4.6 (E2/E3/E6/E7): in an ALL-CAPS English heading ("AGRICULTURAL HOLDING"), an ordinary English word
            # of 4+ letters is NOT an acronym (only short/coined caps like "IBM" or "HSBC" count as h.upper).
            def _is_acro(h: _Tok) -> bool:
                if not h.upper:
                    return False
                if self.b.lang == "en" and t.upper and len(h.low) >= 4 \
                        and h.low not in self.b.common_words and h.low not in self.b.places \
                        and h.low not in self.b.all_first_names \
                        and (self.plain_word(h) or h.low in self.b.vocab or h.low in self.b.legal_terms
                             or h.low in self.b.org_generic):
                    return False
                return True

            if not any(self.distinctive(h) or h.low in self.b.common_words or h.low in self.b.places
                       or h.low in self.b.all_first_names or _is_acro(h) for h in heads):
                continue
            if all((h.low in self.b.vocab or (self.b.lang == "en" and t.upper and self.plain_word(h)))
                   and h.low not in self.b.common_words and h.low not in self.b.places
                   and h.low not in self.b.all_first_names and not _is_acro(h) for h in heads):
                continue
            if self.b.lang == "en" and t.low == "holding" and not any(
                    (self.distinctive(h) and not self.plain_word(h)) or h.low in self.b.common_words
                    or h.low in self.b.all_first_names or _is_acro(h) for h in heads):
                continue  # 0.4.6 (E6/E7): "Agricultural Holding", "Land Holding" (singular) needs a real name word
            if self.b.lang == "en" and t.low in _MEMBER_BODY_HEADS \
                    and not any(self.distinctive(h) and not self.plain_word(h) for h in heads):
                continue  # 0.4.5 (N8): "the Royal Society", "the Residents Association": no own name, no company
            if self.suffix_not_a_name(run, s, i):
                continue  # v0.4.5 (legal): a job title, a document title or a clause heading
            end = t
            if self.b.lang == "en" and i + 1 < n and run[i + 1].cap and run[i + 1].low in _SITE_HEADS \
                    and not (run[i + 1].comma or run[i + 1].newline or run[i + 1].column) \
                    and (i + 2 >= n or not run[i + 2].cap or run[i + 2].comma or run[i + 2].newline):
                end = run[i + 1]  # 0.4.5 (N11): "Kilbride Technology Campus", "Halsey Retail Park": the whole site
            self.add(run[s], end, "ORG", 4, "suffix")

    def rule_partnerships(self, run: list[_Tok]) -> None:
        """"Baker & McKenzie", "Smith, Jones & Rowe": surname-like words joined by "&"."""
        n = len(run)
        for i, t in enumerate(run):
            if not t.amp or i == 0 or i + 1 >= n:
                continue
            left, right = run[i - 1], run[i + 1]
            if right.comma or right.newline or t.comma:
                continue
            if not (self.org_word(left) and left.cap and self.org_word(right) and right.cap):
                continue
            if self.first(left) and self.first(right) and left.low != right.low:
                continue
            if left.low in self.b.stopwords or right.low in self.b.stopwords:
                continue
            sides = [left, right]
            if not any(self.distinctive(x) or x.low in self.b.common_words
                       or (x.low in self.b.all_first_names and x.low not in self.b.vocab) for x in sides):
                continue
            if any(x.low in self.b.vocab and x.low not in self.b.common_words for x in sides):
                continue
            s = i - 1
            while s - 1 >= 0 and run[s].comma and self.org_word(run[s - 1]) and run[s - 1].cap \
                    and not self.first(run[s - 1]) and not run[s - 1].low in self.b.vocab:
                s -= 1
            e = i + 1
            while e + 1 < n and not run[e + 1].comma and run[e + 1].cap and run[e + 1].low in self.b.org_suffixes:
                e += 1
            self.add(run[s], run[e], "ORG", 6, "partnership")

    def rule_triggers(self, run: list[_Tok]) -> None:
        """"works at Northvale", "joined Brightwater Capital", "client Lakeshore Medical"."""
        n = len(run)
        for i, t in enumerate(run):
            if t.low not in self.b.org_triggers or t.cap or i + 1 >= n:
                continue
            if run[i + 1].comma or run[i + 1].newline:
                continue
            j = i + 1
            words: list[_Tok] = []
            while j < n and len(words) < 4:
                w = run[j]
                if j > i + 1 and (w.comma or w.newline or w.column):
                    break
                if w.low in _NAME_CONNECT and not w.cap and words and j + 1 < n and run[j + 1].cap:
                    j += 1
                    continue
                if not w.cap or not self.org_word(w) or w.low in _CIVILITY:
                    break
                words.append(w)
                j += 1
            if not words:
                continue
            if j < n and run[j].cap and not run[j].comma and not run[j].newline and self.org_word(run[j]):
                continue  # a longer capitalised phrase: not consumed, left to the other rules
            if self.form(run[j]) if j < n else False:
                continue  # the legal form rule takes it
            head = words[0]
            # 0.4.5 (close-out of round 2): a given name that opens a company name ("Sienna Advisor Networks")
            named_firm = self.b.lang == "en" and self.first(head, strong=False) and self.generic_tail(words)
            if self.first(head, strong=False) and not named_firm or head.low in self.b.places and len(words) == 1:
                continue
            if len(words) == 1:
                if not self.distinctive(head) or sum(c.isalpha() for c in head.text) < 4 or head.poss:
                    continue
                if t.low in _TRIGGER_AT_LABELS and j < n and not (run[j].low in self.b.stopwords or run[j].comma
                                                                   or run[j].sent_end) and not run[j].digit:
                    pass
            else:
                if not named_firm and not any(self.distinctive(w) for w in words) and not (
                        any(w.low in self.b.places or w.low in self.b.common_words for w in words)
                        and any(w.low in self.b.org_generic or w.low in self.b.org_suffixes for w in words)):
                    continue
            self.add(words[0], words[-1], "ORG", 5, "trigger")

    def generic_tail(self, words: list[_Tok]) -> bool:
        """0.4.5 (close-out of round 2, point 4 of LOST_VS_BASE.md): two capitalised words or more after a company
        cue that end with a generic company word ("at Sienna Advisor Networks", "supplier Rosamund Quarry
        Products") name a company even when the first word is a given name: a person's name never ends with such a
        word. The last word is no first name and no place."""
        last = words[-1]
        return len(words) >= 2 and not last.upper and last.low in self.b.org_generic \
            and last.low not in self.b.all_first_names and last.low not in self.b.places

    def rule_org_of(self, run: list[_Tok]) -> None:
        """"Bank of America", "University of Northvale", "Institute of Applied Optics": a head noun, "of", then
        capitalised words that are not all vocabulary."""
        n = len(run)
        for i, t in enumerate(run):
            if t.low not in _ORG_OF_HEADS or not t.cap or i + 2 >= n or run[i + 1].low != "of" or run[i + 1].cap:
                continue
            j = i + 2
            if run[j].low == "the" and not run[j].cap and j + 1 < n:
                j += 1
            words: list[_Tok] = []
            k = j
            while k < n and len(words) < 4:
                w = run[k]
                if k > j and (w.comma or w.newline or w.column):
                    break
                if w.low in _NAME_CONNECT and not w.cap and words and k + 1 < n and run[k + 1].cap:
                    k += 1
                    continue
                if not w.cap or not self.org_word(w) or w.low in _CIVILITY:
                    break
                words.append(w)
                k += 1
            if not words or all(w.low in self.b.vocab and w.low not in self.b.places
                                and w.low not in self.b.common_words for w in words):
                continue
            s = i
            while s - 1 >= 0 and run[s - 1].cap and not run[s].comma and self.org_word(run[s - 1]) \
                    and run[s - 1].low not in _CIVILITY:
                s -= 1
            self.add(run[s], words[-1], "ORG", 4, "org_of")

    def rule_possessive_orgs(self, run: list[_Tok]) -> None:
        """"Northvale's Q3 results", "Brightwater's CEO": a distinctive word with a possessive before a business
        noun is a company."""
        n = len(run)
        for i, t in enumerate(run):
            if not t.poss or i + 1 >= n or run[i + 1].comma:
                continue
            if run[i + 1].low not in _BUSINESS_NOUNS:
                continue
            if not self.distinctive(t) or self.first(t, strong=False) or t.upper:
                continue
            if i > 0 and run[i - 1].cap and self.org_word(run[i - 1]) and not run[i].comma:
                continue  # part of a longer name ("Brightwater Capital's CEO": the suffix rule has it)
            self.add(t, t, "ORG", 4, "possessive")

    # --- driver ------------------------------------------------------------------------------------------

    def run_all(self) -> list[tuple[int, int, str, int, str]]:
        toks = _tokenize(self.text)
        runs = _runs(self.text, toks)
        first_index = 0
        for run in runs:
            if any(t.cap for t in run):
                self.rule_legal_forms(run)
                self.rule_suffixes(run)
                en_orgs.rule_sector_heads(self, run)  # v0.4.5 r2: "... Surveyors", "... Credit Union"
                self.rule_partnerships(run)
                self.rule_triggers(run)
                self.rule_org_of(run)
                self.rule_possessive_orgs(run)
                self.rule_titles(run)
                self.rule_first_last(run)
                self.rule_surname_role(run)  # 0.4.5 close-out of round 2 (N2)
                self.rule_first_particle(run)
                self.rule_patronymic(run)
                self.rule_label_person(run)
                self.rule_surname_first(run)
                self.rule_greetings(run, toks, first_index)
                self.rule_speaker(run)
                self.rule_roles(run)
                self.rule_possessive_first(run)
            first_index += len(run)
        return self.out


# 0.4.5 (close-out of round 2, N10): the particles of Irish surnames (Ó, Ní, Nic, Uí, Ua, Mac, Mag, Mc) written as a
# word of their own right before a name; a company name that starts after one starts with it ("Ó Faoláin Tuffnell
# Solicitors"). Read on the 6 characters before the company span only.
_GAELIC_PARTICLE_BEFORE_RE = re.compile(r"(?<![\w'’\-])(?:Ó|Ní|Nic|Uí|Ua|Mac|Mag|Mc)[ \t]$")


def _gaelic_particle_start(text: str, s: int) -> int:
    m = _GAELIC_PARTICLE_BEFORE_RE.search(text, max(0, s - 6), s)
    return m.start() if m else s


def _dedupe(spans: list[tuple[int, int, str, int, str]]) -> list[tuple[int, int, str, int, str]]:
    """Drop a span contained in a longer span of the same kind, and a duplicate of an equal span (the higher
    priority stays). Linear sweep: sorted by start, a span is contained in an earlier kept span of its kind
    exactly when that kind's furthest end reaches its own end."""
    spans = sorted(set(spans), key=lambda x: (x[0], -(x[1] - x[0]), -x[3]))
    out: list[tuple[int, int, str, int, str]] = []
    far: dict[str, int] = {}
    for sp in spans:
        if far.get(sp[2], -1) >= sp[1]:
            continue
        out.append(sp)
        far[sp[2]] = sp[1]
    return out


def detect_names_en(text: str, b: Optional[Bundle] = None) -> list:
    """Person and company candidates in English text (unresolved, may overlap), as ``names.RuleSpan``
    objects (``start, end, kind, priority, rule``). Rules only, no model, no network.

    Priorities follow the French rules so that ``Masker._resolve`` ranks them the same way: ``legal_form`` 6,
    ``partnership`` 6, ``title`` 5, ``trigger`` 5, ``first_name`` 4, ``surname_first`` 4, ``suffix`` 4,
    ``possessive`` 4, ``greeting`` / ``signoff`` / ``speaker`` / ``role`` / ``first_initial`` /
    ``possessive_first`` 3, ``first_alone`` 2.
    """
    from .names import RuleSpan  # local import: names.py may import this module one day

    b = b or bundle("en")
    raw = _Rules(text, b).run_all()
    raw = [x for sp in raw for x in (_quote_trim(text, sp, b) if sp[2] == "PERSON" else [sp])]
    # 0.4.5 (close-out of round 2, N10): an Irish surname particle right before a company name is its first word
    raw = [(_gaelic_particle_start(text, sp[0]),) + tuple(sp[1:]) if sp[2] == "ORG" else sp for sp in raw]
    spans = [RuleSpan(s, e, kind, prio, rule) for s, e, kind, prio, rule in _dedupe(raw)]
    # v0.4.5 r2: a defined term or a contract word ("at Closing", "Holder's account") is not a name
    title_re = title_before_re("en")
    return en_orgs.drop_contract_terms(text, spans, lambda t, s: title_re.search(t, max(0, s - 24), s) is not None,
                                       lambda low: plain_vocab_word(low, b), b)


def plain_vocab_word(low: str, b: Optional[Bundle] = None) -> bool:
    """v0.4.5 r2: a folded word of the English vocabulary that is not also a surname-like word or a first name, or a
    company or legal word ("Department", "Commission", "Registry" words of a public body)."""
    b = b or bundle("en")
    if low in b.org_generic or low in b.org_suffixes or low in b.legal_terms:
        return True
    return low in b.vocab and low not in b.common_words and low not in b.all_first_names


_QUOTE_CLOSE = {'"': '"', "“": "”", "'": "'’", "‘": "’'", "(": ")", "[": "]"}
_QUOTE_OPEN = {'"': '"', "”": "“", "'": "'‘", "’": "‘'", ")": "(", "]": "["}


def _quote_trim(text: str, sp: tuple[int, int, str, int, str], b: Bundle) -> list[tuple[int, int, str, int, str]]:
    """v0.4 (T2): a person span never cuts through a pair of quotes or brackets. A table cell or a line break can
    end a name inside a quoted nickname ('Ottilie "Otti' before '" | Director', 'Otti" Wrexley' after a line
    break, 'Cosima "Neil' before ' W."'): the span then stops before the opening mark, or starts after the closing
    mark, so that no stored name holds half a nickname. The pair is looked for on the same line, at most 40
    characters away. The quoted word cut off becomes a span of its own when it is one capitalised first name of
    the lexicon (a nickname). Returns the spans left (none, one or two)."""
    s, e = s0, e0 = sp[0], sp[1]
    ls = text.rfind("\n", 0, s) + 1
    le = text.find("\n", e)
    le = len(text) if le < 0 else le

    def word_end(j: int) -> bool:
        return (text[j - 1].isalnum() or text[j - 1] == ".") and (j + 1 >= len(text) or not text[j + 1].isalnum())

    for i in range(s, e - 1):
        ch = text[i]
        if ch in _QUOTE_CLOSE and (i == s or not text[i - 1].isalnum()) and text[i + 1].isalpha():
            closers = _QUOTE_CLOSE[ch]
            if any(text[j] in closers and word_end(j) for j in range(i + 1, e)):
                break  # the pair is inside the span
            if any(text[j] in closers and word_end(j) for j in range(e, min(le, e + 40))):
                e = i
            break
    for j in range(e - 1, s, -1):
        ch = text[j]
        if ch in _QUOTE_OPEN and word_end(j):
            openers = _QUOTE_OPEN[ch]
            if any(text[i] in openers and text[i + 1].isalpha() and (i == 0 or not text[i - 1].isalnum())
                   for i in range(s, j)):
                break
            if any(text[i] in openers and text[i + 1].isalpha() and (i == 0 or not text[i - 1].isalnum())
                   for i in range(max(ls, s - 40), s)):
                s = j + 1
            break
    if (s, e) == (s0, e0):
        return [sp]
    out = []
    for a, z in ((s0, s), (e, e0)):  # the part cut off (only one of the two is not empty)
        word = text[a:z].strip(" \t\r\n\u00a0" + "".join(_QUOTE_CLOSE) + "".join(_QUOTE_OPEN))
        if word and _TOK_RE.fullmatch(word) and word[:1].isupper() and is_first_name(word, b, strong=False):
            k = text.index(word, a)
            out.append((k, k + len(word)) + tuple(sp[2:]))
    while s < e and not text[s].isalnum():
        s += 1
    while e > s and not text[e - 1].isalnum() and text[e - 1] != ".":
        e -= 1
    left = [m.group() for m in _TOK_RE.finditer(text, s, e)]
    if len(left) >= 2 or (len(left) == 1 and left[0][:1].isupper() and is_first_name(left[0], b, strong=False)):
        out.append((s, e) + tuple(sp[2:]))  # one word left is kept only when it is a first name by itself
    return out


# ---------------------------------------------------------------------------
# 5. English protected intervals (never masked)
# ---------------------------------------------------------------------------

_CAPW = r"[A-Z][\w'’\-]*"
# Courts: "Supreme Court", "United States District Court for the Northern District of California", "Court of
# Appeals for the Ninth Circuit", "Employment Tribunal", "Crown Court at Southwark".
_COURT_RE = re.compile(
    r"(?<![\w])(?:(?:" + _CAPW + r" ){0,4}(?:Court|Courts|Tribunal)"
    r"(?: of (?:Appeals?|Session|Justice|Claims|Chancery|Common Pleas|International Trade|Protection))?"
    r"(?: (?:of|for|at|in) (?:the )?(?:" + _CAPW + r"(?: |$)){1,6}?(?:Circuit|District|County|State|Commonwealth|Territory|Division|Borough|" + _CAPW + r"))?"
    r"(?: of (?:the )?" + _CAPW + r"(?: " + _CAPW + r"){0,2})?)(?![\w])"
)
# Public bodies: "Department of Labor", "Office of the Attorney General", "Ministry of Justice", "City of Boston".
_BODY_RE = re.compile(
    r"(?<![\w])(?:Department|Departments|Ministry|Office|Bureau|Board|Commission|Committee|Council|Secretary|"
    r"Secretariat|Agency|Authority|Registry|Register|Institute|Administration|House|Senate|Assembly|Parliament|"
    r"Chamber|City|State|County|Town|Commonwealth|Province|Borough|Township|Village|Republic|Kingdom|Government|"
    r"Embassy|Consulate|Bank) (?:of|for|on) (?:the )?(?:" + _CAPW + r"(?: (?:and|of|the|for|&) )?){1,5}(?![\w])"
)
# "Cook County", "Westminster Borough", "Los Angeles County Sheriff"
# round 2 (refs): "<Name> County" and "<Name> Parish" moved to ``protect_refs_en`` (US counties: the name never
# takes a person name before it); this pattern keeps the UK boroughs and councils.
_COUNTY_RE = re.compile(r"(?<![\w])" + _CAPW + r"(?: " + _CAPW + r")? (?:Borough|Council)(?![\w])")
# Statutes and codes: "Clean Air Act of 1970", "Employment Rights Act 1996", "California Civil Code".
_ACT_RE = re.compile(
    r"(?<![\w])(?:" + _CAPW + r" ){1,6}(?:Act|Acts|Regulations?|Code|Rules|Directive|Ordinance|Statute|Amendment)"
    r"(?:,? (?:of )?(?:19|20)\d{2})?(?![\w])"
)
# 0.4.5 (close-out of round 2, N8): the rule books of a private body or a person are no law. The words of an _ACT_RE
# match, the end words of a rule book, and the heads of the bodies that keep members or funds and write rule books.
_ACT_WORD_RE = re.compile(_CAPW)
_RULE_BOOK_ENDS = frozenset({"Rules", "Regulations", "Regulation", "Code"})
_RULE_BOOK_HEADS = frozenset({"club", "society", "association", "scheme", "trust", "academy", "fund", "foundation",
                              "school", "college"})


_PLAIN_PREFIXES = frozenset({"co", "re", "pre", "non", "sub", "inter", "multi", "anti", "post", "self", "cross",
                             "counter"})


def _plain_en(low: str) -> bool:
    """0.4.5 (close-out of round 2): an ordinary word of the public dictionary (``en_cross_guard``), also when it is
    written with hyphens ("co-operative", "self-help", "inter-county")."""
    from . import en_cross_guard  # local: en_cross_guard imports this module

    if en_cross_guard.dictionary_word(low):
        return True
    if "-" not in low:
        return False
    parts = [p for p in low.split("-") if p]
    return bool(parts) and (en_cross_guard.dictionary_word("".join(parts))
                            or all(p in _PLAIN_PREFIXES or en_cross_guard.dictionary_word(p) for p in parts))


def _act_law_start(m: "re.Match[str]") -> int:
    """Where the law starts in an ``_ACT_RE`` match. The rules of a private body ("the Halberton Golf Club Rules",
    "the Kestrelwood Pension Scheme Rules": a word of the body's own name, then a member-body head, then "Rules",
    "Regulations" or "Code") or of a person ("<Given> <Surname> Rules"): only the end word and its year are law, the
    owner is a company or a person of the file. A public rule book has no own name word ("Civil Procedure Rules",
    "Pension Protection Fund Rules", "LCIA Rules", "Football Association Rules", "Hague-Visby Rules") and keeps the
    whole span; an Act always keeps it ("Sherman Act")."""
    words = list(_ACT_WORD_RE.finditer(m.group(0)))
    k = next((i for i in range(len(words) - 1, -1, -1) if words[i].group(0) in _RULE_BOOK_ENDS), None)
    if k is None or k == 0:
        return m.start()
    b = bundle("en")

    def own(w: str) -> bool:  # a word of a proper name: no English word, no place, no first name, no acronym
        return is_distinctive(w, b) and not _plain_en(_low(w))

    before = [w.group(0) for w in words[:k]]
    for j, w in enumerate(before):
        if _low(w) in _RULE_BOOK_HEADS and any(own(x) for x in before[:j]):
            return m.start() + words[k].start()  # "the Halberton Golf Club" + "Rules"
        if j + 1 < len(before) and _low(w) in b.all_first_names and own(before[j + 1]) and w[:1].isupper() \
                and not w.isupper():
            return m.start() + words[k].start()  # "Ansel Torvikson" + "Rules": a person
    return m.start()
# v0.4.5 (legal): places that are part of a court or a public body. "the Family Court sitting at Leeds" (HMCTS
# court names), the US judicial districts ("Northern District of Ohio", 28 U.S.C. ch. 5), and the caption lines
# written in capitals ("SOUTHERN DISTRICT OF OHIO", "STATE OF OHIO ) ss.:", "COUNTY OF KINGS").
_CAPS_W = r"[A-Z][A-Z'’\-]+"
_COURT_SEAT_RE = re.compile(
    r"(?<![\w])(?:Court|COURT|Tribunal|TRIBUNAL)[  ](?:sitting|SITTING)[  ](?:at|in|AT|IN)[  ](?:the[  ]|THE[  ])?"
    r"(?P<p>" + _CAPW + r"(?:[  ]" + _CAPW + r")?)"
)
_DISTRICT_RE = re.compile(
    r"(?<![\w])(?:(?:Northern|Southern|Eastern|Western|Central|Middle)[  ])?District[  ]of[  ](?:the[  ])?"
    r"(?P<p>" + _CAPW + r"(?:[  ]" + _CAPW + r"){0,3})"
    r"|(?<![\w])(?:(?:NORTHERN|SOUTHERN|EASTERN|WESTERN|CENTRAL|MIDDLE)[  ])?(?:DISTRICT|STATE|COMMONWEALTH)[  ]OF"
    r"[  ](?:THE[  ])?(?P<q>" + _CAPS_W + r"(?:[  ]" + _CAPS_W + r"){0,3})"
    r"|(?<![\w])(?:COUNTY|PARISH)[  ]OF[  ]" + _CAPS_W
)


def _place_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """v0.4.5 (legal): court seats and judicial districts, with the place only: a district or a caption state is
    a jurisdiction name ("Northern District of New Mexico"), a court seat one or two words that are not a title
    or a role ("sitting at Leeds District Judge ..." keeps only "Leeds")."""
    out: list[tuple[int, int]] = []
    if "itting" in text or "ITTING" in text:
        for m in _COURT_SEAT_RE.finditer(text):
            words = m.group("p").split()
            e = m.end()
            if len(words) == 2 and (_low(words[1]) in b.titles or _low(words[1]) in b.roles
                                    or _low(words[1]) in b.legal_terms or _low(words[1]) in ("district", "deputy")):
                e = m.start("p") + len(words[0])
            out.append((m.start(), e))
    if "istrict" in text or "ISTRICT" in text or "OF" in text:
        for m in _DISTRICT_RE.finditer(text):
            g = "p" if m.group("p") else "q" if m.group("q") else None
            if g is None:
                out.append((m.start(), m.end()))
                continue
            words = [_low(w) for w in m.group(g).split()]
            n = _jurisdiction_at(words, 0) or (1 if words[0] == "columbia" else 0)
            if not n:
                continue
            gs = m.start(g)
            parts = m.group(g).split()
            out.append((m.start(), gs + len(" ".join(parts[:n]))))
    return out


# NHS bodies: every NHS trust is named "<place or service> NHS Trust" or "NHS Foundation Trust" (NHS England
# organisation names); Welsh and Scottish boards end with "Health Board".
_NHS_RE = re.compile(
    r"(?<![\w])(?:" + _CAPW + r"[  ](?:and[  ])?){1,7}(?:NHS[  ](?:Foundation[  ])?Trust|University[  ]Health[  ]Board|"
    r"Health[  ]Board)(?![\w])"
)


def _nhs_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """v0.4.5 (legal): NHS bodies without the words that are not part of their name. Leading stop words, roles and
    titles go ("Between", "Claimant"); words before an "and" stay only when all are places or dictionary words
    that are not first names, titles or roles ("Barnsley and Rotherham NHS Trust" keeps both towns; "Margery
    Toller and Dunsford Community NHS Trust" keeps only the trust)."""
    out: list[tuple[int, int]] = []
    if "NHS" not in text and "Health Board" not in text:
        return out
    for m in _NHS_RE.finditer(text):
        words = [(w.start(), w.end(), _low(w.group())) for w in _WORD_SPLIT_RE.finditer(text, m.start(), m.end())]
        k = 0
        while k < len(words) - 2 and (words[k][2] in b.stopwords or words[k][2] in b.roles
                                      or words[k][2] in b.titles):
            k += 1
        ands = [j for j in range(k, len(words)) if words[j][2] == "and" and text[words[j][0]] == "a"]
        if ands:
            before = [w for _s, _e, w in words[k:ands[-1]] if w != "and"]
            # NHS names joined by "and" join places ("Barnsley and Rotherham"); a person name is not a place
            if not all(w in b.places or ((w in b.vocab or w in b.org_generic or w in b.stopwords)
                                         and w not in b.all_first_names and w not in b.titles
                                         and w not in b.roles) for w in before):
                if not any((w in b.all_first_names and w not in b.places) or w in b.titles for w in before):
                    continue  # unknown words before "and": maybe a person the name rules miss; keep 0.4.4
                k = ands[-1] + 1  # a person the name rules find, then the body
        if k < len(words):
            out.append((words[k][0], m.end()))
    return out
# v0.4.5 (legal): UK Crown bodies named "HM ..." (gov.uk organisation names: "HM Land Registry", "HM Revenue and
# Customs", "HM Courts & Tribunals Service", "HM Prison and Probation Service").
_HM_BODY_RE = re.compile(
    r"(?<![\w])(?:HM|His Majesty's|Her Majesty's|His Majesty’s|Her Majesty’s)[  ](?:" + _CAPW
    + r"[  ](?:(?:and|&)[  ])?){0,3}(?:Registry|Treasury|Customs|Service|Office|Inspectorate|Coastguard|Government|"
    r"Courts|Revenue)(?![\w])"
)
# Repair of round 2 (law_french S3): a court named with its seat, for any town ("County Court at Northampton",
# "Crown Court at Lewes", "Sheriff Court at Dumfries": the naming form of HMCTS and of the Scottish Courts and
# Tribunals Service). One town word is enough: a name rule that reads the town as a company is then dropped.
_COURT_AT_RE = re.compile(
    r"(?<![\w])(?:County|Crown|Family|Magistrates['’]?|Sheriff|District|Circuit|Youth|High|Coroner['’]?s?)[  ]Courts?"
    r"[  ]at[  ]" + _CAPW + r"(?:[  ](?:upon|on|under|le|by)[  ]" + _CAPW + r")?")
# Repair of round 2 (law_french S6): words of The Bluebook that look like a first name with a full stop ("Va. Code
# Ann. § 8.01-243": annotated code, table T1; "85 Fed. Reg. 12345": Federal Register, rule 14.2; the district
# courts "D. Del.", "E.D. Va." and the Delaware courts "Del. Ch.", "Del. Super.", table T1), and the Lloyd's Law
# Reports ("2 Lloyd's Rep 509", "Lloyd's Rep IR", OSCOLA table of law reports).
_BLUEBOOK_WORDS_RE = re.compile(
    r"(?<![\w])(?:Fed\.[  ]Reg\.|(?:Code|Stat\.|Stats\.|Laws|Stat\.[  ]Rev\.|Rev\.[  ]Stat\.)[  ]Ann\."
    r"|(?:[NSEWCM]\.)?D\.[  ]?(?:Del|Va|Ala|Cal|Colo|Conn|Fla|Ga|Ill|Ind|Kan|Ky|La|Me|Md|Mass|Mich|Minn|Miss|Mo|"
    r"Mont|Neb|Nev|Okla|Or|Pa|Tenn|Tex|Vt|Wash|Wis|Wyo|Ariz|Ark)\."
    r"|Del\.[  ](?:Ch|Super|Fam)\."
    r"|Lloyd['’]s[  ](?:Rep(?:orts?)?\b\.?(?:[  ](?:IR|Med|PN|FC|Bank)\b)?|Law[  ]Rep(?:orts?)?\b\.?"
    r"|List[  ]L(?:aw[  ])?R(?:ep(?:orts?)?)?\b))")
# Repair of round 2 (law_french S7): the standard form contract families of construction and finance (JCT, NEC,
# FIDIC, ICE, RIBA; ISDA, LMA): the family name and the capitalised title words after it name a public form.
_STD_FORM_RE = re.compile(
    r"(?<![\w])(?:JCT|NEC[34]?|FIDIC|ISDA|LMA)(?:[  ](?:[A-Z][a-z]+|and|of|for|&|(?:19|20)\d{2})){1,7}(?![\w])")
# A statute or a public text named with a head word after "the": "the Unfair Competition Law", "the Rent
# Stabilization Law", "the Judicial College Guidelines", "the UNCITRAL Model Law". Every word before the head is an
# ordinary English word or an acronym in capitals (see :func:`_instrument_spans`): "the Brackley Law firm" is not.
_INSTRUMENT_RE = re.compile(
    r"(?<![\w])(?:[Tt]he|[Uu]nder|[Ss]ee)[  ](?:the[  ])?(?P<name>(?:[A-Z][\w'’\-]*[  ]){1,4}"
    r"(?:Law|Guidelines|Convention|Protocol|Code|Rules))(?![\w]|[  ](?:Firm|Group|Office|Offices|Centre|Center|"
    r"LLP|Ltd|Limited|LLC|PLLC|PC|P\.C\.|Inc|Chambers|Society|School|Clinic)\b)")


_INSTRUMENT_HEADS = ("Law", "Guidelines", "Convention", "Protocol", "Code", "Rules")
_COURT_AT_FIRSTS = ("County", "Crown", "Family", "Magistrates", "Sheriff", "District", "Circuit", "Youth", "High",
                    "Coroner")
_BLUEBOOK_FIRSTS = ("Fed.", "Code", "Stat.", "Stats.", "Laws", "Rev.", "N.D.", "S.D.", "E.D.", "W.D.", "C.D.", "M.D.",
                    "D.", "Del.", "Lloyd")


def _instrument_matches(text: str) -> list:
    """The matches of :data:`_INSTRUMENT_RE` that end with a head word, found from the head words (speed, repair of
    round 2: the pattern opens with "the", which stands everywhere). For each head word the pattern is searched
    in the 160 characters before it; a match counts when its name ends with that head word."""
    out = []
    seen: set[tuple[int, int]] = set()
    find = text.find
    n = len(text)
    for head in _INSTRUMENT_HEADS:
        k = len(head)
        h = find(head)
        while h >= 0:
            end = h + k
            if h > 0 and text[h - 1] in " \u00a0" and not (end < n and (text[end].isalnum() or text[end] == "_")):
                for m in _INSTRUMENT_RE.finditer(text, max(0, h - 160), min(n, end + 12)):
                    if m.end("name") == end and (m.start("name"), end) not in seen:
                        seen.add((m.start("name"), end))
                        out.append(m)
            h = find(head, h + 1)
    return out


def _instrument_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """Spans of :data:`_INSTRUMENT_RE` whose words before the head are all ordinary English words (the Shield lists
    or the public dictionary) or acronyms in capitals, with one ordinary word at least, and no first name."""
    if "Law" not in text and "Guidelines" not in text and "Convention" not in text and "Protocol" not in text \
            and "Code" not in text and "Rules" not in text:
        return []
    from . import en_cross_guard  # local: en_cross_guard imports this module

    out: list[tuple[int, int]] = []
    for m in _instrument_matches(text):
        words = m.group("name").split()[:-1]
        plain = 0
        ok = True
        for w in words:
            low = _low(w)
            if w.isupper() and len(w) >= 3 and w.isalpha():
                continue  # "UNCITRAL", "ABA"
            if low in b.all_first_names and low not in b.vocab and low not in b.common_words:
                ok = False
                break
            if low in b.vocab or low in b.common_words or low in b.legal_terms or en_cross_guard.dictionary_word(low):
                plain += 1
                continue
            ok = False
            break
        if ok and plain:
            out.append((m.start("name"), m.end("name")))
    return out


# v0.4.5 (legal): a class or a collective a pleading defines ('(the "Ohio Class")', '(the "FLSA Collective")'):
# Federal Rule of Civil Procedure 23 classes and 29 U.S.C. 216(b) collectives are defined terms, never companies.
_CLASS_TERM_RE = re.compile(
    r"\((?:collectively,?[  ]|hereinafter[  ])?(?:the|each[  ]a|a)[  ][\"“](?P<t>(?:[A-Z][\w'’\-]*[  ]){0,4}(?:Class|Subclass|Sub-Class|Collective|"
    r"Class[  ]Members|Collective[  ]Members|Settlement[  ]Class|Class[  ]Period|Collective[  ]Period))[\"”]\)"
)
# Words that give the scope of a class or a collective (FRCP 23 practice: "Nationwide Class", "Statewide
# Subclass", "Multistate Class"); the vocabulary lacks them.
_CLASS_SCOPE_WORDS = frozenset({"nationwide", "statewide", "multistate", "multi-state", "countrywide"})
# v0.4.5 (legal): a UK statutory instrument named "Order" needs its year ("The Civil Procedure (Amendment) Order
# 2026", legislation.gov.uk titles); without a year "Order" is too common ("Purchase Order", "Court Order").
_ORDER_RE = re.compile(
    r"(?<![\w])(?:" + _CAPW + r" (?:\([A-Z][^()\n]{0,60}\) )?){1,8}Order,? (?:19|20)\d{2}(?![\w])"
)
# v0.4.5 (legal): US Code and Code of Federal Regulations cites ("42 U.S.C. § 2000e-2", "29 C.F.R. 785.24"),
# The Bluebook rule 12.9 and 14.2; and the Restatements ("Restatement (Second) of Contracts § 90").
_CODE_CITE_RE = re.compile(
    r"(?<![\w])\d{1,3}[  ](?:U\.[  ]?S\.[  ]?C\.(?:[  ]?A\.)?|C\.[  ]?F\.[  ]?R\.|USC|CFR)"
    r"(?:[  ]*§§?)?(?:[  ]*\d[\w.\-–()]{0,20})?"
)
_RESTATEMENT_RE = re.compile(
    r"(?<![\w])Restatement[  ]\((?:First|Second|Third|Fourth)\)(?:[  ]of[  ](?:the[  ])?" + _CAPW
    + r"(?:[  ](?:of|and|the|" + _CAPW + r")){0,4})?"
)
# v0.4.5 (legal): a statute named "Law" ("<State> Labor Law", "Penal Law", "<State> Minimum Wage Law"). The
# consolidated laws of New York and the codes of the other states name statutes by subject; a law firm is often
# named "<Surname> Law". So the words before "Law" must all be dictionary words, subject words of these statute
# titles or jurisdiction names, and either the last word is a subject word or a jurisdiction opens the name.
_LAW_RE = re.compile(r"(?<![\w])((?:" + _CAPW + r" ){1,6})Law(?![\w'’\-])")
# v0.4.5 (legal): treaties, conventions, charters and constitutions: "Convention on the Rights of the Child",
# "Charter of Fundamental Rights", "Treaty on European Union", "<State> Constitution", "Hague Convention".
_TREATY_OF_RE = re.compile(
    r"(?<![\w])(?:Constitution|Charter|Treaty|Convention|Covenant|Protocol)[  ](?:of|on|for|relating[  ]to)"
    r"[  ](?:the[  ])?(" + _CAPW + r"(?:[  ](?:of|on|and|the|for|in|" + _CAPW + r")){0,7})"
)
_TREATY_BEFORE_RE = re.compile(
    r"(?<![\w])((?:" + _CAPW + r" ){1,5})(?:Constitution|Charter|Treaty|Convention|Covenant)(?![\w'’\-])"
)
# Subject words of statute titles named "Law" or "Convention" (New York Consolidated Laws chapter names and the
# usual subjects of state statutes and treaties); public data, lower case.
_STATUTE_SUBJECTS = frozenset((
    "labor labour employment wage wages minimum pay equal human civil rights penal criminal business corporation "
    "corporations partnership obligations general insurance tax taxation family domestic relations education "
    "election executive property real banking compensation workers health public safety traffic vehicle "
    "conservation environmental social services procedure practice rules commercial estates trusts powers "
    "judiciary military transportation agriculture markets housing finance cooperative religious municipal "
    "county town village state city consumer protection privacy data fundamental european american "
    "international federal national constitutional administrative arbitration evidence contract contracts sale "
    "goods carriage hague geneva vienna warsaw montreal rome refugees child children genocide torture "
    "discrimination disabilities persons women collection payment practices fair standards hours leave sick "
    "medical safe whistleblower retaliation overtime benefits unemployment disability accommodation "
    # words of the titles of the main treaties (UN treaty collection, Hague Conference, Council of Europe):
    # "Convention for the Protection of Human Rights and Fundamental Freedoms", "Convention on the Recognition and
    # Enforcement of Foreign Arbitral Awards", "Treaty on the Functioning of the European Union"
    "freedom freedoms liberties political economic cultural status abduction aspects elimination forms racial "
    "prevention punishment recognition enforcement foreign arbitral awards abroad judicial extrajudicial "
    "documents treaties sea union functioning jurisdiction judgments matters applicable law cruel inhuman "
    "degrading treatment").split())
# Section references: "Section 230", "§ 1983", "Rule 12(b)(6)", "Title VII", "Article 6(1)(f)".
_SECTION_REF_RE = re.compile(
    r"(?<![\w])(?:Section|Sections|Sec\.|§§?|Article|Articles|Art\.|Rule|Rules|Title|Chapter|Part|Paragraph|"
    r"Schedule|Clause|Regulation)[  ]*(?:\d+[\w.()\-]*|[IVXLC]+\b)(?![\w])"
)


_WORD_SPLIT_RE = re.compile(r"[\w'’\-]+")
# What may follow a statute name: a section sign or a section word ("Labor Law § 740", "Penal Law section 70").
_AFTER_STATUTE_RE = re.compile(r"[  ]+[A-Z&]")
_SECTION_WORD_AFTER_RE = re.compile(r"[  ]+(?:Section|Sections|Article|Articles|Art\.|Part|Chapter|Title|Rule)\b")
# A statute title that goes on after "Law" with "Against" ("<State> Law Against Discrimination"; New Jersey and
# Washington statute titles): the words after it must read as a statute subject.
_LAW_TAIL_RE = re.compile(r"[  ]+Against[  ]+(?P<w>[A-Z][\w'’\-]*(?:(?:[  ]+(?:and|of|in|the)){0,2}[  ]+[A-Z][\w'’\-]*){0,3})")
# A short name the text declares right after a statute: 'Fair Labor Standards Act ("FLSA")', '(the "NYLL")'.
_STATUTE_ALIAS_RE = re.compile(r"[  ]*\((?:the[  ]+)?[\"“']?(?P<a>[A-Z][A-Za-z0-9.\-]{1,9})[\"”']?\)")


def _jurisdiction_at(words: list[str], i: int) -> int:
    """Number of words of a jurisdiction name starting at ``words[i]`` (lower case), else 0."""
    for n in (4, 3, 2, 1):
        if i + n <= len(words) and " ".join(words[i:i + n]) in _JURISDICTIONS:
            return n
    return 0


def _statute_words_ok(words: list[str], b: Bundle) -> bool:
    """Every word before "Law" or "Convention" is a dictionary word, a subject word or part of a jurisdiction.
    A town is not enough: statutes are named after a state or a country ("New York City" passes as a
    jurisdiction plus the subject word "city"); "Leeds Employment Law" is a law firm."""
    i = 0
    while i < len(words):
        n = _jurisdiction_at(words, i)
        if n:
            i += n
            continue
        w = words[i]
        if not (w in _STATUTE_SUBJECTS or w in b.vocab or w in b.legal_terms or w in b.stopwords):
            return False
        if w in b.places and w not in _STATUTE_SUBJECTS:
            return False  # "Chester Family Law": a firm named after a town
        if w in b.all_first_names and w not in _STATUTE_SUBJECTS:
            return False  # "Jordan Law", "Harper Law": a law firm named after a person
        i += 1
    return True


def _statute_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """v0.4.5 (legal): statutes named "Law", treaties and conventions, statutory instruments named "Order" with a
    year, US Code and CFR cites, Restatements."""
    out: list[tuple[int, int]] = []
    if "Law" in text:
        for m in _LAW_RE.finditer(text):
            end = m.end()
            tail = False
            after = text[end:end + 24]
            if _AFTER_STATUTE_RE.match(after) and not _SECTION_WORD_AFTER_RE.match(after):
                ext = _LAW_TAIL_RE.match(text, end)
                if ext is None or not _statute_words_ok(
                        [_low(w) for w in _WORD_SPLIT_RE.findall(ext.group("w"))], b):
                    continue  # "Labor Law Group", "Employment Law LLP": a firm name goes on
                end = ext.end()  # "New Jersey Law Against Discrimination": the title goes on
                tail = True
            found = [(w.start(1), _low(w.group())) for w in re.finditer(r"([\w'’\-]+)", m.group(1))]
            for k in range(len(found)):  # the longest tail that reads as a statute title
                words = [w for _p, w in found[k:]]
                if words[0] in b.stopwords and len(words) > 1:
                    continue
                if not _statute_words_ok(words, b):
                    if found[k][1] not in b.stopwords and found[k][1] not in b.vocab \
                            and found[k][1] not in b.legal_terms:
                        break  # "Brasklin Employment Law": a name opens the phrase, a firm, not a statute
                    continue
                j = _jurisdiction_at(words, 0)
                if words[-1] not in _STATUTE_SUBJECTS and not (j and j < len(words)) and not tail:
                    continue  # "Texas Law" (a school, a firm), "Summit Law": no subject word
                out.append((m.start() + found[k][0], end))
                break
    if "Con" in text or "Cha" in text or "Tre" in text or "Cov" in text or "Pro" in text:
        for m in _TREATY_OF_RE.finditer(text):
            raw = _WORD_SPLIT_RE.findall(m.group(1))
            if any(legal_form(w, b) for w in m.group(1).split()):
                continue  # "Charter of Quentavo Holdings Inc.": a company's own charter
            if any(w.endswith(("'s", "’s")) or _low(w) in b.titles for w in raw):
                continue  # "Protocol for Mr Daniel Ashworth's return": a person, not a treaty
            if not _statute_words_ok([_low(w) for w in raw], b):
                continue  # "Constitution of the Elmfield Bowls Club": a club's own rules
            out.append((m.start(), m.end()))
        for m in _TREATY_BEFORE_RE.finditer(text):
            found = [(w.start(1), _low(w.group())) for w in re.finditer(r"([\w'’\-]+)", m.group(1))]
            for k in range(len(found)):
                words = [w for _p, w in found[k:]]
                if words[0] in b.stopwords and len(words) > 1:
                    continue
                if _statute_words_ok(words, b) and (
                        any(w in _STATUTE_SUBJECTS for w in words) or _jurisdiction_at(words, 0)):
                    out.append((m.start() + found[k][0], m.end()))
                    break
    if "Order" in text:
        for m in _ORDER_RE.finditer(text):
            # every capital word before "Order", outside the brackets, must read as a statute title; leading
            # stop words go; a name that opens the phrase stops it ("The Quellwick Services Order 2026")
            head = re.sub(r"\([^()\n]*\)", lambda x: " " * len(x.group()), text[m.start():m.end()])
            found = [(w.start(), _low(w.group())) for w in _WORD_SPLIT_RE.finditer(head[:head.rfind("Order")])]
            for k in range(len(found)):
                words = [w for _p, w in found[k:]]
                if words[0] in b.stopwords and len(words) > 1:
                    continue
                if _statute_words_ok(words, b):
                    out.append((m.start() + found[k][0], m.end()))
                    break
                if found[k][1] not in b.vocab and found[k][1] not in b.legal_terms:
                    break
    if "C." in text or "USC" in text or "CFR" in text:
        out.extend((m.start(), m.end()) for m in _CODE_CITE_RE.finditer(text))
    if "Restatement" in text:
        out.extend((m.start(), m.end()) for m in _RESTATEMENT_RE.finditer(text))
    return out


_STATUTE_END_RE = re.compile(r"(?:Act|Acts|Law|Code|Rules|Regulations?|Directive|Ordinance|Statute|Convention|"
                             r"Treaty|Charter|Constitution|Order)(?:,? (?:of )?(?:19|20)\d{2})?$")


def _statute_alias_spans(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """v0.4.5 (legal): the short name a text declares right after a protected statute ('Fair Labor Standards Act
    ("FLSA")', 'Labor Law (the "NYLL")') is that statute everywhere in the text (Bluebook rule 12.9.3, short
    forms; OSCOLA 3.1 short titles). Only a short name in capitals, or one word of the statute title."""
    out: list[tuple[int, int]] = []
    aliases: set[str] = set()
    for s, e in spans:
        if not _STATUTE_END_RE.search(text[s:e]):
            continue
        m = _STATUTE_ALIAS_RE.match(text, e)
        if m is None:
            continue
        alias = m.group("a").rstrip(".")
        letters = [c for c in alias if c.isalpha()]
        if len(letters) < 2:
            continue
        if not (all(c.isupper() for c in letters) or alias in text[s:e].split()):
            continue
        aliases.add(alias)
    for alias in aliases:
        for m in re.finditer(r"(?<![\w\-])" + re.escape(alias) + r"(?![\w\-])", text):
            out.append((m.start(), m.end()))
    return out


# v0.4.5 (legal): published case citations. "X v Y" or "X v. Y" is a published case only when a law report or a
# neutral citation follows Y (The Bluebook rule 10; OSCOLA 2.1 to 2.3):
#   US reporter:  ", 577 U.S. 442 (2016)", ", 134 S.W.3d 195 (Tex. 2004)", ", 61 A.D.3d 62 (1st Dep't 2009)";
#   UK neutral:   " [2014] UKSC 13", " [2003] EWCA Civ 1234", " [2026] EWHC 99 (KB)";
#   UK report:    " [1957] 1 WLR 582", " [2001] 1 AC 596", " (1854) 9 Exch 341".
# The title of the client's own matter ("A v B, Claim No. ...") has no report and stays maskable.
_V_RE = re.compile(r"[  ](?:v|vs|V|VS)\.?[  ](?=[A-Z@(]|[a-z]{1,2}[A-Z])")  # round 2 (refs): "v. iTrade Corp."
# round 2 (refs): a party name may hold a bracketed part ("Harlow Brickworks (Midlands) Ltd", "R (Miller) v ...":
# OSCOLA 2.1.1 keeps the registered company name whole), a series number ("(No 2)", OSCOLA 2.1.1), a name that
# starts with "@" or a lower-case brand letter ("@Home Lettings Ltd", "eBay Inc"; Companies House allows "@").
# Repair of round 2 (law_french S1, S6): the Irish legal forms written in lower case ("Aer Rianta cpt": Companies
# Act 2014), the judicial review form "R (on the application of X) v Y" (OSCOLA 2.1.1) and "(A Child)" stay parts
# of a party name.
_PARTY_TOK = (r"(?:[A-ZÀ-ÖØ-Þ][\w'’\-]*\.?|(?:[A-Z]\.){2,}|&|of|the|and|for|de|du|la|von|van|ex|rel\.|plc|ltd|llp"
              # round 3 merge: "upon" between two capitalised words of a place ("R v Quillton upon Tyne Justices, ex
              # parte X [1998] RA 97", the form of "Newcastle upon Tyne", "Kingston upon Thames")
              # Fix of the round 3 review (M12): only before a river of the English "upon" towns. Before any other
              # capital word "upon" is a word of the sentence, and the words before it are no part of the case.
              # Repair of the fix (M12): also only after the town of such a name ("Newcastle upon Tyne", "Kingston
              # upon Hull", "Burton upon Trent"; the Ordnance Survey names). A river that is also a first name
              # ("served by <name> upon Don <name> v ...") starts no town.
              r"|(?:(?<=Newcastle[ \u00a0])"
              r"|(?<=Kingston[ \u00a0])|(?<=Richmond[ \u00a0])|(?<=Staines[ \u00a0])|(?<=Stratford[ \u00a0])"
              r"|(?<=Berwick[ \u00a0])|(?<=Burton[ \u00a0])|(?<=Barton[ \u00a0])|(?<=Barrow[ \u00a0])"
              r"|(?<=Upton[ \u00a0])|(?<=Wath[ \u00a0])|(?<=Sutton[ \u00a0]))upon"
              r"(?=[ \u00a0](?:Tyne|Thames|Hull|Avon|Tweed|Trent|Humber|Severn|Dearne|Soar|Derwent)(?![\w]))"
              r"|cpt|teo|dac|clg|uc|ulc|p\.?(?=[  ][A-Z])|parte|S\.r\.l\.|S\.p\.A\."
              r"|\(on[  ]the[  ]application[  ]of[  ][A-Z][A-Za-z&'’.\- ]{0,60}\)"
              r"|\([A-Z][A-Za-z&'’.\- ]{0,30}\)|\(No\.?[  ]\d{1,2}\)|@[A-Za-z][\w'’\-]*|[a-z]{1,2}[A-Z][\w'’\-]*)")
_FORM_TOK = (r"(?:Inc\.?|Ltd\.?|L\.?L\.?C\.?|L\.?L\.?P\.?|P\.?L\.?L\.?C\.?|L\.?P\.?|Co\.|Corp\.?|plc|PLC|"
             r"N\.A\.|B\.A\.|B\.V\.|N\.V\.|P\.A\.|P\.C\.|P\.S\.|S\.C\.|F\.S\.B\.|D\.A\.C\.|C\.L\.G\.|"
             r"S\.A\.S\.|S\.A\.R\.L\.|S\.A\.|S\.r\.l\.|S\.p\.A\.|S\.L\.|AG|GmbH)")
_PARTY_X_RE = re.compile(r"(?:" + _PARTY_TOK + r"(?:,[  ](?=" + _FORM_TOK + r"(?:[\s,]|$))|[  ])){0,9}" + _PARTY_TOK
                         + r"$")
# repair of round 2 (law_french S1): ", ex p <applicant>" goes on with the case name (OSCOLA 2.1.1, the older
# judicial review form "R v Secretary of State for Transport, ex p <applicant> Ltd (No 2) [1991] 1 AC 603")
_PARTY_Y_TOK_RE = re.compile(r"(?:,[  ](?=" + _FORM_TOK + r"[\s,]|ex[  ](?:p\.?|parte)[  ][A-Z]))?[  ]?" + _PARTY_TOK)
_REPORT_TOK = r"[A-Z0-9][A-Za-z0-9.'’]{0,9}"
_CITE_AFTER_RE = re.compile(
    # merge 0.4.5: the report may start on the next line after the comma (", <line break> 288 F.3d 101 (...)")
    # round 2 (refs): parallel cites before the parenthetical (The Bluebook rule 10.3.1: "347 U.S. 483, 74 S. Ct.
    # 686 (1954)"), and the subsequent or writ history after the year inside it (rule 10.7 and the Texas Rules of
    # Form: "(Tex. App.—Eastland 2003, pet. denied)", "(Tex. Comm'n App. 1931, holding approved)")
    r"(?:,?[  ]|,[ \t]{0,3}\r?\n[ \t]{0,3})\d{1,4}[  ](?P<rep>" + _REPORT_TOK + r"(?:[  ]" + _REPORT_TOK + r"){0,3})[  ]\d{1,5}"
    r"(?:,[  ]\d{1,5}(?:[\-–]\d{1,5})?)?"
    r"(?:,[  ]\d{1,4}[  ]" + _REPORT_TOK + r"(?:[  ]" + _REPORT_TOK + r"){0,3}[  ]\d{1,5}(?:,[  ]\d{1,5}(?:[\-–]\d{1,5})?)?){0,2}"
    r"[  ]\((?:[^()\n]{0,60}[  ])?(?:1[6-9]|20)\d{2}(?:,[  ][^()\n]{1,60})?\)"
    # repair of round 2 (law_french S6): a report name may hold an apostrophe ("[1975] 2 Lloyd's Rep 509")
    r"|,?[  ]?\[(?:1[6-9]|20)\d{2}\][  ](?:\d{1,3}[  ])?[A-Z][A-Za-z'’]{0,7}(?:[  ][A-Z][A-Za-z]{0,6}){0,2}"
    r"[  ]\d{1,5}(?:[  ]\([A-Za-z ]{1,12}\))?"
    # the nominate reports and the older series: the year in round brackets, the volume, the reporter (with "&"
    # between two reporters' names: "B & S", "M & W", "El & Bl"), the page: "(1863) 3 B & S 826", "(1982) 77 Cr
    # App R 13" (OSCOLA 2.1.2 and its table of the English Reports)
    r"|,?[  ]\((?:1[5-9]|20)\d{2}\)[  ]\d{1,3}[  ][A-Z][A-Za-z.'’]{0,7}(?:[  ](?:&[  ])?[A-Z][A-Za-z.]{0,6}){0,3}"
    r"[  ]\d{1,5}(?![\w])"
    # round 2 (refs): the year in brackets before the report, for the old English "Law Reports" series ("(1870)
    # LR 5 QB 549", OSCOLA 2.2.2) and the California official reports ("(2011) 202 Cal.App.4th 89", California
    # Style Manual 1.1)
    r"|,?[  ]\((?:1[6-9]|20)\d{2}\)[  ](?:L\.?R\.?[  ])?\d{1,4}[  ][A-Z][A-Za-z0-9.]{0,14}(?:[  ][A-Z][A-Za-z0-9.]{0,14}){0,2}"
    r"[  ]\d{1,5}"
    # round 2 (refs): Scottish reports cite the year without brackets ("1992 SC (HL) 104", "1997 SLT 1213",
    # "2001 SCLR 12", "1999 JC 77"; the Session Cases, Scots Law Times and Justiciary Cases series)
    r"|,?[  ](?:18|19|20)\d{2}[  ](?:SC|SLT|SCLR|SCCR|JC|GWD|SLCR|S\.C\.|S\.L\.T\.)"
    r"(?:[  ]\((?:HL|PC|J|Sh[  ]Ct|Land[  ]Ct|Lands[  ]Tr|Notes)\))?[  ]\d{1,5}(?:-\d{1,5})?"
    # round 2 (refs): public-domain (medium-neutral) citations of US state courts and Canadian courts, The Bluebook
    # rule 10.3.3 and table T1: ", 2018 IL App (1st) 170012", ", 2020 UT 15", ", 2017 WI App 9", ", 2019 OK CIV APP
    # 7", ", 2019-Ohio-4410", ", 2021-NMCA-012", ", 2016 Ark. App. 77", ", 2019 SCC 12", ", 2020 ONCA 401"
    r"|,?[ \u00a0](?:19|20)\d{2}(?:[ \u00a0][A-Z]{2,5}(?:[ \u00a0](?:App|APP|CIV[ \u00a0]APP|CR|Super|Crim[ \u00a0]App))?"
    r"(?:[ \u00a0]\(\d{1,2}(?:st|nd|rd|th|d)\))?[ \u00a0]\d{1,7}(?:-U)?"
    r"|-(?:Ohio|NMSC|NMCA|NMCERT)-\d{1,7}|[ \u00a0](?:Ark\.|S\.D\.|N\.D\.|Guam)(?:[ \u00a0]App\.)?[ \u00a0]\d{1,5})"
    # Westlaw and Lexis cites of unreported cases: ", 2019 WL 1234567", ", 2019 U.S. Dist. LEXIS 12345"
    # (The Bluebook rule 18.3.1)
    r"|,?[  ](?:19|20)\d{2}[  ](?:WL|U\.S\.[  ]Dist\.[  ]LEXIS|U\.S\.[  ]App\.[  ]LEXIS|LEXIS)[  ]\d{1,8}"
    # merge 0.4.5: a docket citation of an unreported decision (The Bluebook rule 10.8.1), the form the refs group
    # keeps readable: ", No. 1:19-cv-01234 (S.D.N.Y. Jan. 2, 2020)", ", No. 19-1234, 2020 WL 123456 (...)". The
    # court and date parenthetical is required, so the title of the client's own matter ("A v B, No. 4471")
    # stays maskable.
    # repair of round 2 (law_french B2): the Court of Justice of the European Union. A case is cited by its
    # name with the European Case Law Identifier (Council conclusions 2011/C 127/01: "EU:C:2015:650",
    # "ECLI:EU:T:2019:1"), the European Court Reports ("[2010] ECR I-13849") or the case number in brackets
    # ("(Case C-466/12)", "(Joined Cases C-293/12 and C-594/12)") right after the name
    r"|,?[  ]\(?(?:ECLI:)?EU:[CTF]:(?:19|20)\d{2}:\d{1,4}\)?"
    r"|,?[  ]\[(?:19|20)\d{2}\][  ]ECR[  ](?:I{1,2}-)?\d{1,5}"
    r"|,?[  ]\((?:Joined[  ])?Cases?[  ][CTF][\-‑–]\d{1,4}/\d{2}(?:[  ]P{1,2}U?)?"
    r"(?:(?:,[  ]|[  ]and[  ]|[  ]to[  ])[CTF][\-‑–]\d{1,4}/\d{2}(?:[  ]P{1,2}U?)?){0,4}\)"
    r"|,[  ]Nos?\.[  ][\w:.\-–/]{1,30}(?:,[  ](?:19|20)\d{2}[  ](?:WL|LEXIS)[  ]\d{1,8})?"
    r"[  ]\([^()\n]{0,40}(?:19|20)\d{2}\)"
    # 0.4.6 (C1): newspaper law reports (OSCOLA 2.1.5 / 2.2.4): ", The Times, 12 March 1998", "Times Law Report"
    r"|,?[ \u00a0]\(?(?:(?:The[ \u00a0])?(?:Times|Independent|Guardian|Financial[ \u00a0]Times|Daily[ \u00a0]Telegraph)"
    r"|Times[ \u00a0]Law[ \u00a0]Reports?),?[ \u00a0]\d{1,2}[ \u00a0](?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|"
    r"Nov\.?|Dec\.?)[ \u00a0](?:18|19|20)\d{2}\)?"
)
# Words that open a citation sentence and are not part of a party name ("See", "In", "Following").
_CITE_SIGNALS = frozenset({"see", "in", "cf", "but", "also", "following", "under", "applying", "per", "after",
                           "accord", "contra", "compare", "e.g", "as", "and", "the", "citing", "quoting"})
_MONTHS_EN = frozenset({"january", "february", "march", "april", "may", "june", "july", "august", "september",
                        "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
                        "sept", "oct", "nov", "dec"})


_OWN_TITLE_BEFORE_RE = re.compile(r"(?<![\w])(?:Mr|Mrs|Ms|Mx|Miss|Dr|Sir|Dame|Lord|Lady)\.?[  ]$")


def _party_core(party: str) -> str:
    """A party name without its legal form ("Pellworth Mills, Inc." -> "Pellworth Mills")."""
    return re.sub(r"(?:,?[  ]" + _FORM_TOK + r")+$", "", party).strip(" ,")


# Helpers of _citation_spans (v0.4.5, legal). A legal form followed by a capital word that is not a form; a legal
# form right after a name; the word before a form; a courtesy title and the word after it; the rule 10.9 short
# cite after a party name (", 577 U.S. at 455", ", supra").
_FORM_THEN_CAP_RE = re.compile(r"(?<![\w])" + _FORM_TOK + r"[ \u00a0]+(?=[A-Z])(?!" + _FORM_TOK + r"(?:[\s,]|$))")
_FORM_AFTER_RE = re.compile(r",?[ \u00a0]" + _FORM_TOK + r"(?![\w])")
_LAST_WORD_RE = re.compile(r"([\w'\u2019\-&]+)\.?$")
_KEY_WORD_RE = re.compile(r"[\w'\u2019\-&]+")
_TITLE_THEN_WORD_RE = re.compile(r"(?<![\w])(?:Mr|Mrs|Ms|Mx|Miss|Dr|Sir|Dame|Lord|Lady)\.?[ \u00a0](?P<w>[\w'\u2019\-&]+)")
_WORDCH_RE = re.compile(r"[\w\-]")
_WORD_START_RE = re.compile(r"(?<![\w\-])[\w&]")
_SHORT_CITE_AFTER_RE = re.compile(r",[ \u00a0](?:supra\b|\d{1,4}[ \u00a0]" + _REPORT_TOK + r"(?:[ \u00a0]" + _REPORT_TOK
                                  + r"){0,3},?[ \u00a0]at[ \u00a0]\*{0,2}\d)")


_CAMEL_RE = re.compile(r"[a-z]{1,2}[A-Z]")
_PROC_RE = re.compile(
    r"(?<![\w])(?:(?:In[  ]re|IN[  ]RE|In[  ]the[  ][Mm]atter[  ]of|Matter[  ]of|Ex[  ]parte|Re)"
    r"(?:[  ]+(?:the[  ]+)?(?:Marriage|Estate|Guardianship|Conservatorship|Will|Trust|Adoption|Custody|"
    r"Application|Petition)[  ]+of)?"
    r"|(?:the[  ]+)?(?:Estate|Marriage|Guardianship|Conservatorship|Will|Trust)[  ]+of)[  ](?=[A-Z@])"
)


@lru_cache(maxsize=256)
def _word_start_re(firsts: str) -> "re.Pattern[str]":
    """:data:`_WORD_START_RE` for the words that start with one of ``firsts``."""
    return re.compile(r"(?<![\w\-])[" + re.escape(firsts) + r"]")


def _party_then_cite(text: str, p: int) -> "tuple[int, Optional[re.Match[str]]]":
    """Party Y that starts at ``p`` and the report citation right after it: (end of Y, citation match or None)."""
    y_end = p
    for _ in range(12):
        tm = _PARTY_Y_TOK_RE.match(text, y_end)
        if tm is None:
            break
        y_end = tm.end()
        cm = _CITE_AFTER_RE.match(text, y_end)
        if cm is not None:
            rep = cm.groupdict().get("rep")
            if rep is not None and (any(_low(w) in _MONTHS_EN for w in rep.split())
                                    or not any("." in w or (w.isupper() and len(w) >= 2) for w in rep.split())):
                continue  # "A v B, 12 March 2026 (2026)": a date, not a reporter
            return y_end, cm
    return y_end, None


def _surname_party(party: str) -> bool:
    """One name word and no legal form: The Bluebook (rule 10.2.1(g)) and OSCOLA (2.1.1) cite a person by the
    surname alone, so the same surname elsewhere in the file is no proof that the file's person is the party."""
    return len(_KEY_WORD_RE.findall(party)) == 1 and _FORM_AFTER_RE.search(party) is None


_PERSON_TITLE_RE = re.compile(r"(?<![\w])(?:Mr|Mrs|Ms|Mx|Miss|Dr)\.?[ \u00a0]+([A-Z][\w'\u2019\-]+)"
                              r"(?:[ \u00a0]+([A-Z][\w'\u2019\-]+))?")
_PERSON_TITLES = frozenset({"mr", "mrs", "ms", "mx", "miss", "dr"})
# The plain strings one of these patterns starts with (see ``normalize.finditer_at``); "Mrs" starts with "Mr".
_PERSON_TITLE_FIRSTS = ("Mr", "Ms", "Mx", "Miss", "Dr")
_TITLE_FIRSTS = ("Mr", "Ms", "Mx", "Miss", "Dr", "Sir", "Dame", "Lord", "Lady")
_PROC_FIRSTS = ("In ", "In\u00a0", "IN ", "IN\u00a0", "Matter", "Ex ", "Ex\u00a0", "Re ", "Re\u00a0",
                "Estate ", "Estate\u00a0", "Marriage ", "Marriage\u00a0", "Guardianship ", "Guardianship\u00a0",
                "Conservatorship ", "Conservatorship\u00a0", "Will ", "Will\u00a0", "Trust ", "Trust\u00a0",
                "the Estate", "the Marriage", "the Guardianship", "the Conservatorship", "the Will", "the Trust")
_PROC_GATES = ("re ", "Re ", "RE ", "re\u00a0", "Re\u00a0", "RE\u00a0", "parte", "atter of",
               "Estate of", "Marriage of", "Guardianship of", "Conservatorship of", "Will of", "Trust of")
_JUDICIAL_AFTER_TITLE = frozenset({"Justice", "Recorder", "Registrar", "Judge", "Deputy", "President", "Commissioner",
                                   "Speaker", "Chancellor", "Master"})
_X_TOK_RE = re.compile(r"\([^()\n]{0,40}\)|[\w.'\u2019\-&@]+")


def _title_persons(text: str) -> frozenset[str]:
    """The words that the text writes right after a courtesy title ("Mr Ansel Torvik"): the persons of the file."""
    if "M" not in text and "D" not in text:
        return frozenset()
    words: set[str] = set()
    for m in finditer_at(_PERSON_TITLE_RE, text, _PERSON_TITLE_FIRSTS):
        if m.group(1) in _JUDICIAL_AFTER_TITLE:
            continue  # "Mr Justice Hale": a judge of a reported case, not a person of the file
        words.update(w for w in m.groups() if w)
    return frozenset(words)


def _x_after_person(text: str, xs: int, vs: int, persons: frozenset[str]) -> int:
    """Round 2 (refs): where party X really starts. A case name names a person by the surname, never with a courtesy
    title (The Bluebook rule 10.2.1(g), OSCOLA 2.1.1), so the walk back of party X stops at a title and at the name
    after it, and at "and", "of" or a bracketed part that follows a person of the file (a name the text writes
    after a title). A company party with "and" or "of" ("Bank of Avalon", "Hale and Sons Ltd") keeps both."""
    toks = [(m.start(), m.end(), m.group()) for m in _X_TOK_RE.finditer(text, xs, vs)]
    cut = xs
    i = 0
    n = len(toks)
    while i < n:
        w = toks[i][2]
        if w.rstrip(".").lower() in _PERSON_TITLES:
            j = i + 1
            while j < n and toks[j][2][:1].isupper():
                j += 1
                # 0.4.5 close-out (M1): the name ends with its sentence ("We act for Ms Ines Garroway. Under G.B.
                # Tull Furniture Co. v. ..."): a word of 4 letters or more with a full stop is no initial and no
                # short form, so the walk stops there and the case name after it keeps its first party
                if toks[j - 1][2].endswith(".") and len(toks[j - 1][2]) > 4:
                    break
            if j < n and (toks[j][2].startswith("(") or toks[j][2] in ("and", "of", "&")):
                j += 1
            cut = toks[j][0] if j < n else vs
            i = j
            continue
        if (w in ("and", "of", "&") or w.startswith("(")) and i > 0:
            k = i - 1
            group = []
            while k >= 0 and toks[k][0] >= cut and toks[k][2][:1].isupper():
                group.append(toks[k][2].rstrip("."))
                k -= 1
            if group and any(g in persons for g in group):
                cut = toks[i + 1][0] if i + 1 < n else vs
        i += 1
    return cut


# Abbreviations of party names that are also English words (The Bluebook table T6: "Enters." = Enterprises,
# "Prods." = Products, "Found." = Foundation, "Stores", ...): a full stop after them does not end a sentence.
_T6_WORD_ABBREVS = frozenset({"enters", "prods", "found", "indus", "assoc", "assocs", "const", "contl", "distrib",
                              "mach", "props", "trans", "comms", "admin", "admins", "consol", "coops", "mutual",
                              "bros", "depts", "grain", "metro", "motor", "econ", "labs"})
_X_SENT_TOK_RE = re.compile(r"[^\s()]+")


def _x_after_sentence_end(text: str, xs: int, vs: int) -> int:
    """0.4.5 repair of round 2 (leaks B3): party X never runs over the end of the sentence before it. A token that
    ends with a full stop ends a sentence when it holds 3 digits or more (a reference: "Policy No. QZT-55120-38.
    See ...") or when it is an English word of more than 4 letters that is no abbreviation of a party name ("...
    in the Dispute. Brackley v ..."). A token with 4 digits or more is a reference and never a part of a party
    name, with or without a full stop. Party X then starts after the last such token."""
    seg = text[xs:vs]
    if "." not in seg and not any(c.isdigit() for c in seg):
        return xs
    cut = xs
    toks = list(_X_SENT_TOK_RE.finditer(text, xs, vs))
    for i, tm in enumerate(toks[:-1]):  # the last token is the end of party X itself
        w = tm.group()
        digits = sum(c.isdigit() for c in w)
        if digits >= 4:
            cut = tm.end()
            continue
        if not w.endswith(".") or not toks[i + 1].group()[:1].isupper():
            continue
        core = w[:-1]
        if digits >= 3:
            cut = tm.end()
        elif len(core) > 4 and core.isalpha() and (core.islower() or core[1:].islower()):
            low = _low(core)
            if low in _T6_WORD_ABBREVS:
                continue
            from . import en_cross_guard  # local: en_cross_guard imports this module

            if en_cross_guard.dictionary_word(low):
                cut = tm.end()
    return cut


_X_GIVEN_OF_RE = re.compile(r"(?P<g>[A-Z][a-z'’\-]+)[ \u00a0](?P<s>[A-Z][\w'’\-]+)[ \u00a0]of[ \u00a0](?=[A-Z@])")


def _x_after_given_name(text: str, xs: int, vs: int, b: Bundle) -> int:
    """0.4.5 close-out of round 2 (M6): a case name gives a person by the surname and a body by its full name; it
    never opens with "<given name> <surname> of <body>" (The Bluebook rule 10.2.1(g), OSCOLA 2.1.1). So when party X
    holds that form with a first name of the lexicon ("Orla Fenwick of Marrowby LLP v Castell [2020] ..."), the
    person is no part of the case name: party X starts at the body. "Mayor of Kessock", "Bank of Avalon" and
    "Governors of Halbrook School" open with no first name and keep their start."""
    if " of " not in text[xs:vs]:
        return xs
    for m in _X_GIVEN_OF_RE.finditer(text, xs, vs):
        if (m.start() == xs or text[m.start() - 1] in " \u00a0") and is_first_name(m.group("g"), b) \
                and _low(m.group("s")) not in b.org_generic:
            xs = m.end()  # also after the words before the name ("The statement of <given> <surname> of ...")
    return xs


def _word_span(text: str, s: int, e: int) -> tuple[int, int]:
    """``[s, e)`` without the spaces and punctuation at its ends."""
    while s < e and not (text[s].isalnum() or text[s] == "@"):
        s += 1
    while e > s and not text[e - 1].isalnum():
        e -= 1
    return s, e


_LAST_CITES: list = [None]  # (text, spans, surnames) of the last text; emptied by masker.drop_text_caches


def _citation_spans_cached(text: str, b: Bundle) -> tuple[list[tuple[int, int]], frozenset[tuple[int, int]]]:
    hit = _LAST_CITES[0]
    if hit is not None and hit[0] is text:
        return list(hit[1]), hit[2]
    sink: list[tuple[int, int]] = []
    spans = _citation_spans(text, b, sink)
    res_spans = tuple(spans)
    res_sink = frozenset(sink)
    _LAST_CITES[0] = (text, res_spans, res_sink)
    return spans, res_sink


def cited_surname_spans_en(text: str) -> frozenset[tuple[int, int]]:
    """0.4.5 round 2 (refs): the spans of the parties of reported case citations that are a surname alone
    ("Tremlow" in "Tremlow v Ashgate [1994] 2 WLR 77", or "In re Marriage of Tremlow, 200 Cal. App. 4th 12 (2011)").
    The Bluebook (rule 10.2.1(g)) and OSCOLA (2.1.1) cite a person by the surname only, and the masker keeps these
    parties readable (LABELS.md: a citation is always a legal reference), so the last canary keeps them too.
    English texts only."""
    if " v" not in text and " V" not in text and not any(g in text for g in _PROC_GATES):
        return frozenset()
    _, res_sink = _citation_spans_cached(text, bundle("en"))
    return res_sink


def _citation_spans(text: str, b: Bundle, sink: Optional[list] = None) -> list[tuple[int, int]]:
    """v0.4.5 (legal): published case citations, from the first party to the end of the report, and the short
    forms the same text uses later: the "X v Y" title again anywhere, and a party name alone only in the short
    form shapes of The Bluebook rule 10.9 ("Garrowby, 512 U.S. at 305", "Garrowby, supra", "In Garrowby, the
    court"). A bare mention of a party elsewhere ("Our client Garrowby Mills was sued") stays maskable.
    Speed: one pass over the text for each kind of evidence, then set and dictionary lookups (no scan per party)."""
    out: list[tuple[int, int]] = []
    found: list[tuple[int, int, int, int, int]] = []
    persons: Optional[frozenset[str]] = None

    def _x_start_for(vm_start: int, min_ls: int) -> tuple[Optional[int], int]:
        ls = max(min_ls, vm_start - 120)
        nl = text.rfind("\n", ls, vm_start)
        if nl >= 0:
            ls = nl + 1
        xm = _PARTY_X_RE.search(text, ls, vm_start)
        if xm is None:
            return None, 0
        xs = xm.start()
        for fm in _FORM_THEN_CAP_RE.finditer(text, xs, vm_start):
            xs = fm.end()
        xs = _x_after_sentence_end(text, xs, vm_start)
        x0 = xs
        for tok in re.finditer(r"[\w.'’\-&]+", text[x0:vm_start]):
            if _low(tok.group()) in _CITE_SIGNALS or not tok.group()[:1].isupper() and tok.group() != "&" \
                    and not _CAMEL_RE.match(tok.group()):
                xs = x0 + tok.end()
                continue
            break
        nonlocal persons
        if persons is None:
            persons = _title_persons(text)
        xs = _x_after_person(text, xs, vm_start, persons)
        xs = _x_after_given_name(text, xs, vm_start, b)
        while xs < vm_start and not text[xs].isalnum() and not (text[xs] == "@" and _WORDCH_RE.match(text, xs + 1)):
            xs += 1
        return xs, x0

    for vm in _V_RE.finditer(text):
        # party Y and the citation after it
        y_end, cite = _party_then_cite(text, vm.end())
        if cite is None:
            continue
        xs, x0 = _x_start_for(vm.start(), 0)
        if xs is None:
            continue
        if xs >= vm.start():
            if xs > x0:  # the whole of X was a person of the file: keep the rest of the citation, X stays maskable
                found.append((vm.start(), vm.start(), vm.end(), y_end, cite.end()))
            continue
        found.append((xs, vm.start(), vm.end(), y_end, cite.end()))
    # 0.4.6 (A1): consolidated appeals joined by a semicolon on the same line share the trailing report citation
    # ("Miller v Miller; McFarlane v McFarlane [2006] UKHL 24", OSCOLA 2.1.5).
    chained: list[tuple[int, int, int, int, int]] = []
    for xs, vs, ve, ye, ce in found:
        if xs == vs:
            continue
        cur_xs = xs
        for _ in range(3):
            p = cur_xs
            while p > 0 and text[p - 1] in " \t\u00a0":
                p -= 1
            if p <= 0 or text[p - 1] != ";":
                break
            semi = p - 1
            seg_lo = max(0, semi - 140)
            nl = text.rfind("\n", seg_lo, semi)
            if nl >= 0:
                seg_lo = nl + 1
            sc = text.rfind(";", seg_lo, semi)
            if sc >= 0:
                seg_lo = sc + 1
            vms = list(_V_RE.finditer(text, seg_lo, semi))
            if not vms:
                break
            vm2 = vms[-1]
            y2_end = vm2.end()
            for _ in range(12):
                tm = _PARTY_Y_TOK_RE.match(text, y2_end, semi)
                if tm is None:
                    break
                y2_end = tm.end()
            if y2_end <= vm2.end() or text[y2_end:semi].strip(" \t\u00a0"):
                break
            xs2, _x02 = _x_start_for(vm2.start(), seg_lo)
            if xs2 is None or xs2 >= vm2.start():
                break
            chained.append((xs2, vm2.start(), vm2.end(), y2_end, y2_end))
            cur_xs = xs2
    if chained:
        found.extend(chained)
    # round 2 (refs): a case name with a procedural phrase and one party ("In re Hartwell Casualty Co., 633 S.W.3d
    # 120 (Tex. 2022)", "Ex parte Ollard, 12 So. 3d 4 (Ala. 2009)", "Re Brantmoor Ltd [2005] UKHL 41"; The Bluebook
    # rule 10.2.1(b), OSCOLA 2.1.1). Stored with an empty party X, so the rules below treat it as "X v Y".
    if any(g in text for g in _PROC_GATES):
        for pm in finditer_at(_PROC_RE, text, _PROC_FIRSTS):
            y_end, cite = _party_then_cite(text, pm.end())
            if cite is not None:
                found.append((pm.start(), pm.start(), pm.end(), y_end, cite.end()))
    if not found:
        return out
    cites = IntervalSet()
    for xs, vs, ve, ye, ce in found:
        cites.add(xs, ce)

    # Evidence that a name belongs to this file, collected once: a legal form right after it, or a courtesy title
    # right before it, outside any citation. Keyed by the last word (form) or the first word (title).
    form_ends: dict[str, list[int]] = {}
    for fm in _FORM_AFTER_RE.finditer(text):
        if cites.overlaps(fm.start() - 1, fm.start()):
            continue  # inside a citation: no evidence (keeps each list short, so own() stays linear)
        wm = _LAST_WORD_RE.search(text, max(0, fm.start() - 40), fm.start())
        if wm is not None:
            form_ends.setdefault(wm.group(1), []).append(fm.start())
    title_starts: dict[str, list[int]] = {}
    for tm in finditer_at(_TITLE_THEN_WORD_RE, text, _TITLE_FIRSTS):
        if not cites.overlaps(tm.start("w"), tm.end("w")):
            title_starts.setdefault(tm.group("w"), []).append(tm.start("w"))

    def own(core: str) -> bool:
        """The party is named in this text outside any citation with a legal form after it or a courtesy title
        before it: a party of this file (the client's own reported case), so it stays maskable."""
        words = _KEY_WORD_RE.findall(core)
        if not words:
            return False
        n = len(core)
        for e in form_ends.get(words[-1], ()):
            s = e - n
            if s >= 0 and text.startswith(core, s) and (s == 0 or not _WORDCH_RE.match(text, s - 1)) \
                    and not cites.overlaps(s, e):
                return True
        for s in title_starts.get(words[0], ()):
            e = s + n
            if text.startswith(core, s) and not _WORDCH_RE.match(text, e) and not cites.overlaps(s, e):
                return True
        return False

    # Short forms and bare mentions: one pass over the word starts of the text, candidates looked up by their first
    # 3 characters. A "X v Y" title again is a short form anywhere; a party name alone is a short form only in the
    # rule 10.9 shapes; elsewhere, outside any citation, it is a bare mention: the party is then treated as a party
    # of this file ("Our client Northgate Foods was sued ... Garcia v. Northgate Foods, Inc., 512 F.3d 1") and
    # stays maskable everywhere.
    title_of: list[str] = []
    cores: list[tuple[str, str]] = []
    for xs, vs, ve, ye, ce in found:
        xc, yc = _party_core(text[xs:vs]), _party_core(text[ve:ye])
        cores.append((xc, yc))
        title_of.append(text[xs:vs] + text[vs:ve] + yc)
    # index: first 3 characters -> length -> candidate -> is a title. At a word start the work is one set lookup
    # per distinct length, whatever the number of citations.
    index: dict[str, dict[int, dict[str, bool]]] = {}
    for short in {c for pair in cores for c in pair if len(c) >= 3}:
        index.setdefault(short[:3], {}).setdefault(len(short), {})[short] = False
    for short in set(title_of):
        index.setdefault(short[:3], {}).setdefault(len(short), {})[short] = True
    lengths = {k: sorted(v, reverse=True) for k, v in index.items()}
    title_hits: list[tuple[int, int, str]] = []
    shape_hits: list[tuple[int, int, str]] = []
    bare: set[str] = set()
    eponyms: Optional[list] = None
    skip_to = -1
    # speed (0.4.6): when the number of 3-character prefixes is bounded, locate them directly with C str.find
    # instead of visiting every capitalised word in Python; exact same positions in sorted order.
    if 0 < len(index) <= 128:
        cand_starts: set[int] = set()
        t_find = text.find
        for k3 in index:
            if not re.match(r"[\w&]", k3):
                continue
            p = t_find(k3)
            while p >= 0:
                if p == 0 or not _WORDCH_RE.match(text, p - 1):
                    cand_starts.add(p)
                p = t_find(k3, p + 1)
        pos_iter = sorted(cand_starts)
    else:
        firsts = "".join(sorted({k[0] for k in index if re.match(r"[\w&]", k)}))
        starts = _word_start_re(firsts) if 0 < len(firsts) <= 40 else _WORD_START_RE
        pos_iter = (wm.start() for wm in (starts.finditer(text) if firsts else ()))
    for s in pos_iter:
        if s < skip_to:
            continue
        key = text[s:s + 3]
        by_len = index.get(key)
        if not by_len:
            continue
        for n in lengths[key]:
            short = text[s:s + n]
            is_title = by_len[n].get(short)
            if is_title is None:
                continue
            e = s + n
            if _WORDCH_RE.match(text, e) or _FORM_AFTER_RE.match(text, e):
                continue
            if is_title:
                title_hits.append((s, e, short))
                skip_to = e
                break
            if cites.overlaps(s, e):
                break
            if _SHORT_CITE_AFTER_RE.match(text, e) or (
                    text[max(0, s - 3):s] in ("In ", "in ") and text.startswith(",", e)):
                shape_hits.append((s, e, short))
            else:
                # repair of round 2 (law_french S1): a party named inside a legal eponym ("the Revlon duties")
                # is the law again, not a party of this file
                if eponyms is None:
                    from . import en_people_r2  # local: that module imports this one

                    eponyms = en_people_r2.legal_name_intervals(text)
                if not any(a <= s and e <= z for a, z in eponyms):
                    bare.add(short)
            break

    titles: set[str] = set()
    parties: set[str] = set()
    for (xs, vs, ve, ye, ce), (xc, yc), title in zip(found, cores, title_of):
        # round 2 (refs): a party cited by a surname alone stays readable even when the file names a person with
        # that surname ("Tremlow v Ashgate [1994] 2 WLR 77" and "the witness Mr Tremlow"): the citation is
        # public law; the person of the file is masked where the file names him.
        x_sur, y_sur = _surname_party(text[xs:vs]), _surname_party(text[ve:ye])
        x_own = (xc in bare or own(xc)) and not x_sur
        y_own = (yc in bare or own(yc)) and not y_sur
        if not x_own and xs < vs:
            out.append((xs, vs))
            parties.add(xc)
            if sink is not None and x_sur:
                sink.append(_word_span(text, xs, vs))
        out.append((vs, ve))
        if not y_own:
            out.append((ve, ye))
            parties.add(yc)
            if sink is not None and y_sur:
                sink.append(_word_span(text, ve, ye))
        out.append((ye, ce))
        if not (x_own or y_own):
            titles.add(title)
    out.extend((s, e) for s, e, short in title_hits if short in titles)
    out.extend((s, e) for s, e, short in shape_hits if short in parties)
    return out


@lru_cache(maxsize=None)
def whitelist_matcher_en() -> PhraseMatcher:
    pm = PhraseMatcher(gap=r"[ .'’\-&,]{0,3}")
    for phrase in bundle("en").whitelist_phrases:
        toks = phrase_tokens(phrase)
        if toks:
            pm.add(toks, phrase)
    return pm


def _refs_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """Round 2 (refs): US counties and parishes, rules of procedure and evidence (``protect_refs_en``)."""
    return legal_ref_spans_en(text, _JURISDICTIONS, b.first_names, fold_word)


_ACT_GATES = ("Act", "Regulation", "Code", "Rules", "Directive", "Ordinance", "Statute", "Amendment")
_SEC_GATES = ("Section", "Sec.", "§", "Article", "Art.", "Rule", "Title", "Chapter", "Part", "Paragraph",
              "Schedule", "Clause", "Regulation")


def _core_law_spans(scan: str, include_seats: bool = False) -> list[tuple[int, int]]:
    """Run the core protected-interval patterns only when their required literal word appears in ``scan``."""
    spans: list[tuple[int, int]] = []
    if "Court" in scan or "Tribunal" in scan:
        spans.extend((m.start(), m.end()) for m in _COURT_RE.finditer(scan))
    if " of " in scan or " for " in scan or " on " in scan:
        spans.extend((m.start(), m.end()) for m in _BODY_RE.finditer(scan))
    if "Borough" in scan or "Council" in scan:
        spans.extend((m.start(), m.end()) for m in _COUNTY_RE.finditer(scan))
    if any(w in scan for w in _ACT_GATES):
        spans.extend((_act_law_start(m), m.end()) for m in _ACT_RE.finditer(scan))
    if any(w in scan for w in _SEC_GATES):
        spans.extend((m.start(), m.end()) for m in _SECTION_REF_RE.finditer(scan))
    if "HM" in scan or "Majesty" in scan:
        spans.extend((m.start(), m.end()) for m in _HM_BODY_RE.finditer(scan))
    if include_seats:
        if "itting" in scan or "ITTING" in scan:
            spans.extend((m.start(), m.end()) for m in _COURT_SEAT_RE.finditer(scan))
        if "istrict" in scan or "ISTRICT" in scan or "OF" in scan:
            spans.extend((m.start(), m.end()) for m in _DISTRICT_RE.finditer(scan))
    return spans


def law_name_intervals_en(text: str) -> IntervalSet:
    """0.4.5 round 2 (refs): the English spans that name the law itself: courts, public bodies, counties, districts,
    statutes, sections and rules. Never a cited-case party (``_citation_spans``) and never a whitelist vendor. The
    last canary of the service leaves a one-word company value alone only inside these spans ("in and for Pinellas
    County" when a client company is "Pinellas Bay Awning LLC"). English texts only."""
    b = bundle("en")
    scan = blank_long_runs(text)  # B4 (M9): the same text for every ordinary text
    spans = _core_law_spans(scan, include_seats=True)
    if "Court at " in text or "Courts at " in text:
        spans.extend((m.start(), m.end()) for m in _COURT_AT_RE.finditer(text))  # repair of round 2 (S3)
    spans.extend(_statute_spans(text, b))
    spans.extend(_refs_spans(text, b))
    merged: list[list[int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = IntervalSet()
    for s, e in merged:
        out.add(s, e)
    return out


_LEI_LABEL_RE = re.compile(r"(?<![\w])LEI(?=(?:[  ](?i:code|number|no\.?))?[  ]{0,2}[:#]?[  ]{0,2}[A-Z0-9]{18}\d{2}(?![\w]))")


def _law_form_spans(text: str, b: Bundle) -> list[tuple[int, int]]:
    """Repair of round 2 (law_french S3, S6, S7): courts named with their seat, Bluebook words and the Lloyd's
    reports, standard form contracts, statutes named with a head word. Each scan runs only when its cue is in the
    text."""
    out: list[tuple[int, int]] = []
    if "Court at " in text or "Courts at " in text or "Court at\u00a0" in text:
        out.extend((m.start(), m.end()) for m in finditer_at(_COURT_AT_RE, text, _COURT_AT_FIRSTS))
    if "Ann." in text or "Reg." in text or "D." in text or "Del." in text or "Lloyd" in text:
        out.extend((m.start(), m.end()) for m in finditer_at(_BLUEBOOK_WORDS_RE, text, _BLUEBOOK_FIRSTS))
    if "JCT" in text or "NEC" in text or "FIDIC" in text or "ISDA" in text or "LMA" in text:
        out.extend((m.start(), m.end()) for m in _STD_FORM_RE.finditer(text))
    out.extend(_instrument_spans(text, b))
    if "LEI" in text:  # the label of an ISO 17442 identifier is a label, never a speaker named "Lei"
        out.extend((m.start(), m.start() + 3) for m in _LEI_LABEL_RE.finditer(text))
    return out


def protected_intervals_en(text: str, folded: Folded, ftoks: list[tuple[str, int, int]], *,
                           release: Collection[str] = ()) -> IntervalSet:
    """Original-text intervals that the English rules and the NER must never mask: whitelist phrases
    (courts, agencies, statutes, vendors), court and public-body patterns, named acts and codes, section
    references. ``release`` (v0.4, P1): folded whitelist phrases that this text's dossier may mask (the vendor that
    is its own company); their mentions are not protected. Default none: the protection is complete."""
    out = IntervalSet()
    spans: list[tuple[int, int]] = []
    released = frozenset(release) if release else frozenset()
    for i, j, phrase in whitelist_matcher_en().find_all(folded.text, ftoks):
        if released and phrase in released:
            continue
        spans.append(folded.span(ftoks[i][1], ftoks[j - 1][2]))
    scan = blank_long_runs(text)  # B4 (M9): the same text for every ordinary text
    spans.extend(_core_law_spans(scan, include_seats=False))
    b = bundle("en")
    spans.extend(_law_form_spans(text, b))  # repair of round 2 (law_french S3, S6, S7)
    spans.extend(_nhs_spans(text, b))  # v0.4.5 (legal)
    spans.extend(_statute_spans(text, b))
    spans.extend(_place_spans(text, b))
    spans.extend(_citation_spans_cached(text, b)[0])
    spans.extend(_refs_spans(text, b))  # round 2 (refs): US counties, rules by number
    from .detectors_addr_en import ie_county_spans  # here: that module imports the detectors

    spans.extend(ie_county_spans(text))  # 0.4.5 close-out (M7): "Co. Clare", "County Kerry" are places
    if "(" in text:
        terms = {m.group("t") for m in _CLASS_TERM_RE.finditer(text)
                 if not any(is_distinctive(w, b) and _low(w) not in _CLASS_SCOPE_WORDS
                            for w in m.group("t").split())}  # not "the Brasklin Class"
        for term in terms:
            for m in re.finditer(r"(?<![\w\-])" + re.escape(term) + r"(?![\w\-])", text):
                spans.append((m.start(), m.end()))
    spans.extend(_statute_alias_spans(text, spans))
    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in merged:
        out.add(s, e)
    return out


# ---------------------------------------------------------------------------
# 6. Per-language regexes for the masker (title and salutation before a known name)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def title_before_re(lang: str = "fr") -> "re.Pattern[str]":
    """Regex matched against the text right before a name: a title ends there ("Mr. ", "Dr ", "Judge ")."""
    if not str(lang).lower().startswith("en"):
        from .masker import _TITLE_BEFORE_RE  # the v0.1 French regex stays the French one
        return _TITLE_BEFORE_RE
    b = bundle("en")
    short = sorted((t for t in b.titles if len(t) <= 5), key=len, reverse=True)
    long_ = sorted((t for t in b.titles if len(t) > 5), key=len, reverse=True)
    return re.compile(
        r"(?:(?<![\w.])(?:" + "|".join(re.escape(t).capitalize() for t in short) + r"|"
        + "|".join(re.escape(t).upper() for t in short) + r")\.?"
        r"|(?i:(?<![\w.])(?:" + "|".join(re.escape(t) for t in long_) + r")))[ \t  ]+$"
    )


@lru_cache(maxsize=None)
def salute_before_re(lang: str = "fr") -> "re.Pattern[str]":
    """Regex matched against the text right before a name: a greeting on the same line ("Hi ", "Dear ") or a
    sign-off on the previous line ("Best,\\n")."""
    if not str(lang).lower().startswith("en"):
        from .masker import _SALUTE_BEFORE_RE
        return _SALUTE_BEFORE_RE
    return re.compile(
        r"(?i)(?:\b(?:hi|hello|hey|dear|hiya|howdy|greetings|thanks|thank\s+you|cheers|cc|good\s+(?:morning|afternoon|evening))"
        r"\s*,?\s*(?:all|everyone|both|again|there)?\s*,?\s*$"
        r"|(?:best|regards|kind\s+regards|best\s+regards|warm\s+regards|many\s+thanks|thanks(?:\s+again)?|thank\s+you|"
        r"sincerely|yours\s+(?:sincerely|truly|faithfully)|cheers|cordially|respectfully|warmly|talk\s+soon|take\s+care|"
        r"all\s+the\s+best|best\s+wishes)\s*[,.!]?\s*\n\s*$)"
    )
