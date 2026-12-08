"""Merge NER spans into the masker's candidates, with the precision guards (design: V02_DESIGN.md 4.2 and 4.6).

``merge_ner(text, ner_spans, rule_spans, structured, protected, lang=...)`` takes the output of
:func:`ragbase_shield.engine.ner.run_ner` and returns :class:`MergedSpan` items the masker turns into candidates
(``_Cand(s, e, kind, "ner", 1)``). The rules in order:

1. edges: titles, legal forms, leading function words and punctuation are trimmed;
2. a span that overlaps a structured span (checksum identifiers, emails...) or a protected interval (whitelist,
   court + city, law reference, defined case law) is dropped;
3. a span made only of stop words, legal terms, months, titles or NER stop-list entries is dropped; a statutory
   phrase (spelled legal form, "syndicat des copropriétaires", a role phrase) at the start is cut off;
4. rules win on kind: a span equal to a rule span adds nothing; a span that contains a rule span keeps the rule's
   kind and extends it only when every extra word is a name word; any other overlap with a rule span is dropped;
5. NER-only spans pass the guards: capitalised common word, place, acronym, all-capital line, one-word person
   (score and context cue), one-word organisation, generic organisation words, value shape for identifiers; a
   company of two or more vocabulary words ("Bright Path Foods") passes only with a second signal of rule 8, or
   when the model finds it at ``STRONG_REPEAT_MIN`` or more in two chunks (:func:`_vocab_org_ok`);
6. nested spans collapse to the longest; the result is sorted by position;
7. kind policy (gated layer, 2026-10-20): on the masker path (``kinds=None``) a model find may add only the kinds
   of ``MODEL_KINDS`` (people, organisations, addresses, and the identifier kinds USERNAME, EMPLOYEE_ID,
   ACCOUNT_NUMBER); a model "username" needs a handle shape, an id needs a label cue or a letter-prefixed code
   shape; ID_CODE, EMAIL, PHONE and BIRTHDATE finds of the model and the named assets (vessel, building, school)
   go to :func:`watch_ner` for the review step and are never masked on their own;
8. second signals: every kept span carries ``signals``, the independent confirmations of the find (a context
   cue, the rules finding the same name or its surname or head word, the model finding it in two chunks, an
   e-mail domain of the text, a known entity of the dossier). The masker gives store variants to a model-made
   person or organisation only when a signal is present, and none to a model-made handle or identifier (their
   mentions are masked in place; a dotted handle must never match a two-word name elsewhere): one model mistake
   then stays one mention, never a dossier-wide relabel.

:func:`guard_ner_spans` is the same without rule or structured spans (the ``Masker(ner=...)`` hook path), with
every model kind allowed.
Everything is deterministic, standard library only, and the French lists come from the lexicon package; the
English lists come from ``*_en.txt`` files when they exist (LOCALE-EN) and from a small built-in fallback
otherwise, so the French stop list is never applied to an English text.
"""
from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, NamedTuple, Optional, Sequence

from . import lexicon as lx
from . import names as nm
from . import ner as nr
from . import detectors as _det
from .detectors import IntervalSet
from .normalize import fold, fold_word, tokens

__all__ = ["MergedSpan", "WatchSpan", "merge_ner", "guard_ner_spans", "watch_ner", "is_name_word", "trim_span",
           "lists_for", "ner_stoplist", "vocab", "spelled_forms", "places", "NAME_KINDS", "VALUE_KINDS",
           "MODEL_KINDS", "ALL_MODEL_KINDS", "EN_SET_KINDS", "SIGNALS", "SIGNAL_VOTE", "SIGNAL_SURE", "EN_SIGNALS",
           "lists_for_set"]

NAME_KINDS = ("PERSON", "ORG")
VALUE_KINDS = ("EMAIL", "PHONE", "ADDRESS", "BIRTHDATE", "USERNAME", "EMPLOYEE_ID", "ACCOUNT_NUMBER", "ID_CODE")
# Labels whose value is a name of a thing (letters), not a number: looser value checks.
NAMED_ASSET_LABELS = frozenset({"vessel", "building", "school", "vessel name", "building name"})
#: Kinds a model find may add on its own on the masker path (``merge_ner`` with ``kinds=None``). EMAIL, PHONE
#: and BIRTHDATE belong to the structured detectors; ID_CODE finds of the model (government ids, secrets, named
#: assets) go to the watch list (:func:`watch_ner`), never to a mask without a person's decision.
MODEL_KINDS = frozenset({"PERSON", "ORG", "ADDRESS", "USERNAME", "EMPLOYEE_ID", "ACCOUNT_NUMBER"})
ALL_MODEL_KINDS = frozenset(NAME_KINDS) | frozenset(VALUE_KINDS)
#: 0.4.6 (English Précis): the kinds a find of the English model set may add on its own (``ner_en``). On top of
#: ``MODEL_KINDS``: the identity numbers, phone numbers and e-mail addresses that the rules did not find (the value
#: shape checks of ``_value_ok`` still apply, and a find over a rule or a structured span is still dropped).
EN_SET_KINDS = MODEL_KINDS | frozenset({"ID_CODE", "PHONE", "EMAIL"})
#: The second signals that confirm a model find (``MergedSpan.signals``).
SIGNAL_CUE = "cue"          # a context cue at the mention (title, greeting, role word, "at X", legal form, label)
SIGNAL_RULE = "rule"        # the same value, its surname, its first name or its head word found by the rules here
SIGNAL_REPEAT = "repeat"    # the model found the same value in two different chunks of this text
SIGNAL_DOMAIN = "domain"    # the organisation is a label of an e-mail domain or a URL host of this text
SIGNAL_KNOWN = "known"      # the value is a registered entity of the dossier (rules or user), from ``known_values``
SIGNALS = (SIGNAL_CUE, SIGNAL_RULE, SIGNAL_REPEAT, SIGNAL_DOMAIN, SIGNAL_KNOWN)
#: 0.4.6 (English Précis): two models of the English set found it (``ner_en``, the ``votes`` of merge_ner). Only
#: the English model set gives it, so it is kept apart from ``SIGNALS`` (the signals of every model).
SIGNAL_VOTE = "vote"
#: 0.4.6 (English set): a person of two words or more that one member found at ``sure_min`` or more
SIGNAL_SURE = "sure"
EN_SIGNALS = SIGNALS + (SIGNAL_VOTE, SIGNAL_SURE)


class MergedSpan(NamedTuple):
    start: int
    end: int
    kind: str
    label: str
    score: float
    origin: str   # "ner" (NER alone) or "rule+ner" (a rule span the NER extended)
    signals: tuple = ()   # second signals (``SIGNALS``); empty = a model-only find with no confirmation yet


class WatchSpan(NamedTuple):
    """A model find for the review step (:func:`watch_ner`): never masked on its own."""
    start: int
    end: int
    kind: str
    label: str
    score: float


# ---------------------------------------------------------------------------
# Lexicon files owned by the NER builder (optional: an absent file is an empty list)
# ---------------------------------------------------------------------------


def _read_optional(name: str) -> list[str]:
    try:
        return lx.read_lines(name)
    except (FileNotFoundError, OSError):
        return []


def _fold_phrase(line: str) -> str:
    return " ".join(w for w in (fold_word(t) for t in line.split()) if w)


@lru_cache(maxsize=None)
def ner_stoplist(lang: str = "fr") -> tuple[frozenset[str], tuple[str, ...]]:
    """(single words, multi-word phrases), folded: an NER span may never be made of these alone."""
    words: set[str] = set()
    phrases: set[str] = set()
    for line in _read_optional(f"ner_stoplist_{lang}.txt"):
        f = _fold_phrase(line)
        if not f:
            continue
        (phrases if " " in f else words).add(f)
    return frozenset(words), tuple(sorted(phrases, key=len, reverse=True))


@lru_cache(maxsize=None)
def vocab(lang: str = "fr") -> frozenset[str]:
    """Common vocabulary of the language (folded): a capitalised one of these is not a name by itself.

    ``vocab_<lang>.txt`` may hold several words per line (space separated)."""
    out: set[str] = set()
    for line in _read_optional(f"vocab_{lang}.txt"):
        for word in line.split():
            f = fold_word(word)
            if f:
                out.add(f)
    return frozenset(out)


@lru_cache(maxsize=None)
def spelled_forms(lang: str = "fr") -> tuple[tuple[str, ...], frozenset[str]]:
    """(multi-word legal-form phrases, short forms), folded. Never a name; cut from the start of an organisation."""
    phrases: set[str] = set()
    shorts: set[str] = set()
    for line in _read_optional(f"legal_forms_spelled_{lang}.txt"):
        f = _fold_phrase(line)
        if not f:
            continue
        (phrases if " " in f else shorts).add(f)
    return tuple(sorted(phrases, key=len, reverse=True)), frozenset(shorts)


@lru_cache(maxsize=None)
def places(lang: str = "fr") -> frozenset[str]:
    """Place names (folded) from ``places_<lang>.txt`` when LOCALE-EN ships it; empty otherwise."""
    return frozenset(f for f in (fold_word(x) for x in _read_optional(f"places_{lang}.txt")) if f)


# ---------------------------------------------------------------------------
# Language lists
# ---------------------------------------------------------------------------

# Built-in English fallback until LOCALE-EN ships the ``*_en.txt`` bundle (function words, titles, greetings,
# months and days). Written for RAGbase Shield.
_EN_STOP = frozenset("""
the a an and or but nor so yet of to in on at by for with from as into onto upon about over under between among
through during before after above below up down out off again further then once here there when where why how all
any both each few more most other some such no not only own same than too very can will just should now this that
these those it its is are was were be been being have has had having do does did doing i me my we our you your he
him his she her they them their what which who whom whose if because while until although though unless since
re fwd fw cc bcc subject date sent attachment attached please thanks thank hello hi hey dear regards best cheers
sincerely kind warm yours ok okay fyi asap eod cob q1 q2 q3 q4 am pm vs via per etc
""".split())
_EN_TITLES = frozenset({"mr", "mrs", "ms", "mx", "dr", "prof", "sir", "dame", "rev", "hon", "judge", "justice",
                        "capt", "lt", "sgt", "officer", "mister", "miss", "madam", "professor", "doctor"})
_EN_GREETINGS = frozenset({"hi", "hello", "hey", "dear", "thanks", "thank", "regards", "best", "cheers", "sincerely",
                           "yours", "cc", "attn", "attention", "greetings", "morning", "afternoon", "evening"})
_EN_MONTHS = frozenset({"january", "february", "march", "april", "may", "june", "july", "august", "september",
                        "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
                        "sept", "oct", "nov", "dec", "monday", "tuesday", "wednesday", "thursday", "friday",
                        "saturday", "sunday", "mon", "tue", "wed", "thu", "fri", "sat", "sun"})
_EN_LEGAL_FORMS = frozenset({"inc", "incorporated", "llc", "corp", "corporation", "co", "company", "ltd", "limited",
                             "llp", "lp", "plc", "pllc", "pc", "pty", "gmbh", "ag", "nv", "bv", "sa", "srl", "spa"})
_EN_ORG_GENERIC = frozenset({"group", "holdings", "partners", "technologies", "systems", "solutions", "analytics",
                             "labs", "software", "foods", "industries", "capital", "bank", "insurance", "airlines",
                             "motors", "pharmaceuticals", "logistics", "consulting", "media", "networks", "ventures",
                             "trust", "services", "international", "global", "enterprises", "brands", "studios",
                             "health", "energy", "financial", "team", "department", "division", "office", "unit"})
_FR_GREETINGS = frozenset(nm._GREETINGS) | {"cordialement", "amicalement", "sincerement", "respectueusement",
                                             "attn", "cc", "attention"}
_FR_CONNECT = frozenset({"de", "du", "des", "d", "la", "le", "les", "l", "et", "&", "en", "sur", "sous", "aux", "au"})
_EN_CONNECT = frozenset({"of", "the", "and", "&", "for", "at", "in", "on", "de", "la", "le", "du", "des", "d", "l"})
_PARTICLES = frozenset(nm.PARTICLES) | {"of", "the"}
_DEFINED_RE = re.compile(r"(?i)(?:ci-?\s?apr[èe]s|hereinafter|hereafter|d[ée]nomm[ée]e?s?|d[ée]sign[ée]e?s?|"
                         r"appel[ée]e?s?|referred to as|known as)[\s\u00a0]*[:,]?[\s\u00a0]*"
                         r"(?:l[ea]s?[\s\u00a0]+|l['’][\s\u00a0]*)?[«\"“(\[]?[\s\u00a0]*$|[(\[][\s\u00a0«\"“']*$")


@dataclass(frozen=True)
class Lists:
    lang: str
    stop: frozenset
    legal: frozenset
    common: frozenset
    first_names: frozenset
    all_first_names: frozenset
    months: frozenset
    whitelist_single: frozenset
    vocab: frozenset
    places: frozenset
    acronyms: frozenset
    titles: frozenset
    greetings: frozenset
    org_generic: frozenset
    legal_forms: frozenset
    connect: frozenset
    ner_stop_words: frozenset
    ner_stop_phrases: tuple
    spelled_phrases: tuple
    spelled_short: frozenset
    dict_vocab: bool = False   # 0.4.6: the English model set (``lists_for_set``): the public dictionary counts too

    def excluded(self, w: str) -> bool:
        """A folded word that is never a name word."""
        return (w in self.stop or w in self.legal or w in self.months or w in self.titles
                or w in self.whitelist_single or w in self.legal_forms or w in self.spelled_short)

    def alone_excluded(self, w: str) -> bool:
        """A folded word that is never a name by itself (the NER stop list adds document and role nouns that may
        still sit inside a longer name: "Groupe X", "Service X")."""
        return self.excluded(w) or w in self.ner_stop_words

    def org_vocabulary(self, w: str) -> bool:
        """0.4.6: ``vocabulary`` for the company decisions of the English set: the public English dictionary counts
        too (``dict_vocab``). The person decisions keep ``vocabulary`` (many given names are dictionary words)."""
        return self.vocabulary(w) or (self.dict_vocab and _en_dict_cached(w))

    def vocabulary(self, w: str) -> bool:
        """A folded word that is an ordinary word of the language."""
        return w in self.vocab or w in self.common


@lru_cache(maxsize=65536)
def _en_dict_cached(w: str) -> bool:
    from . import en_cross_guard  # local: en_cross_guard imports locale

    return en_cross_guard.dictionary_word(w)


def _folded_set(name: str) -> frozenset[str]:
    return frozenset(f for f in (fold_word(x) for x in _read_optional(name)) if f)


@lru_cache(maxsize=None)
def lists_for(lang: str = "fr") -> Lists:
    """The word lists of one language. ``lexicon.bundle(lang)`` is used when LOCALE-EN ships it."""
    b = None
    if lang != "fr":
        try:  # LOCALE-EN: engine/locale.py bundle(lang); an absent or incomplete module must not break the merge
            from . import locale as _locale

            b = _locale.bundle(lang)
        except Exception:  # noqa: BLE001
            b = None

    def field(name: str, default):
        v = getattr(b, name, None) if b is not None else None
        return frozenset(v) if v else default

    if lang == "fr":
        stop, legal, common, fn, afn, months, wl = nm._lists()
        return Lists(
            lang="fr", stop=stop, legal=legal, common=common, first_names=fn, all_first_names=afn, months=months,
            whitelist_single=wl, vocab=vocab("fr"), places=field("places", places("fr")),
            acronyms=lx.acronym_stoplist() | lx.instrument_terms(), titles=frozenset(nm.TITLE_WORDS),
            greetings=_FR_GREETINGS, org_generic=frozenset(nm.ORG_GENERIC) | frozenset(nm.ORG_TRIGGERS),
            legal_forms=frozenset(nm.LEGAL_FORMS), connect=_FR_CONNECT,
            ner_stop_words=ner_stoplist("fr")[0], ner_stop_phrases=ner_stoplist("fr")[1],
            spelled_phrases=spelled_forms("fr")[0], spelled_short=spelled_forms("fr")[1],
        )
    wl_single = frozenset(p for p in field("whitelist_phrases", _folded_set(f"whitelist_{lang}.txt")) if " " not in p)
    legal = field("legal_terms", _folded_set(f"legal_terms_{lang}.txt")) | field("roles", frozenset())
    org_generic = (field("org_generic", _folded_set(f"org_words_{lang}.txt") | _EN_ORG_GENERIC)
                   | field("org_suffixes", frozenset()) | field("org_triggers", frozenset()))
    spelled = spelled_forms(lang)[0]
    b_spelled = getattr(b, "legal_forms_spelled", None) if b is not None else None
    if b_spelled:
        spelled = tuple(sorted(set(spelled) | {" ".join(t) for t in b_spelled if t}, key=len, reverse=True))
    return Lists(
        lang=lang,
        stop=field("stopwords", _folded_set(f"stopwords_{lang}.txt") | _EN_STOP),
        legal=legal,
        common=field("common_words", _folded_set(f"common_words_{lang}.txt")),
        first_names=field("first_names", _folded_set(f"first_names_{lang}.txt")),
        all_first_names=field("all_first_names", _folded_set(f"first_names_{lang}.txt")),
        months=field("months_days", _EN_MONTHS),
        whitelist_single=wl_single, vocab=field("vocab", frozenset()) | vocab(lang),
        places=field("places", frozenset()) | places(lang),
        acronyms=field("acronyms", _folded_set(f"acronyms_{lang}.txt")),
        titles=field("titles", _EN_TITLES) | _EN_TITLES, greetings=field("greetings", _EN_GREETINGS) | _EN_GREETINGS,
        org_generic=org_generic,
        legal_forms=frozenset(k.rstrip(".") for k in field("legal_forms", _EN_LEGAL_FORMS)) | frozenset(nm.LEGAL_FORMS),
        connect=_EN_CONNECT,
        ner_stop_words=ner_stoplist(lang)[0], ner_stop_phrases=ner_stoplist(lang)[1],
        spelled_phrases=spelled, spelled_short=spelled_forms(lang)[1],
    )


@lru_cache(maxsize=None)
def lists_for_set(lang: str = "en") -> Lists:
    """0.4.6: the word lists for the finds of the English model set (``merge_ner(en_set=True)``): the lists of
    the language, and for English the public dictionary as vocabulary (``Lists.dict_vocab``)."""
    from dataclasses import replace

    base = lists_for(lang)
    return replace(base, dict_vocab=True) if lang == "en" else base


# ---------------------------------------------------------------------------
# Words and shapes
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W\d_](?:[^\W_]|['’\-](?=[^\W\d_]))*")
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_TITLE_LEAD_RE = re.compile(
    r"^(?:(?:M|MM|Mme|Mmes|Mlle|Mlles|Me|Mes|Dr|Pr|Mr|Mrs|Ms|Mx|Prof|Sir|Dame|Rev|Hon|Capt|Lt|Sgt)\.?"
    r"|(?i:monsieur|madame|mademoiselle|messieurs|mesdames|ma[îi]tre|docteur|professeur|professor|doctor|mister|"
    r"judge|justice|officer))(?=[\s ])[\s ]+")
_POSSESSIVE_RE = re.compile(r"['’][sS]$")
_INNER_POSSESSIVE_RE = re.compile(r"['’][sS](?=[\s\u00a0]+[a-z])")
_ACRONYM_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ](?:[A-ZÀ-ÖØ-Þ]|\.(?=[A-ZÀ-ÖØ-Þ])|&(?=[A-ZÀ-ÖØ-Þ])){1,5}\.?$")
# a registry or institution acronym written with dots at the start of a span ("R.C.S. Lyon", "S.I.R.E.N. 123")
_DOTTED_LEAD_RE = re.compile(r"^((?:[A-ZÀ-ÖØ-Þ]\.){2,6})[\s\u00a0]*")
_EDGE_PUNCT = " \t  \r\n\"'«»“”‘’()[]{}<>,;:.!?*_-–—/\\|•"
_YEAR_RE = re.compile(r"^(?:1[89]|20)\d\d$")
_DATE_RE = re.compile(r"^\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}$|^\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}$")
_AMOUNT_AFTER_RE = re.compile(r"^[\s  ]*(?:€|\$|£|%|eur\b|euros?\b|usd\b|k€|m€)", re.IGNORECASE)
_STREET_WORDS = frozenset({"rue", "avenue", "av", "boulevard", "bd", "chemin", "allee", "impasse", "place", "route",
                           "quai", "cours", "square", "passage", "lotissement", "residence", "voie", "street", "st",
                           "ave", "road", "rd", "drive", "dr", "lane", "ln", "way", "court", "ct", "boulevard",
                           "blvd", "terrace", "circle", "highway", "hwy", "parkway", "box"})
_CUE_WORDS_PERSON = frozenset({"avec", "pour", "chez", "with", "to", "from", "at", "by", "for", "via", "contact",
                               "signe", "signed", "attn", "re", "ref", "c/o", "cc",
                               "dossier", "affaire", "succession", "consorts", "epoux", "epouse", "veuve", "heritiers",
                               "contre", "matter", "estate", "case", "v", "vs", "versus"})
_VERSUS_BEFORE_RE = re.compile(r"(?i)(?:^|\s)(?:c/|c\.|vs\.?|v\.)[\s\u00a0]*$")
_VERSUS_AFTER_RE = re.compile(r"^[\s\u00a0]*(?:c/|c\.|vs\.?|v\.)[\s\u00a0]+[^\W\d_]")
# a quoted nickname after a naming verb: « Lulu », "Tibou"
_NICK_CUE_RE = re.compile(r"(?i)(?:surnomm[ée]e?s?|surnomment|dits?|dites?|alias|appel[ée]e?s?|connue?s? sous le nom de|"
                          r"known as|a\.?k\.?a\.?|nicknamed|called|goes by)[^\n«\"“'‘]{0,20}[«\"“'‘][\s\u00a0]*$")
_CLOSING_QUOTE_RE = re.compile(r"^[\s\u00a0]*[»\"”'’]")
_CUE_WORDS_ORG = frozenset({"chez", "at", "with", "from", "for", "by", "joined", "client", "vendor", "partner",
                            "supplier", "customer", "fournisseur", "prestataire", "partenaire", "societe", "ste",
                            "groupe", "cabinet", "entreprise", "company", "firm", "the", "via", "acquired", "sold"})
# A role noun right before a capitalised word is a context cue for a person ("gérant Dupont", "manager Jane").
_FR_ROLE_CUES = frozenset(nm._ROLE_WORDS) | frozenset({
    "liquidateur", "liquidatrice", "mandataire", "administrateur", "administratrice", "president", "presidente",
    "directeur", "directrice", "gerant", "gerante", "avocat", "avocate", "notaire", "huissier", "expert", "experte",
    "juge", "conseiller", "conseillere", "greffier", "greffiere", "procureur", "substitut", "rapporteur", "temoin",
    "docteur", "professeur", "medecin", "infirmier", "infirmiere", "collaborateur", "collaboratrice", "salarie",
    "salariee", "employe", "employee", "stagiaire", "apprenti", "apprentie", "consultant", "consultante", "client",
    "cliente", "patient", "patiente", "proprietaire", "locataire", "bailleur", "vendeur", "vendeuse", "acquereur",
    "cedant", "cessionnaire", "signataire", "representant", "representante", "delegue", "deleguee", "secretaire",
    "tresorier", "tresoriere", "associe", "associee", "actionnaire", "fondateur", "fondatrice", "dirigeant",
    "dirigeante", "responsable", "chef", "manager", "collegue", "confrere", "consoeur", "ami", "amie", "voisin",
    "voisine", "monsieur", "madame", "mademoiselle",
})
_EN_ROLE_CUES = frozenset({
    "manager", "colleague", "employee", "ceo", "cfo", "cto", "coo", "director", "lawyer", "attorney", "counsel",
    "judge", "doctor", "nurse", "agent", "officer", "partner", "associate", "client", "customer", "user", "witness",
    "plaintiff", "defendant", "claimant", "respondent", "tenant", "landlord", "buyer", "seller", "owner", "founder",
    "president", "chairman", "secretary", "treasurer", "engineer", "developer", "designer", "analyst", "intern",
    "assistant", "coordinator", "consultant", "contractor", "supervisor", "lead", "head", "friend", "neighbour",
    "neighbor", "colleagues", "teammate", "recruiter", "candidate", "applicant", "patient", "driver", "guest",
    "mr", "mrs", "ms", "mx", "dr", "prof",
})
_SIGNOFF_RE = re.compile(r"(?i)^[\s ]*(?:cordialement|bien cordialement|bien à vous|bien a vous|amicalement|"
                         r"sincères salutations|salutations|merci|thanks|thank you|regards|best regards|kind regards|"
                         r"best|cheers|sincerely|yours|many thanks|signé|signe|signed)[\s ,.:!-]*$")


def _words_of(s: str) -> list[str]:
    return _WORD_RE.findall(s)


def _folded_words(s: str) -> list[str]:
    return [f for f in (fold_word(w) for w in _words_of(s)) if f]


def _is_acronym(s: str) -> bool:
    if not _ACRONYM_RE.match(s):
        return False
    letters = sum(c.isalpha() for c in s)
    return 2 <= letters <= 5


def _line_bounds(text: str, s: int, e: int) -> tuple[int, int]:
    ls = text.rfind("\n", 0, s) + 1
    le = text.find("\n", e)
    return ls, (len(text) if le == -1 else le)


def _all_caps_line(line: str) -> bool:
    return any(c.isalpha() for c in line) and not any(c.islower() for c in line)


def is_name_word(word: str, lang: str = "fr", kind: str = "PERSON", *, lists: Optional[Lists] = None) -> bool:
    """A surface word that may extend a rule span of ``kind``: capitalised (or a particle), not a function, legal
    or month word, not an ordinary word of the language unless it is a first name (people) or a generic company
    word (organisations)."""
    L = lists or lists_for(lang)
    if not word:
        return False
    f = fold_word(word)
    if not f:
        return False
    if word[0].islower():
        return f in nm.PARTICLES if kind == "PERSON" else (f in _PARTICLES or f in L.connect)
    if not word[0].isalpha() or L.excluded(f):
        return False
    if sum(c.isalpha() for c in word) < 2:
        return False
    if L.vocabulary(f):
        if kind == "PERSON":
            return f in L.first_names
        return f in L.org_generic
    return f not in L.places


# ---------------------------------------------------------------------------
# Trim
# ---------------------------------------------------------------------------


def _legal_form_here(word: str, L: Lists) -> bool:
    f = fold_word(word).replace(".", "")
    if f not in L.legal_forms and f not in L.spelled_short:
        return False
    base = word.rstrip(".")
    if L.lang != "fr" and base.islower() and f in L.stop:
        return False  # 0.4.6: "as", "se" in lower case are English words, not the forms AS, SE
    letters = [c for c in base if c.isalpha()]
    return bool(letters) and (all(c.isupper() for c in letters) or base in nm._LEGAL_MIXED
                              or base.replace(".", "") in nm._LEGAL_MIXED or L.lang != "fr")


def trim_span(text: str, s: int, e: int, kind: str, lang: str = "fr", *, lists: Optional[Lists] = None) -> tuple[int, int]:
    """Edges of a span without titles, leading function words, statutory phrases (people and organisations),
    trailing legal forms and punctuation."""
    L = lists or lists_for(lang)
    changed = True
    while changed and s < e:
        changed = False
        while s < e and text[s] in _EDGE_PUNCT:
            s += 1
            changed = True
        while e > s and text[e - 1] in _EDGE_PUNCT:
            e -= 1
            changed = True
        if kind in NAME_KINDS:
            s, e, cut = _cut_statutory_prefix(text, s, e, L)
            if cut:
                changed = True
                continue
        seg = text[s:e]
        m = _TITLE_LEAD_RE.match(seg)
        if m and m.end() < len(seg):
            s += m.end()
            changed = True
            continue
        # a leading function word, company trigger or role noun: "la société X", "the X", "Groupe X",
        # "Distributeur X", "Gérant X" (the rules keep these words in clear too)
        m = _TOKEN_RE.match(seg)
        if m and m.end() < len(seg):
            tok = m.group()
            f = fold_word(tok)
            nxt = _TOKEN_RE.search(seg, m.end())
            next_cap = bool(nxt and nxt.group()[0].isupper())
            if tok[0].islower() and (f in L.stop or (kind == "ORG" and (f in nm.ORG_TRIGGERS or f in L.connect))
                                     or f in L.titles or f in L.greetings):
                s += m.end()
                changed = True
                continue
            if next_cap and ((kind == "ORG" and f in nm.ORG_TRIGGERS)
                             or ((f in L.ner_stop_words or f in L.legal) and f not in L.first_names)):
                s += m.end()
                changed = True
                continue
        # trailing legal form, connector or possessive
        toks = list(_TOKEN_RE.finditer(seg))
        if toks:
            last = toks[-1]
            tok = last.group()
            f = fold_word(tok)
            if last.end() == len(seg) and len(toks) > 1 and (_legal_form_here(tok, L)
                                                              or (f in L.connect and tok[0].islower())):
                e = s + toks[-2].end()
                changed = True
                continue
        pm = _POSSESSIVE_RE.search(seg)
        if pm and pm.start() > 0:
            e = s + pm.start()
            changed = True
            continue
        if kind in NAME_KINDS:
            im = _INNER_POSSESSIVE_RE.search(seg)
            if im and im.start() > 0:
                e = s + im.start()  # "Acme's snacks": the name ends at the possessive
                changed = True
    return s, e


def _cut_statutory_prefix(text: str, s: int, e: int, L: Lists) -> tuple[int, int, bool]:
    """Cut a statutory phrase ("société par actions simplifiée", "syndicat des copropriétaires", "liquidateur
    judiciaire") from the start of a span. Returns the new edges and whether something was cut."""
    seg = text[s:e]
    folded = fold(seg)
    ftoks = tokens(folded.text)
    if not ftoks:
        return s, e, False
    words = [t[0] for t in ftoks]
    cut = False
    for phrases in (L.spelled_phrases, L.ner_stop_phrases):
        for phrase in phrases:
            pw = phrase.split()
            if len(pw) <= len(words) and words[:len(pw)] == pw:
                # the phrase covers the whole span, or sits before its name part
                end_f = ftoks[len(pw) - 1][2]
                _o_s, o_e = folded.span(ftoks[0][1], end_f)
                s = s + o_e
                cut = True
                break
        if cut:
            break
    if cut:
        while s < e and (text[s] in _EDGE_PUNCT):
            s += 1
        if s < e and text[s].islower():
            return s, s, True  # the phrase was the whole name ("syndicat des copropriétaires de l'immeuble")
    return s, e, cut


# ---------------------------------------------------------------------------
# Context cues
# ---------------------------------------------------------------------------


_TITLE_DOT_BEFORE_RE = re.compile(
    r"(?:^|[\s\u00a0(«\"“'])(?:M|MM|Mme|Mmes|Mlle|Mlles|Me|Mes|Dr|Pr|Mr|Mrs|Ms|Mx|Prof|Sir|Dame|Rev|Hon|Capt|Lt|Sgt)"
    r"\.?[\s\u00a0]*$")
_SENTENCE_CUT_RE = re.compile(r"[.!?…][\"'»)\]]*[\s\u00a0]+|\n")


# 0.4.6 (English set): the label of a name field right before a value ("First Name: X", "Surname: X", "Name = X")
_EN_NAME_FIELD_RE = re.compile(
    r"(?i)(?:^|[\s(|,;])(?:(?:first|last|given|family|middle|full|maiden|legal|preferred|nick|user's|client's)"
    r"[ _\-]?name|surname|forename)[ \t\u00a0]*[:=][ \t\u00a0]*$")
# Round 3 fix (N17): the bare word "name" is the label of a person field only at the start of its field (the start
# of a line, of a cell or of a list item) or after a word for a person ("Client name:", "Applicant's Name:"). After
# another word it names a thing ("Document Name:", "File name:").
_EN_BARE_NAME_FIELD_RE = re.compile(r"(?i)(?:([^\W\d_]+)(?:['\u2019]s)?[ \t\u00a0_\-]+)?(?<![^\W_])name[ \t\u00a0]*[:=]"
                                    r"[ \t\u00a0]*$")
_EN_FIELD_START_CHARS = "\n\r|;,(>*\u2022\u00b7-"
_EN_PERSON_FIELD_WORDS = frozenset({
    "contact", "holder", "member", "person", "individual", "signatory", "beneficiary", "insured", "spouse", "parent",
    "guardian", "student", "author", "recipient", "sender", "cardholder", "payee", "payer", "passenger", "traveller",
    "traveler", "occupant", "resident", "my", "your", "his", "her", "their",
    # round 3 repair (N17): the words of a family tie and of a party to a legal matter ("Mother's Name:", "Debtor
    # Name:")
    "mother", "father", "son", "daughter", "child", "wife", "husband", "brother", "sister", "sibling", "kin",
    "relative", "partner", "grandmother", "grandfather", "aunt", "uncle", "victim", "deceased", "debtor", "creditor",
    "borrower", "lender", "guarantor", "heir", "executor", "trustee", "physician", "representative", "testator",
    "settlor", "grantor", "donor", "attorney", "employer", "employee", "nominee", "dependant", "dependent",
    "complainant", "appellant", "petitioner", "accused", "suspect", "offender", "prisoner", "detainee"})


def _en_name_field_before(text: str, s: int) -> bool:
    """English text: the label of a person's name field ends right before ``s`` (see the two patterns above)."""
    lo = max(0, s - 40)
    before = text[lo:s]
    if _EN_NAME_FIELD_RE.search(before):
        return True
    m = _EN_BARE_NAME_FIELD_RE.search(before)
    if m is None:
        return False
    if m.group(1):
        f = fold_word(m.group(1))
        return f != "user" and (f in _EN_PERSON_FIELD_WORDS or f in _EN_ROLE_CUES)
    j = lo + m.start()
    while j > 0 and text[j - 1] in " \t\u00a0":
        j -= 1
    return j == 0 or text[j - 1] in _EN_FIELD_START_CHARS


def _cue_before(text: str, s: int, kind: str, L: Lists) -> bool:
    before = text[max(0, s - 40):s]
    if kind == "PERSON" and _TITLE_DOT_BEFORE_RE.search(before):
        return True
    if kind == "PERSON" and L.lang == "en" and _en_name_field_before(text, s):
        return True
    # a cue lives in the same sentence and on the same line as the name
    last_cut = 0
    for m in _SENTENCE_CUT_RE.finditer(before):
        last_cut = m.end()
    before = before[last_cut:]
    if kind == "PERSON" and _NICK_CUE_RE.search(text[max(0, s - 60):s]):
        tok = _TOKEN_RE.match(text, s)
        if tok and _CLOSING_QUOTE_RE.match(text[tok.end():tok.end() + 4]):
            return True
    if _VERSUS_BEFORE_RE.search(before):
        return True
    tail = before.rstrip(" \t  :,;-–—(\"«“'")
    if before.endswith(("@", "<@")) or tail.endswith("@"):
        return True
    found = re.findall(r"[^\W\d_][\w'’\-/.]*", tail)
    if not found:
        return False
    last = [fold_word(x.rstrip(".")) for x in found[-2:]]
    w = last[-1]
    if not w:
        return False
    if kind == "PERSON":
        roles = _FR_ROLE_CUES if L.lang == "fr" else _EN_ROLE_CUES
        if w in L.titles or w in L.greetings or w in _CUE_WORDS_PERSON or w in nm._PLURAL_TITLES or w in roles:
            return True
        # "liquidateur judiciaire X", "avocat associé X": a role word followed by a legal or ordinary adjective
        return len(last) == 2 and last[0] in roles and (w in L.legal or L.vocabulary(w))
    return w in _CUE_WORDS_ORG or w in L.titles


def _cue_after(text: str, e: int, kind: str, L: Lists) -> bool:
    after = text[e:e + 24]
    if _POSSESSIVE_RE.match(after[:2]) or after.startswith(("'s", "’s")):
        return True
    if _VERSUS_AFTER_RE.match(after):
        return True  # "X c/ Y": the parties of a case
    m = re.match(r"[\s ]*,[\s ]*([^\W\d_][\w'’\-]*)", after)
    if m:
        w = fold_word(m.group(1))
        if kind == "PERSON" and (w in L.legal or w in nm._ROLE_WORDS):
            return True  # "Jane, manager" / "Dupont, gérant"
    if kind == "ORG":
        m = _TOKEN_RE.match(after.lstrip("  "))
        if m and _legal_form_here(m.group(), L):
            return True
    return False


def _signature_line(text: str, s: int, e: int) -> bool:
    """The span is alone on its line and the previous non-empty line is a sign-off ("Cordialement,")."""
    ls, le = _line_bounds(text, s, e)
    line = text[ls:le].strip(" \t ,.-–—")
    if line != text[s:e].strip():
        return False
    prev_end = ls - 1
    while prev_end > 0 and text[prev_end - 1] in "\r\n \t":
        prev_end -= 1
    if prev_end <= 0:
        return False
    prev_start = text.rfind("\n", 0, prev_end) + 1
    return bool(_SIGNOFF_RE.match(text[prev_start:prev_end]))


def _defined_term_before(text: str, s: int) -> bool:
    return bool(_DEFINED_RE.search(text[max(0, s - 60):s]))


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def _org_initials_at(text: str, s: int, e: int, L: Lists) -> set[str]:
    """Initials of the organisation at ``text[s:e]``, also with the capitalised trigger word right before it
    ("Société Verrière de X-Y" trimmed to "Verrière de X-Y" still gives SVXY)."""
    out = _org_initials(text[s:e], L)
    before = text[max(0, s - 30):s]
    m = re.search(r"([^\W\d_][\w'’\-]*)[\s\u00a0]+$", before)
    if m and m.group(1)[0].isupper():
        f = fold_word(m.group(1))
        if f in nm.ORG_TRIGGERS or f in nm.ORG_TRADES or f in L.org_generic:
            out |= _org_initials(m.group(1) + " " + text[s:e], L)
    return out


def _org_initials(name: str, L: Lists) -> set[str]:
    """Initials of a multi-word organisation name, with and without a leading trigger word ("Société ...")."""
    parts: list[str] = []
    for w in _words_of(name):
        f = fold_word(w)
        if f in L.connect or f in L.stop:
            continue
        for piece in re.split(r"[-'’]", w):
            if piece and piece[0].isalpha():
                parts.append(piece[0].upper())
    out: set[str] = set()
    if len(parts) >= 2:
        out.add("".join(parts))
        first = fold_word(_words_of(name)[0]) if _words_of(name) else ""
        if first in nm.ORG_TRIGGERS and len(parts) >= 3:
            out.add("".join(parts[1:]))
    return out


def _person_initials(name: str, L: Lists) -> set[str]:
    """Initials of a person ("Paul-Henri Garnaud", "P.-H. G." -> PHG, PG): all parts, and first + last."""
    parts: list[str] = []
    for w in _words_of(name):
        f = fold_word(w)
        if len(w) > 1 and (f in nm.PARTICLES or f in L.titles):
            continue  # a single capital letter is an initial, never a particle
        for piece in re.split(r"[-'’]", w):
            if piece and piece[0].isalpha():
                parts.append(piece[0].upper())
    out: set[str] = set()
    if 2 <= len(parts) <= 4:
        out.add("".join(parts))
        if len(parts) > 2:
            out.add(parts[0] + parts[-1])
    return out


def _first_tokens(name: str, L: Lists) -> set[str]:
    """Folded first-name parts of a multi-word person ("Marie-Hermeline Le Kervran" -> marie, hermeline)."""
    words = _words_of(name)
    if len(words) < 2:
        return set()
    out: set[str] = set()
    for w in words[:-1]:
        f = fold_word(w)
        if len(w) > 1 and (f in L.titles or f in nm.PARTICLES):
            continue
        for piece in f.split("-"):
            if len(piece) >= 3:
                out.add(piece)
        if f in L.all_first_names:
            break
    return out


# 0.4.6 (English set): the model labels of a postcode alone, and its shape: a UK or Canadian postcode, or 3 to 10
# digits with at most one space or hyphen (US ZIP+4, numeric postcodes of other countries)
_POSTCODE_LABELS = ("location zip", "postal code")
# a UK postcode or its outward part ("ZZ22", "Z61"), a Canadian postcode or its first part ("Z0Z"), 3 to 6 digits
# with an optional extension (US ZIP+4); the label of the model is the evidence that a short code is a postcode
_POSTCODE_RE = re.compile(r"^(?:[A-Z]{1,2}\d[A-Z\d]?(?:[ \u00a0\u202f]?\d[A-Z]{2})?|[A-Z]\d[A-Z](?:[ \u00a0\u202f]?\d[A-Z]\d)?|"
                          r"\d{3,6}(?:[ \-]\d{3,4})?)$")
_POSTCODE_WORD_RE = re.compile(r"(?i)(?:zip(?:[ \-]?code)?|post(?:al)?[ \-]?code|postcode|pin(?:[ \-]?code)?)"
                               r"[ \t\u00a0:#.\-]*")
# Round 3 fix (N10): the shapes that are a postcode on the label of the model alone: a whole UK postcode (outward and
# inward part), a whole Canadian postcode, a US ZIP+4 code. A short code ("ZZ9", "Z9Z") or a plain number of 3 to 6
# digits has the shape of many other things (a road, a form, a paragraph, a count): it is a postcode only with a
# postcode word before it in its sentence, after a US state code, as a part of an address that the model found, or
# right next to another address find (``_postcode_evidence``, ``_address_neighbour``).
_FULL_POSTCODE_RE = re.compile(r"[A-Z]{1,2}\d[A-Z\d]?[ \u00a0\u202f]?\d[A-Z]{2}|[A-Z]\d[A-Z][ \u00a0\u202f]?\d[A-Z]\d|"
                               r"\d{5}-\d{4}")
_EN_POSTAL_LABEL = r"(?:zip(?:[ \-\u2010\u2011]?codes?|s)?|post(?:al)?[ \-\u2010\u2011]?codes?)"
_EN_POSTAL_PREFIX_RE = re.compile(r"(?i)" + _EN_POSTAL_LABEL + r"(?![\w])[ \t\u00a0:#.\-]*")
_POSTCODE_WORD_BEFORE_RE = re.compile(r"(?i)(?<![^\W_])(?:" + _EN_POSTAL_LABEL + r"|pin[ \-]?codes?)"
                                      r"(?![^\W_])(?:(?![.!?;][ \t\u00a0])[^\n]){0,40}$")
# the nouns of a locality: a short code or a number that the model labels a postcode stands for a place next to one
# ("the ZZ12 area", "the district's 999001", "neighbourhoods such as Z9Z")
_LOCALITY = r"(?:areas?|districts?|regions?|localit(?:y|ies)|neighbou?rhoods?|suburbs?|towns?|cit(?:y|ies)|" \
            r"villages?|count(?:y|ies)|boroughs?|parish(?:es)?)"
_LOCALITY_BEFORE_RE = re.compile(r"(?i)(?<![^\W_])" + _LOCALITY + r"(?:['\u2019]s)?(?![^\W_])"
                                 r"(?:(?![.!?;][ \t\u00a0])[^\n\d]){0,24}$")
_LOCALITY_AFTER_RE = re.compile(r"(?i)[ \t\u00a0\-]" + _LOCALITY + r"(?![^\W_])")
_US_STATE_CODES = frozenset("""
AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA
RI SC SD TN TX UT VT VA WA WV WI WY PR
""".split())
_STATE_BEFORE_RE = re.compile(r"(?<![^\W_])([A-Z]{2})[ \t\u00a0]{1,2}$")


def _postcode_evidence(text: str, s: int, e: int) -> bool:
    """Round 3 fix (N10): a postcode word stands before ``s`` in its sentence (at most 40 characters before it:
    "Postal code: Z0Z", "postcode areas such as ZZ12"), a locality noun stands before it (at most 24 characters) or
    right after it, or a US state code stands right before it."""
    before = text[max(0, s - 56):s].rsplit("\n", 1)[-1]
    if _POSTCODE_WORD_BEFORE_RE.search(before) or _LOCALITY_BEFORE_RE.search(before) \
            or _LOCALITY_AFTER_RE.match(text, e):
        return True
    m = _STATE_BEFORE_RE.search(before)
    return bool(m and m.group(1) in _US_STATE_CODES)


_SENTENCE_END_CHARS_RE = re.compile(r"[.!?;\n]")


class _AddressIndex:
    """Round 3 fixes (N10, N11): the address finds of a text, to ask whether another one stands right next to
    ``[s, e)`` in its sentence: it ends at most 16 characters before it ("<address> at number 12", "<address>,
    ZZ12") or starts at most 4 after it.

    Round 3 repair (N10): the finds are sorted once and each question reads only the finds at that place (bisect),
    so a text with thousands of addresses costs no quadratic time."""

    def __init__(self, text: str, spans: Iterable[tuple[int, int]]):
        self._text = text
        uniq = set(spans)
        self._by_start = sorted(uniq)
        self._starts = [a for a, _b in self._by_start]
        self._by_end = sorted(uniq, key=lambda x: (x[1], x[0]))
        self._ends = [b for _a, b in self._by_end]

    def near(self, s: int, e: int) -> bool:
        text = self._text
        i = bisect.bisect_left(self._ends, s - 16)
        while i < len(self._ends) and self._ends[i] <= s:
            a, b = self._by_end[i]
            if not (a < e and b > s) and not _SENTENCE_END_CHARS_RE.search(text, b, s):
                return True
            i += 1
        j = bisect.bisect_left(self._starts, e)
        while j < len(self._starts) and self._starts[j] <= e + 4:
            a, b = self._by_start[j]
            if not (a < e and b > s) and not _SENTENCE_END_CHARS_RE.search(text, e, a):
                return True
            j += 1
        return False


def _address_neighbour(text: str, s: int, e: int, addresses) -> bool:
    """See ``_AddressIndex`` (kept for callers that hold a plain list of address finds)."""
    return _AddressIndex(text, addresses).near(s, e)


# 0.4.6 (English set): the parts of an address that a model address find often leaves out, read on the line of the
# find: a house or building number before it ("24399 | 104 Highway"), a number after the street word ("Quarvel Road |
# 8999"), a town after a comma ("..., Dunbrook"), a postcode after it (", Z9Z 9Z9", " 99999-0001", " (ZZ22)").
_STREETISH = r"(?:Road|Rd|Street|St|Lane|Ln|Avenue|Ave|Highway|Hwy|Way|Drive|Dr|Close|Court|Ct|Place|Pl|Terrace|" \
             r"Crescent|Gardens|Grove|Row|Square|Boulevard|Blvd|Parkway|Marg|Line|East|West|North|South)"
# Round 3 fix (N25): the number starts at a real edge of the text (a space, a comma, a bracket, "#", or the start of
# the text), never inside a longer number that the search window cut
_ADDR_NUM_BEFORE_RE = re.compile(r"(?:(?<=[\s,(#])|(?<![\s\S]))(\d{1,6}[A-Za-z]?)[ \t\u00a0]{1,2}$")
_ADDR_NUM_AFTER_RE = re.compile(r"^[ \t\u00a0]{1,2}#?[ \t\u00a0]?\d{1,6}[A-Za-z]?(?![\w/.\-]|,\d)")
_POSTCODE_AFTER_RE = re.compile(
    r"^,?[ \t\u00a0\u202f]{1,2}\(?(?:[A-Z]{1,2}\d[A-Z\d]?(?:[ \u00a0\u202f]?\d[A-Z]{2})?|[A-Z]\d[A-Z](?:[ \u00a0\u202f]?\d[A-Z]\d)?"
    r"|\d{5}(?:-\d{4})?|\d{6})\)?(?![\w\-/])")
_TOWN_AFTER_RE = re.compile(r"^,[ \t\u00a0]{1,2}((?:[A-Z][\w'’\-]+)(?:[ \u00a0](?:[A-Z][\w'’\-]+|de|du|la|le|upon|on|in))"
                            r"{0,3})(?=[ \t\u00a0]*(?:[,.;:)\n]|$|\(|[ \u00a0\u202f]+(?:[A-Z]{1,2}\d|[A-Z]\d[A-Z]|\d{5,6})))")


def _grow_address(text: str, s: int, e: int) -> tuple[int, int]:
    """0.4.6: an address find of the English set grows over the parts that touch it on its line (see above). A part
    that is a stop word, a month or a year is never taken."""
    ls = text.rfind("\n", 0, s) + 1
    m = _ADDR_NUM_BEFORE_RE.search(text, max(ls, s - 12), s)
    if m and not _YEAR_RE.match(m.group(1)) and text[s:s + 1].isalpha():
        s = m.start(1)
    for _ in range(4):
        rest = text[e:e + 60].split("\n", 1)[0]
        m = None
        if re.search(_STREETISH + r"\.?$", text[s:e]):
            m = _ADDR_NUM_AFTER_RE.match(rest)
        if m is None:
            m = _POSTCODE_AFTER_RE.match(rest)
            if m is not None and _YEAR_RE.match(m.group().strip(",( )\t\u00a0")):
                m = None
        if m is None and not _ENDS_WITH_POSTCODE_RE.search(text[s:e]):
            # a town comes before the postcode: after "CA 99999" or "ZZ9 9ZZ" the next capitalised words are no
            # town ("..., CA 99999, Parcel No")
            t = _TOWN_AFTER_RE.match(rest)
            if t is not None and t.group(1).split()[0].lower() not in _TOWN_STOP:
                m = t
        if m is None:
            break
        e += m.end()
    return s, e


_DIGIT_GROUP_RE = re.compile(r"(?<!\w)\d{1,6}(?!\w)")
# 0.4.6: initials before a name ("M. ", "É. ", "J.-P. ", "M. A. ")
_INITIALS_BEFORE_RE = re.compile(r"(?:[A-ZÀ-ÖØ-Þ]\.(?:-[A-ZÀ-ÖØ-Þ]\.)?[ \u00a0]?){1,3}")
_BUILDING_END_RE = re.compile(r"(?i)(?:house|building|centre|center|tower|court|plaza|park|hall|lodge|mill|works|"
                              r"chambers|place|quay|wharf|business[ ]centre)$")


#: 0.4.6 (English set): the score of a model address that two members agree on, from which it is sure
#: (``_street_misreads(sure=True)``)
SURE_ADDRESS_MIN = 0.80
#: 0.4.6 (English set): the score from which a model address of one member alone is sure
SURE_ADDRESS_SOLO_MIN = 0.97


def _street_misreads(text: str, s: int, e: int, hits, *, sure: bool = False, L: Optional[Lists] = None) -> bool:
    """0.4.6: True when every rule span inside a model address ``[s, e)`` is a name span read on a street name: it
    lies inside the address, a house number follows it ("Quarvelkatu 4"), and the address holds a second number
    group (a postcode): "Quarvelkatu 4 , 99500 Dunbrook". ``sure`` (English set: two models agree on the
    address): one number group is enough, and the other street and town readings of ``_sure_street_misread``
    count too."""
    if not hits or "\n" in text[s:e]:
        return False
    two = len(_DIGIT_GROUP_RE.findall(text[s:e])) >= 2
    if not two and not sure:
        return False
    for hs, he, hk in hits:
        if hk not in NAME_KINDS or hs < s or he > e:
            return False
        if two and re.match(r"[ \t\u00a0]{1,2}\d{1,5}[A-Za-z]?(?![\w])", text[he:e]):
            continue  # a street name before its house number
        if two and _BUILDING_END_RE.search(text[hs:he]) and re.match(r"[ \t\u00a0]{0,2},", text[he:e]):
            continue  # the name of the building at the head of the address ("Quarvel House , ...")
        if sure and _sure_street_misread(text, s, e, hs, he, hk, L):
            continue
        return False
    return True


# 0.4.6 (English set): the street words at the end of a street name ("Quarvel Road", "Bexlow Street East"), at
# its head ("Rang du Quarvel", "Chemin du Quarvel"), or just after a name that the rules read ("Orwin Lee | Road")
_EN_STREET_ALT = r"(?:road|rd|street|st|lane|ln|avenue|ave|highway|hwy|way|drive|dr|close|court|ct|place|pl|" \
                r"terrace|crescent|gardens|grove|row|square|boulevard|blvd|parkway|marg|expressway|bypass|trail|" \
                r"path|circle|loop|alley|mews|walk)"
_STREET_END_RE = re.compile(r"(?i)\b" + _EN_STREET_ALT + r"(?:[ \t\u00a0]+(?:east|west|north|south))?\.?$")
_STREET_HEAD_RE = re.compile(r"(?i)^(?:rang|chemin|rue|route|calle|via|rua|all\u00e9e|impasse)\b")
_STREET_AFTER_RE = re.compile(r"(?i)^[ \t\u00a0]{1,2}" + _EN_STREET_ALT + r"\b")
_HOUSE_AFTER_RE = re.compile(r"^[ \t\u00a0]{1,2}#?[ \t\u00a0]?\d{1,6}(?:st|nd|rd|th|[A-Za-z])?(?![\w])")
_HOUSE_BEFORE_RE = re.compile(r"(?<![\w])\d{1,6}[A-Za-z]?[ \t\u00a0]{1,2}(?:[A-Z][a-z]+[ \t\u00a0]{1,2}){0,2}$")
# round 3 repair (N07): the words of a town after a comma, as a part of a sure address around a rule name
_TOWN_PART_RE = re.compile(r"[A-Z][\w'\u2019\-]+(?:[ \u00a0](?:[A-Z][\w'\u2019\-]+|de|du|la|le|upon|on|in)){0,3}")


def _sure_street_misread(text: str, s: int, e: int, hs: int, he: int, hk: str = "",
                         L: Optional[Lists] = None) -> bool:
    """0.4.6 (English set): a rule name ``[hs, he)`` inside a sure model address ``[s, e)`` is its street or its
    building: a street word ends it, heads it or follows it ("Quarvel | Road"), its house number follows it
    ("Quarvel Hill | 12"), or a building word ends it ("Quarvel House").

    Round 3 fix (N07): nothing else. A name that only stands next to a number, or after a comma at the end of the
    address, may be a person or a company at that address: the rules keep it (and its entry for the later short
    mentions), and the address is kept around it (``_address_around_names``). A person whose first word is a given
    name is no building ("Ottilie Hall")."""
    name, after = text[hs:he], text[he:e]
    if _STREET_END_RE.search(name) or _STREET_HEAD_RE.match(name) or _STREET_AFTER_RE.match(after):
        return True
    if _HOUSE_AFTER_RE.match(after):
        return True
    if hk == "ORG" and _HOUSE_BEFORE_RE.search(text[s:hs]):
        # round 3 repair (N07): a company name that the rules read right after the house number is the street ("7 |
        # Daisy Bank"); the whole address is masked as one. A person's name there stays with the rules.
        return True
    if _BUILDING_END_RE.search(name):
        first = _words_of(name)[:1]
        return not (hk == "PERSON" and L is not None and first and fold_word(first[0]) in L.all_first_names)
    return False


def _address_around_names(text: str, s: int, e: int, hits, L: Lists):
    """Round 3 fix (N07): a sure model address ``[s, e)`` that holds rule names which are no street and no building
    (``_street_misreads`` is False). Returns ``(parts, misread)``: the parts of the address around those names, and
    the rule names inside it that are streets or buildings. ``([], [])`` when a rule span is no name or crosses an
    edge of the address: the rules win then, as before.

    Round 3 repair (N07): a part is kept when it holds a digit (a house number of one digit too), a street word, or
    the capitalised words of a town after a comma ("9 | <name> | , Dunbrook"). No part of a sure address stays
    readable beside the name."""
    if "\n" in text[s:e] or any(hk not in NAME_KINDS or hs < s or he > e for hs, he, hk in hits):
        return [], []
    names, misread = [], []
    for h in hits:
        (misread if _sure_street_misread(text, s, e, h[0], h[1], h[2], L) else names).append(h)
    parts, pos = [], s
    for hs, he, _hk in sorted(names) + [(e, e, "")]:
        a, b = pos, hs
        while a < b and text[a] in _PIECE_EDGE + ".":
            a += 1
        while b > a and text[b - 1] in _PIECE_EDGE + ".":
            b -= 1
        seg = text[a:b]
        town = b > a and "," in text[pos:a] and _TOWN_PART_RE.fullmatch(seg) is not None \
            and fold_word(seg.split()[0]) not in _TOWN_STOP
        if b > a and (any(c.isdigit() for c in seg) or town
                      or (b - a >= 3 and any(w in _STREET_WORDS for w in _folded_words(seg)))):
            parts.append((a, b))
        pos = max(pos, he)
    return parts, [m for m in misread if any(a <= m[0] and m[1] <= b for a, b in parts)]


_EXT_WORD_RE = re.compile(r"[^\W\d_][\w'’\-]*")
_EXT_LOWER_OK = frozenset({"de", "du", "la", "le", "upon", "on", "in", "of", "the", "and"})


# 0.4.6 (English set): the label words and the connectors inside a model address find: a postcode label ("ZIP",
# "postal code"), a dash or a bracket between parts, lower-case words that join a street to a number or a town
# ("Bexlow Lane number 3499 in Dunbrook"). They are no part of the address.
_ADDR_SPLIT_RE = re.compile(r"[ \t\u00a0\u202f]*(?:[()\[\]]|[–—]|(?<=\s)-(?=\s)|(?i:\b(?:"
                            + _EN_POSTAL_LABEL + r"|pin[ \-\u2010\u2011]?code)\b[:#.]?)|"
                            r"\b(?:near|number|building|eg)\b|\b(?P<join>in|on|at|and)\b|\b(?:e\.g|i\.e)\.?(?!\w)|"
                            r"\b(?i:no)\.?(?=[ \u00a0\u202f]*\d)|(?<=\s)#(?=\s))[ \t\u00a0\u202f:,]*")
_PIECE_EDGE = " \t\u00a0\u202f,;:"
# 0.4.6 (English set): a room of a venue before the address ("Conference Room, 2199 Quarvel New Road"): no part of it.
# Round 3 fix (N22): a general test in place of a list of room names: one to four capitalised words of the
# dictionary that end with a room word, then a comma and the house number (``_room_lead_end``).
_ROOM_LEAD_RE = re.compile(r"((?:[A-Z][a-z]+[ \u00a0]){0,3}[A-Z][a-z]+)[ \t\u00a0]*,[ \t\u00a0]*(?=\d)")
# Round 3 repair: "hall" is no room word here: it also ends the name of a house or a building ("Quarvel Hall,
# 12 ..."), which is a part of the address.
_ROOM_HEAD_WORDS = frozenset({"room", "rooms", "suite", "suites", "boardroom", "lobby", "reception", "desk",
                              "floor"})


def _room_lead_end(text: str, s: int, e: int) -> int:
    """The end of the room named at the head of a model address, or ``s`` when it names none."""
    m = _ROOM_LEAD_RE.match(text, s, e)
    if m is None:
        return s
    words = _folded_words(m.group(1))
    if not words or words[-1] not in _ROOM_HEAD_WORDS or not all(_en_dict_cached(w) for w in words):
        return s
    return m.end()


# 0.4.6 (English set): a list of postcodes ("ZZ3 9ZA, ZZ3 9ZB"): one find per postcode
_LIST_SEP_RE = re.compile(r"[ \t\u00a0]*(?:[,;/]|\b(?:and|or|to)\b)[ \t\u00a0]*")


_PIECE_LOWER_LEAD_RE = re.compile(r"(?:[a-z][a-z'\u2019]*[ \t\u00a0]+)+(?=[A-Z0-9#])")
_PIECE_LOWER_TAIL_RE = re.compile(r"(?:[ \t\u00a0]+[a-z][a-z'\u2019]*)+$")


def _street_word_in(words: str) -> bool:
    return any(fold_word(w) in _STREET_WORDS for w in words.split())


def _piece_edges(text: str, a: int, b: int) -> tuple[int, int]:
    """0.4.6 (English set): the edges of a part of a model address: no edge punctuation, no lower-case word at its
    head ("area ZZ12") or at its end ("Quarvel Road street", "Quarvel Road office"), when the part goes on
    without it; "de", "du", "la", "le" and the like are kept inside a street name.

    Round 3 fix (N18): a street word in lower case stays when it heads the part ("avenue Quarvel 12"), and a part
    with a street word and no capital letter is an address typed in lower case: it keeps its edges ("12 main
    street", "quarvel cottage, baker street, dunbrook")."""
    while a < b and text[a] in _PIECE_EDGE:
        a += 1
    while b > a and text[b - 1] in _PIECE_EDGE:
        b -= 1
    if not re.search(r"[A-Z]", text[a:b]) and _street_word_in(re.sub(r"[,;:.]", " ", text[a:b])):
        return a, b
    m = _PIECE_LOWER_LEAD_RE.match(text, a, b)
    if m and m.end() < b and not any(w in _EXT_LOWER_OK for w in m.group().split()) \
            and not _street_word_in(m.group()):
        a = m.end()
    m = _PIECE_LOWER_TAIL_RE.search(text, a, b)
    if m and m.start() > a and not any(w in _EXT_LOWER_OK for w in m.group().split()):
        b = m.start()
    return a, b


_JOIN_PREV_WORD_RE = re.compile(r"([^\W\d_][\w'\u2019\-]*)$")
_JOIN_NEXT_WORD_RE = re.compile(r"[^\W\d_]+")
_EN_TIME_WORDS = frozenset({"today", "tomorrow", "tonight", "yesterday", "noon", "midnight", "midday", "morning",
                            "afternoon", "evening", "night", "christmas", "easter", "spring", "summer", "autumn",
                            "fall", "winter", "weekdays", "weekends", "mondays", "tuesdays", "wednesdays",
                            "thursdays", "fridays", "saturdays", "sundays", "mon", "tue", "tues", "wed", "thu",
                            "thur", "thurs", "fri", "sat", "sun", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
                            "sep", "sept", "oct", "nov", "dec"})


def _joins_a_place_name(text: str, s: int, e: int, m) -> bool:
    """Round 3 fix (N18): "in", "on", "at" or "and" between two capitalised words is a part of a place name
    ("Quarvel on Trent", "Dunbrook and Hove") when the word before it is no street word ("Quarvel Road in Dunbrook"
    is a street, then a town)."""
    if not m.group("join"):
        return False
    prev = _JOIN_PREV_WORD_RE.search(text, s, m.start())
    nxt = text[m.end():min(e, m.end() + 2)]
    if not (prev and prev.group(1)[0].isupper() and len(nxt) == 2 and nxt[0].isupper() and nxt[1].islower()
            and not _STREET_END_RE.search(prev.group(1))):
        return False
    # round 3 repair (N18): a month, a weekday or a time word after the join word is a date, no part of a place
    # name ("Dunbrook on Monday", "Dunbrook in March"); nor is a greeting, a title or the label of a next field
    w = _JOIN_NEXT_WORD_RE.match(text, m.end(), e)
    return not (w and fold_word(w.group()) in _JOIN_NO_PLACE_WORDS)


def _postcode_list(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """0.4.6 (English set): the postcodes of a model find that is a list of two or more postcodes and nothing else
    ("ZZ3 9ZA, ZZ3 9ZB", "ZZ42 9ZA and ZZ42 9ZB"), else []."""
    seps = list(_LIST_SEP_RE.finditer(text, s, e))
    if not seps:
        return []
    parts, pos = [], s
    for m in seps:
        parts.append((pos, m.start()))
        pos = m.end()
    parts.append((pos, e))
    out = []
    for a, b in parts:
        while a < b and text[a] in _PIECE_EDGE:
            a += 1
        while b > a and text[b - 1] in _PIECE_EDGE + ".":
            b -= 1
        if b <= a:
            continue
        v = text[a:b]
        # a UK or Canadian postcode (letters and digits) or a US ZIP code: a list of plain numbers is no list of
        # postcodes ("2999, 3999")
        if not _POSTCODE_RE.match(v) or not any(c.isdigit() for c in v) \
                or not (any(c.isalpha() for c in v) or re.fullmatch(r"\d{5}(?:-\d{4})?", v)):
            return []
        out.append((a, b))
    return out if len(out) >= 2 else []


def _address_marks(seg: str) -> bool:
    """Round 3 fix (N10): the find holds a street word, a whole postcode or a house number before a street name."""
    return bool(any(w in _STREET_WORDS for w in _folded_words(seg)) or _ADDR_POSTCODE_RE.search(seg)
                or _HOUSE_NUMBER_RE.search(seg))


def _split_model_addresses(text: str, spans, votes, in_address: Optional[set] = None):
    """0.4.6 (English set): each model ADDRESS find (no postcode label) in the parts between its label words and
    connectors (``_ADDR_SPLIT_RE``); a part with the shape of a postcode gets the postcode label. The votes of the
    find go to its parts. ``in_address`` (round 3 fix N10) receives the postcode parts of a find that holds the
    marks of an address in another part (``_address_marks``): only those are postcodes on their shape alone."""
    out, new_votes = [], dict(votes or {})
    for s, e, kind, label, score in spans:
        postal_cue = False
        if kind == "ADDRESS" and 0 <= s < e <= len(text):
            postal_prefix = _EN_POSTAL_PREFIX_RE.match(text, s, e)
            postal_cue = bool(postal_prefix or _POSTCODE_WORD_BEFORE_RE.search(text[max(0, s - 56):s]))
            list_start = postal_prefix.end() if postal_prefix else s
            parts = _postcode_list(text, list_start, e)
            if parts:
                v = (votes or {}).get((s, e))
                if in_address is not None and postal_cue:
                    in_address.update(parts)
                for a, b in parts:
                    out.append((a, b, kind, label.rsplit(":", 1)[0] + ":postal code", score))
                    if v is not None:
                        new_votes[(a, b)] = v
                continue
            rm = _room_lead_end(text, s, e)
            if rm > s and not label.endswith(_POSTCODE_LABELS):
                if votes and (s, e) in votes:
                    new_votes[(rm, e)] = votes[(s, e)]
                s = rm
        if kind != "ADDRESS" or label.endswith(_POSTCODE_LABELS) or not (0 <= s < e <= len(text)):
            out.append((s, e, kind, label, score))
            continue
        cuts = [(m.start(), m.end()) for m in _ADDR_SPLIT_RE.finditer(text, s, e)
                if m.end() > m.start() and not _joins_a_place_name(text, s, e, m)]
        if not cuts:
            a, b = _piece_edges(text, s, e)
            if (a, b) != (s, e) and b > a:
                if (s, e) in new_votes:
                    new_votes[(a, b)] = new_votes[(s, e)]
                s, e = a, b
            out.append((s, e, kind, label, score))
            continue
        pos, pieces = s, []
        for a, b in cuts:
            pieces.append((pos, a))
            pos = b
        pieces.append((pos, e))
        v = new_votes.get((s, e))
        pieces = [_piece_edges(text, a, b) for a, b in pieces]
        pieces = [(a, b) for a, b in pieces if b - a >= 1 and any(c.isalnum() for c in text[a:b])]
        marked = None
        for a, b in pieces:
            lab = label
            if _POSTCODE_RE.match(text[a:b]) and not _YEAR_RE.match(text[a:b]):
                lab = label.rsplit(":", 1)[0] + ":postal code"
                if in_address is not None:
                    if not postal_cue and marked is None:
                        marked = {(x, y) for x, y in pieces if _address_marks(text[x:y])}
                    if postal_cue or (marked and (len(marked) > 1 or (a, b) not in marked)):
                        in_address.add((a, b))
            out.append((a, b, kind, lab, score))
            if v is not None:
                new_votes[(a, b)] = v
    return out, new_votes


def _address_extends(text: str, s: int, e: int, struct, rules, protected, *, sure: bool = False,
                     misread: Optional[list] = None, L: Optional[Lists] = None) -> bool:
    """0.4.6: True when a model address ``[s, e)`` strictly holds every structured span it overlaps, they are all
    addresses, no rule name or protected text overlaps it, and the parts it adds are address words (numbers,
    capitalised words, postcodes; no other lower-case word). ``sure`` (two models, or one at a very high score):
    a rule name or a protected phrase inside a detector's address does not count (the detector reads it as a part
    of the address: "4499 Orwin Tower Road"), and a rule name outside it may be a street or a town that the rules
    misread (``_street_misreads``); those names go to ``misread`` (the masker drops them)."""
    inside = _overlapping(struct, s, e)
    if not inside or any(k != "ADDRESS" or a < s or b > e for a, b, k in inside):
        return False
    if (a := min(x[0] for x in inside)) == s and max(x[1] for x in inside) == e:
        return False  # nothing to add
    if "\n" in text[s:e]:
        return False
    hits = _overlapping(rules, s, e)
    if hits and sure:
        hits = [h for h in hits if not any(x[0] <= h[0] and h[1] <= x[1] for x in inside)]
        if hits and not _street_misreads(text, s, e, hits, sure=True, L=L):
            return False
    elif hits:
        return False
    if protected.overlaps(s, e) and not (sure and _protected_inside(protected, s, e, inside)):
        return False
    if hits and misread is not None:
        misread.extend((h[0], h[1], h[2]) for h in hits)
    extra = text[s:min(x[0] for x in inside)] + " " + text[max(x[1] for x in inside):e]
    for w in _EXT_WORD_RE.findall(extra):
        if w[0].islower() and w.lower() not in _EXT_LOWER_OK:
            return False
    return True


def _protected_inside(protected, s: int, e: int, inside) -> bool:
    """0.4.6: every protected interval that overlaps ``[s, e)`` lies inside one of the detector spans ``inside``."""
    i = bisect.bisect_right(protected._starts, s) - 1
    i = max(i, 0)
    for a, b in zip(protected._starts[i:], protected._ends[i:]):
        if a >= e:
            break
        if b <= s:
            continue
        if not any(x[0] <= a and b <= x[1] for x in inside):
            return False
    return True


_ENDS_WITH_POSTCODE_RE = re.compile(r"(?:\b[A-Z]{2}[ \u00a0]+\d{5}(?:-\d{4})?|\b[A-Z]{1,2}\d[A-Z\d]?[ \u00a0]?\d[A-Z]{2})$")
_TOWN_STOP = frozenset({"the", "and", "or", "but", "please", "thanks", "thank", "dear", "regards", "best", "sincerely",
                        "january", "february", "march", "april", "may", "june", "july", "august", "september",
                        "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
                        "saturday", "sunday", "mr", "mrs", "ms", "dr", "inc", "ltd", "llc", "llp", "plc",
                        # the label of the next field is no town ("..., ZIP 999306", "..., Tel 0199")
                        "zip", "postcode", "post", "postal", "pin", "code", "no", "number", "tel", "phone", "fax",
                        "email", "mobile", "ref"})


_JOIN_NO_PLACE_WORDS = _TOWN_STOP | _EN_TIME_WORDS


# Round 3 fixes (N03, N04): a sum of money. A currency sign or code before the value ("$ 150,000", "EUR 25,000"),
# or groups of three digits cut by commas ("1,500,000", "250,000.00").
_AMOUNT_BEFORE_RE = re.compile(r"(?:[\u20ac$\u00a3\u00a5\u20b9]|(?<![^\W_])(?:EUR|USD|GBP|CHF|JPY|CAD|AUD|NZD|INR|SEK|"
                               r"NOK|DKK|PLN|CZK|HUF|RON|BGN|US\$|Rs\.?))[ \t\u00a0]?$")
_COMMA_GROUPS_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
#: Round 3 fix (N04): from this count of digits a value with no letter is an identity number on its shape (a sum, a
#: year, a count or a paragraph number is shorter); a shorter one needs two models or a label word before it
ID_DIGITS_ALONE_MIN = 8


_NUMBER_ONLY_RE = re.compile(r"\d[\d.,'\u2019 \u00a0\u202f]*[kKmM]?")
_ACCOUNT_LABEL_RE = re.compile(r"(?i)\b(?:account[ \t\u00a0]+(?:number|no\.?|#)|acct)(?![\w])"
                               r"(?:[ \t\u00a0:\-]|is\b)*\Z")
_CREDENTIAL_LABEL_RE = re.compile(
    r"(?i)\b(?:pass[ \-]?code|pin|password|access code|security code|verification code|one[ \-\u2011]time code|otp)"
    r"(?![\w])(?:[ \t\u00a0:\-=]|is\b)*\Z"
)
_ACCOUNT_CURRENCY_AFTER_RE = re.compile(
    r"(?i)(?:dollars?\b|euros?\b|pounds?\b|sterling\b|yen\b|yuan\b|francs?\b|rupees?\b|"
    r"roubles?\b|rubles?\b|pesos?\b|kron(?:a|er|or)\b|kuna\b|zlotys?\b|dirhams?\b|riyals?\b|"
    r"shekels?\b|won\b|reais\b|rand\b|baht\b)"
)
_ISO_CURRENCIES = frozenset("""
AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BOV BRL BSD BTN BWP BYN BZD
CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL
GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW
KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD
NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP
SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS
VED VES VND VUV WST XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD XPF XPT XSU XTS XUA XXX YER ZAR
ZMW ZWG
""".split())


def _account_currency_after(text: str, e: int) -> bool:
    after = text[e:e + 24].lstrip(" \t\u00a0\u202f")
    if after and unicodedata.category(after[0]) == "Sc":
        return True
    if _ACCOUNT_CURRENCY_AFTER_RE.match(after):
        return True
    code = after[:3]
    return code in _ISO_CURRENCIES and (len(after) == 3 or not (after[3].isalnum() or after[3] == "_"))


def _money(v: str, text: str, s: int, e: int) -> bool:
    """A sum of money. A currency sign before a value that is no number is no sum ("$" before a payment handle)."""
    return bool(_COMMA_GROUPS_RE.fullmatch(v) or _AMOUNT_AFTER_RE.match(text[e:e + 8])
                or (_NUMBER_ONLY_RE.fullmatch(v) and _AMOUNT_BEFORE_RE.search(text[max(0, s - 6):s])))


def _value_ok(kind: str, label: str, value: str, text: str, e: int, L: Lists, *, voted: bool = False,
              cue: bool = False, in_address: bool = False, near_address=False,
              voted_or_label: Optional[bool] = None) -> bool:
    """Shape checks for identifier-like kinds the NER adds on its own. For the English set: ``voted`` (two models
    found the value), ``cue`` (a label word of an identifier stands before it), ``in_address`` (a postcode part of a
    model address) and ``near_address`` (another address find stands next to it) are the evidence beside the
    shape. ``near_address`` is a bool or a function with no argument: it is asked only in the two branches that use
    it (round 3 repair N10)."""
    def near() -> bool:
        return bool(near_address() if callable(near_address) else near_address)

    v = value.strip()
    digits = sum(c.isdigit() for c in v)
    letters = sum(c.isalpha() for c in v)
    if kind == "EMAIL":
        return "@" in v[1:] and "." in v.split("@", 1)[-1]
    if kind == "PHONE":
        if L.dict_vocab:
            # round 3 fix (N03): a date, a sum of money and a public or record reference are no phone number
            vs = e - len(value)
            if _YEAR_RE.match(v) or _DATE_RE.match(v) or _money(v, text, vs, e) or _REFERENCE_CODE_RE.match(v) \
                    or _PUBLIC_REF_CODE_RE.match(v) or _COMMODITY_CUE_RE.search(text[max(0, vs - 40):vs]):
                return False
        return digits >= 6 and letters <= 4
    if kind == "ADDRESS":
        if label.endswith(_POSTCODE_LABELS):
            # 0.4.6 (English set): a postcode alone ("ZZ9 9ZZ", "99999-0001", "999801"): a short code with digits
            pw = _POSTCODE_WORD_RE.match(v)
            v = v[pw.end():] if pw else v
            if not _POSTCODE_RE.match(v) or _YEAR_RE.match(v) or _AMOUNT_AFTER_RE.match(text[e:e + 8]):
                return False
            if not L.dict_vocab or pw or in_address or _FULL_POSTCODE_RE.fullmatch(v):
                return True
            return _postcode_evidence(text, e - len(value), e) or near()  # round 3 fix (N10): never on the label alone
        words = _folded_words(v)
        if L.dict_vocab and _BARE_NUMBER_RE.fullmatch(v):
            # 0.4.6 (English set): a building number alone after its cue ("building number 12", "Quarvel Lane
            # number 3499"): a part of an address; never a year (round 3 fix N11)
            if _YEAR_RE.match(v.lstrip("#")):
                return False
            before = text[max(0, e - len(value) - 32):e - len(value)].rsplit("\n", 1)[-1]
            return bool(_ADDR_NUM_CUE_RE.search(before) or _ADDR_NOUN_AFTER_RE.match(text, e)
                        or (_NUMBER_WORD_BEFORE_RE.search(before) and near()))
        if L.dict_vocab and any(w in _ROOM_WORDS for w in words) \
                and not (any(w in _STREET_WORDS for w in words) or _ADDR_POSTCODE_RE.search(v)
                         or _HOUSE_NUMBER_RE.search(v)):
            return False  # 0.4.6 (English set): "NY office, conference room 9B": a room, no postal address
        return len(v) >= 8 and (digits > 0 or any(w in _STREET_WORDS for w in words))
    if kind == "BIRTHDATE":
        words = _folded_words(v)
        return digits >= 2 and (digits >= 3 or any(w in L.months for w in words)) and not _YEAR_RE.match(v)
    if kind == "USERNAME":
        return 2 <= len(v) <= 40 and not any(c.isspace() for c in v) and not v.isdigit() and "@" not in v[1:]
    if label in NAMED_ASSET_LABELS:
        words = _folded_words(v)
        return letters >= 3 and bool(words) and v[0].isupper() and not all(L.vocabulary(w) or L.excluded(w) for w in words)
    # EMPLOYEE_ID, ACCOUNT_NUMBER, ID_CODE: a code with digits, never a year, a date, an amount or a short number
    if not 4 <= len(v) <= 40 or any(c.isspace() for c in v.strip()) and digits < 6:
        return False
    if _YEAR_RE.match(v) or _DATE_RE.match(v) or _AMOUNT_AFTER_RE.match(text[e:e + 8]):
        return False
    start = e - len(value)
    if L.dict_vocab and _money(v, text, start, e):
        if not (kind == "ACCOUNT_NUMBER" and _COMMA_GROUPS_RE.fullmatch(v)
                and _ACCOUNT_LABEL_RE.search(text, max(0, start - 48), start)
                and not _account_currency_after(text, e)):
            return False
    if L.dict_vocab and _REFERENCE_CODE_RE.match(v):
        return False  # 0.4.6 (English set): a document, ticket or fiscal-year reference ("AUD-CRM-2025-0099")
    if L.dict_vocab and _PUBLIC_REF_CODE_RE.match(v):
        return False  # 0.4.6 (English set): an EU case number, a CELEX number or a CAS number of a chemical
    if L.dict_vocab and _COMMODITY_CUE_RE.search(text[max(0, e - len(value) - 40):e - len(value)]):
        return False  # 0.4.6 (English set): a customs or product code ("CN code 8708 70 10", "subheading 8539")
    if L.dict_vocab:
        # 0.4.6 (English set): a value with the shape of a US Social Security number or of a UK National Insurance
        # number is one only when the rules of that number accept it (reserved and invalid ranges stay clear, as
        # the rules keep them); a short code with three digits is no identity number ("99(k)")
        if _SSN_SHAPE_RE.fullmatch(v) and not (_det.ssn_valid(v) or _det.itin_valid(v)):
            return False
        nino = _NINO_SHAPE_RE.fullmatch(v)
        if nino and not _det.nino_valid(v if nino.group(1) else v + "A"):
            return False  # a reserved prefix ("TN 99 99 99 B", "BG 99 99 99"), also without its suffix letter
        if _SECTION_REF_RE.match(v):
            return False  # a section of a statute or of a contract ("s.99B ERA 1996", "s 999.999 Fla Stat")
        if _EIN_SHAPE_RE.fullmatch(v) and v[:2] in _EIN_UNUSED_PREFIXES:
            return False  # a US employer number with a prefix the IRS never gives ("08-9999999")
        if kind == "ID_CODE" and len(v) <= 8 and not any(c.isspace() for c in v) \
                and _CREDENTIAL_LABEL_RE.search(text, max(0, start - 48), start):
            return True
        if letters >= 2 and digits >= 2:
            return True  # letters and digits: the shape of a code
        if digits >= 4:
            # round 3 fix (N04): digits alone. The shape of an identity number (a long number, or a letter and
            # six digits or more), two models, or a label word before it; one model alone on a short number says
            # too little (a count, a docket number, a paragraph)
            return bool(voted or cue or digits >= ID_DIGITS_ALONE_MIN
                        or (digits >= ID_DIGITS_ALONE_MIN - 2 and _ID_PREFIX_RE.match(v)))
        # a code of 6 to 20 capitals and at most one digit ("QZXVTRWPLM", "QZ1VTRWPLM"): an identity number only
        # when two models found it or a label word is before it (round 3 fix N21: never one model alone), and no
        # word, acronym or place of English
        # (round 3 repair N04: the word of an identity document is a cue for a number, not for a word of capitals;
        # ``voted_or_label`` leaves it out)
        return bool(((voted or cue) if voted_or_label is None else voted_or_label)
                    and _CAPS_CODE_RE.fullmatch(v) and letters >= 4
                    and not _en_dictionary_word(fold_word(v), L) and fold_word(v) not in L.acronyms
                    and fold_word(v) not in L.places)
    return digits >= 3 or (letters >= 2 and digits >= 2)


# 0.4.6 (English set): the marks of a postal address in a model address find: a US state and ZIP code, a UK postcode,
# a post-office box, or a house number before a capitalised street name (no room, floor or office of a building)
_ADDR_POSTCODE_RE = re.compile(r"\b[A-Z]{2}[ \u00a0]+\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[A-Z\d]?[ \u00a0]?\d[A-Z]{2}\b"
                               r"|\b[A-Z]\d[\dW][ \u00a0]?[A-Z0-9]{4}\b|\b[A-Z]\d[A-Z][ \u00a0]?\d[A-Z]\d\b"
                               r"|\b\d{4,5}[ \u00a0]+[A-Z][a-z]|(?i:\bp\.?[ ]?o\.?[ ]?box\b)")
_HOUSE_NUMBER_RE = re.compile(r"\b\d{1,6}[A-Za-z]?[ \u00a0]*,?[ \u00a0]+(?!(?:Room|Floor|Office|Conference|Desk|Suite|"
                              r"Level|Building|Unit|Apartment|Apt|Flat)\b)(?:[A-Z][a-z]|\d+(?:st|nd|rd|th)\b)")
_BARE_NUMBER_RE = re.compile(r"#?\d{1,6}[A-Za-z]?")
# 0.4.6 (English set): a building noun after a bare number of a model address ("the 7899 apartment")
_ADDR_NOUN_AFTER_RE = re.compile(r"[ \t\u00a0]+(?:apartment|apartments|residence|building|house|flat|unit|suite|"
                                 r"block|villa|bungalow|cottage|home)\b")
# Round 3 fix (N11): only a building word or a street word is a cue. "no.", "number" and "#" alone, and the words
# "court", "place", "way" and "close", stand before many numbers that are no address ("application no. 12345",
# "took place in 2019"); they still may stand between the cue and the number ("building number 12").
_ADDR_NUM_CUE_RE = re.compile(r"(?i)\b(?:building|house|flat|apt|apartment|unit|suite|plot|door|block|floor|"
                              r"street|st|road|rd|lane|ln|avenue|ave|drive|marg|nagar)\b[^\n]{0,16}$")
# "number", "no." or "#" right before the number count next to another address find ("<address> at number 12")
_NUMBER_WORD_BEFORE_RE = re.compile(r"(?i)(?:\bno\.?|\bnumber|#)[ \t\u00a0:.#]*$")
_ROOM_WORDS = frozenset({"room", "rooms", "conference", "office", "offices", "floor", "desk", "boardroom", "meeting",
                         "reception", "lobby", "cubicle", "booth"})
_COUNTRY_TAIL_RE = re.compile(r"(?i)[ \u00a0]*,?[ \u00a0]*(?:usa|u\.s\.a\.?|us|united states(?: of america)?|uk|u\.k\.|"
                              r"united kingdom|england|scotland|wales|ireland|northern ireland)[ \u00a0.]*$")
# Round 3 fix (N22): a year between a determiner and a name is the model year of a product ("a 2019 Quarvelle");
# a year after a preposition is a date ("In 2023 Quarvelle bought it")
_YEAR_BEFORE_RE = re.compile(r"(?i)(?<![^\W_])(?:a|an|the|this|that|my|your|his|her|our|their|its|new|used)"
                             r"[ \t\u00a0]+(?:19|20)\d{2}[ \t\u00a0]+$")
_CAPS_CODE_RE = re.compile(r"[A-Z0-9]{6,20}")
_SSN_SHAPE_RE = re.compile(r"\d{3}[- ]\d{2}[- ]\d{4}")
_NINO_SHAPE_RE = re.compile(r"[A-Za-z]{2}[ \-]?\d{2}[ \-]?\d{2}[ \-]?\d{2}(?:[ \-]?([A-Za-z]))?")
_SECTION_REF_RE = re.compile(r"(?i)(?:(?:ss|sec|secs|section|art|arts|reg|regs|para|paras|rr|cl|sch|pt|ch|bk|book|"
                             r"vol|vols|pg|pp|page|pages)(?:\.[ \u00a0]?|[ \u00a0])\d"
                             r"|[sr](?:\.[ \u00a0]?\d|[ \u00a0]\d{1,4}(?:[.(A-Za-z]|\b)))")
_EIN_SHAPE_RE = re.compile(r"\d{2}-\d{7}")
_EIN_UNUSED_PREFIXES = frozenset({"00", "07", "08", "09", "17", "18", "19", "28", "29", "49", "69", "70", "78", "79",
                                  "89", "96", "97"})

# 0.4.6 (English set): the reference of a record of a workspace (an audit, a ticket, a plan): two groups of capital
# letters or more, then a year ("AUD-CRM-2025-009999"), or a fiscal-year or quarter mark ("FY25-ZZ-099"). Such a code
# names a record, not a person: the identity labels of the models fire on them in workspace exports. A claim or
# invoice reference of one letter group ("ZZ-2026-999999") is left to the rules of references.
# 0.4.6 (English set): public reference numbers that the identity labels of the models read in EU texts: a case of
# the Commission ("AT.99999", "SA.99999", "M.9999", "COMP/M.9999"), a CELEX number ("39999R9999") and the CAS
# registry number of a chemical ("9999-99-9")
_PUBLIC_REF_CODE_RE = re.compile(r"^(?:(?:COMP/)?(?:AT|SA|M)\.\d{3,6}|[1-9CE]\d{4}[A-Z]{1,2}\d{4}|\d{2,7}-\d{2}-\d)$")
_REFERENCE_CODE_RE = re.compile(r"^(?:[A-Z]{2,5}[\-/](?:[A-Z]{2,5}[\-/])+(?:(?:19|20)\d{2}(?:[\-/][A-Z0-9]+)*|\d{3,})"
                                r"|FY\d{2}(?:[\-/][A-Z0-9]+)+|Q[1-4][\-/](?:19|20)\d{2}(?:[\-/][A-Z0-9]+)*)$")


# 0.4.6 (English set): the label of a customs, tariff or product classification before a code
_COMMODITY_CUE_RE = re.compile(r"(?i)(?:\bCN|\bTARIC|\bHS|\bNACE|\bCPV|\bSIC|\bNAICS|tariff|commodity)"
                               r"[ \t]*(?:code|codes|heading|headings|subheading|subheadings|number|no\.?)?"
                               r"[ \t:]*(?:\d[\d ]*(?:,|and|or)[ \t]*)*$|(?i:sub)?headings?[ \t]+$")


def _guard_name(text: str, s: int, e: int, kind: str, score: float, L: Lists, *, org_initials: set[str],
                person_initials: set[str] = frozenset(), first_tokens: set[str] = frozenset(),
                one_word_person_min: float, one_word_org_min: float, lenient_first_names: bool,
                signals: tuple = (), strong_repeat: bool = False, vote_one_word_min: float = 2.0,
                one_word_sure_min: float = 2.0) -> bool:
    """The precision guards of an NER-only PERSON or ORG span. True = keep. ``signals``: the second signals of
    the span (:func:`_name_signals`); ``strong_repeat``: the model found this surface in two chunks at
    ``STRONG_REPEAT_MIN`` or more. They let a company made of vocabulary words through (``_vocab_org_ok``)."""
    seg = text[s:e]
    m = _DOTTED_LEAD_RE.match(seg)
    if m:
        lead = fold_word(m.group(1).replace(".", ""))
        if lead in L.acronyms or lead in L.whitelist_single or lead in L.legal_forms:
            return False  # "R.C.S. Lyon": a registry reference, never a company
    words = _words_of(seg)
    if not words:
        return False
    folded = [fold_word(w) for w in words]
    folded = [f for f in folded if f]
    if not folded or all(L.alone_excluded(f) for f in folded):
        return False
    if (L.dict_vocab and kind == "PERSON" and seg[0].islower() and len(words) == 1 and SIGNAL_VOTE in signals
            and score >= one_word_sure_min and folded[0] in L.all_first_names
            and _GREETING_BEFORE_RE.search(text[max(0, s - 24):s])):
        return True  # 0.4.6 (English set): "hey ottilie", "thanks tovic": two models read a given name after a greeting
    if seg[0].islower() or not (seg[0].isalpha() or (kind == "ORG" and seg[0].isdigit())):
        return False
    ls, le = _line_bounds(text, s, e)
    line = text[ls:le]
    if _all_caps_line(line) and all(L.vocabulary(f) or L.alone_excluded(f) for f in folded):
        return False
    voc = L.org_vocabulary if kind == "ORG" else L.vocabulary  # 0.4.6: the English set's company decisions
    distinctive = [f for f in folded if not (voc(f) or L.alone_excluded(f) or f in L.org_generic or f in L.places)]
    if len(words) == 1:
        w, f = words[0], folded[0]
        if _is_acronym(w):
            if f in L.acronyms:
                return False
            letters = re.sub(r"[^A-Za-zÀ-ÖØ-Þ]", "", w)
            if kind == "PERSON":
                # "PHG" for a person of the text ("Paul-Henri Garnaud", "P.-H. G."): initials, never a stray token
                return letters in person_initials and score >= one_word_person_min
            return letters in org_initials or _defined_term_before(text, s)
        if f in L.places:
            return False
        if kind == "PERSON" and L.dict_vocab and _en_rank_phrase([f]) and f not in L.all_first_names \
                and not _TITLE_DOT_BEFORE_RE.search(text[max(0, s - 40):s]):
            # round 3 merge (English set): "Lieutenant-Governor": an office, no person. Round 3 fix (M10): a word
            # that is also a given name of the lists, or a surname after a title ("Mr Marshal"), goes on to the
            # ordinary tests of a one-word person (a cue, two models)
            return False
        if kind == "PERSON":
            if f in L.first_names and not L.vocabulary(f):
                return True
            if f in L.all_first_names and lenient_first_names and not L.vocabulary(f):
                return True
            # a nickname that is a prefix of a first name of the text ("Herme" for Marie-Hermeline), 4+ letters
            if len(f) >= 4 and not L.vocabulary(f) and any(t != f and t.startswith(f) for t in first_tokens):
                return True
            cue = _cue_before(text, s, kind, L) or _cue_after(text, e, kind, L) or _signature_line(text, s, e)
            if L.vocabulary(f) and not cue:
                return False
            if not cue and SIGNAL_VOTE in signals and score >= vote_one_word_min and not _en_dictionary_word(f, L):
                return True  # 0.4.6: two models of the English set read this word as a person (no common word)
            if not cue and score >= one_word_sure_min and L.dict_vocab and not _en_dictionary_word(f, L) \
                    and not _all_caps_line(line) and not _sentence_start(text, s):
                return True  # 0.4.6: one model of the English set is sure, mid-sentence, of a word that is no word
            return cue and score >= one_word_person_min
        # ORG
        if f in L.org_generic or L.org_vocabulary(f):
            if L.dict_vocab:
                # 0.4.6: an ordinary English word as a company ("Sales", "Operations": a team of the text) needs a
                # company word before it or a legal form after it; a bare preposition ("from Sales") is no cue, and
                # a possessive is one only without a determiner before the word ("Harbour's", not "the
                # Partnership's": a defined term).
                # Round 3 fix (N22): no word is an exception. The head word of a barristers' set had the older
                # guard below, which accepted it after a bare preposition and never after the words of its name.
                return _strong_cue(text, s, e, kind, L) or (_cue_after(text, e, kind, L)
                                                            and not _determiner_before(text, s))
            return _cue_before(text, s, kind, L) or _cue_after(text, e, kind, L)
        if L.dict_vocab and _YEAR_BEFORE_RE.search(text[max(0, s - 20):s]) and not _cue_after(text, e, kind, L):
            return False  # 0.4.6 (English set): "a 2019 Quarvelle": a make or a product after its year, no company
        if L.dict_vocab and SIGNAL_VOTE in signals and score >= vote_one_word_min:
            return True  # 0.4.6: two models of the English set read this word (no word of the dictionary) as a company
        if w.isupper() and len(w) > 5:
            return score >= one_word_org_min or _cue_before(text, s, kind, L) or _cue_after(text, e, kind, L)
        return score >= one_word_org_min or _cue_before(text, s, kind, L) or _cue_after(text, e, kind, L)
    # two words or more
    if L.dict_vocab and kind == "ORG" and (_job_title(words, folded, seg, L, text=text, e=e, signals=signals)
                                           or _enum_label(seg, folded, L, signals)):
        return False  # 0.4.6 (English set): "Regional VP of Sales" (a job title), "Series B" (a round, a class)
    if L.dict_vocab and kind == "ORG" and _department_name(folded, L):
        # 0.4.6: "HR Team", "HR Department": a unit of the writer. Round 3 fix (N12): or a company named after its
        # line of business, with a legal form or a company word next to it (``_sector_company``)
        return bool(set(signals) & {"rule", "domain"}) or _sector_company(text, s, e, folded, L)
    if L.dict_vocab and kind == "ORG" and not signals and folded[-1] in _EN_EVENT_HEADS:
        return False  # 0.4.6: "Open Garden Initiative", "Winter Retreat": one model alone, an event
    if not distinctive:
        if kind == "PERSON":
            # "Jean Petit": a first name plus a common-word surname is a person when both are capitalised
            caps = [w for w in words if w[0].isupper()]
            return len(caps) >= 2 and any(f in L.first_names for f in folded) and not any(f in L.places for f in folded)
        return _vocab_org_ok(words, folded, L, signals, score, strong_repeat, text=text, s=s, e=e)
    if kind == "PERSON":
        if "\n" in seg.strip():
            return False  # "Sam\nAcme Corp": a sign-off name and the next line are never one person
        if L.dict_vocab and _en_rank_phrase(folded):
            return False  # round 3 merge (English set): "Deputy Chief Constable", "Police Constable": a rank, no person
        # 0.4.6 (English set): a sure name of three words or more (two models, high score) may hold a capitalised
        # stop word inside it ("Tovic Orwin Be Jorvale"): a part of the name, never its first or last word.
        # Round 3 fix (M14): never a word that joins two names or two parts of a title ("And", "Of", "The", "For"),
        # nor a word of the model's stop list
        sure_inner = bool(L.dict_vocab and SIGNAL_SURE in signals and SIGNAL_VOTE in signals and len(words) >= 3)
        # round 3 fix (M13): a first word that is a role or a name ("Imam", "Sheriff"), left in the find at the start
        # of a sentence (``_cut_role_lead``), is no reason to drop the name after it
        lead_kept = bool(L.dict_vocab and len(words) >= 3 and words[0][0].isupper()
                         and folded[0] in _EN_ROLE_LEAD_NAMELIKE)
        bad = [w for i, (w, f) in enumerate(zip(words, folded))
               if not (len(w) == 1 and w.isupper())  # a single capital letter is an initial
               and not (i == 0 and lead_kept)
               and (not (w[0].isupper() or f in nm.PARTICLES) or f in L.legal or f in L.ner_stop_words
                    or f in L.titles or (f in L.stop and f not in nm.PARTICLES))
               and not (sure_inner and 0 < i < len(words) - 1 and w[0].isupper() and f in L.stop
                        and f not in L.legal and f not in L.titles and f not in L.ner_stop_words
                        and f not in L.connect and f not in _EN_LIST_WORDS)]
        if bad:
            return False
        if all(f in L.places or L.vocabulary(f) for f in folded):
            return False
        return True
    if L.dict_vocab and _PARTY_LIST_RE.search(seg):
        return False  # 0.4.6 (English set): "X, Y and the Estate of Z": a list of parties
    # ORG with a distinctive word: ordinary capitalisation checks; the last word is never a lower-case word of
    # the language ("Acme independent", "Acme center-store": a company name and the sentence that follows it)
    lower = [w for w, f in zip(words, folded) if w[0].islower() and f not in L.connect and f not in _PARTICLES]
    form_after = L.dict_vocab and (_cue_after(text, e, kind, L) or _dotted_form_after(text, e, L))
    if words[-1][0].islower() and fold_word(words[-1]) not in L.legal_forms:
        # 0.4.6 (English set): a company name of another language may end in lower case when its legal form
        # follows ("Quarvelska ocel a.s.", "Orwin obchod s.r.o."): the form is the evidence of the name's end
        if not (form_after and not _en_dictionary_word(fold_word(words[-1]), L)):
            return False
    if form_after and words[0][0].isupper() and len(lower) > len(words) // 2:
        # 0.4.6 (English set): before its legal form, a company name of another language may hold several words in
        # lower case ("Quarvelska dopravni kancelar a.s."), when none is a word or a function word of English
        return not any(_en_dictionary_word(fold_word(w), L) or fold_word(w) in L.stop for w in lower)
    return len(lower) <= len(words) // 2


# 0.4.6 (English set): a greeting or a thanks word just before a given name written in lower case ("hey ottilie")
_GREETING_BEFORE_RE = re.compile(r"(?i)(?:^|[\s,.!(])(?:hey|hi|hiya|hello|thanks|thank you|thx|cheers|ok|okay|dear|"
                                 r"morning|evening|sorry|bye|congrats|welcome)[ \t,]*$")


# Round 3 fix (M14): the words that join two names or the parts of a title
_EN_LIST_WORDS = frozenset({"and", "or", "nor", "of", "the", "for", "with", "in", "on", "to", "by", "at", "from",
                            "as", "but", "versus"})
# Round 3 fix (N22): general tests in place of the rules made for one form each.
# A job title: its head is a role word or the short form of an office, at the end of the find or before "of", "for"
# or a comma, and every other word is an ordinary word ("Regional VP of Sales", "Head of Legal", "Chief Operating
# Officer").
_EN_OFFICE_SHORT_FORMS = frozenset({"vp", "svp", "evp", "avp", "ceo", "cfo", "cto", "coo", "cio", "cmo", "cso", "gc",
                                    "md", "gm"})
# Round 3 repair (N22): two-letter short forms that also head many company names ("MD Interiors"). They are an
# office only before "of", "for", a comma or a department word, or at the end of the find after another word
# ("Regional GM"). And no find is a job title when the rules or the dossier know it as a company or a legal form
# follows it or ends it.
_EN_OFFICE_OR_NAME_FORMS = frozenset({"gc", "md", "gm"})
# A numbered or lettered label: an ordinary word, then one capital letter, a number or a Roman numeral ("Series B",
# "Phase 2", "Class A", "Tranche II"): a round, a class or a stage, no company.
_ENUM_LABEL_RE = re.compile(r"([A-Z][a-z]+)[ \u00a0](?:[A-Z]|\d{1,3}|[IVX]{1,4})(?:[ \u00a0\-]?\d{1,2})?(?![\w])")
# A list of parties: a determiner right after a comma or a conjunction inside the find ("X, Y and the Estate of Z",
# "X or its Affiliates"): the name of one company holds none.
_PARTY_LIST_RE = re.compile(r"(?:,|[ \u00a0](?:and|or|&))[ \u00a0](?:the|a|an|its|their|his|her|our|any|each|all)"
                            r"[ \u00a0][A-Z]")


def _legal_form_after(text: str, e: int, L: Lists) -> bool:
    """A legal form stands right after ``e`` ("... Ltd", "... S.A.")."""
    m = _TOKEN_RE.match(text[e:e + 24].lstrip(" \u00a0"))
    return bool(m and _legal_form_here(m.group(), L)) or _dotted_form_after(text, e, L)


def _job_title(words: list[str], folded: list[str], seg: str, L: Lists, *, text: str = "", e: int = 0,
               signals: tuple = ()) -> bool:
    """Round 3 fix (N22): see ``_EN_OFFICE_SHORT_FORMS`` and ``_EN_OFFICE_OR_NAME_FORMS``."""
    def role(f: str) -> bool:
        return f in _EN_OFFICE_SHORT_FORMS or ((f in _EN_ROLE_CUES or f in _EN_RANK_WORDS)
                                               and f not in L.titles and f not in ("partner", "associate", "agent"))

    heads = [i for i, f in enumerate(folded) if role(f)]
    if not heads or len(folded) != len(words):
        return False
    if set(signals) & {SIGNAL_RULE, SIGNAL_KNOWN} or (text and _legal_form_after(text, e, L)):
        return False  # round 3 repair: a company that the rules or the dossier know, or a name before its legal form
    before_of = any(i < len(folded) - 1 and folded[i + 1] in ("of", "for") for i in heads)
    if not before_of and _legal_form_here(words[-1], L) and not words[-1].islower():
        return False  # round 3 repair: the find ends with its legal form ("... Holdings Ltd")
    if not all(role(f) or f in L.connect or L.org_vocabulary(f) or f in _EN_FUNCTION_ACRONYMS for f in folded):
        return False
    spans = list(_WORD_RE.finditer(seg))
    for i in heads:
        if folded[i] in _EN_OFFICE_OR_NAME_FORMS and words[i].isupper():
            nxt = folded[i + 1] if i < len(folded) - 1 else ""
            comma = len(spans) == len(words) and seg[spans[i].end():].lstrip(" \u00a0").startswith(",")
            if nxt in ("of", "for") or nxt in _EN_DEPARTMENT_WORDS or comma or (i == len(folded) - 1 and i > 0):
                return True  # "MD of ...", "GC, Europe", "GM Operations", "Regional GM"
            continue  # "MD Interiors": the head of a company name
        if folded[i] in _EN_OFFICE_SHORT_FORMS and words[i].isupper():
            return True  # "VP", "CFO" among ordinary words
        if i == len(folded) - 1 and i > 0:
            return True  # "... Officer", "... Manager"
        if i < len(folded) - 1 and folded[i + 1] in ("of", "for"):
            return True  # "Head of ...", "Director for ..."
    return False


def _enum_label(seg: str, folded: list[str], L: Lists, signals: tuple) -> bool:
    """Round 3 fix (N22): see ``_ENUM_LABEL_RE``. The find is the label alone, or the label and ordinary words with
    no second signal of a company."""
    m = _ENUM_LABEL_RE.match(seg)
    if m is None or not L.org_vocabulary(fold_word(m.group(1))):
        return False
    rest = _folded_words(seg[m.end():])
    if not rest:
        return True
    return not (set(signals) & {"rule", "domain", "cue", "known"}) and all(
        L.org_vocabulary(f) or f in L.connect or f in L.org_generic for f in rest)


_SENT_START_RE = re.compile(r"(?:^|[.!?…:\n]|\n[ \t]*[-*•\d.)]+)[\s\u00a0\"“'(]*$")


def _sentence_start(text: str, s: int) -> bool:
    """0.4.6: the word at ``s`` opens a sentence, a line or a list item (a capital there says nothing)."""
    return bool(_SENT_START_RE.search(text[max(0, s - 6):s]))


# 0.4.6: a legal form written with dots after a company name ("a.s.", "s.r.o.", "S.A.", "sp. z o.o.", "d.o.o.")
_DOTTED_FORM_RE = re.compile(r"[ \u00a0]*,?[ \u00a0]*((?:[A-Za-z]{1,4}\.[ \u00a0]?){1,4}(?:o\.o\.)?)")
_EXTRA_FORMS = frozenset({"as", "sro", "spzoo", "doo", "dd", "kft", "zrt", "nyrt", "eood", "ood", "ead", "ad", "sa",
                          "srl", "sl", "slu", "spa", "sas", "sarl", "bv", "nv", "ag", "kg", "se", "oy", "oyj", "ab",
                          "aps", "asa", "uab", "sia", "ou", "plc", "ltd", "inc", "llc", "vzw", "asbl", "sc", "scs"})


_FORM_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{1,4}\.?")


_ZIP_OR_POSTCODE_RE = re.compile(r"\b[A-Z]{2}[ \u00a0]+\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[A-Z\d]?[ \u00a0]?\d[A-Z]{2}\b")


def _cut_after_postcode(text: str, s: int, e: int) -> int:
    """0.4.6 (English set): a model address ends at its US state and ZIP code or its UK postcode; a country may
    follow, other words (a parcel number, a label) are cut."""
    last = None
    for m in _ZIP_OR_POSTCODE_RE.finditer(text, s, e):
        last = m
    if last is None or last.end() >= e:
        return e
    if _COUNTRY_TAIL_RE.fullmatch(text, last.end(), e):
        return e
    return last.end()


def _cut_trailing_words(text: str, s: int, e: int) -> int:
    """0.4.6 (English set): the end of a model identifier before the words that follow it in the find: trailing
    tokens with no digit and a lower-case letter ("so", "renewal")."""
    toks = list(re.finditer(r"\S+", text[s:e]))

    def word(t):
        return not any(c.isdigit() for c in t) and any(c.islower() for c in t)

    while len(toks) > 1:
        last = toks[-1].group()
        if word(last) or (last == "I" and len(toks) > 2 and word(toks[-2].group())):
            toks.pop()  # a word of the sentence; "so I": the pronoun after such a word
            continue
        break
    return s + toks[-1].end() if toks else e


_ID_LABEL_TOKENS = frozenset({"id", "no", "nr", "num", "sn", "ssn", "tin", "nin", "nino", "dl", "ein", "itin",
                              "vat", "pps", "pan", "uid", "ref", ""})


def _skip_label_words(text: str, s: int, e: int) -> int:
    """0.4.6 (English set): the start of a model identifier after the words of its label that the model took in:
    leading tokens with no digit and a lower-case letter ("driver license no."). A code in capitals ("AB 123456")
    keeps its letters."""
    for m in re.finditer(r"\S+", text[s:e]):
        tok = m.group()
        label_tok = re.sub(r"[^a-z]", "", tok.lower()) in _ID_LABEL_TOKENS and not any(c.isdigit() for c in tok)
        if not label_tok and (any(c.isdigit() for c in tok) or not any(c.islower() for c in tok)):
            return s + m.start()
    return s  # no digit at all: the find stays as it is


def _form_tail_start(text: str, s: int, e: int, L: Lists) -> Optional[int]:
    """0.4.6 (English set): the end of the name core when a model ORG find ends with a legal form written in short
    tokens with dots ("Quarvel Revision S.à r.l.", "Orwin Trade sp. z o.o.", "Quarvelska kancelar a.s."): the form
    stays readable, as the rules keep "Ltd" or "GmbH" readable. None when the find ends otherwise."""
    seg = text[s:e]
    toks = []  # the short tokens at the end of the find, last first
    pos = len(seg)
    while pos > 0:
        while pos > 0 and seg[pos - 1] in " \u00a0":
            pos -= 1
        m = None
        for start in range(max(0, pos - 5), pos):
            mm = _FORM_TOKEN_RE.fullmatch(seg, start, pos)
            if mm and (start == 0 or not seg[start - 1].isalpha()):
                m = mm
                break
        if m is None or len(toks) >= 5:
            break
        toks.append(m.start())
        pos = m.start()
    best = None
    for k in range(len(toks), 0, -1):  # the longest tail that is a form
        start = toks[k - 1]
        tail = seg[start:]
        if "." not in tail:
            continue
        letters = re.sub(r"[^a-z]", "", fold_word(tail.replace(".", " ").replace(" ", "")) or "")
        if letters and (letters in _EXTRA_FORMS or letters in L.legal_forms) and start > 0:
            best = start
            break
    if best is None:
        return None
    core = seg[:best].rstrip(" \u00a0,")
    return s + len(core) if core else None


def _dotted_form_after(text: str, e: int, L: Lists) -> bool:
    m = _DOTTED_FORM_RE.match(text, e)
    if m is None:
        return False
    f = re.sub(r"[^a-z]", "", m.group(1).lower())
    return bool(f) and (f in _EXTRA_FORMS or f in L.legal_forms)


def _en_dictionary_word(f: str, L: Lists) -> bool:
    """0.4.6: an ordinary English word (the public dictionary of the English canary, ``en_cross_guard``); False for
    another language."""
    return L.dict_vocab and _en_dict_cached(f)


#: A company name made of vocabulary words only ("General Harvest", "Simple Path Foods") is accepted from the
#: model when a second signal confirms it; the model alone confirms it only at this score in two chunks.
STRONG_REPEAT_MIN = 0.85
_VOCAB_ORG_SIGNALS = frozenset({"cue", "rule", "known", "domain", "vote"})
# Round 3 fix (N06), English set: two models that agree on a phrase of ordinary words are one signal, not two (both
# read the same capitals). The vote confirms such a company only with a cue at the mention (a company word or a
# preposition before it, a possessive or a legal form after it), also when its first word is a rare word
# (``_rare_head_org``); the rules, the dossier and an e-mail domain confirm it alone, as before.
_VOCAB_ORG_SIGNALS_EN = frozenset({"cue", "rule", "known", "domain"})


# 0.4.6 (English set): the last word of a department or team name ("Sales Operations", "Global Partnerships",
# "Group Desk"): a unit of the writer's organisation, named with ordinary words, is no company of the file
_EN_DEPARTMENT_WORDS = frozenset("""
operations ops sales marketing finance accounts accounting payroll procurement purchasing compliance legal
engineering support partnerships partnership licensing compensation underwriting payments treasury audit risk
security facilities logistics communications comms research development product products design strategy
recruitment recruiting talent people resources administration admin service services success analytics data
quality safety maintenance planning relations desk team teams unit division department dept enablement
onboarding billing collections claims fulfilment fulfillment merchandising sourcing distribution ventures
estates estate agriculture land property litigation employment commercial corporate tax disputes banking insolvency
restructuring regulatory construction projects energy infrastructure trusts probate conveyancing client clients
immigration pensions management revenue growth lab labs initiative initiatives programme programmes program
programs retreat retreats hub hubs collaborative collaboration network networks club clubs society collective
workshop workshops festival forum circle
""".split())


_EN_RANK_WORDS = frozenset({"deputy", "sheriff", "sergeant", "constable", "detective", "inspector", "trooper",
                            "clerk", "magistrate", "commissioner", "chair", "registrar", "executor", "trustee",
                            "guardian", "chief", "captain", "lieutenant", "corporal", "private", "marshal", "warden"})


# Round 3 merge: the words of an office or a rank named without the person ("the Deputy Chief Constable", "a
# Lieutenant-Governor", "the Assistant Chief Constable of Dunbrook"): with the rank words above, the role cues, the
# rank titles of the English rules and the services a rank belongs to.
# Round 3 fix (M10): two lists. A head is a rank or an office by itself ("General", "Police Officer", "Vice
# Admiral"); a modifier or a service says nothing alone ("Police", "First", "Acting Senior").
_EN_RANK_HEAD_WORDS = frozenset({"superintendent", "commander", "general", "major", "colonel", "brigadier",
                                 "admiral", "officer", "governor", "guard", "lord"})
_EN_RANK_MODIFIER_WORDS = frozenset({"assistant", "acting", "senior", "junior", "principal", "police", "army",
                                     "navy", "naval", "air", "force", "fire", "prison", "coast", "high", "vice",
                                     "first", "second", "under"})


_QUOTE_EDGE = "\"'\u2018\u2019\u201c\u201d\u00ab\u00bb()[]{}<>"
# the street words that are no other word of English ("place", "court", "way" and "close" are)
_LOWER_STREET_WORDS = frozenset({"street", "road", "avenue", "lane", "boulevard", "highway", "terrace", "crescent",
                                 "cottage", "mews", "rd", "ave", "blvd", "hwy"})


def _common_words_address(seg: str, L: Optional[Lists] = None) -> bool:
    """Round 3 merge: a model address with no digit and no capitalised word ("place of residence", "his home
    address"): every postal address of English text holds a house number, a postcode or the name of a place or a
    street.

    Round 3 fix (M06): a word in brackets or quotes is read without them ("(Dunbrook)" is capitalised), and an
    address typed in lower case is kept when it holds the name of a place of the lists or a street word after
    another word that is no function word ("quarvel street", not "place of residence")."""
    if any(c.isdigit() for c in seg):
        return False
    words = [w.strip(_QUOTE_EDGE + ",;:.") for w in seg.split()]
    words = [w for w in words if w]
    if any(w[:1].isupper() or (len(w) > 2 and w[1] in "'\u2019" and w[2:3].isupper()) for w in words):
        return False
    if L is not None:
        folded = [fold_word(w) for w in words]
        for i, f in enumerate(folded):
            if f in L.places:
                return False
            if i > 0 and f in _LOWER_STREET_WORDS and folded[i - 1] and folded[i - 1] not in L.stop \
                    and folded[i - 1] not in _EN_DETERMINERS:
                return False
    return True


def _en_rank_phrase(folded: list[str]) -> bool:
    """Every word (and every part of a hyphenated word) of a model PERSON find is a rank, office or role word."""
    from . import locale as lc

    parts = [p for f in folded for p in re.split(r"[-‐‑]", f) if p]

    def head(p: str) -> bool:
        return (p in _EN_RANK_WORDS or p in _EN_RANK_HEAD_WORDS or p in _EN_ROLE_CUES or p in nm._ROLE_WORDS
                or p in lc._RANK_TITLES_EN)

    if not any(head(p) for p in parts):
        return False  # "Police" or "First" alone says nothing; a rank word is needed
    return all(head(p) or p in _EN_RANK_MODIFIER_WORDS for p in parts)


# 0.4.6 (English set): the role, rank or family words that a model person find may hold before the name ("Chef Ottilie
# Halvey", "Mayoress Vetra Orwin", "Grandma Ottilie Jorvale"): they stay clear, as the rules keep them
_EN_ROLE_LEAD_WORDS = frozenset({
    "chef", "artist", "coach", "pastor", "father", "brother", "sister", "mother", "uncle", "aunt", "auntie",
    "grandma", "grandpa", "granny", "nana", "mom", "mum", "dad", "mayor", "mayoress", "councillor", "councilor",
    "senator", "governor", "minister", "ambassador", "dean", "principal", "notary", "solicitor", "barrister",
    "premier", "pres", "chairperson", "rabbi", "imam", "mstr", "master", "attorney", "judge", "director",
    "manager", "president", "secretary", "officer", "nurse", "doctor", "engineer", "coordinator", "consultant",
    "supervisor", "teacher", "professor", "lecturer", "pharmacist", "therapist", "counsellor", "counselor",
}) | _EN_RANK_WORDS
# Round 3 fix (M13): the lead words that are also given names or the first word of a name in some naming customs and
# are missing from the lists of given names. They are cut only inside a sentence (after a word in lower case): at
# the start of a line or of a sentence nothing tells the role from the name, so the whole find stays masked.
_EN_ROLE_LEAD_NAMELIKE = frozenset({"nana", "imam", "rabbi", "sheriff", "marshal", "pastor", "master", "mstr",
                                    "pres", "premier", "warden", "chief", "captain", "private", "chair", "dean",
                                    "principal", "guardian", "constable", "sergeant", "corporal", "clerk"})
_ROLE_LEAD_RE = re.compile(r"([A-Z][a-z]+)\.?[  ]+(?=[A-Z])")
_LOWER_WORD_BEFORE_RE = re.compile(r"(?<![^\W_])[a-z][a-z'\u2019\-]*[ \t\u00a0]+$")


def _cut_role_lead(text: str, s: int, e: int, L: Lists) -> int:
    """0.4.6 (English set): the start of a model person find after its leading role words, when two name words or
    more stay after them; a role word that is also a given name ("Dean") stays a part of the name."""
    inside = bool(_LOWER_WORD_BEFORE_RE.search(text, max(0, s - 24), s))
    while True:
        m = _ROLE_LEAD_RE.match(text, s, e)
        if not m:
            return s
        f = fold_word(m.group(1))
        if f not in _EN_ROLE_LEAD_WORDS or f in L.all_first_names or len(_words_of(text[m.end():e])) < 2:
            return s
        if f in _EN_ROLE_LEAD_NAMELIKE and not inside:
            return s
        s = m.end()


def _sure_name_word(word: str, L: Lists) -> bool:
    """0.4.6 (English set): a word that two sure models put in a person's name next to the name the rules read
    ("Wren" of "Wren Jorvale"): capitalised, two letters or more, no function, legal, title, greeting, role or place
    word; an ordinary word of the language is accepted (many given names are words: Wren, Ivy, Hope)."""
    f = fold_word(word)
    return bool(f) and word[0].isupper() and sum(c.isalpha() for c in word) >= 2 and not L.excluded(f) \
        and f not in L.greetings and f not in L.ner_stop_words and f not in L.places and f not in _EN_ROLE_CUES \
        and f not in nm._ROLE_WORDS and f not in _EN_RANK_WORDS


def _unit_extension(text: str, s: int, e: int, rs: int, re_: int, extra: list[str], L: Lists) -> bool:
    """0.4.6 (English set): a model ORG find that would extend a company of the rules over ordinary words of a team
    or a unit: words of the dictionary only, cut from the company by a comma ("Payments Partnerships, Quarvelle"), or
    ending with a department word ("Quarvelle Distribution Partnerships"). The rule company stays alone."""
    if not extra or not all(L.org_vocabulary(fold_word(w)) or fold_word(w) in L.connect for w in extra):
        return False
    if "," in text[s:rs] or "," in text[re_:e]:
        return True
    tail = _words_of(text[s:e])
    return bool(tail) and fold_word(tail[-1]) in _EN_DEPARTMENT_WORDS and fold_word(tail[-1]) in {
        fold_word(w) for w in extra}


# 0.4.6 (English set): the head word of a programme, an event or a campaign ("Harvest Development Programme",
# "Garden Food and Drink Fest"): a company of the English set that one model alone reads with no second
# signal is no company when its last word is one of them
_EN_EVENT_HEADS = frozenset("""
initiative initiatives programme programmes program programs retreat retreats festival festivals fest workshop
workshops summit summits conference conferences campaign campaigns challenge challenges project projects scheme
schemes series expo fair gala tour tours marathon race cup award awards contest competition hackathon bootcamp
course courses seminar seminars webinar webinars symposium meetup celebration launch promotion appreciation
awareness week weekend day month night drive hub hubs collaboration collaborative network networks circle club
clubs forum
""".split())


_EN_FUNCTION_ACRONYMS = frozenset({"hr", "it", "pr", "qa", "ops", "rd", "ar", "ap", "ux", "ui", "bd"})
# Round 3 fix (N12): the department words that also name the line of business of a company ("Ventures", "Energy",
# "Logistics", "Security"). The other department words name a unit or a function of the writer's own organisation
# ("Team", "Department", "Sales", "Payroll").
_EN_SECTOR_WORDS = frozenset("""
ventures energy logistics security engineering construction communications design analytics data research
development products strategy services payments banking property infrastructure
distribution sourcing licensing underwriting trusts networks network labs lab projects management facilities
maintenance safety planning talent resources partnerships partnership
""".split())
# The words before a name that say it is a company in a business relation ("our supplier Harbour Logistics"). A word
# for a person of a firm ("Partner, Banking and Energy") or for a kind of body ("bank", "agency") is none: a team or
# a practice group of the writer follows it as well.
_EN_SECTOR_CUES = frozenset({"company", "firm", "client", "vendor", "supplier", "customer", "employer", "dealer",
                             "carrier", "insurer", "manufacturer", "retailer", "distributor", "startup", "acquired",
                             "contractor", "subcontractor", "landlord", "lender", "borrower", "creditor", "debtor"})
_SECTOR_CUE_BEFORE_RE = re.compile(r"(?<![^\W_])([^\W\d_]+)[ \t\u00a0]+$")


def _sector_company(text: str, s: int, e: int, folded: list[str], L: Lists) -> bool:
    """Round 3 fix (N12): a name of ordinary words that ends with a department word is still a company when a legal
    form follows it ("Harbour Payroll Ltd"), or when it ends with a sector word and a company word stands right
    before it ("our supplier Harbour Logistics")."""
    m = _TOKEN_RE.match(text[e:e + 24].lstrip(" \u00a0,"))
    if (m and _legal_form_here(m.group(), L) and not m.group().islower()) or _dotted_form_after(text, e, L):
        return True
    if not folded or folded[-1] not in _EN_SECTOR_WORDS:
        return False
    b = _SECTOR_CUE_BEFORE_RE.search(text, max(0, s - 24), s)
    return bool(b and fold_word(b.group(1)) in _EN_SECTOR_CUES)


def _department_name(folded: list[str], L: Lists) -> bool:
    """0.4.6: an ORG find of the English set made of ordinary words that ends with a department word ("Revenue
    Management"; an acronym of a business function counts as an ordinary word: "HR Team")."""
    # a word of the department list is an ordinary word too ("hub" and "lab" are too short for the dictionary)
    return bool(L.dict_vocab and folded and folded[-1] in _EN_DEPARTMENT_WORDS
                and all(L.org_vocabulary(f) or f in L.connect or f in L.org_generic or f in _EN_FUNCTION_ACRONYMS
                        or f in _EN_DEPARTMENT_WORDS for f in folded))


# 0.4.6 (English set): a determiner before a capitalised phrase makes it a defined term or a public body ("the
# Orchard Business", "the Harbour and Rivers Office"), and the head word of a public body ends the name
_EN_DETERMINERS = frozenset({"the", "this", "that", "these", "those", "such", "said", "any", "each", "every", "a", "an",
                             "its", "their", "our", "his", "her", "your", "my"})
_EN_PUBLIC_BODY_HEADS = frozenset({"office", "ministry", "department", "agency", "authority", "commission", "council",
                                   "service", "directorate", "inspectorate", "board", "committee", "tribunal", "court",
                                   "registry", "parliament", "assembly", "government", "executive", "police",
                                   "secretariat", "ombudsman", "commissioner", "treasury", "exchequer"})
_PREV_WORD_RE = re.compile(r"([^\W\d_]+)[ \t\u00a0]+$")
# 0.4.6 (English set): words of public institutions inside a company name made of ordinary words
_EN_PUBLIC_INSTITUTION_WORDS = _EN_PUBLIC_BODY_HEADS | frozenset({"hospital", "university", "school", "college",
                                                                  "infirmary", "prison", "constabulary"})


def _determiner_before(text: str, s: int) -> bool:
    m = _PREV_WORD_RE.search(text[max(0, s - 24):s])
    return bool(m and fold_word(m.group(1)) in _EN_DETERMINERS)


def _rare_head_org(words: list[str], folded: list[str], L: Lists, signals: tuple, text: str, s: int, e: int) -> bool:
    """0.4.6 (English set): two models agree on a company whose first word is a rare word of the dictionary
    ("Bulrush Print Works", "Bulrush Office Interiors"): its other words may then be ordinary, legal or document
    words. Never after a determiner (a defined term, a public body) nor for a name that ends with the head word of a
    public body."""
    if not (L.dict_vocab and SIGNAL_VOTE in signals and words and words[0][0].isupper()):
        return False
    f0 = folded[0]
    if L.vocabulary(f0) or L.alone_excluded(f0) or f0 in L.places or f0 in L.org_generic or f0 in L.connect:
        return False
    if text and _determiner_before(text, s):
        return False
    core = _words_of(text[s:e].split(",")[0]) if text else words
    return not (core and fold_word(core[-1]) in _EN_PUBLIC_BODY_HEADS)


_PAYMENT_BEFORE_RE = re.compile(r"(?i)\b(?:paid|pay|payments? to|transferred to|remitted to|invoice from|invoiced by)"
                                r"[ \t\u00a0]+\Z")


def _vocab_org_ok(words: list[str], folded: list[str], L: Lists, signals: tuple, score: float,
                  strong_repeat: bool, *, text: str = "", s: int = 0, e: int = 0) -> bool:
    """A model ORG span of two or more words with no distinctive word (brands and units written with ordinary
    words). Kept when every word is capitalised (connectors apart), none is a stop word, a legal term, a title,
    a greeting or a month, and a second signal confirms it: a strong context cue, the rules or the dossier, an
    e-mail domain, or the model itself at ``STRONG_REPEAT_MIN`` or more in two different chunks."""
    if len(words) < 2 or len(words) > 5:
        return False
    rare_head = _rare_head_org(words, folded, L, signals, text, s, e)
    for i, (w, f) in enumerate(zip(words, folded)):
        if f in L.connect or f in _PARTICLES:
            continue
        if not w[0].isupper() or f in L.titles or f in L.greetings or f in L.months:
            return False
        if (f in L.stop or f in L.legal or f in L.ner_stop_words) and not (rare_head and i > 0):
            return False
    if not any(w[0].isupper() and f not in L.connect and f not in _PARTICLES for w, f in zip(words, folded)):
        return False
    if _department_name(folded, L):
        # 0.4.6: a team of ordinary words needs the rules, the dossier or an e-mail domain (a vote, a repeat or a
        # bare cue of the model is no evidence that it is a company); for the English set the dossier is no
        # evidence either: an earlier find of the same team made it known. Round 3 fix (N12): ``_sector_company``
        if L.dict_vocab and text and _sector_company(text, s, e, folded, L):
            return True
        return bool(set(signals) & ({"rule", "domain"} if L.dict_vocab else {"rule", "known", "domain"}))
    if L.dict_vocab and text and (_determiner_before(text, s) or folded[0] in _EN_DETERMINERS
                                  or any(f in _EN_PUBLIC_INSTITUTION_WORDS for f in folded)):
        # 0.4.6 (English set): "the Lower Field", "The Orchard Agreement" (defined terms), "University Hospital
        # Dunbrook" (a public institution): ordinary words after a determiner need the rules or a domain
        return bool(set(signals) & {"rule", "domain"})
    if L.dict_vocab:
        if set(signals) & _VOCAB_ORG_SIGNALS_EN:
            return True
        if SIGNAL_VOTE in signals and text and (_cue_before(text, s, "ORG", L) or _cue_after(text, e, "ORG", L)
                                                or _PAYMENT_BEFORE_RE.search(text, max(0, s - 40), s)):
            return True
        if SIGNAL_VOTE in signals and words[0].isupper() and folded[0] in _EN_OFFICE_SHORT_FORMS:
            # round 3 repair (N22): initials at the head of capitalised words that ``_job_title`` did not read as
            # an office ("MD Interiors"): with two models, a company name
            return True
    elif set(signals) & _VOCAB_ORG_SIGNALS:
        return True
    return strong_repeat and score >= STRONG_REPEAT_MIN


# ---------------------------------------------------------------------------
# Second signals of the gated layer (2026-10-20): what confirms a model find
# ---------------------------------------------------------------------------

_HANDLE_BODY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{1,39}$")
_PUBLIC_MAIL_LABELS = frozenset({"gmail", "googlemail", "outlook", "hotmail", "live", "yahoo", "icloud", "proton",
                                 "protonmail", "aol", "msn", "mail", "email", "orange", "wanadoo", "free", "laposte",
                                 "sfr", "example", "exemple", "test", "localhost", "www", "mailto", "noreply",
                                 "no-reply", "smtp", "imap"})
# A label word of an account or staff identifier within the same line before a model-found value, or "#".
_ID_CUE_RE = re.compile(
    r"(?i)(?:(?<![\w/])(?:account|accounts|acct|a/c|registration|policy|member|membership|customer|client|loyalty|"
    r"loan|card|routing|aba|plan|ira|employee|employees|emp|staff|badge|worker|personnel|payroll|associate|agent|"
    r"contractor|matricule|compte|salari[ée]e?|adh[ée]rent|identifiant|identifier|id|no|number|num|ref|reference)"
    r"\.?(?![\w])[^\n\d]{0,24}|#[ \t ]*)$")
_ID_PREFIX_RE = re.compile(r"^[A-Z]{1,5}[\-/. ]?\d{4,}")
# Round 3 repair (N04): the label words of an identity document or of a personal record, for a model find of the
# kind ID_CODE ("Residence permit: 7654321", "Medical record 7654321"). The list above stays the one of account and
# staff identifiers.
_ID_DOC_CUE_RE = re.compile(
    r"(?i)(?<![\w/])(?:passports?|licen[cs]es?|drivers?|driving|permits?|visas?|residence|residency|certificates?|"
    r"records?|medical|patients?|health|healthcare|insurance|insurer|nhs|ssn|nino|tin|itin|tax|taxpayer|national|"
    r"nationality|voter|birth|identity|identification|citizenship|citizen|immigration|naturali[sz]ation|"
    r"social[ \u00a0]security|mrn|registry|enrol(?:l)?ment|prescription|hospital|"
    r"medicare|medicaid|pension|military|veteran|asylum|refugee)"
    r"(?:['\u2019]s)?\.?(?![\w])[^\n\d]{0,24}$")


def _value_key(value: str) -> str:
    return re.sub(r"[^0-9a-z]", "", fold_word(value))


def _handle_shape(text: str, s: int, e: int, L: Lists, person_tokens: frozenset = frozenset()) -> bool:
    """A model "username" is a handle when it looks like one: "@" before it, a digit or a separator inside, or a
    lower-case token that is no first name, no word of the language and no name of a known person."""
    v = text[s:e]
    if not _HANDLE_BODY_RE.match(v) or v.isdigit():
        return False
    low = fold_word(v)
    if low in person_tokens:
        return False
    before = text[max(0, s - 2):s]
    if before.endswith("@") and not (len(before) == 2 and before[0].isalnum()):
        return True
    if any(c.isdigit() or c in "._-" for c in v):
        return True
    return (v.islower() and 3 <= len(v) <= 20 and low not in L.all_first_names and not L.vocabulary(low)
            and not L.excluded(low) and low not in L.ner_stop_words)


def _id_cue(text: str, s: int, e: int) -> bool:
    """A label word of an identifier on the same line before a model-found value ("account", "badge", "#"...)."""
    before = text[max(0, s - 48):s].rsplit("\n", 1)[-1]
    return bool(_ID_CUE_RE.search(before))


def _id_doc_cue(text: str, s: int, e: int) -> bool:
    """Round 3 repair (N04): a label word of an identity document on the same line before a model-found value."""
    before = text[max(0, s - 48):s].rsplit("\n", 1)[-1]
    return bool(_ID_DOC_CUE_RE.search(before))


def _id_shape(text: str, s: int, e: int) -> bool:
    """A letter-prefixed code ("ACC-00917"): the shape alone lets a model identifier through, unconfirmed."""
    return bool(_ID_PREFIX_RE.match(text[s:e]))


def _domain_labels(text: str, struct: Sequence[tuple[int, int, str]]) -> frozenset[str]:
    """Folded labels of the e-mail domains and URL hosts of the text (public mail hosts and the TLD left out)."""
    out: set[str] = set()
    for s, e, k in struct:
        if k not in ("EMAIL", "URL"):
            continue
        v = text[s:e].strip().lower()
        if k == "EMAIL":
            host = v.rsplit("@", 1)[-1]
        else:
            host = re.sub(r"^[a-z][a-z0-9+.\-]*://", "", v).split("/", 1)[0]
        parts = [p for p in host.split(":")[0].split(".") if p]
        for p in (parts[:-1] if len(parts) > 1 else parts):
            f = fold_word(p)
            if len(f) >= 4 and f not in _PUBLIC_MAIL_LABELS and not f.isdigit():
                out.add(f)
    return frozenset(out)


def _chunk_index(offsets: Sequence[int], pos: int) -> int:
    lo, hi = 0, len(offsets)
    while lo < hi:
        mid = (lo + hi) // 2
        if offsets[mid] <= pos:
            lo = mid + 1
        else:
            hi = mid
    return max(0, lo - 1)


class _NameIndex:
    """Surfaces, surnames, first names and head words of the rules' names and of the dossier's known names."""

    def __init__(self, text: str, rules: Sequence[tuple[int, int, str]], known_values: Iterable[tuple[str, str]],
                 L: Lists):
        self.L = L
        self.rule_surf: dict[str, set[str]] = {"PERSON": set(), "ORG": set()}
        self.known_surf: dict[str, set[str]] = {"PERSON": set(), "ORG": set()}
        self.rule_parts: set[str] = set()     # surname and first-name tokens of the rules' full names
        self.known_parts: set[str] = set()
        self.rule_heads: set[str] = set()     # first distinctive word of the rules' organisations
        self.known_heads: set[str] = set()
        tokens_: set[str] = set()
        for s, e, k in rules:
            if k in NAME_KINDS:
                self._add(k, _folded_words(text[s:e]), self.rule_surf, self.rule_parts, self.rule_heads, tokens_)
        for k, v in known_values or ():
            if k in NAME_KINDS and v:
                self._add(k, _folded_words(v), self.known_surf, self.known_parts, self.known_heads, tokens_)
        self.person_tokens = frozenset(tokens_)

    def _add(self, kind: str, words: list[str], surf: dict, parts: set, heads: set, tokens_: set) -> None:
        if not words:
            return
        surf[kind].add(" ".join(words))
        if kind == "PERSON":
            tokens_.update(w for w in words if len(w) >= 3)
            if len(words) >= 2:
                parts.update(w for w in (words[0], words[-1]) if len(w) >= 3 and w not in nm.PARTICLES)
        else:
            h = self.head(words)
            if h:
                heads.add(h)

    def head(self, words: list[str]) -> str:
        L = self.L
        for w in words:
            if len(w) >= 4 and not (L.vocabulary(w) or L.alone_excluded(w) or w in L.org_generic or w in L.places):
                return w
        return ""


# Words that confirm a company before its name (a bare preposition such as "at", "with" or "from" fits a person
# as well as a company and is not a confirmation; the guard still accepts it as a cue for a one-word find).
_STRONG_ORG_CUES = frozenset({"chez", "societe", "ste", "groupe", "cabinet", "entreprise", "company", "firm",
                              "client", "vendor", "partner", "supplier", "customer", "fournisseur", "prestataire",
                              "partenaire", "joined", "acquired", "sold", "employer", "dealer", "carrier",
                              "insurer", "bank", "agency", "startup", "manufacturer", "retailer", "distributor"})


def _strong_cue(text: str, s: int, e: int, kind: str, L: Lists) -> bool:
    """A context cue strong enough to confirm a model find on its own: for a person a title, a greeting, a role
    word, a nickname declaration, an @-mention, a sign-off line or ", role" after it; for a company a legal form
    after it or a company word before it. Bare prepositions ("at X", "with X") confirm nothing."""
    if kind == "PERSON":
        before = text[max(0, s - 40):s]
        if _TITLE_DOT_BEFORE_RE.search(before):
            return True
        if L.lang == "en" and _en_name_field_before(text, s):
            return True  # 0.4.6: the label of a name field
        if _NICK_CUE_RE.search(text[max(0, s - 60):s]):
            return True
        tail = before.rstrip(" \t\u00a0 :,;-–—(\"«“'")
        if before.endswith(("@", "<@")) or tail.endswith("@"):
            return True
        last_cut = 0
        for m in _SENTENCE_CUT_RE.finditer(before):
            last_cut = m.end()
        found = re.findall(r"[^\W\d_][\w'’\-/.]*", before[last_cut:].rstrip(" \t\u00a0 :,;-–—(\"«“'"))
        w = fold_word(found[-1].rstrip(".")) if found else ""
        roles = _FR_ROLE_CUES if L.lang == "fr" else _EN_ROLE_CUES
        if w and (w in L.titles or w in L.greetings or w in nm._PLURAL_TITLES or w in roles):
            return True
        m = re.match(r"[\s ]*,[\s ]*([^\W\d_][\w'’\-]*)", text[e:e + 24])
        if m and (fold_word(m.group(1)) in L.legal or fold_word(m.group(1)) in nm._ROLE_WORDS):
            return True
        return _signature_line(text, s, e)
    before = text[max(0, s - 40):s]
    last_cut = 0
    for m in _SENTENCE_CUT_RE.finditer(before):
        last_cut = m.end()
    found = re.findall(r"[^\W\d_][\w'’\-/.]*", before[last_cut:].rstrip(" \t\u00a0 :,;-–—(\"«“'"))
    w = fold_word(found[-1].rstrip(".")) if found else ""
    if w and (w in _STRONG_ORG_CUES or w in nm.ORG_TRIGGERS):
        return True
    m = _TOKEN_RE.match(text[e:e + 24].lstrip(" \u00a0"))
    return bool(m and _legal_form_here(m.group(), L))


def _name_signals(text: str, s: int, e: int, kind: str, L: Lists, idx: _NameIndex, domains: frozenset[str],
                  sightings: dict[tuple[str, str], set[int]]) -> tuple[str, ...]:
    """The second signals that confirm a model-only person or organisation span (see the module docstring).
    A span with no letter word (digits, signs) gets no signal (v0.3.1: it made ``matches`` read ``words[0]``)."""
    words = _folded_words(text[s:e])
    if not words:
        return ()
    surf = " ".join(words)
    out: list[str] = []
    if _strong_cue(text, s, e, kind, L):
        out.append(SIGNAL_CUE)
    head = idx.head(words) if kind == "ORG" else ""

    def matches(surfaces: dict, parts: set, heads: set) -> bool:
        if surf in surfaces[kind]:
            return True
        if kind == "PERSON":
            return any(w in parts for w in (words[0], words[-1]) if len(w) >= 3)
        return bool(head) and head in heads

    if matches(idx.rule_surf, idx.rule_parts, idx.rule_heads):
        out.append(SIGNAL_RULE)
    if len(sightings.get((kind, surf), ())) >= 2:
        out.append(SIGNAL_REPEAT)
    if kind == "ORG" and domains and ((head and head in domains) or "".join(words) in domains):
        out.append(SIGNAL_DOMAIN)
    if matches(idx.known_surf, idx.known_parts, idx.known_heads):
        out.append(SIGNAL_KNOWN)
    return tuple(out)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _as_triples(items: Iterable) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for it in items or ():
        if isinstance(it, tuple):
            s, e, k = it[0], it[1], it[2]
        else:
            s, e, k = it.start, it.end, it.kind
        if isinstance(s, int) and isinstance(e, int) and e > s:
            out.append((s, e, str(k)))
    out.sort()
    return out


def _overlapping(triples: Sequence[tuple[int, int, str]], s: int, e: int) -> list[tuple[int, int, str]]:
    return [t for t in triples if t[0] < e and t[1] > s]


def merge_ner(text: str, ner_spans: Iterable[tuple[int, int, str, str, float]], rule_spans: Iterable = (),
              structured: Iterable = (), protected: Optional[IntervalSet] = None, *, lang: str = "fr",
              kinds: Optional[Iterable[str]] = None, org_acronyms: Iterable[str] = (),
              one_word_person_min: float = 0.50, one_word_org_min: float = 0.70,
              lenient_first_names: bool = False, known_values: Iterable[tuple[str, str]] = (),
              model_kinds: Optional[Iterable[str]] = None, repeat_min: float = 0.60,
              votes: Optional[dict] = None, min_votes: int = 2,
              vote_one_word_min: float = 2.0, en_set: bool = False,
              sure_min: float = 2.0, one_word_sure_min: float = 2.0) -> list[MergedSpan]:
    """Merge the NER output into candidates for the masker (rules 1 to 8 of the module docstring).

    ``ner_spans``: ``run_ner`` output. ``rule_spans`` / ``structured``: the masker's rule and regex candidates
    (anything with ``start``, ``end``, ``kind`` or ``(start, end, kind)`` tuples). ``protected``: the
    ``names.protected_intervals`` of the text, computed here when None. ``org_acronyms``: acronyms of the
    registered organisations (an all-capital ORG span equal to one is accepted). ``kinds``: keep these kinds only
    (an explicit list replaces the policy). ``model_kinds``: the kinds a model find may add on its own when
    ``kinds`` is None (default ``MODEL_KINDS``). ``known_values``: ``(kind, value)`` of the entities the dossier
    already holds from the rules or the user (the "known" signal). ``repeat_min``: score two sightings of one value
    in two different chunks must both reach for the "repeat" signal. ``votes`` (0.4.6, the English model set):
    ``{(start, end): members}`` of the spans as given; ``min_votes`` members or more give the "vote" signal.
    ``en_set`` (0.4.6): the finds come from the English model set: the public English dictionary counts as
    vocabulary (``lists_for_set``) and a one-word company that is an ordinary word needs a strong cue.
    """
    if not text:
        return []
    L = lists_for_set(lang) if en_set else lists_for(lang)
    allowed = frozenset(model_kinds) if model_kinds is not None else MODEL_KINDS
    want = set(kinds) if kinds is not None else set(allowed)
    rules = _as_triples(rule_spans)
    struct = _as_triples(structured)
    ner_spans = list(ner_spans)
    if protected is None:
        folded = fold(text)
        protected = nm.protected_intervals(text, folded, tokens(folded.text))
    # initials of the multi-word organisations of this text (rules first, then NER): "SBTR" after "Société B... T... R..."
    org_initials: set[str] = {a.upper() for a in org_acronyms if a}
    person_initials: set[str] = set()
    first_tokens: set[str] = set()
    for s, e, k in rules:
        if k == "ORG" and len(_words_of(text[s:e])) >= 2:
            org_initials |= _org_initials_at(text, s, e, L)
        elif k == "PERSON":
            person_initials |= _person_initials(text[s:e], L)
            first_tokens |= _first_tokens(text[s:e], L)
    # second signals of the gated layer: the rules' names, the dossier's names, the e-mail domains, and the
    # model's own repeated sightings (one value in two different chunks)
    idx = _NameIndex(text, rules, known_values, L)
    domains = _domain_labels(text, struct)
    known_vals = {(k, _value_key(v)) for k, v in known_values or () if k not in NAME_KINDS}
    chunk_offsets = [off for off, _c in nr.chunk_text(text)]
    sightings: dict[tuple[str, str], dict[int, float]] = {}   # (kind, surface) -> chunk -> best score
    for s, e, k, _label, score in ner_spans:
        if k not in NAME_KINDS or not (0 <= s < e <= len(text)) or protected.overlaps(s, e):
            continue
        ts, te = trim_span(text, s, e, k, lang, lists=L)
        if te <= ts:
            continue
        if k == "ORG" and len(_words_of(text[ts:te])) >= 2:
            org_initials |= _org_initials_at(text, ts, te, L)
        elif k == "PERSON" and len(_words_of(text[ts:te])) >= 2:
            person_initials |= _person_initials(text[ts:te], L)
            first_tokens |= _first_tokens(text[ts:te], L)
        if score >= repeat_min:
            key = (k, " ".join(_folded_words(text[ts:te])))
            ci = _chunk_index(chunk_offsets, ts)
            per = sightings.setdefault(key, {})
            per[ci] = max(per.get(ci, 0.0), float(score))

    kept: list[MergedSpan] = []
    superseded: list[tuple[int, int, str]] = []  # 0.4.6: rule spans that a model address replaces
    in_address: set = set()  # round 3 fix (N10): the postcode parts of a model address
    addresses: list = []     # round 3 fixes (N10, N11): the address finds that a short code or a number may touch
    addr_index: Optional[_AddressIndex] = None
    if en_set:
        ner_spans, votes = _split_model_addresses(text, ner_spans, votes, in_address)
        addresses = [(a, b) for a, b, k in struct if k == "ADDRESS"]
        addresses += [(a, b) for a, b, k, lab, _sc in ner_spans
                      if k == "ADDRESS" and 0 <= a < b <= len(text) and not lab.endswith(_POSTCODE_LABELS)
                      and _address_marks(text[a:b])]
        addr_index = _AddressIndex(text, addresses)
    for s, e, kind, label, score in ner_spans:
        if not (0 <= s < e <= len(text)) or kind not in want:
            continue
        voted = bool(votes) and len(votes.get((s, e), ())) >= min_votes
        addr_part = (s, e) in in_address
        s0, e0 = s, e
        if en_set and kind == "ORG":
            ft = _form_tail_start(text, s, e, L)
            if ft is not None:
                e = ft  # 0.4.6 (English set): a legal form written with dots ends the name ("S.à r.l.", "sp. z o.o.")
        s, e = trim_span(text, s, e, kind, lang, lists=L)
        if en_set and kind == "PERSON" and s > s0 and _INITIALS_BEFORE_RE.fullmatch(text[s0:s]):
            s = s0  # 0.4.6 (English set): "M. Jorvale": an initial, not the French title M. (Monsieur)
        if en_set and kind == "PERSON":
            s = _cut_role_lead(text, s, e, L)  # 0.4.6: "Chef Ottilie Halvey": the role before the name stays clear
        if e - s < 2:
            continue
        if en_set and kind in ("ID_CODE", "ACCOUNT_NUMBER", "EMPLOYEE_ID", "PHONE"):
            if kind != "PHONE" and _SECTION_REF_RE.match(text, s):
                continue  # 0.4.6: a section of a statute or a contract ("s 999.999 Fla Stat"), no identifier
            s = _skip_label_words(text, s, e)  # 0.4.6: "driver license no. 999 000 123": the number only
            e = _cut_trailing_words(text, s, e)  # 0.4.6: "9990009990 so I": the words after the number
        if en_set and kind == "ADDRESS" and not label.endswith(_POSTCODE_LABELS):
            e = _cut_after_postcode(text, s, e)  # 0.4.6: "..., CA 99999, Parcel No": the address only
            s, e = _grow_address(text, s, e)  # 0.4.6: the number, the town and the postcode that touch it
        elif en_set and kind == "ADDRESS":
            pw = _POSTCODE_WORD_RE.match(text, s, e)
            if pw and pw.end() < e:
                s = pw.end()  # 0.4.6: "ZIP 999734": the word ZIP is no part of the postcode
        if en_set and kind == "ADDRESS" and _common_words_address(text[s:e], L):
            continue  # round 3 merge (English set): "place of residence", "the family home": no number, no name
        sure_addr = en_set and kind == "ADDRESS" and ((voted and score >= SURE_ADDRESS_MIN)
                                                     or score >= SURE_ADDRESS_SOLO_MIN)
        ext_misread: list = []
        if en_set and kind == "ADDRESS" and _address_extends(text, s, e, struct, rules, protected, sure=sure_addr,
                                                             misread=ext_misread, L=L):
            superseded.extend(ext_misread)
            # 0.4.6: the address of a detector is inside the model's address: the masker widens the detector's
            # span to it (origin "extend"); the find itself is never a candidate of its own
            kept.append(MergedSpan(s, e, kind, label, score, "extend", ()))
            continue
        if _overlapping(struct, s, e) or (kind != "BIRTHDATE" and protected.overlaps(s, e)):
            continue  # a date is made of a month word, which the whitelist keeps clear
        hits = _overlapping(rules, s, e)
        if hits and en_set and kind == "ADDRESS" and _street_misreads(text, s, e, hits, sure=sure_addr, L=L):
            # 0.4.6: the rules read the street of this address as a name ("Quarvelstraat 61 , 9990 Dunbrook"):
            # the model's address wins over those rule spans (the masker drops them)
            superseded.extend((h[0], h[1], h[2]) for h in hits)
            kept.append(MergedSpan(s, e, kind, label, score, "ner", ()))
            continue
        if hits and sure_addr:
            # round 3 fix (N07): a rule name inside a sure address that is no street: the name stays with the rules
            # and the address is kept around it
            parts, misread = _address_around_names(text, s, e, hits, L)
            parts = [(a, b) for a, b in parts if not _overlapping(struct, a, b) and not protected.overlaps(a, b)]
            if parts:
                superseded.extend(m for m in misread if any(a <= m[0] and m[1] <= b for a, b in parts))
                kept.extend(MergedSpan(a, b, kind, label, score, "ner", ()) for a, b in parts)
                continue
        if hits:
            exact = [h for h in hits if h[0] == s and h[1] == e]
            if exact:
                continue  # the rule already covers it (rules win on kind)
            inner = [h for h in hits if h[0] >= s and h[1] <= e]
            if len(hits) == 1 and inner and kind in NAME_KINDS and hits[0][2] in NAME_KINDS:
                rs, re_, rk = hits[0]
                extra = _words_of(text[s:rs]) + _words_of(text[re_:e])
                if en_set and rk == "PERSON" and _INITIALS_BEFORE_RE.fullmatch(text[s:rs]):
                    extra = [w for w in extra if not (len(w) == 1 and w.isupper())] or ["X" + "y"]
                    # 0.4.6 (English set): "M. Orwin Jorvale", "G. Van Halvey": the initial before the name
                    # that the rules read is a part of the name (the placeholder word keeps the test below true)
                sure_ext = en_set and voted and kind == rk == "PERSON" and score >= sure_min
                if en_set and rk == "ORG" and _unit_extension(text, s, e, rs, re_, extra, L):
                    continue  # 0.4.6: "Payments Partnerships, Quarvelle": a team before the company stays clear
                if en_set and rk == "PERSON" and any(fold_word(w) in _EN_ROLE_CUES or fold_word(w) in _EN_RANK_WORDS
                                                     or fold_word(w) in nm._ROLE_WORDS for w in extra):
                    continue  # 0.4.6: "Deputy Tovic Brevard": the rank stays readable, the rule name alone
                if extra and all(is_name_word(w, lang, rk, lists=L) or (sure_ext and _sure_name_word(w, L))
                                 for w in extra) \
                        and not (rk == "PERSON" and "\n" in text[s:e].strip()):
                    kept.append(MergedSpan(s, e, rk, label, score, "rule+ner", (SIGNAL_RULE,)))
            continue  # a rule span inside, partly overlapping or covering it: the rule stays
        if kind in NAME_KINDS:
            signals = _name_signals(text, s, e, kind, L, idx, domains, sightings)
            if voted:
                signals += (SIGNAL_VOTE,)
            if kind == "PERSON" and score >= sure_min and len(_words_of(text[s:e])) >= 2:
                signals += (SIGNAL_SURE,)  # 0.4.6: a sure two-word person of the English set: every mention
            strong = sum(1 for v in sightings.get((kind, " ".join(_folded_words(text[s:e]))), {}).values()
                         if v >= STRONG_REPEAT_MIN) >= 2
            if not _guard_name(text, s, e, kind, score, L, org_initials=org_initials,
                               person_initials=person_initials, first_tokens=first_tokens,
                               one_word_person_min=one_word_person_min, one_word_org_min=one_word_org_min,
                               lenient_first_names=lenient_first_names, signals=signals, strong_repeat=strong,
                               vote_one_word_min=vote_one_word_min, one_word_sure_min=one_word_sure_min):
                continue
        elif not _value_ok(kind, label, text[s:e], text, e, L, voted=voted,
                           cue=en_set and (_id_cue(text, s, e) or (kind == "ID_CODE" and _id_doc_cue(text, s, e))),
                           voted_or_label=voted or (en_set and _id_cue(text, s, e)),
                           in_address=addr_part,
                           near_address=(lambda s=s, e=e: addr_index.near(s, e))
                           if addr_index is not None and kind == "ADDRESS" else False):
            continue
        elif kind == "USERNAME" and not _handle_shape(text, s, e, L, idx.person_tokens):
            continue  # a model "username" that is a plain name is a person's name, never a handle
        elif kind in ("EMPLOYEE_ID", "ACCOUNT_NUMBER") and not (_id_cue(text, s, e) or _id_shape(text, s, e)):
            continue  # an identifier needs a label word before it or a letter-prefixed code shape
        else:
            signals = ()
            if kind in ("USERNAME", "EMPLOYEE_ID", "ACCOUNT_NUMBER") and _id_cue(text, s, e):
                signals += (SIGNAL_CUE,)
            if (kind, _value_key(text[s:e])) in known_vals:
                signals += (SIGNAL_KNOWN,)
            if voted:
                signals += (SIGNAL_VOTE,)
        kept.append(MergedSpan(s, e, kind, label, score, "ner", signals))
    # collapse nested and overlapping spans: the longest wins, then the best score
    kept.sort(key=lambda m: (-(m.end - m.start), -m.score, m.start))
    taken = IntervalSet()
    out: list[MergedSpan] = []
    for m in kept:
        if taken.overlaps(m.start, m.end):
            continue
        taken.add(m.start, m.end)
        out.append(m)
    out.sort(key=lambda m: (m.start, m.end))
    for rs, re_, rk in superseded:
        if any(m.kind == "ADDRESS" and m.start <= rs and re_ <= m.end for m in out):
            out.append(MergedSpan(rs, re_, rk, "", 0.0, "supersede", ()))
    return out


def guard_ner_spans(text: str, ner_spans: Iterable[tuple[int, int, str, str, float]], *, lang: str = "fr",
                    kinds: Optional[Iterable[str]] = None, **kw) -> list[MergedSpan]:
    """The NER-only guards without rule or structured spans (the ``Masker(ner=...)`` hook path).

    Every kind the model can name passes here (``ALL_MODEL_KINDS``): the hook already chooses its kinds through
    ``as_hook(kinds=...)``; ``model_kinds=`` in ``kw`` narrows it."""
    kw.setdefault("model_kinds", ALL_MODEL_KINDS)
    return merge_ner(text, list(ner_spans), (), (), None, lang=lang, kinds=kinds, **kw)


def watch_ner(text: str, ner_spans: Iterable[tuple[int, int, str, str, float]], rule_spans: Iterable = (),
              protected: Optional[IntervalSet] = None, *, lang: str = "fr",
              model_kinds: Optional[Iterable[str]] = None) -> list[WatchSpan]:
    """Model finds the merge never masks on its own, for the review step: named assets (vessel, building,
    school: ``ner.WATCH_LABELS``) and every find of a kind outside ``model_kinds`` (default ``MODEL_KINDS``).

    Trimmed like a candidate, never over a protected interval or a rule span, shape-checked like a value. A
    person decides on them (register or keep clear); nothing here is masked without that decision."""
    if not text:
        return []
    L = lists_for(lang)
    allowed = frozenset(model_kinds) if model_kinds is not None else MODEL_KINDS
    rules = _as_triples(rule_spans)
    if protected is None:
        folded = fold(text)
        protected = nm.protected_intervals(text, folded, tokens(folded.text))
    out: list[WatchSpan] = []
    seen: set[tuple[int, int]] = set()
    for s, e, kind, label, score in ner_spans:
        if not (0 <= s < e <= len(text)) or (kind in allowed and label not in nr.WATCH_LABELS):
            continue
        s, e = trim_span(text, s, e, kind, lang, lists=L)
        if e - s < 2 or (s, e) in seen or protected.overlaps(s, e) or _overlapping(rules, s, e):
            continue
        if label in nr.WATCH_LABELS or kind in NAME_KINDS:
            words = _folded_words(text[s:e])
            if not words or not text[s].isupper() or all(L.vocabulary(w) or L.alone_excluded(w) for w in words):
                continue
        elif not _value_ok(kind, label, text[s:e], text, e, L):
            continue
        seen.add((s, e))
        out.append(WatchSpan(s, e, kind, label, float(score)))
    out.sort(key=lambda w: (w.start, w.end))
    return out
