"""v0.4.5 round 2 (English only): more general forms of person names in law-firm files, and legal names that are
not persons.

The masker calls these functions only for a text read as English (``Masker._detect``, ``lang == "en"``); French
text never reaches them. Every pattern is a plain alternation or a bounded repeat (no nested quantifier on the same
characters), and every check reads a bounded window, so a long text costs linear time.

1. :func:`legal_name_intervals`: words of the law that look like names and must stay readable (the term and quarter
   days of Scotland and England, the law terms, and the eponyms of legal glossaries: "Calderbank offer", "Mareva
   injunction", "Tomlin order", "Stowers demand"). They are added to the protected text.
2. :func:`gaelic_names`: Irish and Scottish Gaelic surnames with their particles and mutated name words ("Mac an
   tSealgair", "Mac Giolla Chríost", "Ó hEadhra", "Nic a' Phì", "Bean Uí Chathasaigh").
3. :func:`dotted_initial_names`: dotted initials before a surname ("T. W. H. Brennock", "K.L. Ormsby") and a middle
   initial after a given name the lexicon does not know ("Chukwunonso V. Tarrant").
4. :func:`label_names`: a name after a form label whose value is a person ("Print name:", "Name of spouse",
   "Children ......") and after a police or sheriff rank ("Deputy", "Trooper", "Inspector", "PC").
5. :func:`staff_initials`: initials of staff in the slots of file notes, attendance notes, action lists, time
   ledgers, letter references and e-mail sign-offs, then the other uses of the same group in the text.
6. Short and informal names: :func:`given_alone_mentions` (the given name of a known person used alone),
   :func:`casual_extra_names` (a first name that is also an English word in a chat, a lower-case full name in a
   chat) and :func:`slash_pair_names` (the other surname of an "X / Y" subject line).

Sources are named next to each list. Invented examples only.
"""
from __future__ import annotations

import bisect
import re
from functools import lru_cache
from typing import Callable, Iterable, Optional

from . import locale as lc
from .normalize import finditer_at, fold_word

# The capitals and the small letters of the Latin alphabets of the EU languages (Latin-1 and Latin Extended-A), as in
# ``en_legal_prose``: a second surname may start with a capital outside A to Z ("Ó Fenlaigh Élouard").
_UC = ("A-ZÀ-ÖØ-ÞĀĂĄĆĈĊČĎĐĒĔĖĘĚĜĞĠĢĤĦĨĪĬĮİĲĴĶĹĻĽĿŁŃŅŇŊŌŎŐŒŔŖŘŚŜŞŠŢŤŦŨŪŬŮŰŲŴŶŸŹŻŽ")
_LC = ("a-zß-öø-ÿāăąćĉċčďđēĕėęěĝğġģĥħĩīĭįıĳĵķĸĺļľŀłńņňŉŋōŏőœŕŗřśŝşšţťŧũūŭůűųŵŷźżž")

# ---------------------------------------------------------------------------
# 0. Shared word tests
# ---------------------------------------------------------------------------

# Nouns of legal documents and probate that are never given names (Law Society and GOV.UK probate glossaries,
# Black's Law Dictionary headwords). A capitalised one before a surname is a heading or a table label ("Witnesses to
# Affidavit  <surname>"), never "Given Surname".
LEGAL_DOC_NOUNS = frozenset("""
    codicil codicils testament probate intestacy intestate caveat caveator affidavit affidavits deposition
    covenant covenants easement easements indenture conveyance debenture indemnity bequest bequests devise devisee
    legatee legatees legacy residue residuary annuity annuitant trustee trustees settlor executor executrix executors
    administrator grant grantee grantor mortgagee mortgagor lessor lessee licensor licensee assignor assignee
    transferor transferee pursuer pursuers defender defenders claimant claimants respondent respondents petitioner
    plaintiff plaintiffs defendant defendants appellant appellants applicant applicants
    schedule schedules annex annexe appendix exhibit exhibits recital recitals proviso addendum memorandum
    counterclaim particulars pleading pleadings summons subpoena writ injunction decree interlocutor rescission
    irritancy hypothec arrestment inhibition sequestration
""".split())


def _bundle():
    return lc.bundle("en")


def _english_word(low: str, b) -> bool:
    """An English word of the Shield lists, first names left out."""
    return low in b.vocab or low in b.common_words or low in b.stopwords or low in b.months_days \
        or low in b.places or low in b.legal_terms or low in b.roles or low in b.titles or low in b.org_generic \
        or low in b.org_suffixes or low in LEGAL_DOC_NOUNS


def _surname_like(word: str, b, *, first_ok: bool = True, common_ok: bool = False) -> bool:
    """A capitalised word that can be a surname: a name word of the English rules, no English word of the lists, no
    legal form and no company word. A first name of the lexicon ("Morgan", "Hazel") is accepted when
    ``first_ok``."""
    core = word.rstrip(".,;:")
    if len(core) < 2 or not core[:1].isupper():
        return False
    form = core[:1] + core[1:].lower() if core.isupper() and len(core) > 1 else core
    low = fold_word(form)
    parts = [p for p in re.split(r"[\-'’]", low) if p]
    if not parts:
        return False
    if lc.legal_form(core, b):
        return False
    if low in b.all_first_names:
        return first_ok and low not in b.stopwords and low not in b.months_days and low not in b.titles
    if common_ok and low in b.common_words and low not in b.vocab and low not in b.stopwords:
        return True  # "J. Smith", "R. Hill": a surname that is also a word, after initials ([common] list)
    if _english_word(low, b) or (len(parts) == 1 and parts[0] != low) \
            or all(_english_word(p, b) for p in parts if len(p) > 2):
        return False  # a double-barrelled name may hold a word ("Ormsby-Vale"), not only words ("Long-Term")
    return lc.is_name_word(form, b, allow_common=False, allow_place=False)


def _given_like(word: str, b) -> bool:
    """A capitalised word that can be a given name: a first name of the lexicon that is no function word, month or
    title, or a name-shaped word that is no English word of the lists. Cached per word for the English bundle."""
    if b is _bundle():
        return _given_like_en(word)
    return _given_like_impl(word, b)


@lru_cache(maxsize=65536)
def _given_like_en(word: str) -> bool:
    return _given_like_impl(word, _bundle())


def _given_like_impl(word: str, b) -> bool:
    core = word.rstrip(".,;:")
    if len(core) < 2 or not core[:1].isupper() or core.isupper():
        return False
    low = fold_word(core)
    if low in b.stopwords or low in b.months_days or low in b.titles:
        return False
    if low in b.all_first_names:
        return True  # a first name of the lexicon wins over a document noun of the same spelling
    if low in LEGAL_DOC_NOUNS:
        return False
    return not _english_word(low, b) and lc.is_name_word(core, b, allow_common=False, allow_place=False)


_ORG_AFTER_RE = re.compile(r"[ \t]*(?:&|\+)")  # "X & Y": a firm ("X and Y" is as often two people)
_NEXT_WORD_RE = re.compile(r"[ \t,]+([A-Z][\w.&'’]*)")


def _company_after(text: str, e: int, b) -> bool:
    """A company word follows the span: "&", a legal form or a firm suffix ("<Name> & Co", "<Name> Ltd",
    "<Name> Solicitors", "<Name> Funeral Directors")."""
    after = text[e:e + 40]
    if _ORG_AFTER_RE.match(after):
        return True
    m = _NEXT_WORD_RE.match(after)
    if m is None:
        return False
    w = m.group(1).rstrip(".,")
    return bool(lc.legal_form(w, b)) or fold_word(w) in b.org_suffixes or fold_word(w) in b.org_generic


# ---------------------------------------------------------------------------
# 1. Legal names that must stay readable
# ---------------------------------------------------------------------------

# Scottish term and quarter days (Term and Quarter Days (Scotland) Act 1990: Candlemas, Whitsunday, Lammas,
# Martinmas), the English and Irish quarter days (Lady Day, Midsummer Day, Michaelmas, Christmas Day), Whitsun.
_TERM_DAYS = ("Candlemas", "Whitsunday", "Whitsun", "Lammas", "Martinmas", "Michaelmas", "Hallowmas")
_QUARTER_DAY_PHRASES = ("Lady Day", "Midsummer Day", "Christmas Day", "Midsummer")
# Law terms and sittings of the courts of England, Wales, Northern Ireland and Ireland (CPR PD 39B, the four
# sittings): a law-term word followed by "Term" or "sittings".
_LAW_TERMS = ("Hilary", "Easter", "Trinity", "Michaelmas")
# Head nouns that may follow a strong eponym without making it a longer proper name ("Calderbank Offer").
_GENERIC_HEADS = (
    "offer", "offers", "letter", "letters", "order", "orders", "injunction", "injunctions", "demand", "demands",
    "test", "tests", "principle", "principles", "doctrine", "rule", "rules", "guidelines", "competence", "deference",
    "warning", "warnings", "rights", "material", "motion", "motions", "hearing", "challenge", "standard", "reduction",
    "deduction", "argument", "application", "relief", "trust", "unreasonableness", "agreement", "release", "claim",
    "claims", "liability", "abstention", "brief", "defence", "defense", "framework", "analysis", "act")


@lru_cache(maxsize=1)
def _eponyms() -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """(strong names, {weak name: its head nouns}) of ``lexicon/en_legal_eponyms.txt`` (one glossary entry per
    line: name | strong or weak | head nouns | source decision)."""
    from .lexicon import read_lines
    strong: list[str] = []
    weak: dict[str, tuple[str, ...]] = {}
    for line in read_lines("en_legal_eponyms.txt"):
        parts = [x.strip() for x in line.split("|")]
        if len(parts) < 3 or not parts[0]:
            continue
        heads = tuple(h.strip() for h in parts[2].split(",") if h.strip())
        if parts[1] == "strong":
            strong.append(parts[0])
        elif parts[1] == "weak" and heads:
            weak[parts[0]] = heads
    return tuple(strong), weak


@lru_cache(maxsize=1)
def _eponym_re() -> re.Pattern:
    strong, weak = _eponyms()
    weak_alts = []
    for name in sorted(weak, key=len, reverse=True):
        heads = weak[name]
        hs = "|".join(re.escape(h) for h in heads) + "|" + "|".join(re.escape(h.capitalize()) for h in heads)
        weak_alts.append(re.escape(name) + r"(?:['’]s)?[ \t]+(?:" + hs + r")")
    return re.compile(
        r"(?<![\w'’\-])(?:(?P<day>" + "|".join(_TERM_DAYS) + r")|(?P<qd>" + "|".join(_QUARTER_DAY_PHRASES) + r")"
        r"|(?P<term>" + "|".join(_LAW_TERMS) + r")[ \t]+(?:[Tt]erm|[Ss]ittings?)"
        r"|(?P<strong>" + "|".join(re.escape(e) for e in sorted(strong, key=len, reverse=True)) + r")(?:['’]s)?"
        r"|(?P<weak>" + "|".join(weak_alts) + r"))(?![\w'’\-])")


@lru_cache(maxsize=1)
def _eponym_first_words() -> frozenset:
    """The leading "capital and lower-case letters" part of every alternative of :func:`_eponym_re` ("Calderbank",
    "Hastings" of "Hastings-Bass", "Mc" of "McKenzie")."""
    strong, weak = _eponyms()
    names = [*_TERM_DAYS, *_QUARTER_DAY_PHRASES, *_LAW_TERMS, *strong, *weak]
    return frozenset(_CAP_RUN_RE.match(n).group() for n in names if _CAP_RUN_RE.match(n))


_CAP_RUN_RE = re.compile(r"[A-Z][a-z]*")


def _eponym_matches(text: str) -> list:
    """The matches of ``_eponym_re().finditer(text)``, found faster (repair of round 2, B1): one pass reads every
    capital letter with the lower-case letters after it; the pattern is tried only where this run is the first
    run of an entry. Every entry starts with a capital, so no match starts elsewhere. Same matches, same order."""
    firsts = _eponym_first_words()
    rx = _eponym_re()
    out = []
    last = -1
    for cm in _CAP_RUN_RE.finditer(text):
        if cm.group() not in firsts:
            continue
        s = cm.start()
        if s < last:
            continue
        m = rx.match(text, s)
        if m is not None:
            out.append(m)
            last = m.end()
    return out


_GENERIC_HEAD_RE = re.compile(r"[ \t]+(?:" + "|".join(h.capitalize() for h in _GENERIC_HEADS) + r")\b")
_TITLE_BEFORE_RE = re.compile(r"(?:^|[^\w])(?:Mr|Mrs|Ms|Mx|Miss|Dr|Prof|Sir|Dame|Lord|Lady|Judge|Justice|Hon|Rev)"
                              r"\.?[ \t]+$")
_CAP_WORD_BEFORE_RE = re.compile(r"([A-Z][\w'’\-]*)[ \t]+$")
_QD_CUE_RE = re.compile(r"(?i)(?:at|on|from|since|until|till|by|before|after|to|and|of|,)[ \t]+$")


def legal_name_spans(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, weak) of term days, law terms and legal eponyms that stay readable. ``weak`` is True for an
    eponym that is also an ordinary name ("Tomlin order"): the masker then protects the span against the name
    rules only, never against a known person of the file."""
    b = _bundle()
    out: list[tuple[int, int, bool]] = []
    for m in _eponym_matches(text):
        s, e = m.start(), m.end()
        before = text[max(0, s - 24):s]
        if _TITLE_BEFORE_RE.search(before):
            continue  # "Mr Polkey", "Lady Day" after a title word: a person
        if m.group("qd") and not _QD_CUE_RE.search(before):
            continue  # "Lady Day" is a quarter day only after a preposition of time ("at Lady Day")
        if m.group("strong") or m.group("weak"):
            cw = _CAP_WORD_BEFORE_RE.search(before)
            if cw and _given_like(cw.group(1), b) and not lc._starts_sentence(text, cw.start(1)) \
                    or cw and fold_word(cw.group(1)) in b.all_first_names:
                continue  # "Amelia Bolam", "Hester Tomlin order": a person of that name
            if m.group("strong") and re.match(r"[ \t]+[A-Z][a-z]", text[e:e + 3]) \
                    and not _GENERIC_HEAD_RE.match(text, e):
                continue  # "Calderbank Holdings": a longer proper name
        out.append((s, e, bool(m.group("weak"))))
    return out


def legal_name_intervals(text: str) -> list[tuple[int, int]]:
    """Spans of :func:`legal_name_spans`, without the strength."""
    return [(s, e) for s, e, _w in legal_name_spans(text)]


# ---------------------------------------------------------------------------
# 2. Irish and Scottish Gaelic surnames
# ---------------------------------------------------------------------------

# Irish surname particles (Ó / Ua "grandson of", Mac / Mag "son of"; women: Ní, Nic; married: Uí, Mhic, Bean Uí)
# and Scottish Gaelic Mac / Nic / Mhic (public grammar references: the Irish naming rules of An Caighdeán
# Oifigiúil, the Gaelic Orthographic Conventions). The name word after them may carry an initial mutation: t-
# prothesis ("tSealgair", "t-Sealgair"), h-prothesis ("hEadhra"), eclipsis ("bhFearghail", "nDálaigh", "mBeara"),
# lenition is a capital letter plus "h" ("Chathasaigh"). Inner words: the article "an" / "na", the Scottish Gaelic
# article "a'" before a lenited labial or velar (Gaelic Orthographic Conventions 2009: "Mac a' Phì") and "Giolla" /
# "Gille" ("servant of": "Mac Giolla Chríost", "Mac Gille Mhoire"). The plain Irish form "Mac" + an unmutated name
# word ("Mac Diarmada", "Mac Conmara") is the normal form of a man's surname (An Caighdeán Oifigiúil, surnames).
_ACC = "ÁÉÍÓÚáéíóúÀÈÌÒÙàèìòù"
_GA_NAME = r"(?:(?:bh|[tnhmgbd])-?)?[A-Z" + _ACC[:5] + _ACC[10:15] + r"][a-z" + _ACC[5:10] + _ACC[15:] + r"'’]+"
_GA_PART_PLAIN = r"Mac|Mag|Mc|Nic|Ua"
_GA_PART_ACC = r"Ó|Ní|Uí|Mhic|Bean[ \t]+Uí|Bean[ \t]+Mhic"
_GA_INNER = r"an|na|a['’]|Giolla|Ghiolla|Gille|Ghille"
_GA_FIRSTS = ("Ó", "Ní", "Uí", "Mhic", "Bean", "Mac", "Mag", "Mc", "Nic", "Ua")
_GA_RE = re.compile(
    r"(?<![\w'’\-])(?P<part>" + _GA_PART_ACC + r"|" + _GA_PART_PLAIN + r")"
    r"(?P<inner>(?:[ \t]+(?:" + _GA_INNER + r")){0,2})[ \t]+(?P<name>" + _GA_NAME + r")(?![\w'’])")
# Irish and Scottish Gaelic spelling: a lenited consonant (bh, ch, dh, fh, gh, mh, ph, sh, th) or a vowel digraph
# of the "broad with broad, slender with slender" rule (ai, ao, ea, ei, eo, ia, io, iu, oi, ua, ui). Without a name
# cue, a plain "Mac" counts only before a name word spelled this way ("Mac Suibhne", not "Mac Pro").
_GA_SPELLING_RE = re.compile(r"(?:[bcdfgmpst]h|a[io]|e[aio]|i[aou]|oi|u[ai])")
_GIVEN_BEFORE_RE = re.compile(r"([A-Z" + _ACC[:5] + r"][\w'’\-]*)[ \t]$")


_POSSESSIVE_TAIL_RE = re.compile(r"['’]s?$")
_GA_PARTICLE_WORDS = frozenset({"Mac", "Mag", "Mc", "Nic", "Ua", "Ó", "Ní", "Uí", "Mhic", "Bean"})


def gaelic_names(text: str) -> list[tuple[int, int]]:
    """PERSON spans of Gaelic surnames, with the given name right before them when it is a name word. A plain
    particle ("Mac", "Nic", "Mag", "Ua") before an unmutated name word needs a name cue: a first name of the lexicon
    or a title right before ("Donnchadh Mac Diarmada", "Mr Mac Conmara"), or a name word that is no English word of
    the lists ("Mac Suibhne"). "Mac charger", "Nic Cage" are not read here. Not before a company word."""
    b = _bundle()
    out: list[tuple[int, int]] = []
    for m in finditer_at(_GA_RE, text, _GA_FIRSTS):
        part, inner, name = m.group("part"), m.group("inner"), m.group("name")
        mutated = name[:1].islower() or (len(name) > 2 and name[1] == "h") or any(c in _ACC for c in name)
        inner_words = inner.split()
        plain = part in ("Mac", "Mag", "Mc", "Nic", "Ua")
        if not name[:1].isupper() and not re.match(r"(?:bh|[tnhmgbd])-?[A-Z" + _ACC[:5] + r"]", name):
            continue
        if name in _GA_PARTICLE_WORDS:
            continue  # "Mac Mac": a particle after a particle is no surname (repair of round 2, general B3)
        s, e = m.start(), m.end()
        tail = _POSSESSIVE_TAIL_RE.search(name)
        if tail is not None:  # "Ó Súilleabháin's car": the possessive is no part of the name
            e -= len(tail.group())
            name = name[:-len(tail.group())]
            if len(name) < 2:
                continue
        g = _GIVEN_BEFORE_RE.search(text, max(0, s - 40), s)
        cue_before = bool(g) and (fold_word(g.group(1)) in b.titles or (
            fold_word(g.group(1)) in b.all_first_names and fold_word(g.group(1)) not in b.stopwords))
        if inner_words and inner_words[-1] in ("an", "na", "a'", "a’") and not mutated and plain and not (
                cue_before and fold_word(g.group(1)) not in b.titles and not _english_word(fold_word(name), b)):
            # "Mac an Apple": after a plain particle the article comes before a mutated name only; repair of
            # round 2 (leaks S9): or before a name word after a given name of the lexicon ("Calum Mac an Aba")
            continue
        if plain and not inner_words and not mutated:
            low = fold_word(name)
            if part == "Mc" or len(name) < 4:
                if not cue_before:
                    continue
            elif not cue_before and (_english_word(low, b) or low in b.all_first_names
                                     or len(name) < 5 or not _GA_SPELLING_RE.search(low)):
                continue  # "Mac Pro", "Nic Cage", "Mac Donald" without a name cue
        if _company_after(text, e, b):
            continue
        m2 = _SECOND_SURNAME_RE.match(text, e)
        if m2 is not None and _second_surname(m2.group(1), b):
            if _company_after(text, m2.end(1), b):
                continue  # "Ó Ceallaigh Ruane Solicitors": the company rules take the firm
            e = m2.end(1)  # close-out of round 2 (N10): "Ó Ceallaigh Ruane, solicitors": a firm of two surnames
            tail2 = _POSSESSIVE_TAIL_RE.search(m2.group(1))
            if tail2 is not None:
                e -= len(tail2.group())
        if g and _given_like(g.group(1), b) and fold_word(g.group(1)) not in b.titles:
            s = g.start(1)
        out.append((s, e))
    return out


# Close-out of round 2 (N10): a second surname right after a Gaelic surname ("Ó Ceallaigh Ruane, solicitors"): one
# capitalised word in lower case after its capital, no English word, no given name, no place, no company word.
_SECOND_SURNAME_RE = re.compile(r"[ \t]([" + _UC + r"][" + _LC + r"'’\-]{2,30})(?![\w'’\-])")
_EU_COUNSEL_AFTER_RE = re.compile(
    r"[ \t]*,[ \t]*(?:acting[ \t]+as[ \t]+Agents?|lawyers?|avocats?|Rechtsanw[äa]lte?n?|abogad[oa]s?|avvocat[io]|"
    r"advocat(?:en|er)?|solicitors?|barristers?)\b|[ \t]+and[ \t]+[" + _UC + r"](?:-[A-Z])?[ \t]?\."
)


def _second_surname(word: str, b, *, eu_counsel: bool = False) -> bool:
    from . import en_cross_guard  # local: en_cross_guard imports locale

    low = fold_word(word)
    if _english_word(low, b) or en_cross_guard.dictionary_word(low) or low in b.org_suffixes or low in b.org_generic \
            or low in b.titles or low in b.roles or bool(lc.legal_form(word, b)):
        return False
    if eu_counsel:
        return True  # Iberian/EU double surname in a counsel/agent list ("M. Castanheira Lopes, acting as Agents")
    return low not in b.all_first_names and low not in b.places


# ---------------------------------------------------------------------------
# 3. Dotted initials
# ---------------------------------------------------------------------------

# Words after which a capital letter with a dot is a label, not an initial ("Schedule A. Smith", "Part B.").
_LETTER_LABELS = frozenset("""
    schedule part annex annexe appendix exhibit plan class tab option grade category phase type item section article
    paragraph para clause form rule box plot unit block flat note figure table chapter division series level room
    gate platform page row column stage list group team zone area sch app vitamin hepatitis model version vol
    volume track route war tier
    count subchapter subsection subtitle subpart subdivision subparagraph subclause title book canon amendment
    directive regulation order protocol recital proviso
""".split())
# Letters that are also Roman numerals: after a division word a numeral with a dot is a number ("Count V.").
_ROMAN_LETTERS = frozenset("IVXLCDM")
_INITIALS_NAME_RE = re.compile(
    # repair of round 2 (leaks S9): also a compound first name with a hyphen ("J.-M. Fauchard", "P.-A. Morel"),
    # kept strictly ASCII so _INITIAL_FIRSTS stays an exact stem filter for finditer_at.
    r"(?<![\w.\-'’])(?P<ini>(?:[A-Z]\.[ \t]?){1,3})"
    r"(?P<part>(?:(?:van|von|de|der|den|du|da|di|del|della|dos|das|ten|"
    r"ter|le|la|bin|ibn|al|ab|ap|ferch|verch|Ó|Ní|Nic|Mac|Mag|Uí|Mhic)[ \t]+){0,3})"
    r"(?P<sur>(?:Ma?c|O['’]|D['’])?[A-Z][\w'’]*(?:-[A-Z][\w'’]*)?)(?![\w'’\-]|\.\w)")
_INITIALS_NAME_EU_RE = re.compile(
    # 0.4.6 (Track 5): accented EU initials ("É. Ní Bhraonáin"), hyphenated compound initials
    # ("J.-M. Fauchard", "C.-M . Moisescu-Dobre"), and pre-tokenised space before dot ("K . Dorvane").
    r"(?<![\w.\-'’])(?P<ini>(?:[" + _UC + r"](?:\.-[" + _UC + r"])?[ \t]?\.[ \t]?){1,3})"
    r"(?P<part>(?:(?:van|von|de|der|den|du|da|di|del|della|dos|das|ten|"
    r"ter|le|la|bin|ibn|al|ab|ap|ferch|verch|Ó|Ní|Nic|Mac|Mag|Uí|Mhic)[ \t]+){0,3})"
    r"(?P<sur>(?:Ma?c|O['’]|D['’])?[" + _UC + r"][\w'’]*(?:-[" + _UC + r"][\w'’]*)?)(?![\w'’\-]|\.\w)")
_MIDDLE_RE = re.compile(
    r"(?<![\w.\-'’])(?P<given>[A-Z][a-z" + _ACC[5:10] + _ACC[15:] + r"]+(?:-[A-Z][a-z]+)?)[ \t]+(?P<ini>[A-Z]\.)[ \t]+"
    r"(?P<sur>(?:Ma?c|O['’])?[A-Z][\w'’]*(?:-[A-Z][\w'’]*)?)(?![\w'’\-]|\.\w)")
# Speed (repair of round 2, B1): the plain strings these patterns start with (``normalize.finditer_at``), and a
# cheap test for "a space, a capital with a dot, a space", without which _MIDDLE_RE cannot match.
_INITIAL_FIRSTS = tuple(c + "." for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_INITIAL_FIRSTS_EU = tuple(c + "." for c in "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞĀĂĄĆĈĊČĎĐĒĔĖĘĚĜĞĠĢĤĦĨĪĬĮİĲĴĶĹĻĽĿŁŃŅŇŊŌŎŐŒŔŖŘŚŜŞŠŢŤŦŨŪŬŮŰŲŴŶŸŹŻŽ")
_INITIAL_FIRSTS_SP = tuple(c + " ." for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_MIDDLE_GATE_RE = re.compile(r"[ \t][A-Z]\.[ \t]")
_WORD_BEFORE_RE = re.compile(r"([\w'’\-]+)[ \t]*$")
_LINE_START_RE = re.compile(r"(?:^|\n)[ \t>*\-•(]*$")
# An abbreviation with its dot right before the initials ("Fed. R.", "Cal. Civ."), titles left out; or the "surname"
# is itself cut by a dot and followed by more of a citation ("Bankr. P.", "Lab. Law §", "Civ. P. 23").
_ABBREV_BEFORE_RE = re.compile(r"(?<![\w.])(?!(?:Mr|Mrs|Ms|Mx|Dr|Prof|Rev|Hon|Sr|Jr|Capt|Lt|Sgt|Col|Gen|St)\.)"
                               r"[A-Z][a-z]{1,6}\.[ \t]*$")
# Courts are never a person (The Bluebook, tables T1 and T7: "the D.C. Circuit", "E.D. Tex.", "S.D.N.Y."; T10: the
# abbreviations of the states and of the court words). District letters before a court word, and a court word or a
# T10 abbreviation with its dot in the place of the surname, are a court.
COURT_WORDS = frozenset("""
    circuit circuits cir court courts ct cts district districts dist bankr bankruptcy tribunal tribunals tax fed supp
    app div comics world bar council chancery division
""".split())
_DISTRICT_LETTERS = frozenset({"D.C.", "E.D.", "W.D.", "N.D.", "S.D.", "M.D.", "C.D.", "D.", "N.Y.", "U.S."})
_T10_ABBREVS = frozenset("""
    ala alaska ariz ark cal colo conn del fla ga haw idaho ill ind iowa kan ky la me md mass mich minn miss mo mont
    neb nev ohio okla or pa tenn tex utah vt va wash wis wyo
""".split())
_ABBREV_AFTER_RE = re.compile(r"\.[ \t]*(?:[A-Z]\.|§|\d|(?:Law|Code|Rules?|Proc|Civ|Crim|Evid|App|Stat|Ann|Prac|Rem|"
                             r"Bankr|Exec|Lab|Ins|Fam|Gov|Penal|Bus|Prof|Corp|Fin|Tax)\b)")


# Round 3 (legal lane): the lower-case words that go on with a sentence ("According to", "Thereafter he", "Moreover,
# the"): after initials with their full stop, an ordinary word followed by one of them starts a new sentence.
# Fix of the round 3 review (L06): a comma, a semicolon, a colon or the end of the line after the word is no such sign
# (a surname ends there as often: "signed by R.Q. Thorn, the tenant", a signature line), and neither is a verb or a
# preposition that follows a name ("J. Sedge was arrested", "J. Sedge of Brackenmoor"). Only a word that hardly ever
# follows a surname is one: an article, a pronoun, "to".
_SENTENCE_GOES_ON_RE = re.compile(r"[ \t]+(?:to|the|he|she|it|they|a|an|there|this|these|his|her|its|their)[ \t]")
# A dictionary word with the ending of a past participle or of an abstract noun ("Corrected in this draft",
# "Pagination in this copy") is no surname: for it the wider signs hold (a function word, a colon, the line end).
_NO_SURNAME_ENDINGS = ("tion", "tions", "sion", "sions", "ment", "ments", "ness", "ship", "ism")
_WORD_GOES_ON_RE = re.compile(r"[ \t]*(?:;|:|\n|$|(?:to|the|of|that|he|she|it|they|in|on|at|a|an|as|there|this|these|his|"
                              r"her|its|their|was|were|is|are|had|has|not)[ \t])")


# Dotted abbreviations of States and of world bodies: before an ordinary word they are never the initials of a person
# ("U.S. Households", "U.K. Exports").
_STATE_LETTERS = frozenset({"U.S.", "U.K.", "E.U.", "U.N.", "U.S.A.", "U.A.E."})


def _sentence_after_initials(text: str, e: int, sur_low: str, b, letters: str = "") -> bool:
    """The "surname" after dotted initials is an ordinary English word that starts a new sentence: a word of the
    public dictionary, no surname-like common word and no first name, followed by an article, a pronoun or "to" (never
    by a comma or the end of the line alone: a surname stands there as often)."""
    if sur_low in b.common_words or sur_low in b.all_first_names or sur_low in b.surname_role:
        return False
    from . import en_cross_guard  # local: en_cross_guard imports locale

    if not en_cross_guard.dictionary_word(sur_low):
        return False
    if letters in _STATE_LETTERS or _SENTENCE_GOES_ON_RE.match(text, e) is not None:
        return True
    if len(sur_low) > 6 and (sur_low.endswith(_NO_SURNAME_ENDINGS) or sur_low.endswith("ed")
                             and not sur_low.endswith("eed")):
        return _WORD_GOES_ON_RE.match(text, e) is not None
    return False


_SECOND_SURNAME_RE = re.compile(r"[ \t]((?:Ma?c|O['’])?[" + _UC + r"][\w'’]*(?:-[" + _UC + r"][\w'’]*)?)(?![\w'’\-]|\.\w)")


def dotted_initial_names(text: str) -> list[tuple[int, int]]:
    """PERSON spans "T. W. Brennock", "K.L. Ormsby" (one to three dotted capitals, with or without spaces, then a
    surname) and "Chukwunonso V. Tarrant" (a given name, a middle initial, a surname). The surname must be a name word and
    no English word; the letters must not be a label ("Schedule A."), a legal form after a name ("..., P.A.") or the
    end of a list of codes."""
    b = _bundle()
    out: list[tuple[int, int]] = []
    use_eu = (not text.isascii()) or (" ." in text) or (".-" in text)
    if use_eu:
        firsts = _INITIAL_FIRSTS
        if not text.isascii():
            firsts = firsts + _INITIAL_FIRSTS_EU
        if " ." in text:
            firsts = firsts + _INITIAL_FIRSTS_SP
        matches = finditer_at(_INITIALS_NAME_EU_RE, text, firsts)
    else:
        matches = finditer_at(_INITIALS_NAME_RE, text, _INITIAL_FIRSTS)
    for m in matches:
        s, e = m.start(), m.end()
        letters = re.sub(r"[ \t]", "", m.group("ini"))
        if len(letters) == 2 and _LINE_START_RE.search(text, max(0, s - 12), s):
            continue  # "C. Remedies sought", "E. QUANTUM": a lettered heading or list item, not an initial
        if _ABBREV_BEFORE_RE.search(text, max(0, s - 12), s) or _ABBREV_AFTER_RE.match(text, e):
            continue  # "Fed. R. Civ. P.", "N.Y. Lab. Law": abbreviations of a citation (The Bluebook, table T6)
        wb = _WORD_BEFORE_RE.search(text, max(0, s - 30), s)
        if wb and (fold_word(wb.group(1)) in _LETTER_LABELS or wb.group(1).isdigit()):
            continue
        if len(letters) > 2 and lc.legal_form(letters, b) and (wb or re.search(r",[ \t]*$", text[max(0, s - 3):s])):
            continue  # "Hollins Ward, P.C. Boise": a legal form after a company
        if letters in ("I.",) and wb:
            continue  # the pronoun or a Roman numeral after a word
        sur = re.sub(r"['’]s$", "", m.group("sur"))
        sur_low = fold_word(sur)
        if sur_low in COURT_WORDS or (sur_low in _T10_ABBREVS and text[e:e + 1] == ".") \
                or (letters in _DISTRICT_LETTERS and (sur_low in _T10_ABBREVS or sur_low in COURT_WORDS)):
            continue  # "the D.C. Circuit's ruling", "E.D. Tex.": a court
        if not _surname_like(m.group("sur"), b, common_ok=True):
            continue
        if _sentence_after_initials(text, e, sur_low, b, letters):
            continue  # round 3 (legal): "three of them, including L.L. According to the report, ..."
        if s > 0 and text[s - 1] in "&/" and _sentence_after_initials(text, e, sur_low, b, "U.S."):
            continue  # "P&L. Coverage is ...", "R&D. Spending rose": the letter ends an abbreviation, and an
            # ordinary word (a dictionary word, no first name, no surname-like word) starts the next sentence
        if _company_after(text, e, b):
            continue
        # round 3 (legal) + 0.4.6 (Track 5): a second surname word ("A. Calot Esquivel", "M. Castanheira Lopes",
        # "M. Echeverría Lasa": Iberian/EU double surnames)
        nxt = _SECOND_SURNAME_RE.match(text, e)
        if nxt is not None and _second_surname(
                nxt.group(1), b, eu_counsel=_EU_COUNSEL_AFTER_RE.match(text, nxt.end()) is not None
        ) and not _company_after(text, nxt.end(), b):
            e = nxt.end()
        out.append((s, e))
    for m in (_MIDDLE_RE.finditer(text) if _MIDDLE_GATE_RE.search(text) else ()):
        given, sur = m.group("given"), m.group("sur")
        if not _given_like(given, b) or not _surname_like(sur, b):
            continue
        given_low = fold_word(given)
        if given_low in _LETTER_LABELS:
            continue
        if given_low not in b.all_first_names:
            from . import en_cross_guard  # local: en_cross_guard imports locale

            if en_cross_guard.dictionary_word(given_low):
                continue  # "Canon V. Diligence": an English word of the public dictionary is no given name
            if m.group("ini")[0] in _ROMAN_LETTERS and en_cross_guard.dictionary_word(
                    fold_word(re.sub(r"['’]s$", "", sur))):
                continue  # "Lemma V. Timekeepers": a Roman numeral, then an English word
        if _company_after(text, m.end(), b):
            continue
        out.append((m.start(), m.end()))
    return out


# ---------------------------------------------------------------------------
# 4. A name after a form label or a rank
# ---------------------------------------------------------------------------

# Labels of forms whose value is a person (signature blocks: "Print name", "Name (print)", "Name in block capitals";
# client intake and family forms: "Full name", "Forename(s)", "Surname", "Spouse", "Partner", "Children", "Next of
# kin", "Emergency contact", "Known as", "Maiden name"). The value follows a colon, dot leaders, underscores or a
# column gap, on the same line.
_FORM_LABEL_RE = re.compile(
    r"(?<![\w\-])(?P<label>(?i:print(?:ed)?[ \t]+name|name[ \t]*\((?:print(?:ed)?|block[ \t]+capitals)\)|"
    r"name[ \t]+in[ \t]+(?:full|block[ \t]+capitals)|full[ \t]+(?:legal[ \t]+)?name|legal[ \t]+name|"
    r"forenames?|first[ \t]+names?|given[ \t]+names?|middle[ \t]+names?|surname|family[ \t]+name|last[ \t]+name|"
    r"maiden[ \t]+name|known[ \t]+as|preferred[ \t]+name|spouse(?:[ \t]+name)?|husband|wife|civil[ \t]+partner|"
    r"children|child(?:[ \t]+name)?|son|daughter|next[ \t]+of[ \t]+kin|emergency[ \t]+contact|"
    r"name[ \t]+of[ \t]+(?:spouse|partner|child|children|witness|signatory|officer|notary|deputy)|"
    r"signatory|notary(?:[ \t]+public)?[ \t]+name))"
    r"[ \t]*(?:[:.](?:[ \t.]*)|_{3,}[ \t]*|[ \t]{2,}|\.{3,}[ \t]*)(?=[A-Z])")
# What may stand before a label: the line start (with a bullet or a form number), a "|" cell start or a column gap.
_LABEL_BEFORE_RE = re.compile(r"(?:^|\n|\||[ \t]{2})[ \t>*\-•]*(?:\d+(?:\.\d+)*[ \t]+)?$")
_ONE_WORD_LABELS = ("forename", "forenames", "first name", "first names", "given name", "given names",
                    "middle name", "middle names", "surname", "family name", "last name", "maiden name", "known as",
                    "preferred name", "children", "child", "child name", "son", "daughter")
_VALUE_WORD_RE = re.compile(r"[A-Z][\w'’]*(?:-[A-Z][\w'’]*)*\.?|(?:van|von|de|der|den|du|da|di|del|della|la|le|"
                            r"dos|das|ten|ter|bin|ibn|al|af|zu)(?=[ \t]+[A-Z])")
_VALUE_END_RE = re.compile(r"[ \t]{2}|[ \t]?(?:$|\n|\||\(|,|;|/|(?:and|&)[ \t]+(?=[A-Z]))")

# Police and sheriff ranks before a name (Police Regulations 2003, reg. 4 ranks: Constable, Sergeant, Inspector, Chief
# Inspector, Superintendent, Chief Superintendent, Commander, Chief Constable; the CID forms DC, DS, DI, DCI; US sheriff's and state police ranks: Deputy, Trooper,
# Marshal, Investigator). "Sergeant", "Officer" and "Detective" are titles of the English rules already.
_RANK_RE = re.compile(
    r"(?<![\w'’\-])(?:Deputy|Trooper|Inspector|Chief[ \t]+Inspector|Superintendent|Chief[ \t]+Superintendent|"
    r"Constable|Chief[ \t]+Constable|Commander|Sheriff|Undersheriff|"
    r"Marshal|Deputy[ \t]+Marshal|Investigator|Special[ \t]+Agent|Police[ \t]+Constable|Detective[ \t]+Constable|"
    r"Detective[ \t]+Sergeant|Detective[ \t]+Inspector|(?:PC|DC|PCSO)[ \t]+\d{2,5}|PC|DC|DS|DI|DCI|PCSO|Tpr\.?|"
    r"Insp\.?|Supt\.?|Dep\.?|"
    # round 3 (legal lane): the women's police forms of the older reports (WPC, WDC, WDS), the Isle of Man judges
    # (Deemster), police commissioners, and the ranks of the armed forces of the United Kingdom (Queen's
    # Regulations): Royal Air Force, Royal Navy and Army ranks of two words, and the single ranks that are no title
    # of the English rules
    r"WPC|WDC|WDS|WDI|DSI|DSU|Commissioner|(?:Acting[ \t]+)?Deemster|Squadron[ \t]+Leader|Flight[ \t]+Lieutenant|"
    r"Flying[ \t]+Officer|Pilot[ \t]+Officer|Wing[ \t]+Commander|Group[ \t]+Captain|Air[ \t]+Commodore|"
    r"Air[ \t]+Vice-Marshal|Air[ \t]+Marshal|Commodore|Brigadier|Lieutenant[ \t]+Colonel|Lieutenant[ \t]+Commander|"
    r"Rear[ \t]+Admiral|Vice[ \t]+Admiral|Warrant[ \t]+Officer|Lance[ \t]+Corporal|Lance[ \t]+Bombardier|Bombardier|"
    r"Gunner|Sapper|Fusilier|Rifleman|Guardsman|Able[ \t]+Seaman|Leading[ \t]+Seaman|Petty[ \t]+Officer|"
    r"Chief[ \t]+Petty[ \t]+Officer|Midshipman|Second[ \t]+Lieutenant|Sub-Lieutenant)"
    r"[ \t]+(?=[A-Z])")


_RANK_FIRSTS = ("Deputy", "Trooper", "Inspector", "Chief", "Superintendent", "Constable", "Commander", "Sheriff",
                "Undersheriff", "Marshal", "Investigator", "Special", "Police", "Detective", "PC", "DC", "DS", "DI",
                "Tpr", "Insp", "Supt", "Dep", "WPC", "WDC", "WDS", "WDI", "DSI", "DSU", "Commissioner", "Acting",
                "Deemster", "Squadron", "Flight", "Flying", "Pilot", "Wing", "Group", "Air", "Commodore", "Brigadier",
                "Lieutenant", "Rear", "Vice", "Warrant", "Lance", "Bombardier", "Gunner", "Sapper", "Fusilier",
                "Rifleman", "Guardsman", "Able", "Leading", "Petty", "Midshipman", "Second", "Sub-Lieutenant")
# The CID and uniformed short forms are also common abbreviations (personal computer, District of Columbia): after
# them a full name (a given name and a surname) is needed, or a collar number ("PC 4127 Venn": the
# number is part of the rank match, so the short-form check does not apply).
_CID_SHORT = frozenset({"PC", "DC", "DS", "DI", "DCI", "PCSO"})

# The rank words of the pattern above, lower case: never a given name before a surname ("Trooper <surname>").
RANK_WORDS = frozenset({"deputy", "trooper", "inspector", "superintendent", "marshal", "investigator", "constable",
                        "commander", "sheriff", "undersheriff", "commissioner", "deemster", "commodore", "brigadier",
                        "bombardier", "gunner", "sapper", "fusilier", "rifleman", "guardsman", "midshipman",
                        "wpc", "wdc", "wds", "wdi", "dsi", "dsu",
                        "pc", "dc", "ds", "di", "dci", "pcso", "tpr", "insp", "supt", "dep"})


def _value_words(text: str, pos: int, max_words: int) -> list[tuple[int, int, str]]:
    """Up to ``max_words`` name words from ``pos`` (capitalised words, hyphenated, with lower-case particles inside),
    up to the end of the value (line end, "|", "(", ",", ";", a column gap)."""
    words: list[tuple[int, int, str]] = []
    k = pos
    while len(words) < max_words:
        m = _VALUE_WORD_RE.match(text, k)
        if m is None:
            break
        words.append((m.start(), m.end(), m.group()))
        k = m.end()
        if _VALUE_END_RE.match(text, k):
            return words
        sp = re.match(r"[ \t]", text[k:k + 1])
        if not sp:
            break
        k += 1
    return words if _VALUE_END_RE.match(text, k) else []


def _person_value(words: list[str], b, *, one_word_ok: bool, after_rank: bool = False) -> bool:
    caps = [w.rstrip(".") for w in words if w[:1].isupper()]
    if not caps:
        return False
    for w in caps:
        low = fold_word(w)
        if lc.legal_form(w, b) or low in b.org_suffixes or low in b.org_generic or low in b.stopwords \
                or low in b.titles or low in b.months_days or low in b.roles or low in COURT_WORDS \
                or (low in LEGAL_DOC_NOUNS and low not in b.all_first_names):
            return False
    last = caps[-1]
    if len(caps) == 1:
        return one_word_ok and (_surname_like(last, b) if after_rank else _given_like(last, b))
    if not _surname_like(last, b):
        return False
    return all(_given_like(w, b) or _surname_like(w, b) or (after_rank and fold_word(w) in b.vocab)
               for w in caps[:-1])


_FORM_LABEL_SUBS = (
    "name", "known as", "spouse", "husband", "wife", "partner", "child", "son", "daughter",
    "kin", "emergency", "signatory", "notary",
)
_STAFF_GATE_RE = re.compile(r"[A-Z]{2}|[A-Z](?:Ma?c|O['’])[A-Z]")


def label_names(text: str) -> list[tuple[int, int]]:
    """PERSON spans of the value of a person form label."""
    low = text.lower()
    if not any(w in low for w in _FORM_LABEL_SUBS):
        return []
    b = _bundle()
    out: list[tuple[int, int]] = []
    for m in _FORM_LABEL_RE.finditer(text):
        if not _LABEL_BEFORE_RE.search(text, max(0, m.start() - 24), m.start()):
            continue
        label = " ".join(m.group("label").lower().split())
        words = _value_words(text, m.end(), 4)
        if not words:
            continue
        if not _person_value([w for _s, _e, w in words], b, one_word_ok=label in _ONE_WORD_LABELS):
            continue
        out.append((words[0][0], words[-1][1]))
        if label not in _LIST_LABELS:
            continue
        k = words[-1][1]
        for _ in range(8):  # "Children ..... Ann, Bea and Cy": the other names of a list label, same line
            j = _LIST_JOIN_RE.match(text, k)
            if j is None:
                break
            more = _value_words(text, j.end(), 4)
            if not more or not _person_value([w for _s, _e, w in more], b, one_word_ok=True):
                break
            out.append((more[0][0], more[-1][1]))
            k = more[-1][1]
    return out


# Labels whose value is often a list of people on one line ("Children: Ann, Bea and Cy").
_LIST_LABELS = frozenset({"children", "child", "son", "daughter", "next of kin"})
_LIST_JOIN_RE = re.compile(r"[ \t]*(?:,[ \t]*(?:and[ \t]+|&[ \t]*)?|[ \t]and[ \t]+|[ \t]*&[ \t]*)(?=[A-Z])")


def rank_names(text: str) -> list[tuple[int, int, int]]:
    """(rank start, name start, name end) of a name after a police or sheriff rank; the rank stays readable."""
    b = _bundle()
    out: list[tuple[int, int, int]] = []
    for m in finditer_at(_RANK_RE, text, _RANK_FIRSTS):
        words = []
        k = m.end()
        while len(words) < 3:
            w = re.match(r"[A-Z][\w'’]*(?:-[A-Z][\w'’]*)*", text[k:k + 60])
            if w is None:
                break
            words.append((k, k + w.end(), w.group()))
            k += w.end()
            if not re.match(r"[ \t][A-Z]", text[k:k + 2]):
                break
            k += 1
        while words and fold_word(words[-1][2]) in b.vocab and len(words) > 1:
            words.pop()  # "Deputy Quillon Report": the name ends before an English word
        if not words or _company_after(text, words[-1][1], b):
            continue
        if any(fold_word(re.sub(r"['’]s$", "", w)) in COURT_WORDS for _s, _e, w in words):
            continue  # "the DC Circuit", "DC Comics": a court or a company, not a rank and a name
        if m.group().strip() in _CID_SHORT and not (len(words) >= 2 and _given_like(words[0][2], b)):
            continue  # "PC", "DC", "DS", "DI", "DCI" are also common abbreviations: a full name must follow
        if _person_value([w for _s, _e, w in words], b, one_word_ok=True, after_rank=True):
            out.append((m.start(), words[0][0], words[-1][1]))
    return out


# ---------------------------------------------------------------------------
# 5. Initials of staff
# ---------------------------------------------------------------------------

# 2 to 4 capitals, or (repair of round 2, leaks S2) the initials of a "Mc", "Mac" or "O'" surname in mixed case
# ("FMcA", "DMacK", "JO'B": one or two capitals, the particle, one capital).
_GROUP = r"(?:[A-Z]{2,4}|[A-Z]{1,2}(?:Ma?c|O['’])[A-Z])"
_END_GROUP = r"(?![A-Za-z0-9])"
_SEP = r"[ \t]*(?::-?|[–—]|[ \t]-)[ \t]*"
# Slot labels whose value can only be a person (SRA and Law Society guidance on attendance notes and file records:
# who attended, who was present, apologies, who prepared, checked or approved the note; minutes conventions: "those
# present", "in attendance", "absent"; matter records: fee earner, supervising partner, matter handler; LEDES 1998B
# and 1998BI time entries: TIMEKEEPER_ID, TIMEKEEPER_NAME, timekeeper classification; document control: prepared,
# reviewed, approved, checked, typed, dictated by).
_PERSON_SLOTS = (
    r"attending|attendees?|attendance|in[ \t]+attendance|(?:those|also|persons?|people)[ \t]+present|present|absent|"
    r"apologies(?:[ \t]+(?:for[ \t]+absence|received))?|participants?|"
    r"(?:prepared|drafted|reviewed|approved|checked|typed|dictated|written|signed[ \t]+off|completed|amended|"
    r"updated|verified|witnessed|authori[sz]ed)[ \t]+by|(?:note|notes|minutes)[ \t]+(?:taken[ \t]+)?by|taken[ \t]+by|"
    r"responsible(?:[ \t]+(?:atty|attorney|partner|solicitor|lawyer|fee[ \t\-]?earner))?|"
    r"fee[ \t\-]?earners?(?:[ \t]+(?:initials|code|ref))?|"
    r"supervis(?:ing|or|ed[ \t]+by)(?:[ \t]+(?:partner|solicitor|attorney|lawyer|fee[ \t\-]?earner))?|"
    r"(?:billing|originating|relationship|client|matter|case|file)[ \t]+(?:partner|attorney|lawyer|handler|lead|owner)|"
    r"handler|time[ \t]?keepers?(?:[ \t]+(?:id|name|initials|code))?|tkpr|author|initials|typist|minute[ \t]+taker|"
    r"chair(?:ed[ \t]+by)?|"
    # repair of round 2 (leaks S2, general S2): the staff roles of a law firm as a label (SRA and CILEx titles; US
    # "attorney", "atty") and more record verbs of a file
    r"(?:(?:conducting|instructing|assistant|trainee|senior|junior|duty)[ \t]+)?(?:partner|solicitor|associate|"
    r"paralegal|trainee|counsel|secretary|clerk|assistant|lawyer|attorney|atty|caseworker|case[ \t]+worker)|"
    r"(?:(?:file|matter|case)[ \t]+)?(?:opened|run|entered|instructed|intake|handled|supervised)[ \t]+by|"
    r"checked|originator")
# Slot labels whose value may also be a department, a body or a placeholder ("From: HMRC", "cc: HR", "Owner: TBC").
_MIXED_SLOTS = (
    r"from|by|distribution|circulation|copy[ \t]+to|copies[ \t]+to|cc|bcc|owner|assigned[ \t]+to|"
    r"action(?:[ \t]+(?:by|owner))?|who|sent[ \t]+by|(?:hourly[ \t]+|billing[ \t]+|charge[ \t]+|charging[ \t]+)?rates?")
_SLOT_RE = re.compile(
    # repair of round 2 (leaks S2, S3): a slot may also start a sentence of the line or follow "/" or ";"
    r"(?im)(?:^[ \t>*\-•]*(?:\d{1,2}[.)][ \t]*)?|(?<=[.;/][ ]))(?:(?P<person>" + _PERSON_SLOTS + r")|(?P<mixed>" + _MIXED_SLOTS
    + r"))(?:" + _SEP + r"|(?<=by)[ \t]+(?=(?-i:" + _GROUP + r")" + _END_GROUP + r"))")
# Dates of file notes and time entries: dd/mm/yyyy, dd.mm.yy, d Month yyyy, d-Mon-yyyy, ISO 8601 yyyy-mm-dd, and the
# LEDES 1998B LINE_ITEM_DATE yyyymmdd.
_DATE = (r"(?:\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[ \t\-][A-Z][a-z]{2,8}\.?[ \t\-]\d{2,4}|\d{4}-\d{2}-\d{2}"
         r"|(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))")
_SLOT_ITEM_RE = re.compile(
    r"[ \t]*(" + _GROUP + r")" + _END_GROUP + r"(?:[ \t]*\(([^()\n]{0,60})\))?"
    r"(?:[ \t]+" + _DATE + r")?"
    r"(?:[ \t]*(?:[$£€][ \t]?|(?:USD|GBP|EUR)[ \t]?)\d[\d,]*(?:\.\d{1,2})?(?:[ \t]*(?:/|per)[ \t]*(?:h|hr|hour))?)?"
    # repair of round 2 (leaks S2): a full stop may close the value ("Fee earner: ZW.", "ZW (partner).")
    r"(?P<end>[ \t]*(?:[,;&/]|and(?=[ \t]))|\t|[ ]{2,}|[ \t]*$|\.(?=[ \t]*$|[ \t]+[A-Z])"
    r"|[ \t]+(?=(?:on|at|dated|re)[ \t]))")
# The words of a role in brackets after initials: staff roles of a law firm (SRA and CILEx titles, US firm titles).
_ROLE_IN_BRACKETS_RE = re.compile(
    r"(?i)\b(?:partner|associate|solicitor|trainee|paralegal|secretary|assistant|counsel|barrister|attorney|clerk|"
    r"fee[ \t\-]?earner|supervisor|consultant|legal[ \t]+executive|cilex|apprentice|note[ \t\-]?taker|notes?|"
    r"minutes|chair|intern|lawyer|advocate|director|manager|caseworker|case[ \t]+handler|junior|senior|nqs?)\b")
# Action lists: a heading ("Action points", "Action items", "Agreed actions", "Next steps", "To do"), then lines
# "- XX: task", "1. XX to <verb>", "XX - task", "XX and YY to <verb>". Read for the 15 lines under the heading.
_ACTION_HEAD_RE = re.compile(
    r"(?im)^[ \t>*#]*(?:actions?(?:[ \t]+(?:points|items|list|log|arising|required|agreed|plan))?|agreed[ \t]+actions|"
    r"outstanding[ \t]+actions|next[ \t]+steps|to[ \t\-]?do(?:[ \t]+list)?|follow[ \t\-]?ups?|tasks?)[ \t]*:?[ \t]*$")
_ACTION_ITEM_RE = re.compile(
    r"(?m)^[ \t]*(?:[-•*–]|\d{1,2}[.)]|\([a-z0-9]{1,3}\))?[ \t]*(" + _GROUP + r")" + _END_GROUP
    + r"(?:[ \t]*(?:[/&,]|and)[ \t]*(" + _GROUP + r")" + _END_GROUP + r")?[ \t]*(?::|[-–][ \t]|to[ \t]+[a-z])")
# Time ledger rows (LEDES 1998B / UTBMS time entries: date, timekeeper, task, hours, amount): a date, then the group
# in its own cell, then the task, and the row holds hours or an amount. Only under a header row that names the date
# and the timekeeper column ("Date | Fee earner | ...", "Date  Tkpr  Hours"), or under a time ledger heading ("Time
# entries", "Work in progress", "Professional services"): a bank statement ("Date  Type ...") has neither.
_LEDGER_RE = re.compile(r"(?m)^[ \t|]*" + _DATE + r"[ \t|]+(" + _GROUP + r")" + _END_GROUP + r"[ \t|]+(?=[A-Za-z0-9(])")
_ROW_FIGURE_RE = re.compile(r"\d+(?:\.\d{1,2})?[ \t]*(?:h|hrs?|hours?)\b|[£$€][ \t]?\d|\d+\.\d{1,2}(?:[ \t|]|$)")
_LEDGER_HEAD_RE = re.compile(
    r"(?im)^(?:(?=[^\n]*\bdate\b)(?=[^\n]*\b(?:fee[ \t\-]?earner|time[ \t]?keeper|tkpr|tk|initials|by|who|staff|"
    r"lawyer|attorney|fe)\b)[^\n]*|[ \t#*]*(?:time[ \t]+(?:entries|records?|ledger|sheets?|recorded|narratives?)|"
    r"time[ \t]?sheets?|work[ \t]+in[ \t]+progress|wip(?:[ \t]+(?:report|ledger|statement))?|"
    r"(?:billing|fee)[ \t]+(?:entries|narratives?|details)|professional[ \t]+(?:services|fees|charges))[ \t]*:?[ \t]*)$")
# A file note signed "XX dd/mm/yy" on its last line, or with the hours after it "XX dd/mm/yyyy (2.3 h)".
_SIGNED_RE = re.compile(r"(?m)^[ \t]*(" + _GROUP + r")[ \t]+" + _DATE + r"(?=[ \t]*(?:$|\())")
_HOURS_IN_RE = re.compile(r"\([^()\n]{0,40}\d[ \t]*(?:h|hrs?|hours?)\b")
# Hours per person "XX 1.5 h": inside brackets, or on a "Time:" / "Time spent:" / "Hours:" line of a file note.
_BRACKETS_RE = re.compile(r"\(([^()\n]{1,160})\)")
_TIME_LINE_RE = re.compile(r"(?im)^[ \t]*(?:time(?:[ \t]+(?:spent|recorded|engaged|taken))?|hours|units)[ \t]*:"
                           r"[^\n]{0,160}")
_HOURS_GROUP_RE = re.compile(r"(?<![\w&/.\-])(" + _GROUP + r")[ \t]+\d{1,2}(?:\.\d{1,2})?[ \t]*(?:h|hrs?|hours?)\b")
# The reference line of a business letter: author's initials / typist's initials (Gregg Reference Manual, letter
# parts; UK practice "ABC/def"), alone on a line or after "Our ref:" / "Your ref:" / "Ref:". A third part ("/0638")
# makes it a file reference: then the reference stays whole (a reference is masked whole or not at all) and the
# initials only count for their other uses in the text.
_LETTER_REF_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:our|your|my)[ \t]+)?(?:ref(?:erence)?\.?(?:[ \t]+no\.?)?[ \t]*:[ \t]*)?"
    r"(?-i:(" + _GROUP + r")[ \t]*/[ \t]*([a-z]{2,4}|" + _GROUP + r"))(?P<third>/[\w\-]{1,20}(?:/[\w\-]{1,20})?)?"
    r"[ \t]*$")
# Initials as the display name of an e-mail header: "From: qd <qd.surname@...>": the letters start the local part.
# Both parts are bounded (RFC 5321: a local part has at most 64 octets), so a long line costs linear time.
_HEADER_INI_RE = re.compile(r"(?im)^[ \t>]*(?:from|to|cc|reply-to)[ \t]*:[ \t]*[\"']?([a-z]{1,3}|[A-Z]{1,3})[\"']?"
                            r"[ \t]*<([a-z0-9]{1,64})[._\-]?[^\s<>@]{0,64}@")
# A sign-off of one to three capitals alone on a line, at the end of a message: the next non-empty line opens a
# quoted message ("-----Original Message-----", "From:", "On ... wrote:", "Sent from") or the text ends.
_SIGNOFF_RE = re.compile(r"(?m)^[ \t]*([A-Z](?:[.\-]?[A-Z]){0,2}\.?)[ \t]*$")
_NEXT_MESSAGE_RE = re.compile(r"[ \t]*(?:\r?\n[ \t]*)+(?:-{3,}|_{3,}|from[ \t]*:|on[ \t].{0,120}wrote|sent[ \t]+from|"
                              r">)", re.IGNORECASE)
# A verb or a joining word after initials used as a person in prose ("XX said", "XX and YY attended").
_PERSON_VERB_AFTER_RE = re.compile(
    r"[ \t]+(?:said|says|explained|mentioned|asked|advised|agreed|noted|confirmed|attended|attending|called|"
    r"spoke|met|reviewed|sent|emailed|e-mailed|telephoned|phoned|rang|took|went|gave|told|will|would|to[ \t]+[a-z]+|"
    r"has|had|is|was|also|then|did|does|wants|thinks|thought|suggested|recommended|raised|stated|reported|felt|"
    r"considered|queried|discussed|drafted|prepared|checked|left|joined|handled|signed|witnessed|dictated|"
    r"and[ \t]+(?:I|me)\b)(?![\w])")
_DETERMINER_BEFORE_RE = re.compile(r"(?i)(?:^|[^\w])(?:the|a|an|our|your|their|his|her|its|this|that|of|per|"
                                   r"via|from|under|in|at|by|for|with|to|re)[ \t]+$")

# Groups that are never staff initials, whatever the slot (unless a role in brackets follows them or they are the
# initials of a person named in the same file):
# - ISO 4217 currency codes (active list);
# - time zone abbreviations (IANA tz database abbreviations in English use);
# - UK bank statement payment type codes (the transaction type keys printed on UK current account statements);
# - placeholders and memo words (TBC, TBD, NB, PS, FYI, N/A);
# - hearing and appointment names of the Civil Procedure Rules and the Family Procedure Rules (CMC, CCMC, PTR, FDR,
#   FDA, FHDRA, DRA, IRH) and of US practice (TRO, MSJ);
# - compliance, tax and transaction terms of UK and US practice (AML, KYC, SDLT, VAT, NDA, SPA, TUPE ...);
# - UK and US public bodies that send letters to firms (HMRC, CPS, DWP, HMCTS, SRA, IRS, SEC, EEOC ...);
# - the country names written in capitals (UK, US, USA, EU, UAE).
_NOT_STAFF = frozenset("""
    aed afn all amd ang aoa ars aud awg azn bam bbd bdt bgn bhd bif bmd bnd bob brl bsd btn bwp byn bzd cad cdf chf
    clp cny cop crc cup cve czk djf dkk dop dzd egp ern etb eur fjd fkp gbp gel ghs gip gmd gnf gtq gyd hkd hnl htg huf
    idr ils inr iqd irr isk jmd jod jpy kes kgs khr kmf kpw krw kwd kyd kzt lak lbp lkr lrd lsl lyd mad mdl mga mkd mmk
    mnt mop mru mur mvr mwk mxn myr mzn nad ngn nio nok npr nzd omr pab pen pgk php pkr pln pyg qar ron rsd rub rwf sar
    sbd scr sdg sek sgd shp sle sll sos srd ssp stn svc syp szl thb tjs tmt tnd top try ttd twd tzs uah ugx usd uyu uzs
    ves vnd vuv wst xaf xcd xof xpf yer zar zmw zwl
    gmt bst utc est edt cst cdt mst mdt pst pdt akst akdt hst cet cest eet eest wet west ist aest aedt
    dd so tt bp cr dr atm pos bgc chq fpi fpo deb tfr vis dpc bac cpt otr sbt itl dep csh mae ddr
    tbc tbd tba all na nb ps fyi asap ok br kr ty thx re fw fwd cc bcc eta eod eow none nil
    cmc ccmc ptr fdr fda fhdra dra irh fcmh ph fh pth tro msj mtd
    aml kyc cdd edd pep sdlt lbtt ltt cgt iht vat paye nic nics nda spa apa sha tupe gdpr dpia dsar sar lpa poa utr
    nino ssp smp ein ssn itin dob tr
    hmrc cps dwp hmcts sra ico cma fca pra hse dvla dvsa ons nhs hmlr cica fos laa ehrc acas irs sec doj fbi dol eeoc
    nlrb ftc uscis dhs dmv epa osha cfpb fdic finra
    uk us usa eu un uae
""".split())
# Groups that may stand in a slot but never spread to the rest of the text: the country codes above and the US
# state codes (USPS).
_NEVER_SPREAD = frozenset("us uk usa eu un uae gb nz ni ie".split()) | lc._US_STATE_CODES


def _not_staff(g: str) -> bool:
    return g.lower() in _NOT_STAFF


def _slot_items(text: str, k: int, le: int, found: list) -> None:
    """The initials items of one slot line from ``k`` to ``le``: (group, start, role in brackets)."""
    while k < le:
        it = _SLOT_ITEM_RE.match(text, k, le)
        if it is None or it.end() == k:
            return
        found.append((it.group(1), it.start(1), it.group(2) or ""))
        end = it.group("end")
        k = it.end()
        if "\t" in end or "  " in end or not end.strip():
            return  # a column gap, the line end or "on <date>" closes the list of the slot


def _line_end(text: str, k: int) -> int:
    le = text.find("\n", k)
    return len(text) if le < 0 else le


_SLOT_FIRST_CHARS = frozenset("abcdefhijlmnoprstuvwABCDEFHIJLMNOPRSTUVW \t>*-\u20220123456789")
_HOURS_GATE_RE = re.compile(r"\d[ \t]*(?:h|hrs?|hours?)\b")


def _slot_matches(text: str) -> list:
    """The matches of ``_SLOT_RE.finditer(text)``, found faster (repair of round 2, B1): the pattern can only
    start at the start of a line or right after ". ", "; " or "/ ", so it is tried there only."""
    starts = {0}
    find = text.find
    for mark, off in (("\n", 1), (". ", 2), ("; ", 2), ("/ ", 2)):
        i = find(mark)
        while i >= 0:
            starts.add(i + off)
            i = find(mark, i + 1)
    out = []
    last = -1
    n = len(text)
    slot_match = _SLOT_RE.match
    first_ok = _SLOT_FIRST_CHARS
    for p in sorted(starts):
        if p < last or p >= n:
            continue
        if text[p] not in first_ok:
            continue
        m = slot_match(text, p)
        if m is not None:
            out.append(m)
            last = m.end() if m.end() > p else p + 1
    return out


def _staff_groups(text: str, low: Optional[str] = None) -> list[tuple[str, int, str, bool]]:
    """(group, start, source, strong) of every initials group found in a staff place of this text. ``source`` is
    "person" (a slot that only holds people), "mixed" (a slot that may hold a body), "ledger", "action", "signed",
    "hours" or "ref"; ``strong`` is True for a role in brackets ("XX (partner)") or a ledger timekeeper column."""
    out: list[tuple[str, int, str, bool]] = []
    if low is None:
        from . import detectors as det
        low = det.low_text(text)
    for m in _slot_matches(text):
        src = "person" if m.group("person") else "mixed"
        k = m.end()
        le = _line_end(text, k)
        items: list = []
        if text[k:le].strip():
            _slot_items(text, k, le, items)
        else:  # "Those present:" with one item per line under it: read up to 10 lines, up to a blank line
            pos = le + 1
            for _ in range(10):
                if pos >= len(text):
                    break
                le2 = _line_end(text, pos)
                line = text[pos:le2]
                if not line.strip():
                    break
                lead = re.match(r"[ \t>*\-•]*(?:\d{1,2}[.)][ \t]*)?", line).end()
                before = len(items)
                _slot_items(text, pos + lead, le2, items)
                if len(items) == before:
                    break
                pos = le2 + 1
        for g, s, role in items:
            out.append((g, s, src, bool(role and _ROLE_IN_BRACKETS_RE.search(role))))
    if any(w in low for w in ("action", "next", "to do", "to-do", "todo", "follow", "task")):
        for h in _ACTION_HEAD_RE.finditer(text):
            end = h.end()
            for _ in range(15):
                if end >= len(text):
                    break
                start = end + 1 if text[end] == "\n" else end
                line_end = _line_end(text, start)
                m = _ACTION_ITEM_RE.match(text, start, line_end)
                if m is not None:
                    out.append((m.group(1), m.start(1), "action", False))
                    if m.group(2):
                        out.append((m.group(2), m.start(2), "action", False))
                end = line_end
    heads = ([m.start() for m in _LEDGER_HEAD_RE.finditer(text)]
             if any(w in low for w in ("date", "time", "wip", "work", "billing", "fee", "professional")) else [])
    if heads:
        for m in _LEDGER_RE.finditer(text):
            i = bisect.bisect_right(heads, m.start()) - 1
            if i < 0 or text.count("\n", heads[i], m.start()) > 60:
                continue
            le = _line_end(text, m.end())
            if _ROW_FIGURE_RE.search(text, m.end(), le):
                out.append((m.group(1), m.start(1), "ledger", True))
    last_start = text.rstrip().rfind("\n") + 1  # the last non-empty line
    has_hours = "h" in text and _HOURS_GATE_RE.search(text) is not None
    signed_from = 0 if ("(" in text and has_hours) else last_start
    for m in _SIGNED_RE.finditer(text, signed_from):
        k = m.end()
        while k < len(text) and text[k] in " \t":
            k += 1
        if m.start() >= last_start or _HOURS_IN_RE.match(text, k):
            out.append((m.group(1), m.start(1), "signed", False))
    if has_hours:
        for rx, ok in ((_BRACKETS_RE, "(" in text),
                       (_TIME_LINE_RE, ":" in text and ("time" in low or "hours" in low or "units" in low))):
            if not ok:
                continue
            for zone in rx.finditer(text):
                if "h" not in text[zone.start():zone.end()]:
                    continue
                for m in _HOURS_GROUP_RE.finditer(text, zone.start(), zone.end()):
                    out.append((m.group(1), m.start(1), "hours", False))
    if "/" in text:
        pos = 0
        n_t = len(text)
        while pos < n_t:
            nl = text.find("\n", pos)
            end = n_t if nl < 0 else nl
            if end - pos <= 80 and "/" in text[pos:end]:
                m = _LETTER_REF_RE.match(text, pos, end)
                if m is not None:
                    third = bool(m.group("third"))
                    out.append((m.group(1), m.start(1), "ref_spread" if third else "ref", False))
                    if not third:
                        out.append((m.group(2), m.start(2), "ref", False))
            pos = end + 1
    return out


def staff_initials(text: str, abbrev: Callable[[str], bool],
                   no_spread: Callable[[str], bool] = lambda g: False,
                   known: Callable[[str], bool] = lambda g: False) -> list[tuple[int, int, str, bool]]:
    """Spans of staff initials: every group found in a staff place (a slot, an action list, a ledger column, a
    signed line, hours per person, a letter reference line), then its other uses in the text.

    Which groups count: a group of :data:`_NOT_STAFF` (a currency, a time zone, a bank payment code, a placeholder,
    a hearing name, a compliance term, a public body) counts only with a role in brackets or when it is the initials
    of a person of the file (``known``). A common abbreviation (``abbrev``: "HR", "IT", "PM") counts in a slot that
    only holds people ("Attending:", "Prepared by:"), in a ledger timekeeper column, with a role in brackets, or as
    the initials of a known person; never in a slot that may hold a body ("From:", "cc:", "Owner:"), an action list,
    a signed line or an hours note.

    Spread: a counted group then counts in the rest of the text, where a common abbreviation counts only as a person
    (before a verb, or joined to another staff group), never after a determiner. ``no_spread(g)``: the initials of
    two different known people stay in their slots. Also the initials display name of an e-mail header and a one to
    three letter sign-off before a quoted message. Each span comes with True when it stands in a staff place."""
    from . import detectors as det
    low_t = det.low_text(text)
    out: dict[tuple[int, int], tuple[str, bool]] = {}
    counted: set[str] = set()
    spread_only: set[str] = set()
    if _STAFF_GATE_RE.search(text):
        for g, s, src, strong in _staff_groups(text, low=low_t):
            if not (known(g) or strong):
                if _not_staff(g):
                    continue
                if abbrev(g) and src not in ("person", "ledger"):
                    continue
            counted.add(g)
            if src == "ref_spread":
                spread_only.add(g)
                continue
            out[(s, s + len(g))] = (g, True)
    caps = [g for g in counted if g.isupper() and g.lower() not in _NEVER_SPREAD and not no_spread(g)
            and (known(g) or not _not_staff(g))]
    if caps:
        alt = "|".join(sorted(caps, key=len, reverse=True))
        rx = re.compile(r"(?<![\w&/.\-])(" + alt + r")(?![\w&\-]|\.\w)")
        joined = re.compile(r"[ \t]*(?:,|and|&|/)[ \t]*(?:" + alt + r")(?![\w])")
        prev_join_rx = re.compile(r"(?:" + alt + r")[ \t]*(?:,|and|&|/)[ \t]*$")
        for m in rx.finditer(text):
            s, e, g = m.start(), m.end(), m.group(1)
            if (s, e) in out:
                continue
            ls = text.rfind("\n", 0, s) + 1
            le = _line_end(text, e)
            line = text[ls:le]
            if not any(c.islower() for c in line):
                continue  # a heading in capitals
            before = text[max(ls, s - 30):s]
            prev_join = prev_join_rx.search(before)
            person = bool(_PERSON_VERB_AFTER_RE.match(text, e) or joined.match(text, e) or prev_join)
            if _DETERMINER_BEFORE_RE.search(before):
                continue
            if abbrev(g) and not person:
                continue
            if not abbrev(g):
                pw = re.search(r"([A-Za-z]+)[^\w]*$", before)
                nw = re.match(r"[^\w\n]*([A-Za-z]+)", text[e:le])
                if (pw and pw.group(1).isupper() and len(pw.group(1)) > 1 and pw.group(1) not in counted) or \
                        (nw and nw.group(1).isupper() and len(nw.group(1)) > 1 and nw.group(1) not in counted):
                    continue  # a run of capitals: a code or a heading
            if g in spread_only and _LETTER_REF_RE.match(text, ls) and ls <= s < le:
                continue  # the reference itself stays whole
            out[(s, e)] = (g, False)
    if "<" in text and "@" in text:
        for m in _HEADER_INI_RE.finditer(text):
            ini, local = m.group(1), m.group(2)
            if local.lower().startswith(ini.lower()) and not (_not_staff(ini) and not known(ini)):
                out[(m.start(1), m.end(1))] = (ini, True)
    if any(s in text for s in ("---", "___", ">")) or any(s in low_t for s in ("from", "wrote", "sent")):
        pos = 0
        n_t = len(text)
        while pos < n_t:
            nl = text.find("\n", pos)
            end = n_t if nl < 0 else nl
            if 1 <= end - pos <= 16:
                m = _SIGNOFF_RE.match(text, pos, end)
                if m is not None:
                    s, e = m.start(1), m.end(1)
                    g = m.group(1)
                    letters = re.sub(r"[.\-]", "", g)
                    if not (len(letters) > 1 and not known(letters) and (_not_staff(letters) or abbrev(letters))):
                        prev_nl = text.rfind("\n", 0, max(0, m.start() - 1))
                        prev_line = text[prev_nl + 1:max(0, m.start() - 1)]
                        if prev_line.strip() and _NEXT_MESSAGE_RE.match(text, m.end()):
                            out[(s, e)] = (g, True)
            pos = end + 1
    return [(s, e, g, slot) for (s, e), (g, slot) in sorted(out.items())]


# ---------------------------------------------------------------------------
# 6. Short and informal names
# ---------------------------------------------------------------------------

_GIVEN_CAP_RE = re.compile(r"(?<![\w'’@./\-])([A-Z][a-z'’\-]{2,})(?![\w@\-]|['’][^\Ws]|\.\w)")
_GIVEN_NEXT_CAP_RE = re.compile(r"[ \t]+([A-Z][\w'’\-]*)")


def given_alone_mentions(text: str, givens: dict[str, object],
                         zones: list[tuple[int, int]] = ()) -> list[tuple[int, int, object]]:
    """The given name of a known person ("Zbyszek" of "Zbyszek Tarrant") used alone in the same text: capitalised anywhere,
    in lower case only inside an informal part (``zones``, sorted). Only a given name that is no English word and no
    first name the lexicon knows (those have their own rules), 3+ letters, not followed by another capitalised word
    (another person or a company)."""
    if not givens:
        return []
    if not zones and text.isascii() and all(g.isascii() and g[0].isupper() and g[1:].islower()
                                            and all(c.isalpha() or c in "'’-" for c in g) for g in givens):
        out = []
        for m in _GIVEN_CAP_RE.finditer(text):
            w = m.group(1)
            owner = givens.get(w)
            if owner is None:
                continue
            if _GIVEN_NEXT_CAP_RE.match(text, m.end()):
                continue
            out.append((m.start(), m.end(), owner))
        return out
    by_low = {g.lower(): g for g in givens}
    alt = "|".join(re.escape(g) for g in sorted(by_low, key=len, reverse=True))
    rx = re.compile(r"(?i)(?<![\w'’@./\-])(" + alt + r")(?![\w@\-]|['’][^\Ws]|\.\w)")
    starts = [z[0] for z in zones]
    out = []
    for m in rx.finditer(text):
        word = m.group(1)
        g = by_low[word.lower()]
        if word != g:
            if word != word.lower():
                continue  # a name in capitals or a mixed form: not read here
            k = bisect.bisect_right(starts, m.start()) - 1
            if k < 0 or not (zones[k][0] <= m.start() and m.end() <= zones[k][1]):
                continue
        nxt = _GIVEN_NEXT_CAP_RE.match(text, m.end())
        if nxt:
            continue
        out.append((m.start(), m.end(), givens[g]))
    return out


# Verbs of speaking to or about someone that a name follows in a chat ("told Rusty", "please tell hazel", "ask
# drew"): the object position of a person (frequent English verbs of communication).
ADDRESS_VERB_BEFORE_RE = re.compile(
    r"(?i)(?:^|[^\w])(?:tell|told|ask|asked|call|called|ring|rang|phone|phoned|text|texted|email|emailed|e-mail|"
    r"thank|thanks|remind|reminded|ping|pinged|message|messaged|meet|met|cc|cc'd|copy|copied)[ \t]+$")
_ADDRESS_VERB_AT_RE = re.compile(
    r"(?i)(?<![\w])(?:tell|told|ask|asked|call|called|ring|rang|phone|phoned|text|texted|email|emailed|e-mail|"
    r"thank|thanks|remind|reminded|ping|pinged|message|messaged|meet|met|cc|cc'd|copy|copied)[ \t]+")
_ADDRESS_VERB_STEMS = ("tell", "told", "ask", "call", "ring", "rang", "phone", "text", "email", "e-mail",
                       "thank", "remind", "ping", "message", "meet", "met", "cc", "cop")
_ADDR_NAME_AT_RE = re.compile(r"([a-z][a-z'’\-]{2,})(?![\w@\-]|['’]\w|\.\w)")


def addressed_first_names(text: str, persons: list) -> list[tuple[int, int, object]]:
    """The first name of a known person (``en_people.Person``) written in lower case right after a verb of address
    ("please tell hazel", "ask hazel"): English writes a common word there only as a name, so this holds outside a
    chat too. Function words and months are never read here."""
    b = _bundle()
    owners: dict[str, list] = {}
    for p in persons:
        if p.firsts and p.surname and len(p.firsts[0]) >= 3 and p.firsts[0] in b.all_first_names \
                and p.firsts[0] not in b.stopwords and p.firsts[0] not in b.months_days:
            owners.setdefault(p.firsts[0], []).append(p)
    if not owners:
        return []
    out = []
    if all(f.isascii() and f.islower() and all(c.isalpha() or c in "'’-" for c in f) for f in owners):
        from . import detectors as det
        for vm in det.scan_at_stems(_ADDRESS_VERB_AT_RE, text, _ADDRESS_VERB_STEMS):
            nm = _ADDR_NAME_AT_RE.match(text, vm.end())
            if nm is None:
                continue
            tok = nm.group(1)
            lst = owners.get(tok)
            if lst is not None:
                out.append((nm.start(1), nm.end(1), lst[0] if len({q.key for q in lst}) == 1 else None))
        return out
    alt = "|".join(re.escape(f) for f in sorted(owners, key=len, reverse=True))
    rx = re.compile(r"(?<![\w'’@./\-])(" + alt + r")(?![\w@\-]|['’]\w|\.\w)")
    for m in rx.finditer(text):
        if not ADDRESS_VERB_BEFORE_RE.search(text, max(0, m.start() - 20), m.start()):
            continue
        lst = owners[m.group(1)]
        out.append((m.start(), m.end(), lst[0] if len({q.key for q in lst}) == 1 else None))
    return out


_SUBJECT_VERB_AFTER_RE = re.compile(
    r"[ \t]+(?:is|was|says|said|thinks|thought|wants|wanted|told|asked|called|rang|gets|got|has|had|will|can|"
    r"could|would|knows|knew|feels|felt|went|came|saw)\b")
_SURNAME_CUE_AFTER_RE = re.compile(
    r"[ \t]*(?:,|[-–]|$|\n)|[ \t]+(?:from|at|of|here|said|says|called|rang|emailed|texted|told|asked|wants|is|was|"
    r"has|had|will)\b")


@lru_cache(maxsize=1)
def chat_first_names() -> frozenset:
    """First names of the lexicon that can be read in a chat: no function word, month, title or greeting."""
    b = _bundle()
    return frozenset(b.all_first_names - b.stopwords - b.months_days - b.titles - b.greetings)


def casual_extra_names(text: str, zones_of: Callable[[str], list[tuple[int, int]]],
                       first_names: frozenset, is_english: Callable[[str], bool]) -> list[tuple[int, int]]:
    """Names in the informal parts of a text (``zones_of``: the chat paragraphs of ``en_people``):

    - a capitalised first name of the lexicon that is also an English word ("Rusty", "Hazel") inside a sentence,
      after a verb of address ("told Rusty") or before a verb of which it is the subject (", Rusty is"); a word
      that starts a sentence or is followed by another capitalised word is left as it is;
    - a lower-case first name followed by a lower-case word that is no English word ("hi all - dave
      kettlewick from the depot"), with a cue after the pair (a comma, "from", "at", a verb).
    """
    zones = zones_of(text)
    if not zones:
        return []
    out: list[tuple[int, int]] = []
    word_rx = re.compile(r"(?<![\w'’@./\-])([A-Za-z][a-z]{2,})(?![\w@\-]|['’]\w|\.\w)")
    for zs, ze in zones:
        for m in word_rx.finditer(text, zs, ze):
            w = m.group(1)
            low = w.lower()
            if low not in first_names:
                continue
            s, e = m.start(1), m.end(1)
            before = text[max(zs, s - 30):s]
            if w[0].isupper():
                if not is_english(low) or lc._starts_sentence(text, s):
                    continue
                if re.match(r"[ \t]+[A-Z]", text[e:e + 2]):
                    continue
                if _DETERMINER_BEFORE_RE.search(before):
                    continue
                if ADDRESS_VERB_BEFORE_RE.search(before) or (
                        re.search(r",[ \t]*$", before) and _SUBJECT_VERB_AFTER_RE.match(text, e)):
                    out.append((s, e))
                continue
            nm2 = re.match(r"[ \t]+([a-z][a-z'’]{2,})(?![\w\-@.])", text[e:e + 40])
            if nm2 is None or is_english(nm2.group(1)) or nm2.group(1) in first_names:
                continue
            if re.search(r"(?:ing|ed|ly|s|tion|ment|ness|er|est)$", nm2.group(1)):
                continue
            e2 = e + nm2.end()
            if not _SURNAME_CUE_AFTER_RE.match(text, e2):
                continue
            if _DETERMINER_BEFORE_RE.search(before):
                continue
            out.append((s, e2))
    return out


_SUBJECT_LINE_RE = re.compile(r"(?im)^[ \t>]*(?:subject|re)[ \t]*:[ \t]*(?:(?:re|fwd?|fw)[ \t]*:[ \t]*)*")
_SLASH_PAIR_RE = re.compile(
    r"(?<![\w'’\-/])([A-Z][\w'’]*(?:-[A-Z][\w'’]*)*)[ \t]*/[ \t]*([A-Z][\w'’]*(?:-[A-Z][\w'’]*)*)(?![\w'’\-/])")


def slash_pair_names(text: str, is_person: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """In a "Subject:" line, the parties of a family or private matter are written "Surname / Surname". When one side
    is a person of this text (``is_person``), the other side is a person too if it is surname-shaped."""
    b = _bundle()
    out: list[tuple[int, int]] = []
    for sm in _SUBJECT_LINE_RE.finditer(text):
        le = text.find("\n", sm.end())
        le = len(text) if le < 0 else le
        for m in _SLASH_PAIR_RE.finditer(text, sm.end(), le):
            for side, other in ((1, 2), (2, 1)):
                if is_person(m.start(other), m.end(other)) and _surname_like(m.group(side), b, first_ok=False) \
                        and not _company_after(text, m.end(side), b):
                    out.append((m.start(side), m.end(side)))
    return out


def merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted spans with exact duplicates removed (overlaps are left to the masker's resolution)."""
    return sorted(set(spans))


def covered_by(spans: list[tuple[int, int]]) -> Callable[[int, int], bool]:
    """A test "``[s, e)`` lies inside one of ``spans``" by binary search (spans sorted by start)."""
    spans = sorted(spans)
    starts = [a for a, _b in spans]
    best: list[int] = []
    m = -1
    for _a, z in spans:
        m = max(m, z)
        best.append(m)

    def inside(s: int, e: int) -> bool:
        i = bisect.bisect_right(starts, s)
        return i > 0 and best[i - 1] >= e

    return inside


def optional_owner(owners: dict[str, list], g: str) -> Optional[object]:
    lst = owners.get(g)
    return lst[0] if lst and len(lst) == 1 else None
