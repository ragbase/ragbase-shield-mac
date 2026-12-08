"""v0.4.5 (English only): more forms of the people a dossier already knows.

The masker calls these functions only for a text read as English (``Masker._detect``, ``lang == "en"``); French
text never reaches them. Each function takes the known people of the dossier (stored entities and the names the
rules found in this text) and returns spans; the masker gives each span the code of its person.

1. :func:`names_before_surname`: a capitalised word right before the surname of a known person is a given name
   of the same family ("Orsolwen Treloar" when "Ivor Treloar" is known). General property of English names:
   given name(s) then surname.
2. :func:`initials_mentions`: the initials of a known person ("Fee earner: HQ", "12/10/2026  HQ  0.4") in an
   initials context: after a label of a law-firm record (fee earner, author, supervisor, timekeeper...), in a cell
   of a time or billing line (a date before, hours or a rate after), declared in brackets right after the name of
   that person, or as in :func:`masker._initials_context`. A common abbreviation ("US", "EU", "SA") needs a label
   or the own-name bracket. Inside one text, a group that stood once in such a context is that person in the rest
   of the text too, unless it is a common English abbreviation.
3. :func:`lowercase_mentions`: the first name of a known person typed in lower case in an informal message ("hi
   wilhelmina", "fergal said"): a paragraph that starts in lower case, a "Subject:" line in lower case, or the display
   name of an e-mail header ("From: fergal <...>").

All patterns are linear: plain alternations of literal words, no nested quantifiers. Every check around a match
reads a bounded window (at most a few hundred characters), so a very long line costs linear time.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable, Optional

from . import en_cross_guard as _cg
from . import locale as lc
from . import names as nm
from .en_people_r2 import LEGAL_DOC_NOUNS as _LEGAL_DOC_NOUNS, RANK_WORDS as _RANK_WORDS
from .normalize import fold_word


@dataclass
class Person:
    """A known person: its value and the object the masker links a mention to (an Entity or a pending find)."""
    value: str
    owner: object
    stored: bool                      # an entity of the store (preferred over a find of this text)
    firsts: tuple = ()                # folded given names
    surname: tuple = ()               # surname words as written
    key: str = ""                     # who the person is: the folded surname, or the first name of a one-word person
    extra: dict = field(default_factory=dict)


@lru_cache(maxsize=4096)
def _parse(value: str) -> tuple[tuple, tuple, str]:
    """Folded given names, surname words and key of a person value (cached: a dossier repeats its people)."""
    b = lc.bundle("en")
    firsts, surname = nm.split_person(value)
    words = re.findall(r"[^\W\d_][\w'’\-]*", value)
    if not firsts and len(words) == 1 and fold_word(words[0]) in b.all_first_names:
        return (fold_word(words[0]),), (), fold_word(words[0])
    return tuple(fold_word(f) for f in firsts), tuple(surname), nm.surname_key(value) or ""


def people(items: Iterable[tuple[str, object, bool]]) -> list[Person]:
    """Known people from ``(value, owner, stored)`` triples."""
    out: list[Person] = []
    for value, owner, stored in items:
        value = " ".join(str(value).split())
        if not value:
            continue
        firsts, surname, key = _parse(value)
        out.append(Person(value, owner, stored, firsts, surname, key))
    return out


def _pick(cands: list[Person]) -> Optional[Person]:
    """The one person behind a form: people with a surname win over one-word people; two different surnames
    are never guessed; a stored entity wins over a find of this text."""
    full = [p for p in cands if p.surname]
    pool = full or cands
    if not pool:
        return None
    keys = sorted({p.key for p in pool}, key=len)
    if len(keys) > 1 and not all(_one_edit(keys[0], k) for k in keys[1:]):
        return None
    return sorted(pool, key=lambda p: (not p.stored, -len(p.value)))[0]


def _one_edit(a: str, b: str) -> bool:
    """Two surname keys of 6+ letters one typing error apart ("tremayne", "tremaine"): one person, as the
    masker's own typo rule reads them (R1, CL-06)."""
    if a == b:
        return True
    if min(len(a), len(b)) < 6 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


# ---------------------------------------------------------------------------
# 1. A given name before a known surname
# ---------------------------------------------------------------------------

_MORPH_RE = re.compile(r"(?:ing|ed|ly|ment|ness|tion|sion|ance|ence|ity|ous|ive|able|ible)$")
_ORG_AFTER_RE = re.compile(r"[ \t]*(?:&|\+|and[ \t]+[A-Z])")


def _surname_kind(words: tuple, b: lc.Bundle) -> str:
    """"strong": a surname that is no English word ("Treloar"); "word": a surname that is also an English word of
    the lists ("Smith", "Holt", "Brown"); "dict" (close-out of round 2, N1): a word of the public dictionary only
    ("Tier", "Lead", or a rare word that is also a real surname); "": never used for this rule (too short, a
    function, calendar, legal, role or company word)."""
    toks = [fold_word(w) for w in words]
    sig = [t for t in toks if t not in lc._PARTICLES_EN]
    if not sig or sum(len(re.sub(r"[^a-z]", "", t)) for t in sig) < 4:
        return ""
    if any(t in b.stopwords or t in b.months_days or t in b.legal_terms or t in b.roles or t in b.org_generic
           or t in b.org_suffixes for t in sig):
        return ""
    if any(t in b.vocab or t in b.common_words or t in b.places for t in sig):
        return "word"
    if any(_cg.dictionary_word(t) for t in sig):
        return "dict"  # close-out of round 2 (N1): an ordinary word of the public dictionary only ("Tier", "Lead")
    return "strong"


def _surname_ok(words: tuple, b: lc.Bundle) -> bool:
    return _surname_kind(words, b) == "strong"


def _english_word(low: str, b: lc.Bundle) -> bool:
    """An English word of the Shield lists (first names left out)."""
    return low in b.vocab or low in b.common_words or low in b.stopwords or low in b.months_days \
        or low in b.places or low in b.legal_terms or low in b.roles


def given_word_ok(word: str, b: lc.Bundle) -> bool:
    """A capitalised word (or a word in capitals) that can be a given name before a surname: a name word of the
    English rules, not a dictionary word of English (unless it is a first name), not shaped like an English word
    ("-ing", "-ed", "-ly", "-tion"...) unless it is a first name."""
    core = word.rstrip(".")
    letters = sum(c.isalpha() for c in core)
    if letters < 3 or not core[:1].isupper() or "." in core:
        return False
    form = core[:1] + core[1:].lower() if core.isupper() else core
    low = fold_word(form)
    first = low in b.all_first_names
    if not lc.is_name_word(form, b, allow_common=False, allow_place=False):
        return False
    if lc.dictionary_word(low, "en") and not first:
        return False
    if low in b.months_days or low in b.stopwords:
        return False
    if low in lc._CITE_SIGNALS and not first:
        return False  # merge 0.4.5: a citation signal ("Compare", "Accord", "Contra"; The Bluebook rule 1.2)
    if (low in _LEGAL_DOC_NOUNS or low in _RANK_WORDS) and not first:
        return False  # r2: a noun of legal documents ("Codicil") or a police rank ("Trooper"), never a given name
    return first or not _MORPH_RE.search(low)


def _given_before_word_surname(text: str, s: int, word: str, b: lc.Bundle) -> bool:
    """The word before a known surname that is also an English word ("Smith", "Holt"): a stricter test, because
    "Mark Smith as absent" or "Hill" after a heading word read as text. A first name of the lexicon that is no
    English word ("Niamh Holt") is accepted anywhere. A first name that is also an English word ("Grace Holt")
    and a capitalised word the lists do not know ("Fionnghuala Holt") are accepted only inside a sentence, where
    English capitalises them only as a name."""
    form = word[:1] + word[1:].lower() if word.isupper() else word
    low = fold_word(form)
    if low in b.all_first_names and not _english_word(low, b):
        return True
    if lc._starts_sentence(text, s):
        return False
    if low in b.all_first_names:
        return low not in b.stopwords and low not in b.months_days
    # close-out of round 2 (N1): nor an ordinary word of the public dictionary ("the Express Lane", "Deluxe Tier"):
    # two ordinary words are no given name and surname
    return not lc.dictionary_word(low, "en") and not _cg.dictionary_word(low)


# Prepositions that follow the object of a verb ("Loop Mehta into the call", "Base Mehta on the figures", "Trails
# Mehta by 3 points"). "of", "for" and "and" are left out: "Ann Mehta of Leeds", "Ann Mehta for the claimant".
_VERB_OBJECT_PREP_RE = re.compile(
    r"[ \t]+(?:into|onto|on|in|by|to|with|about|through|over|across|up|out|off|down|back|from|at|under|around)"
    r"(?![\w'’\-])")


_COLON_BEFORE_RE = re.compile(r":[ \t]*$")  # "Next step: Loop Mehta in": a clause starts after a colon


def _verb_at_sentence_start(text: str, word: str, e: int, b: lc.Bundle, lower_seen: dict) -> bool:
    """A capitalised word that starts a sentence before a known surname reads as a verb, not a given name, when it
    is no first name of the lists and either the same text writes it in lower case (English capitalises a given
    name everywhere) or a preposition follows the surname (verb, object, preposition)."""
    form = word[:1] + word[1:].lower() if word.isupper() else word
    low = fold_word(form)
    if low in b.all_first_names:
        return False
    if _VERB_OBJECT_PREP_RE.match(text, e):
        return True
    got = lower_seen.get(low)
    if got is None:
        wl = word.lower()
        runs = lower_seen.get(_RUNS_KEY)
        if runs is None:
            runs = lower_seen[_RUNS_KEY] = frozenset(_RUN_RE.findall(text))
        got = lower_seen[low] = wl in runs and _prose_word_in(text, wl, lower_seen)
    return got


def _text_prose_words(text: str, lower_seen: dict) -> frozenset:
    """The prose words of ``text`` (see :func:`_prose_words`), read once per text and kept in ``lower_seen``: a
    word of prose only, never a part of an e-mail address, a handle, a file name or a web address; r2 (people): nor
    a word of an informal message, where people write names in lower case ("then zbyszek rang")."""
    words = lower_seen.get(_PROSE_WORDS_KEY)
    if words is None:
        zones = lower_seen.get("\0zones")
        if zones is None:
            zones = lower_seen["\0zones"] = _casual_zones(text)
        # B4 (0.4.5, robust): read all the prose words of the text in one pass, outside the informal zones
        words = lower_seen[_PROSE_WORDS_KEY] = _prose_words(text, zones)
    return words


def _ordinary_given(word: str, b: lc.Bundle) -> bool:
    """Close-out of round 2 (N1): ``word`` is an ordinary English word (Shield lists or public dictionary) that is
    no first name of the lists."""
    form = word[:1] + word[1:].lower() if word.isupper() else word
    low = fold_word(form)
    return low not in b.all_first_names and (lc.dictionary_word(low, "en") or _cg.dictionary_word(low))


def _ordinary_in_prose(text: str, word: str, b: lc.Bundle, lower_seen: dict) -> bool:
    """Close-out of round 2 (N1): ``word`` (capitalised, before a known surname) is an ordinary word of the public
    dictionary, no first name of the lists, and the same text writes it in lower case as a word of prose. English
    capitalises a given name everywhere, so such a word is the ordinary word ("the base rate ... Base Mehta")."""
    form = word[:1] + word[1:].lower() if word.isupper() else word
    low = fold_word(form)
    if low in b.all_first_names or not _cg.dictionary_word(low):
        return False
    wl = word.lower()
    # speed (repair of round 2, B1): the prose words are a part of the word runs of the text, and the runs are read
    # in one C pass; the slow pass over every run happens only for a word the text really writes in lower case
    runs = lower_seen.get(_RUNS_KEY)
    if runs is None:
        runs = lower_seen[_RUNS_KEY] = frozenset(_RUN_RE.findall(text))
    return wl in runs and _prose_word_in(text, wl, lower_seen)


_PROSE_WORDS_KEY = "\0prose words"
_RUNS_KEY = "\0word runs"
_RUN_RE = re.compile(r"[\w'’\-]+")


def _prose_words(text: str, zones: Optional[list] = None) -> frozenset:
    """Every word of ``text`` written as a word of prose: a whole run of word letters (with ' and -) that is never
    a part of an e-mail address, a handle, a file name or a web address (no ".", "@" or "/" before it, no "@" or
    "/" after it, no "." and a letter after it). B4 (0.4.5): one pass over the text gives the same answer as the
    one search per word of :func:`_verb_at_sentence_start`. Merge of round 2: a run that starts inside one of
    ``zones`` (the informal parts of the text, sorted, see :func:`_casual_zones`) is left out."""
    out = set()
    n = len(text)
    zones = zones or []
    zi = 0
    for m in _RUN_RE.finditer(text):
        s, e = m.span()
        while zi < len(zones) and zones[zi][1] <= s:
            zi += 1
        inside = False
        j = zi
        while j < len(zones) and zones[j][0] <= s:  # zones are sorted by start; a Subject zone may sit in a paragraph
            if s < zones[j][1]:
                inside = True
                break
            j += 1
        if inside:
            continue
        if s and text[s - 1] in ".@/":
            continue
        if e < n and (text[e] in "@/" or (text[e] == "." and e + 1 < n and _WORD_CHAR_RE.match(text, e + 1))):
            continue
        out.add(m.group())
    return frozenset(out)


_WORD_CHAR_RE = re.compile(r"\w")
_RUN_CHAR_RE = re.compile(r"[\w'’\-]")
_ONE_WORD_KEY = "\0one word"
_ONE_WORD_MAX = 8  # after that many different words the one pass over the whole text is cheaper


def _prose_word_in(text: str, wl: str, lower_seen: dict) -> bool:
    """``wl`` is one of the prose words of ``text`` (same answer as ``wl in _prose_words(text, zones)``). Speed
    (repair of round 2, B1): the first few words are searched one by one (a plain string search); a text that asks
    for many words gets the one pass of :func:`_text_prose_words`."""
    words = lower_seen.get(_PROSE_WORDS_KEY)
    if words is not None:
        return wl in words
    memo = lower_seen.get(_ONE_WORD_KEY)
    if memo is None:
        memo = lower_seen[_ONE_WORD_KEY] = {}
    got = memo.get(wl)
    if got is not None:
        return got
    if len(memo) >= _ONE_WORD_MAX or not wl:
        return wl in _text_prose_words(text, lower_seen)
    zones = lower_seen.get("\0zones")
    if zones is None:
        zones = lower_seen["\0zones"] = _casual_zones(text)
    n, k = len(text), len(wl)
    found = False
    pos = text.find(wl)
    while pos >= 0:
        s, e = pos, pos + k
        pos = text.find(wl, pos + 1)
        if (s and _RUN_CHAR_RE.match(text, s - 1)) or (e < n and _RUN_CHAR_RE.match(text, e)):
            continue  # not a whole run of word letters
        if any(a <= s < z for a, z in zones):
            continue
        if s and text[s - 1] in ".@/":
            continue
        if e < n and (text[e] in "@/" or (text[e] == "." and e + 1 < n and _WORD_CHAR_RE.match(text, e + 1))):
            continue
        found = True
        break
    memo[wl] = found
    return found


_WORD_BEFORE_RE = re.compile(r"([^\W\d_][\w'’\-]*)[ \t]+$")
_SIMPLE_SUR_RE = re.compile(r"[\w'’\-]+")
_COLUMN_GAP_RE = re.compile(r"\t|[ ]{2}")  # r2: the gap between two table cells, never inside a name
_WORD_BEFORE_WINDOW = 120  # a longer "word" is no given name
_NOT_BEFORE_WORD_RE = re.compile(r"[\w'’\-.@/]")


def names_before_surname(text: str, persons: list[Person], *, blocked: Callable[[int, int], bool],
                         covered: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """Spans "Given Surname" where ``Surname`` is the surname of a known person and ``Given`` passes
    :func:`given_word_ok`. ``blocked(s, e)``: the span touches protected text or a company; ``covered(s, e)``: a
    person span already covers it. The surname is matched as written, or in capitals for a name in capitals."""
    b = lc.bundle("en")
    forms: dict[str, str] = {}
    for p in persons:
        kind = _surname_kind(p.surname, b) if p.surname else ""
        if kind:
            s = " ".join(p.surname)
            for f in (s, s.upper()):
                if forms.get(f) != "strong":
                    forms[f] = kind
    if not forms:
        return []
    firsts = "".join(sorted({f[0] for f in forms}))
    if all(_SIMPLE_SUR_RE.fullmatch(f) for f in forms):
        # 0.4.6 speed: every surname is a single word token, so scan tokens once and check membership in O(1)
        tok_rx = re.compile(r"(?<=[ \t])([" + re.escape(firsts) + r"][\w'’\-]*)(?!@)")
        matches = (m for m in tok_rx.finditer(text) if m.group(1) in forms)
    else:
        alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
        rx = re.compile(r"(?<=[ \t])(?=[" + re.escape(firsts) + r"])(" + alt + r")(?![\w'’\-@])")
        matches = rx.finditer(text)
    out: list[tuple[int, int]] = []
    lower_seen: dict = {}  # folded word -> bool, or the prose words of the text (see _verb_at_sentence_start)
    last = 0
    for m in matches:
        w0 = max(last, m.start() - _WORD_BEFORE_WINDOW)
        wm = _WORD_BEFORE_RE.search(text, w0, m.start())
        if wm is None or (wm.start() > 0 and _NOT_BEFORE_WORD_RE.match(text, wm.start() - 1)):
            continue
        last = m.end()
        word = wm.group(1)
        s, e = wm.start(1), m.end()
        sur = m.group(1)
        if word.isupper() != sur.isupper() or (not word.isupper() and sur.isupper()):
            continue
        if not given_word_ok(word, b):
            continue
        if _COLUMN_GAP_RE.search(text, wm.end(1), m.start()):
            continue  # r2: a tab or 2+ spaces: two cells of a table ("Deponents to Affidavit   Surname"), not one name
        if (lc._starts_sentence(text, s) or _COLON_BEFORE_RE.search(text, max(0, s - 6), s)) \
                and _verb_at_sentence_start(text, word, e, b, lower_seen):
            continue  # "Loop Mehta into the call", "Trails Mehta by 3 points": a verb that starts the sentence
        if _ordinary_in_prose(text, word, b, lower_seen):
            continue  # close-out of round 2 (N1): "the base rate ... Base Mehta": an ordinary word, not a given name
        if forms.get(sur) == "word" and not _given_before_word_surname(text, s, word, b):
            continue
        if forms.get(sur) == "dict" and _ordinary_given(word, b):
            continue  # close-out of round 2 (N1): "Deluxe Tier", "Depot Lead": two ordinary words
        after = text[e:e + 40]
        if _ORG_AFTER_RE.match(after):
            continue  # "Quenby Treloar & Co": a firm name
        nxt = re.match(r"[ \t]+([A-Z][\w.]*)", after)
        if nxt and (lc.legal_form(nxt.group(1), b) or fold_word(nxt.group(1).rstrip(".")) in b.org_suffixes):
            continue  # "Treloar Hedges", "Treloar LLP": a company
        if covered(s, e) or blocked(s, e):
            continue
        out.append((s, e))
    return out


# ---------------------------------------------------------------------------
# 2. Initials of a known person
# ---------------------------------------------------------------------------

# Labels of law-firm records and time recording after which initials name a person (SRA and Law Society practice
# notes on attendance notes and file records, LEDES and UTBMS time-entry fields: timekeeper, fee earner), with an
# optional role noun ("Supervising partner:"), the "taken by" / "noted by" lines of an attendance note and the copy
# lines of a memo ("cc:", "copy to:"). The label words are case-free; the initials before the last group stay in
# capitals. Searched only in the 120 characters before a group (see ``_WINDOW``), and every part of the tail starts
# with a different character, so the search is linear.
_INI_LABEL_RE = re.compile(
    r"(?<![\w\-])(?i:fee[ \-]?earners?|authors?|supervisors?|supervising|prepared[ \t]+by|requested[ \t]+by|"
    r"approved[ \t]+by|reviewed[ \t]+by|checked[ \t]+by|drafted[ \t]+by|dictated[ \t]+by|typed[ \t]+by|"
    r"handled[ \t]+by|taken[ \t]+by|noted[ \t]+by|note[ \t]+by|recorded[ \t]+by|"
    r"matter[ \t]+(?:handler|partner|owner)|handler|initials|timekeepers?|"
    r"responsible[ \t]+(?:attorney|partner|solicitor|lawyer|person)|billing[ \t]+(?:attorney|partner)|"
    r"(?:attending|instructing)[ \t]+(?:solicitor|lawyer)|staff|typist|cc|bcc|cop(?:y|ies)[ \t]+to|"
    r"(?:hourly[ \t]+|billing[ \t]+)?rates?)"
    r"(?:[ \t]+(?i:partner|solicitor|associate|attorney|lawyer|counsel|paralegal|fee[ \-]?earner))?"
    r"[ \t]*(?:[:.\-–][ \t]*)?(?:[A-Z]{2,4}[ \t]*[/,&][ \t]*)*$")
_DATE_BEFORE_RE = re.compile(r"(?:^|[ \t|])\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}[ \t|]+$")
_DATE_AFTER_RE = re.compile(r"[ \t|]+\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}(?!\d)")
_HOURS_AFTER_RE = re.compile(r"[ \t|]+\d{1,3}(?:[.,]\d{1,2})?[ \t]*(?:h|hrs?|hours?)?(?:[ \t|]|$)")
_RATE_AFTER_RE = re.compile(r"[ \t|]*[$£€][ \t]?\d")
# A cell or column start in a time sheet or a bill: the start of the line, a tab, a "|" or 2+ spaces before the
# group. A rate, hours or a date after the group count only there, never in a sentence ("the US $5 million claim").
_COLUMN_BEFORE_RE = re.compile(r"(?:^|\t|\||[ ]{2})[ \t]*$")
_WINDOW = 120      # characters read before and after a group: every check is local, so long lines stay linear
_BASE_WINDOW = 400  # characters given to the shared initials rule of the masker (its checks read the line)
# Abbreviations of English legal and business text that are never propagated as initials (a direct context is
# still needed for them): country and state codes, post-nominals, offices, courts, common business terms.
_COMMON_ABBREV = frozenset("""
    us uk eu un usa uae it ai hr pr ip vat kc qc pc mp jp llp ltd plc inc llc ceo cfo coo cto gp nhs dob id tv ps nb
    am pm ok ny la dc ca et eat ftt cpr pd sra ico dpa dx po adr rta pi cc bcc re fw fwd att attn na tbc tba asap faq
    eea wip cv qb kb ch sc hl hhj dj lj mr mrs ms dr st no co uksc ewca ewhc oj ag sa nv bv ab ad bc ce hq hm
""".split())


def _abbrev(group: str, b: lc.Bundle) -> bool:
    low = group.lower()
    return low in _COMMON_ABBREV or low in b.acronyms or low in b.stopwords or low in lc._US_STATE_CODES \
        or low in b.titles or bool(lc.legal_form(group, b))


class _Lines:
    """Line bounds of a text by binary search over its line breaks, and a cached "has a lower-case letter" per
    line: each line is read once, however many groups it holds."""

    def __init__(self, text: str):
        self.text = text
        self.nl = [m.start() for m in re.finditer("\n", text)]
        self._lower: dict[int, bool] = {}

    def bounds(self, pos: int) -> tuple[int, int, int]:
        i = bisect.bisect_left(self.nl, pos)
        ls = self.nl[i - 1] + 1 if i > 0 else 0
        le = self.nl[i] if i < len(self.nl) else len(self.text)
        return i, ls, le

    def has_lower(self, i: int, ls: int, le: int) -> bool:
        got = self._lower.get(i)
        if got is None:
            got = self._lower[i] = any(c.islower() for c in self.text[ls:le])
        return got


def _own_name_before(before: str, owners: list["Person"]) -> bool:
    """``before`` ends with the name of one of ``owners`` (the full value or the surname, as written or in
    capitals) and an opening bracket: "Imelda Quarrie (IQ)" declares the initials of that person."""
    for p in owners:
        forms = {p.value}
        if p.surname:
            forms.add(" ".join(p.surname))
        for f in list(forms):
            forms.add(f.upper())
        for f in forms:
            if len(f.split()) <= 4 and re.search(r"(?<![\w'’\-])" + re.escape(f) + r"[ \t]*\([ \t]*$", before):
                return True
    return False


# Close-out of round 2 (P2 of LOST_VS_BASE.md): "(XX)" after a status, a date or a lower-case word. The word (or
# the last character) before the opening bracket; the bracket must open right before the group.
_BRACKET_OPEN_RE = re.compile(r"\([ \t]*$")
_WORD_BEFORE_BRACKET_RE = re.compile(r"([^\W_][\w'’\-]*)?([^\w\s(]*)[ \t]*\([ \t]*$")
_ACRONYM_WORDS_RE = re.compile(r"[^\W\d_][\w'’\-]*")
_ACRONYM_SKIP = frozenset({"of", "and", "the", "for", "to", "in", "on", "at", "by", "&", "a", "an"})


def _spells(group: str, before: str) -> bool:
    """The words right before the bracket give ``group`` by their first letters ("share purchase agreement
    (SPA)", "Data Protection Officer (DPO)"): an acronym that the text defines, not initials. Small words of a
    title ("of", "and", "the") may be left out, as English acronyms do."""
    words = _ACRONYM_WORDS_RE.findall(before[-200:])
    want = group.lower()
    j = len(want) - 1  # the next letter to find, read from the end of the group
    i = len(words) - 1
    while i >= 0 and j >= 0:
        w = words[i].lower()
        if w[0] == want[j]:
            j -= 1
        elif w not in _ACRONYM_SKIP:
            return False
        i -= 1
    return j < 0


def _bracket_initials(text: str, ls: int, le: int, s: int, e: int, before: str, owners: list["Person"],
                      abbrev: bool) -> bool:
    """``text[s:e]`` is in brackets after a status, a date or a lower-case word ("on_hold (DP)", "cleared
    2026-02-05 (DP)", "4 March 2026 (DP)"): the initials of the person who did it, as 0.4.4 read them. Not after a
    capitalised word (the label of a defined term: "the Escrow Letter (RK)") and not when the words before spell the
    group (an acronym the text defines). A common abbreviation ("DO", "CR", "US") counts only when the same line
    holds the full name or the surname of a person whose initials it is (a row of a table or a log)."""
    if not _BRACKET_OPEN_RE.search(before):
        return False
    m = _WORD_BEFORE_BRACKET_RE.search(before)
    if m is None:
        return False
    word = m.group(1) or ""
    if word[:1].isupper() and not any(c.isdigit() for c in word):
        return False  # "the Share Purchase Agreement (SPA)", "The Escrow Letter (RK)": a defined term's label
    if _spells(text[s:e], before[:m.start(2)]):
        return False
    if not abbrev:
        return True
    line = text[ls:le]
    for p in owners:
        for f in (p.value, " ".join(p.surname or ())):
            if f and len(f) >= 3 and re.search(r"(?<![\w'’\-])" + re.escape(f) + r"(?![\w'’\-])", line):
                return True
    return False


def _initials_context(text: str, lines: _Lines, s: int, e: int, owners: list["Person"], abbrev: bool) -> bool:
    """``text[s:e]`` (a group of capitals) stands in an initials context: after a record label, declared in
    brackets right after the name of its own person, or (not for a common abbreviation) in a time or billing line:
    a date before it, or hours, a rate or a date after it when the group starts a cell (line start, tab, "|", 2+
    spaces). Reads at most ``_WINDOW`` characters on each side."""
    _i, ls, le = lines.bounds(s)
    w0 = max(ls, s - _WINDOW)
    if _INI_LABEL_RE.search(text, w0, s):
        return True
    before, after = text[w0:s], text[e:min(le, e + _WINDOW)]
    if re.match(r"[ \t]*\)", after) and _own_name_before(before, owners):
        return True
    if re.match(r"[ \t]*\)", after) and _bracket_initials(text, ls, le, s, e, before, owners, abbrev):
        return True
    date_before = bool(_DATE_BEFORE_RE.search(before))
    if abbrev:
        # "US", "EU", "AN": only a label, an own-name bracket, or a whole time-entry row (a date column before the
        # group and hours or a rate after it: the LEDES / UTBMS row "date, timekeeper, hours, rate") makes them
        # initials
        return date_before and bool(_HOURS_AFTER_RE.match(after) or _RATE_AFTER_RE.match(after))
    if date_before:
        return True
    if _COLUMN_BEFORE_RE.search(before) and (_DATE_AFTER_RE.match(after) or _HOURS_AFTER_RE.match(after)
                                             or _RATE_AFTER_RE.match(after)):
        return True
    return False


def _base_context(base_context: Callable[[str, int, int], bool], text: str, lines: _Lines, s: int, e: int) -> bool:
    """The shared initials rule of the masker on a window of the line around the group (it reads the whole
    line; on a very long line, only the ``_BASE_WINDOW`` characters on each side)."""
    _i, ls, le = lines.bounds(s)
    if re.search(r"\([ \t]*$", text[max(ls, s - 4):s]):
        return False  # "(XX)": a defined term as often as initials; only the own-name bracket counts (above)
    w0, w1 = max(ls, s - _BASE_WINDOW), min(le, e + _BASE_WINDOW)
    return base_context(text[w0:w1], s - w0, e - w0)


_CAPS_RUN_RE = re.compile(r"[A-Z]{2,}")


def initials_mentions(text: str, persons: list[Person], *,
                      base_context: Callable[[str, int, int], bool]) -> list[tuple[int, int, Optional[Person]]]:
    """Mentions of the initials (2 to 4 capitals) of a known person (None: of two different people, never
    guessed), in an initials context
    (:func:`_initials_context` or ``base_context``, the shared rule of the masker); then the other mentions of the
    same group in this text, outside an all-capital line and between words that are not in capitals, unless the
    group is a common abbreviation."""
    b = lc.bundle("en")
    owners: dict[str, list[Person]] = {}
    for p in persons:
        if not p.surname or not p.firsts:
            continue
        for g in nm._initials_groups(p.value):
            if 2 <= len(g) <= 4:
                owners.setdefault("".join(g).upper(), []).append(p)
    pick = {g: _pick(ps) for g, ps in owners.items()}  # None: two different people (the masker mints a code)
    if not pick:
        return []
    abbrev = {g: _abbrev(g, b) for g in pick}
    lines = _Lines(text)
    alt = "|".join(sorted(pick, key=len, reverse=True))
    rx = re.compile(r"(?<![\w&/.\-])(" + alt + r")(?![\w&\-]|\.\w)")
    if all(g.isascii() for g in pick):
        # speed (repair of round 2, B1): a match is a whole run of capitals (no word character before or after), so
        # one pass over the runs of capitals finds the places; the pattern confirms each
        hits = []
        for cm in _CAPS_RUN_RE.finditer(text):
            if cm.group() in pick:
                m = rx.match(text, cm.start())
                if m is not None:
                    hits.append((m.start(), m.end(), m.group()))
    else:
        hits = [(m.start(), m.end(), m.group()) for m in rx.finditer(text)]
    sure: set[str] = set()
    out: list[tuple[int, int, Optional[Person]]] = []
    rest = []
    for s, e, g in hits:
        if _initials_context(text, lines, s, e, owners[g], abbrev[g]) \
                or (not abbrev[g] and _base_context(base_context, text, lines, s, e)):
            sure.add(g)
            out.append((s, e, pick[g]))
        else:
            rest.append((s, e, g))
    for s, e, g in rest:
        if g not in sure or abbrev[g] or pick[g] is None:
            continue
        i, ls, le = lines.bounds(s)
        if not lines.has_lower(i, ls, le):
            continue  # a heading in capitals
        prev = re.search(r"([^\W\d_]+)[^\w]*$", text[max(ls, s - _WINDOW):s])
        nxt = re.match(r"[^\w]*([^\W\d_]+)", text[e:min(le, e + _WINDOW)])
        if (prev and prev.group(1).isupper() and len(prev.group(1)) > 1 and prev.group(1) not in sure) or \
                (nxt and nxt.group(1).isupper() and len(nxt.group(1)) > 1 and nxt.group(1) not in pick):
            continue  # a run of capitals: a code or a heading
        out.append((s, e, pick[g]))
    return out


# ---------------------------------------------------------------------------
# 3. A known first name in lower case in an informal message
# ---------------------------------------------------------------------------

_HEADER_NAME_RE = re.compile(r"(?i)[ \t>]*(?:from|to|cc|bcc|reply-to|sender)[ \t]*:[ \t]*")
_SUBJECT_RE = re.compile(r"(?im)^[ \t>]*(?:subject|re)[ \t]*:[ \t]*(?:(?:re|fwd?|fw)[ \t]*:[ \t]*)*")
# Cues that a lower-case word that is also an English word ("drew", "miles", "rose") is a name in a chat: a
# greeting or a copy line right before it, or an "@"; the first word of its line followed by "," "-" or ":" (it
# addresses the person); a sign-off alone at the end of its line after a sentence end.
_LC_AT_BEFORE_RE = re.compile(r"@[ \t]*$")
# Frequent English verbs right after a name used as the subject of a sentence ("rose gets sick", "drew rang"),
# added to the masker's list ``_EN_SUBJECT_VERB_RE`` (third person and past forms of the most frequent English verbs)
_LC_SUBJECT_VERB_RE = re.compile(
    r"[ \t]+(?:gets|got|goes|went|comes|came|rang|rings|knows|knew|feels|felt|seems|seemed|loves|hates|likes|liked|"
    r"sends|sent|sees|saw|makes|made|takes|took|gives|gave|says|said|is|was|has|had|does|did|will|would|can|could|"
    r"isn['’]t|wasn['’]t|doesn['’]t|didn['’]t|won['’]t|can['’]t|wants|wanted|needs|needed|thinks|thought)\b")
_LC_VOCATIVE_AFTER_RE = re.compile(r"[ \t]*[,:\-–]")
_LC_LINE_START_RE = re.compile(r"(?:^|\n)[ \t>]*$")
_LC_SIGNOFF_BEFORE_RE = re.compile(r"(?:^|\n|[.?!,])[ \t>]*$")
_LC_SIGNOFF_AFTER_RE = re.compile(r"[ \t!.]*(?:\n|$)")


_LAST_ZONES: list = [None]  # (text, zones) of the last text; emptied by ``masker.drop_text_caches``


def _casual_zones(text: str) -> list[tuple[int, int]]:
    """:func:`_casual_zones_impl`, read once per text object (speed, repair of round 2: four callers per mask
    call). The callers only read the list."""
    got = _LAST_ZONES[0]
    if got is not None and got[0] is text:
        return got[1]
    zones = _casual_zones_impl(text)
    _LAST_ZONES[0] = (text, zones)
    return zones


def _casual_zones_impl(text: str) -> list[tuple[int, int]]:
    """Parts of ``text`` written informally: a paragraph (lines between blank lines) whose first line starts with
    a lower-case letter, after any quote marks; the value of a "Subject:" line that starts in lower case."""
    zones: list[tuple[int, int]] = []
    pos, start, first = 0, -1, ""
    for line in text.splitlines(keepends=True):
        if line.strip(" \t\r\n>"):
            if start < 0:
                start, first = pos, line.lstrip(" \t>")
        elif start >= 0:
            if first[:1].islower():
                zones.append((start, pos))
            start = -1
        pos += len(line)
    if start >= 0 and first[:1].islower():
        zones.append((start, pos))
    for m in _SUBJECT_RE.finditer(text):
        le = text.find("\n", m.end())
        le = len(text) if le < 0 else le
        if text[m.end():m.end() + 1].islower():
            zones.append((m.end(), le))
    return sorted(zones)


def _in_zones(zones: list[tuple[int, int]], starts: list[int], s: int, e: int) -> bool:
    """``[s, e)`` lies inside one of ``zones`` (sorted by start; paragraph zones never overlap each other and a
    subject zone lies inside one line, so the zone that starts last before ``s`` and the one before it decide)."""
    k = bisect.bisect_right(starts, s) - 1
    for j in (k, k - 1):
        if 0 <= j < len(zones) and zones[j][0] <= s and e <= zones[j][1]:
            return True
    return False


def _header_display_name(text: str, s: int, e: int) -> bool:
    """``text[s:e]`` is the display name of an e-mail header ("From: fergal <f.q@example.test>", also in quotes:
    'From: "fergal" <...>'). Only a header line whose name starts in its first 200 characters."""
    ls = text.rfind("\n", max(0, s - 201), s)
    if ls < 0 and s > 200:
        return False
    ls += 1
    head = _HEADER_NAME_RE.match(text, ls)
    if head is None or not re.fullmatch(r"[\w'’\- \t\"“]*", text[head.end():s]):
        return False
    return bool(re.match(r"[\w'’\- \t]*[\"”]?[ \t]*<[^<>\s]+@", text[e:e + 120]))


def _chat_cue(text: str, s: int, e: int, salute: "re.Pattern[str]", subject_verb: "re.Pattern[str]") -> bool:
    """A lower-case known first name that is also an English word reads as the person only with a cue."""
    before = text[max(0, s - 40):s]
    if salute.search(before) or _LC_AT_BEFORE_RE.search(before):
        return True
    if _LC_LINE_START_RE.search(before) and _LC_VOCATIVE_AFTER_RE.match(text, e):
        return True
    if subject_verb.match(text, e) or _LC_SUBJECT_VERB_RE.match(text, e):
        return True
    return bool(_LC_SIGNOFF_BEFORE_RE.search(before) and _LC_SIGNOFF_AFTER_RE.match(text, e))


def lowercase_mentions(text: str, persons: list[Person], *,
                       common_ok: Callable[[str, int, int, str], bool],
                       is_common: Callable[[str], bool]) -> list[tuple[int, int, Optional[Person]]]:
    """Known first names (3+ letters, also the diminutives of the nickname table) written in lower case in an
    informal part of the text, or as the display name of an e-mail header. A first name that is also an English
    word ("rose", "drew", "miles") must read as a name there: the masker's chat rule (``common_ok``) and a chat
    cue (a greeting before it, a vocative, a verb after it, a sign-off); a function word ("will", "may") and a
    chat abbreviation never count. None as the person: the first name of two different known people (the masker
    gives the mention its own code, never one of theirs)."""
    from .masker import _EN_SUBJECT_VERB_RE  # the masker imports this module: read at call time

    b = lc.bundle("en")
    salute = lc.salute_before_re("en")
    owners: dict[str, list[tuple[Person, bool]]] = {}
    for p in persons:
        if not p.firsts:
            continue
        f = p.firsts[0]
        if "-" in f or len(f) < 3:
            continue
        # merge 0.4.5: only a real given name of the first-name lists. A capital word that a rule took as the first
        # word of a person ("Loop Christine Adeyemi", "I'll ...") is not a name in lower case: without this, every
        # "loop" or "i'll" of a large dossier became that person.
        if f not in b.all_first_names or "'" in f or "\u2019" in f:
            continue
        owners.setdefault(f, []).append((p, True))
        for short in b.nicknames.get(f, ()):
            if len(short) >= 3:
                owners.setdefault(short, []).append((p, False))
    pick: dict[str, Optional[Person]] = {}
    for tok, lst in owners.items():
        if tok in b.stopwords or tok in b.months_days or tok in b.greetings or tok in b.titles:
            continue
        exact = [p for p, ex in lst if ex]
        alone = [p for p in exact if not p.surname and fold_word(p.value) == tok]
        if alone:
            # "jonah" in lower case is the person "Jonah" of this dossier when "Jonah" alone has its own code: one
            # name, one code (S3 of the review)
            pick[tok] = sorted(alone, key=lambda p: not p.stored)[0]
            continue
        who = _pick(exact) if exact else None
        if who is None and not exact:
            who = _pick([p for p, _ in lst])
        pick[tok] = who
    if not pick:
        return []
    zones = _casual_zones(text)
    has_header = "<" in text and "@" in text
    if not zones and not has_header:
        return []
    starts = [z[0] for z in zones]
    if all(t.isascii() and t.islower() and t.isalpha() for t in pick):
        # 0.4.6 speed: scan lowercase ASCII word tokens inside casual zones (or whole text if email headers exist)
        tok_rx = re.compile(r"(?<![\w'’@./\-])([a-z]{3,})(?![\w@\-]|['’][^\Ws]|\.\w)")
        if has_header:
            hit_iter = (m for m in tok_rx.finditer(text) if m.group(1) in pick)
        else:
            merged_z: list[list[int]] = []
            for zs, ze in zones:
                if merged_z and zs <= merged_z[-1][1]:
                    if ze > merged_z[-1][1]:
                        merged_z[-1][1] = ze
                else:
                    merged_z.append([zs, ze])
            hit_iter = (m for zs, ze in merged_z for m in tok_rx.finditer(text, zs, ze) if m.group(1) in pick)
    else:
        alt = "|".join(re.escape(t) for t in sorted(pick, key=len, reverse=True))
        rx = re.compile(r"(?<![\w'’@./\-])(" + alt + r")(?![\w@\-]|['’][^\Ws]|\.\w)")
        hit_iter = rx.finditer(text)
    out: list[tuple[int, int, Optional[Person]]] = []
    for m in hit_iter:
        s, e, tok = m.start(), m.end(), m.group()
        header = has_header and _header_display_name(text, s, e)
        if not header and not _in_zones(zones, starts, s, e):
            continue
        if not header and (is_common(tok) or _english_word(tok, b)) and not (
                common_ok(text, s, e, tok) and _chat_cue(text, s, e, salute, _EN_SUBJECT_VERB_RE)):
            continue
        out.append((s, e, pick[tok]))
    return out
