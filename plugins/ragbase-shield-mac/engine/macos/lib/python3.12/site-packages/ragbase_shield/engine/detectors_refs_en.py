"""English matter references and court case numbers (0.4.5, group "refs"). English texts only.

Registered from ``detectors.py`` (two lines at its end, added to ``DETECTORS_EN``). Each function carries
``langs = ("en",)``, so a text read as French never runs it: the French output stays byte for byte the same.
Every rule comes from a public format or a general habit of English legal writing, never from a value of a data
set. Examples are invented.

1. ``en_ref_label``: a law-firm or court reference after an English label. Labels: "Our ref", "Your ref", "Ref.",
   "Reference", "Matter", "Matter no.", "client-matter", "Client no.", "File no.", "UCC filing no.", "Case No.",
   "Case:", "Claim No.", "claim number", "Index No.", "Docket No.", "Cause No.", "Charge No.", "Civil Action No.",
   "Adv. Proc. No.", "Record No.", "quoting". Source: the reference line of English business and solicitors'
   letters ("Our ref / Your ref", "please quote this reference"), the case number captions of US courts (Federal
   and state forms: "Case No.", "Index No.", "Docket No.", "Cause No."), EEOC charge numbers, UCC filing numbers,
   HMCTS claim forms ("Claim No."). The value is ONE span: groups of capital letters and digits joined by "/",
   "-", "." or ":" ("QX/LIT/JKB/7731", "30417-0002", "Z26QP431"). A date, a year, a year range, an amount, a
   section number ("12.3.4") or a word is not a value.
2. ``en_docket``: a US federal docket number in the CM/ECF form, with no label: office digit, ":", two-digit
   year, "-", case type, "-", serial, optional judge initials ("3:27-cv-04411-JKL", "2:27-bk-10234"). Source: the
   CM/ECF case number format of the US federal courts (case types cv, cr, mj, mc, md, bk, ap, po, gj, sw...). A
   docket number inside a citation of an unreported decision ("No. 1:19-cv-01234, 2020 WL 123456") is public law
   (The Bluebook, rule 10.8.1) and stays readable.
3. ``en_cefile``: the High Court and Court of Appeal CE-File claim number, a shape that ordinary text does not
   have, no label needed ("KB-2027-000417", "BL-2027-000123", "CA-2027-001234", "AC-2027-LON-000123": list letters,
   year, optional venue, six-digit serial; source: HMCTS CE-File). Family court (FamilyMan) case numbers have no
   check digit and look like product codes: they are found only after a label (rule 1).

The three detectors are English only (``langs``) and stay out of the canary (``canary = False``): guard_output on
a French dossier gives the same result as 0.4.4.

Neutral citations ("[2018] UKSC 4"), law reports ("[1932] AC 562", "347 U.S. 483"), statute sections, rule
numbers and form names have none of these labels or shapes and stay readable. EU court case numbers ("Case
C-311/18") are public law and are refused after "Case".
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable, Iterable, Iterator

if TYPE_CHECKING:
    from .detectors import Candidate

__all__ = ["DETECTORS_REFS_EN", "find_en_refs", "find_en_dockets", "find_en_court_numbers",
           "find_en_application_numbers", "find_en_eu_addresses"]

# ---------------------------------------------------------------------------
# 1. Labelled references
# ---------------------------------------------------------------------------

# CM/ECF case types (lower case in the docket number; also written in capitals).
_CASE_TYPES = r"(?:cv|cr|mj|mc|md|ml|bk|ap|po|gj|sw|dp|cb|tp|pt|adv)"

# The label. Group "w" holds the label word; group "mk" a number marker or a colon after it.
#   strong words: a reference label on its own ("ref", "reference", "our ref", "client-matter")
#   other words:  a common noun that is a label only with a marker ("Case No.", "claim number", "Case:"); three
#                 of them ("matter", "file", "quoting") also without a marker, before a value with a strong shape
_EN_LABEL_RE = re.compile(
    r"(?i)(?<![\w\-/])(?P<w>"
    r"(?P<strong>(?:our|your|my|their|client|matter|file|court|claim|case|tribunal|counsel'?s?|solicitors?'?)"
    r"[ \u00a0]+ref(?:erence)?s?\.?|ref(?:erence)?s?\.?|client[ \u00a0\-/]matter|mrn|medical[ \u00a0]+record)"
    r"|case|claim|index|docket|cause|charge|client|file|record|appeal|petition|indictment|complaint|"
    r"(?:ucc[ \u00a0]+)?filing|civil[ \u00a0]+action|criminal|misc\.?|miscellaneous|"
    r"adv(?:ersary|\.)?[ \u00a0]*pro(?:c\.?|ceeding)?|adversary|bankruptcy|bankr\.|"
    r"chapter[ \u00a0]+\d{1,2}[ \u00a0]+case|tribunal[ \u00a0]+case|matter|quoting|quote|"
    # round 2 (refs): records named after the transaction or the event they track (title and escrow orders,
    # loans, insurance policies and claims, police crash and incident reports, probate caveats, bookings)
    r"orders?|escrows?|loans?|polic(?:y|ies)|claims|bookings?|crash|accident|collision|incident|"
    r"police(?:[ \u00a0]+(?:crash|accident|incident))?|caveat(?:or)?|reservation|confirmation|tracking|"
    r"transaction"
    r")(?![A-Za-z])"
    # round 2 (refs, repair): a head noun after a record noun ("Crash Report No.", "booking reference",
    # "confirmation code"): the record is named by its document or its code
    r"(?P<head>[ \u00a0]+(?:report|reference|ref|code)(?![A-Za-z])\.?)?"
    # round 2 (refs): the marker may open a bracket ("caveator (no. 2027/PB/0123)"); repair: it may stand on the
    # next line ("Escrow<line break>No. ..."), and "is", "was" or a dash may stand between it and the value
    # ("order number is ...", "Order Number - ...")
    r"(?P<mk>(?:(?:[ \u00a0]*\r?\n)?[ \u00a0]*\(?(?P<num>no\.?|nos\.?|number|num\.?|id|#)(?![A-Za-z]))?[ \u00a0]*"
    r"(?::|(?P<is>is|was)(?![A-Za-z])[ \u00a0]*|[\-\u2013](?=[ \u00a0]))?)"
)
# round 2 (refs, repair): the record nouns. A value of the shape of a public instrument ("2026/1234": statutory
# instruments, EU and court orders by year and number) or a docket entry ("Order No. 41 (ECF No. 40)") is no record
# reference after them.
_RECORD_WORDS = frozenset({"order", "orders", "escrow", "escrows", "loan", "loans", "policy", "policies", "claim",
                           "claims", "booking", "bookings", "crash", "accident", "collision", "incident", "police",
                           "caveat", "caveator", "reservation", "confirmation", "tracking", "transaction"})
_CODE_WORDS = frozenset({"confirmation", "booking", "bookings", "reservation", "order", "orders"})
# A public standard ("ISO-27001", "BS EN 1090", "ANSI/ASTM E119") is no reference.
_STANDARD_RE = re.compile(r"(?:ISO|IEC|BS|EN|ANSI|ASTM|DIN|NFPA|IEEE|UL)(?:[/\-][A-Z]{2,4})*[\-/.:][A-Z]?\d[\w.:/\-]*")
_INSTRUMENT_RE = re.compile(r"(?:[A-Z]{1,2}-)?(?:19|20)\d{2}/\d{1,5}")
_QUARTER_RE = re.compile(r"(?:19|20)\d{2}-?[QH][1-4]|[QH][1-4]-?(?:19|20)\d{2}")  # "2026-Q3", "H2-2027": a period
_DOCKET_ENTRY_AFTER_RE = re.compile(r"[ \u00a0]*[,(][ \u00a0]*(?:ECF|Dkt\.?|Doc\.?|D\.E\.|Docket)[ \u00a0]")
# After a number marker the value may stand two lines below ("Claim No.<line break><line break>...").
_GAP2_RE = re.compile(r"[ \u00a0\t]{0,14}(?:\r?\n[ \u00a0\t]{0,14}){0,2}")
_BARE_WORDS = frozenset({"matter", "file", "quoting", "quote", "claim", "order", "escrow", "loan", "policy"})
# The stems where the label pattern is tried ("civil" for "Civil Action No.").
_EN_LABEL_STEMS = ("ref", "matter", "case", "claim", "index", "docket", "cause", "charge", "client", "file",
                   "filing", "record", "appeal", "petition", "indictment", "complaint", "action", "criminal",
                   "misc", "adversary", "adv", "bankr", "chapter", "tribunal", "quot", "civil",
                   "order", "escrow", "loan", "policy", "crash", "accident", "incident", "caveat", "booking",
                   "reservation", "confirmation", "tracking", "transaction", "mrn", "collision", "police", "polic")
# round 2 (refs): an order of a public authority is public law, not a file reference ("Executive Order No.
# 14067", "General Order No. 12", "Standing Order 2026-03", "Administrative Order No. AOSC26-1"; The Bluebook
# rule 14.7 and the court rules of US states).
_PUBLIC_ORDER_BEFORE_RE = re.compile(
    r"(?i)(?:executive|general|standing|administrative|statutory|procedural|practice|emergency|joint|judicial|"
    r"ministerial|presidential|special|amended|local|chief[ \u00a0]+judge'?s?|governor'?s?|public[ \u00a0]+health)"
    r"[ \u00a0]+$"
)
# round 2 (refs): dot leaders of a form between a label and its value ("MRN ......... 00412233").
_LEADER_RE = re.compile(r"[ \u00a0\t]*(?:\.{3,}|\u2026+|_{3,}|\|)[ \u00a0\t]*:?[ \u00a0\t]*")  # or a table border

# The value: groups of capital letters and digits joined by "/", "-", "." or ":"; a lower-case group only for a
# CM/ECF case type ("1:27-cv-00417").
_GROUP = r"(?:[A-Z0-9]+|" + _CASE_TYPES + r"(?=[\-:]?\d))"
# Merge of round 2 (people and refs): an English letter reference may put the typist's initials in lower case
# between two slashes ("Our ref: ABC/def/1234": author, typist, matter number). With its matter number the whole
# line is one file reference, so it is masked whole (never "PERSON_A/def/1234" when ABC are the initials of a
# person of the text). Without digits ("ABC/def") the value is refused below and the initials keep their own rule.
# Close-out of round 2 (M2): the same letter reference written with full stops ("Our reference: QTR.ab.60583/3").
_TYPIST = r"(?:/[a-z]{2,4}(?=/[A-Z0-9])|\.[a-z]{2,4}(?=\.[A-Z0-9]))"
# Repair of round 2 (leaks S7): the author's initials of a "Mc", "Mac" or "O'" surname keep their mixed case
# ("FMcA/rg/55120", "O'B/44718/kt", "DMcK.4471.26"), and the typist's initials may close the reference ("/kt").
_INITIALS_MC = r"[A-Z]{0,2}(?:Ma?c|O['’])[A-Z]"
_EN_VALUE_RE = re.compile(r"(?P<v>(?:" + _INITIALS_MC + r"|[A-Z0-9]+)(?:[/\-.:]" + _GROUP + r"|" + _TYPIST
                          + r"){0,7}(?:(?<=\d)/[a-z]{2,4}(?![\w/.\-]))?)(?![\w])")
# Spaces, and at most one line break: a label at the end of a letterhead line or of a table cell ("Our ref:" with
# the value on the next line).
_GAP_RE = re.compile(r"[ \u00a0\t]{0,14}(?:\r?\n[ \u00a0\t]{0,14})?")
# Between two values of one list after one label ("Case Nos. 28-11234 and 28-11235").
_LIST_SEP_RE = re.compile(r"[ \u00a0]{0,3}(?:,|/|&|and|or)[ \u00a0]{0,3}")
_LIST_MAX = 5

_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_YEAR_RANGE_RE = re.compile(r"(?:19|20)\d{2}[\-/](?:\d{2}|(?:19|20)\d{2})")
_DOTTED_NUMBER_RE = re.compile(r"\d+(?:\.\d+)+")  # "12.3.4": a section or version number
_DOTTED_MATTER_RE = re.compile(r"\d{4,}\.\d{4,}")  # "77310.0042": a client.matter number, not a section
_TIME_RE = re.compile(r"\d{1,2}[:.]\d{2}")
_EU_CASE_RE = re.compile(r"[CTF]-\d{1,4}/\d{2}")  # "C-311/18", "T-604/18": EU court case numbers (public law)
_CITATION_AFTER_RE = re.compile(r",?[ \u00a0]+(?:(?:19|20)\d{2}[ \u00a0]+(?:WL|U\.S\.[ \u00a0]Dist\.|Bankr\.)|"
                                r"slip[ \u00a0]op\.)")
# A docket number inside a citation of an unreported or pending decision (The Bluebook, rule 10.8.1): a case name
# before it ("Smith v. Jones, No. ...", "In re ...") and a court parenthetical with a year, an ECF number or a LEXIS
# cite after it. A caption puts the case name on another line, so the name search stops at a line break.
_CITE_NAME_BEFORE_RE = re.compile(r"(?:\bv\.?[ \u00a0]|\bIn[ \u00a0]re[ \u00a0])[^\n;]{0,120}$")
_CITE_PAREN_AFTER_RE = re.compile(r"(?:,[ \u00a0]*ECF[ \u00a0]No\.|,?[ \u00a0]*\([^()\n]{0,60}(?:19|20)\d{2}\)|"
                                  r",[ \u00a0]*(?:19|20)\d{2}[ \u00a0]+[A-Za-z. ]{0,20}LEXIS)")


def _is_citation(text: str, s: int, e: int) -> bool:
    """The value at ``text[s:e]`` is the docket number of a cited decision (The Bluebook, rule 10.8.1)."""
    if _CITATION_AFTER_RE.match(text, e):
        return True
    return bool(_CITE_PAREN_AFTER_RE.match(text, e)
                and _CITE_NAME_BEFORE_RE.search(text, max(0, s - 120), s))


def _strong_value(value: str) -> bool:
    """A value that can stand after a bare label word: two groups or more, or capitals and digits mixed, with at
    least four digits."""
    digits = sum(c.isdigit() for c in value)
    multi = bool(re.search(r"[/\-.:]", value))
    mixed = any(c.isalpha() for c in value) and digits > 0
    return digits >= 4 and (multi or mixed)


def _value_refused(text: str, s: int, e: int, value: str) -> bool:
    digits = sum(c.isdigit() for c in value)
    if digits < 3 or len(value) > 40:
        return True
    if digits == len(value) and digits < 4:
        return True
    if _YEAR_RE.fullmatch(value) or _YEAR_RANGE_RE.fullmatch(value) \
            or (_DOTTED_NUMBER_RE.fullmatch(value) and not _DOTTED_MATTER_RE.fullmatch(value)):
        return True
    if det._DATE_SHAPE_RE.fullmatch(value) or _TIME_RE.fullmatch(value) or _EU_CASE_RE.fullmatch(value):
        return True
    if _QUARTER_RE.fullmatch(value) or _STANDARD_RE.fullmatch(value):
        return True
    if det._is_amount(text, s, e):
        return True
    return False


def find_en_refs(text: str) -> Iterator["Candidate"]:
    pr = det.PRIORITY["CASE_REF"]
    for lab in det._scan_at_stems(_EN_LABEL_RE, text, _EN_LABEL_STEMS):
        head = (lab.group("head") or "").strip(" \u00a0.").lower()
        num = lab.group("num") is not None
        mk = lab.group("mk").strip()
        word = lab.group("w").lower().split()[0]
        if head == "code" and word not in _CODE_WORDS:
            head = ""  # "tracking code GA-..." is an analytics tag; a code names a booking or a confirmation
        if (lab.group("is") or mk.endswith(("-", "\u2013"))) and not (num or head in ("ref", "reference", "code")):
            continue  # "the order is 4410", "Escrow - 2026": "is" or a dash needs a marker or a code noun before it
        marked = bool(mk) or head in ("ref", "reference", "code")
        bare = lab.group("strong") is None and not marked
        # "In that case: 2500 units", "Charge: 1500 per hour": a common noun with only a colon is a label only
        # before a value with a reference shape.
        colon_only = lab.group("strong") is None and mk == ":" and not head
        if bare and word not in _BARE_WORDS and head != "report":
            continue  # "the case", "a claim": a common noun with no marker
        if word in ("order", "orders") and _PUBLIC_ORDER_BEFORE_RE.search(text, max(0, lab.start() - 30), lab.start()):
            continue  # "Executive Order No. 14067": public law
        if "(" in lab.group("mk") and not text.startswith(")", _value_end(text, lab.end())):
            continue  # "caveator (no. X)": a bracket opened before the marker must close after the value
        g = _LEADER_RE.match(text, lab.end()) or (_GAP2_RE if num else _GAP_RE).match(text, lab.end())
        found = _value_at(text, g.end())
        if num or word == "tracking" and marked:
            # close-out of round 2 (M5): after a number marker the value may be written with spaces
            # (not after a label in capitals: "CASE NO. PENDING 2026-118" is a heading, "PENDING" is no series)
            found = _spaced_value_at(text, g.end(), word == "tracking", lab.group("w").isupper()) or found
        if found is None and num and not lab.group("is"):
            # close-out of round 2 (M5): the label and its value in one sentence, joined by a verb ("The claim
            # number, if already assigned, appears to be XK-CLM-25-07731"): only a value with a reference shape
            cl = _CLAUSE_GAP_RE.match(text, lab.end())
            found = _value_at(text, cl.end()) if cl is not None else None
            if found is not None and not (_strong_value(text[found[0]:found[1]])
                                          and re.search(r"[A-Z]{2}", text[found[0]:found[1]])):
                found = None
        if found is None:
            continue
        s, e = found
        value = text[s:e]
        if _value_refused(text, s, e, value):
            continue
        if word in _RECORD_WORDS and (_INSTRUMENT_RE.fullmatch(value) or _DOCKET_ENTRY_AFTER_RE.match(text, e)):
            continue  # "Order 2026/1234 of the Commission", "Order No. 41 (ECF No. 40)": public, not a record
        if (bare or colon_only) and not _strong_value(value):
            continue  # "matter 1234", "file 2027": a bare noun needs a value that looks like a reference
        if lab.group("w").lower().startswith("quot") and not re.search(r"[A-Z]", value):
            continue  # "quoting" a plain number: an amount or a price is more likely
        if _is_citation(text, s, e):
            continue  # the docket number of a cited decision (The Bluebook 10.8.1)
        yield det.Candidate(s, e, "CASE_REF", True, pr, "en_ref_label")
        # A list after one label ("Case Nos. 28-11234 and 28-11235", "Matter No. 55210-0003 / 55211-0001"): the
        # next values with the same layout of separators as the first one.
        layout = re.sub(r"[A-Z0-9]", "", value)
        pos = e
        for _ in range(_LIST_MAX):
            sep = _LIST_SEP_RE.match(text, pos)
            if sep is None or sep.end() == pos:
                break
            nxt = _value_at(text, sep.end())
            if nxt is None:
                break
            s2, e2 = nxt
            v2 = text[s2:e2]
            if re.sub(r"[A-Z0-9]", "", v2) != layout or _value_refused(text, s2, e2, v2) \
                    or _is_citation(text, s2, e2):
                break
            yield det.Candidate(s2, e2, "CASE_REF", True, pr, "en_ref_label")
            pos = e2


# Close-out of round 2 (M5): values written with spaces after a number marker.
# - A letter prefix, a space, then the number ("Accident report no. ARN 2026/4471", "Incident number INC 25/00871"):
#   police forces, insurers and courts print the series letters apart from the number. The prefix is 2 to 5
#   capitals and is no public series (statutory instruments, EU acts, standards), no currency and no common word in
#   capitals; the number has a separator or 6 digits.
# - A carrier tracking number in groups ("1Z 999 AA1 01 2345 6784", "9400 1118 9922 3301 4471 02", "AK 1234 5678
#   9GB": UPS, USPS IMpb and UPU S10 print forms): 2 to 8 groups of capitals and digits, each later group with a
#   digit, 10 to 34 characters and 8 digits or more in all. Only after a tracking label.
_PREFIX_SPACE_RE = re.compile(r"(?P<p>[A-Z]{2,5})[ \u00a0](?=\d)")
_PREFIX_STOP = frozenset({
    "NO", "NOS", "THE", "AND", "OF", "FOR", "IS", "WAS", "TO", "IN", "ON", "AT", "BY", "IF", "OR", "AS", "PAGE",
    "ITEM", "PART", "FORM", "RULE", "ACT", "ART", "SEC", "SI", "SSI", "SR", "NISR", "UKSI", "WSI", "ASP", "EU",
    "EC", "EEC", "OJ", "ISO", "IEC", "BS", "EN", "DIN", "ANSI", "ASTM", "IEEE", "CPR", "PD", "USC", "CFR", "ECF",
    "USD", "EUR", "GBP", "CAD", "AUD", "CHF", "JPY", "NZD", "SEK", "NOK", "DKK", "ZAR", "INR", "HKD", "SGD", "AED",
})
_TRACKING_GROUPS_RE = re.compile(
    r"(?P<v>[A-Z0-9]{1,6}(?:[ \u00a0](?=[A-Z0-9]{1,6}(?![\w]))[A-Z0-9]*\d[A-Z0-9]*){1,7})(?![\w])"
)


# A short clause in lower case between two commas, then a verb that gives the value ("..., if already assigned,
# appears to be ", " is believed to be ", " will be "). Bounded repeats only.
_CLAUSE_GAP_RE = re.compile(
    r"(?:,[ \u00a0][a-z][a-z \u00a0'\-]{1,40},)?[ \u00a0]"
    r"(?:(?:appears|seems|is[ \u00a0]believed|is[ \u00a0]understood|is[ \u00a0]thought|is[ \u00a0]said)"
    r"[ \u00a0]to[ \u00a0]be|will[ \u00a0]be|should[ \u00a0]be|reads|is|was)[ \u00a0]"
)


def _spaced_value_at(text: str, pos: int, tracking: bool, capitals: bool = False) -> "tuple[int, int] | None":
    """A value with spaces that starts at ``pos`` (see above), or None."""
    if tracking:
        t = _TRACKING_GROUPS_RE.match(text, pos)
        if t is not None:
            v = t.group("v")
            if 10 <= sum(c.isalnum() for c in v) <= 34 and sum(c.isdigit() for c in v) >= 8:
                return t.start("v"), t.end("v")
    m = None if capitals else _PREFIX_SPACE_RE.match(text, pos)
    if m is None or m.group("p") in _PREFIX_STOP:
        return None
    tail = _value_at(text, m.end())
    if tail is None:
        return None
    number = text[tail[0]:tail[1]]
    digits = sum(c.isdigit() for c in number)
    if digits < 4 or not (digits >= 6 or re.search(r"\d[/\-]\d", number)) or _value_refused(text, *tail, number) \
            and not _INSTRUMENT_RE.fullmatch(number) and not _YEAR_RANGE_RE.fullmatch(number):
        return None
    if det._DATE_SHAPE_RE.fullmatch(number) or _EU_CASE_RE.fullmatch(number):
        return None
    return m.start(), tail[1]


def _value_end(text: str, pos: int) -> int:
    """End of the value after a label that ends at ``pos`` (``pos`` when there is none)."""
    found = _value_at(text, _GAP_RE.match(text, pos).end())
    return found[1] if found else pos


def _value_at(text: str, pos: int) -> "tuple[int, int] | None":
    """The value that starts at ``pos``, without the full stop that ends the sentence or a dangling separator."""
    v = _EN_VALUE_RE.match(text, pos)
    if v is None:
        return None
    s, e = v.start("v"), v.end("v")
    while e > s and text[e - 1] in ".-/:":
        e -= 1
    return (s, e) if e > s else None


# ---------------------------------------------------------------------------
# 2. US federal dockets (CM/ECF)
# ---------------------------------------------------------------------------

_DOCKET_RE = re.compile(
    r"(?<![\w:/\-])(?P<v>[1-9]:\d{2}-?(?i:" + _CASE_TYPES + r")-?\d{3,6}(?:-[A-Z]{2,4}){0,3})(?![\w\-])"
)


def find_en_dockets(text: str) -> Iterator["Candidate"]:
    if ":" not in text:
        return
    pr = det.PRIORITY["CASE_REF"]
    for m in _DOCKET_RE.finditer(text):
        if _is_citation(text, m.start("v"), m.end("v")):
            continue  # the docket number of a cited decision (The Bluebook 10.8.1)
        yield det.Candidate(m.start("v"), m.end("v"), "CASE_REF", True, pr, "en_docket")


# ---------------------------------------------------------------------------
# 3. England and Wales court numbers with a strong shape
# ---------------------------------------------------------------------------

# CE-File: list letters (2 or 3 capitals), year, optional venue (3 capitals), six-digit serial.
_CEFILE_RE = re.compile(r"(?<![\w\-/])(?P<v>[A-Z]{2,3}-(?:19|20)\d{2}-(?:[A-Z]{3}-)?\d{6})(?![\w\-/])")
# The family court (FamilyMan) case number has no check digit and the shape of a product code, so it is found only
# after a label ("Case No: ...", rule 1), never on its own.


def find_en_court_numbers(text: str) -> Iterator["Candidate"]:
    pr = det.PRIORITY["CASE_REF"]
    if "-19" in text or "-20" in text:  # a CE-File number holds "-" and a year
        for m in _CEFILE_RE.finditer(text):
            yield det.Candidate(m.start("v"), m.end("v"), "CASE_REF", True, pr, "en_cefile")


# ---------------------------------------------------------------------------
# 4. Round 3 (legal lane): the application number of the case itself (European Court of Human Rights)
# ---------------------------------------------------------------------------

# The first paragraph of a judgment or decision of the Court names the application or applications that started
# the case: "The case originated in an application (no. 12345/06) against <State> lodged with the Court under
# Article 34 of the Convention ... by <applicant>", "... originated in two applications (nos. 12345/06 and
# 23456/06) ...", "The case originates in an application (no. 12345/16) ..." (the standard opening of the
# Court's judgments; numbers "serial/two-digit year", Rule 47 of the Rules of Court). Other applications of the
# file are named the same way ("decided to join the application to other applications (nos. 11111/00, 22222/00,
# ...)", "application no. 33333/01 was lodged by her husband"). Each number is the file of an applicant, so it is
# masked like the court file number of a party; the same number written again in the text takes the same code
# (the repeat hook of the reference values). The number of a case in a citation of the Court's case-law ("Smith v.
# Ruritania, no. 12345/06, § 45, ECHR 2006-I"; "the case of X v. Ruritania (application no. 12345/06)") follows
# a case name with "v." and stays readable.
_APP_OPENING_RE = re.compile(
    r"(?i)(?<![\w])originat(?:ed|es|e|ing)[ \u00a0]+in[ \u00a0]+(?:[\w\-]+[ \u00a0]+){0,2}?applications?"
    r"(?:[ \u00a0]+against[ \u00a0]+[^(\n]{2,80})?"
    r"[ \u00a0]*\(?[ \u00a0]*(?:(?:nos?|numbers?)\.?[ \u00a0]*)?(?=\d)"
)
_APP_LODGED_RE = re.compile(
    r"(?i)(?<![\w])(?:lodged|filed|brought|submitted)[ \u00a0]+with[ \u00a0]+the[ \u00a0]+(?:Court|Commission)"
    r"[^()\n]{0,60}\([ \u00a0]*nos?\.?[ \u00a0]*(?=\d{1,6}(?:-\d{1,6})?/\d{2})"
)
# Fix of the round 3 review (L24): "Application No 12345/06" without a full stop is the same cue.
_APP_CUE_RE = re.compile(
    r"(?i)(?<![\w])applications?[ \u00a0]*\(?[ \u00a0]*(?:nos?\.?|numbers?)[ \u00a0]*(?=\d)"
)
_APP_FILED_BEFORE_RE = re.compile(
    r"(?i)\b(?:filed|lodged|introduced|brought|submitted)\s+"
    r"(?:(?:an?|the|their|his|her|its|our|this|these|joint|new|first|second)\s+){0,3}\Z"
)
# A number of the Court: serial, then "/" and the two digits of the year; a range of serials of one year
# ("14553-14554/89") is one value.
_APP_NO_RE = re.compile(r"(?P<v>\d{1,6}(?:-\d{1,6})?/\d{2})(?![\w/])")
# L24: a list of numbers goes on after one line break ("nos. 11111/00, 22222/00,<line break>33333/01")
# Repair of the fix (L24): also in the capitals of a heading ("NOS. 11111/00 AND 22222/00")
_APP_SEP_RE = re.compile(r"[ \u00a0]*(?:,|;|&|(?i:and))[ \u00a0]*(?:\r?\n[ \u00a0]*)?(?:(?i:and)[ \u00a0]+)?(?:(?i:nos?)\.?[ \u00a0]*)?(?=\d)")
_APP_MAX = 80
# A case name of the Court's case-law right before the cue: "<Name> [and Others] v. [the] <State> [(dec.)]
# [[GC]], " or "the case of <Name> v. <State> (".
_APP_CITE_BEFORE_RE = re.compile(
    r"(?:\bv\.?[ \u00a0]+(?:the[ \u00a0]+)?[A-Z][\w'’\-]*(?:[ \u00a0]+(?:of[ \u00a0]+|and[ \u00a0]+)?[A-Z][\w'’\-]*){0,4}"
    r"(?:[ \u00a0]*\([^()\n]{1,30}\))?(?:[ \u00a0]*\[GC\])?[ \u00a0]*[,(][ \u00a0]*(?:\[GC\],[ \u00a0]*)?)$"
)
# Fix of the round 3 review (L26): the case name may also stand AFTER the number ("see application no. 12345/06,
# Smith and Others v. Ruritania, decision of ..."): a citation of the Court's case-law, like the form above.
_APP_CITE_AFTER_RE = re.compile(
    r"[ \u00a0]*,[ \u00a0]*(?:[A-Z][\w'’\-]*\.?|and|&|de|du|van|von|der|den|la|le)"
    r"(?:[ \u00a0]+(?:[A-Z][\w'’\-]*\.?|and|&|de|du|van|von|der|den|la|le)){0,6}[ \u00a0]+v\.?[ \u00a0]+(?:the[ \u00a0]+)?[A-Z]"
)
# Fix of the round 3 review (L25): the table of applications that a judgment appends. Its head row holds the cue
# with no number after it ("No. | Application no. | Lodged on | Applicant"); each row then starts with its number
# in the list, or directly with the application number. A date in a row has two "/" and is no number of the Court.
_APP_TABLE_HEAD_RE = re.compile(r"(?im)^[^\n]{0,120}?(?<![\w])applications?[ \u00a0]*(?:nos?\.?|numbers?)(?![\w])(?![ \u00a0]*\(?[ \u00a0]*\d)"
                                r"[^\n]{0,160}$")
_APP_ROW_RE = re.compile(r"[ \u00a0\t|]*(?:\d{1,4}[.)]?[ \u00a0\t|]+)?(?P<v>\d{1,6}(?:-\d{1,6})?/\d{2})(?![\w/])")
_APP_TABLE_GAP = 15      # lines with text and no number that end the table (the cells of one row, one per line)


def _table_numbers(text: str) -> Iterator[tuple[int, int]]:
    """The application numbers at the start of the rows under a table head "Application no.".

    Repair of the fix (L25): one pass from the start to the end of the text. A table has no longest length: it
    ends after ``_APP_TABLE_GAP`` lines with text and no number. A head inside a table that is still read (the head
    row again at the top of a page) starts no second reading, so each line is read once."""
    done = 0
    for head in _APP_TABLE_HEAD_RE.finditer(text):
        if head.start() < done:
            continue
        pos = head.end() + 1
        gap = 0
        while pos < len(text):
            nl = text.find("\n", pos)
            if nl < 0:
                nl = len(text)
            if text[pos:nl].strip():
                m = _APP_ROW_RE.match(text, pos, nl)
                if m is not None:
                    gap = 0
                    yield m.start("v"), m.end("v")
                else:
                    gap += 1
                    if gap > _APP_TABLE_GAP:
                        break
            pos = nl + 1
        done = pos


def find_en_application_numbers(text: str) -> Iterator["Candidate"]:
    # L24: the gates read the capitals of a heading too ("APPLICATION NO. 12345/06")
    has_app = "pplication" in text or "PPLICATION" in text
    has_lodged = "with the Court" in text or "with the Commission" in text
    if not has_app and not has_lodged:
        return
    pr = det.PRIORITY["CASE_REF"]
    seen: set[int] = set()
    cues = [(m, True) for m in _APP_OPENING_RE.finditer(text)] if has_app and ("riginat" in text or "RIGINAT" in text) else []
    if has_lodged:
        cues += [(m, True) for m in _APP_LODGED_RE.finditer(text)]
    if has_app:
        cues += [(m, False) for m in _APP_CUE_RE.finditer(text)]
    done: set[int] = set()
    for cue, opening in cues:
        if cue.start() in seen:
            continue
        seen.add(cue.start())
        opening = opening or bool(_APP_FILED_BEFORE_RE.search(text, max(0, cue.start() - 80), cue.start()))
        # 0.4.6 (Track 3): judgment document header ("In the case of X v. Y (application no. 12345/94)") at top of file
        if not opening and cue.start() < 600:
            head_pre = text[max(0, cue.start() - 160):cue.start()]
            if re.search(r"(?:^|\n)[ \t]*(?:CASE OF |In the case of )", head_pre) and not re.search(
                    r"(?i)\b(?:see|cf\.|compare|citing|in[ \u00a0]+the[ \u00a0]+above-mentioned|examined|similar)\b", head_pre):
                opening = True
        if not opening and _APP_CITE_BEFORE_RE.search(text, max(0, cue.start() - 120), cue.start()):
            continue  # "Smith v. Ruritania (application no. ...)": a citation of the Court's case-law
        found: list[tuple[int, int]] = []
        pos = cue.end()
        for _ in range(_APP_MAX):
            m = _APP_NO_RE.match(text, pos)
            if m is None:
                break
            found.append((m.start("v"), m.end("v")))
            sep = _APP_SEP_RE.match(text, m.end())
            if sep is None:
                break
            pos = sep.end()
        if not found:
            continue
        if not opening and _APP_CITE_AFTER_RE.match(text, found[-1][1]):
            continue  # "application no. 12345/06, Smith v. Ruritania": the case name follows the number
        for s, e in found:
            if s in done:
                continue  # the opening cue and the plain cue read the same number
            done.add(s)
            yield det.Candidate(s, e, "CASE_REF", True, pr, "en_ref_label")
    for s, e in _table_numbers(text):
        if s not in done:
            done.add(s)
            yield det.Candidate(s, e, "CASE_REF", True, pr, "en_ref_label")


# ---------------------------------------------------------------------------
# 4b. Round 3 (legal lane): street addresses of the EU texts (``en_legal_prose.eu_address_spans``)
# ---------------------------------------------------------------------------

def find_en_eu_addresses(text: str) -> Iterator["Candidate"]:
    """The street addresses of registered offices and residences in EU legal texts, as one ADDRESS candidate each
    (a regex-level candidate, so the longest address wins over its parts)."""
    if "," not in text:
        return
    from . import en_legal_prose  # local: that module imports the English rules, which import the detectors

    pr = det.PRIORITY["ADDRESS"]
    for s, e in en_legal_prose.eu_address_spans(text):
        yield det.Candidate(s, e, "ADDRESS", True, pr, "en_eu_address")


for _f in (find_en_refs, find_en_dockets, find_en_court_numbers, find_en_application_numbers, find_en_eu_addresses):
    _f.langs = ("en",)  # type: ignore[attr-defined]
    # Not in the canary (``detect_candidates(text, lang=None)``, used by guard_output on any language): the canary
    # finds values by kind, so a new kind on a span of a French dossier value would hide that value.
    _f.canary = False  # type: ignore[attr-defined]

DETECTORS_REFS_EN: tuple[Callable[[str], Iterable["Candidate"]], ...] = (
    find_en_refs, find_en_dockets, find_en_court_numbers, find_en_application_numbers, find_en_eu_addresses,
)

# ---------------------------------------------------------------------------
# 5. One kind for one value (0.4.5 merge): a reference label names the kind
# ---------------------------------------------------------------------------

# The older id rules (``detectors_ids`` cue words, ``detectors._find_labelled_ids``) also read "client" as an
# account word, and take a marker word into the value ("Client ID 4471" gave "ID 4471"). A client or matter label
# of a law firm names a firm reference, so when ``find_en_refs`` found a value, an account or staff id candidate
# on the same value (with at most a marker word before it) is dropped: the value gets one kind and one code, whole.
_ID_KINDS = frozenset({"ACCOUNT_NUMBER", "EMPLOYEE_ID", "ID_CODE"})
_MARKER_GAP_RE = re.compile(r"(?i)(?:(?:id|no\.?|nr\.?|num\.?|number|#)[  ]*:?[  ]*)?")


def prefer_ref_labels(text: str, cands: list["Candidate"]) -> list["Candidate"]:
    """``cands`` without the id candidates that only repeat an English reference label value (see above).
    An id candidate that reaches past the reference value is kept, so no digit is ever left out of a mask."""
    refs = [c for c in cands if c.detector == "en_ref_label"]
    if not refs:
        return cands
    out = []
    for c in cands:
        if c.kind in _ID_KINDS and c.detector == "labelled_id":  # the 0.4.4 label rules only, not a shaped id
            drop = False
            for r in refs:
                if not r.start < c.end <= r.end:
                    continue
                if c.start >= r.start:
                    drop = True
                else:
                    gap = _MARKER_GAP_RE.match(text, c.start, r.start)
                    drop = gap is not None and gap.end() == r.start
                    if drop:
                        break
            if drop:
                continue
        out.append(c)
    return out

# Imported last: ``detectors`` imports this module at its end, so either module may be imported first.
from . import detectors as det  # noqa: E402
