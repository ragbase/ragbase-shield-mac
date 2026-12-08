"""Round 3 of 0.4.5 (legal lane): people and private bodies in the legal prose of courts and EU institutions.
English texts only.

The masker calls :func:`rule_spans` from ``Masker._en_r2_rule_names`` (one hook), only for a text read as English,
so a French output stays byte for byte the same. The forms come from the public writing style of the judgments of
the European Court of Human Rights (the Court's anonymisation practice: Rule 47 § 4 and Rule 33 of the Rules of
Court, "Mr A.B.", "Ms C.", a given name and the initial of the surname; the composition of the Court; the
applicant defined in brackets), of the courts of the United Kingdom (persons named by their capital initials,
"DM", "GL") and of the EU courts (parties named by initials). Every example in this file is invented.

People (kind PERSON):
1. A courtesy title before initials only: "Mr A.B.", "Ms C.", "Mrs Kh.Yu.", "Mr F.Ö.", "Dr C-G.E.", "Mr J",
   "Miss M"; initials glued to the surname ("Mr M.Fischbach"). The title stays readable. "Mr A. Smith" is left to
   the title rule (initials and a surname).
2. A given name, or a title and a name, then the initial of the surname: "Ms Zalvina B.", "Timur Kh.".
3. Initials alone in a person place: after a word for a person or a relative ("a witness, A.K.,", "his brother
   A.K.", "a friend, B.,"), before a verb of what a person says or does ("A.K. stated", "DM telephoned"), with a
   possessive ("A.K.'s statement", "M.'s injuries"), in a list with such a person, and every other use in the text
   of a group of initials that this text gives to a person. A dotted abbreviation of English prose ("U.S.",
   "e.g.", "Ph.D.", "S.A."), a known acronym, a group used after "the", a lettered heading ("B. The facts") and a
   party of a cited case ("R. v. Smith") are never a person.
4. A name in apposition to a word for a person or a relative ("his brother, Hüseyin Kaya,", "a neighbour, Ivana
   Petrović", "a witness called Brannick"); after a plural word, the names of the list ("his children, Ayla,
   Deniz and Umut").
5. The names that the opening paragraph defines as the applicant or the applicants: "by a Ruritanian national,
   Tavrek Olminsky ("the applicant")", "by Ayla Kaya, Deniz Kaya and Umut Kaya ("the applicants")".
6. The members of the Court in the composition paragraph: "sitting as a Chamber composed of: <name>, President,
   <name>, <name>, judges, and <name>, Section Registrar".
Bodies (kind ORG):
7. An applicant company, association or party defined in brackets: "<name> ("the applicant company")".
8. A firm of solicitors named as the representative: "represented by <firm>, solicitors in London", "Ms X of
   <firm>, a solicitor practising in Leeds".
9. A private organisation named after its kind: "an illegal armed organisation, the <name> (the <name>)",
   "membership of the <ACRONYM>", "the company <name>", "the newspaper <name>", "<name>, a non-governmental
   organisation", and the acronym that the text declares for it. A public body (ministry, office, agency, board,
   police, army, court) is never one of them.

All patterns are linear: literal alternations and bounded repeats, no nested quantifier on the same characters.
Each rule runs only when its cue is in the text.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from . import en_orgs
from . import locale as lc
from .normalize import finditer_at, fold_word

__all__ = ["rule_spans", "person_spans"]

_SP = "[ \u00a0\uf020]"  # \uf020: a space of some PDF exports
# The capitals and the small letters of the Latin alphabets of the EU languages (Latin-1 and Latin Extended-A).
_UC = ("A-ZÀ-ÖØ-ÞĀĂĄĆĈĊČĎĐĒĔĖĘĚĜĞĠĢĤĦĨĪĬĮİĲĴĶĹĻĽĿŁŃŅŇŊŌŎŐŒŔŖŘŚŜŞŠŢŤŦŨŪŬŮŰŲŴŶŸŹŻŽ")
_LC = ("a-zß-öø-ÿāăąćĉċčďđēĕėęěĝğġģĥħĩīĭįıĳĵķĸĺļľŀłńņňŉŋōŏőœŕŗřśŝşšţťŧũūŭůűųŵŷźżž")
# A name word: a capital (any alphabet of Latin script with its accents), then letters, apostrophes and hyphens.
_WORD = r"[^\W\d_][\w'’\-‐‑]*"
_COURTESY = r"(?:Mr|Mrs|Ms|Mx|Miss|Messrs|Mme|Mlle|Dr|Prof)"
_COURTESY_LOW = frozenset({"mr", "mrs", "ms", "mx", "miss", "messrs", "mme", "mlle", "dr", "prof"})
_HYPHENS = "-‐‑"


@lru_cache(maxsize=1)
def _bundle():
    return lc.bundle("en")


def _low(word: str) -> str:
    return fold_word(word).lower()


def _english_word(word: str) -> bool:
    """An ordinary English word: the public dictionary or the Shield English lists (first names left out)."""
    from . import en_cross_guard  # local: en_cross_guard imports locale
    from . import en_people_r2 as enr2

    low = _low(word)
    return en_cross_guard.dictionary_word(low) or enr2._english_word(low, _bundle())


def _possessive_before(text: str, s: int) -> bool:
    """The word right before ``s`` is a possessive ("the tenant's EIN"): the group belongs to that person, it is
    not that person."""
    i = s
    while i > 0 and text[i - 1] in " \u00a0":
        i -= 1
    return text[max(0, i - 2):i] in ("'s", "’s") or text[max(0, i - 1):i] in ("'", "’")


def _word_before(text: str, s: int) -> tuple[str, int]:
    """The word right before ``s`` (spaces and one comma between), folded, and its start; ("", s) when none."""
    i = s
    while i > 0 and text[i - 1] in " \u00a0":
        i -= 1
    if i > 0 and text[i - 1] == ",":
        i -= 1
        while i > 0 and text[i - 1] in " \u00a0":
            i -= 1
    k = i
    while k > 0 and (text[k - 1].isalpha() or text[k - 1] in "-'’"):
        k -= 1
    w = text[k:i]
    if w.endswith(("'s", "’s")):
        w = w[:-2]
    return _low(w), k


_AFTER_WORD_RE = re.compile(_SP + r"{1,2}(" + _WORD + r")")


def _word_after(text: str, e: int) -> str:
    """The word right after ``e`` on the same line (spaces between), as written; "" when none."""
    m = _AFTER_WORD_RE.match(text, e)
    return m.group(1) if m else ""


def _name_like_next(word: str) -> bool:
    """``word`` after initials goes on with the name ("Mr A. Smith"): a capitalised word that is no English word."""
    return bool(word) and word[:1].isupper() and not word.isupper() and not _english_word(word)


def _line_start(text: str, s: int) -> bool:
    """``s`` is the first word of its line (a heading, a list item), with list marks or spaces before."""
    i = s
    while i > 0 and text[i - 1] in " \t\u00a0(•-*":
        i -= 1
    return i == 0 or text[i - 1] in "\r\n"


# ---------------------------------------------------------------------------
# Word lists
# ---------------------------------------------------------------------------

# Dotted abbreviations of English and legal prose that are never a person, as written (style guides of the EU
# Publications Office and of the Court; Latin, degree and title abbreviations; legal forms with full stops).
_NOT_INITIALS = frozenset("""
    U.S. U.K. E.U. U.N. U.S.A. U.S.S.R. U.A.E. N.B. P.S. A.D. B.C. A.M. P.M. I.D. C.E. E.E.C. E.C. E.C.S.C. O.J.
    N.A.T.O. S.A. N.V. B.V. S.p.A. S.r.l. S.A.R.L. S.R.L. S.A.S. S.C. P.L.C. L.L.C. L.L.P. L.P. P.C. P.A. N.A.
    J.S.C. Ph.D. M.D. J.D. B.A. M.A. B.Sc. M.Sc. D.Phil. M.B.A. M.P. Q.C. K.C. J.P. D.C. N.Y. L.A. A.Ş. T.C.
    K.K.T.C. A.E. A.G. Co. Ltd. Inc. No. Nos. Art. Arts. Vol. Ed. Eds. St. Nr. Tel. Op. Cit. Ibid. Id. Cf. Q.B.
    K.B. A.C. W.L.R. E.R. H.L. C.A. P.D. Ch. Fam. Ct. Crim. Civ. App. Supp.
""".split())
# Words before a capital letter with a full stop that make it a label, not an initial ("Annex B.", "Part C.").
_LETTER_LABELS = frozenset("""
    annex annexe appendix schedule part section article chapter exhibit table figure fig option grade class type
    group category point item note plan block box room flat cell wing building zone area phase stage level series
    list team unit form rule paragraph para clause title book volume vol division sub-section subsection count
    tab plot gate platform page row column model version track route tier sector district camp hall ward block
    letter photo photograph document doc tape cassette exhibit annex vitamin hepatitis protocol
    order subparagraph sub-paragraph subclause sub-clause indent limb ground question answer recital criterion
    condition step scenario variant lot attachment enclosure entry heading issue proposition finding conclusion
    principle factor element requirement test alternative situation hypothesis example proviso
""".split())
# Fix of the round 3 review (L10): the nouns of a place before a letter ("the town of N.", "the village K.", "in the
# district of S."): the letter stands for a place, so it is no person and no other use of it is learned from there.
_PLACE_NOUNS = frozenset("""
    town towns village villages city cities district districts region regions province provinces municipality
    county hamlet settlement suburb commune canton oblast island borough parish republic country area street
    river prison colony hospital clinic station airport port harbour harbor camp
""".split())
# Words before initials that name a person or a relative (apposition: "a witness, A.K."; or a plain modifier: "his
# brother A.K.", "officers A.K. and B.L."). Kinship words of the Oxford English Dictionary, the person words of the
# Court's judgments (witness, victim, co-accused, detainee) and of police and prison reports.
_PERSON_NOUNS = frozenset("""
    witness witnesses eyewitness eyewitnesses victim victims suspect suspects accused co-accused defendant
    co-defendant co-defendants detainee detainees prisoner prisoners inmate inmates cellmate cellmates convict
    informant informants complainant complainants claimant applicant applicants plaintiff petitioner deceased
    brother brothers sister sisters son sons daughter daughters father mother parent parents husband wife spouse
    widow widower partner fiancé fiancée fiance fiancee child children grandson granddaughter grandchild
    grandchildren grandfather grandmother grandparents uncle aunt nephew niece cousin cousins stepfather stepmother
    stepson stepdaughter stepbrother stepsister half-brother half-sister son-in-law daughter-in-law brother-in-law
    sister-in-law father-in-law mother-in-law relative relatives kinsman friend friends neighbour neighbours
    neighbor neighbors colleague colleagues co-worker co-workers acquaintance flatmate roommate lodger tenant
    landlord landlady employee employees worker workers guard guards warder warders officer officers policeman
    policemen policewoman gendarme gendarmes soldier soldiers serviceman servicemen investigator investigators
    prosecutor doctor doctors physician nurse midwife psychiatrist psychologist surgeon expert experts teacher
    pupil student students journalist journalists reporter editor lawyer advocate interpreter translator
    driver passenger passengers shopkeeper owner mayor headman villager villagers resident residents
    individual individuals person persons man men woman women boy boys girl girls minor minors baby girlfriend
    boyfriend lover companion mistress stepchild foster
""".split())
_PLURAL_NOUNS = frozenset("""
    witnesses eyewitnesses victims suspects co-defendants detainees prisoners inmates cellmates informants
    complainants applicants brothers sisters sons daughters parents children grandchildren grandparents cousins
    relatives friends neighbours neighbors colleagues co-workers employees workers guards warders officers
    policemen gendarmes soldiers servicemen investigators doctors experts students journalists passengers
    villagers residents individuals persons men women boys girls minors
""".split())
# Verbs of what a person says or does, after a name ("A.K. stated that ..."), from the reports of witness evidence
# in the Court's judgments.
_ACT_VERBS = frozenset("""
    stated states said says testified testifies told tells submitted submits alleged alleges claimed claims
    confirmed confirms denied denies explained explains added adds replied replies maintained maintains
    contended contends asserted asserts declared declares noted notes indicated indicates reported reports
    complained complains lodged lodges filed files appealed appeals applied applies asked asks requested requests
    refused refuses admitted admits agreed agrees identified identifies recognised recognized saw sees heard hears
    was were is are had has have did does died dies disappeared returned went came arrived left lived lives
    worked works signed signs wrote writes gave gives made makes received receives brought brings took takes
    attended attends visited visits met meets called calls informed informs answered answers acknowledged
    described describes recalled recalls insisted insists retracted withdrew withdraws stressed stresses
    telephoned phoned rang threatened attacked assaulted hit struck shot killed stabbed punched kicked pleaded
    confessed escaped fled refused remained stayed married divorced gave
""".split())
# Capital groups that are no initials in prose: common English and legal acronyms written without full stops.
_NOT_CAP_INITIALS = frozenset("""
    UK US USA EU UN TV OK ID IT PC DC QC KC MP JP AD BC CD DVD GP HM HMP HMRC NHS CPS DPP RAF GCHQ MOD
    BBC ITV RTE CEO CFO MD GM VAT PAYE ATM PIN SIM SMS DNA HIV AIDS IQ ECHR ECJ CJEU GC GDPR TFEU TEU OJ ECR EAT
    CPR PD FCO FBI CIA KGB FSB MVD OK OHCHR UNHCR ICRC NGO NGOs ICJ ICC USSR CIS NATO OSCE PACE CPT ECRI EEC EC
    EEA EFTA ECB EIB TV RSC RSI WLR AC QB KB EWCA EWHC UKHL UKSC CA HL CHR ICCPR UDHR UNCAT UNCRC CEDAW
    II III IV VI VII VIII IX XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI LLC LLP PLC LTD INC SA AG AB NV BV
    AS OY GMBH SPA SRL SAS SARL OOO ZAO OAO PAO AO TOV TOO AD EAD EOOD OOD DOO DD KFT ZRT UAB SIA OU
    AN AS AT BE BY DO GO HE IF IN IS ME MY NO OF ON OR SO TO UP WE YES THE AND FOR NOT BUT ALL ANY ARE WAS HAS
    HIS HER ITS OUR WHO MRS MR MS DR ST NB PS VS PP ED EDS NR TEL FAX REF
    EUR USD GBP FRF DEM ITL ESP TRL TRY RUB SUR PLN PLZ UAH BGN BGL RON ROL HUF CZK SKK HRK CHF SEK NOK DKK ISK GRD
    PTE BEF NLG ATS FIM IEP LUF CYP MTL EEK LVL LTL SIT MKD ALL AMD AZN AZM GEL MDL RSD YUM BAM BYN BYR KZT JPY CNY
    INR AUD CAD NZD ZAR BRL MXN ARS ECU XEU
""".split())
_DETERMINERS = frozenset({"the", "a", "an"})


# ---------------------------------------------------------------------------
# 1 to 3. Initials
# ---------------------------------------------------------------------------

# One initial: a capital and at most two small letters ("A", "Kh", "Yu", "Dzh" are the first letters of
# transliterated names), then a full stop; a hyphen may join two initials ("J.-P.", "C-G.").
_INI = r"(?:[^\W\d_][" + _HYPHENS + r"])?[^\W\d_]{1,3}\."
_RANK_TITLES = (r"Officer|Constable|Sergeant|Inspector|Detective|Corporal|Private|Witness|Judge|Captain|Major|"
                 r"Lieutenant|Colonel|Commissioner|Superintendent|PC|DC|DS|DI|WPC|WDC")
# One scan for the titles; the three forms below are tried at the end of each title.
_TITLE_ANY_RE = re.compile(r"(?<![\w.])(?P<title>" + _COURTESY + r"|" + _RANK_TITLES + r")\.?(?![a-z0-9])")
_COURTESY_ONLY_RE = re.compile(_COURTESY)
# Initials only after a courtesy title: "Mr A.B.", "Mrs Kh.Yu.".
_TITLE_INI_RE = re.compile(
    _SP + r"{1,2}(?P<ini>" + _INI + r"(?:[" + _HYPHENS + r"]?" + _INI + r"|" + _SP + r"(?=[^\W\d_]{1,3}\.)" + _INI
    + r"){0,3})"
)
# A title before a capital without its full stop: "Mr J Grainger", "Miss M", "Officer M" (initials written without
# stops).
_TITLE_LETTER_RE = re.compile(
    _SP + r"{1,2}(?P<ini>[A-Z])(?![\w.'’])(?:" + _SP + r"(?P<sur>(?:Ma?c|O['’])?[A-Z][\w'’\-]+))?"
)
# Initials glued to the surname: "Mr M.Fennbach", "MrL.Brannwick" (a text extracted from a PDF).
# Fix of the round 3 review (L12): two or three capitals after a courtesy title ("Mr AB", "Ms KLM said"): the initials
# of a person written without full stops. Roman numerals are left out ("Mr II" is no person).
_TITLE_CAPS_RE = re.compile(_SP + r"{1,2}(?P<ini>[A-Z]{2,3})(?![\w'’\-/&])(?!\.[\w])")
_GLUED_RE = re.compile(_SP + r"?(?P<name>(?:[" + _UC + r"]\.){1,3}(?:Ma?c|O['’])?[" + _UC + r"][" + _LC
                       + r"][\w'’\-]+)")
# A group of initials alone: two to four initials with no space ("A.K.", "Kh.A.", "J.-P."), or single capitals with
# one space between them ("L. R.", "K. K."), a possessive "'s" allowed after it.
_GROUP_RE = re.compile(
    r"(?<![\w.\-'’‐‑])(?P<g>" + _INI + r"(?:[" + _HYPHENS + r"]?" + _INI + r"){1,3}|[A-Z]\.(?:" + _SP + r"[A-Z]\.){1,2})"
    r"(?![\w])(?!['’](?!s(?![\w])))"
)
_INI_ASCII = r"(?:[A-Z]-)?[A-Z][a-z]{0,2}\."
_GROUP_ASCII_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-'])(?P<g>" + _INI_ASCII + r"(?:-?" + _INI_ASCII + r"){1,3}|[A-Z]\.(?: [A-Z]\.){1,2})"
    r"(?![A-Za-z0-9_])(?!'(?!s(?![A-Za-z0-9_])))", re.ASCII
)
_SINGLE_RE = re.compile(r"(?<![\w.\-'’‐‑])(?P<g>[^\W\d_]\.)(?![\w])(?!['’](?!s(?![\w])))")
_SINGLE_ASCII_RE = re.compile(r"(?<![A-Za-z0-9_.\-'])(?P<g>[A-Z]\.)(?![A-Za-z0-9_])(?!'(?!s(?![A-Za-z0-9_])))", re.ASCII)
_CAPS_RE = re.compile(r"(?<![\w.\-/&'’‐‑])(?P<g>[A-Z]{2,3})(?![\w\-/&])(?!['’](?!s(?![\w])))")
_ROMAN_RE = re.compile(r"[IVX]+|X?L|XL?X*|C|CC")  # the numbers of parts, chapters and sections ("Part II")
_VERB_AFTER_RE = re.compile(r"\.?" + _SP + r"{1,2}(?:also" + _SP + r"|then" + _SP + r"|later" + _SP
                            + r"|subsequently" + _SP + r"|allegedly" + _SP + r")?([a-z]+)")
_POSS_AFTER_RE = re.compile(r"\.?['’]s(?![\w])")
_LIST_GAP_RE = re.compile(r"(?:" + _SP + r"\([^()\n]{1,30}\))?,?" + _SP + r"{0,2}(?:(?:and|or|&)" + _SP + r"{1,2})?")
_CASE_V_AFTER_RE = re.compile(_SP + r"{1,2}v\.?" + _SP)
_DECLARED_RE = re.compile(r"[(“\"‘']" + _SP + r"?(?:the" + _SP + r")?$")


def _initials_ok(group: str, alone: bool = True) -> bool:
    """``group`` ("A.K.", "Kh.Yu.", "F.Ö.") is a set of initials: each part a capital and small letters, at most
    three letters. ``alone`` (no courtesy title before it): not a dotted abbreviation of English prose either."""
    parts = [p for p in re.split(r"[.\-‐‑ \u00a0]", group) if p]
    if not parts:
        return False
    for p in parts:
        if not p[0].isupper() or len(p) > 3 or (len(p) > 1 and not p[1:].islower()):
            return False
    return not alone or re.sub(r"[ \u00a0]", "", group) not in _NOT_INITIALS


def _compact(group: str) -> str:
    return re.sub(r"[ \u00a0]", "", group).rstrip(".")


# Fix of the round 3 review (L19): the rank words that are also ordinary adjectives of English ("private shares",
# "major roads").
_ADJECTIVE_RANKS = frozenset({"Private", "Major"})


def _rank_letter_is_no_initial(title: str, m) -> bool:
    """Review L19, for a rank word and a capital letter (``m`` of ``_TITLE_LETTER_RE``). The pronoun "I" alone is
    no initial ("As Judge I held that ..."): a capitalised word must follow it ("Judge I <Surname>"). After
    "Private" and "Major", which are also adjectives, the word after the letter is tested as a word: a noun that
    follows a rank word in legal and business English (``locale._rank_noun``) makes the whole group a class or a
    category ("Private A Shares", "Major A Roads"), no person. A surname that is also a dictionary word stays a
    person ("Major B <Surname>")."""
    sur = m.group("sur")
    if sur and not sur.isupper():
        return title in _ADJECTIVE_RANKS and lc._rank_noun(sur, _bundle())
    return m.group("ini") == "I"


_TITLE_FIRSTS = (
    "Mr", "Ms", "Mx", "Miss", "Messrs", "Mme", "Mlle", "Dr", "Prof",
    "Officer", "Constable", "Sergeant", "Inspector", "Detective", "Corporal", "Private",
    "Witness", "Judge", "Captain", "Major", "Lieutenant", "Colonel", "Commissioner",
    "Superintendent", "PC", "DC", "DS", "DI", "WPC", "WDC",
)
_TWO_UPPER_RE = re.compile(r"[A-Z]{2}")


def _title_initials(text: str, out: list, known: set, prot=None) -> None:
    b = _bundle()
    n_text = len(text)
    for t in finditer_at(_TITLE_ANY_RE, text, _TITLE_FIRSTS):
        te = t.end()
        # Fast skip for ordinary "Mr John Smith" / "Judge Harrison": none of the 4 initial patterns can match
        # when the next token starts with a capital + lowercase letter and has no dot within 4 chars.
        q = te
        if q < n_text and text[q] in " \u00a0\uf020":
            q += 1
            if q < n_text and text[q] in " \u00a0\uf020":
                q += 1
        if q + 1 < n_text and text[q + 1].islower() and "." not in text[q + 1:q + 5]:
            continue
        title = t.group("title")
        if prot is not None and prot(t.start(), t.end() + 2):
            continue  # review L11: nothing is read or learned on protected legal text
        courtesy = _COURTESY_ONLY_RE.fullmatch(title) is not None
        m = _TITLE_INI_RE.match(text, t.end()) if courtesy else None
        if m is not None:
            ini = m.group("ini")
            s, e = m.start("ini"), m.end("ini")
            if _initials_ok(ini, alone=False) and not text[e:e + 1].isalpha() \
                    and not _name_like_next(_word_after(text, e)):
                # "Mr A. Smith": initials and a surname, the title rule takes the whole name
                out.append((s, e - 1, "PERSON", "title_initials"))  # the last full stop stays in the text
                known.add(_compact(ini))
                continue
        m = _TITLE_LETTER_RE.match(text, t.end())
        if m is not None and not courtesy and _rank_letter_is_no_initial(title, m):
            continue  # review L19: "As Judge I held", "Private A Shares", "Major A Roads"
        if m is not None:
            sur = m.group("sur")
            if sur:
                low = _low(sur)
                if not (sur.isupper() or low in b.stopwords or low in b.months_days or lc.legal_form(sur, b)):
                    out.append((m.start("ini"), m.end("sur"), "PERSON", "title_initials"))
            else:
                out.append((m.start("ini"), m.end("ini"), "PERSON", "title_initials"))
                known.add(m.group("ini"))
            continue
        m = _TITLE_CAPS_RE.match(text, t.end()) if courtesy else None
        if m is not None and not _ROMAN_RE.fullmatch(m.group("ini")):
            out.append((m.start("ini"), m.end("ini"), "PERSON", "title_initials"))
            known.add(m.group("ini"))
            continue
        if title in ("Mr", "Mrs", "Ms", "Dr"):
            m = _GLUED_RE.match(text, t.end())
            if m is not None:
                out.append((m.start("name"), m.end("name"), "PERSON", "title_initials"))


# The initial of a surname after a name: a space, a capital and at most two small letters, a full stop.
_TRAIL_INI_RE = re.compile(_SP + r"(?P<ini>[^\W\d_]{1,3})\.(?![\w'’])")
_WORD_BACK_RE = re.compile(r"(" + _WORD + r")\.?" + _SP + r"{1,2}$")


_GIVEN_SHAPE_RE = re.compile(r"[" + _UC + r"][" + _LC + r"]{2,}(?:[\-‐‑'’][" + _UC + r"]?[" + _LC + r"]+)*")


def _unlisted_given(text: str, words: list, m) -> Optional[int]:
    """Review L41: the start of a given name outside the lexicon before a trailing initial, or None. ``words``:
    the capitalised words back from the initial (nearest first). The nearest word must have the shape of a name
    (a capital and small letters, three letters or more) and be no English word, place, role or known acronym. The
    pair must stand where a person stands (a person word before it, a verb of a person, a possessive or a relative
    after it). The letter that the law reports write after the surname of a judge ("<Surname> J.") needs the
    person word before it; a determiner before the pair makes it a thing."""
    b = _bundle()
    start = None
    for ws, word in words:
        low = _low(word)
        if _GIVEN_SHAPE_RE.fullmatch(word) is None or low in b.places or low in b.roles or low in b.legal_terms or low in b.org_generic \
                or low in b.org_suffixes or low in _PERSON_NOUNS or _known_acronym(word) or _english_word(word) \
                or _TREATY_ADJ_LIKE.fullmatch(word) or _public_name([word]) or _foreign_public_word(word):
            break
        start = ws
    if start is None:
        return None
    w, _k = _word_before(text, start)
    if w in _DETERMINERS or w in _LETTER_LABELS or _place_letter(text, start):
        return None
    s, e = start, m.end("ini") + 1
    person_before = w in _PERSON_NOUNS and not _possessive_before(text, start)
    if m.group("ini") == "J":
        return start if person_before else None
    return start if person_before or _person_place(text, s, e, True) else None


def _trailing_initial(text: str, out: list) -> None:
    b = _bundle()
    for m in _TRAIL_INI_RE.finditer(text):
        ini = m.group("ini")
        if not ini[:1].isupper() or (len(ini) > 1 and not ini[1:].islower()) or ini + "." in _NOT_INITIALS:
            continue  # "Commission No.": an abbreviation, not the initial of a surname
        if len(ini) > 1 and (_EU_FORM_FULL_RE.fullmatch(ini + ".") or _EU_FORM_FULL_RE.fullmatch(ini)
                             or lc.legal_form(ini + ".", b) or lc.legal_form(ini, b)):
            continue  # review L38: "<Given name> Kft.", "<Given name> Zrt.": a legal form, the company rules read it
        if _name_like_next(_word_after(text, m.end())):
            continue  # "Zalvina B. Kaya": a middle initial, the name rules take the whole name
        if _CASE_V_AFTER_RE.match(text, m.end()):
            continue  # "Smith R. v. Jones": a citation
        # the name words before the initial (at most three), back to a courtesy title or to the line start
        pos = m.start() + 1
        words: list[tuple[int, str]] = []
        titled = False
        while len(words) < 3:
            w = _WORD_BACK_RE.search(text, max(0, pos - 40), pos)
            if w is None:
                break
            word = w.group(1)
            low = _low(word)
            if low in _COURTESY_LOW and word[:1].isupper():
                titled = True
                break
            if w.group(0).rstrip(" \u00a0\uf020").endswith("."):
                break  # "residing at Brackenmoor. Commission No.": a full stop ends the sentence before the name.
                # Review L21: also for the first word back ("... met <Given name>. B. The facts": two sentences)
            if not word[:1].isupper() or word.isupper() or low in b.titles or low in b.months_days \
                    or low in b.stopwords or lc.legal_form(word, b) or low in _LETTER_LABELS:
                break
            words.append((w.start(1), word))
            pos = w.start(1)
        if not words:
            continue
        first_start, first = words[-1]
        if not titled:
            if _low(first) not in b.all_first_names or _english_word(first):
                # "Annex B.", "Grade A.": a label and a letter. Review L41: a given name that is not in the lexicon
                # ("Zalvina B. stated") is read when the word next to the initial is no word of English, no
                # place and no acronym, and the pair stands where a person stands
                got = _unlisted_given(text, words, m)
                if got is None:
                    continue
                first_start = got
        out.append((first_start, m.end("ini"), "PERSON", "trailing_initial"))


_RELATION_AFTER_RE = re.compile(
    r"\.?," + _SP + r"{1,2}(?:(?:the|his|her|their|its|a|an)" + _SP + r"+)?(?:(?:applicant|applicants|first" + _SP
    + r"+applicant|second" + _SP + r"+applicant|victim|deceased)['’]s?" + _SP + r"+)?(?P<n>[a-z][a-z\-]+)")
_CERTAIN_BEFORE_RE = re.compile(r"(?i:\ba" + _SP + r"+certain)" + _SP + r"+$")


# Verbs that an acronym takes as often as a person ("KYC is", "VAT was", "the DLP had"): no person evidence for a
# group of capitals without full stops.
_COPULAS = frozenset({"was", "were", "is", "are", "had", "has", "have", "did", "does", "made", "makes", "gave",
                      "gives", "took", "takes", "came", "went", "left", "remained", "stayed", "received", "receives"})


def _person_place(text: str, s: int, e: int, dotted: bool) -> bool:
    """The initials at ``text[s:e]`` stand where a person stands: after a person word or "a certain", before a
    verb of a person, with a possessive, or before an apposition that names a relative or a role ("P.M., the
    applicant's mother"). For capitals without full stops ("DM") a copula or an auxiliary is no evidence."""
    w, _k = _word_before(text, s)
    if (w in _PERSON_NOUNS and not _possessive_before(text, s)) or _CERTAIN_BEFORE_RE.search(text, max(0, s - 14), s):
        return True
    v = _VERB_AFTER_RE.match(text, e)
    if v is not None and v.group(1) in _ACT_VERBS and (dotted or v.group(1) not in _COPULAS):
        return True
    r = _RELATION_AFTER_RE.match(text, e - 1 if dotted and text[e - 1:e] == "." else e)
    if r is not None and r.group("n") in _PERSON_NOUNS:
        return True
    return _POSS_AFTER_RE.match(text, e - 1 if dotted and text[e - 1:e] == "." else e) is not None


def _strong_person_place(text: str, s: int, e: int) -> bool:
    """A person word or "a certain" right before, or a relative or a role in apposition right after."""
    w, _k = _word_before(text, s)
    if (w in _PERSON_NOUNS and not _possessive_before(text, s)) or _CERTAIN_BEFORE_RE.search(text, max(0, s - 14), s):
        return True
    r = _RELATION_AFTER_RE.match(text, e - 1 if text[e - 1:e] == "." else e)
    return r is not None and r.group("n") in _PERSON_NOUNS


_MID_BEFORE_RE = re.compile(r"(?<![\w'’\-])[a-z][a-z'’\-]*" + _SP + r"{1,2}$")
# Fix of the round 3 review (L10): a number right after the letter makes it the mark of an order, a rule or a
# section ("under O. 53", "r. 12"), never an initial; only a lower-case word goes on with the sentence.
_MID_AFTER_RE = re.compile(_SP + r"{1,2}(?!v\.?" + _SP + r")[a-z]")


def _mid_sentence_letter(text: str, s: int, e: int) -> bool:
    """A capital with its full stop inside a sentence: a lower-case word before it and a lower-case word after it
    ("met with M. on 2 July", "the children P. and J. be taken"): an initial, not a sentence end."""
    return _MID_BEFORE_RE.search(text, max(0, s - 30), s) is not None and _MID_AFTER_RE.match(text, e) is not None


def _place_letter(text: str, s: int) -> bool:
    """A place noun right before the letter at ``s``, "of" allowed between them ("the town of N.", "village K.")."""
    w, k = _word_before(text, s)
    if w == "of":
        w, k = _word_before(text, k)
    return w in _PLACE_NOUNS


# The single letters that the law reports write after the surname of a judge ("<Surname> J.", "<Surname> P.",
# "<Surname> C.", "<Surname> B."): Justice, President, Chancellor, Baron.
_JUDGE_LETTERS = frozenset("JPCB")


def _judge_mark(text: str, s: int) -> bool:
    """The letter at ``s`` is the mark of a judge after a surname ("<Surname> J."), not the initial of a person of
    the file: one of the judicial letters, right after a capitalised word that is no first name of the lexicon
    ("<Given name> J." is a given name and the initial of the surname), no person word, no courtesy title and no
    first word of a sentence ("Neither J. nor ...", "As J. said")."""
    if text[s:s + 1] not in _JUDGE_LETTERS or s < 2 or text[s - 1] not in " \u00a0" or not text[s - 2].isalpha():
        return False
    w, k = _word_before(text, s)
    b = _bundle()
    return text[k:k + 1].isupper() and w not in _PERSON_NOUNS and w not in _COURTESY_LOW \
        and w not in b.stopwords and w not in b.all_first_names


_SHORT_NUMBER_BEFORE_RE = re.compile(r"(?<![\d.,/])\d{1,3}[ \u00a0]*$")


def _excluded_letter(text: str, s: int, e: int, caps: bool = False) -> bool:
    """A capital letter or a group that is a label, a party of a cited case or the letter of a numbered thing
    ("Annex B.", "room 12 B.", "R. v. Smith")."""
    w, _k = _word_before(text, s)
    if w in _LETTER_LABELS or w in ("no", "nos", "number", "page", "pp", "p"):
        return True
    if not caps and _SHORT_NUMBER_BEFORE_RE.search(text, max(0, s - 6), s):
        return True
    if _CASE_V_AFTER_RE.match(text, e):
        return True  # "R. v. Smith", "I. v. Ruritania": a party of a cited case
    return False


# Round 3 merge: an amount right before a group of capitals ("$2.8M ARR", "96.4% SLA", "€1,200 ADR"): the group is a
# unit or a measure of the text, never the initials of a person. A plain number or a year is no amount ("On 22 April
# 2029 DM telephoned"). Fix of the round 3 review (M03): only a number with a currency sign or a percent sign is an
# amount; the number of a clause or a dotted date ("clause 4.2 DM", "on 12.03 DM") is none.
_AMOUNT_BEFORE_RE = re.compile(r"(?:[$€£¥][ \u00a0]?\d[\d.,]*(?:[kKmMbB]|bn|mn)?|(?<![\w.,])\d[\d.,]*[ \u00a0]?%)"
                               + _SP + r"{0,2}$")


def _person_before_bracket(text: str, s: int) -> bool:
    """A person word stands right before the bracket or the quote that opens before ``s`` ('her partner ("DM")',
    "the second witness (AB)"): the group in the bracket names that person, it is no acronym of a body."""
    m = _DECLARED_RE.search(text, max(0, s - 8), s)
    if m is None:
        return False
    k = m.start()
    while k > 0 and text[k - 1] in " \u00a0(“\"‘'":
        k -= 1
    w, _k = _word_before(text, k)
    return w in _PERSON_NOUNS and not _possessive_before(text, k)


_ABBR_AFTER_NAME_RE = re.compile(r"[^\W\d_][\w'’\-]*,?" + _SP + r"{1,2}$")


def _abbreviation_place(text: str, s: int) -> bool:
    """A group of the abbreviation list at ``s`` stands where the abbreviation stands: after a determiner ("a
    J.D.", "the S.A."), or right after a capitalised word that is no first word of a sentence, with or without a
    comma ("<name>, M.D.", "<name> S.A."): a degree or a legal form after a name."""
    w, k = _word_before(text, s)
    if not w:
        return False
    if w in _DETERMINERS:
        return True
    if not text[k:k + 1].isupper() or _ABBR_AFTER_NAME_RE.search(text, max(0, s - 60), s) is None:
        return False
    b = _bundle()
    if w in b.stopwords or w in _PERSON_NOUNS or w in _COURTESY_LOW:
        return False
    comma = text[:s].rstrip(" \u00a0").endswith(",")
    return comma or w in b.all_first_names or not _english_word(w)  # "Yesterday J.D. said": a sentence start


def _context_initials(text: str, out: list, known: set, prot=None) -> None:
    """Rule 3: dotted groups ("A.K."), single dotted capitals ("B.") and capital groups ("DM"). ``prot(s, e)``:
    the place is protected legal text (a citation, a court); nothing is read or learned there."""
    found: list[list] = []  # [start, end, group, kind, in a person place]
    if "." in text:
        ascii_only = text.isascii()
        if ascii_only:
            # Anchor dotted initials on "." using C str.find instead of scanning 300KB with two regexes.
            n_t = len(text)
            grp_last = -1
            dot = text.find(".")
            while dot >= 0:
                # Single capital + "." ("B.")
                if dot >= 1 and "A" <= text[dot - 1] <= "Z":
                    ms = _SINGLE_ASCII_RE.match(text, dot - 1)
                    if ms is not None:
                        g = ms.group("g")
                        s, e = ms.start("g"), ms.end("g")
                        if not (_excluded_letter(text, s, e) or _line_start(text, s) or _place_letter(text, s)
                                or (prot is not None and prot(s, e))):
                            nxt = _word_after(text, e)
                            if not (nxt and nxt[:1].isupper() and not _english_word(nxt)):
                                ok = _person_place(text, s, e, True) or _mid_sentence_letter(text, s, e)
                                found.append([s, e, g[0], "single", ok])
                # Dotted group ("A.K.", "Kh.Yu.", "J.-P.", "L. R.")
                if dot >= grp_last and dot >= 1 and text[dot - 1].isalpha():
                    lo = max(0, dot - 5)
                    # find earliest capital within 5 chars before this dot
                    mg = None
                    for cand_s in range(lo, dot):
                        if cand_s >= grp_last and "A" <= text[cand_s] <= "Z":
                            mg = _GROUP_ASCII_RE.match(text, cand_s)
                            if mg is not None and mg.end() > dot:
                                break
                            mg = None
                    if mg is not None:
                        grp_last = mg.end()
                        g = mg.group("g")
                        if _initials_ok(g, alone=False):
                            s, e = mg.start("g"), mg.end("g")
                            if not (_excluded_letter(text, s, e) or (prot is not None and prot(s, e))):
                                if _initials_ok(g) or _strong_person_place(text, s, e) \
                                        or (_compact(g) in known and not _abbreviation_place(text, s)):
                                    found.append([s, e, _compact(g), "dotted",
                                                  _compact(g) in known or _person_place(text, s, e, True)])
                dot = text.find(".", dot + 1)
        else:
            for m in _GROUP_RE.finditer(text):
                g = m.group("g")
                if not _initials_ok(g, alone=False):
                    continue
                s, e = m.start("g"), m.end("g")
                if _excluded_letter(text, s, e) or prot is not None and prot(s, e):
                    continue
                if not _initials_ok(g) and not _strong_person_place(text, s, e) \
                        and (_compact(g) not in known or _abbreviation_place(text, s)):
                    continue  # "U.S.", "P.M.": an abbreviation, unless a person word stands with it. Review L13: or
                    # unless a courtesy title already gave that group to a person of this text ("Mr J.D." ... "J.D.
                    # said"); the degree or the form after a name or a determiner stays an abbreviation
                found.append([s, e, _compact(g), "dotted", _compact(g) in known or _person_place(text, s, e, True)])
            for m in _SINGLE_RE.finditer(text):
                g = m.group("g")
                s, e = m.start("g"), m.end("g")
                if not g[0].isupper() or _excluded_letter(text, s, e) or _line_start(text, s):
                    continue
                if _place_letter(text, s) or prot is not None and prot(s, e):
                    continue  # review L10: "the town of N.": a place, no person
                nxt = _word_after(text, e)
                if nxt and nxt[:1].isupper() and not _english_word(nxt):
                    continue  # "B. Kaya": an initial before a surname, the name rules read it
                ok = _person_place(text, s, e, True) or _mid_sentence_letter(text, s, e)
                found.append([s, e, g[0], "single", ok])
    b = _bundle()
    caps_seen: dict[str, list] = {}
    if _TWO_UPPER_RE.search(text):
        for m in _CAPS_RE.finditer(text):
            g = m.group("g")
            if g in _NOT_CAP_INITIALS and g not in known or _ROMAN_RE.fullmatch(g):
                continue  # (a group of that list that a courtesy title gave to a person is read in person places only)
            s, e = m.start("g"), m.end("g")
            if prot is not None and prot(s, e):
                continue
            caps_seen.setdefault(g, []).append((s, e))
    declared_person: set[int] = set()
    for g, places in caps_seen.items():
        # a group the text writes after a determiner or declares in brackets is an acronym of a body ("the DLP",
        # "(the “NBI”)"); a group inside a line of capitals is a heading
        org_like = False
        measures: set[int] = set()
        for s, e in places:
            if _AMOUNT_BEFORE_RE.search(text, max(0, s - 16), s):
                # round 3 merge: a group the text writes after an amount ("$2.8M ARR", "96% SLA") is a measure,
                # also where a person word stands before it ("partner ARR"). Review M03: a group that a courtesy
                # title gave to a person ("Mr DM") loses that one place only, never its other uses
                if g not in known:
                    org_like = True
                    break
                measures.add(s)
                continue
            w, _k = _word_before(text, s)
            if w in _DETERMINERS or _DECLARED_RE.search(text, max(0, s - 8), s):
                if g in known or _person_before_bracket(text, s):
                    # review L12: a group that a courtesy title already gave to a person ("Mr AB"), or declared
                    # right after a person word ('her partner ("DM")'), is that person
                    if w not in _DETERMINERS:
                        declared_person.add(s)
                    continue
                org_like = True
                break
        if org_like:
            continue
        if measures:
            places = caps_seen[g] = [(s, e) for s, e in places if s not in measures]
        if g.lower() in b.acronyms and not any(_word_before(text, s)[0] in _PERSON_NOUNS
                                               and not _possessive_before(text, s) for s, e in places):
            continue  # a known acronym is a person only when a person word stands right before it once ("his
            # brother, AM,"); then its other uses are that person too
        for s, e in places:
            before = text[max(0, s - 30):s]
            after = text[e:e + 30]
            if re.search(r"[A-Z]{2,}[ \u00a0]*$", before) or re.match(r"[ \u00a0]*[A-Z]{2,}", after):
                continue  # inside a run of capitals
            if _excluded_letter(text, s, e, caps=True) or g in ("AM", "PM") and re.search(r"\d[ \u00a0]?$", text[max(0, s - 3):s]):
                continue
            if re.match(r"[ \u00a0]?\d", text[e:e + 2]):
                continue  # "FRF 10,000", "TRL 5,000": an amount
            found.append([s, e, g, "caps", g in known and g not in _NOT_CAP_INITIALS or s in declared_person
                          or _person_place(text, s, e, False)])
    # a group of capitals with only verb evidence ("ZW explained the order") is a person when the text gives it
    # that place twice or more, or a stronger place once (a person word before it, a possessive, an apposition)
    caps_votes: dict[str, list[bool]] = {}
    for item in found:
        if item[3] == "caps" and item[4]:
            caps_votes.setdefault(item[2], []).append(item[0] in declared_person
                                                      or _strong_person_place(text, item[0], item[1])
                                                      or _POSS_AFTER_RE.match(text, item[1]) is not None)
    for item in found:
        if item[3] == "caps" and item[4] and item[2] not in known:
            votes = caps_votes.get(item[2], [])
            if len(votes) < 2 and not any(votes):
                item[4] = False
    found.sort()
    # a list of initials with one person place: "officers A.K., B.L. and C.M. stated", "L. R., K. R. (their son) and K. K."
    # 0.4.6 (Track 3): propagate over non-single groups only so single-letter sub-initials inside "L. R." never block
    # adjacency between neighbouring groups.
    groups = [item for item in found if item[3] != "single"]
    for _round in range(3):
        for i in range(len(groups)):
            if groups[i][4]:
                continue
            for j in (i - 1, i + 1):
                if not 0 <= j < len(groups) or not groups[j][4]:
                    continue
                a, z = (groups[j], groups[i]) if j < i else (groups[i], groups[j])
                gap = text[a[1]:z[0]]
                if _LIST_GAP_RE.fullmatch(gap) is not None and gap.strip(" \u00a0"):
                    groups[i][4] = True
                    break
    for s, e, g, kind, ok in found:
        if ok:
            known.add(g)
    for s, e, g, kind, ok in found:
        if not (ok or g in known and g not in _NOT_CAP_INITIALS):
            continue
        if kind == "single" and not ok and (_word_before(text, s)[0] in _DETERMINERS or _judge_mark(text, s)):
            continue  # "the B.": no person; review L11: "<Surname> J.": the mark of a judge, not the "J" of "Mr J"
        end = e - 1 if text[e - 1] == "." else e
        out.append((s, end, "PERSON", "context_initials"))


# ---------------------------------------------------------------------------
# 4. Names in apposition
# ---------------------------------------------------------------------------

_PARTICLES = frozenset({"de", "da", "di", "del", "della", "der", "den", "van", "von", "du", "le", "la", "bin",
                        "ibn", "al", "el", "ben", "ter", "ten", "y", "zu", "ap", "ab", "dos", "das"})
_APPOS_GAP_RE = re.compile(r"(?:," + _SP + r"{1,2}|" + _SP + r"{1,2}(?:(?:called|named)" + _SP + r"{1,2})?)(?=[^\W\d_])")
_LOWER_WORD_RE = re.compile(r"(?<![\w\-'’])[" + _LC + r"][" + _LC + r"\-]*(?![\w'’])")
_LOWER_WORD_ASCII_RE = re.compile(r"(?<![A-Za-z0-9_\-'])[a-z][a-z\-]*(?![A-Za-z0-9_'])", re.ASCII)


def _lower_words(text: str) -> list[tuple[int, int, str]]:
    """The words in small letters that the rules look for (the person words, the kinds of bodies, the family, firm,
    group and member words), with their places: one scan of the text that several rules share (a set lookup per
    word is faster than a long alternation of literal words)."""
    keys = _index_keys()
    rx = _LOWER_WORD_ASCII_RE if text.isascii() else _LOWER_WORD_RE
    return [(m.start(), m.end(), w) for m in rx.finditer(text) if (w := m.group()) in keys]


@lru_cache(maxsize=1)
def _index_keys() -> frozenset:
    return frozenset(_PERSON_NOUNS | _KIND_WORDS | set(_KIND_PAIRS.values()) | _FAMILY_WORDS | _FIRM_KIND_WORDS
                     | _COLLECTIVE_WORDS | _MEMBER_WORDS | _KIND_AFTER_WORDS)


_NAME_TOK_RE = re.compile(r"(" + _WORD + r")")
_NAME_GAP_RE = re.compile(_SP + r"(?=[^\W\d_])")


def _name_at(text: str, pos: int, max_words: int = 4) -> Optional[tuple[int, list[str]]]:
    """The end of a name that starts at ``pos`` and its words: capitalised words, particles between them, on one
    line, at most ``max_words`` capitalised words."""
    words: list[str] = []
    k = pos
    end = None
    caps = 0
    while caps < max_words:
        m = _NAME_TOK_RE.match(text, k)
        if m is None:
            break
        w = m.group(1)
        if w[:1].isupper():
            if w.isupper() and len(w) > 1 and not caps:
                return None  # a word in capitals is a heading or an acronym
            words.append(w)
            caps += 1
            end = m.end()
        elif w.lower() in _PARTICLES and caps:
            words.append(w)
        else:
            break
        g = _NAME_GAP_RE.match(text, m.end())
        if g is None:
            break
        k = g.end()
    if end is None:
        return None
    while words and not words[-1][:1].isupper():
        words.pop()
    return end, words


def _person_name_ok(words: list[str], strict_first: bool = True) -> bool:
    """The capitalised words are a person's name: no title, role, month, legal form or company word; the first
    word a given name of the lexicon or no English word (``strict_first``); not only places."""
    b = _bundle()
    caps = [re.sub(r"['’]s$", "", w) for w in words if w[:1].isupper()]
    if not caps:
        return False
    for core in caps:
        low = _low(core)
        if low in b.titles or low in b.months_days or low in b.stopwords or low in b.roles \
                or low in b.legal_terms or low in b.org_suffixes or low in b.org_generic or lc.legal_form(core, b):
            return False
        if low in _PERSON_NOUNS:
            return False
    flow = _low(caps[0])
    if strict_first and flow not in b.all_first_names and _english_word(caps[0]):
        return False
    if all(_low(w) in b.places for w in caps):
        return False
    # Fix of the round 3 review (L32): an adjective of nationality first ("the victims, Ruritanian Cypriots"), the
    # head word of a public body ("the prosecutor, <Town> Regional Court") or the word for a court or a public
    # office in its own language ("the prosecutor, Tribunale di <Town>") is no person. A given name of the lexicon
    # with one word of a public body after it stays a person ("a neighbour, <Given name> House").
    if flow not in b.all_first_names and _TREATY_ADJ_LIKE.fullmatch(caps[0]):
        return False
    if any(_low(w) in _PUBLIC_HEADS for w in caps) and not _given_then_head(caps):
        return False
    if any(_foreign_public_word(w) for w in caps):
        return False
    if len(caps) == 1 and flow not in b.all_first_names and (flow in b.places or _english_word(caps[0])):
        return False
    return True


def _given_then_head(caps: list[str]) -> bool:
    """Repair of the L32 fix: a name of 2 to 4 words with a word that is also the head word of a public body
    ("a neighbour, <Given name> House", "the witness, <Given name> <Surname> House") stays a person when its first
    word has the shape of a given name: a given name of the lexicon, or a word that is no English word, no place,
    no public word and no adjective of nationality (second repair, independent check: only the first word is
    tested, as the check asked). A body named by an unknown town ("<Town> Council", "<Town> Regional Court") then
    gets a PERSON code: it stays masked. A known town keeps the body readable ("<known town> Regional Police")."""
    b = _bundle()
    if not 2 <= len(caps) <= 4:
        return False
    first = caps[0]
    low = _low(first)
    if low in _PUBLIC_HEADS:
        return False
    if low in b.all_first_names:
        return True
    return not (_english_word(first) or low in b.places or _TREATY_ADJ_LIKE.fullmatch(first)
                or _foreign_public_word(first))


# Fix of the round 3 review (L32): the words for a court, a prosecution office or a ministry in the languages of
# the EU member states, as the judgments cite a body in its own language (the names of the national courts in the
# lists of the European e-Justice Portal). Closed lists of common nouns; no name of a town or of a person.
_FOREIGN_PUBLIC_WORDS_RAW = """
    tribunal tribunale tribunalul tribunaal tribunais cour corte cassation cassazione audiencia juzgado juzgados
    rechtbank gerechtshof sąd soud súd bíróság törvényszék ítélőtábla kúria judecătoria curtea kohus tiesa teismas
    sodišče parquet procura procuratura prokuratura prokuratūra fiscalía ministère ministerio ministero ministerium
    ministerstwo ministerstvo préfecture prefettura questura conseil consiglio consejo conselho
"""
_FOREIGN_PUBLIC_ENDINGS = ("gericht", "gerichtshof", "anwaltschaft", "domstol", "domstolen", "oikeus", "rätt",
                           "rätten", "ratt", "ratten", "kohus", "ministerium")


@lru_cache(maxsize=1)
def _foreign_public_words() -> frozenset:
    return frozenset(_low(w) for w in _FOREIGN_PUBLIC_WORDS_RAW.split())


def _foreign_public_word(word: str) -> bool:
    low = _low(word)
    return low in _foreign_public_words() or len(low) > 8 and low.endswith(_FOREIGN_PUBLIC_ENDINGS)


_LIST_NEXT_RE = re.compile(r"(?:," + _SP + r"{1,2}(?:and" + _SP + r"{1,2})?|" + _SP + r"{1,2}and" + _SP
                           + r"{1,2})(?=[^\W\d_])")


def _appositions(text: str, out: list, words: list) -> None:
    for ws, we, noun in words:
        if noun not in _PERSON_NOUNS:
            continue
        g = _APPOS_GAP_RE.match(text, we)
        if g is None:
            continue
        pos = g.end()
        items = 0
        plural = noun in _PLURAL_NOUNS
        while items < (6 if plural else 1):
            got = _name_at(text, pos)
            if got is None:
                break
            end, words = got
            if not _person_name_ok(words):
                break
            if text[end:end + 1] == "." and end - pos <= 3:
                break  # an initial: the initials rule reads it
            out.append((pos, end, "PERSON", "apposition"))
            items += 1
            if not plural:
                break
            gap = _LIST_NEXT_RE.match(text, end)
            if gap is None:
                break
            pos = gap.end()


# ---------------------------------------------------------------------------
# 5 and 7. Parties defined in brackets in the opening paragraph
# ---------------------------------------------------------------------------

_QUOTE_OPEN = "“\"‘'«"
_QUOTE_CLOSE = "”\"’'»"
_ORDINALS = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,2}(?:st|nd|rd|th))"
_ORG_PARTY_WORDS = (r"compan(?:y|ies)|association|associations|party|parties|union|unions|organisation|"
                    r"organization|newspaper|foundation|society|bank|church|congregation|federation|trust|firm|"
                    r"cooperative|co-operative|community|monastery|parish|club|corporation|institution|NGO|"
                    r"non-governmental[ \u00a0]+organisation")
# Fix of the round 3 review (L22): the other party roles of a case ("the appellant", "the defendant", "the
# intervener"), with a capital or not, and the "hereinafter" forms, with or without quotes ('(hereinafter "the
# appellant")', "(hereinafter referred to as the defendant)"). Without "hereinafter" the quotes are needed.
_PARTY_ROLES = (r"(?P<role>[Aa]pplicants?|[Aa]ppellants?|[Dd]efendants?|[Rr]espondents?|[Cc]laimants?|[Pp]laintiffs?|"
                r"[Pp]etitioners?|[Cc]omplainants?|[Ii]nterven(?:er|or)s?)")
_DEFINED_RE = re.compile(
    r"[ \u00a0]*\([ \u00a0]*(?:(?P<here>(?i:hereinafter|hereafter),?[ \u00a0]+(?:(?i:referred[ \u00a0]+to[ \u00a0]+as|"
    r"called)[ \u00a0]+)?)[" + _QUOTE_OPEN + r"]?|[" + _QUOTE_OPEN + r"])[ \u00a0]*the[ \u00a0]+(?:(?i:" + _ORDINALS
    + r")[ \u00a0]+)?" + _PARTY_ROLES + r"(?P<org>[ \u00a0]+(?:" + _ORG_PARTY_WORDS + r"))?[ \u00a0]*["
    + _QUOTE_CLOSE + r")]"
)
_DEFINED_GATE_RE = re.compile(r"pplicant|ppellant|efendant|espondent|laimant|laintiff|etitioner|omplainant|nterven")
_BACK_TOKEN_RE = re.compile(r"(" + _WORD + r"\.?|&|\d+)[ \u00a0]*$")


@lru_cache(maxsize=1)
def _small_form_back_re():
    """A legal form of a member state at the end of the text before a place ("... sp. z o.o.", "... d.o.o.")."""
    return re.compile(r"(?<![\w.])(?:" + _EU_FORMS + r")[ \u00a0]*$")


def _name_back(text: str, end: int, org: bool, max_words: int = 7) -> Optional[int]:
    """The start of the name that ends at ``end``: capitalised words, particles, initials (and, for a body,
    "&", "of", "and", digits and legal forms between them), back to a courtesy title, a comma or a lower-case word."""
    b = _bundle()
    pos = end
    start = None
    n = 0
    while n < max_words:
        if org and "." in text[max(0, pos - 3):pos]:
            # review L22: a legal form in small letters with full stops inside or after the name of a body
            f = _small_form_back_re().search(text, max(0, pos - 16), pos)
            if f is not None and f.start() > 0 and text[f.start() - 1] in " \u00a0":
                pos = f.start()
                n += 1
                continue
        m = _BACK_TOKEN_RE.search(text, max(0, pos - 60), pos)
        if m is None:
            break
        tok = m.group(1)
        core = tok.rstrip(".")
        low = _low(core) if core else ""
        if tok.endswith(".") and len(core) > 3 and not (org and lc.legal_form(tok, b)) and pos != end:
            break  # "the newspaper Gazeta Pollna. Libertine, a ...": a full stop ends the sentence before the name
        if tok[:1].isupper():
            if not org and (low in _COURTESY_LOW or low in b.titles):
                break  # the title stays readable
            if low in _NATIONALITY_STOP or (low in b.stopwords and low not in ("the", "of", "and", "for")) \
                    or (low in b.months_days and tok.lower() == low and not (n >= 1 and low in b.all_first_names)):
                break
            start = m.start(1)
        elif org and (tok in ("&",) or tok.isdigit() or low in ("of", "and", "for", "the", "de", "du", "des", "der",
                                                                   "di", "y")):
            pass  # a connector or a number inside a body name (review L22: "Ravenel 24 Media"): kept only when a
            # capitalised word comes before it
        elif not org and low in _PARTICLES:
            pass
        else:
            break
        pos = m.start(1)
        n += 1
        if pos > 0 and text[pos - 1] in ",;:(\n\r":
            break
    if start is None:
        return None
    # a connector at the start is no part of the name
    while True:
        m = re.match(r"(?:(?i:of|and|for|the|de|du|des|der|di|y)|&|\d+)[ \u00a0]+", text[start:end])
        if not m:
            break
        start += m.end()
    return start


_NATIONALITY_STOP = frozenset({"national", "nationals", "citizen", "citizens", "by", "and"})


def _defined_name_ok(words: list[str]) -> bool:
    """The words right before ("the applicant") are a name: the bracket names a person, so ordinary words are
    accepted ("Grattan Bond"); no title, role, month, legal form, nationality or place alone."""
    b = _bundle()
    caps = [re.sub(r"['’]s$", "", w) for w in words if w[:1].isupper()]
    if not caps:
        return False
    for idx, core in enumerate(caps):
        low = _low(core)
        is_month = low in b.months_days and core.lower() == low \
            and not (len(caps) >= 2 and idx == 0 and low in b.all_first_names)
        if low in b.titles or is_month or low in b.stopwords or low in b.roles or lc.legal_form(core, b) \
                or low in _PERSON_NOUNS or _TREATY_ADJ_LIKE.fullmatch(core) and len(caps) == 1:
            return False
    return not all(_low(w) in b.places for w in caps)


# Adjectives of nationality and of place (the member States of the Council of Europe and of the EU, their
# neighbours and the states of origin that the Court's judgments name most): never a name alone.
_NATIONALITIES = frozenset("""
    albanian andorran armenian austrian azerbaijani belgian bosnian british bulgarian croatian cypriot czech danish
    dutch english estonian finnish french georgian german greek hungarian icelandic irish italian latvian
    liechtenstein lithuanian luxembourgish luxembourg maltese moldovan monegasque montenegrin macedonian norwegian
    polish portuguese romanian russian sammarinese san serbian slovak slovakian slovenian spanish swedish swiss
    turkish ukrainian scottish welsh european american canadian mexican brazilian argentinian chilean colombian
    peruvian venezuelan cuban chinese japanese korean indian pakistani afghan afghani bangladeshi iranian iraqi syrian
    lebanese israeli palestinian jordanian egyptian libyan tunisian algerian moroccan nigerian ghanaian kenyan
    somali sudanese ethiopian eritrean congolese cameroonian senegalese ivorian guinean malian angolan south
    african australian vietnamese thai filipino indonesian malaysian kazakh kazakhstani uzbek uzbekistani kyrgyz
    tajik turkmen belarusian chechen ingush dagestani kurdish arab arabic jewish muslim christian catholic orthodox
    roma romani sinti gypsy soviet yugoslav ottoman cypriote northern southern eastern western
""".split())


class _NationalityMatcher:
    """``fullmatch(word)``: a capitalised adjective of nationality or of place (the list above)."""

    @staticmethod
    def fullmatch(word: str) -> bool:
        return bool(word) and word[:1].isupper() and word.lower() in _NATIONALITIES


_TREATY_ADJ_LIKE = _NationalityMatcher()
_LIST_BEFORE_RE = re.compile(r"(?:," + _SP + r"{1,2}(?:and" + _SP + r"{1,2})?|" + _SP + r"{1,2}and" + _SP + r"{1,2})$")
_TITLE_BEFORE_RE = re.compile(_COURTESY + r"\.?" + _SP + r"{1,2}$")


_OF_BEFORE_RE = re.compile(r"(?<![\w])of[ \u00a0]+(?:the[ \u00a0]+)?$")


def _defined_party_ok(text: str, start: int, words: list[str]) -> bool:
    """Review L22, for a role other than the applicant: the party is often a public body or a State ("the Council of
    the Ruritanian Union ("the defendant")"). The words are a person's name only with a courtesy title before
    them, a given name of the lexicon first, or no word of a public body and one word that is no English word."""
    b = _bundle()
    caps = [w for w in words if w[:1].isupper()]
    if not caps or _public_name(caps) or _public_mod_name(" ".join(caps)) or any(_known_acronym(w) for w in caps):
        return False
    if _OF_BEFORE_RE.search(text, max(0, start - 8), start):
        return False  # "the Council of the <name> Union": the end of the name of a body, no person
    if _TITLE_BEFORE_RE.search(text, max(0, start - 8), start) or _low(caps[0]) in b.all_first_names:
        return True
    return any(not _english_word(w) and _low(w) not in b.places and not _TREATY_ADJ_LIKE.fullmatch(w) for w in caps)


def _defined_parties(text: str, out: list) -> None:
    if _DEFINED_GATE_RE.search(text) is None:
        return
    b = _bundle()
    for m in _DEFINED_RE.finditer(text):
        org = m.group("org") is not None
        role = m.group("role").lower()
        plural = role.endswith("s")
        applicant = role.startswith("applicant")
        end = m.start()
        while end > 0 and text[end - 1] in " \u00a0":
            end -= 1
        for _item in range(10):
            if end <= 0 or not (text[end - 1].isalnum() or text[end - 1] in ".’'"):
                break
            start = _name_back(text, end, org)
            if start is None or start >= end:
                break
            words = re.findall(_WORD, text[start:end])
            if org:
                if not words or (all(_english_word(w) for w in words if w[:1].isupper())
                                 and not any(lc.legal_form(w, b) for w in words)):
                    break
                out.append((start, end, "ORG", "applicant_body"))
            else:
                if not words or not _defined_name_ok(words):
                    break
                if not applicant and not _defined_party_ok(text, start, words):
                    break
                out.append((start, end, "PERSON", "applicant_name"))
            if not plural:
                break
            # the list before: "<name>, <name> and <name> ("the applicants")", a title before each name
            p = start
            t = _TITLE_BEFORE_RE.search(text, max(0, p - 8), p)
            if t is not None:
                p = t.start()
            g = _LIST_BEFORE_RE.search(text, max(0, p - 8), p)
            if g is None:
                break
            end = g.start()


# ---------------------------------------------------------------------------
# 6. The composition of the Court
# ---------------------------------------------------------------------------

# The cue of the composition paragraph: "composed of:" with a colon or a line break after it, or "composed of the
# following judges" (a court martial "composed of Squadron Leader X" in the facts is prose, not this paragraph).
# Fix of the round 3 review (L23): also a name right after "composed of" (the older form of the paragraph: "composed
# of Mr <name>, President, Mrs <name>, ..."), taken only when a role word of the Court follows in the paragraph.
_COMPOSED_RE = re.compile(r"(?i:composed[ \u00a0]+of)(?:(?i:[ \u00a0]+the[ \u00a0]+following[ \u00a0]+(?:judges|members))[ \u00a0]*:?"
                          r"|[ \u00a0]*:|[ \u00a0]*\n|(?P<inline>[ \u00a0]+(?=[^\W\d_a-z])))")
_COMPOSITION_ROLE_RE = re.compile(r"(?<![\w\-])(?:President|Vice-President|[Jj]udges|Registrar)(?![\w\-])")
# Role words of the composition paragraph (Rules 1, 8 and 18 of the Rules of Court): never part of a name.
_ROLE_ITEMS = frozenset("""
    president vice-president judges judge registrar deputy section ad hoc substitute presiding acting jurisconsult
    members member chamber committee grand court commission rapporteur advocate general
""".split())
# The end of the paragraph. Review L23: any sentence end, a full stop after a word of four letters or more (no
# initial, no "Mr.") and before a capital ("..., Registrar. The Court ...", "... Registrar. Having deliberated").
_COMPOSITION_END_RE = re.compile(r"\.[ \u00a0]*(?:\n|$)|(?<=[^\W\d_]{4})(?<!Prof)(?<!Messrs)\.[ \u00a0]+(?=[^\W\d_a-z])|\n[ \u00a0]*\n|"
                                 r"(?:^|\n)[ \u00a0]*(?:Having|Delivers|After|PROCEDURE|THE[ \u00a0])", re.M)
_BLANK_AFTER_CUE_RE = re.compile(r"[ \u00a0\t\r\n]*")
# The inline form ("composed of <name>, President, ...") also ends at a line that starts with a word in small letters
# other than "and" ("having regard to ...", "gives the following judgment"), and it is short.
_INLINE_END_RE = re.compile(r"\n[ \u00a0]*(?!and[ \u00a0])[a-z]")
_INLINE_MAX = 700
_COMP_TOKEN_RE = re.compile(r"[^\W\d_]{1,3}\.(?=[ \u00a0]?[^\W\d_])|" + _WORD + r"|[,;:\n()]")


def _composition(text: str, out: list) -> None:
    """Rule 6: the names of the composition paragraph, split at commas, line breaks and "and"; role words and
    titles stay readable."""
    if "omposed" not in text and "OMPOSED" not in text:
        return  # review L23: the cue in capitals too ("COMPOSED OF:")
    b = _bundle()
    for m in _COMPOSED_RE.finditer(text):
        begin = m.end()
        if m.group("inline") is None:
            begin = _BLANK_AFTER_CUE_RE.match(text, begin).end()  # review L23: blank lines after the cue
        inline = m.group("inline") is not None
        span = _INLINE_MAX if inline else 2500
        stop = _COMPOSITION_END_RE.search(text, begin, begin + span)
        seg_end = stop.start() if stop else min(len(text), begin + span)
        if inline:
            low_line = _INLINE_END_RE.search(text, begin, seg_end)
            if low_line is not None:
                seg_end = low_line.start()
            elif stop is None:
                continue  # no end of the paragraph in sight: prose
            if _COMPOSITION_ROLE_RE.search(text, begin, seg_end) is None:
                continue  # "a court martial composed of Squadron Leader <name>": prose, the rank rules read it
        run: list[tuple[int, int, str]] = []

        def flush() -> None:
            words = [w for w in run]
            while words and (_low(words[0][2].rstrip(".")) in _COURTESY_LOW or _low(words[0][2].rstrip(".")) in b.titles
                             or _low(words[0][2]) in ("sir", "judge", "lord", "lady", "dame")):
                words.pop(0)
            if not words or any(_low(w[2].rstrip(".")) in _ROLE_ITEMS for w in words):
                return
            caps = [w[2] for w in words if not w[2].endswith(".")]
            if not caps or any(_low(w) in b.months_days for w in caps):
                return
            if all(_english_word(w) and _low(w) not in b.all_first_names for w in caps):
                return
            s0, e0 = words[0][0], words[-1][1]
            if text[e0 - 1:e0] == ".":
                e0 -= 1
            out.append((s0, e0, "PERSON", "composition"))

        for t in _COMP_TOKEN_RE.finditer(text, begin, seg_end):
            w = t.group(0)
            if w in ",;:\n()" or w == "and" or not (w[:1].isupper() or (run and _low(w) in _PARTICLES)):
                if run:
                    flush()
                    run = []
                continue
            run.append((t.start(), t.end(), w))
        if run:
            flush()


# ---------------------------------------------------------------------------
# 6b. Judges named by a post-nominal, a judicial role after a name, a family named by its surname
# ---------------------------------------------------------------------------

# The judges of the senior courts of England and Wales, Ireland and the Commonwealth written with their judicial
# post-nominal ("Auld LJ", "Hardiman J", "Linden JA", "Lord Woolf MR"; Practice Direction on the citation of judges):
# the surname is a person, the post-nominal stays readable.
# (fix of the round 3 review, L34: "JJA" is in the gate too, so a text with that post-nominal only is read)
_POST_GATE_RE = re.compile(r"[a-z][ \u00a0](?:LJJ|LJ|JJA|JA|JJ|CJ|MR|VC|J)\b")
_POST_TOKEN_RE = re.compile(r"(?<=[a-z][ \u00a0])(?:LJJ|LJ|JJA|JA|JJ|CJ|MR|VC|J)(?![\w])")
_POSTNOMINAL_RE = re.compile(
    r"(?<![\w\-'’])(?P<sur>(?:Ma?c|O['’])?[" + _UC + r"][" + _LC + r"'’]+(?:-[" + _UC + r"][" + _LC + r"'’]+)?)" + _SP
    + r"(?P<post>LJJ|LJ|JJA|JA|JJ|CJ|MR|VC|J)(?![\w])(?=[ \u00a0]*(?:,|;|\)|\.|and\b|said|held|stated|noted|"
    r"observed|considered|refused|granted|dismissed|allowed|in\b|at\b|with\b|giving|delivering|agreed|added|"
    r"concluded|found|ruled|accepted|rejected|[a-z]+ed\b|$))"
)
# A name, then its role in the Court or in the case ("<name>, first substitute judge", "<name>, ad hoc judge",
# "<name>, Section Registrar"; Rules 29 and 18 of the Rules of Court).
_ROLE_AFTER_RE = re.compile(
    r"," + _SP + r"{1,2}(?:the" + _SP + r"+)?(?:(?:first|second|third)" + _SP + r"+)?(?:substitute" + _SP + r"+judge|"
    r"ad" + _SP + r"+hoc" + _SP + r"+judge|judge" + _SP + r"+ad" + _SP + r"+hoc|(?:Deputy" + _SP + r"+)?(?:Section" + _SP
    + r"+)?Registrar|Jurisconsult|President" + _SP + r"+of" + _SP + r"+the" + _SP + r"+(?:Court|Chamber|Section)|"
    r"Vice-President" + _SP + r"+of" + _SP + r"+the" + _SP + r"+(?:Court|Section))(?![\w])"
)
# "the <Surname> family", "the <Surname> brothers": the surname of a family.
_FAMILY_WORDS = frozenset({"family", "families", "brothers", "sisters", "household", "clan"})
_FAMILY_BEFORE_RE = re.compile(
    r"(?<![\w])(?i:the)" + _SP + r"+(?P<sur>(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-]+)" + _SP + r"+$"
)


_JUDGE_LIST_BEFORE_RE = re.compile(
    r"(?<![\w\-'’])(?P<sur>(?:Ma?c|O['’])?[" + _UC + r"][" + _LC + r"'’]+(?:-[" + _UC + r"][" + _LC + r"'’]+)?)(?:,"
    + _SP + r"{1,2}(?:and" + _SP + r"{1,2})?|" + _SP + r"{1,2}and" + _SP + r"{1,2})$")
_POSSESSIVE_END_RE = re.compile(r"(?:['’]s|s['’]|['’])$")
# Fix of the round 3 review (L34): the words for a people, a faith or a way of life that stand before "family" as an
# adjective and are not adjectives of nationality of the list above ("the Yazidi family", "the Bedouin family").
# Closed list of adjectives of a faith or of a people. A word that is also a frequent surname is NOT in this list
# (repair of the fix): "the <Surname> family" stays masked. Such a word is a group word only before the plural
# "families" (second list). Second repair (independent check): "roma", "romani" and "romany" are surnames too,
# so they are group words only before "families".
_GROUP_WORDS = frozenset("""
    yazidi yezidi sunni shia shiite shi'ite coptic bahai baha'i ahmadiyya rohingya uighur uyghur tibetan sinhalese
    tigrayan amazigh bedouin flemish walloon frisian sorbian bosniak pomak gagauz ossetian abkhazian circassian
    assyrian chaldean maronite mennonite amish quaker hasidic haredi sephardic hindu sikh buddhist zoroastrian
    mormon protestant anglican lutheran pentecostal evangelical adventist sinti ashkali inuit aboriginal indigenous
    kurdish
""".split())
_GROUP_WORDS_PLURAL = frozenset("""
    alevi druze ahmadi hazara pashtun hutu tutsi igbo yoruba oromo zulu xhosa maasai tuareg berber basque abkhaz
    ashkenazi sephardi maori hmong roma romani romany
""".split())


def _judges_roles_families(text: str, out: list, words: list) -> None:
    b = _bundle()
    posts = [p.start() for p in _POST_TOKEN_RE.finditer(text)] if _POST_GATE_RE.search(text) else []
    for m in (next((x for x in _POSTNOMINAL_RE.finditer(text, max(0, p - 40), p + 40) if x.start("post") == p), None)
              for p in posts):
        if m is not None:
            sur = m.group("sur")
            low = _low(sur)
            w, _k = _word_before(text, m.start("sur"))
            if low in b.stopwords or low in b.months_days or low in _LETTER_LABELS or w in _LETTER_LABELS \
                    or low in b.places and m.group("post") == "J":
                continue  # "Schedule J", "Part J", "London J": a label or a place, not a judge
            if m.group("post") in ("J", "MR", "VC") and (_english_word(sur) and low not in b.common_words
                                                         and low not in b.all_first_names):
                continue  # "Paragraph J", "Section MR": an ordinary word before the letters
            out.append((m.start("sur"), m.end("sur"), "PERSON", "judge_postnominal"))
            if m.group("post") in ("LJJ", "JJ", "JJA"):
                # review L34: a plural post-nominal names two or more judges ("<Surname>, <Surname> and <Surname>
                # JJA"): the surnames before "and" and before the commas are judges too
                pos = m.start("sur")
                for _n in range(3):
                    x = _JUDGE_LIST_BEFORE_RE.search(text, max(0, pos - 50), pos)
                    if x is None:
                        break
                    s2 = x.group("sur")
                    l2 = _low(s2)
                    if l2 in b.stopwords or l2 in b.months_days or l2 in _LETTER_LABELS or l2 in b.places \
                            or _english_word(s2) and l2 not in b.common_words and l2 not in b.all_first_names:
                        break
                    out.append((x.start("sur"), x.end("sur"), "PERSON", "judge_postnominal"))
                    pos = x.start("sur")
    if "udge" in text or "egistrar" in text or "resident" in text or "urisconsult" in text:
        for m in _ROLE_AFTER_RE.finditer(text):
            e = m.start()
            start = _name_back(text, e, False, max_words=5)
            if start is None or start >= e:
                continue
            nw = re.findall(_WORD, text[start:e])
            if nw and _defined_name_ok(nw) and len([x for x in nw if x[:1].isupper()]) >= 2:
                out.append((start, e, "PERSON", "role_after"))
        # 0.4.6 (Track 3): plural judicial panels (", Ljiljana Mijovič, Ján Šikuta, judges,")
        if "judges" in text:
            for jm in re.finditer(r"," + _SP + r"{1,2}judges(?=[,.;\n]|" + _SP + r"+and\b)", text):
                pos = jm.start()
                for _k in range(10):
                    st = _name_back(text, pos, False, max_words=4)
                    if st is None or st >= pos:
                        break
                    nw = re.findall(_WORD, text[st:pos])
                    if not (nw and _defined_name_ok(nw) and len([x for x in nw if x[:1].isupper()]) >= 2):
                        break
                    out.append((st, pos, "PERSON", "role_after"))
                    p = st
                    while p > 0 and text[p - 1] in " \u00a0\uf020":
                        p -= 1
                    if p > 0 and text[p - 1] == ",":
                        pos = p - 1
                    else:
                        break
    for ws, we, w in words:
        if w not in _FAMILY_WORDS:
            continue
        m = _FAMILY_BEFORE_RE.search(text, max(0, ws - 50), ws)
        if m is not None:
            sur = m.group("sur")
            # review L34: a possessive is no part of the surname ("the Minister's family", "the Claimant's
            # household"): the word is tested without it, and only the word is masked
            poss = _POSSESSIVE_END_RE.search(sur)
            if poss is not None:
                sur = sur[:poss.start()]
            low = _low(sur)
            if len(sur) < 2 or low in b.stopwords or low in b.places or _english_word(sur) and low not in b.common_words \
                    or _TREATY_ADJ_LIKE.fullmatch(sur) or low in _GROUP_WORDS \
                    or low in _GROUP_WORDS_PLURAL and w == "families":
                continue  # "the royal family", "the Turkish family"; review L34: "the Yazidi family"
            if poss is not None and (low in b.roles or low in b.titles or low in _PERSON_NOUNS or _public_name([sur])):
                continue
            out.append((m.start("sur"), m.start("sur") + len(sur), "PERSON", "family_name"))


# ---------------------------------------------------------------------------
# 8. Firms of solicitors
# ---------------------------------------------------------------------------

_FIRM = (r"(?P<firm>(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-]*(?:(?:," + _SP + r"{1,2}|" + _SP + r"{1,2}(?:and|&)" + _SP
         + r"{1,2}|" + _SP + r"{1,2})(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-]*){0,5})")
_FIRM_RE = re.compile(
    r"(?:(?P<by>represented" + _SP + r"+by|instructed" + _SP + r"+by|acting" + _SP + r"+through)|(?P<of>(?<![\w])of))"
    + _SP + r"{1,2}" + _FIRM + _SP + r"*," + _SP + r"*(?:a" + _SP + r"+(?:firm|partnership)" + _SP + r"+of" + _SP + r"+)?"
    r"(?P<kind>solicitors|lawyers|attorneys|advocates|legal" + _SP + r"+advisers|a" + _SP
    + r"+(?:solicitor|lawyer|legal" + _SP + r"+adviser|barrister|trainee" + _SP + r"+solicitor)"
    r"(?=" + _SP + r"+(?:practising|practicing|in|at|with|from)\b))"
)
_FIRM_KIND_WORDS = frozenset({"solicitors", "lawyers", "attorneys", "advocates", "advisers", "solicitor", "lawyer",
                              "adviser", "barrister"})


_FIRM_SPLIT_RE = re.compile(r"," + _SP + r"{1,2}(?:(?:and|&)" + _SP + r"{1,2})?|" + _SP + r"{1,2}(?:and|&)" + _SP + r"{1,2}")


def _lawyer_names(firm: str) -> Optional[list[tuple[int, int]]]:
    """Review L33: the parts of ``firm`` when it is a list of two or more persons, each written with a given name
    of the lexicon first and one or two more name words ("Ayla Kessany and Leander Vrennock"); None for a firm (a list
    of surnames, "Kessany, Vrennock and Olminsky", or one name)."""
    b = _bundle()
    parts: list[tuple[int, int]] = []
    pos = 0
    for g in list(_FIRM_SPLIT_RE.finditer(firm)) + [None]:
        end = g.start() if g is not None else len(firm)
        parts.append((pos, end))
        pos = g.end() if g is not None else end
    if len(parts) < 2:
        return None
    for a, z in parts:
        pw = re.findall(_WORD, firm[a:z])
        if not 2 <= len(pw) <= 3 or _low(pw[0]) not in b.all_first_names or _low(pw[0]) in b.stopwords \
                or any(lc.legal_form(w, b) or _low(w) in b.org_suffixes or _low(w) in b.org_generic for w in pw):
            return None
    return parts


def _firms(text: str, out: list, words: list) -> None:
    b = _bundle()
    seen: set[int] = set()
    for ws, we, w in words:
        if w not in _FIRM_KIND_WORDS:
            continue
        # the cue and the firm name stand at most 160 characters before the kind word
        a = max(0, ws - 160)
        m = None
        for c in _FIRM_RE.finditer(text, a, min(len(text), we + 40)):
            if c.start("kind") <= ws < c.end("kind"):
                m = c
                break
        if m is None or m.start() in seen:
            continue
        seen.add(m.start())
        firm = m.group("firm")
        fw = re.findall(_WORD, firm)
        low0 = _low(fw[0]) if fw else ""
        if not fw or low0 in _COURTESY_LOW or low0 in b.titles:
            continue  # "represented by Mr X, a lawyer": a person
        if m.group("by") and not m.group("kind").endswith("s"):
            continue  # "represented by Ayla Kaya, a lawyer practising in ...": a person
        if all(_english_word(x) or _low(x) in b.places for x in fw):
            continue
        people = _lawyer_names(firm) if m.group("by") else None
        if people:
            # review L33: "represented by <Given name> <Surname> and <Given name> <Surname>, lawyers practising in
            # ...": two or more persons, each a PERSON, never one firm
            for a, z in people:
                out.append((m.start("firm") + a, m.start("firm") + z, "PERSON", "lawyer_name"))
            continue
        out.append((m.start("firm"), m.end("firm"), "ORG", "law_firm"))


# ---------------------------------------------------------------------------
# 9. Private organisations named after their kind
# ---------------------------------------------------------------------------

# A name of a body: an acronym ("PKX", "TKR/ML-TIKRA", "Dev-Kor"), or capitalised words with "of", "and", "for",
# "the" between them.
_BODY_NAME = (r"(?P<name>(?:[A-Z][\w'’\-/]*|[A-Z]{2,}[\w\-/]*)(?:" + _SP + r"(?:(?:of|and|for|the|de|du|des|i|og|y)"
              + _SP + r")?[A-Z0-9][\w'’\-/]*){0,6})")
# Kinds of private bodies (illegal organisations of the Court's judgments, parties, unions, associations,
# companies and the press).
# The kind noun (found first, in the word index), then an article within three words before it, then the name.
_ORG_ARTICLE_BEFORE_RE = re.compile(r"(?i:(?<![\w\-])(?:an?|the))(?:" + _SP + r"+(?:[a-z][a-z\-]*|[A-Z][a-z]+"
                                    r"(?:ian|ish|ese|ic)|human" + _SP + r"+rights)){0,3}" + _SP + r"+$")
_ORG_NAME_AFTER_RE = re.compile(
    _SP + r"*,?" + _SP + r"+(?:(?:called|named|known" + _SP + r"+as|namely|i\.e\.,?)" + _SP + r"+)?(?:the" + _SP
    + r"+)?(?P<q>[“\"‘'])?" + _BODY_NAME
)
# Capitalised words after a kind noun that are a role or a common noun of the text, never the name of the body
# ("the company Director", "the party Secretary").
_ORG_NOT_NAMES = frozenset({"director", "directors", "secretary", "manager", "chairman", "chairperson", "president",
                            "board", "member", "members", "owner", "owners", "management", "headquarters", "office",
                            "ltd", "limited", "inc", "plc", "registrar", "treasurer", "leader", "leaders",
                            "spokesman", "spokesperson", "official", "officials", "lawyer", "lawyers"})
_ORG_AFTER_RE = re.compile(
    r"," + _SP + r"*(?i:an?" + _SP + r"+(?P<mods>(?:[\w\-]+" + _SP + r"+){0,3})"
    r"(?P<kind>organisation|organization|NGO|charity|association|trade" + _SP + r"+union|union|political" + _SP
    + r"+party|party|newspaper|company|firm|foundation|society|brokerage|group))(?![\w])"
)
_ACR_BEFORE_RE = re.compile(_SP + r"*\([^()\n]{1,40}\)" + _SP + r"*$")
# The words of an apposition that make the body private ("Liberty, a non-governmental human rights organisation").
_PRIVATE_MODS = frozenset({"non-governmental", "ngo", "charity", "charitable", "private", "voluntary", "independent",
                           "human", "rights", "campaigning", "religious", "political", "commercial", "limited",
                           "liability", "joint-stock", "trading", "family", "media", "publishing", "illegal",
                           "unlawful", "armed", "terrorist", "separatist", "criminal", "clandestine", "banned",
                           "brokerage", "insurance", "investment", "construction", "shipping"})
_PRIVATE_KINDS = frozenset({"ngo", "charity", "association", "union", "party", "newspaper", "company", "firm",
                            "foundation", "society", "organisation", "organization", "brokerage"})
_COLLECTIVE_WORDS = frozenset({"company", "companies", "group", "firm", "undertaking", "undertakings", "subsidiary",
                               "subsidiaries"})
_COLLECTIVE_RE = re.compile(
    r"[^.()\n]{0,40}\((?i:collectively|together|"
    r"hereinafter|hereafter)?,?" + _SP + r"*(?:(?i:referred" + _SP + r"+to" + _SP + r"+as|called)" + _SP + r"+)?(?:the" + _SP
    + r"+)?[“\"‘](?P<name>[A-Z][\w'’\-&]*(?:" + _SP + r"[A-Z&][\w'’\-&]*){0,4})[”\"’]\)"
)
_KIND_AFTER_RE = re.compile(r"(?<![\w])(?:compan(?:y|ies)|firms?|newspapers?|group" + _SP + r"+of" + _SP
                            + r"+companies)(?![\w])")
_KIND_AFTER_WORDS = frozenset({"company", "companies", "firm", "firms", "newspaper", "newspapers", "group"})
_KIND_NAMES_BEFORE_RE = re.compile(
    r"(?<![\w])(?i:the)" + _SP + r"+(?P<n1>[A-Z][\w'’\-]*(?:" + _SP + r"[A-Z][\w'’\-]*){0,2})(?:" + _SP + r"+and" + _SP
    + r"+(?P<n2>[A-Z][\w'’\-]*(?:" + _SP + r"[A-Z][\w'’\-]*){0,2}))?" + _SP + r"+$"
)
_MEMBER_WORDS = frozenset({"member", "members", "membership", "militant", "militants", "supporter", "supporters",
                           "leader", "leaders", "activist", "activists"})
_MEMBER_RE = re.compile(_SP + r"+of" + _SP + r"+the" + _SP + r"+(?P<name>[A-Z]{2,}(?:[\-/][A-Z][\w]*)*)(?![\w])")
# The expansion of an acronym in brackets: "the PKX (the Ravenel Workers' Party)", "the Dev-Kor (Revolutionary
# Path)", "the Union of Ravenel Workers (UKW)".
_EXPANSION_RE = re.compile(r"" + _SP + r"*\(" + _SP + r"*(?:the" + _SP + r"+|[“\"])?(?P<exp>[A-Z][^()\n]{1,80}?)[”\"]?" + _SP + r"*\)")
# Head words of a public body: never masked as a private body (AMENDMENT_01 state-body list, the court words and the
# public services of the Court's judgments).
_PUBLIC_HEADS = frozenset("""
    ministry minister government prosecutor prosecution procurator police gendarmerie army parliament assembly
    municipality prefecture directorate commission council republic governor state authority administration
    registry ombudsman inspectorate department committee court courts tribunal office agency board service bureau
    navy force forces regiment brigade battalion command headquarters station prison prisons hospital university
    school college institute centre center academy treasury customs revenue kingdom governorship constabulary
    garrison house senate chamber embassy consulate
""".split())


def _public_name(words: list[str]) -> bool:
    return any(_low(w.rstrip(".")) in _PUBLIC_HEADS for w in words)


# Round 3 merge: the words that name a party by its role in a case or a contract. A body name made only of them (and
# of ordinals) is the definition of that role, never the name of the body: "the Respondent, an Irish designated
# activity company", '<name>, LLC, a Florida limited liability company ("Holder")', "the Second Respondent". The
# role word stays readable, as a defined term of ``en_orgs.DefinedTerms`` does; the name of the body is masked by the
# company rules.
_PARTY_ROLE_WORDS = frozenset({
    "respondent", "respondents", "claimant", "claimants", "applicant", "applicants", "appellant", "appellants",
    "appellee", "appellees", "petitioner", "petitioners", "plaintiff", "plaintiffs", "defendant", "defendants",
    "complainant", "complainants", "intervener", "interveners", "intervenor", "intervenors", "counterparty",
    "counterparties",
})
_ORDINAL_WORDS = frozenset({"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
                            "tenth"})


def _party_role_name(words: list[str]) -> bool:
    """``words`` (a body name read by rule 9) are only party role words, contract role words and ordinals."""
    b = _bundle()
    sig = [_low(w) for w in words if _low(w) not in ("the", "of", "and", "&")]
    roles = [w for w in sig if w not in _ORDINAL_WORDS]
    return bool(roles) and all(w in _PARTY_ROLE_WORDS or w in b.roles or w in en_orgs.CONTRACT_TERMS
                               or w.rstrip("s") in en_orgs.CONTRACT_TERMS for w in roles)


def _body_ok(name: str, strong: bool = False) -> bool:
    b = _bundle()
    words = re.findall(r"[^\W\d_][\w'’\-/]*", name)
    if not words or _public_name(words):
        return False
    if _party_role_name(words):
        return False  # round 3 merge: "the Respondent", '("Holder")': a party named by its role
    low0 = _low(words[0])
    if low0 in b.stopwords or low0 in b.months_days or low0 in _COURTESY_LOW:
        return False
    if len(words) == 1 and lc.legal_form(words[0], b):
        return False  # "the company SA": a legal form alone is no name
    if not strong and len(words) == 1 and not words[0].isupper() and (_english_word(words[0])
                                                                      or _TREATY_ADJ_LIKE.fullmatch(words[0])) \
            and not re.search(r"[\-/]", words[0]):
        return False  # "the newspaper Today", "the Swedish company": an ordinary word or an adjective alone stays
    if all(_low(w) in b.places for w in words):
        return False
    return True


def _trim_name(text: str, s: int, e: int) -> int:
    """The end of a body name without a trailing connector or possessive."""
    while True:
        m = re.search(r"(?:" + _SP + r"(?:of|and|for|the|de|du|des|i|og|y))$", text[s:e])
        if not m:
            break
        e = s + m.start()
    return e


_ORG_GATE_RE = re.compile(r"(?i)organi[sz]ation|part(?:y|ies)|movement|front|group|association|union|compan|firm"
                          r"|newspaper|daily|weekly|magazine|periodical|channel|station|agency|publish|bank|foundation"
                          r"|societ|federation|NGO|club|shop|store|charit|undertaking|subsidiar|brokerage")


_KIND_WORDS = frozenset({"organisation", "organization", "party", "movement", "front", "group", "association", "union",
                         "company", "firm", "newspaper", "daily", "weekly", "magazine", "periodical", "channel",
                         "station", "agency", "house", "publisher", "bank", "foundation", "society", "federation",
                         "confederation", "club", "shop", "store", "charity"})
_KIND_PAIRS = {"station": "radio", "agency": "news", "house": "publishing"}


class _Kind:
    """A kind noun found in the word index: ``start()``, ``end()`` and ``group("kind")`` like a match."""

    __slots__ = ("_s", "_e", "_k")

    def __init__(self, s: int, e: int, k: str):
        self._s, self._e, self._k = s, e, k

    def start(self) -> int:
        return self._s

    def end(self) -> int:
        return self._e

    def group(self, _name: str = "kind") -> str:
        return self._k


def _org_kinds(text: str, words: list) -> list:
    out = []
    prev = None
    for ws, we, w in words:
        if w in _KIND_WORDS:
            need = _KIND_PAIRS.get(w)
            if need is not None:
                if prev is None or prev[2] != need or not text[prev[1]:ws].strip(" \u00a0") == "" or ws - prev[1] > 2:
                    prev = (ws, we, w)
                    continue
                out.append(_Kind(prev[0], we, need + " " + w))
            else:
                out.append(_Kind(ws, we, w))
        prev = (ws, we, w)
    if "NGO" in text:
        out.extend(_Kind(m.start(), m.end(), "NGO") for m in re.finditer(r"(?<![\w])NGO(?![\w])", text))
    return out


_ACR_EXPANSION_RE = re.compile(
    r"(?<![\w\-/])(?P<acr>[A-Z]{2,}(?:[\-/][A-Z][\w]*)*)" + _SP + r"*\((?:the" + _SP + r"+)?(?P<exp>[A-Z][^()\n]{1,80}?)\)"
)
# The head words of a private body at the end of an expansion, and the words of an armed group or of workers.
_PRIVATE_HEADS = frozenset({"party", "parties", "organisation", "organization", "front", "movement", "association",
                            "league", "federation", "confederation", "society", "group", "brigades", "brigade",
                            "alliance", "coalition", "foundation", "network", "collective"})
_ARMED_WORDS = frozenset({"liberation", "revolutionary", "republican", "workers", "worker", "people", "peoples",
                          "peasants", "trade", "communist", "marxist", "leninist", "maoist", "islamic"})


# Fix of the round 3 review (L07): the words that make a body a public one of several states ("the International
# Maritime Organization", "an intergovernmental organisation"): never a private body.
_PUBLIC_MODS = frozenset({"international", "intergovernmental", "inter-governmental", "regional", "supranational"})
# Fix of the round 3 review (L08): the kind nouns that name a body only by a name of their own ("the organisation
# <name>", "the newspaper <name>"). The other kind nouns are also ordinary nouns of a sentence ("the party, <word>
# ..."): after them a comma is no link to a name, unless the text declares the name ("called", a quote, an acronym
# or an expansion in brackets right after the name).
_NAMING_KINDS = frozenset({"organisation", "organization", "ngo", "newspaper", "magazine", "periodical"})
_STRONG_KINDS = frozenset({"organisation", "organization", "ngo", "newspaper", "magazine", "party", "association",
                           "union", "foundation", "society", "movement", "front"})
_NAME_CUE_RE = re.compile(r"(?:called|named|known" + _SP + r"+as|namely|i\.e\.)")
_BRACKET_AFTER_RE = re.compile(_SP + r"*\((?:the" + _SP + r"+|[“\"])?[A-Z]")


def _known_acronym(name: str) -> bool:
    """``name`` is one word that the lists know as an acronym of ordinary or public use ("UN", "WHO", "NATO")."""
    return " " not in name and (name in _NOT_CAP_INITIALS or name.lower() in _bundle().acronyms)


# Repair of the L07 fix: the modifier alone does not make a body public ("<name>, an international shipping
# company", "the foundation <name> Regional", "an international non-governmental organisation" are private). A body
# of states has one of these general kind words, and no word of a private body stands with it.
_STATE_BODY_KINDS = frozenset({"organisation", "organization", "body", "agency", "institution"})
# The words that make an agency or an organisation a business ("an international news agency").
_BUSINESS_MODS = frozenset({"news", "press", "travel", "advertising", "marketing", "employment", "recruitment",
                            "estate", "rating", "detective", "modelling", "modeling"})


# Second repair of the L07 fix (independent check): the only words that may stand with a public modifier in an
# apposition of a body of several states ("an intergovernmental organisation", "a regional international
# organisation", "a specialised international organisation"). Any other word names the field of the body ("an
# international relief organisation", "an international humanitarian organisation"): a private body, as before
# the fix. Closed list of general words of international law.
_STATE_BODY_MODS = frozenset(_PUBLIC_MODS | {"governmental", "multilateral", "specialised", "specialized",
                                             "universal"})


def _state_body(mods, kind: str, closed: bool = False) -> bool:
    """The words before a kind noun and the kind noun name a body of several states ("an intergovernmental
    organisation"): a public modifier, a general kind word and no word of a private body. With ``closed`` (the
    words of an apposition) every word must be one of ``_STATE_BODY_MODS``."""
    mods = {w.lower() for w in mods}
    if closed and not mods <= _STATE_BODY_MODS:
        return False
    return kind.lower() in _STATE_BODY_KINDS and bool(mods & _PUBLIC_MODS) \
        and not mods & ((_PRIVATE_MODS | _PRIVATE_KINDS | _ARMED_WORDS | _BUSINESS_MODS) - _STATE_BODY_KINDS)


def _public_mod_name(name: str) -> bool:
    """``name`` is itself the name of a body of several states: a public modifier and a general kind word
    ("International Maritime Organization", "International Organization for Migration"), with no word of a private
    body ("International Shipping Company", "<name> Regional" and "International <name> Movement" are private)."""
    words = re.findall(r"[^\W\d_][\w\-]*", name)
    kind = next((w for w in words if w.lower() in _STATE_BODY_KINDS), None)
    return kind is not None and _state_body([w for w in words if w is not kind], kind)


_ORG_GATE_SUBS = (
    "organisation", "organization", "party", "parties", "movement", "front", "group", "association", "union",
    "compan", "firm", "newspaper", "daily", "weekly", "magazine", "periodical", "channel", "station", "agency",
    "publish", "bank", "foundation", "societ", "federation", "ngo", "club", "shop", "store", "charit",
    "undertaking", "subsidiar", "brokerage",
)


def _orgs(text: str, out: list, words: list, prot=None, low_text: Optional[str] = None) -> None:
    found: list[tuple[int, int]] = []
    lt = text.lower() if low_text is None else low_text
    if any(s in lt for s in _ORG_GATE_SUBS):
        for k in _org_kinds(text, words):
            art = _ORG_ARTICLE_BEFORE_RE.search(text, max(0, k.start() - 60), k.start())
            if art is None:
                continue
            m = _ORG_NAME_AFTER_RE.match(text, k.end())
            if m is None:
                continue
            s, e = m.start("name"), _trim_name(text, m.start("name"), m.end("name"))
            name = text[s:e]
            first = _low(name.split()[0]) if name.split() else ""
            kind = k.group("kind").lower()
            quoted = bool(m.group("q"))
            one_word = " " not in name
            gap = text[k.end():s]
            if "," in gap and not quoted and _NAME_CUE_RE.search(gap) is None:
                # review L08: "the party, <word> ...": a comma after a kind noun starts another part of the sentence
                if kind not in _NAMING_KINDS and _BRACKET_AFTER_RE.match(text, e) is None:
                    continue
            # review L08: a name of one word without quotes keeps the English-word test ("the party Members")
            # (a word that makes the kind a private body keeps the name: "a non-governmental organisation Liberty")
            private = any(w.lower() in _PRIVATE_MODS for w in re.findall(r"[\w\-]+", art.group(0)))
            strong = quoted or (one_word and not _english_word(name)) or (kind in _STRONG_KINDS
                                                                          and (private or not one_word))
            if first in _ORG_NOT_NAMES or not _body_ok(name, strong=strong):
                continue
            if _known_acronym(name) or kind in _STATE_BODY_KINDS and not private and _public_mod_name(name):
                continue  # review L07: "the organisation UNESCO", "the International ... Organization"
            # (second repair of L07: after the kind word of a private body, "the foundation <name>", the name is
            # never skipped as a body of states)
            found.append((s, e))
            x = _EXPANSION_RE.match(text, e)
            if x is not None and _body_ok(x.group("exp")):
                found.append((x.start("exp"), _trim_name(text, x.start("exp"), x.end("exp"))))
        for m in _ORG_AFTER_RE.finditer(text):
            mods = {w.lower() for w in re.findall(r"[\w\-]+", m.group("mods"))}
            kind = m.group("kind").lower().split()[-1]
            if not (mods & _PRIVATE_MODS or kind in _PRIVATE_KINDS) or mods & {"public", "state", "governmental",
                                                                                "statutory", "government"} \
                    or _state_body(mods, kind, closed=True):
                continue  # (review L07: "..., an intergovernmental organisation"; a private kind stays a body)
            e = m.start()
            acr = _ACR_BEFORE_RE.search(text, max(0, e - 48), e)
            if acr is not None:
                e = acr.start()
            while e > 0 and text[e - 1] in " \u00a0":
                e -= 1
            s = _name_back(text, e, True, max_words=10)
            if s is None or s >= e:
                continue
            # (second repair of L07: the name is skipped as a body of states only before the kind word of such a
            # body, never before "a charitable foundation" or "a shipping company")
            if _body_ok(text[s:e], strong=True) and not _known_acronym(text[s:e]) \
                    and not (kind in _STATE_BODY_KINDS and _public_mod_name(text[s:e])):
                found.append((s, e))
                if acr is not None:
                    a = re.search(r"[“\"]?(?P<a>[A-Z][A-Za-z]*[A-Z](?:[\-/][A-Z][\w]*)*)[”\"]?\)", acr.group(0))
                    if a is not None:
                        found.append((acr.start() + a.start("a"), acr.start() + a.end("a")))
        # a company or a group named in a definition ("a group of companies (collectively, "Blackspur")"), and the
        # companies named before their kind ("the Matra and Hachette companies", "the Quellbach company")
        for m in (_COLLECTIVE_RE.match(text, we) for ws, we, w in words if w in _COLLECTIVE_WORDS):
            if m is None:
                continue
            if _body_ok(m.group("name"), strong=True):
                found.append((m.start("name"), m.end("name")))
        for k in (_KIND_AFTER_RE.match(text, ws) for ws, we, w in words if w in _KIND_AFTER_WORDS):
            if k is None:
                continue
            m = _KIND_NAMES_BEFORE_RE.search(text, max(0, k.start() - 90), k.start())
            if m is None:
                continue
            for n in ("n1", "n2"):
                if m.group(n) and _body_ok(m.group(n)):
                    found.append((m.start(n), m.end(n)))
    if "of the" in text:
        for m in (_MEMBER_RE.match(text, we) for ws, we, w in words if w in _MEMBER_WORDS):
            if m is None:
                continue
            g = m.group("name")
            if g in _NOT_CAP_INITIALS or g.lower() in _bundle().acronyms or _ROMAN_RE.fullmatch(g):
                continue
            x = _EXPANSION_RE.match(text, m.end())
            if x is None or not _body_ok(x.group("exp")) or len(x.group("exp").split()) < 2:
                continue  # "a member of the RICS", "members of the NBI (National Board of ...)": a body, unnamed
            found.append((m.start("name"), m.end("name")))
            found.append((x.start("exp"), _trim_name(text, x.start("exp"), x.end("exp"))))
    # an acronym with its expansion in brackets that names a private body ("the PKX (the Kestrel Workers'
    # Party)"); an army or a union only with a word of an armed group or of workers ("Liberation Army")
    if "(" in text:
        for m in _ACR_EXPANSION_RE.finditer(text):
            exp = _trim_name(text, m.start("exp"), m.end("exp"))
            words = text[m.start("exp"):exp].split()
            if _known_acronym(m.group("acr")) or _public_mod_name(text[m.start("exp"):exp]):
                continue  # review L07: "WHO (World Health Organization)", "IMO (International Maritime Organization)"
            if len(words) < 2 or not _body_ok(text[m.start("exp"):exp]):
                if not (words and words[-1].lower() in ("army", "union", "unions") and any(
                        w.lower().strip("'’s") in _ARMED_WORDS for w in words)):
                    continue
            head = words[-1].lower().strip("'’") if words else ""
            if head not in _PRIVATE_HEADS and not (head in ("army", "union", "unions") and any(
                    w.lower().strip("'’s") in _ARMED_WORDS for w in words)):
                continue
            found.append((m.start("acr"), m.end("acr")))
            found.append((m.start("exp"), exp))
    if prot is not None:
        found = [(s, e) for s, e in found if not prot(s, e)]  # review L11: nothing is learned on protected text
    if not found:
        return
    # the acronym declared after a full name ("the Union of Kestrel Workers (UKW)",
    # "National Board of Investigation (..., hereinafter called the NBI)")
    for s, e in list(found):
        x = re.compile(
            _SP + r"*\((?:[^()\n]{0,60}?(?:hereinafter" + _SP + r"+(?:called|referred" + _SP + r"+to" + _SP
            + r"+as)" + _SP + r"+(?:the" + _SP + r"+)?)?)?[“\"']?(?:the" + _SP
            + r"+)?(?P<acr>[A-Z][A-Za-z]*[A-Z](?:[\-/][A-Z][\w]*)*)[”\"']?\)"
        ).match(text, e)
        if x is not None and " " in text[s:e]:
            found.append((x.start("acr"), x.end("acr")))
    # every other use in the text of an acronym or a one-word name found here ("the PKX", "Dev-Kor"), and the
    # expansion in brackets after such a use ("the PKX (the Ravenel Workers' Party)")
    short = {text[s:e] for s, e in found if " " not in text[s:e] and len(text[s:e]) >= 3}
    short = {x for x in short if not _known_acronym(x)}  # review L07: an acronym of public use is never spread
    found = [(s, e) for s, e in found if not _known_acronym(text[s:e])]
    if short:
        alt = re.compile(r"(?<![\w\-/])(?:" + "|".join(sorted(map(re.escape, short), key=len, reverse=True))
                         + r")(?![\w\-/])")
        for m in alt.finditer(text):
            found.append((m.start(), m.end()))
            x = _EXPANSION_RE.match(text, m.end())
            if x is not None and _body_ok(x.group("exp")) and len(x.group("exp").split()) >= 2:
                found.append((x.start("exp"), _trim_name(text, x.start("exp"), x.end("exp"))))
    for s, e in found:
        if e > s:
            out.append((s, e, "ORG", "named_body"))


# ---------------------------------------------------------------------------
# 10. Companies of the EU member states by their legal form, the short names they are given, and their addresses
# ---------------------------------------------------------------------------

# The legal forms of the member states as the judgments and decisions of the EU write them (ISO 20275 Entity Legal
# Forms, GLEIF), also with a space before the full stops of an export that splits tokens ("S.à r.l .").
# Fix of the round 3 review (L27): a form in small letters is also written with a capital first letter ("Sp. z
# o.o.", "D.o.o.", "S.r.o.", "A.s." at the start of a line or in a title), and the two forms of the form file that
# were missing here (sp.j., S.N.C.). "e.V." keeps its small "e": "E.V." after a name is a pair of initials.
_EU_FORMS = (r"(?:GmbH|AG)[ \u00a0]&[ \u00a0]Co\.?[ \u00a0](?:KG|OHG)|[Ss]p\.[ \u00a0]?z[ \u00a0]?o\.[ \u00a0]?o\.?|[Ss]p\.[ \u00a0]?[jkpu]\.?|"
             r"S\.[ \u00a0]?[àa][ \u00a0]?r\.[ \u00a0]?l\.?|S\.A\.R\.L\.?|S\.a\.r\.l\.?|S\.P\.A\.?|S\.R\.L\.?|"
             r"[Jj]\.[ \u00a0]?[Dd]\.[ \u00a0]?o\.[ \u00a0]?o\.?|[Dd]\.[ \u00a0]?d\.?|"
             r"[Dd]\.[ \u00a0]?o\.[ \u00a0]?o\.?|[Dd]\.[ \u00a0]?n\.[ \u00a0]?o\.?|[Kk]\.[ \u00a0]?d\.?|[Kk]\.[ \u00a0]?s\.?|"
             r"[Vv]\.[ \u00a0]?o\.[ \u00a0]?s\.?|S\.N\.C\.|S\.n\.c\.|S\.C\.S\.|S\.C\.A\.|S\.K\.A\.|S\.A\.S\.U\.|SASU|EURL|GIE|"
             r"SELARL|SELAS|SCP|SCI|S\.C\.I\.|SCRL|S\.a\.s\.|S\.c\.a\.r\.l\.|S\.A\.U\.|S\.L\.N\.E\.|S\.Coop\.|SGPS|"
             r"V\.O\.F\.|VOF|B\.V\.B\.A\.|C\.V\.B\.A\.|CVBA|CommV|NV/SA|SA/NV|I/S|K/S|P/S|AMBA|Osk|Abp|Bt\.|Kkt\.|"
             r"A\.E\.|E\.P\.E\.|I\.K\.E\.|O\.E\.|E\.E\.|VšĮ|MTÜ|GEIE|EWIV|EEIG|SCE|p\.l\.c\.|"
             r"[Aa]\.[ \u00a0]?s\.?|[Ss]\.[ \u00a0]?r\.[ \u00a0]?o\.?|e\.[ \u00a0]?V\.?|e\.[ \u00a0]?G\.?|eG|gGmbH|mbH|UG|"
             r"[Vv]zw|VZW|[Aa]sbl|ASBL|[Bb]vba|BVBA|[Ss]prl|SPRL|Oyj|Oy|AB|"
             r"A/S|ApS|ASA|NV|N\.V\.|BV|B\.V\.|"
             r"SA|S\.A\.|SAS|S\.A\.S\.|SARL|SpA|S\.p\.A\.|Srl|S\.r\.l\.|SRL|SL|S\.L\.|S\.L\.U\.|SLU|Lda\.?|Kft\.?|Zrt\.?|"
             r"Nyrt\.?|EOOD|EAD|OOD|AG|A\.G\.|GmbH|KG|K\.G\.|OHG|KGaA|SE|S\.E\.|IKE|OE|UAB|SIA|OÜ|[Ee]hf\.?|SCSp|A\.Ş\.?|Ltd\.?[ \u00a0]?Şti\.?")
# (The common English forms, Ltd, plc, LLC, LLP, Inc, are read by the English company rules.)
_EU_COMPANY_RE = re.compile(
    r"(?<![\w\-'’])(?P<name>(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-&]*(?:" + _SP + r"(?:(?:de|do|da|das|dos|di|del|della|van|"
    r"von|der|den|du|des|la|le|y|i|og|e|kai|et|und|and|&)" + _SP + r")?(?:(?:Ma?c|O['’])?[" + _UC + r"0-9][\w'’\-&]*|[" + _LC
    + r"][\w'’\-]{2,})){0,6}?)"
    # round 3 merge: a form glued by a hyphen to a digit is the prefix of a code ("AG-07, AG-09": comment
    # numbers), never the legal form of the name before it; a form before a hyphen and a word is a form ("<name>
    # GmbH-owned", "<name> SA-NV")
    r"(?P<sep>" + _SP + r"*," + _SP + r"*|" + _SP + r")(?P<form>" + _EU_FORMS + r")(?:" + _SP + r"\.(?![\w]))?(?![\w])(?![\-‐‑]\d)"
)
_EU_COMPANY_END_RE = re.compile(_EU_COMPANY_RE.pattern + r"$")
# The forms of one member state only: as the forms of one jurisdiction of the English rules (``en_orgs``
# COVERED_FORMS), they narrow the company down, so they are masked with the name; the forms of several states
# (GmbH, AG, SA, NV, BV, SpA, Srl, SAS, SE) and the common English forms stay readable. Keys: the form without
# spaces and full stops, in small letters.
_EU_COVERED = frozenset({"spzoo", "sàrl", "sarl_lu", "dd", "doo", "jdoo", "dno", "kd", "ks", "vos", "as_cz", "sro",
                         "ev", "eg", "ggmbh", "mbh", "ug", "gmbh&cokg", "vzw", "asbl", "bvba", "cvba", "commv", "sprl",
                         "oyj", "oy", "osk", "ab", "a/s", "aps", "asa", "i/s", "k/s", "p/s", "amba", "kft", "zrt",
                         "nyrt", "bt", "kkt", "eood", "ead", "ood", "lda", "sgps", "ike", "epe", "ae", "oe", "ee",
                         "uab", "všį", "sia", "oü", "mtü", "ehf", "kgaa", "ohg", "sl", "slu", "slne", "sau", "scoop",
                         "scsp", "spj", "spk", "spp", "ska", "snc", "scs", "sca", "sasu", "eurl", "gie", "selarl",
                         "selas", "scp", "scarl", "vof", "geie", "ewiv", "eeig", "sce", "aş", "ltdşti"})
_ALIAS_RE = re.compile(
    _SP + r"*\(" + _SP + r"*(?:(?i:hereinafter|hereafter)" + _SP + r"+(?:(?i:referred" + _SP + r"+to" + _SP + r"+as|called)" + _SP + r"+)?)?[‘'“\"]" + _SP
    + r"*(?P<alias>(?:Ma?c|O['’])?[" + _UC + r"][\w\-&.]*(?:" + _SP + r"[" + _UC + r"][\w\-&.]*){0,3})"
    + _SP + r"*[’'”\"]" + _SP + r"*(?:\)|or" + _SP + r")"
)


def _alias_of(alias: str, name: str) -> bool:
    """``alias`` is a short name of ``name``: one or more of its words ("Jasnor" of "Jasnor Elektro"), or the
    initials of its capitalised words ("LF" of "Lumivaara Finance", "PLB" of "Port Lotniczy Brzozowiec")."""
    words = [w for w in re.findall(r"[^\W\d_][\w'’\-]*", name) if w[:1].isupper()]
    if not words:
        return False
    a = alias.replace(" ", "")
    if alias[:1].isupper() and alias in name:
        # fix of the round 3 review (L17): not an ordinary word, a place or an acronym of public use alone
        # ("Finance" of "<name> Finance", "Toledo" of "<name> Toledo", "EU" of "EU <name>"): that short name would be
        # masked in the whole text. A declared short name that is the start of a word of the name stays an alias
        # (3 letters or more); a whole word of the name has no length rule.
        b = _bundle()
        aw = re.findall(r"[^\W\d_][\w'’\-]*", alias)
        if not aw or all(_english_word(w) or _low(w) in b.places or _known_acronym(w) for w in aw):
            return False
        whole = re.search(r"(?<![\w'’\-])" + re.escape(alias) + r"(?![\w'’\-])", name) is not None
        return whole or len(a) >= 3
    if _known_acronym(a):
        return False
    initials = "".join(w[0] for w in words)
    return len(a) >= 2 and a.isupper() and (a == initials or initials.startswith(a) or a == initials[:-1] + "")


# The cue of an address, found from its key word ("office", "residing", "address"...) in the word index of small
# letters: a short case-sensitive pattern tried at that place only.
_ADDRESS_CUE_RE = re.compile(
    r"(?:registered" + _SP + r"+office" + _SP + r"+(?:is" + _SP + r"+)?(?:at|in)|head" + _SP + r"+office" + _SP + r"+(?:is" + _SP
    + r"+)?at|residing" + _SP + r"+at|resident" + _SP + r"+at|domiciled" + _SP + r"+at|established" + _SP + r"+at|"
    r"(?:an|its|his|her|their)" + _SP + r"+address" + _SP + r"+(?:for" + _SP + r"+service" + _SP + r"+)?(?:is" + _SP + r"+)?at|"
    r"based" + _SP + r"+at|located" + _SP + r"+at|living" + _SP + r"+at|lives" + _SP + r"+at)" + _SP + r"+"
)
_CUE_KEYS = {"registered": 0, "head": 0, "residing": 0, "resident": 0, "domiciled": 0, "established": 0, "address": 1,
             "based": 0, "located": 0, "living": 0, "lives": 0}


_CUE_WORD_RE = re.compile(
    r"(?<![\w\-])(?:registered|head|residing|resident|domiciled|established|address|based|located|living|lives)(?![\w\-])"
)


def _address_cues(text: str) -> list:
    """The matches of ``_ADDRESS_CUE_RE``, tried at the cue words of the text (and one word before "address")."""
    out = []
    prev_start = None
    for m in _CUE_WORD_RE.finditer(text):
        w = m.group()
        start = m.start()
        if _CUE_KEYS.get(w) == 1:
            k = text.rfind(" ", 0, max(0, start - 1))
            start = k + 1 if k >= 0 else 0
        c = _ADDRESS_CUE_RE.match(text, start)
        if c is not None and c.start() != prev_start:
            out.append(c)
            prev_start = c.start()
    return out
# One comma-separated part of an address; a full stop only after an abbreviation of one to three letters ("ul.").
_ADDR_PART_RE = re.compile(r"[^,;()\n.]+(?:(?<=[ \u00a0][A-Za-z])\.[^,;()\n.]*|(?<=[ \u00a0][A-Za-z]{2})\.[^,;()\n.]*|"
                           r"(?<=[ \u00a0][A-Za-z]{3})\.[^,;()\n.]*|(?<=^[A-Za-z])\.[^,;()\n.]*|(?<=^[A-Za-z]{2})\.[^,;()\n.]*)*")


_STREET_ABBR_RE = re.compile(r"(?:ul|al|pl|os|str|bd|bul|nr)" + _SP + r"?\." + _SP + r"?(?=[A-Z])")


# The postcode and the town of a continental address, in this order ("53500 Lappeenranta", "L-1628 Luxembourg",
# "56-400 Oleśnica", "753 01 Hranice", "3089 KN Rotterdam", "XBX 1020", "Dublin 2"): the form of the EU member
# states. The UK and US forms ("Leeds LS1 4AB", "Austin, TX 78701") are read by the address rules of the English
# engine, never here.
# Fix of the round 3 review (L28): the Portuguese form ("1000-205 Lisboa") and the Irish Eircode ("D02 X285": a
# routing key of a letter and two digits, then four letters or digits; An Post, Eircode specification).
_EIRCODE = r"(?:[AC-FHKNPRTV-Y]\d{2}|D6W)" + _SP + r"?[0-9AC-FHKNPRTV-Y]{4}"
_EU_POSTCODE_TOWN_RE = re.compile(
    r"(?<![\w\-])(?:\d{4}-\d{3}|(?:[A-Z]{1,2}-)?\d{4,6}|\d{2}-\d{3}|\d{3}" + _SP + r"\d{2}|\d{4}" + _SP + r"[A-Z]{2})"
    + _SP + r"+(?P<town>[" + _UC + r"][\w'’\-]+)|(?<![\w])[A-Z]{3}" + _SP + r"?\d{4}(?![\w])|(?<![\w])Dublin" + _SP
    + r"\d{1,2}(?![\w])|(?<![\w])" + _EIRCODE + r"(?![\w])"
)
_YEAR_RE = re.compile(r"(?:1[89]|20)\d{2}")


@lru_cache(maxsize=1)
def _us_uk_address_res() -> tuple:
    """The street words and directions of US and UK addresses, the US state with its ZIP code and the UK postcode:
    the marks of an address that the English address rules read ("1408 Fernhill Loop NE, Lake Stevens, WA 98258")."""
    from . import detectors as det
    street = re.compile(r"(?<![\w])(?:" + det._US_STREET_TYPES + "|" + det._US_DIRS + r")\.?(?![\w])")
    state_zip = re.compile(r"(?<![\w])(?:" + "|".join(sorted(det._US_STATE_ABBR)) + r")" + _SP
                           + r"+\d{5}(?:-\d{4})?(?![\w])")
    uk_postcode = re.compile(r"(?<![\w])[A-Z]{1,2}\d[A-Z\d]?" + _SP + r"?\d[A-Z]{2}(?![\w])")
    return street, state_zip, uk_postcode


def _good_eu_postcode(s: str) -> bool:
    """A postcode and its town of a continental address in ``s`` (one part of an address, or its parts joined by
    commas): a postcode in digits starts its part, and its town is no street of a US or UK address ("1408 Fernhill
    Loop NE" is a house number and its street)."""
    street = _us_uk_address_res()[0]
    b = _bundle()
    for m in _EU_POSTCODE_TOWN_RE.finditer(s):
        g = m.group()
        town = m.group("town")
        if town and _YEAR_RE.fullmatch(g.split()[0]) and _low(town) not in b.places and _english_word(town):
            continue  # review L18: "in 2019 Regulation ...": a year and an ordinary word, no postcode and its town
        if m.group("town") is not None:
            before = s[:m.start()].rstrip("  ")
            if before and not before.endswith((",", "(")):
                continue
            stop = re.compile(r"[,;()\n]").search(s, m.end())
            if street.search(s, m.start(), stop.start() if stop else len(s)):
                continue
        return True
    return False


def _eu_addresses(text: str, out: list) -> None:
    """A street address after a cue of a registered office or a residence ("with its registered office at
    Kuitukatu 4, 53500 Lappeenranta, Finland"): the parts up to the country or to a word in small letters; a
    building name, a street and its number, a postcode and its town, a region, the country in brackets. Only an
    address with a digit (a number or a postcode) is taken, and never an address of the US or UK form (a state
    with its ZIP code, a UK postcode, a house number before its street): the English address rules read those."""
    b = _bundle()
    for m in _address_cues(text):
        pos = m.end()
        lead = _STREET_ABBR_RE.match(text, pos)  # "ul. Spacerowa 27": the street word of Polish addresses
        if lead is not None:
            pos = lead.end()
        end = None
        parts = 0
        digit = False
        eu_postcode = False
        while parts < 6:
            p = _ADDR_PART_RE.match(text, pos)
            if p is None:
                break
            seg = p.group(0).strip(" \u00a0")
            # review L28: every small street word of the member states starts a part ("rue ...", "viale ...")
            if not seg or not (seg[:1].isupper() or seg[:1].isdigit()
                               or seg.split()[0].lower().rstrip(".") in _STREET_WORDS):
                break
            words = seg.split()
            if len(words) > 7 or not _addr_part_ok(seg):
                break
            low0 = words[0].lower().rstrip(".")
            if low0 in b.stopwords and low0 not in ("de", "la", "le", "via") and not words[0][:1].isdigit():
                break
            if any(ch.isdigit() for ch in seg):
                digit = True
            if _good_eu_postcode(seg):
                eu_postcode = True
            seg_end = p.start() + len(p.group(0).rstrip(" \u00a0"))
            end = seg_end
            parts += 1
            q_nxt = p.end()
            while q_nxt < len(text) and text[q_nxt] in " \u00a0":
                q_nxt += 1
            nxt = text[q_nxt:q_nxt + 1]
            low = " ".join(w.lower() for w in words)
            if parts > 1 and _COUNTRY_WORD_RE.fullmatch(seg) is not None:
                break  # review L28: the country ends the address ("..., 67100 Kokkola, Finland, and ...")
            if nxt == "(":
                c = re.compile(r"\(" + _SP + r"*([A-Z][\w ]{2,30}?)" + _SP + r"*\)").match(text, q_nxt)
                if c is not None and c.group(1).strip().lower() in b.places:
                    end = c.end()
                break
            if nxt != ",":
                break
            pos = q_nxt + 1
        if end is not None and digit and eu_postcode:
            _street, state_zip, uk_postcode = _us_uk_address_res()
            if state_zip.search(text, m.end(), end) or uk_postcode.search(text, m.end(), end):
                continue
            out.append((m.end(), end, "ADDRESS", "eu_address"))


# The countries of the EU and the EEA, of the Council of Europe and the United Kingdom, as the EU texts name them in
# an address ("..., 53500 Lappeenranta, Finland", "... 69007 Lyon (France)").
_COUNTRIES = ("Austria|Belgium|Bulgaria|Croatia|Cyprus|Czechia|Czech" + _SP + "Republic|Denmark|Estonia|Finland|France|"
              "Germany|Greece|Hungary|Ireland|Italy|Latvia|Lithuania|Luxembourg|Malta|Netherlands|the" + _SP
              + "Netherlands|Poland|Portugal|Romania|Slovakia|Slovenia|Spain|Sweden|Iceland|Liechtenstein|Norway|"
              "Switzerland|United" + _SP + "Kingdom|Albania|Andorra|Monaco|San" + _SP + "Marino|Serbia|Montenegro|Moldova|"
              "Ukraine|Turkey|Türkiye|Georgia|Armenia|Azerbaijan|North" + _SP + "Macedonia|Bosnia" + _SP + "and" + _SP
              + "Herzegovina|Belarus|Russia|the" + _SP + "Russian" + _SP + "Federation|Russian" + _SP + "Federation|Kosovo|"
              "Slovak" + _SP + "Republic|the" + _SP + "Slovak" + _SP + "Republic|Hellenic" + _SP + "Republic|the" + _SP
              + "Czech" + _SP + "Republic|Republic" + _SP + "of" + _SP + "Moldova|Vatican" + _SP + "City|Holy" + _SP
              + "See|Faroe" + _SP + "Islands|Greenland|Kazakhstan")
_COUNTRY_WORD_RE = re.compile(r"(?<![\w])(?:" + _COUNTRIES + r")(?![\w])")
_ADDRESS_CUE_GATE_RE = re.compile(r"(?i)office|resid|domicil|address|stablished|based|located|living|lives")
_COUNTRY_END_RE = re.compile(r"(?:," + _SP + r"*|" + _SP + r"*\(" + _SP + r"*|(?<=\d)" + _SP + r")(?P<c>" + _COUNTRIES
                             + r")(?P<close>" + _SP + r"*\))?(?![\w])")
# A postcode of the member states (4 to 6 digits, "L-1628", "56-400", "753 01", "XBX 1020", "3089 KN", "Dublin 2").
_POSTCODE_RE = re.compile(r"(?<![\w\-])(?:" + _EIRCODE + r"|\d{4}-\d{3}|[A-Z]{1,2}-\d{4,5}|\d{2}-\d{3}|\d{3}" + _SP + r"\d{2}|\d{4}" + _SP
                          + r"[A-Z]{2}|[A-Z]{3}" + _SP + r"?\d{4}|\d{4,6}|Dublin" + _SP + r"\d{1,2})(?![\w\-])")
_STREET_SMALL = frozenset({"rue", "avenue", "av", "boulevard", "bd", "chemin", "quai", "place", "allée", "impasse",
                           "route", "via", "viale", "piazza", "corso", "largo", "calle", "avenida", "paseo", "plaza",
                           "rua", "travessa", "strada", "bulevardul", "ul", "ulica", "al", "aleja", "triq", "odos",
                           "utca", "útja", "út", "tér", "straße", "strasse", "gasse", "weg", "platz", "laan", "straat",
                           "gade", "vej", "gatan", "vägen", "katu", "tie", "iela", "gatve", "tänav", "de", "des", "du",
                           "la", "le", "les", "di", "del", "della", "dei", "da", "do", "dos", "das", "van", "der", "den",
                           "ix", "il", "l", "ta", "tal", "u", "i", "e", "y"})
# Fix of the round 3 review (L18): the particles of that set are also the particles of a person's name ("<given> van
# der <surname>, <street> 12, ..."). The street words alone say that a part belongs to the address.
_NAME_PARTICLE_SMALL = frozenset({"de", "des", "du", "la", "le", "les", "di", "del", "della", "dei", "da", "do", "dos",
                                  "das", "van", "der", "den", "ix", "il", "l", "ta", "tal", "u", "i", "e", "y", "al"})
_STREET_WORDS = _STREET_SMALL - _NAME_PARTICLE_SMALL


def _addr_part_ok(seg: str) -> bool:
    """A comma-separated part of an address: at most seven words, written with capitals, digits and the small
    street words of the member states; no English word in small letters."""
    words = re.findall(r"[^\W\d_][\w'’\-]*\.?|\d[\w\-/]*", seg)
    if not words or len(words) > 7:
        return False
    for w in words:
        core = w.rstrip(".")
        if w[:1].isupper() or w[:1].isdigit():
            continue
        if core.lower() in _STREET_SMALL or "-" in core and core.split("-")[0].lower() in _STREET_SMALL:
            continue
        if _english_word(core):
            return False
    return True


_HOUSE_NUMBER_END_RE = re.compile(r"(?:at|in|on|to|from|is)" + _SP + r"+(\d{1,5}[A-Za-z]?(?:[\-/]\d{1,4})?)" + _SP + r"*$")


_ADDR_PART_MAX = 200  # characters: the longest part of an address between two commas


_COUNTRY_PROBES = (
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech", "Denmark", "Estonia", "Finland", "France",
    "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands",
    "Poland", "Portugal", "Romania", "Slovak", "Slovenia", "Spain", "Sweden", "Iceland", "Liechtenstein", "Norway",
    "Switzerland", "Kingdom", "Albania", "Andorra", "Monaco", "Marino", "Serbia", "Montenegro", "Moldova", "Ukraine",
    "Turkey", "Türkiye", "Georgia", "Armenia", "Azerbaijan", "Macedonia", "Bosnia", "Belarus", "Russia", "Kosovo",
    "Hellenic", "Vatican", "Holy ", "Holy\u00a0", "Faroe", "Greenland", "Kazakhstan",
)
_ADDRESS_CUE_SUBS = (
    "registered office", "head office", "residing at", "resident at", "domiciled at", "established at",
    "address", "based at", "located at", "living at", "lives at",
)
_ADDRESS_CUE_LOOSE = (
    "registered", "head", "residing", "resident", "domiciled", "established",
    "address", "based", "located", "living", "lives",
)


def eu_address_spans(text: str) -> list[tuple[int, int]]:
    """Street addresses of the EU texts: after a registered-office or residence cue, or before the country that ends
    them ("Kuitukatu 4, 53500 Lappeenranta, Finland", "41, rue des Glaïeuls, L-1628 Luxembourg"). Only an address
    with a postcode and another number (or a building word) is taken; a town with its country alone is a place."""
    out: list[tuple[int, int]] = []
    found: list[tuple[int, int]] = []
    cue_subs = _ADDRESS_CUE_LOOSE if ("\u00a0" in text or "\uf020" in text or "  " in text) else _ADDRESS_CUE_SUBS
    if any(w in text for w in cue_subs):
        _eu_addresses(text, found)
    out.extend((s, e) for s, e, _k, _r in found)
    if not any(c in text for c in _COUNTRY_PROBES):
        return out
    for c in (w.start() for w in _COUNTRY_WORD_RE.finditer(text)):
        m = None
        for back in (4, 3, 2, 1):  # the separator before the country: ", ", " ( ", "(", a postcode and a space
            x = _COUNTRY_END_RE.match(text, max(0, c - back))
            if x is not None and x.start("c") == c:
                m = x
                break
        if m is None:
            continue
        end = m.end("close") if m.group("close") else m.end("c")
        parts: list[tuple[int, int]] = []
        pos = m.start()
        while len(parts) < 6:
            # review L42: one part of an address is short, so the search back for its start is bounded (a text of
            # one long line with many country names no longer costs a scan back to its start each time)
            low = max(0, pos - _ADDR_PART_MAX)
            k = text.rfind(",", low, pos)
            line = text.rfind("\n", low, pos)
            start = max(k, line) + 1 if k >= 0 or line >= 0 or low == 0 else low
            if start >= pos:
                break
            seg = text[start:pos]
            seg_s = start + len(seg) - len(seg.lstrip(" \u00a0"))
            if "(" in seg or ")" in seg or not _addr_part_ok(seg):
                # "has lived since 1999 at 37, avenue Pasteur": the house number at the end of the clause before
                tail = _HOUSE_NUMBER_END_RE.search(seg)
                if tail is not None and "(" not in seg[tail.start():]:
                    parts.append((start + tail.start(1), pos))
                break
            parts.append((seg_s, pos))
            if k < 0 or k < line:
                break
            pos = k
        if not parts:
            continue
        # the parts that carry the address: from the farthest part with a digit or a street word
        segs = [text[a:z] for a, z in parts]
        digits = sum(len(re.findall(r"\d+", sg)) for sg in segs)
        seg_text = " , ".join(reversed(segs)) + " " + m.group("c")
        if not _good_eu_postcode(seg_text) or digits < 2 and not any(
                re.search(r"(?i)\b(?:house|building|park|centre|center|tower|level|unit|floor|block)\b", sg)
                for sg in segs):
            continue
        k = len(parts) - 1
        while k > 0 and not re.search(r"\d", segs[k]) and not any(
                w.lower().rstrip(".") in _STREET_WORDS for w in segs[k].split()) and not re.search(
                r"(?i)\b(?:house|building|park|centre|center|tower|level|unit|floor|block)\b", segs[k]):
            k -= 1  # a company or a person name before the address is no part of it
        first = parts[k][0]
        while first < len(text) and text[first] in " \u00a0":
            first += 1
        out.append((first, end))
    return out


def _eu_company_matches(text: str) -> list:
    """The matches of ``_EU_COMPANY_RE``, found from the legal forms (rare words) back to the name: the same
    matches as a scan of the whole text, at the cost of the forms only."""
    out = []
    last = 0
    for f in _EU_FORM_GATE_RE.finditer(text):
        if f.start() < last:
            continue
        m = None
        for x in _EU_COMPANY_END_RE.finditer(text, max(last, f.start() - 160), f.end()):
            if x.end("form") == f.end():
                m = x
                break
        if m is not None:
            out.append(m)
            last = m.end()
    return out


_AG_BEFORE_RE = re.compile(
    r"(?:Advocates?" + _SP + r"+General|Opinions?" + _SP + r"+(?:of|by|delivered" + _SP + r"+by)|(?<![\w])per)" + _SP
    + r"+(?:" + _COURTESY + r"\.?" + _SP + r"+)?$")
_AG_AFTER_RE = re.compile(
    r"(?:['’]s?)?" + _SP + r"+Opinion(?![\w])|,?" + _SP + r"+in" + _SP + r"+(?:his|her|their|the|an)" + _SP
    + r"+Opinion(?![\w])|" + _SP + r"+opined(?![\w])")
_AG_VERB_AFTER_RE = re.compile(
    r"(?:" + _SP + r"+(?:also" + _SP + r"+)?(?:said|observed|noted|stated|considered|concluded|proposed|suggested|"
    r"explained|pointed|took|recalled|emphasised|emphasized|advised|recommended|expressed)(?![\w])"
    r"[^.;\n]{0,60}?(?<![\w])(?:his|her|the)" + _SP + r"+Opinion(?![\w])(?!" + _SP + r"+of(?![\w])))")
_STATE_ZIP_AFTER_RE = re.compile(r",?" + _SP + r"{0,2}(?:\d{5}(?:-\d{4})?(?![\d\w])|USA(?![\w])|U\.S\.A?\.?|United"
                                 + _SP + r"+States)")
_STREET_PART_BEFORE_RE = re.compile(r"(?:\d[^,\n]{0,40}|(?<![\w])(?:in|near|outside)),?" + _SP + r"{1,2}$")


def _advocate_general_place(text: str, s: int, e: int) -> bool:
    """A judicial word stands with "<Surname> AG" (name from ``s``, form to ``e``): the office or "Opinion of"
    right before the name, "Opinion" right after the form, or a verb of what an Advocate General does after the
    form with "his Opinion", "her Opinion" or "the Opinion" in the same clause (not "the Opinion of" another)."""
    return _AG_BEFORE_RE.search(text, max(0, s - 40), s) is not None or _AG_AFTER_RE.match(text, e) is not None \
        or _AG_VERB_AFTER_RE.match(text, e) is not None


def _state_code_place(text: str, s: int, e: int) -> bool:
    """", NV" after a town (name from ``s``, code to ``e``) is the code of a State: a ZIP code or the country
    follows it, or the part before the town is a street line or a word of place ("in <Town>, NV")."""
    return _STATE_ZIP_AFTER_RE.match(text, e) is not None \
        or _STREET_PART_BEFORE_RE.search(text, max(0, s - 48), s) is not None


def _eu_companies(text: str, out: list, prot=None) -> None:
    b = _bundle()
    names: list[tuple[int, int, str]] = []
    for m in _eu_company_matches(text):
        if prot is not None and prot(m.start("name"), m.end("form")):
            continue  # review L11: no name and no alias is learned on protected legal text
        # the name starts after the last English word in small letters, operative verb, title or function word
        toks = list(re.finditer(r"[^\W\d_][\w'’\-]*|\d[\w\-]*|&", m.group("name")))
        cut = 0
        for i, t in enumerate(toks):
            w = t.group()
            low = w.lower()
            if (not w[:1].isupper() and not w[:1].isdigit() and low not in _NAME_CONNECTORS and _english_word(w)) \
                    or low in _OPERATIVE_WORDS or _low(w) in b.stopwords and w[:1].isupper() or _low(w) in _COURTESY_LOW \
                    or any(p in b.roles or p in _PERSON_NOUNS or p.rstrip("s") in b.roles for p in low.split("-")) \
                    or low in b.months_days or (i == cut and re.fullmatch(r"(?:1[89]|20)\d{2}|\d{1,2}", w)):
                # a role, a month, a day or a year before the name ("On 9 October 2026 X Oyj"). Review L37: a
                # number after a word of the name is part of the name ("Studio 54 Media GmbH")
                cut = i + 1
        while cut < len(toks) and toks[cut].group().lower() in _NAME_CONNECTORS:
            cut += 1
        if cut >= len(toks):
            continue
        s = m.start("name") + toks[cut].start()
        if s > 0 and text[s - 1] in "/-":
            continue  # "Defendants/Counter-Plaintiffs ...": the name starts inside a compound of party roles (review
            # L37: tested at the start of the name after the cut, so "<Role>/<Role> <name> GmbH" keeps its name)
        words = [t.group() for t in toks[cut:]]
        caps = [w for w in words if w[:1].isupper()]
        lows = [w for w in words if not w[:1].isupper() and w.lower() not in _NAME_CONNECTORS]
        form0 = m.group("form")
        if form0 == "NV" and "," in m.group("sep") and _state_code_place(text, s, m.end("form")):
            continue  # review L16: "12 Sorrel Road, <Town>, NV 99999": the code of a State after a town
        if form0 == "AG" and "," not in m.group("sep"):
            # review L16: "Advocate General <Surname> AG", "<Surname> AG's Opinion": the surname of an Advocate
            # General with the short form of the office after it, never a company. The surname is a person, as the
            # surname of a judge before a judicial post-nominal; nothing is learned as a short name of a company
            k = cut
            while k < len(toks) - 1 and toks[k].group() in ("Advocate", "Advocates", "General", "First"):
                k += 1
            s_ag = m.start("name") + toks[k].start()
            rest = [t.group() for t in toks[k:]]
            if 1 <= len(rest) <= 3 and all(w[:1].isupper() or w.lower() in _NAME_CONNECTORS for w in rest) \
                    and (k > cut or _advocate_general_place(text, s_ag, m.end("form"))):
                out.append((s_ag, m.end("name"), "PERSON", "advocate_general"))
                continue
        if lows and (any(_english_word(w) for w in lows) or len(lows) > 3):
            continue  # "the shares of the company SA": an English word in small letters is no part of a name;
            # up to 3 lowercase non-English trade words ("advokátní kancelář s.r.o.", "dopravní kancelář a.s.") are fine.
        if not caps or _public_name(caps) or all(_low(w) in b.places or _TREATY_ADJ_LIKE.fullmatch(w) for w in caps):
            continue
        if len(caps) == 1 and _english_word(caps[0]) and _low(caps[0]) not in b.all_first_names \
                and m.group("form") in ("SA", "AB", "SE", "AG", "KG", "OE", "NV", "BV", "SL", "Limited"):
            continue  # "the Financial SA": an ordinary word before a short form
        # the legal form stays readable, as for every company of the English rules (the product default "legal
        # form in clear"); a covered form of one jurisdiction of the English rules is masked with the name
        e = m.end("name")
        form = m.group("form")
        key = re.sub(r"[ \u00a0.]", "", form).lower()
        if key == "as":
            key = "as_cz"  # "a.s." (Czech, Slovak); "AS" without dots is not read here
        if key == "sàrl" or key == "sarl" and "à" in form:
            key = "sàrl"
        if key in _EU_COVERED and not (key == "sl" and "." not in form and m.group("sep").strip() != ","
                                       and len(re.findall(r"[^\W\d_]+", text[s:e])) < 2):
            fe = m.end("form")  # a form of one member state is masked with the name
        else:
            fe = en_orgs.cover_form_end(text, e)
        out.append((s, fe if fe is not None else e, "ORG", "eu_company"))
        names.append((s, m.end("form"), text[s:e]))
    # the short names given in brackets ("Jasnor Elektro sp. z o.o. (' Jasnor ')", "(' LF ')"), and their uses
    aliases: set[str] = set()
    for s, e, name in names:
        a = _ALIAS_RE.match(text, e)
        if a is not None and _alias_of(a.group("alias"), name):
            aliases.add(a.group("alias"))
    # every other mention of the full name without its form, and of the aliases
    short = {name for _s, _e, name in names if len(name) >= 4} | aliases
    if short:
        taken = [(a, z) for a, z, k, r in out if r == "eu_company"]
        alt = re.compile(r"(?<![\w\-/])(?:" + "|".join(sorted(map(re.escape, short), key=len, reverse=True))
                         + r")(?![\w\-/])")
        for m in alt.finditer(text):
            if any(a <= m.start() and m.end() <= z for a, z in taken):
                continue  # already inside the span of the full name with its form
            out.append((m.start(), m.end(), "ORG", "eu_company"))


_NAME_CONNECTORS = frozenset({"de", "do", "da", "das", "dos", "di", "del", "della", "van", "von", "der", "den", "du",
                              "des", "la", "le", "y", "i", "og", "e", "kai", "et", "und", "and"})
_OPERATIVE_WORDS = frozenset({"orders", "declares", "dismisses", "annuls", "rules", "refers", "holds", "finds",
                              "grants", "rejects", "upholds", "between", "against", "and", "v", "by", "of", "for",
                              "from", "to", "with", "the", "in", "on", "at", "supported", "intervener", "applicant",
                              "defendant", "including", "namely"})


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

_EU_FORM_GATE_RE = re.compile(r"(?<![\w])(?:" + _EU_FORMS + r")(?![\w])(?![\-‐‑]\d)")
_EU_FORM_FULL_RE = re.compile(_EU_FORMS)


def _protected_test(protected):
    """``protected`` as a test ``prot(start, end)``: an object with ``overlaps(start, end)`` (the span index of the
    masker) or a list of (start, end) spans; None when there is none."""
    if protected is None:
        return None
    if hasattr(protected, "overlaps"):
        return protected.overlaps
    spans = sorted((int(x[0]), int(x[1])) for x in protected)
    if not spans:
        return None
    starts = [s for s, _e in spans]
    ends: list[int] = []
    top = 0
    for _s, e in spans:
        top = max(top, e)
        ends.append(top)  # the farthest end of the spans that start at or before this one

    def prot(s: int, e: int) -> bool:
        from bisect import bisect_left

        i = bisect_left(starts, e)  # the spans that start before ``e``
        return i > 0 and ends[i - 1] > s

    return prot


_EU_FORM_TOKENS = frozenset({
    "sp.", "Sp.", "sp.j.", "Sp.j.", "sp.k.", "Sp.k.", "sp.p.", "Sp.p.", "sp.z", "Sp.z", "S.à", "S.a", "S.àr.l.", "S.ar.l.",
    "S.A.R.L.", "S.A.R.L", "S.a.r.l.", "S.a.r.l", "S.P.A.", "S.P.A", "S.R.L.", "S.R.L", "A.G.", "K.G.", "S.E.", "p.l.c.",
    "S.", "d.d.", "D.d.", "d.", "D.", "d.o.o.", "D.o.o.", "j.d.o.o.", "J.d.o.o.", "d.n.o.", "D.n.o.", "k.d.", "K.d.",
    "k.s.", "K.s.", "v.o.s.", "V.o.s.", "S.N.C.", "S.n.c.", "S.C.S.", "S.C.A.", "S.K.A.", "S.A.S.U.", "SASU", "EURL",
    "GIE", "SELARL", "SELAS", "SCP", "SCI", "S.C.I.", "SCRL", "S.a.s.", "S.c.a.r.l.", "S.A.U.", "S.L.N.E.", "S.Coop.", "SGPS",
    "V.O.F.", "VOF", "B.V.B.A.", "C.V.B.A.", "CVBA", "CommV", "NV/SA", "SA/NV", "I/S", "K/S", "P/S", "AMBA", "Osk", "Abp", "Bt.", "Bt", "Kkt.", "Kkt",
    "A.E.", "E.P.E.", "I.K.E.", "O.E.", "E.E.", "VšĮ", "MTÜ", "GEIE", "EWIV", "EEIG", "SCE",
    "a.s.", "A.s.", "a.s", "A.s", "a.", "A.", "s.r.o.", "S.r.o.", "s.r.o", "S.r.o", "s.", "e.V.", "e.V", "e.G.", "eG", "e.",
    "gGmbH", "mbH", "UG", "vzw", "Vzw", "VZW", "asbl", "Asbl", "ASBL",
    "bvba", "Bvba", "BVBA", "sprl", "Sprl", "SPRL", "Oyj", "Oy", "AB", "A/S", "ApS", "ASA", "NV", "N.V.",
    "BV", "B.V.", "SA", "S.A.", "SAS", "S.A.S.", "SARL", "SpA", "S.p.A.", "Srl", "S.r.l.", "SRL", "SL", "S.L.",
    "S.L.U.", "SLU", "Lda", "Lda.", "Kft", "Kft.", "Zrt", "Zrt.", "Nyrt", "Nyrt.", "EOOD", "EAD", "OOD", "AG",
    "GmbH", "KG", "OHG", "KGaA", "SE", "IKE", "OE", "UAB", "SIA", "OÜ", "ehf", "Ehf", "ehf.", "Ehf.", "SCSp",
    "A.Ş.", "A.Ş", "Şti.", "Şti",
})
_EU_FORM_STRONG = frozenset(_EU_FORM_TOKENS - {"S.", "d.", "D.", "a.", "A.", "s.", "e."})
_EU_FORM_SPLIT_RE = re.compile(r"[,;()\[\]\"'“”‘’\-‐‑]+")


def _has_eu_form_probe(text: str) -> bool:
    """Fast O(tokens) check whether ``text`` holds any EU legal form token before running ``_EU_FORM_GATE_RE``."""
    # Every _EU_COMPANY_RE match has a space or comma before the form; splitting on whitespace + checking
    # stripped/comma-split pieces takes ~1.5ms on 300KB (vs 8-18ms for 64 substring scans + regex).
    strong = _EU_FORM_STRONG
    for raw in set(text.split()):
        if raw in strong:
            return True
        if len(raw) <= 18:
            if raw.startswith(("sp.", "Sp.")):
                return True
            trimmed = raw.strip(",.;:()[]\"'“”‘’")
            if trimmed in strong or (raw.rstrip(",;:()[]\"'“”‘’") in strong):
                return True
            if ("," in raw or "-" in raw or "‐" in raw or "‑" in raw or "(" in raw or ")" in raw
                    or "'" in raw or "’" in raw):
                for part in _EU_FORM_SPLIT_RE.split(raw):
                    if part in strong:
                        return True
    # Only the rare spaced dotted forms ("S. à r.l.", "d. d.", "d. o. o.", "a. s.", "s. r. o.", "e. V.")
    return any(p in text for p in ("S. à", "S. a", "S.\u00a0à", "S.\u00a0a", "d. d.", "D. d.", "d.\u00a0d.", "D.\u00a0d.",
                                   "o. o.", "o.\u00a0o.", "a. s.", "A. s.", "a.\u00a0s.", "A.\u00a0s.",
                                   "r. o.", "r.\u00a0o.", "e. V.", "e.\u00a0V."))


# ---------------------------------------------------------------------------
# 11. Local place-tied detention/police facilities and multi-word military/police ranks (0.4.6 Track 3)
# ---------------------------------------------------------------------------

_FACILITY_PROBES = ("HMP", "HM Prison", "Prison", "prison", "Constabulary", "Detention", "Remand", "Penitentiary",
                    "Probation Service", "Police Station", "Training Centre", "Training Center")
_HMP_RE = re.compile(
    r"(?<![\w])(?:HMP|HM" + _SP + r"+Prison)" + _SP + r"+(?!(?:and" + _SP + r"+)?(?:Probation|Service)\b)"
    r"([" + _UC + r"][\w'’\-]+(?:" + _SP + r"+[" + _UC + r"][\w'’\-]+){0,2})(?![\w])"
)
_FACILITY_HEAD_RE = re.compile(
    r"(?<![\w])(?P<pre>(?:[" + _UC + r"][\w'’\-]+(?:" + _SP + r"+(?:of" + _SP + r"+)?)?){1,4}?)"
    r"(?:(?:[A-Z]-type|Military|State|Central|Regional|Local|District|Closed|Open|High-Security|Maximum-Security|"
    r"Women['’]s|Men['’]s|County|Royal|Corrective|Youth|Young" + _SP + r"+Offenders?)" + _SP + r"+){0,2}"
    r"(?P<head>[Pp]rison|Constabulary|Penitentiary|Detention" + _SP + r"+Cent(?:re|er)|Remand" + _SP
    + r"+Cent(?:re|er)|Probation" + _SP + r"+Service|Police" + _SP + r"+Station|"
    r"Corrective" + _SP + r"+Training" + _SP + r"+Cent(?:re|er))(?![\w])"
)
_FACILITY_BAD_FIRST = frozenset({
    "the", "a", "an", "this", "that", "his", "her", "their", "our", "its", "any", "each", "in", "at", "to", "from",
    "of", "for", "by", "on", "with", "under", "into", "after", "before", "during", "while", "when", "where", "which",
    "national", "federal", "general", "european", "international", "supreme", "crown", "royal", "hm", "her", "his",
    "governor", "director", "chief", "officer", "officers", "warder", "staff", "service", "court", "courts", "judge",
    "prison", "local", "central", "state", "regional", "district", "military", "open", "closed", "civil", "criminal",
})
_FACILITY_ACR_RE = re.compile(
    _SP + r"*\((?:[^()\n]{0,50}?(?:hereinafter" + _SP + r"+(?:called|referred" + _SP + r"+to" + _SP
    + r"+as)" + _SP + r"+(?:the" + _SP + r"+)?)?)?[“\"']?(?:the" + _SP
    + r"+)?(?P<acr>[A-Z]{2,8})[”\"']?\)"
)
_MIL_PROBES = ("Wing Commander", "Squadron Leader", "Flight Lieutenant", "Air Vice-Marshal", "Air Commodore",
               "Air Marshal", "Group Captain", "Flying Officer", "Pilot Officer", "Lieutenant-Colonel",
               "Lieutenant-Commander", "Major-General", "Brigadier-General", "Rear-Admiral", "Vice-Admiral",
               "Sub-Lieutenant", "Warrant Officer", "Petty Officer", "Staff Sergeant", "Lance Corporal",
               "Detective Chief Inspector", "Detective Inspector", "Detective Sergeant", "Detective Constable",
               "Police Constable", "Chief Inspector", "Chief Superintendent")
_MIL_RANK_RE = re.compile(
    r"(?<![\w])(?:Wing" + _SP + r"+Commander|Squadron" + _SP + r"+Leader|Flight" + _SP + r"+Lieutenant|"
    r"Air" + _SP + r"+(?:Vice-)?Marshal|Air" + _SP + r"+Commodore|Group" + _SP + r"+Captain|"
    r"(?:Flying|Pilot|Warrant|(?:Chief" + _SP + r"+)?Petty)" + _SP + r"+Officer|"
    r"Lieutenant-(?:Colonel|Commander)|(?:Major|Brigadier)-General|(?:Rear|Vice)-Admiral|Sub-Lieutenant|"
    r"Staff" + _SP + r"+Sergeant|Lance" + _SP + r"+Corporal|"
    r"Detective" + _SP + r"+(?:Chief" + _SP + r"+)?(?:Inspector|Sergeant|Constable)|"
    r"Police" + _SP + r"+Constable|Chief" + _SP + r"+(?:Inspector|Superintendent))"
    + _SP + r"+(?P<name>(?:[A-Z]\." + _SP + r"+){0,2}(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-]+"
    r"(?:" + _SP + r"+(?:Ma?c|O['’])?[" + _UC + r"][\w'’\-]+)?)(?![\w])"
)


def _local_facility_spans(text: str, out: list, prot=None) -> None:
    """0.4.6 (Track 3): individual named prisons, detention centres, local constabularies and probation units
    (place-tied local facilities, never national courts or ministries)."""
    if not any(p in text for p in _FACILITY_PROBES):
        return
    b = _bundle()
    found: list[tuple[int, int]] = []
    if "HMP" in text or "HM Prison" in text:
        for m in _HMP_RE.finditer(text):
            if prot is not None and prot(m.start(), m.end()):
                continue
            found.append((m.start(), m.end()))
    for m in _FACILITY_HEAD_RE.finditer(text):
        s, e = m.start(), m.end()
        if prot is not None and prot(s, e):
            continue
        pre_words = re.findall(_WORD, m.group("pre"))
        # Trim leading stopwords/determiners/titles that were capitalised at sentence start
        trim = 0
        while trim < len(pre_words) and _low(pre_words[trim]) in _FACILITY_BAD_FIRST:
            trim += 1
        if trim >= len(pre_words):
            continue
        if trim > 0:
            s = text.find(pre_words[trim], s, e)
            if s < 0 or s >= e:
                continue
        kept = pre_words[trim:]
        # Require at least one proper place/name word (not purely generic adjectives/legal words)
        if all(_low(w) in b.stopwords or _low(w) in b.legal_terms or _low(w) in b.roles for w in kept):
            continue
        # "Her Majesty's Prison Service" / "HM Prison Service" stays clear
        if text[e:e + 12].lstrip(" \u00a0").startswith(("Service", "and Probation")):
            continue
        found.append((s, e))
    if not found:
        return
    acros: set[str] = set()
    for s, e in found:
        out.append((s, e, "ORG", "local_facility"))
        am = _FACILITY_ACR_RE.match(text, e)
        if am is not None:
            acr = am.group("acr")
            if not _known_acronym(acr) and acr not in _NOT_CAP_INITIALS and not _ROMAN_RE.fullmatch(acr):
                acros.add(acr)
    if acros:
        alt = re.compile(r"(?<![\w\-/])(?:" + "|".join(sorted(map(re.escape, acros), key=len, reverse=True))
                         + r")(?![\w\-/])")
        for m in alt.finditer(text):
            if prot is not None and prot(m.start(), m.end()):
                continue
            out.append((m.start(), m.end(), "ORG", "local_facility"))


def _military_rank_names(text: str, out: list, prot=None) -> None:
    """0.4.6 (Track 3): person names following multi-word military, naval, air-force or police ranks."""
    if not any(p in text for p in _MIL_PROBES):
        return
    b = _bundle()
    for m in _MIL_RANK_RE.finditer(text):
        s, e = m.start("name"), m.end("name")
        if prot is not None and prot(s, e):
            continue
        words = re.findall(_WORD, m.group("name"))
        if not words or all(_low(w) in b.stopwords or _low(w) in b.roles or _low(w) in b.legal_terms for w in words):
            continue
        out.append((s, e, "PERSON", "military_rank"))


# ---------------------------------------------------------------------------
# 12. EU judgments and Official Journal acts: party headers, counsel/agents, colon roles, OJ signatures (0.4.6 Track 5)
# ---------------------------------------------------------------------------

_EU_SEAT_RE = re.compile(
    _SP + r"*," + _SP + r"+(?:established" + _SP + r"+in|with" + _SP + r"+its" + _SP + r"+registered" + _SP
    + r"+office" + _SP + r"+in|having" + _SP + r"+its" + _SP + r"+(?:seat|registered" + _SP + r"+office)" + _SP
    + r"+in|incorporated" + _SP + r"+in)" + _SP + r"+[" + _UC + r"]"
)
_EU_RESIDE_RE = re.compile(
    _SP + r"*," + _SP + r"+(?:residing" + _SP + r"+in|domiciled" + _SP + r"+in)" + _SP + r"+[" + _UC + r"]"
)
_EU_ACR_TRAIL_RE = re.compile(_SP + r"*\(" + _SP + r"*(?P<acr>[A-Z]{2,8}(?:[\-/][A-Z0-9]{1,6})?)" + _SP + r"*\)" + _SP + r"*$")
_EU_FOREIGN_ORG_PROBES = (
    "Union des ", "Association des ", "Fédération ", "Fondation ", "Société ", "Compagnie ", "Syndicat ",
    "Verein ", "Stiftung ", "Verband ", "Gewerkschaft ", "Sparkasse ", "Volksbank ",
    "Banque ", "Banco ", "Banca ", "Banka ", "Kancelaria ", "Advokátní ", "Cooperativa ",
    "Confederación ", "Confederazione ", "Federación ", "Federazione ",
)
_EU_FOREIGN_ORG_RE = re.compile(
    r"(?<![\w\-])(?P<org>(?:Union" + _SP + r"+des|Association" + _SP + r"+des|Fédération|Fondation|Société|"
    r"Compagnie|Syndicat|Verein|Stiftung|Verband|Gewerkschaft|Sparkasse|Volksbank|Banque|Banco|Banca|Banka|"
    r"Kancelaria|Advokátní" + _SP + r"+kancelář|Cooperativa|Confederación|Confederazione|Federación|Federazione)"
    r"(?:" + _SP + r"+(?:[" + _UC + r"0-9][\w'’\-&.]*|[" + _LC + r"][\w'’\-]{1,22})){1,7})"
    r"(?=" + _SP + r"*(?:[,.;\n]|\(" + _SP + r"*[A-Z]{2,8}))"
)
_EU_H = r"[\-\u2010\u2011]"
_EU_INIT = r"(?:[" + _UC + r"](?:\." + _EU_H + r"[" + _UC + r"])?|" + r"(?:Ch|Ph|Th|Sz|Cs|Zs|Gy|Ny|Ly|Dz|Fr|St|Kr|Br|Gr|Pr|Tr|Chr|Kl))"
_EU_COLON_ROLE_PROBES = ("Advocate General", "Registrar", "Judge-Rapporteur", "For the Commission",
                         "For the Council", "For the European Parliament", "For the European Central Bank",
                         "For the ", "On behalf of the President")
_EU_COLON_ROLE_RE = re.compile(
    r"(?<![\w])(?:Advocate" + _SP + r"+General|Judge-Rapporteur|Registrar)" + _SP + r"*:" + _SP + r"+"
    r"(?P<name>(?:" + _EU_INIT + _SP + r"?\." + _SP + r"?){1,3}"
    r"(?:(?:van|von|de|der|den|du|da|di|del|della|le|la|Ó|Ní|Mac|Mc)" + _SP + r"+){0,2}"
    r"[" + _UC + r"][\w'’\-\u2010\u2011]+(?:" + _SP + r"+[" + _UC + r"][\w'’\-\u2010\u2011]+)?|"
    r"[" + _UC + r"][" + _LC + r"'’\-\u2010\u2011]+" + _SP + r"+(?:(?:van|von|de|der|den|du|da|di|le|la)" + _SP + r"+){0,2}"
    r"[" + _UC + r"][\w'’\-\u2010\u2011]+)(?![\w])"
)
_EU_OJ_SIG_RE = re.compile(
    r"For" + _SP + r"+the" + _SP + r"+(?:European" + _SP + r"+)?(?:Commission|Council|Parliament|Central" + _SP
    + r"+Bank|Committee|Agency|Authority|Board|Supervisory" + _SP + r"+Board|Governing" + _SP + r"+Council|Executive" + _SP + r"+Board)"
    r"[\s\u00a0]{1,40}(?:On" + _SP + r"+behalf" + _SP + r"+of" + _SP + r"+)?(?:The" + _SP + r"+|the" + _SP + r"+)?"
    r"(?:President|Vice-President|High" + _SP + r"+Representative|Secretary-General|Commissioner|Chair(?:person|man|woman)?|"
    r"Executive" + _SP + r"+Director|Director-General|Director|Member" + _SP + r"+of" + _SP + r"+the" + _SP + r"+Commission)[\s\u00a0]{1,8}"
    r"(?P<name>(?:(?:" + _EU_INIT + _SP + r"?\." + _SP + r"?){1,2}"
    r"(?:(?:VON|VAN|DE|DER|DEN|DU|DA|DI|LA|LE|von|van|de|der|den|du|da|di|la|le)" + _SP + r"+){0,2}"
    r"[" + _UC + r"][\w'’\-\u2010\u2011]{1,}|"
    r"[" + _UC + r"][" + _LC + r"'’\-\u2010\u2011]+(?:" + _SP + r"+[" + _UC + r"][" + _LC + r"'’\-\u2010\u2011]+)?"
    r"(?:" + _SP + r"+(?:(?:VON|VAN|DE|DER|DEN|DU|DA|DI|LA|LE|von|van|de|der|den|du|da|di|la|le)" + _SP + r"+){0,2}"
    r"[" + _UC + r"]{2,}(?:[\-\u2010\u2011][" + _UC + r"]{2,})?|(?:" + _SP + r"+[" + _UC + r"][" + _LC + r"'’\-\u2010\u2011]+){1,2})))"
)
_EU_AGENT_LIST_RE = re.compile(
    r"(?:represented" + _SP + r"+by|assisted" + _SP + r"+by|," + _SP + r"+by)" + _SP + r"+"
    r"(?P<list>[^\n;]{3,240}?)" + _SP + r"*," + _SP + r"+"
    r"(?:acting" + _SP + r"+as" + _SP + r"+Agents?|lawyers?|avocats?|avocată|Rechtsanw[äa]lte?n?|abogad[oa]s?|avvocat[io]|"
    r"advocat(?:en|er)?|advokaat|advokatas|advokáti?|advokat|adwokat(?:ci|ów)?|radc(?:a|owie|ą)" + _SP + r"+prawn(?:y|i|ym)|"
    r"ügyvéd(?:ek)?|asianajaja|dikigor(?:os|oi)|avukat|professors?|barristers?|solicitors?|"
    r"(?:Senior|Junior)" + _SP + r"+Counsel|SC|BL|KC|QC|advisers?)\b"
)
_EU_ONE_COUNSEL_RE = re.compile(
    r"(?:(?:Mr|Mrs|Ms|Dr|Prof|Professor)\.?" + _SP + r"+)?"
    r"(?P<name>(?:" + _EU_INIT + _SP + r"?\." + _SP + r"?){1,3}"
    r"(?:(?:van|von|de|der|den|du|da|di|del|della|le|la|Ó|Ní|Nic|Mac|Mc)" + _SP + r"+){0,2}"
    r"(?:Ma?c|O['’]|D['’])?[" + _UC + r"][\w'’\-\u2010\u2011]+(?:" + _SP + r"+[" + _UC + r"][\w'’\-\u2010\u2011]+)?|"
    r"[" + _UC + r"][" + _LC + r"'’\-\u2010\u2011]+(?:" + _SP + r"+(?:van|von|de|der|den|du|da|di|del|della|le|la|Ó|Ní|Mac|Mc))?"
    r"(?:" + _SP + r"+(?:Ma?c|O['’]|D['’])?[" + _UC + r"][\w'’\-\u2010\u2011]+){1,2})"
)
_EU_PUBLIC_INST_WORDS = frozenset({
    "european", "union", "commission", "council", "parliament", "court", "tribunal", "government", "republic",
    "kingdom", "grand", "duchy", "state", "ministry", "minister", "authority", "agency", "office", "central",
    "department", "secretary", "commissioners", "revenue", "treasury", "customs", "tax", "inland", "police",
    "prosecutor", "prosecutions", "attorney", "solicitor", "ombudsman", "regulator", "supervisory", "inspector",
    "municipality", "municipal", "provincial", "regional", "national", "federal", "public", "board", "chamber",
    "senate", "assembly", "crown", "commonwealth", "principality", "prefect", "mayor", "governor", "director",
    "immigration", "migration", "asylum", "welfare", "social", "pensions", "justice", "interior", "finance",
    "economy", "environment", "health", "labour", "employment", "education", "defence", "foreign", "agriculture",
    "ecb", "euipo", "ohim", "eba", "esma", "efsa", "ema", "echa", "acer", "eiopa", "srb", "frontex", "europol",
    "eppo", "olaf", "eurojust", "cedefop", "etf", "emsa", "easa", "era", "gsa", "euspa", "enisa", "berec",
    "eige", "fra", "ecdc", "eu-osha", "eurofound", "emcdda", "euaa", "easo", "cpvo", "cdt", "eu-lisa", "ela",
})
# Closed list of generic common-noun words for national public authorities across all 24 EU languages
# (tax, customs, immigration, police, ministries, municipalities, regulators, social security).
# Checked only when a phrase carries no corporate legal form.
_EU_PUBLIC_AUTH_WORDS = frozenset({
    # Dutch / Flemish
    "staatssecretaris", "ministerie", "belastingdienst", "inspecteur", "college", "burgemeester", "wethouders",
    "raad", "openbaar", "autoriteit", "commissie", "gemeente", "provincie", "rijk", "staat", "koninkrijk",
    "bestuur", "directie", "dienst", "kamer", "centrale", "uitvoeringsinstituut", "justitie", "veiligheid",
    "financien", "financiën", "onderwijs", "volksgezondheid", "binnenlandse", "buitenlandse",
    # German / Austrian
    "finanzamt", "bundesamt", "bundesministerium", "bundesrepublik", "bundesagentur", "bundesnetzagentur",
    "bundeskartellamt", "landesamt", "landesregierung", "staatsanwaltschaft", "generalbundesanwalt", "behörde",
    "behorde", "gemeinde", "stadt", "freistaat", "land", "senat", "magistrat", "bezirkshauptmannschaft",
    "sozialversicherung", "finanzdirektion", "hauptzollamt", "zollamt", "krankenkasse", "rentenversicherung",
    "polizeipräsidium", "polizei", "finanzgericht", "verwaltungsgericht", "amtsgericht", "landgericht",
    "oberlandesgericht", "bundesgerichtshof", "bundesfinanzhof", "bundesverwaltungsgericht", "bundessozialgericht",
    "bundesarbeitsgericht", "datenschutzbeauftragte", "beauftragte", "beauftragter", "regierungspräsidium",
    # French / Belgian / Luxembourg
    "ministre", "ministère", "préfet", "préfecture", "procureur", "direction", "administration", "autorité",
    "commune", "mairie", "ville", "département", "région", "état", "république", "gouvernement", "service",
    "agence", "caisse", "inspection", "juridiction", "chambre", "directeur", "receveur", "contrôleur", "trésor",
    "douanes", "gendarmerie", "établissement", "fonds", "ordre", "urssaf", "cnil", "amf", "acpr", "arcep",
    # Spanish
    "agencia", "administración", "tesorería", "seguridad", "hacienda", "ayuntamiento", "diputación", "gobierno",
    "comunidad", "junta", "generalitat", "consejería", "conselleria", "dirección", "instituto", "servicio",
    "delegación", "subdelegación", "autoridad", "comisión", "estado", "reino", "policía", "oficina", "registro",
    "tributaria", "aepd", "cnmc",
    # Italian
    "agenzia", "amministrazione", "comune", "provincia", "regione", "stato", "repubblica", "governo", "prefettura",
    "autorità", "commissione", "istituto", "ente", "direzione", "ufficio", "ispettorato", "guardia", "polizia",
    "dipartimento", "presidenza", "camera", "ordine", "entrate", "dogane", "garante", "inps", "inail", "agcm", "agcom",
    # Polish
    "dyrektor", "izba", "urząd", "urzad", "prezes", "komendant", "prokurator", "wojewoda", "prezydent", "burmistrz",
    "wójt", "starosta", "rada", "gmina", "miasto", "powiat", "skarb", "państwo", "państwa", "rzeczpospolita",
    "zakład", "kasa", "inspekcja", "inspektor", "komisja", "krajowa", "krajowej", "narodowy", "policja", "straż",
    "szef", "naczelnik", "samorządowe", "administracji", "skarbowej", "uodo",
    # Portuguese
    "autoridade", "administração", "direção", "serviço", "câmara", "município", "república", "procuradoria",
    "comissão", "inspeção", "segurança", "fazenda", "região", "secretaria", "tributária", "aduaneira",
    # Swedish / Danish / Finnish
    "skatteverket", "migrationsverket", "försäkringskassan", "tullverket", "polismyndigheten", "arbetsförmedlingen",
    "kronofogdemyndigheten", "finansinspektionen", "konkurrensverket", "konsumentverket", "naturvårdsverket",
    "länsstyrelsen", "kommun", "staten", "riksdagen", "regeringen", "justitiekanslern", "åklagarmyndigheten",
    "skatteministeriet", "udlændingenævnet", "ankestyrelsen", "styrelsen", "ministeriet", "kommune", "politiet",
    "anklagemyndigheden", "verohallinto", "maahanmuuttovirasto", "kansaneläkelaitos", "ministeriö", "virasto",
    "kunta", "kaupunki", "tulli", "poliisi", "valtio",
    # Czech / Slovak / Hungarian / Romanian / Bulgarian / Croatian / Slovenian / Baltic / Greek / Irish / Maltese
    "finanční", "odvolací", "ředitelství", "úřad", "urad", "správa", "česká", "slovenská", "republika", "státní",
    "obec", "město", "kraj", "policie", "polícia", "komise", "komisia", "inspekce", "inšpekcia", "okresní", "krajský",
    "minisztérium", "igazgatóság", "hivatal", "hatóság", "önkormányzat", "ügyészség", "rendőrség", "kormány",
    "kormányhivatal", "nemzeti", "állami", "főigazgatóság", "központ", "nav",
    "ministerul", "agenția", "agentia", "administrația", "direcția", "directia", "autoritatea", "consiliul",
    "primăria", "municipiul", "orașul", "comuna", "județul", "statul", "guvernul", "inspectoratul", "parchetul",
    "oficiul", "casa", "poliția", "serviciul", "comisia", "anaf",
    "direktor", "direktsia", "agentsia", "obshtina", "natsionalna", "darzhavna", "izpalnitelna", "teritorialna",
    "okrazhna", "rayonna", "glavna", "komisia", "ministarstvo", "ministrstvo", "uprava", "agencija", "državno",
    "državna", "grad", "općina", "občina", "zavod", "ured", "inspektorat", "inšpektorat", "policija", "odvjetništvo",
    "tožilstvo", "ministerija", "tarnyba", "inspekcija", "departamentas", "savivaldybė", "respublika", "valstybinė",
    "valsts", "dienests", "pārvalde", "ministrija", "pašvaldība", "ministeerium", "amet", "inspektsioon", "valitsus",
    "vabariik", "riigi", "linnavalitsus", "vallavalitsus", "politsei", "prokuratuur",
    "ypourgeio", "ypourgos", "dimos", "ellados", "dimosio", "aade", "archi", "epitropi", "organismos", "tameio",
    "dioikisi", "garda", "bord", "aire", "coimisiún", "oireachtas", "awtorità", "ministeru", "kummissarju",
    "dipartiment", "avukat", "gvern", "pulizija", "dpc", "ico",
})
_EU_PUBLIC_AUTH_ENDINGS = (
    "amt", "behörde", "behorde", "dienst", "ministerium", "ministry", "secretaris", "verket", "myndigheten",
    "styrelsen", "nævnet", "naevnet", "virasto", "kassan", "inspektionen", "inspektion", "direktion", "verwaltung",
    "präsidium", "prasidium", "gemeinde", "gemeente", "kommune", "anwaltschaft", "gericht", "gerichtshof",
    "polizei", "kasse", "versicherung", "beauftragte", "beauftragter", "direktorat", "direktoratet",
    "ministerie", "ministeriet", "ministeriö", "ministerio", "ministeerium", "ministerija", "ministrija",
    "minisztérium", "ministarstvo", "ministrstvo", "ministerstwo", "ministerstvo", "ministerul",
    "igazgatóság", "önkormányzat", "savivaldybė", "linnavalitsus", "vallavalitsus",
)
_EU_FICT_NON_NAME = frozenset({
    "rectification", "rectified", "text", "extract", "summary", "appeal", "order", "judgment", "opinion",
    "language", "provisional", "confidential", "redacted", "anonymous", "anonymised", "ecli", "eu", "note",
    "corrigendum", "addendum", "annex", "part", "section", "version", "corrected", "revised", "updated",
    "draft", "final", "preliminary", "ruling", "request", "reference", "case", "cases", "joined", "court",
    "general", "chamber", "grand", "commission", "council", "parliament", "directive", "regulation", "decision",
    "article", "treaty", "tfeu", "teu", "charter", "protocol", "agreement", "convention", "authentic",
})
_EU_PRIVATE_ORG_WORDS = frozenset({
    "bank", "banque", "banca", "banco", "banka", "sparkasse", "volksbank", "kreditbank", "raiffeisen",
    "group", "groupe", "gruppe", "gruppo", "grupo", "holdings", "holding", "airlines", "airways", "aviation",
    "insurance", "assurance", "verzekeringen", "logistics", "motors", "automotive", "energy", "telecom",
    "telecommunications", "media", "pharma", "pharmaceuticals", "capital", "finance", "financial", "partners",
    "associates", "industries", "services", "systems", "solutions", "trading", "shipping", "hotels", "trust",
    "foundation", "stichting", "fondation", "stiftung", "association", "federation", "syndicat", "verband",
    "verein", "hospital", "clinic", "university", "college", "school", "club", "verlag", "press", "retail",
    "foods", "transport", "properties", "construction", "engineering", "technologies", "technology", "software",
    "digital", "mutual", "cooperative", "credit", "investments", "investment", "management", "consulting",
    "communications", "networks", "broadcasting", "publishing", "entertainment", "chemicals", "materials",
    "metals", "mining", "maritime", "cargo", "express", "mobile", "cloud", "healthcare", "medical", "leasing",
    "distribution", "wholesale", "markets", "brands", "manufacturing", "ventures", "equity", "fund", "funds",
    "securities", "payments", "commerce", "trade", "bio", "tech", "lab", "labs", "diagnostics", "therapeutics",
    "werke", "bau", "handel", "genossenschaft", "company", "corporation", "enterprises", "enterprise",
})
_EU_CITED_CASE_RE = re.compile(
    r"(?:(?:judgments?|orders?)" + _SP + r"+of" + _SP + r"+(?:the" + _SP + r"+(?:Court|General" + _SP + r"+Court)" + _SP + r"+of" + _SP + r"+)?|and" + _SP + r"+of" + _SP + r"+)"
    r"\d{1,2}" + _SP + r"+(?:January|February|March|April|May|June|July|August|September|October|November|December)" + _SP + r"+\d{4}"
    r"," + _SP + r"+(?P<case>[^()\n;]{2,110}?)" + _SP + r"*\(" + _SP + r"*(?:Joined" + _SP + r"+Cases" + _SP + r"+|Cases?" + _SP + r"+)?[CTF]" + _EU_H + r"\d+/\d+"
)
_EU_ADDRESSED_TO_RE = re.compile(
    r"(?:Decision|Act|Letter|Notice)" + _SP + r"+is" + _SP + r"+addressed" + _SP + r"+to" + _SP + r"+"
    r"(?P<target>[" + _UC + r"][^\n.;()]{2,95}?)(?=,|\.(?:[\s\u00a0]|$)|\n)"
)
_EU_STOP_NON_NAME = frozenset({"the", "and", "or", "for", "of", "by", "in", "on", "at", "with", "from", "to",
                               "supported", "intervening", "represented", "assisted", "initially", "subsequently",
                               "respectively", "then", "also", "acting", "as", "agent", "agents", "lawyer", "lawyers"})


_EU_PUBLIC_HEAD_WORDS = frozenset({
    "ministry", "minister", "department", "secretary", "commission", "council", "parliament", "government",
    "republic", "kingdom", "municipality", "prefect", "mayor", "governor", "prosecutor", "attorney", "ombudsman",
    "regulator", "commissioners", "revenue", "treasury", "customs", "police", "court", "tribunal", "authority",
    "agency", "office", "ecb", "euipo", "ohim", "eba", "esma", "efsa", "ema", "echa", "acer", "eiopa", "srb",
    "frontex", "europol", "eppo", "olaf", "eurojust",
})


def _eu_not_public_org(name: str) -> bool:
    words = re.findall(_WORD, name)
    if not words:
        return False
    b = _bundle()
    has_legal_form = any(lc.legal_form(w, b) for w in words) or _EU_FORM_GATE_RE.search(name) is not None
    lows = [_low(w.rstrip(".")) for w in words]
    if _public_name(words) or any(_foreign_public_word(w) for w in words):
        return False
    if not has_legal_form:
        if any(l in _EU_PUBLIC_AUTH_WORDS or (len(l) > 6 and l.endswith(_EU_PUBLIC_AUTH_ENDINGS)) for l in lows):
            return False
        if lows[0] in _EU_PUBLIC_HEAD_WORDS:
            return False
    if lows[0] in _EU_PUBLIC_INST_WORDS and any(l in _EU_PUBLIC_INST_WORDS for l in lows[1:]):
        return False
    if all(l in _EU_PUBLIC_INST_WORDS or l in b.places or l in b.stopwords for l in lows):
        return False
    return True


def _eu_judgment_parties_and_headers(text: str, out: list, prot=None) -> None:
    """0.4.6 (Track 5): EU court party headers (established in / residing in), declared org acronyms,
    CJEU counsel/agent lists, colon-introduced court roles, and Official Journal signatures."""
    b = _bundle()
    acros: set[str] = set()
    # A & B. Party headers before ", established in <City>" / ", residing in <City>"
    if "established" in text or "registered office" in text or "having its seat" in text or "incorporated in" in text:
        for m in _EU_SEAT_RE.finditer(text):
            end = m.start()
            acr_m = _EU_ACR_TRAIL_RE.search(text, max(0, end - 30), end)
            acr_span = None
            if acr_m is not None:
                acr = acr_m.group("acr")
                if not _known_acronym(acr) and acr not in _NOT_CAP_INITIALS and not _ROMAN_RE.fullmatch(acr):
                    acr_span = (acr_m.start("acr"), acr_m.end("acr"), acr)
                end = acr_m.start()
            while end > 0 and text[end - 1] in " \u00a0":
                end -= 1
            # Walk back to start of line or clause (EU party headers stand on their own line or after "between"/"and")
            ls = max(text.rfind("\n", max(0, end - 140), end) + 1,
                     text.rfind(";", max(0, end - 140), end) + 1)
            seg = text[ls:end].strip(" \u00a0,")
            if not seg:
                continue
            # Trim leading connectors ("and ", "supported by ", "between ")
            trim_m = re.match(r"^(?:(?:and|between|against|supported" + _SP + r"+by|by|the)" + _SP + r"+)+", seg, re.I)
            seg_start = text.find(seg, ls, end)
            if trim_m is not None:
                seg_start += trim_m.end()
                seg = seg[trim_m.end():]
            if not seg or not seg[0].isupper() or len(seg) < 3 or len(seg) > 120:
                continue
            if prot is not None and prot(seg_start, seg_start + len(seg)):
                continue
            if _eu_not_public_org(seg):
                out.append((seg_start, seg_start + len(seg), "ORG", "eu_party_seat"))
                if acr_span is not None:
                    out.append((acr_span[0], acr_span[1], "ORG", "eu_party_acr"))
                    acros.add(acr_span[2])
    if "residing in" in text or "domiciled in" in text:
        for m in _EU_RESIDE_RE.finditer(text):
            end = m.start()
            while end > 0 and text[end - 1] in " \u00a0":
                end -= 1
            # Also handle CJEU anonymised party pseudonyms ("AB, residing in ...", "Mr T.O., residing in ...")
            pm = re.search(r"(?<![\w.\-])(?P<p>(?:[A-Z]\.){1,3}|[A-Z]{1,3})$", text[max(0, end - 12):end])
            if pm is not None:
                ps, pe = max(0, end - 12) + pm.start("p"), max(0, end - 12) + pm.end("p")
                pv = pm.group("p")
                if pv not in _NOT_CAP_INITIALS and pv not in _NOT_INITIALS and not _ROMAN_RE.fullmatch(pv):
                    if prot is None or not prot(ps, pe):
                        out.append((ps, pe.rstrip(".") if isinstance(pe, str) else (pe - 1 if text[pe - 1] == "." else pe),
                                    "PERSON", "eu_party_reside"))
                        continue
            start = _name_back(text, end, False, max_words=5)
            if start is not None and start < end:
                nw = re.findall(_WORD, text[start:end])
                if nw and _defined_name_ok(nw) and (prot is None or not prot(start, end)):
                    out.append((start, end, "PERSON", "eu_party_reside"))
    # B2. CJEU fictitious case-title names ("Case C-9997/30 [Ostrelin]" / "Case C‑9997/30 [Ostrelin]")
    # and CJEU own-header parties & court pseudonyms ("in the proceedings\n<Party1>\nv\n<Party2>",
    # "between\n<Party1>,\napplicant,\nand\n<Party2>")
    _h = r"[\-\u2010\u2011\u2012\u2013\u2014]"
    is_eu_court = any(p in text for p in (
        "JUDGMENT OF THE COURT", "ORDER OF THE COURT", "OPINION OF ADVOCATE GENERAL",
        "JUDGMENT OF THE GENERAL COURT", "ORDER OF THE GENERAL COURT",
        "in the proceedings", "preliminary ruling", "Case C", "Case T", "Case F", "Joined Cases",
    ))
    if is_eu_court:
        # 1. Bracketed CJEU fictitious case name right after the case number ("Case C‑9997/30 [Ostrelin]")
        if "[" in text:
            fict_names: set[str] = set()
            for fm in re.finditer(
                    r"(?:Cases?|Joined" + _SP + r"+Cases)" + _SP + r"+[CTF]" + _h + r"\d+/\d+(?:" + _SP + r"+P)?"
                    r"(?:(?:," + _SP + r"+|" + _SP + r"+(?:to|and)" + _SP + r"+)[CTF]" + _h + r"\d+/\d+)*"
                    r"[\s\u00a0\-\u2010-\u2014]{1,12}\[" + _SP
                    + r"*(?P<name>[" + _UC + r"][" + _LC + r"'’\-]{2,28}(?:" + _SP + r"(?:(?:van|von|de|der|den|du|da|di|le|la)" + _SP + r")?[" + _UC + r"][" + _LC + r"'’\-]{2,28}){0,2})"
                    + _SP + r"*\]",
                    text,
            ):
                nm = fm.group("name").strip()
                nws = re.findall(_WORD, nm)
                if nws and not any(_low(w) in _EU_FICT_NON_NAME or _low(w) in b.places
                                   or _low(w) in _EU_PUBLIC_INST_WORDS or _low(w) in b.legal_terms
                                   or _low(w) in b.roles for w in nws):
                    fict_names.add(nm)
            if fict_names:
                alt = re.compile(r"(?<![\w\-])(?:" + "|".join(sorted(map(re.escape, fict_names), key=len, reverse=True))
                                 + r")(?![\w\-])")
                for m in alt.finditer(text):
                    if prot is None or not prot(m.start(), m.end()):
                        out.append((m.start(), m.end(), "PERSON", "eu_fictitious_name"))
        # 2. Court pseudonyms & parties in the judgment's own header (first 4500 chars)
        head = text[:4500]
        pseudos: set[str] = set()
        header_orgs: set[str] = set()
        _pseudo_pat = (
            r"(?:[" + _UC + r"]\.(?:[ \u00a0\-\u2010\u2011]?[" + _UC + r"]\.){0,2}"
            r"|[" + _UC + r"](?:[\-\u2010\u2011][" + _UC + r"]){1,2}"
            r"|[" + _UC + r"][ \u00a0][" + _UC + r"](?:[ \u00a0][" + _UC + r"])?"
            r"|[" + _UC + r"]{1,4}\d?)"
        )
        _pseudo_full_re = re.compile(r"^" + _pseudo_pat + r"$")
        _eu_not_pseudo = frozenset({
            "I", "EU", "EC", "EEC", "ECSC", "EEA", "EFTA", "UK", "US", "USA", "UN", "OJ", "ECR", "ECB", "EIB", "EBA",
            "ESMA", "EFSA", "EMA", "EUIPO", "OHIM", "ECHR", "ECJ", "CJEU", "GC", "GDPR", "TFEU", "TEU", "NATO",
            "OSCE", "ICJ", "ICC", "NGO", "VAT", "EUR", "USD", "GBP", "CHF", "PLN", "SEK", "DKK", "CZK", "HUF",
            "RON", "BGN", "HRK", "THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "ARE", "WAS", "HAS", "HIS", "HER",
            "ITS", "OUR", "WHO", "AN", "AT", "BE", "BY", "DO", "GO", "HE", "IF", "IN", "IS", "ME", "MY", "NO", "OF",
            "ON", "OR", "SO", "TO", "UP", "WE", "YES", "LLC", "LLP", "PLC", "LTD", "INC", "GMBH", "SARL", "SAS",
            "SPA", "SRL", "UAB", "SIA", "EOOD", "OOD", "KFT", "ZRT", "MRS", "MR", "MS", "DR", "VS", "PP", "NR",
            "U S", "E U", "U K", "U N", "O J",
        })

        def _add_pseudo_token(tok: str, *, allow_roman: bool = False) -> None:
            pv = tok.strip(" \u00a0,;")
            if not pv or not _pseudo_full_re.fullmatch(pv):
                return
            pv_clean = pv.rstrip(".")
            pv_compact = re.sub(r"[ \u00a0.]", "", pv)
            if pv_clean in _eu_not_pseudo or pv_compact in _eu_not_pseudo or pv in _NOT_INITIALS:
                return
            # Single letters ("X", "C", "D", "L", "M", "V") and 2-letter combos ("CD", "MD", "ML", "XX") are very
            # common CJEU court pseudonyms even though they match _ROMAN_RE; allow them when declared in a header.
            if not allow_roman and len(pv_clean) >= 2 and _ROMAN_RE.fullmatch(pv_clean) \
                    and pv_clean in ("II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX"):
                return
            pseudos.add(pv)

        def _is_private_header_org(seg_clean: str, pwords: list[str]) -> bool:
            has_lf = any(lc.legal_form(w, b) for w in pwords) or _EU_FORM_GATE_RE.search(seg_clean) is not None
            if has_lf:
                return True
            if any(_low(w) in _EU_PRIVATE_ORG_WORDS or _low(w) in b.org_suffixes for w in pwords):
                return True
            # Short 1-2 word distinctive brand name with no generic English/institutional words
            if 1 <= len(pwords) <= 2 and not any(
                    _english_word(w) or _low(w) in b.places or _low(w) in _EU_PUBLIC_INST_WORDS
                    or _low(w) in b.roles or _low(w) in b.legal_terms for w in pwords):
                return True
            return False

        def _handle_header_party_line(line_txt: str, line_start: int) -> None:
            seg = line_txt.strip(" \u00a0,;")
            if not seg or len(seg) > 120:
                return
            # Strip trailing footnote marker "(1)" / "(i)" / "(*)" or leading role prefix
            seg_clean = re.sub(r"[ \u00a0]*\([i*1-9]\)[ \u00a0]*$", "", seg).strip(" \u00a0,;")
            seg_clean = re.sub(r"^(?:and|other\s+part(?:y|ies)(?:\s+to\s+the\s+proceedings)?|intervening\s+part(?:y|ies)|joined\s+part(?:y|ies)|in\s+the\s+presence\s+of)\s*:?\s*", "", seg_clean, flags=re.I).strip(" \u00a0,;")
            if not seg_clean:
                return
            # Strip trailing ", and" / " and" before splitting
            seg_no_trail_and = re.sub(r"(?:,?[ \u00a0]+and)$", "", seg_clean).strip(" \u00a0,;")
            # Check if the line is one or more court pseudonyms ("X", "PQ", "A. B.", "A, B and C", "A.B. and C.D.")
            parts = [p.strip() for p in re.split(r",[ \u00a0]+(?:and[ \u00a0]+)?|[ \u00a0]+and[ \u00a0]+", seg_no_trail_and) if p.strip()]
            if parts and all(_pseudo_full_re.fullmatch(p) for p in parts):
                for p in parts:
                    _add_pseudo_token(p, allow_roman=True)
                return
            # Otherwise check if it is a natural person or a private ORG party
            if len(seg_clean) >= 4 and seg_clean[0].isupper() and _eu_not_public_org(seg_clean) and not _english_word(seg_clean):
                if re.search(r"\b[CTF]" + _h + r"\d+/\d+\b", seg_clean):
                    return
                pwords = re.findall(_WORD, seg_clean)
                if not pwords or all(_low(w) in b.places or _low(w) in b.stopwords or _low(w) in b.roles for w in pwords):
                    return
                if re.match(r"^(?:represented|acting|assisted|supported|between|and|in\s+the|request\s+for|appeal|action|judgment|order|the\s+court|composed|having|after|cases?|joined\s+cases|regulation|directive|decision|article|annex|ecli:)\b", seg_clean, re.I):
                    return
                if 2 <= len(pwords) <= 3 and _low(pwords[0]) in b.all_first_names \
                        and not any(_low(w) in b.org_suffixes or _low(w) in b.org_generic or lc.legal_form(w, b) for w in pwords):
                    ps = line_start + line_txt.find(seg_clean)
                    if prot is None or not prot(ps, ps + len(seg_clean)):
                        out.append((ps, ps + len(seg_clean), "PERSON", "eu_party_header"))
                    return
                if not _is_private_header_org(seg_clean, pwords):
                    return
                ps = line_start + line_txt.find(seg_clean)
                if prot is None or not prot(ps, ps + len(seg_clean)):
                    out.append((ps, ps + len(seg_clean), "ORG", "eu_party_header"))
                    if len(seg_clean) >= 5:
                        header_orgs.add(seg_clean)

        # Pattern 0 (Art. 267 TFEU preliminary rulings): "in the proceedings\n<Party1_lines>\nv\n<Party2_lines>"
        for pm in re.finditer(
                r"in" + _SP + r"+the" + _SP + r"+proceedings(?:" + _SP + r"+between)?[:,]?" + _SP + r"*\n{1,2}"
                r"(?P<p1>(?:(?!" + _SP + r"*v\.?" + _SP + r"*\n)[^\n]{1,120}\n{1,2}){1,6}?)"
                + _SP + r"*v\.?" + _SP + r"*\n{1,2}"
                r"(?P<p2>(?:(?!" + _SP + r"*(?:in" + _SP + r"+the" + _SP + r"+proceedings|\d+\.|THE" + _SP + r"+(?:GENERAL" + _SP + r"+)?COURT|composed" + _SP + r"+of|having" + _SP + r"+(?:regard|decided)|after" + _SP + r"+considering|gives" + _SP + r"+the" + _SP + r"+following|Cases?" + _SP + r"+[CTF]|Joined" + _SP + r"+Cases))[^\n]{1,120}(?:\n{1,2}|$)){1,5})",
                head,
        ):
            for grp in ("p1", "p2"):
                block = pm.group(grp)
                pos = pm.start(grp)
                for raw_ln in block.splitlines(keepends=True):
                    ln = raw_ln.rstrip("\r\n")
                    st = ln.strip()
                    if grp == "p2" and st and re.match(
                            r"^(?:\d+\.|THE\s+COURT|THE\s+GENERAL\s+COURT|composed\s+of|after\s+considering|having\s+regard|having\s+decided|gives\s+the\s+following)",
                            st, re.I):
                        break
                    if st:
                        _handle_header_party_line(ln, pos)
                    pos += len(raw_ln)
        # Pattern a: "Case C‑123/24, X v ..." or "Case C‑123/24\nAB\nv\n..." or "In Case C‑123/24, X and Y"
        for pm in re.finditer(
                r"(?<!judgment of )(?<!order of )Case" + _SP + r"+[CTF]" + _h + r"\d+/\d+(?:" + _SP + r"+P)?(?:," + _SP + r"+|[\s\u00a0]*\n[\s\u00a0]*)"
                r"(?P<p>" + _pseudo_pat + r")(?:(?:" + _SP + r"+and" + _SP + r"+(?P<p2>" + _pseudo_pat + r"))?)"
                r"(?=" + _SP + r"*[\n,]|" + _SP + r"+v\.?(?:[\s\u00a0]))",
                head,
        ):
            has_v_after = re.match(r"[\s\u00a0]+v\.?[\s\u00a0]", head[pm.end():pm.end() + 10]) is not None
            for grp in ("p", "p2"):
                pv = pm.group(grp)
                if not pv:
                    continue
                pv_clean = pv.rstrip(".")
                if pv_clean in _eu_not_pseudo or pv in _NOT_INITIALS:
                    continue
                if len(pv_clean) == 1 and "." not in pv and not has_v_after:
                    continue
                _add_pseudo_token(pv, allow_roman=has_v_after)
        # Pattern b: "between\n<Pseudo>,\n..." or "\n<Pseudo>,\napplicant/appellant/defendant/intervener"
        for pm in re.finditer(
                r"(?:(?:^|\n)" + _SP + r"*(?:between|and)" + _SP + r"*[\n ]+|(?:^|\n)" + _SP + r"*)"
                r"(?P<p>" + _pseudo_pat + r")" + _SP + r"*," + _SP + r"*(?:\n" + _SP + r"*)?"
                r"(?:residing|domiciled|represented|applicant|appellant|defendant|respondent|intervener|other" + _SP + r"+party)\b",
                head,
        ):
            _add_pseudo_token(pm.group("p"), allow_roman=True)
        # Pattern c: "<Pseudo> (the applicant / the appellant)" anywhere in an EU judgment
        for pm in re.finditer(
                r"(?<![\w.\-])(?P<p>" + _pseudo_pat + r")" + _SP + r"*\(" + _SP + r"*(?:hereinafter" + _SP + r"+)?"
                r"[‘'“\"]?(?:the" + _SP + r"+)?(?:applicant|appellant|defendant|respondent|claimant|plaintiff|interested" + _SP + r"+party)[’'”\"]?" + _SP + r"*\)",
                text,
        ):
            _add_pseudo_token(pm.group("p"), allow_roman=True)
        # Pattern d: "Mr T.O." / "Ms A. B." / "Mrs PQ" / "Mr X" anywhere in an EU court text
        for pm in re.finditer(
                r"(?<![\w])(?:Mr|Ms|Mrs|Miss)\.?" + _SP + r"+(?P<p>" + _pseudo_pat + r")(?![\w]|" + _SP + r"+[" + _UC + r"][" + _LC + r"])",
                text,
        ):
            _add_pseudo_token(pm.group("p"), allow_roman=True)
        # Pattern e (MAPA Decision 5): Cited CJEU / General Court case-law party names
        # ("judgment of 4 May 2027, Tervold and Quorvex Transport v Commission (C‑9998/25, EU:C:2027:999)")
        if "judgment" in text or "order of" in text or "Order of" in text:
            for cm in _EU_CITED_CASE_RE.finditer(text):
                cbase = cm.start("case")
                ctext = cm.group("case")
                # Split applicant vs respondent (" v " / " v. "), keeping exact offsets
                for side_m in re.finditer(r"[^\n]+?(?=" + _SP + r"+v\.?" + _SP + r"+|$)", ctext):
                    raw_side = side_m.group(0)
                    # Strip leading "v " / "v. " on the right side of the split
                    v_lead = re.match(r"^(?:v\.?" + _SP + r"+)?", raw_side)
                    sub_off = side_m.start() + (v_lead.end() if v_lead else 0)
                    sub = raw_side[v_lead.end():] if v_lead else raw_side
                    # Strip trailing "and Others" / "and Another"
                    sub = re.sub(r"(?:" + _SP + r"+and" + _SP + r"+(?:Others|Another))$", "", sub).strip(" \u00a0,;")
                    if not sub:
                        continue
                    # Split coordinated parties on " and " unless part of an org legal form ("GmbH & Co")
                    cur = 0
                    for part in re.split(r"(" + _SP + r"+and" + _SP + r"+)", sub):
                        if not part or re.fullmatch(_SP + r"+and" + _SP + r"+", part):
                            cur += len(part)
                            continue
                        p = part.strip(" \u00a0,;‘’'\"“”")
                        if not p or len(p) > 80:
                            cur += len(part)
                            continue
                        ps = cbase + sub_off + cur + part.find(p)
                        pe = ps + len(p)
                        cur += len(part)
                        if prot is not None and prot(ps, pe):
                            continue
                        # Strip leading "the "
                        if p.lower().startswith("the "):
                            ps += 4
                            p = p[4:]
                        if not p:
                            continue
                        if _pseudo_full_re.fullmatch(p):
                            pv_clean = p.rstrip(".")
                            pv_compact = re.sub(r"[ \u00a0.]", "", p)
                            if pv_clean not in _eu_not_pseudo and pv_compact not in _eu_not_pseudo and p not in _NOT_INITIALS:
                                out.append((ps, pe - 1 if text[pe - 1] == "." else pe, "PERSON", "eu_cited_case_pseudo"))
                            continue
                        if not p[0].isupper() or len(p) < 3:
                            continue
                        pwords = re.findall(_WORD, p)
                        if not pwords or not _eu_not_public_org(p):
                            continue
                        if all(_low(w) in b.places or _low(w) in b.stopwords or _low(w) in b.legal_terms or _low(w) in b.roles for w in pwords):
                            continue
                        has_lf = any(lc.legal_form(w, b) for w in pwords) or _EU_FORM_GATE_RE.search(p) is not None
                        is_org_kw = any(_low(w) in _EU_PRIVATE_ORG_WORDS or _low(w) in b.org_suffixes or _low(w) in b.org_generic for w in pwords)
                        if not has_lf and not is_org_kw and all(_english_word(w) and _low(w) not in b.all_first_names for w in pwords):
                            continue
                        kind = "ORG" if (has_lf or is_org_kw or (len(pwords) == 1 and p.isupper() and len(p) >= 2)) else "PERSON"
                        out.append((ps, pe, kind, "eu_cited_case"))
        # Propagate verified EU court pseudonyms safely in person contexts
        _eu_pseudo_pre = frozenset({"to", "of", "by", "for", "against", "with", "between", "from", "concerning",
                                    "regarding", "involving", "that", "whether", "where", "if", "when", "mr", "ms",
                                    "mrs", "applicant", "appellant", "defendant", "intervener", "and", "or"})
        _eu_pseudo_post = _ACT_VERBS | frozenset({"applied", "brought", "submitted", "argued", "contended", "claimed",
                                                  "requested", "lodged", "filed", "appealed", "stated", "maintained",
                                                  "challenged", "sought", "obtained", "worked", "lived", "resided",
                                                  "received", "paid", "entered", "signed", "informed", "asked", "v", "and"})
        _eu_roman_struct_before = frozenset({
            "case", "article", "annex", "part", "point", "paragraph", "section", "title", "chapter", "oj",
            "regulation", "directive", "decision", "no", "protocol", "category", "class", "grade", "schedule",
            "list", "group", "table", "phase", "stage", "tier", "type", "level", "chamber", "division", "column",
            "model", "series", "version", "option", "form", "subsection", "subparagraph", "indent", "item",
        })
        for pv in sorted(pseudos, key=len, reverse=True):
            is_single = len(pv.rstrip(".")) == 1 and "." not in pv
            is_corp_ambig = pv in ("AB", "AG", "SA", "SE", "SL", "NV", "BV", "AS", "OY")
            rx_p = re.compile(r"(?<![\w.\-/])" + re.escape(pv) + r"(?![\w]|[\-\u2010-\u2014]\d)")
            for pm in rx_p.finditer(text):
                ps, pe = pm.start(), pm.end()
                if prot is not None and prot(ps, pe):
                    continue
                wb, _wk = _word_before(text, ps)
                gap_before = text[_wk:ps] if _wk < ps else ""
                no_punct_before = not any(ch in gap_before for ch in ",;:\n")
                if no_punct_before and (wb in _LETTER_LABELS or wb in _eu_roman_struct_before):
                    continue
                if is_corp_ambig and _wk < ps and text[_wk:_wk + 1].isupper() and wb not in _eu_pseudo_pre \
                        and not _line_start(text, ps):
                    continue  # "<CompanyName> AB": Swedish/EU legal form suffix, not the pseudonym party
                # For bare single-letter pseudonyms ("X", "B", "A"), require a clear person cue or party header line
                if is_single:
                    wa = _word_after(text, pe).lower()
                    has_poss = _POSS_AFTER_RE.match(text, pe) is not None
                    has_v = re.match(r"[\s\u00a0]+v\.?[\s\u00a0]", text[pe:pe + 12]) is not None
                    is_header_alone = _line_start(text, ps) and re.match(r"[ \u00a0]*,?[ \u00a0]*(?:\r?\n|$)", text[pe:pe + 6]) is not None
                    if not (has_poss or has_v or is_header_alone or wa in _eu_pseudo_post
                            or (wb in _eu_pseudo_pre and not (pv == "A" and wb in ("of", "to", "for", "with", "by", "in", "that")))):
                        continue
                out.append((ps, pe - 1 if text[pe - 1] == "." else pe, "PERSON", "eu_court_pseudonym"))
        # 3. Private ORG party line in CJEU "between ... and ..." header directly before ", represented by" or ",\n applicant/appellant/intervener"
        for pm in re.finditer(
                r"(?:^|\n)" + _SP + r"*(?P<party>[" + _UC + r"][^\n,;()]{2,95}?)"
                r"(?:" + _SP + r"*\(" + _SP + r"*(?P<acr>[A-Z]{2,8}(?:[\-/][A-Z0-9]{1,6})?)" + _SP + r"*\))?"
                r"(?=" + _SP + r"*," + _SP + r"*(?:\n" + _SP + r"*)?(?:represented" + _SP + r"+by|"
                r"(?:applicant|appellant|intervener|defendant|other" + _SP + r"+party" + _SP + r"+to" + _SP + r"+the" + _SP + r"+proceedings)(?:" + _SP + r"*,|" + _SP + r"*\n)))",
                head,
        ):
            party = pm.group("party").strip(" \u00a0")
            ps = pm.start("party") + (len(pm.group("party")) - len(pm.group("party").lstrip(" \u00a0")))
            pe = ps + len(party)
            if not party or len(party) < 4 or (prot is not None and prot(ps, pe)):
                continue
            if re.match(r"^(?:represented|acting|assisted|supported|between|and|the\s+european|judgment|order|in\s+case)\b", party, re.I):
                continue
            if _eu_not_public_org(party) and not _english_word(party):
                pwords = re.findall(_WORD, party)
                if pwords and not all(_low(w) in b.places or _low(w) in b.stopwords or _low(w) in b.roles for w in pwords):
                    if not (2 <= len(pwords) <= 3 and _low(pwords[0]) in b.all_first_names
                            and not any(_low(w) in b.org_suffixes or _low(w) in b.org_generic or lc.legal_form(w, b) for w in pwords)):
                        out.append((ps, pe, "ORG", "eu_party_header"))
                        header_orgs.add(party)
                        acr = pm.group("acr")
                        if acr and not _known_acronym(acr) and acr not in _NOT_CAP_INITIALS and not _ROMAN_RE.fullmatch(acr):
                            out.append((pm.start("acr"), pm.end("acr"), "ORG", "eu_party_acr"))
                            acros.add(acr)
        if header_orgs:
            alt_org = re.compile(r"(?<![\w\-/])(?:" + "|".join(sorted(map(re.escape, header_orgs), key=len, reverse=True))
                                 + r")(?![\w\-/])")
            for m in alt_org.finditer(text):
                if prot is None or not prot(m.start(), m.end()):
                    out.append((m.start(), m.end(), "ORG", "eu_party_header"))
    # C. Foreign-language private organisation heads + optional parenthetical acronym ("Union des ... ( UURF )")
    if any(p in text for p in _EU_FOREIGN_ORG_PROBES):
        for m in _EU_FOREIGN_ORG_RE.finditer(text):
            s, e = m.start("org"), m.end("org")
            org = text[s:e].rstrip(" \u00a0")
            e = s + len(org)
            if prot is not None and prot(s, e):
                continue
            if not _eu_not_public_org(org):
                continue
            out.append((s, e, "ORG", "eu_foreign_org"))
            am = re.match(_SP + r"*\(" + _SP + r"*(?P<acr>[A-Z]{2,8}(?:[\-/][A-Z0-9]{1,6})?)" + _SP + r"*\)", text[e:e + 24])
            if am is not None:
                acr = am.group("acr")
                if not _known_acronym(acr) and acr not in _NOT_CAP_INITIALS and not _ROMAN_RE.fullmatch(acr):
                    out.append((e + am.start("acr"), e + am.end("acr"), "ORG", "eu_party_acr"))
                    acros.add(acr)
    if acros:
        alt = re.compile(r"(?<![\w\-/])(?:" + "|".join(sorted(map(re.escape, acros), key=len, reverse=True))
                         + r")(?![\w\-/])")
        for m in alt.finditer(text):
            if prot is not None and prot(m.start(), m.end()):
                continue
            out.append((m.start(), m.end(), "ORG", "eu_party_acr"))
    # C2. Commission Decision / EU Act "This Decision is addressed to <Company>"
    if "addressed to" in text:
        for m in _EU_ADDRESSED_TO_RE.finditer(text):
            target = m.group("target").strip(" \u00a0,;")
            if not target or len(target) < 4:
                continue
            ts = m.start("target") + (len(m.group("target")) - len(m.group("target").lstrip(" \u00a0")))
            te = ts + len(target)
            if prot is not None and prot(ts, te):
                continue
            if re.match(r"^(?:the\s+Member\s+States|all\s+Member\s+States|the\s+Kingdom|the\s+Republic|the\s+Grand\s+Duchy)\b", target, re.I):
                continue
            twords = re.findall(_WORD, target)
            if not twords or not _eu_not_public_org(target):
                continue
            if all(_low(w) in b.places or _low(w) in b.stopwords or _low(w) in b.legal_terms for w in twords):
                continue
            out.append((ts, te, "ORG", "eu_addressed_to"))
    # D. Colon-introduced EU court roles & Official Journal signatures
    if any(p in text for p in _EU_COLON_ROLE_PROBES):
        for m in _EU_COLON_ROLE_RE.finditer(text):
            s, e = m.start("name"), m.end("name")
            if prot is None or not prot(s, e):
                out.append((s, e, "PERSON", "eu_colon_role"))
        if "For the " in text:
            for m in _EU_OJ_SIG_RE.finditer(text):
                s, e = m.start("name"), m.end("name")
                if prot is None or not prot(s, e):
                    out.append((s, e, "PERSON", "eu_oj_signature"))
    # E. CJEU / General Court counsel & agent lists ("represented by X and Y , lawyers", ", by Z , acting as Agent")
    if "acting as Agent" in text or "represented by" in text or "assisted by" in text:
        existing_persons = {(s, e) for s, e, k, _r in out if k == "PERSON"}
        existing_orgs = [(s, e) for s, e, k, _r in out if k == "ORG"]
        for m in _EU_AGENT_LIST_RE.finditer(text):
            ls, le = m.start("list"), m.end("list")
            seg = text[ls:le]
            # Split only on "," / " and " / " & " between individual counsel entries
            for cm in _EU_ONE_COUNSEL_RE.finditer(seg):
                ns, ne = ls + cm.start("name"), ls + cm.end("name")
                if (ns, ne) in existing_persons or any(ns < oe and os < ne for os, oe in existing_orgs):
                    continue
                frag = text[ns:ne]
                if prot is not None and prot(ns, ne):
                    continue
                words = re.findall(_WORD, frag)
                if not words:
                    continue
                if any(_low(w) in _EU_STOP_NON_NAME or _low(w) in b.legal_terms or _low(w) in b.org_suffixes
                       or _low(w) in b.org_generic or lc.legal_form(w, b) for w in words):
                    continue
                if _public_name(words) or all(_low(w) in b.places for w in words):
                    continue
                existing_persons.add((ns, ne))
                out.append((ns, ne, "PERSON", "eu_counsel"))


def rule_spans(text: str, protected=None) -> list[tuple[int, int, str, str]]:
    """(start, end, kind, rule) of the rules above. Overlaps are left to the masker's resolver.

    ``protected`` (fix of the round 3 review, L11): the protected legal text of the masker (citations, courts,
    laws), as its span index or as (start, end) spans. A letter, a group of initials, a short name of a body or an
    alias of a company is never learned from a place on protected text, so it is not spread to the rest of the
    text from there ("<Surname> J." in a citation teaches no person "J")."""
    from . import detectors as det

    out: list[tuple[int, int, str, str]] = []
    known: set[str] = set()
    prot = _protected_test(protected)
    _title_initials(text, out, known, prot)
    if "." in text:
        _trailing_initial(text, out)
    _context_initials(text, out, known, prot)
    words = _lower_words(text)
    low_text = det.low_text(text)
    _appositions(text, out, words)
    _defined_parties(text, out)
    _composition(text, out)
    _judges_roles_families(text, out, words)
    _firms(text, out, words)
    _orgs(text, out, words, prot, low_text=low_text)
    _local_facility_spans(text, out, prot)
    _military_rank_names(text, out, prot)
    _eu_judgment_parties_and_headers(text, out, prot)
    if _has_eu_form_probe(text) and _EU_FORM_GATE_RE.search(text):
        _eu_companies(text, out, prot)

    return [x for x in out if x[1] > x[0]]


def person_spans(text: str) -> list[tuple[int, int, str]]:
    """The PERSON spans of :func:`rule_spans`: (start, end, rule)."""
    return [(s, e, r) for s, e, k, r in rule_spans(text) if k == "PERSON"]
