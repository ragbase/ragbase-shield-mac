"""English legal text that stays readable, round 2 of 0.4.5 (group "refs"). English texts only.

Called from ``locale.protected_intervals_en`` and ``locale.law_name_intervals_en``, which run only for a text read
as English, so a French output stays byte for byte the same. Every rule comes from a public format; examples are
invented.

1. US counties and parishes. The grammar of US state trial courts ("Circuit Court of the Ninth Judicial Circuit in
   and for <Name> County, Florida", "District Court of <Name> County, Texas", "Superior Court of California, County
   of <Name>"; state court system pages) and pleading captions ("<NAME> COUNTY, <STATE>", "COUNTY OF <NAME>").
   The county name is short: one word, or two or three words when it opens with a place particle (San, Santa, St.,
   Fort, East...; the US Census county list) or when a court cue stands before it ("in and for", "of", "in").
   A person name never becomes part of a county: the name stops at a courtesy title, at a strong given name of the
   lexicon and at a word that the text writes after a courtesy title. In capitals the name starts only at the line
   start, a caption column, a comma, or after OF, FOR or IN (or "of", "for", "in": "filed in KENT COUNTY"). The state after a comma is kept when it is a
   jurisdiction.
2. Rules of procedure and evidence by name and number, with a jurisdiction or Federal, Model, Uniform or Local
   before them ("Ohio Rule of Civil Procedure 41", "Federal Rules of Evidence 702", "California Rules of Court,
   rule 8.204"), the court rules ("Illinois Supreme Court Rule 191", "Local Rule 7.1"), and the abbreviations of The
   Bluebook rule 12.9.3 and table T1 ("Fed. R. Civ. P. 12(b)(6)", "Ga. R. App. P. 9", "N.Y. C.P.L.R. 5501",
   "Pa. R.C.P. 1028", "Ohio Civ.R. 12(B)", "Ill. S. Ct. R. 191(a)") and of the Civil Procedure Rules of England and
   Wales ("CPR r 31.16", "CPR Part 24", "CPR PD 57AD", "FPR r 9.15"). A rule number is public law, never a case
   number.
3. Round 3 (legal lane): treaties, conventions and their protocols by name or by number ("Protocol No. 11 to the
   Convention", "the Paris Protocol of 23 October 1954", "the German Unification Treaty"; Council of Europe and
   UN treaty titles). The words before the head word are places, adjectives of places or ordinary words.
4. Round 3 (legal lane): national courts named with a capital outside A to Z or an ordinal ("İstanbul State
   Security Court", "12th Assize Court of İstanbul", "Łódź Regional Court").
5. Round 3 (legal lane): EU acts by number, ECLI and CELEX numbers, also written with spaces around their brackets,
   colons and slashes ("Regulation ( EC ) No 261/2004", "ECLI:EU:C:2026:812").
"""
from __future__ import annotations

import re
from typing import Callable, Optional

__all__ = ["legal_ref_spans_en"]

_SP = r"[ \u00a0]"
# Fix of the round 3 review (L30): the capital letters of the Latin alphabets of Europe, as a character class. The
# range "Ā-Ž" also holds the small letters of that block.
_UC = "A-ZÀ-ÖØ-Þ" + "".join(chr(_c) for _c in range(0x100, 0x250) if chr(_c).isupper())
_NAME_TOK_RE = re.compile(r"(?:St|Ste|Mt|Ft)\.|[A-Z][\w'’\-]*")
_CAPS_TOK_RE = re.compile(r"(?:ST|STE|MT|FT)\.|[A-Z][A-Z'’\-]+")
# Place particles that open a county name of two or three words (US Census county list: "San Luis Obispo", "St.
# Louis", "East Baton Rouge", "Fort Bend", "Los Angeles", "Prince George's", "Palm Beach").
_PARTICLES = frozenset({"san", "santa", "santo", "los", "las", "el", "la", "le", "de", "del", "du", "des", "st.",
                        "ste.", "saint", "sainte", "mt.", "mount", "ft.", "fort", "port", "new", "north", "south",
                        "east", "west", "upper", "lower", "lake", "grand", "prince", "princess", "queen", "king",
                        "palm", "van", "big", "little", "red", "glen", "indian", "contra"})
_TITLES = frozenset({"mr", "mrs", "ms", "mx", "miss", "dr", "mr.", "mrs.", "ms.", "mx.", "dr.", "sir", "dame",
                     "plaintiff", "defendant", "petitioner", "respondent", "claimant", "applicant", "debtor"})
# Words before a mixed-case county name that are a court cue: the name may then hold two or three words.
_CUE_WORDS = frozenset({"in", "for", "of", "the", "and"})
# Capitals: the words or marks after which a caption county name may start.
_CAPS_CUES = frozenset({"OF", "FOR", "IN"})
# Words after "County" that make "<Name> County <Word>" an office of the county, not a company named after it.
_OFFICE_WORDS = frozenset({
    "sheriff", "sheriff's", "clerk", "clerk's", "assessor", "assessor's", "recorder", "recorder's", "treasurer",
    "auditor", "attorney", "attorney's", "prosecutor", "prosecutor's", "court", "courts", "courthouse", "superior",
    "circuit", "district", "board", "commission", "commissioners", "department", "health", "hospital", "jail",
    "detention", "correctional", "water", "fire", "ems", "public", "school", "schools", "library", "planning",
    "building", "tax", "appraisal", "elections", "government", "council", "probate", "family", "juvenile",
    "justice", "municipal", "police", "housing", "parks", "transit", "airport", "emergency", "registrar",
    "coroner", "medical", "official", "records", "jury", "grand", "line", "road", "roads", "engineer",
})
# Words that end a county name after "County of" ("County of Kent Superior Court" keeps "County of Kent").
_STOP_AFTER = _OFFICE_WORDS | frozenset({"plaintiff", "defendant", "petitioner", "respondent", "and", "on", "at"})
_TITLE_NAME_RE = re.compile(r"(?<![\w])(?:Mr|Mrs|Ms|Mx|Miss|Dr)\.?[ \u00a0]+([A-Z][\w'’\-]+)(?:[ \u00a0]+([A-Z][\w'’\-]+))?")


class _Ctx:
    """What the county rules read from the whole text, built once and only when a county word is there."""

    def __init__(self, text: str, jurisdictions: frozenset, given: frozenset, fold: Callable[[str], str]):
        self.text = text
        self.jurisdictions = jurisdictions
        self.given = given
        self.fold = fold
        self._persons: Optional[frozenset] = None

    @property
    def persons(self) -> frozenset:
        """Words the text writes right after a courtesy title ("Mr Okafor", "Ms Delia Tully"): person words."""
        if self._persons is None:
            words = set()
            for m in _TITLE_NAME_RE.finditer(self.text):
                words.update(w.lower() for w in m.groups() if w)
            self._persons = frozenset(words)
        return self._persons

    def person_sign(self, word: str, after_particle: bool) -> bool:
        low = word.lower()
        if low in _TITLES:
            return True
        if low in self.persons:
            return True
        return not after_particle and self.fold(word) in self.given


def _tokens_before(text: str, end: int, tok_re: "re.Pattern[str]", limit: int) -> list[tuple[int, int, str]]:
    """Up to ``limit + 1`` name tokens that end right before ``end``, each separated by one space (nearest first)."""
    out: list[tuple[int, int, str]] = []
    pos = end
    for _ in range(limit + 1):
        if pos < 2 or text[pos - 1] not in " \u00a0":
            break
        j = pos - 1
        k = j
        while k > 0 and (text[k - 1].isalnum() or text[k - 1] in "'’-."):
            k -= 1
        m = tok_re.fullmatch(text, k, j)
        if m is None:
            # "St." with a dot, or a token that ends with a full stop of a sentence: retry without the dot
            m = tok_re.fullmatch(text, k, j - 1) if text[j - 1] == "." else None
            if m is None or text[k:j - 1].lower() + "." not in _PARTICLES:
                break
        out.append((k, j, text[k:j]))
        pos = k
    return out


def _word_before(text: str, s: int) -> str:
    """The word or mark right before ``s`` ("" at the line start)."""
    i = s
    while i > 0 and text[i - 1] in " \u00a0\t":
        i -= 1
    if i == 0 or text[i - 1] in "\r\n":
        return ""
    if not text[i - 1].isalnum():
        return text[i - 1]
    k = i
    while k > 0 and text[k - 1].isalnum():
        k -= 1
    return text[k:i]


_STATE_RE = re.compile(r",?" + _SP + r"([A-Z][\w'’\-]*(?:" + _SP + r"[A-Z][\w'’\-]*){0,2})")


def _state_end(c: _Ctx, e: int, caps: bool) -> int:
    """The end of ", <State>" after a county at ``e`` when the state is a jurisdiction, else ``e``."""
    text = c.text
    m = _STATE_RE.match(text, e)
    if m is None:
        return e
    words = m.group(1).split()
    for n in range(len(words), 0, -1):
        cand = " ".join(words[:n])
        if cand.lower() in c.jurisdictions:
            if caps and not cand.isupper():
                continue
            return m.start(1) + len(cand)
    return e


def _mixed_county(c: _Ctx, s_kw: int, e_kw: int) -> Optional[tuple[int, int]]:
    text = c.text
    toks = _tokens_before(text, s_kw, _NAME_TOK_RE, 3)
    if not toks or toks[0][2].lower() in ("county", "parish"):
        return None
    run = toks[:3]
    full_run = len(toks) <= 3  # no fourth capital word before: the run starts after a cue, a mark or a line start
    words = [t[2] for t in reversed(run)]  # left to right
    take = 1
    if len(words) >= 2 and full_run:
        first = words[0].lower()
        cue = _word_before(text, run[-1][0])
        if first in _PARTICLES or (len(words) == 2 and (cue.lower() in _CUE_WORDS or cue in (",", "", "("))):
            take = len(words)
    if take == 1 and len(words) >= 2 and words[-2].lower() in _PARTICLES:
        take = 2  # "with St. Louis County": the particle and the word after it
    chosen = words[-take:]
    # a person sign on a word before the nearest one: the run is a person name and the county, keep the nearest
    if len(chosen) > 1 and any(c.person_sign(w, j > 0 and chosen[j - 1].lower() in _PARTICLES)
                               for j, w in enumerate(chosen[:-1])):
        chosen = chosen[-1:]
    if chosen[-1].lower() in _TITLES:
        return None
    if not chosen:
        return None
    start = run[len(chosen) - 1][0]
    e = e_kw
    st = _state_end(c, e, caps=False)
    if st == e:
        nxt = re.compile(_SP + r"([A-Z][\w'’\-]*)").match(text, e)
        if nxt is not None and nxt.group(1).lower() not in _OFFICE_WORDS:
            return None  # "Bayou Ridge County Mutual": a company named after a county, not the county
    return start, st


def _caps_county(c: _Ctx, s_kw: int, e_kw: int) -> Optional[tuple[int, int]]:
    text = c.text
    toks = _tokens_before(text, s_kw, _CAPS_TOK_RE, 3)
    if not toks:
        return None
    best = None
    for n in range(1, min(3, len(toks)) + 1):
        run = toks[:n]
        words = [t[2] for t in reversed(run)]
        # caption capitals: a title, a role word or a person of the text stops the name; three words only after a
        # place particle ("SAN LUIS OBISPO"). The cue rule below keeps a person name out ("PLAINTIFF JANE ROE
        # KENT COUNTY" has no cue before the county name).
        bad = any(c.person_sign(w, True) for w in words[:-1])
        if bad or words[-1].lower() in _TITLES or (n == 3 and words[0].lower() not in _PARTICLES):
            break
        s = run[-1][0]
        cue = _word_before(text, s)
        column = s >= 2 and text[s - 2:s] in ("  ", "\t ", " \t") or s >= 1 and text[s - 1] == "\t"
        if cue == "" or cue in _CAPS_CUES or cue in ("of", "for", "in") or cue in (",", "§", ")", "(", ":") or column:
            best = s
    if best is None:
        return None
    return best, _state_end(c, e_kw, caps=True)


_COUNTY_KW_RE = re.compile(r"(?<![\w])(?:County|Parish|COUNTY|PARISH)(?![\w])")
_COUNTY_OF_RE = re.compile(r"(?<![\w])(?:(?P<m>County|Parish)|(?P<c>COUNTY|PARISH))" + _SP + r"(?:of|OF)" + _SP
                           + r"(?:(?:the|THE)" + _SP + r")?")


def _county_of(c: _Ctx, m: "re.Match[str]") -> Optional[tuple[int, int]]:
    """ "County of Santa Clara", "Parish of St. Tammany", "COUNTY OF SAN MATEO": one to three name words."""
    text = c.text
    caps = m.group("c") is not None
    tok_re = _CAPS_TOK_RE if caps else _NAME_TOK_RE
    pos = m.end()
    words: list[str] = []
    end = None
    for _ in range(3):
        t = tok_re.match(text, pos)
        if t is None:
            break
        w = t.group()
        low = w.lower()
        if low in _STOP_AFTER or (w.endswith(".") and low not in _PARTICLES):
            break
        if not words and low in _TITLES:
            return None
        if words:
            # a second or third word only after a place particle ("County of Santa Clara", "Parish of St. Tammany")
            if words[0].lower() not in _PARTICLES or c.person_sign(w, words[-1].lower() in _PARTICLES):
                break
        words.append(w)
        end = t.end()
        if text[end:end + 1] in ("\u0020", "\u00a0"):
            pos = end + 1
            continue
        break
    if end is None or words[-1].lower() in _PARTICLES:
        return None  # no name, or a particle alone
    return m.start(), _state_end(c, end, caps)


# ---------------------------------------------------------------------------
# 2. Rules of procedure and evidence
# ---------------------------------------------------------------------------

_RULE_NAME_RE = re.compile(
    r"(?<![\w])Rules?" + _SP + r"of" + _SP
    + r"(?:Civil|Criminal|Appellate|Bankruptcy|Family|Juvenile|Probate|Small[ \u00a0]Claims|Judicial|Professional|"
    r"Evidence|Court|Practice)"
    r"(?:" + _SP + r"(?:Procedure|Administration|Conduct|Responsibility))?"
    r"(?:,?" + _SP + r"(?:rule|Rule|r\.|§)?" + _SP + r"?\d{1,4}(?:\.\d{1,4}){0,2}(?:\([A-Za-z0-9]{1,4}\)){0,4})?"
)
_COURT_RULE_RE = re.compile(
    r"(?<![\w])(?:(?:Supreme|Superior)" + _SP + r"Court|Local(?:" + _SP + r"(?:Civil|Criminal|Bankruptcy))?)"
    + _SP + r"Rules?" + _SP + r"\d{1,4}(?:\.\d{1,4}){0,2}(?:\([A-Za-z0-9]{1,4}\)){0,4}"
)
_PREFIX_WORDS = frozenset({"federal", "model", "uniform", "local", "aba"})
_NUM = r"(?:" + _SP + r"?(?:§" + _SP + r"?)?\d{1,4}(?:\.\d{1,4}){0,2}(?:\([A-Za-z0-9]{1,4}\)){0,4})?"
# The Bluebook table T1 abbreviation of a state before a rule ("Fla.", "N.Y.", "Ohio", "Pa.").
_ST_ABBR = r"(?:(?:[A-Z][a-z]{1,4}\.|[A-Z]\.[A-Z]\.|Ohio|Iowa|Utah|Idaho|Maine|Guam)" + _SP + r"?)"
_RULE_ABBR_RE = re.compile(
    r"(?<![\w])(?:"
    r"(?:[A-Z][a-z]{1,5}\.(?:" + _SP + r"?[A-Z][a-z]{0,5}\.)?" + _SP + r"?)?R\." + _SP + r"?"
    r"(?:Civ\.|Crim\.|App\.|Evid\.|Bankr\.|Jud\.[ \u00a0]Admin\.|Prof\.[ \u00a0]Conduct)(?:" + _SP + r"?P\.)?" + _NUM
    + r"|" + _ST_ABBR + r"?C\.P\.L\.R\.(?:" + _SP + r"?§)?" + _NUM
    + r"|" + _ST_ABBR + r"R\.C\.P\.(?:" + _SP + r"No\.)?" + _NUM
    + r"|" + _ST_ABBR + r"Civ\.?" + _SP + r"?R\." + _NUM
    + r"|" + _ST_ABBR + r"?S\." + _SP + r"?Ct\." + _SP + r"?R\." + _NUM
    + r"|(?<![A-Za-z])CPLR" + _SP + r"(?:§" + _SP + r"?)?\d{1,4}(?:\([A-Za-z0-9]{1,4}\)){0,4}"
    # Civil Procedure Rules 1998, Criminal Procedure Rules, Family Procedure Rules 2010 (England and Wales)
    + r"|(?<![A-Za-z])(?:CPR|CrimPR|FPR)" + _SP + r"(?:(?:r\.?|rr\.?|rule|Part|PD)" + _SP + r"?\d{1,3}[A-Z]{0,2}"
    r"(?:\.\d{1,3}[A-Z]?){0,2}|\d{1,3}\.\d{1,3}[A-Z]?(?:\.\d{1,3})?)(?:\(\d{1,2}\)(?:\([a-z]\))?)?"
    r")"
)
_PREFIX_TOK_RE = re.compile(r"[A-Z][\w'’.\-]*")


def _rule_prefix(text: str, s: int, jurisdictions: frozenset) -> int:
    """Start of the accepted prefix before "Rule(s) of" or "Supreme Court Rule": a jurisdiction ("Texas", "New
    York"), Federal, Model, Uniform, Local or "ABA Model". A person name before the rule is never part of it."""
    toks = []
    pos = s
    for _ in range(3):
        if pos < 2 or text[pos - 1] not in " \u00a0":
            break
        k = pos - 1
        while k > 0 and (text[k - 1].isalnum() or text[k - 1] in "'’.-"):
            k -= 1
        if not _PREFIX_TOK_RE.fullmatch(text, k, pos - 1):
            break
        toks.append((k, text[k:pos - 1]))
        pos = k
    best = s
    for n in range(1, len(toks) + 1):
        words = [w for _, w in reversed(toks[:n])]
        phrase = " ".join(words).lower()
        if phrase in jurisdictions or phrase in _PREFIX_WORDS or phrase == "aba model":
            best = toks[n - 1][0]
    return best


# Round 3 (legal lane): 3. Treaties, conventions and their protocols by name or number ("Protocol No. 11 to the
# Convention", "Article 5 § 2 of Protocol No. 11", "the Paris Protocol of 23 October 1954", "the German Unification
# Treaty", "the European Social Charter", "the Vienna Convention on the Law of Treaties"; the titles of the Council
# of Europe Treaty Series and of the UN Treaty Series). The words before the head word are places, adjectives of
# places or ordinary words, never a person: "<Name> Protocol" of a person stays a name.
_PROTOCOL_NO_RE = re.compile(
    r"(?<![\w])Protocols?[ \u00a0]+(?i:nos?)\.?[ \u00a0]*\d{1,2}(?:[ \u00a0]*(?:,|and|&)[ \u00a0]*(?:(?i:nos?)\.?[ \u00a0]*)?\d{1,2})*"
    r"(?:[ \u00a0]+to[ \u00a0]+the[ \u00a0]+(?:European[ \u00a0]+)?Convention(?:[ \u00a0]+on[ \u00a0]+Human[ \u00a0]+Rights)?)?"
)
_TREATY_RE = re.compile(
    r"(?<![\w\-])(?P<words>(?:[A-Z][\w'’\-]*[ \u00a0]+){1,4})(?P<head>Protocols?|Conventions?|Treaty|Treaties|Charter|"
    r"Covenant|Declaration|Pact)(?![\w])"
)
# The title after the head word: "on the Law of Treaties", "of Human Rights", "for the Protection of ...".
_TREATY_TAIL_RE = re.compile(r"[ \u00a0]+(?:on|of|for|relating[ \u00a0]+to)[ \u00a0]+(?:the[ \u00a0]+)?")
_TREATY_TAIL_WORD_RE = re.compile(r"(?:(?:of|and|on|for|the|in)[ \u00a0]+)*([A-Z][\w'’\-]*)")
# Fix of the round 3 review (L01). A word before the head word, or in the title after it, is read in three classes:
# - a person word: a word that the text writes after a courtesy title, a first name, a surname of the lexicon or a
#   surname-like common word that names no place. Never part of a treaty ("the Potter Declaration", "Sworn
#   Declaration of Mark Hale");
# - a place word that is also a name ("Paris", "Washington", "Jackson"): part of a treaty only with a sure place
#   word next to it, with the head word Convention or Treaty, or with the date or the title of the treaty after the
#   head word ("the Paris Protocol of 23 October 1954"). "The Second Jackson Declaration" is the statement of a
#   witness;
# - a sure word: a place or an adjective of place that is no name, or an ordinary English word.
# The adjectives are a closed list (states, peoples and regions, and the towns that name treaties). A pattern of
# endings ("-an", "-ish", "-i") also matches surnames, so there is none.
_TREATY_ADJECTIVES = frozenset("""
    afghan african albanian algerian american andean andorran angolan antarctic arab arabian arctic argentine
    argentinian armenian asian atlantic australian austrian azerbaijani bahraini balkan baltic bangladeshi
    belarusian belgian benelux bolivian bosnian brazilian british bulgarian burmese cambodian cameroonian canadian
    caribbean chilean chinese colombian commonwealth congolese croatian cuban cypriot czech czechoslovak danish
    dutch eastern ecuadorian egyptian english eritrean estonian ethiopian eurasian european finnish french georgian
    german ghanaian greek guatemalan hellenic helvetic hungarian iberian icelandic indian indonesian iranian iraqi
    irish islamic israeli italian ivorian jamaican japanese jordanian kazakh kenyan korean kuwaiti kyrgyz latvian
    lebanese libyan lithuanian luxembourg macedonian malaysian maltese mediterranean mexican moldovan mongolian
    montenegrin moroccan nepalese nigerian nordic northern norwegian omani ottoman pacific pakistani palestinian
    panamanian paraguayan peruvian philippine polish portuguese qatari romanian russian rwandan saudi scandinavian
    scottish senegalese serbian singaporean slovak slovenian somali southern soviet spanish sudanese swedish swiss
    syrian tajik tanzanian thai tunisian turkish turkmen ugandan ukrainian uruguayan uzbek venezuelan vietnamese
    welsh western yemeni yugoslav zambian zimbabwean
    aarhus basel berne bonn brussels budapest cartagena cotonou dayton espoo faro geneva granada hague helsinki
    istanbul kyoto lanzarote lisbon lugano luxembourg maastricht marrakesh minamata montreal nagoya oviedo palermo
    rome rotterdam schengen stockholm strasbourg tampere valletta vienna warsaw
""".split())
_TREATY_SURE_HEADS = frozenset({"convention", "conventions", "treaty", "treaties"})
# the date or the title after the head word: "of 23 October 1954", "of 1954", "on the Law of Treaties"
# Repair of the fix (L01): the first word of a title has a capital ("for the Protection of ...", "against
# Torture"). "The <name> Declaration for the claimant" and "... on behalf of ..." are words of the sentence.
_TREATY_DATED_RE = re.compile(r"[ \u00a0]+of[ \u00a0]+(?:\d{1,2}[ \u00a0]+[A-Z][a-z]+[ \u00a0]+)?(?:1[5-9]|20)\d{2}(?![\w])"
                              r"|[ \u00a0]+(?:on|for|relating[ \u00a0]+to|concerning|against)[ \u00a0]+(?:the[ \u00a0]+)?[A-Z]")
# Repair of the fix (L01). An English word that is no place is also a surname ("Hood", "Glass", "Stark"), so
# before a weak head word (Declaration, Charter, Protocol, Pact, Covenant) and with no place word and no date or
# title, the words must all come from this closed list: the ordinary words of treaty names (the titles of the UN
# Treaty Series and of the Council of Europe Treaty Series).
_TREATY_MODIFIERS = frozenset("""
    additional optional supplementary amending revised final general universal international framework
    social cultural economic political civil fundamental constitutional stability growth energy fiscal
    first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth
    fifteenth sixteenth joint united nations
""".split())
# a capital word right after a capital word: the pair "<first name> <surname>" of a person named in full
_NAME_PAIR_RE = re.compile(r"(?<![\w'’\-])([A-Z][\w'’\-]*)\.?[ \u00a0]+(?=([A-Z][\w'’\-]+))")
_SURNAMES_EN: Optional[frozenset] = None


def _lexicon_surnames() -> frozenset:
    """The surnames of the English lexicon (``en_surnames.txt``), folded. Read once."""
    global _SURNAMES_EN
    if _SURNAMES_EN is None:
        from . import locale as lc

        _SURNAMES_EN = frozenset(f for f in (lc.fold_word(x) for x in lc.read_sections("en_surnames.txt")
                                             .get("default", ())) if f)
    return _SURNAMES_EN


def _treaty_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if "Protocol" in text:
        out.extend((m.start(), m.end()) for m in _PROTOCOL_NO_RE.finditer(text))
    if not any(w in text for w in ("Protocol", "Convention", "Treat", "Charter", "Covenant", "Declaration", "Pact")):
        return out
    from . import en_cross_guard  # local: these modules import this one
    from . import locale as lc

    b = lc.bundle("en")
    surnames = _lexicon_surnames()
    titled: Optional[frozenset] = None

    def word_class(w: str) -> str:
        """ "person", "name-place" (a place word that is also a name), "place" (a sure place word or an acronym),
        "word" (an ordinary English word) or "" (an unknown word)."""
        nonlocal titled
        if titled is None:
            # the words after a courtesy title, and (repair, L01) the capital word after a first name of the
            # lexicon that is no place: "Ellen Hood gave evidence" makes "Hood" the word of a person
            found = {x.lower() for m in _TITLE_NAME_RE.finditer(text) for x in m.groups() if x}
            for m in _NAME_PAIR_RE.finditer(text):
                first = lc.fold_word(m.group(1))
                if first not in b.all_first_names or first in b.places or first in _TREATY_ADJECTIVES \
                        or first in b.months_days or first in b.stopwords:
                    continue  # "Paris", "May", "Will" before a capital word start no name of a person here
                second = lc.fold_word(m.group(2))
                if second in _TREATY_ADJECTIVES or second in _TREATY_MODIFIERS or second in b.months_days \
                        or (second in b.places and first not in b.first_names):
                    continue  # "<name> European ...": a place word is judged by its own class
                found.add(m.group(2).lower())
            titled = frozenset(found)
        if w.lower() in titled:
            return "person"
        low = lc.fold_word(w)
        name_like = low in b.all_first_names or low in surnames or low in b.common_words
        if w.isupper() and len(w) > 1:
            # an acronym of a body or of a treaty ("EU Charter", "UN Convention"), never a name in capitals
            return "place" if not name_like and (lc.is_acronym(w, b) or len(w) <= 4) else ""
        if low in b.places or low in _TREATY_ADJECTIVES:
            return "name-place" if name_like else "place"
        if name_like:
            return "person"
        return "word" if en_cross_guard.dictionary_word(low) else ""

    for m in _TREATY_RE.finditer(text):
        words = m.group("words").split()
        # the name stops at a word that names no place and is no ordinary word (a person, a firm)
        k = len(words)
        classes: list[str] = []
        while k > 0:
            w = words[k - 1]
            c = "the" if w.lower() in ("the", "of", "and") else word_class(w)
            if c in ("", "person"):
                break
            classes.append(c)
            k -= 1
        if k == len(words) or all(c == "the" for c in classes):
            continue  # "Smolnev Protocol", "The Covenant of ...": no modifier of a treaty before the head word
        if k > 0 and word_class(words[k - 1]) == "person":
            continue  # "Delia Paris Declaration", "Mr Lincoln Charter": the words after a person word are a name
        if "place" not in classes and m.group("head").lower() not in _TREATY_SURE_HEADS \
                and _TREATY_DATED_RE.match(text, m.end()) is None:
            if "name-place" in classes:
                # "the Jackson Declaration", "the Second Jackson Declaration": a place word that is also a name,
                # no sure place word (an ordinary word does not make the name a place) and no sign of a treaty
                continue
            if any(c == "word" and w.lower() not in _TREATY_MODIFIERS for w, c in zip(reversed(words[k:]), classes)):
                continue  # repair (L01): "the Hood Declaration": an English word that is also a surname
        start = m.start("words") + len(" ".join(words[:k])) + (1 if k else 0)
        while text[start:start + 1] in " \u00a0":
            start += 1
        end = m.end()
        # the title after the head word, while its words are ordinary words or sure places. A person word, a
        # place word that is also a name or an unknown capital word ends the title ("Declaration of Paris Hale",
        # "the Covenant of Ms <name>").
        t = _TREATY_TAIL_RE.match(text, end)
        if t is not None:
            pos, last = t.end(), None
            for _n in range(7):
                w = _TREATY_TAIL_WORD_RE.match(text, pos)
                if w is None:
                    break
                if word_class(w.group(1)) not in ("place", "word") \
                        or w.group(1).lower() in ("mr", "mrs", "ms", "dr", "miss"):
                    break
                last = w.end(1)
                g = re.match(r"[ \u00a0]+", text[last:last + 3])
                if g is None:
                    break
                pos = last + g.end()
            if last is not None:
                end = last
        out.append((start, end))
    return out


# Round 3 (legal lane): 5. The references of EU law also when a text writes them with spaces around the brackets
# and the slashes (an export that splits every token: "Regulation ( EC ) No 261/2004", "Directive 2003 / 109 / EC",
# "ECLI : EU : C : 2019 : 123"): acts by number (Publications Office, Interinstitutional Style Guide, section 2.2),
# the European Case Law Identifier (Council conclusions 2011/C 127/01) and the CELEX number of EUR-Lex.
_EU_ACT_RE = re.compile(
    r"(?<![\w])(?:(?:Council|Commission|Parliament|Implementing|Delegated|Framework)[ \u00a0]+){0,2}"
    r"(?:Regulations?|Directives?|Decisions?)[ \u00a0]*(?:\([ \u00a0]*(?:EU|EC|EEC|Euratom|CFSP|JHA|ECSC)"
    r"(?:[ \u00a0]*,[ \u00a0]*(?:EU|EC|EEC|Euratom|CFSP|JHA|ECSC)){0,2}[ \u00a0]*\)[ \u00a0]*)?"
    r"(?:No\.?[ \u00a0]*)?\d{1,4}[ \u00a0]*/[ \u00a0]*\d{1,4}(?:[ \u00a0]*/[ \u00a0]*(?:EU|EC|EEC|CFSP|JHA|Euratom))?(?![\w/])"
)
_ECLI_RE = re.compile(r"(?<![\w])ECLI[ \u00a0]*:[ \u00a0]*[A-Z]{2}[ \u00a0]*:[ \u00a0]*[A-Z0-9]{1,7}[ \u00a0]*:[ \u00a0]*\d{4}"
                      r"[ \u00a0]*:[ \u00a0]*[A-Z0-9.]{1,25}(?<![.])")
# Fix of the round 3 review (L31): a CELEX number is read with or without the word "CELEX" before it. Its form is
# fixed (EUR-Lex: one sector character, the four digits of the year, one or two capitals for the type of document,
# four digits, an optional number of a corrigendum), so the year must be a year.
# Repair of the fix (L31-gate). A client code has the same shape ("12023AB0045"), so a number with no "CELEX" right
# before it is a CELEX number only when all of this holds:
# - the text names EU law as a whole word or phrase ("EU", "TFEU", "CJEU", "EUR-Lex", "CELEX", "Official Journal",
#   "Regulation (EU"): "EUR 1,200" and a word that holds the letters "eu" are no sign;
# - the type letters are a type of that sector (EUR-Lex, "CELEX numbers": the closed tables of the sectors);
# - no identifier word stands before it ("reference", "invoice no.", "policy number", "file"): such a number is the
#   number of a person or of a matter, whatever its shape.
_CELEX_RE = re.compile(r"(?<![\w])(?P<v>(?P<s>[0-9CE])(?:19|20)\d{2}(?P<t>[A-Z]{1,2})\d{4}(?:\(\d{1,2}\))?)(?![\w])")
_CELEX_CUE_RE = re.compile(r"(?<![\w])CELEX(?:[  ]+(?:number|no\.?))?[  ]*:?[  ]*\Z")
_EU_LAW_SIGN_RE = re.compile(
    r"(?<![\w\-])(?:EU|TEU|TFEU|CJEU|CELEX|EUR-Lex)(?![\w])"
    r"|(?<![\w])Official[  ]+Journal(?![\w])"
    r"|(?<![\w])(?:Regulation|Directive|Decision)[  ]*\([  ]*(?:EU|EC|EEC|Euratom)(?![\w])"
)
_CELEX_TYPES = {
    # 1 treaties, 2 international agreements, 3 legal acts, 4 complementary legislation
    "1": frozenset("A B C D E F G H K L M N P R S T U V W X".split()),
    "2": frozenset("A D P X".split()),
    "3": frozenset("A B C D E F G H J K L M O Q R S X Y".split()),
    "4": frozenset("A D X Y Z".split()),
    # 5 preparatory documents
    "5": frozenset("AG KG IG XG PC DC JC SC EC FC GC M AT AS XC AP BP IP DP XP AA TA SA XA AB HB XB AE IE AC XE AR "
                   "IR XR AK XK XX".split()),
    # 6 case-law of the Court of Justice, the General Court and the Civil Service Tribunal
    "6": frozenset("CJ CO CC CS CT CV CX CD CP CN CA CB CU CG TJ TO TC TT TN TA TB FJ FO FT FN FA FB".split()),
    "7": frozenset("L F".split()),
    "9": frozenset("E H O".split()),
    # E: documents of the European Free Trade Association
    "E": frozenset("A C G J P X O".split()),
}
_ID_CUE_BEFORE_RE = re.compile(
    r"(?i)(?<![\w])(?:reference|ref|refs|number|numbers|no|nos|nr|num|account|acct|invoice|policy|file|customer|"
    r"client|claim|order|contract|booking|ticket|id|code|serial|member|membership|payment|transaction|matter|"
    r"docket|licen[cs]e|passport|permit|tax|employee|staff|patient|tracking|voucher|receipt)"
    r"[  ]*[.:#\-–]?[  ]*(?:(?:is|was|of)[  ]+)?[\"“(\[]?\Z"
)


def _celex_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    eu_law: Optional[bool] = None
    for m in _CELEX_RE.finditer(text):
        lo = max(0, m.start() - 40)
        cue = _CELEX_CUE_RE.search(text, lo, m.start())
        if cue is not None:
            out.append((cue.start(), m.end()))  # "CELEX number 32016R0679": the word names the number
            continue
        if m.group("t") not in _CELEX_TYPES.get(m.group("s"), ()):
            continue
        if _ID_CUE_BEFORE_RE.search(text, lo, m.start()):
            continue
        if eu_law is None:
            eu_law = _EU_LAW_SIGN_RE.search(text) is not None
        if not eu_law:
            break
        out.append((m.start(), m.end()))
    return out


def _eu_ref_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if "Regulation" in text or "Directive" in text or "Decision" in text:
        out.extend((m.start(), m.end()) for m in _EU_ACT_RE.finditer(text))
    if "ECLI" in text:
        out.extend((m.start(), m.end()) for m in _ECLI_RE.finditer(text))
    if ("EU" in text or "CELEX" in text or "Official" in text or "(E" in text or "( E" in text) \
            and ("19" in text or "20" in text):
        out.extend(_celex_spans(text))
    return out


# Round 3 (legal lane): 4. Courts named with a word that starts with a capital outside A to Z or with an ordinal
# ("İstanbul State Security Court", "12th Assize Court of İstanbul", "Łódź Regional Court", "Court of Cassation of
# Örebro"; the names of national courts in the judgments of the European Court of Human Rights). The court rule of
# the English rules reads only the capitals A to Z.
_COURT_HEAD_RE = re.compile(r"(?<![\w])(?:Courts?|Tribunals?)(?![\w])")
_COURT_BACK_RE = re.compile(r"(\d{1,3}(?:st|nd|rd|th)|[^\W\d_][\w'’\-]*)[ \u00a0]+$")
_COURT_OF_RE = re.compile(r"[ \u00a0]+(?:of|for|at)[ \u00a0]+(?:the[ \u00a0]+)?((?:[^\W\d_][\w'’\-]*(?:[ \u00a0]+|(?=[\W]|$))){1,4})")
_COURT_CONNECT = frozenset({"of", "for", "and"})


_ORDINAL_COURT_GATE_RE = re.compile(r"\d(?:st|nd|rd|th)[ \u00a0]")


def _court_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if "Court" not in text and "Tribunal" not in text:
        return out
    if text.isascii() and not _ORDINAL_COURT_GATE_RE.search(text):
        return out
    for m in _COURT_HEAD_RE.finditer(text):
        start = m.start()
        pos = m.start()
        special = False
        n = 0
        while n < 6:
            w = _COURT_BACK_RE.search(text, max(0, pos - 40), pos)
            if w is None:
                break
            tok = w.group(1)
            if tok[:1].isdigit() or tok[:1].isupper():
                if tok[:1].isdigit() or not tok[:1].isascii():
                    special = True
                start = w.start(1)
            elif tok.lower() in _COURT_CONNECT and n > 0:
                pass
            else:
                break
            pos = w.start(1)
            n += 1
        end = m.end()
        of = _COURT_OF_RE.match(text, m.end())
        if of is not None:
            words = of.group(1).split()
            k = 0
            while k < len(words) and words[k][:1].isupper():
                k += 1
            if k:
                if any(not w[:1].isascii() for w in words[:k]):
                    special = True
                last = words[k - 1]
                end = text.find(last, of.start(1)) + len(last)
        if special and end > start:
            out.append((start, end))
    return out


# Round 3 (legal lane): 6. The Convention, the bodies of the European Court of Human Rights and the citations of its
# case-law (the Court's practice direction on the citation of its judgments and the HUDOC citation forms; Rules of
# Court, Rules 1, 15 to 18 and 24 to 26):
# - "the Convention" and "the Charter" (also defined in brackets, "(“the Convention”)"), never a name: "the
#   Convention Centre" and "the Charter of <a company>" stay out;
# - the Grand Chamber, a numbered Chamber or Section ("the Commission (First Chamber)", "Fourth Section"), the
#   Chamber, the Registry and the Registrars, the Committee of Ministers, the Commission;
# - a case cited with its ECHR form ("Stec and Others v. the United Kingdom [GC], nos. 65731/01 and 65900/01",
#   "Brogan v. Ruritania (dec.), no. 1234/56", "Airey v. Ireland, 9 October 1979, § 24, Series A no. 32",
#   "Pretty v. Ruritania, cited above, § 61"), and the report marks ("ECHR 2006-VI", "Series A no. 32"). A citation
#   that holds the application number of the case itself (its own earlier decision) is the applicant's: not here;
# - the name of a national court in its own language in brackets after the court ("the Regional Court (Sąd
#   Okręgowy)", "the Court of Cassation (Yargıtay)", "the Supreme Court (Høyesterett)"), and its acronym ("(ECJ)",
#   "(“EAT”)").
_CONVENTION_BEFORE_RE = re.compile(r"(?<![\w])(?:[Tt]he|[Tt]his|[Tt]hat|[Oo]ur)[ \u00a0]+(?:European[ \u00a0]+)?\Z")
_CONVENTION_AFTER_RE = re.compile(r"(?![\w])(?![ \u00a0]+(?:of[ \u00a0]+)?[A-Z])")  # not "the Charter of Quentavo Inc."
_COURT_BODY_RE = re.compile(
    r"(?<![\w])(?:Grand[ \u00a0]+Chamber|(?:First|Second|Third|Fourth|Fifth|Sixth)[ \u00a0]+(?:Chamber|Section)"
    r"|(?:Deputy[ \u00a0]+)?(?:Section[ \u00a0]+)?Registrar(?![\w])(?![ \u00a0]+[A-Z])|Registry(?:[ \u00a0]+of[ \u00a0]+the[ \u00a0]+Court)?"
    r"|Committee[ \u00a0]+of[ \u00a0]+Ministers|Plenary[ \u00a0]+Court|Extended[ \u00a0]+Composition"
    r"|European[ \u00a0]+(?:Commission|Court)[ \u00a0]+of[ \u00a0]+Human[ \u00a0]+Rights)(?![\w])"
    r"|(?<=[Tt]he[ \u00a0])(?:Chamber|Commission)(?![\w])(?![ \u00a0]+(?:of[ \u00a0]+)?[A-Z])"
)
_ECHR_PARTY_TOK_RE = re.compile(r"(?:[A-Z][\w'’\-]*\.?|(?:de|du|da|di|del|della|der|den|van|von|ter|le|la|dos|das|and|&)(?![\w]))")
_ECHR_V_RE = re.compile(r"[ \u00a0]v\.?[ \u00a0]+(?=(?:the[ \u00a0]+)?[A-Z])")
_ECHR_MARK = (r"\[GC\]|\((?:dec\.|no\.[ \u00a0]*\d{1,2}|merits|just[ \u00a0]+satisfaction|Article[ \u00a0]+50|revision|"
              r"interpretation|preliminary[ \u00a0]+objections?|friendly[ \u00a0]+settlement|striking[ \u00a0]+out|"
              r"partial[ \u00a0]+decision|extracts)\)")
# party Y (a state, "the United Kingdom", "Bosnia and Herzegovina"), the marks of the judgment ("[GC]", "(dec.)") and
# the first part of the reference: a citation has marks, a comma part, or both
_ECHR_CITE_Y_RE = re.compile(
    r"(?P<y>(?:the[ \u00a0]+)?(?:former[ \u00a0]+)?[A-Z][\w'’\-]+(?:[ \u00a0]+(?:(?:and|of)[ \u00a0]+)?[A-Z][\w'’\-]+){0,4}?)"
    r"(?P<marks>(?:[ \u00a0]*(?:" + _ECHR_MARK + r"))*)"
    r"(?:(?P<tail>,[ \u00a0]*(?:(?P<nos>nos?\.[ \u00a0]*\d{1,6}/\d{2}(?:[ \u00a0]*(?:,|and|&)[ \u00a0]*\d{1,6}/\d{2})*)|§|"
    r"cited[ \u00a0]+above|judgment[ \u00a0]+of|decision[ \u00a0]+of|Commission[ \u00a0]+(?:decision|report)|"
    r"Series[ \u00a0]+A|ECHR[ \u00a0]+\d{4}|Reports[ \u00a0]+(?:of[ \u00a0]+Judgments|\d{4})|\d{1,2}[ \u00a0]+(?:January|"
    r"February|March|April|May|June|July|August|September|October|November|December)[ \u00a0]+\d{4}))"
    r"|(?<=[\])]))"
)
_ECHR_REPORT_RE = re.compile(r"(?<![\w])(?:ECHR[ \u00a0]+\d{4}(?:-[IVX]{1,5})?|Series[ \u00a0]+[AB][ \u00a0]+no\.[ \u00a0]*\d{1,4}"
                             r"|Reports[ \u00a0]+of[ \u00a0]+Judgments[ \u00a0]+and[ \u00a0]+Decisions(?:[ \u00a0]+\d{4}-[IVX]{1,5})?"
                             r"|Decisions[ \u00a0]+and[ \u00a0]+Reports(?:[ \u00a0]+\(DR\))?)(?![\w])")
_ECHR_SIGNALS = frozenset({"see", "compare", "cf", "also", "in", "contrast", "and"})
_NATIVE_COURT_RE = re.compile(r"(?:Courts?|Cassation|Justice|Appeal|State|Tribunal)"
                              r"[ \u00a0]*\((?P<n>[^\W\d_][^()\n\d“\"]{1,60}?)\)")
# Fix of the round 3 review (L03). The court words of the national languages are matched as WORDS, never as letters
# inside a word: "hof", "sud", "rada", "rett" and "cour" are also inside surnames.
# - whole words: the short words and their usual case forms;
_NATIVE_COURT_WORDS = frozenset({
    "sud", "suda", "sudu", "sad", "sąd", "sądu", "sądzie", "soud", "soudu", "súd", "súdu", "súdny", "hof", "raad",
    "cour", "curte", "corte", "rada", "rett", "retten", "byret", "curia", "kúria", "tiesa", "kohus", "qorti",
    "izba", "višje", "beroep", "giudice", "areios", "curtea",
    # 0.4.6 (E1/E5): Welsh and Irish statutory courts and tribunals
    "llys", "llysoedd", "tribiwnlys", "cúirt", "cuirt", "chúirt", "chuirt", "binse", "ard-chúirt", "ard-chuirt",
})
# - parts: a word that starts with one of them (case endings: "Mahkemesi", "Tribunalul", "sodišče"), ends with one
#   (compound words: "Riigikohus", "markkinaoikeus", "apgabaltiesa") or, for the long ones, holds one
#   ("Bundesgerichtshof", "Cégbírósága", "förvaltningsrätten").
_NATIVE_COURT_STARTS = ("sodišč", "oikeus", "soudní", "curtea", "tribunal", "trybunał", "juzgado", "audiencia",
                        "conseil", "consiglio", "mahkeme", "yargıtay", "danıştay", "sayıştay", "teismas", "teismo",
                        "vrhovni", "ustavni", "naczelny", "okresný", "krajský", "okrožno", "supremo", "relação",
                        "judecători", "dikastirio", "efeteio", "protodikeio", "eirinodikeio", "symvoulio",
                        "synedrio", "tributaria", "tribiwnlys", "llysoedd", "ard-chúirt", "ard-chuirt")
_NATIVE_COURT_ENDS = ("oikeus", "tiesa", "kohus", "gerecht")
_NATIVE_COURT_INSIDE = ("gericht", "rechtbank", "domstol", "dómstól", "bíróság", "törvényszék", "ítélőtábla",
                        "rätt", "rétt", "héraðsdóm", "gerechtshof", "arbeidshof", "landsret", "handelsret",
                        "højesteret", "høyesterett", "lagmannsrett", "tingrett")
_LETTERS_RE = re.compile(r"[^\W\d_]+")
# Words that make the text before or inside a bracket a person or an English phrase, never the name of a court in
# its own language: a courtesy or judicial title, the letters of a judge after a name, and the English nouns of a
# case ("the <name> judgment (Supreme Court)").
_NATIVE_TITLE_WORDS = frozenset({"mr", "mrs", "ms", "mx", "miss", "dr", "sir", "dame", "lord", "lady", "judge",
                                 "justice", "president", "professor", "prof", "advocate", "counsel", "registrar"})
_NATIVE_JUDGE_LETTERS = frozenset({"J", "JJ", "LJ", "LJJ", "JA", "JJA", "CJ", "P", "MR", "QC", "KC", "SC", "AG"})
_NATIVE_CASE_NOUNS = frozenset({"judgment", "judgement", "judgments", "decision", "decisions", "case", "cases",
                                "ruling", "rulings", "order", "orders", "proceedings", "appeal", "appeals", "action",
                                "claim", "claims", "trial", "hearing", "application", "opinion", "dispute",
                                "litigation", "matter", "family", "company", "group", "firm", "estate", "report",
                                "inquiry", "court", "courts", "line", "test", "principle", "doctrine"})
# small words of the national languages that are also English stop words ("Tribunal da Relação do Porto", "Sąd
# Ochrony Konkurencji i Konsumentów", "Landgericht Frankfurt an der Oder", "Tribunale ... per il Lazio")
_NATIVE_SMALL = frozenset({"a", "i", "do", "as", "no", "we", "o", "e", "u", "v", "w", "z", "s", "d", "l", "an",
                           "am", "per"})


def _court_word(low: str) -> bool:
    """``low`` (one word in small letters) is a court word of a national language (the three lists above)."""
    if low in _NATIVE_COURT_WORDS:
        return True
    return len(low) >= 6 and (low.startswith(_NATIVE_COURT_STARTS) or low.endswith(_NATIVE_COURT_ENDS)
                              or any(st in low for st in _NATIVE_COURT_INSIDE))


# Repair of the fix (L02): words of court names that French, Spanish, Portuguese, Italian or Romanian write like
# an English word ("Cour de cassation", "Tribunal de grande instance", "Tribunal de commerce"). Any other English
# word in small letters makes the run a phrase of the text ("Corte <name> partnership").
_NATIVE_SHARED = frozenset({"cassation", "instance", "commerce", "justice", "police", "civil", "penal", "social",
                            "central", "general", "federal", "regional", "provincial", "municipal", "national",
                            "international", "commercial", "constitutional", "administrative", "arbitral",
                            "electoral", "superior", "grande", "premier", "instruction", "cantonal", "canton",
                            "arrondissement", "district", "travail", "pace", "judicial", "fiscal", "section",
                            "criminal", "marine", "maritime", "militar", "state"})
_PERSON_BEFORE_RE = re.compile(r"(?<![\w])([^\W\d_][\w'’\-]*)\.?[  ]+\Z")


_PERSON_SEEN: tuple = (None, {})  # the last text and its answers (one text at a time, nothing is kept after it)


def _written_as_person(text: str, word: str, b) -> bool:
    """The text writes ``word`` (a capital word) right after a courtesy title, a first name of the lexicon or an
    initial ("Ms Rada", "Delia Rada", "D. Rada"): the word is the surname of a person of the text."""
    global _PERSON_SEEN
    cur = _PERSON_SEEN
    if cur[0] is not text:
        cur = _PERSON_SEEN = (text, {})  # one object: a second thread never gets the answers of another text
    seen = cur[1]
    if word not in seen:
        seen[word] = _person_use(text, word, b)
    return seen[word]


def _person_use(text: str, word: str, b) -> bool:
    from . import locale as lc  # local: locale imports this module

    i = text.find(word)
    n = 0
    while i >= 0 and n < 400:
        n += 1
        j = i + len(word)
        if (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "-'’")) and (j >= len(text) or not text[j].isalnum()):
            m = _PERSON_BEFORE_RE.search(text, max(0, i - 40), i)
            if m is not None:
                prev = m.group(1)
                low = prev.lower()
                if low in _NATIVE_TITLE_WORDS and low not in ("justice", "president", "counsel", "registrar"):
                    return True
                fold = lc.fold_word(prev)
                if prev[:1].isupper() and (len(prev) == 1 and text[m.end(1):m.end(1) + 1] == "."
                                           or fold in b.all_first_names and fold not in b.stopwords
                                           and fold not in b.months_days):
                    return True
        i = text.find(word, j)
    return False


def _native_court_name(name: str, text: str = "") -> bool:
    """``name`` is the name of a court in its own language: it holds a court word, no title, no letters of a judge
    and no English word in small letters that makes it a phrase of the text. When its only court words are the
    short ones, which are also surnames ("Hof", "Raad", "Rada"), no first name of the lexicon stands before them
    ("Rechtbank <town>" may hold a first name).

    Repair of the fix (L02, L03). It is also no name of a court when:
    - it holds a legal form or a company word ("Rada Holdings Ltd", "Tribunal Media Group");
    - it holds an English word in small letters that is no word of a court name ("Corte <name> partnership");
    - a first name of the lexicon or an initial stands right before a court word with a capital ("Anna Gerecht":
      a court word with a capital after a first name is a surname; "Svea hovrätt" has a small letter);
    - ``text`` writes one of its court words after a courtesy title, a first name or an initial ("Ms Delia Rada
      appealed. The Supreme Court (Rada) ...")."""
    words = _LETTERS_RE.findall(name)
    court = [w.lower() for w in words if _court_word(w.lower())]
    if not court:
        return False
    from . import en_cross_guard  # local: these modules import this one
    from . import locale as lc  # local: locale imports this module

    b = lc.bundle("en")
    seen_court = any(w not in _NATIVE_COURT_WORDS for w in court)
    for i, w in enumerate(words):
        low = w.lower()
        if _court_word(low):
            seen_court = True
            if w[:1].isupper():
                prev = words[i - 1] if i else ""
                if prev[:1].isupper() and not _court_word(prev.lower()) \
                        and (len(prev) == 1 or lc.fold_word(prev) in b.all_first_names):
                    return False
                if text and _written_as_person(text, w, b):
                    return False
            continue
        if w in _NATIVE_JUDGE_LETTERS or low in _NATIVE_TITLE_WORDS and w[:1].isupper():
            return False
        if w[:1].isupper():
            if not seen_court and lc.fold_word(w) in b.first_names:
                return False
            if lc.legal_form(w, b) or low in b.org_suffixes or (low in b.org_generic and low not in _NATIVE_SHARED):
                return False
        elif low in _NATIVE_CASE_NOUNS or (low in b.stopwords and low not in _NATIVE_SMALL):
            return False
        elif low not in _NATIVE_SMALL and low not in _NATIVE_SHARED and en_cross_guard.dictionary_word(low):
            return False
    return True


# an acronym of the court in brackets, also in quotes ("the Employment Appeal Tribunal (“EAT”)", "(ECJ)")
_COURT_ACRONYM_RE = re.compile(r"(?:Courts?|Tribunals?|Cassation|Appeals?|Justice|Council[ \u00a0]+of[ \u00a0]+State|"
                               r"Court[ \u00a0]+of[ \u00a0]+Human[ \u00a0]+Rights|of[ \u00a0]+the[ \u00a0]+European[ \u00a0]+Union)[ \u00a0]*\("
                               r"[“\"‘']?(?P<n>[A-Z]{2,6})[”\"’']?\)")


# The state bodies that the judgments name by their public name ("the Treasury", "Parliament", "the Prime Minister",
# "the Council of State", "the Grand National Assembly", "the Ministry of the Interior") and the rules of procedure
# by name ("the Rules of Procedure (Army) 1972"): public law, never a private body. A capital word right after
# "Parliament", "Treasury" or "Government" makes another name ("Parliament Street Holdings"): not here.
_STATE_BODY_RE = re.compile(
    r"(?<![\w])(?:(?:HM[ \u00a0]+)?Treasury|Parliament|Government|Inland[ \u00a0]+Revenue)(?![\w])(?![ \u00a0]+[A-Z])"
    r"|(?<=[Tt]he[ \u00a0])(?:Army|Navy|Air[ \u00a0]+Force|Police|Gendarmerie)(?![\w])(?![ \u00a0]+[A-Z])"
    r"|(?<![\w])(?:Prime[ \u00a0]+Minister|(?:Parliamentary[ \u00a0]+)?Ombudsman|(?:Public|Chief|Principal|Military)[ \u00a0]+Prosecutor"
    r"|Prosecutor[ \u00a0]+General|Secretary[ \u00a0]+of[ \u00a0]+State(?:[ \u00a0]+for[ \u00a0]+(?:the[ \u00a0]+)?[A-Z][a-z]+"
    r"(?:[ \u00a0]+(?:and[ \u00a0]+)?[A-Z][a-z]+)?)?)(?![\w])(?![ \u00a0]+[A-Z][a-z])"
    r"|(?<![\w])(?:House[ \u00a0]+of[ \u00a0]+(?:Lords|Commons|Representatives)|"
    r"Social[ \u00a0]+Security|National[ \u00a0]+Insurance|"
    r"Minister[ \u00a0]+(?:of|for)[ \u00a0]+(?:the[ \u00a0]+)?[A-Z][a-z]+(?:[ \u00a0]+(?:and|of)[ \u00a0]+[A-Z][a-z]+){0,2}(?![ \u00a0]+[A-Z][a-z])|"
    r"(?:Grand[ \u00a0]+)?National[ \u00a0]+Assembly|Council[ \u00a0]+of[ \u00a0]+(?:State|Ministers)|Constitutional[ \u00a0]+Council|"
    r"(?:Public|Chief|Principal|Military)[ \u00a0]+Prosecutor(?:'s|’s)[ \u00a0]+Office|"
    r"Prosecutor[ \u00a0]+General(?:'s|’s)[ \u00a0]+Office|"
    r"Ministry[ \u00a0]+of[ \u00a0]+(?:the[ \u00a0]+)?[A-Z][a-z]+(?:[ \u00a0]+(?:and|of|for)[ \u00a0]+[A-Z][a-z]+){0,2}|"
    r"Rules[ \u00a0]+of[ \u00a0]+(?:Court|Procedure)(?:[ \u00a0]*\([A-Z][a-z]+(?:[ \u00a0]+[A-Z][a-z]+)?\))?(?:[ \u00a0]+(?:1[6-9]|20)\d{2})?)"
    r"(?![\w])"
)


_ECHR_LEAD_CONNECT_RE = re.compile(r"(?:and(?=[ \u00a0])|&)[ \u00a0]*")
_ECHR_STRONG_MARK_RE = re.compile(r"\[GC\]|\((?!no\.)")
_ECHR_STRONG_TAIL = ("§", "cited", "Commission", "Series", "ECHR", "Reports")
_ECHR_REPORT_AFTER_RE = re.compile(r"[^;()\n]{0,40}?,[ \u00a0]*(?:§|Series[ \u00a0]+[AB]|ECHR[ \u00a0]+\d{4}|Reports|"
                                   r"nos?\.[ \u00a0]*\d|DR[ \u00a0]+\d)")


def _echr_form(text: str, t: "re.Match[str]") -> bool:
    """A citation of the Court's case-law: a mark of the judgment ("[GC]", "(dec.)"), its application numbers, a
    paragraph, its report ("Series A", "ECHR 2006-VI") or "cited above" (the English law reports are read by
    ``locale._citation_spans``). A
    date or "judgment of" alone counts only with its report or paragraph after it: "Quellbrook Ltd v Varga, 12 March
    2026 (2026)" is the title of a file and a date. "(no. 2)" alone is part of a name."""
    if _ECHR_STRONG_MARK_RE.search(t.group("marks")):
        return True
    tail = t.group("tail")
    if not tail:
        return False
    if t.group("nos") or tail.lstrip(", \u00a0").startswith(_ECHR_STRONG_TAIL):
        return True
    return _ECHR_REPORT_AFTER_RE.match(text, t.end("tail")) is not None


# EU texts: the agencies and services of the Union by their acronym or name ("EUIPO", "EMA", "the Directorate-General
# for Competition", "DG MOVE"), the Official Journal and the official journals of the member states ("OJ C,
# C/2025/4123", "OJ L 46, 17.2.2004, p. 1", "Belgisch Staatsblad"), municipalities ("Comune di Monopoli"), and the
# national court that refers a question, named in its own language before its English name in brackets ("from the
# Consiglio di Stato ( Council of State , Italy )", "the Kúria ( Supreme Court , Hungary )").
_EU_AGENCY_RE = re.compile(
    r"(?<![\w\-])(?:EUIPO|OHIM|EMA|ECHA|EFSA|EASA|EBA|ESMA|EIOPA|CPVO|ECB|EIB|EIF|OLAF|EPPO|Europol|Eurojust|Frontex|"
    r"Eurostat|ENISA|ACER|BEREC|EEA|EASO|EUAA|CdT|EDPS|EDPB|SRB|ERA|EMSA|EFCA|ELA)(?![\w\-])"
    r"|(?<![\w])Directorate[ \u00a0]*-[ \u00a0]*General(?:[ \u00a0]+for[ \u00a0]+[A-Z][a-z]+(?:[ \u00a0]*,?[ \u00a0]+(?:and[ \u00a0]+)?[A-Z][a-z]+){0,3})?"
    r"|(?<![\w])DG[ \u00a0]+[A-Z]{2,6}(?![\w])"
    r"|(?<![\w])OJ[ \u00a0]+[LCS](?![\w])(?:[ \u00a0]+[I]{1,3}(?![\w]))?(?:[ \u00a0]+\d{1,4}[A-Z]?(?![\w]))?(?:[ \u00a0]*,[ \u00a0]*[LC][ \u00a0]*/[ \u00a0]*\d{4}[ \u00a0]*/[ \u00a0]*\d{1,6})?"
)
_EU_AGENCY_KEYS = ("EUIPO", "EUAA", "OHIM", "EMA", "ECHA", "EFSA", "EASA", "EBA", "ESMA", "EIOPA", "CPVO", "ECB", "EIB", "EIF", "OLAF",
                   "EPPO", "Europol", "Eurojust", "Frontex", "Eurostat", "ENISA", "ACER", "BEREC", "EEA", "EASO", "CdT",
                   "EDPS", "EDPB", "SRB", "ERA", "EMSA", "EFCA", "ELA", "Directorate", "DG ", "OJ ")
_JOURNAL_RE = re.compile(
    r"(?<![\w])(?:Belgisch[ \u00a0]+Staatsblad|Moniteur[ \u00a0]+belge|Bundesgesetzblatt|Journal[ \u00a0]+officiel|Gazzetta[ \u00a0]+Ufficiale|"
    r"Bolet[ií]n[ \u00a0]+Oficial[ \u00a0]+del[ \u00a0]+Estado|Dziennik[ \u00a0]+Ustaw|Staatscourant|Official[ \u00a0]+Journal)(?![\w])"
)
_JOURNAL_KEYS = ("Belgisch", "Moniteur", "Bundesgesetzblatt", "Journal", "Gazzetta", "Bolet", "Dziennik",
                 "Staatscourant", "Official")
_MUNICIPALITY_RE = re.compile(
    r"(?<![\w])(?:Comune[ \u00a0]+di|Gemeente|Ayuntamiento[ \u00a0]+de|Municipality[ \u00a0]+of|Commune[ \u00a0]+de|Stadt|Gmina|Obec|"
    r"Město|Câmara[ \u00a0]+Municipal[ \u00a0]+de)[ \u00a0]+[" + _UC + r"][\w'’\-]+(?:[ \u00a0]+[" + _UC + r"][\w'’\-]+)?"
)
_MUNICIPALITY_KEYS = ("Comune", "Gemeente", "Ayuntamiento", "Municipality", "Commune", "Stadt", "Gmina", "Obec",
                      "Město", "Câmara")
_REFERRING_COURT_RE = re.compile(
    r"(?<![\w])from[ \u00a0]+the[ \u00a0]+(?P<n>[" + _UC + r"][^()\n]{1,90}?)[ \u00a0]*\([ \u00a0]*(?P<en>[^()\n]{2,90}?)[ \u00a0]*\)"
)
_REFERRING_EN_RE = re.compile(r"(?<![\w])(?:Court|Tribunal|Council[ \u00a0]+of[ \u00a0]+State|Kúria)(?![\w])")


# A national court named in its own language, then its English name in brackets ("the Szolnoki Törvényszék
# Cégbírósága ( Company Registration Court , Hungary )", "the Kúria ( Supreme Court , Hungary )"): the native name
# holds a court word of a member state, and its later uses ("the Kúria asks whether") stay readable too.
_BRACKET_COURT_RE = re.compile(r"\([ \u00a0]*(?:[A-Z][\w'’\-]*[ \u00a0]+){0,6}(?:Court|Tribunal|Council[ \u00a0]+of[ \u00a0]+State)"
                               r"(?![\w])[^()\n]{0,90}?\)")
_NATIVE_NAME_RE = re.compile(r"[" + _UC + r"][^()\n;]{0,90}?(?=[ \u00a0]*\Z)")


def _native_court_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    names: set[str] = set()
    for m in _BRACKET_COURT_RE.finditer(text):
        k = max(text.rfind("the ", max(0, m.start() - 100), m.start()),
                text.rfind("The ", max(0, m.start() - 100), m.start()))
        if k < 0:
            continue
        n = _NATIVE_NAME_RE.match(text, k + 4, m.start())
        if n is None:
            continue
        name = n.group().strip(" \u00a0")
        if not name or name[:1].isdigit() or not _native_court_name(name, text):
            continue
        out.append((n.start(), m.end()))
        if len(name) >= 4:
            names.add(name)
    for name in names:
        # repair of the fix (L03): a name that is one short court word ("Rada", "Hof", "Curia") is also a
        # surname, so its other uses stay readable only with the article of a court ("the Kúria asks whether")
        article = name.lower() in _NATIVE_COURT_WORDS
        i = text.find(name)
        while i >= 0:
            j = i + len(name)
            if (i == 0 or not text[i - 1].isalnum()) and (j >= len(text) or not text[j].isalnum()) \
                    and (not article or text[max(0, i - 4):i] in ("the ", "The ", "the\u00a0", "The\u00a0")):
                out.append((i, j))
            i = text.find(name, j)
    return out


def _eu_body_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for rx, gate in ((_EU_AGENCY_RE, _EU_AGENCY_KEYS), (_JOURNAL_RE, _JOURNAL_KEYS),
                     (_MUNICIPALITY_RE, _MUNICIPALITY_KEYS)):
        if any(g in text for g in gate) or ("\u00a0" in text and any(
                f in text for g in gate if " " in g for f in _space_forms(g))):
            out.extend((m.start(), m.end()) for m in _at_keys(text, gate, rx))
    if "(" in text and ("Court" in text or "Tribunal" in text or "Council of State" in text):
        out.extend(_native_court_spans(text))
    if "from the" in text and "(" in text:
        for m in _REFERRING_COURT_RE.finditer(text):
            # fix of the round 3 review (L02): the run before the bracket is the name of a court in its own
            # language, never a family or a company that the sentence names before a court in brackets
            if _REFERRING_EN_RE.search(m.group("en")) and not re.search(r"\d", m.group("n")[:3]) \
                    and _native_court_name(m.group("n"), text):
                out.append((m.start("n"), m.end()))
    return out


def _own_application_numbers(text: str) -> frozenset:
    """The application numbers of the case itself (the opening paragraph and the application cues, rule 4 of
    ``detectors_refs_en``)."""
    if "pplication" not in text:
        return frozenset()
    from . import detectors_refs_en  # local: that module imports the detectors

    return frozenset(text[c.start:c.end] for c in detectors_refs_en.find_en_application_numbers(text))


def _space_forms(key: str) -> tuple:
    """``key`` with each of its spaces written as a space or as a no-break space (at most 8 forms)."""
    forms = [""]
    for ch in key:
        forms = [f + c for f in forms for c in ((" ", "\u00a0") if ch == " " and len(forms) < 8 else (ch,))]
    return tuple(forms)


def _at_keys(text: str, keys: tuple, rx: "re.Pattern[str]") -> list:
    """The matches of ``rx`` tried at the places of its first words only (plain ``str.find``): the same matches as
    a scan of the whole text when every match starts with one of ``keys``, at the cost of the keys."""
    out = []
    last = -1
    starts = set()
    nbsp = "\u00a0" in text
    for key in keys:
        # fix of the round 3 review (L31): a key with a space also in its forms with a no-break space
        for k in (_space_forms(key) if nbsp and " " in key else (key,)):
            i = text.find(k)
            while i >= 0:
                starts.add(i)
                i = text.find(k, i + 1)
    for i in sorted(starts):
        if i < last:
            continue
        m = rx.match(text, i)
        if m is not None and m.end() > m.start():
            out.append(m)
            last = m.end()
    return out


_COURT_BODY_KEYS = ("Grand", "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Deputy", "Section", "Registr",
                    "Committee", "Plenary", "Extended", "European", "Chamber", "Commission")
_STATE_BODY_KEYS = ("HM", "Treasury", "Parliament", "Government", "Inland", "Prime", "House", "Grand", "National",
                    "Army", "Navy", "Air", "Police", "Gendarmerie", "Social", "Minister",
                    "Council", "Constitutional", "Parliamentary", "Ombudsman", "Public", "Chief", "Principal",
                    "Military", "Prosecutor", "Ministry", "Secretary", "Rules")
_REPORT_KEYS = ("ECHR", "Series", "Reports", "Decisions")
_NATIVE_KEYS = ("Court", "Cassation", "Justice", "Appeal", "State", "Tribunal")


def _echr_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if "Convention" in text or "Charter" in text:
        for k in ("Convention", "Charter"):
            i = text.find(k)
            while i >= 0:
                b = _CONVENTION_BEFORE_RE.search(text, max(0, i - 20), i)
                if b is not None and _CONVENTION_AFTER_RE.match(text, i + len(k)):
                    out.append((b.start(), i + len(k)))
                i = text.find(k, i + 1)
    if any(w in text for w in ("Chamber", "Section", "Registr", "Ministers", "Plenary", "Commission", "Human Rights",
                               "Composition")):
        out.extend((m.start(), m.end()) for m in _at_keys(text, _COURT_BODY_KEYS, _COURT_BODY_RE))
    if any(w in text for w in ("Treasury", "Parliament", "Government", "Revenue", "Minist", "House of", "Assembly",
                               "Army", "Navy", "Air Force", "Police", "Gendarmerie", "Social Security", "Insurance",
                               "Council of", "Constitutional Council", "Ombudsman", "Prosecutor", "Secretary of State",
                               "Rules of")):
        out.extend((m.start(), m.end()) for m in _at_keys(text, _STATE_BODY_KEYS, _STATE_BODY_RE))
    if "ECHR" in text or "Series" in text or "Reports" in text:
        out.extend((m.start(), m.end()) for m in _at_keys(text, _REPORT_KEYS, _ECHR_REPORT_RE))
    if "(" in text and ("Court" in text or "Cassation" in text or "Tribunal" in text or "State" in text):
        for m in _at_keys(text, _NATIVE_KEYS, _NATIVE_COURT_RE):
            if _native_court_name(m.group("n"), text):
                out.append((m.start("n"), m.end("n")))
        for m in _at_keys(text, _NATIVE_KEYS + ("Council", "of the European"), _COURT_ACRONYM_RE):
            out.append((m.start("n"), m.end("n")))
    if " v" not in text:
        return out
    own: Optional[frozenset] = None
    for vm in _ECHR_V_RE.finditer(text):
        t = _ECHR_CITE_Y_RE.match(text, vm.end())
        if t is None or not _echr_form(text, t):
            continue
        # party X: the name tokens before " v. " on the same line, after a signal ("see", "Compare") or a bracket
        # fix of the round 3 review (L14): with no line break in the 160 characters before "v.", the scan starts
        # there (at the next word), never at the start of the text
        lo = max(0, vm.start() - 160)
        ls = text.rfind("\n", lo, vm.start()) + 1
        if ls == 0 and lo > 0:
            ls = lo
            while ls < vm.start() and not text[ls - 1].isspace():
                ls += 1
        toks = list(_ECHR_PARTY_TOK_RE.finditer(text, ls, vm.start()))
        start = None
        prev = vm.start()
        for tok in reversed(toks):
            if text[tok.end():prev].strip(" \u00a0"):
                break  # a comma, a bracket or a word in small letters ends party X
            low = tok.group().lower().rstrip(".")
            if tok.group()[:1].isupper() and low in _ECHR_SIGNALS or low in ("mr", "mrs", "ms", "mx", "miss", "dr") \
                    or any(ch.isdigit() for ch in tok.group()):
                break  # "See", "Compare", "In"; a titled person or a number is no party of a cited case
            start = tok.start()
            prev = tok.start()
        if start is None:
            continue
        while True:  # a party never starts with a connector (fix of the round 3 review, L15: both kinds of space)
            lead = _ECHR_LEAD_CONNECT_RE.match(text, start, vm.start())
            if lead is None:
                break
            start = lead.end()
        first = text[start:vm.start()].split()
        if not first or not first[0][:1].isupper() or all(w.isupper() and len(w.rstrip(".")) > 1 for w in first):
            continue  # "CASE OF X v. Y": the title of the case itself, in capitals
        end = t.end("marks") if t.group("marks").strip() else t.end("y")
        if t.group("nos"):
            if own is None:
                own = _own_application_numbers(text)
            if any(n in own for n in re.findall(r"\d{1,6}/\d{2}", t.group("nos"))):
                continue  # the case's own earlier decision: the applicant's name stays a name
            end = t.end("nos")
        out.append((start, end))
    return out


# 0.4.6 (E15): official named court buildings of the UK and Ireland (HMCTS, Scottish Courts, Courts Service Ireland).
_COURT_BUILDING_PROBES = (
    "Rolls Building", "Royal Courts", "Old Bailey", "Central Criminal", "Parliament House",
    "Four Courts", "Criminal Courts", "Middlesex Guildhall",
)
_COURT_BUILDING_RE = re.compile(
    r"(?<![\w])(?:(?:The[ \u00a0]+)?Rolls[ \u00a0]+Buildings?|"
    r"(?:The[ \u00a0]+)?Royal[ \u00a0]+Courts[ \u00a0]+of[ \u00a0]+Justice|"
    r"(?:The[ \u00a0]+)?Old[ \u00a0]+Bailey|"
    r"(?:The[ \u00a0]+)?Central[ \u00a0]+Criminal[ \u00a0]+Court|"
    r"Parliament[ \u00a0]+House|"
    r"(?:The[ \u00a0]+)?Four[ \u00a0]+Courts|"
    r"(?:The[ \u00a0]+)?Criminal[ \u00a0]+Courts[ \u00a0]+of[ \u00a0]+Justice|"
    r"Middlesex[ \u00a0]+Guildhall)(?![\w])"
)
# 0.4.6 (E1/E5): standalone Welsh & Irish statutory court/tribunal names outside brackets
_CELTIC_COURT_PROBES = ("Tribiwnlys", "Llys ", "Llysoedd", "Ard-Chúirt", "Ard-Chuirt", "An Chúirt", "An Binse")
_CELTIC_COURT_RE = re.compile(
    r"(?<![\w])(?:(?:An[ \u00a0]+)?(?:Ard-Ch[uú]irt|Ch[uú]irt|Binse)|Tribiwnlys|Llysoedd|Llys)"
    r"(?:[ \u00a0]+(?:(?:y|yr|i|ar|o|a|ac|na|an|um|faoi)[ \u00a0]+)?[A-ZÁÉÍÓÚÂÊÎÔÛŴŶ][\w'’\-]+){0,6}(?![\w])"
)


def _court_building_spans(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if any(p in text for p in _COURT_BUILDING_PROBES):
        out.extend((m.start(), m.end()) for m in _COURT_BUILDING_RE.finditer(text))
    if any(p in text for p in _CELTIC_COURT_PROBES):
        out.extend((m.start(), m.end()) for m in _CELTIC_COURT_RE.finditer(text))
    return out


_R_ABBR_GATE_RE = re.compile(r"(?:R\.|S\.)[ \u00a0]?(?:Civ|Crim|App|Evid|Bankr|Jud|Prof|Ct)\.|Civ\.?[ \u00a0]?R\.")
_COUNTY_KEYS = ("County", "Parish", "COUNTY", "PARISH")
_COURT_RULE_KEYS = ("Supreme", "Superior", "Local")


def legal_ref_spans_en(text: str, jurisdictions: frozenset, given: frozenset = frozenset(),
                       fold: Callable[[str], str] = str.lower) -> list[tuple[int, int]]:
    """The spans of rules 1 to 6 of this module. ``given``: strong given names of the lexicon (folded with
    ``fold``)."""
    out: list[tuple[int, int]] = (_treaty_spans(text) + _court_spans(text) + _eu_ref_spans(text) + _echr_spans(text)
                                  + _eu_body_spans(text) + _court_building_spans(text))
    if "ounty" in text or "OUNTY" in text or "arish" in text or "ARISH" in text:
        c = _Ctx(text, jurisdictions, given, fold)
        for m in _at_keys(text, _COUNTY_KEYS, _COUNTY_KW_RE):
            sp = _caps_county(c, m.start(), m.end()) if m.group().isupper() else _mixed_county(c, m.start(), m.end())
            if sp is not None:
                out.append(sp)
        for m in _at_keys(text, _COUNTY_KEYS, _COUNTY_OF_RE):
            sp = _county_of(c, m)
            if sp is not None:
                out.append(sp)
    if "Rule" in text:
        for m in _at_keys(text, ("Rule",), _RULE_NAME_RE):
            out.append((_rule_prefix(text, m.start(), jurisdictions), m.end()))
        for m in _at_keys(text, _COURT_RULE_KEYS, _COURT_RULE_RE):
            out.append((_rule_prefix(text, m.start(), jurisdictions), m.end()))
    if ("C.P.L.R." in text or "R.C.P." in text or "CPLR" in text or "CPR" in text or "FPR" in text
            or "CrimPR" in text or _R_ABBR_GATE_RE.search(text)):
        out.extend((m.start(), m.end()) for m in _RULE_ABBR_RE.finditer(text))
    return out
