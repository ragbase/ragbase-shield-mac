"""English model finds that are law, not names (0.4.5 round 2, group "precis"). Précis mode, English texts only.

The model of Précis mode (``engine/ner.py``) sometimes reads a procedural role word, a word of a court name or a
rule citation as a company or a person: "the Respondents", "Upper Tribunal (Lands Chamber)", "rule 3.4 of the
Civil Procedure Rules". Once a find is an entity, the dictionary step masks it everywhere in the dossier, also
inside court names that the rules protect. This module holds the three checks the masker runs on English text
only (two small hooks in ``masker.py``, both under ``lang == "en"``), so a French text never reaches it and the
French output stays byte for byte the same.

1. ``role_label``: a procedural role label is a role, never a party name. The role nouns come from the public
   rules of procedure: Civil Procedure Rules (England and Wales: claimant, defendant, Part 20 claimant, appellant,
   respondent, applicant, interested party, judgment creditor and debtor), Family Procedure Rules 2010
   (applicant, respondent, intervener), Rules of the Court of Session and Ordinary Cause Rules (Scotland:
   pursuer, defender, petitioner, respondent, reclaimer, minuter, noter, compearer, complainer, accused), Rules of
   the Court of Judicature (Northern Ireland) and Rules of the Superior Courts (Ireland: plaintiff, defendant,
   notice party), Federal Rules of Civil Procedure and state rules (United States: plaintiff, defendant,
   petitioner, respondent, appellant, appellee, movant, intervenor, cross-claimant, counter-defendant, third-party
   plaintiff, relator, garnishee). The label may carry "the", an ordinal ("First", "2nd"), "Joint", "Additional",
   "Part 20", "Co-", a plural, a possessive, capitals, and a second role joined by "and" ("the Defenders and
   Counterclaimants").
2. ``legal_spans``: court names and rule citations that the protected intervals do not cover yet: a court or
   tribunal followed by its chamber, division or list in brackets ("First-tier Tribunal (Tax Chamber)", "High
   Court (Chancery Division)"; source: the chamber names of the Tribunals, Courts and Enforcement Act 2007 and the
   divisions of the Senior Courts Act 1981, s. 5), and rule citations ("rule 3.4(2)(a) of the Civil Procedure
   Rules 1998", "CPR 36.17", "r. 44.2", "PD 57AD", "Order 84 rule 21 of the Rules of the Superior Courts", "RCS
   58.3", "OCR 33.22", "Fed. R. Civ. P. 12(b)(6)", "Tex. R. Civ. P. 190.3", "Rule 56 of the Federal Rules of Civil
   Procedure", "Ohio Rule of Civil Procedure 26"). A model find that overlaps one is dropped.
3. ``court_words_only``: a model find made only of the public words of court and tribunal names ("Family",
   "Chamber", "Lands Chamber", "Chancery Division"; HMCTS court and tribunal names, the Scottish, Northern Irish,
   Irish and US court structures) is a piece of a court name, not a private name. A model name that runs over a
   line break loses a line made only of such words ("Associate | Family" above the firm's name).
4. ``cut_post_nominals``: the post-nominal letters of the professional bodies after a name ("MRICS", "CEng
   MIStructE", "KC", "CPA") are a qualification, not part of the name: a model name ends before them.

``model_entity_in_legal_text`` is the dictionary side: a match of a name that only the model found (entity or
pending find of source "ner") is not masked inside a protected interval or a legal span, and a match that is a
role label is not masked. Names found by the rules or registered by the user keep the old behaviour.

All examples here and in the tests are invented. No regular expression can blow up: every repeat is bounded.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

__all__ = ["role_label", "legal_spans", "court_words_only", "cut_court_lines", "cut_post_nominals", "drop_model_find",
           "cut_division_lead",
           "model_entity_in_legal_text", "model_source", "filter_model_cands"]

# ---------------------------------------------------------------------------
# 1. Procedural role labels
# ---------------------------------------------------------------------------

_ROLE_NOUNS = (
    r"claimants?|defendants?|pursuers?|defenders?|petitioners?|respondents?|applicants?|appellants?|appellees?|"
    r"plaintiffs?|reclaimers?|minuters?|noters?|compearers?|complainers?|complainants?|accused|interveners?|"
    r"intervenors?|movants?|non-?movants?|relators?|garnishees?|"
    r"(?:counter|cross)[\- ]?(?:claimants?|defendants?|petitioners?|respondents?|appellants?|appellees?|"
    r"plaintiffs?|pursuers?|defenders?)|counterclaimants?|counterclaim[\- ](?:plaintiffs?|defendants?)|"
    r"(?:third|fourth|fifth)[\- ]part(?:y|ies)(?:[\- ](?:claimants?|defendants?|plaintiffs?|respondents?))?|"
    r"(?:interested|notice|intervening)[ ]part(?:y|ies)|real[ ]part(?:y|ies)[ ]in[ ]interest|"
    r"judgment[ ](?:creditors?|debtors?)|petitioning[ ]creditors?|"
    # criminal cases: the sides of a trial (CrimPR: "the prosecution", "the defence"; Scotland: the procurator fiscal)
    r"prosecution|prosecutors?|procurators?[ ]fiscal|defen[cs]e|"
    # insolvency office-holders, as the Insolvency (England and Wales) Rules 2016 name them in applications
    r"liquidators?|provisional[ ]liquidators?|administrators?|administrative[ ]receivers?|receivers?|"
    r"official[ ]receiver|office-holders?|trustees?[ ]in[ ]bankruptcy|nominees?|supervisors?"
)
# 0.4.6 (F2/F3): ERISA/QDRO, probate, trust, lease, and commercial contract party role labels (checked in
# drop_model_find, kept separate from procedural role_label()).
_CONTRACT_ROLE_NOUNS = (
    r"alternate[ ]payees?|plan[ ]participants?|plan[ ]administrators?|beneficiar(?:y|ies)|testators?|testatrix|"
    r"decedents?|settlors?|grantors?|grantees?|trustors?|trustees?|executors?|executrix|guardians?|"
    r"conservators?|personal[ ]representatives?|landlords?|tenants?|lessors?|lessees?|guarantors?|"
    r"borrowers?|lenders?|mortgagors?|mortgagees?|licensors?|licensees?|assignors?|assignees?|buyers?|sellers?|"
    r"purchasers?|vendors?"
)
_ORDINAL = (r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,2}(?:st|nd|rd|th)|"
            r"joint|additional|proposed|named|original|part[ ]20|co-|co[ ])")
# a role "in" or "to" the counterclaim ("Defendant-in-Counterclaim", "Respondent to the Counterclaim": US and
# Irish pleadings name the parties of a counterclaim this way)
_COUNTER_TAIL = r"(?:[\- ](?:in|to)[\- ](?:the[\- ])?counter-?claim)?"
_ROLE_ONE = r"(?:" + _ORDINAL + r"[ ]?){0,2}(?:" + _ROLE_NOUNS + r")" + _COUNTER_TAIL
# two roles of one party are joined by "and", "&", "/", a comma or a hyphen ("Plaintiff-Appellee",
# "Defendant/Respondent": the US appellate captions write the trial role and the appeal role this way)
_ROLE_RE = re.compile(
    r"(?i)(?:the[ ]+)?" + _ROLE_ONE + r"(?:['’]s?)?"
    r"(?:(?:[ ]*(?:,|and|&|/)[ ]*|-)(?:the[ ]+)?" + _ROLE_ONE + r"(?:['’]s?)?){0,2}"
)
_CONTRACT_ROLE_ONE = r"(?:" + _ORDINAL + r"[ ]?){0,2}(?:" + _CONTRACT_ROLE_NOUNS + r")"
_CONTRACT_ROLE_RE = re.compile(
    r"(?i)(?:the[ ]+)?" + _CONTRACT_ROLE_ONE + r"(?:['’]s?)?"
    r"(?:(?:[ ]*(?:,|and|&|/)[ ]*|-)(?:the[ ]+)?" + _CONTRACT_ROLE_ONE + r"(?:['’]s?)?){0,2}"
)
_SPACES_RE = re.compile(r"\s+")


def role_label(surface: str) -> bool:
    """True when ``surface`` is a procedural role label and nothing else ("the Pursuers", "SECOND RESPONDENT",
    "Defendants'", "the Defenders and Counterclaimants")."""
    s = _SPACES_RE.sub(" ", surface.strip().strip("\"“”'‘’()[],.;:")).strip()
    if not s or len(s) > 80:
        return False
    return _ROLE_RE.fullmatch(s) is not None


def contract_role_label(surface: str) -> bool:
    """0.4.6 (F2/F3): True when ``surface`` is a contract, lease, probate, or ERISA party role label."""
    s = _SPACES_RE.sub(" ", surface.strip().strip("\"“”'‘’()[],.;:")).strip()
    if not s or len(s) > 80:
        return False
    return _CONTRACT_ROLE_RE.fullmatch(s) is not None


# ---------------------------------------------------------------------------
# 2. Court names with a chamber or division, rule citations
# ---------------------------------------------------------------------------

_CAP = r"[A-Z][\w'’\-]*"
# The title of a rule book or of a statutory instrument: capital words, small joining words and a bracket part
# ("Tribunal Procedure (First-tier Tribunal) (Property Chamber) Rules 2013", "Conduct of Employment Agencies and
# Employment Businesses Regulations 2003", "Rules of the Court of Judicature (Northern Ireland) 1980"). Source: the
# titles of UK statutory instruments (legislation.gov.uk) and of the rule books.
_TITLE_WORD = r"(?:" + _CAP + r"|\([^()\n]{1,60}\)|of|and|the|for|in|on|to|with|&)"
_RULES_TITLE = (r"(?:" + _TITLE_WORD + r"[  ]){0,12}(?:Rules|Rule|Regulations|Practice[  ]Directions?)"
                r"(?:[  ]of[  ](?:the[  ])?" + _CAP + r"(?:[  ](?:(?:of|and|the)[  ])?" + _CAP + r"){0,4})?"
                r"(?:[  ]\([^()\n]{1,60}\))?(?:[  ](?:19|20)\d{2})?")
_COURT_PART_RE = re.compile(
    r"(?<![\w])(?:Court|Courts|Tribunal|COURT|TRIBUNAL)[  ]?\([  ]?"
    r"(?:" + _CAP + r"|and|of|the|&|,)(?:[  ,]{1,2}(?:" + _CAP + r"|and|of|the|&)){0,8}[  ]"
    r"(?:Chamber|Division|List|Court|Courts|CHAMBER|DIVISION|LIST)[  ]?\)"
)
_NUM = r"\d{1,3}[A-Z]{0,2}(?:[.\-]\d{1,3}[A-Z]{0,2}){0,3}(?:\([0-9a-zA-Z]{1,4}\)){0,4}"
# the US rule books number up to four digits ("CPLR 3212", "Pa.R.C.P. 1035.2", "Bankruptcy Rule 2004"); only the
# short and Bluebook forms of a rule book take them, so "Order 1234" of a shop stays ordinary text
_NUM4 = r"\d{1,4}[A-Z]{0,2}(?:[.\-]\d{1,4}[A-Z]{0,2}){0,3}(?:\([0-9a-zA-Z]{1,4}\)){0,4}"
_RULE_CITE_RE = re.compile(
    # "rule 3.4(2)(a)", "rules 44.2 to 44.4", "r. 44.2", "rr. 3 and 4", "Order 84 rule 21", "O. 19 r. 28",
    # "Part 36", "paragraph 4 of Practice Direction 57AD", then "of the <Title> Rules (year)"
    # "regulation 4 of the ... Regulations 2012", "reg. 4", "Ord. 53" (UK statutory instruments, RSC Ireland)
    r"(?<![\w])(?:(?:[Rr]ules?|[Rr]r?\.|[Rr]egulations?|[Rr]egs?\.|[Oo]rder|O\.|Ord\.|Part|PD|Practice[  ]Direction)"
    r"[  ]?" + _NUM
    + r"(?:[  ](?:to|and|-|–)[  ]" + _NUM + r")?"
    r"(?:,?[  ](?:[Rr]ule|[Rr]\.)[  ]?" + _NUM + r")?"
    r"(?:,?[  ]of[  ](?:the[  ])?" + _RULES_TITLE + r")?"
    # short forms of the rule books, with or without the year: "CPR 36.17", "CPR r. 3.4", "FPR 2010 r 9.15",
    # "RSC O. 84", "RCS 58.3", "OCR 33.22"; US: "F.R.C.P. 26(b)(1)", "CPLR 3212", "N.Y. C.P.L.R. 3212(b)", local
    # rules of the district courts "LR 56.1", "L.R. 7.1"
    r"|(?:CPR|FPR|RSC|RCS|OCR|CrimPR|FRCP|FRAP|FRE|CPLR|C\.P\.L\.R\.|F\.R\.C\.P\.|F\.R\.A\.P\.|F\.R\.E\.|L\.?R\.?)"
    r"(?:[  ](?:19|20)\d{2})?[  ](?:(?:r|rr|O|Ord|Order|PD)\.?[  ]?)?" + _NUM4 +
    # US rule books (Bluebook forms): "Fed. R. Civ. P. 12(b)(6)", "Tex. R. Civ. P. 190.3", "Fed. R. Evid. 702",
    # "Cal. R. Ct. 8.204", "Pa. R.C.P. 1035.2", "Pa.R.A.P. 1925(b)", "Sup. Ct. R. 10"
    r"|(?:[A-Z][a-z]{1,6}\.[  ]?){1,2}R\.[  ]?(?:(?:Civ|Crim|App|Evid|Bankr|Ct|Juv|Fam|Prof|Cond)\.(?:[  ]?P\.)?"
    r"|C\.[  ]?P\.|A\.[  ]?P\.|Crim\.[  ]?P\.|E\.)[  ]?(?:No\.[  ])?" + _NUM4 +
    r"|Sup\.[  ]Ct\.[  ]R\.[  ]" + _NUM4 +
    # "Rule 56 of the Federal Rules of Civil Procedure", "Texas Rule of Civil Procedure 190.3"
    r"|(?:(?:[A-Z][a-z]+[  ]){1,3})?Rules?[  ]of[  ](?:Civil|Criminal|Appellate|Bankruptcy|Family|Juvenile)"
    r"[  ]Procedure(?:[  ]" + _NUM + r")?"
    # the rule books named after their court: "Rules of the Court of Session", "Rules of the Superior Courts",
    # "Rules of the Court of Judicature (Northern Ireland) 1980", "Rules of the Supreme Court"
    r"|Rules[  ]of[  ]the[  ](?:" + _CAP + r"[  ]){0,3}(?:Court|Courts)(?:[  ]of[  ]" + _CAP + r"(?:[  ]" + _CAP
    + r"){0,2})?(?:[  ]\([^()\n]{1,60}\))?(?:[  ](?:19|20)\d{2})?"
    # Scottish rules of court are made by Act of Sederunt (civil) or Act of Adjournal (criminal):
    # "Act of Sederunt (Sheriff Court Rules) 2025"
    r"|Act[  ]of[  ](?:Sederunt|Adjournal)(?:[  ]\([^()\n]{1,120}\))?(?:[  ](?:19|20)\d{2})?"
    r")(?![\w])"
)


def legal_spans(text: str) -> list[tuple[int, int]]:
    """Court names with their chamber, division or list in brackets, and rule citations: ``[(start, end)]``."""
    if not text:
        return []
    out = [(m.start(), m.end()) for m in _COURT_PART_RE.finditer(text)]
    out += [(m.start(), m.end()) for m in _RULE_CITE_RE.finditer(text)]
    out.sort()
    return out


# ---------------------------------------------------------------------------
# 3. Words of court and tribunal names
# ---------------------------------------------------------------------------

# HMCTS court and tribunal names (courts, tribunals, the chambers of the First-tier and Upper Tribunals, the
# divisions and lists of the High Court), the Scottish courts (Court of Session, High Court of Justiciary, Sheriff
# Court, Sheriff Appeal Court, Justice of the Peace Court), Northern Ireland and Ireland (Court of Judicature,
# District, Circuit, High, Court of Appeal, Supreme Court) and the US court structure (District, Circuit,
# Superior, Supreme, Probate, Surrogate's, Chancery, Common Pleas, Bankruptcy, Claims, Tax).
# The High Court of England and Wales: King's Bench (Queen's Bench before 2022), Chancery and Family Divisions, the
# Business and Property Courts (Commercial, Admiralty, Mercantile, Technology and Construction, Patents,
# Intellectual Property Enterprise, Insolvency and Companies, Financial List, Competition List), the Court of Appeal
# (Civil and Criminal Divisions). Tribunals: the First-tier Tribunal chambers (General Regulatory, Health, Education
# and Social Care, Immigration and Asylum, Property, Social Entitlement, Tax, War Pensions and Armed Forces
# Compensation), the Upper Tribunal chambers (Administrative Appeals, Immigration and Asylum, Lands, Tax and
# Chancery), the Employment and Employment Appeal Tribunals, the Mental Health Review Tribunal (Wales). Scotland:
# Court of Session (Outer and Inner House), High Court of Justiciary, Sheriff Court, Sheriff Appeal Court, Justice
# of the Peace Court. Northern Ireland and Ireland: Court of Judicature, High, Circuit and District Courts, Court of
# Appeal, Supreme Court. United States: District, Circuit, Superior, Supreme, Probate, Surrogate's, Orphans',
# Chancery, Common Pleas, Bankruptcy, Claims, Tax, Juvenile, Youth courts.
#
# Two sets. ``_COURT_WORDS`` are words that, alone, name a court, a court division or its list: a model find made
# only of them is a piece of a court name. ``_COURT_WORDS_WITH_HEAD`` are ordinary words that are also words of
# court names ("Health", "Land", "Business", "Common"): they count only when the find also holds a head word
# (``_COURT_HEADS``: court, tribunal, chamber, division, list, bench), or for "Outer House" and "Inner House".
_COURT_WORDS = frozenset("""
court courts tribunal tribunals chamber chambers division divisions list lists bench
family chancery commercial admiralty property lands tax immigration asylum employment social entitlement
general regulatory administrative appeal appeals upper first-tier crown county magistrates magistrates' sheriff session
justiciary supreme superior district circuit probate surrogate surrogate's insolvency planning judicature
bankruptcy juvenile coroner's coroners high king's queen's civil criminal patents companies mercantile youth
orphans' orphans pleas claims and of the for
""".split())
_COURT_WORDS_WITH_HEAD = frozenset("""
house business health care land federal common financial technology construction protection competition housing
mental education war pensions armed forces compensation intellectual enterprise outer inner review
""".split())
_COURT_HEADS = frozenset(("court", "courts", "tribunal", "tribunals", "chamber", "chambers", "division",
                          "divisions", "list", "lists", "bench", "pleas"))
_FUNCTION_WORDS = frozenset(("and", "of", "the", "for"))
_STRICT_COURT_HEADS = frozenset(("court", "courts", "tribunal", "tribunals", "chamber", "division", "divisions",
                                 "list", "lists", "bench", "pleas", "claims", "session", "justiciary",
                                 "judicature"))
_WORD_RE = re.compile(r"[^\W\d_][\w'’\-]*")


def court_words_only(surface: str) -> bool:
    """True when every word of ``surface`` is a public word of court and tribunal names ("Family", "Lands
    Chamber", "Chancery Division", "King's Bench", "Outer House", "Technology and Construction Court"). A surface
    with any other word is not."""
    words = [w.lower().replace("’", "'") for w in _WORD_RE.findall(surface)]
    if not words or len(words) > 8 or all(w in _FUNCTION_WORDS for w in words):
        return False
    # Repair of round 2 (law_french B1). A barristers' set is named "<word> Chambers" in the plural ("Chancery House
    # Chambers"); a chamber of a tribunal is singular and a judge sits "in chambers" in lower case. So a capitalised
    # name that ends with "Chambers" is a private body, never a court. And a name of two words or more made of
    # court words only is a court only with a head word ("Tax Chamber", "Chancery Division", "King's Bench"): a
    # trading name of two such words and no head ("<court word> <court word>") stays a name.
    if words[-1] == "chambers" and len(words) > 1 and surface.rstrip()[-8:-7] == "C":
        return False
    if all(w in _COURT_WORDS for w in words):
        return len(words) == 1 or any(w in _STRICT_COURT_HEADS for w in words)
    if not all(w in _COURT_WORDS or w in _COURT_WORDS_WITH_HEAD for w in words):
        return False
    if any(w in _COURT_HEADS for w in words):
        return True
    # the two Houses of the Court of Session
    return [w for w in words if w != "the"] in (["outer", "house"], ["inner", "house"])


# ---------------------------------------------------------------------------
# The two checks the masker calls (English only)
# ---------------------------------------------------------------------------

_NAME_KINDS = ("PERSON", "ORG")


def _overlaps(spans: Sequence[tuple[int, int]], s: int, e: int) -> bool:
    return any(a < e and s < b for a, b in spans)


# The last word of a private body's name: a find that ends with one of them is a name even inside a rule
# citation ("Part 3 of the <name> Academy Trust Regulations": a private rule book keeps its owner masked).
_ORG_HEADS = frozenset("""
scheme trust club fund plan ltd limited llp plc inc llc lp corp corporation company association society bank group
partnership academy foundation charity
""".split())


def _ends_with_org_head(surface: str) -> bool:
    words = _WORD_RE.findall(surface)
    return bool(words) and words[-1].lower().rstrip(".") in _ORG_HEADS


def _overlaps_legal(text: str, s: int, e: int, spans: Sequence[tuple[int, int]]) -> bool:
    return _overlaps(spans, s, e) and not _ends_with_org_head(text[s:e])


# Repair of round 2 (law_french S2). Statutory instruments as legislation.gov.uk and the Irish Statute Book cite
# them: "SI 2016/1024", "S.I. 2016/1024", "SSI 2020/5" (Scotland), "WSI 2018/12" (Wales), "SR 2006/246" and "SR & O
# 1922/80" (Northern Ireland), "S.I. No. 123 of 2019" (Ireland). A model find of ANY kind over such a number is
# dropped: the number is public law, never an account or a reference of the file.
_SI_RE = re.compile(
    r"(?<![\w.])(?:S\.?S\.?I\.?|W\.?S\.?I\.?|S\.?I\.?|S\.?R\.?(?:[  ]?&[  ]?O\.?)?)[  ]?(?:Nos?\.?[  ]?)?"
    r"(?:(?:1[89]|20)\d{2}/\d{1,5}|\d{1,5}[  ]of[  ](?:1[89]|20)\d{2}|\d{1,5}/(?:1[89]|20)\d{2})(?![\w/])")


# One to three capitalised words right before "Chambers" (no article or preposition as the first word).
_SET_BEFORE_RE = re.compile(r"(?<![\w'’\-])(?!(?:The|In|At|To|Of|From|By|For|And|Or|His|Her|Our|Their|My|Your|Its)"
                            r"[  ])(?P<name>(?:[A-Z][\w'’\-]*[  ]){1,3})$")


# 0.4.6 (round 3, lane "ner"): the numbers of EU acts and the European Case Law Identifier as EUR-Lex writes them
# ("Directive 2006/126/EC", "Regulation (EU) 2016/679", "Regulation ( EU ) No 883/2004", "Decision 2011/278/EU",
# "ECLI:EU:C:2026:812"): public law. A model find of any kind over one is dropped (a licence or an identity number
# of the model in "Directive 2006/126/EC on driving licences").
_EU_ACT_RE = re.compile(
    r"(?<![\w/])(?:(?:Directive|Regulation|Decision|Recommendation)s?[  ]*(?:\([  ]*(?:EU|EC|EEC|Euratom|CFSP)[  ]*\)"
    r"[  ]*)?(?:No\.?[  ]*)?\d{1,4}/\d{1,4}(?:/(?:EU|EC|EEC|CE|Euratom|CFSP))?"
    r"|\d{2,4}/\d{1,4}/(?:EU|EC|EEC|CE|Euratom|CFSP)"
    r"|(?:ECLI:)?[A-Z]{2}:[A-Z]{1,6}:\d{4}:\d{1,6}(?:\.\d{1,6})?)(?![\w/])")


def eu_act_spans(text: str) -> list[tuple[int, int]]:
    """Spans of EU act numbers and ECLI identifiers (see :data:`_EU_ACT_RE`)."""
    if "/" not in text and ":" not in text:
        return []
    return [(m.start(), m.end()) for m in _EU_ACT_RE.finditer(text)]


def si_spans(text: str) -> list[tuple[int, int]]:
    """Spans of statutory instrument numbers (see :data:`_SI_RE`)."""
    if "I" not in text and "SR" not in text and "S.R" not in text:
        return []
    return [(m.start(), m.end()) for m in _SI_RE.finditer(text)]


# A public body named with ordinary words: "Workplace Relations Commission", "Residential Tenancies Board",
# "Corporate Enforcement Authority", "Enforcement of Judgments Office", "Director of Public Prosecutions", "Scottish
# Ministers", "Complex Commercial Litigation Division" (the statutory bodies and court divisions of Ireland,
# Northern Ireland, Scotland and the US states are named this way). Every word is an ordinary English word and the
# name holds a head word of a public body. A private body has a name word that is no ordinary word ("Brackley
# Housing Board") or a private head ("... Trust", "... Ltd"): it stays a name.
_PUBLIC_HEADS = frozenset("""
commission commissioner commissioners board authority office ombudsman agency service council inspectorate
regulator executive ministers minister prosecutions prosecutor registry registrar department ministry bureau
committee division panel directorate secretariat assembly parliament
""".split())


def public_body_words(surface: str) -> bool:
    """True when ``surface`` (a model find) is a public body named with ordinary words only (see above)."""
    words = [w.lower().replace("’", "'") for w in _WORD_RE.findall(surface)]
    words = [w for w in words if w not in _FUNCTION_WORDS]
    # the head word opens or closes the name ("Department of ...", "... Commission"); a name that ends with
    # another word ("Crown Office Chambers", a barristers' set) is a private body
    if len(words) < 2 or len(words) > 7 or not (words[0] in _PUBLIC_HEADS or words[-1] in _PUBLIC_HEADS):
        return False
    if _ends_with_org_head(surface):
        return False
    from . import en_cross_guard  # local: en_cross_guard imports locale
    from . import locale as lc

    b = lc.bundle("en")
    for w in words:
        if w in _PUBLIC_HEADS or w in _COURT_WORDS or w in _COURT_WORDS_WITH_HEAD:
            continue
        if w in b.all_first_names and w not in b.vocab and w not in b.common_words:
            return False
        if not (w in b.vocab or w in b.common_words or w in b.legal_terms or en_cross_guard.dictionary_word(w)):
            return False
    return True


# 0.4.6 (round 3, lane "ner"): the formations of the European Court of Human Rights as its judgments name them
# ("the Grand Chamber", "the First Section", "a Chamber of the Second Section", "the plenary Court", "a Committee
# of three judges"): parts of a court, never a private name.
_FORMATION_RE = re.compile(
    r"(?i)(?:the[ ]+|a[ ]+)?(?:grand[ ]+chamber|plenary(?:[ ]+court)?|"
    r"(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)[ ]+section|"
    r"chamber(?:[ ]+of[ ]+the[ ]+(?:first|second|third|fourth|fifth)[ ]+section)?|"
    r"committee[ ]+of[ ]+(?:three|five|seven)[ ]+judges)")
# an acronym defined in brackets right after a name ("Employment Appeal Tribunal (“EAT”)")
_DEF_OPEN_RE = re.compile(r"[(\[][ ]*[“\"'‘]?[ ]*$")


def court_formation(surface: str) -> bool:
    """True when ``surface`` names a formation of a court (see ``_FORMATION_RE``)."""
    s = _SPACES_RE.sub(" ", surface.strip().strip("\"“”'‘’()[],.;:")).strip()
    return bool(s) and len(s) <= 60 and _FORMATION_RE.fullmatch(s) is not None


def court_acronym(text: str, s: int, e: int) -> bool:
    """True when ``text[s:e]`` is the acronym of a court or tribunal name defined right before it in brackets:
    the acronym is the initials of court words ("Employment Appeal Tribunal (“EAT”)", "Upper Tribunal (“UT”)")."""
    surface = text[s:e]
    if not (2 <= len(surface) <= 8 and surface.isalpha() and surface.isupper()):
        return False
    m = _DEF_OPEN_RE.search(text, max(0, s - 6), s)
    if m is None:
        return False
    words = _WORD_RE.findall(text[max(0, m.start() - 100):m.start()])[-8:]
    for k in range(len(words), 0, -1):
        tail = words[-k:]
        initials = "".join(w[0].upper() for w in tail if w.lower() not in _FUNCTION_WORDS)
        if initials == surface and court_words_only(" ".join(tail)):
            return True
    return False


# 0.4.6 (round 3, lane "ner"): the bodies of the European Union ("European Commission", "European Medicines
# Agency", "Directorate-General for Competition", "DG MOVE") and the courts and public bodies of the Member States
# named in their own language ("Consiglio di Stato", "Amtsgericht Düsseldorf", "Wojewódzki Sąd Administracyjny",
# "Kúria", "Sociale Verzekeringsbank"), as EUR-Lex texts name them: public bodies and courts, never a private name.
# Head words from the court structures of the Member States (e-Justice portal "Ordinary courts" pages) and the EU
# institutions and agencies (europa.eu "Institutions and bodies").
#
# Review fix (N13). A body word must be the HEAD of the name, not any word of it: a private firm whose name holds
# such a word ("<surname> Conseil", "Banque <x> Sud", "AMT <x>", "Amt <x> Consulting") is a name and stays masked.
# - EU bodies: after "European" or "EU", a head that only a public body carries (commission, parliament, council,
#   agency, authority...) ends the name. A head that private firms carry too (bank, fund, office, centre, institute,
#   foundation, service) counts only with the words of the official names (europa.eu "Institutions and bodies":
#   European Central Bank, European Investment Fund, European Patent Office...).
# - "DG" is the Commission's short form only in capitals and before the code of one of its departments
#   (``_DG_CODES``: "DG COMP") or "for", and never when the name ends with a legal form or a private head word
#   ("DG <NAME> LIMITED" in a contract written in capitals); "Directorate-General" is spelled out.
# - Member State bodies: a word that only names a court or a public body in its language (``_MS_BODY_WORDS``)
#   counts anywhere in the name; a word that is also an ordinary word, a short word or part of trading names
#   (``_MS_WEAK_WORDS``) counts only as the first word before a small joining word of its language ("Cour de ...",
#   "Hof van ...", "Amt für ..."), next to a second body word ("Tribunal Supremo", "Hoge Raad"), or as the first
#   word of a name whose other words are no English words and no first names ("Tribunal Constitucional").
# - A name that ends with a legal form or a private head word ("... GmbH", "... Ltd", "... Group") is never a
#   public body here.
_EU_PUBLIC_HEADS = (r"commission|parliament|council|union|agency|authority|ombudsman|court|board|committee|"
                    r"data[ ]protection[ ]supervisor|economic[ ]area|public[ ]prosecutor's[ ]office|"
                    r"court[ ]of[ ](?:justice|auditors|human[ ]rights)|committee[ ]of[ ]the[ ]regions|"
                    r"stability[ ]mechanism|external[ ]action[ ]service")
_EU_NAMED_BODIES = (
    r"(?:central|investment)[ ]bank|bank[ ]for[ ]reconstruction[ ]and[ ]development|"
    r"(?:investment|social|regional[ ]development|agricultural(?:[ ]guarantee)?|monetary|solidarity|defence|"
    r"development|globalisation[ ]adjustment|maritime(?:,|[ ]and)?[ ]fisheries(?:[ ]and[ ]aquaculture)?)[ ]fund"
    r"(?:[ ]plus|[ ]for[ ]rural[ ]development)?|"
    r"(?:patent|anti-fraud|asylum[ ]support|personnel[ ]selection|police|publications|"
    r"(?:union[ ])?intellectual[ ]property|union[ ]publications)[ ]office|"
    r"cent(?:re|er)[ ]for[ ](?:disease[ ]prevention[ ]and[ ]control|the[ ]development[ ]of[ ]vocational[ ]training|"
    r"medium-range[ ]weather[ ]forecasts)|monitoring[ ]cent(?:re|er)[ ](?:for|on)[ ][\w ,]{3,40}|"
    r"institute[ ](?:for[ ]gender[ ]equality|of[ ]innovation[ ]and[ ]technology)|university[ ]institute|"
    r"training[ ]foundation|foundation[ ]for[ ]the[ ]improvement[ ]of[ ]living[ ]and[ ]working[ ]conditions")
_EU_BODY_RE = re.compile(
    r"(?i)^(?:the[ ]+)?(?:european|eu)[ ](?:(?:[\w'’\-]+[ ]){0,6}(?:" + _EU_PUBLIC_HEADS + r")|" + _EU_NAMED_BODIES
    + r")(?:[ ]\(.{0,20})?$")
_DG_RE = re.compile(r"^(?:[Tt]he[ ]+)?(?:[Dd]irectorate[- ][Gg]eneral(?![\w])|DIRECTORATE[- ]GENERAL(?![\w]))")
# "DG" and the short code of a department of the European Commission (the codes of the Commission's own list of
# departments, and the codes of departments that older legal texts name), or "DG for ...". Any other word in
# capitals after "DG" is a name: party names of contracts are often written in capitals ("DG <NAME> LIMITED").
_DG_CODES = frozenset("""
AGRI BUDG CLIMA CNECT COMM COMP DEFIS DGT DIGIT EAC ECFIN ECHO EMPL ENER ENEST ENV ESTAT FISMA GROW HERA HOME HR
IAS INTPA JRC JUST MARE MENA MOVE NEAR REFORM REGIO RTD SANTE SCIC SG SJ TAXUD TRADE
AIDCO DEV DEVCO ELARG ENTR INFSO JLS MARKT RELEX SANCO TREN
""".split())
_DG_SHORT_RE = re.compile(r"^(?:[Tt]he[ ]+)?DG[ ](?:(?P<code>[A-Z]{2,6})(?![\w])|for[ ])")


def _dg_short(s: str) -> bool:
    m = _DG_SHORT_RE.search(s)
    return m is not None and (m.group("code") is None or m.group("code") in _DG_CODES)


_MS_BODY_WORDS = frozenset("""
sąd sądu sądowy trybunał tribunale tribunalul tribunalului consiglio gericht amtsgericht
landgericht oberlandesgericht bundesgericht bundesgerichtshof bundesfinanzhof bundesverwaltungsgericht
verwaltungsgericht finanzgericht arbeitsgericht sozialgericht verfassungsgerichtshof rechtbank gerechtshof
juzgado audiencia sodišče bíróság törvényszék kúria cégbírósága teismas
hallinto-oikeus tingsrätt hovrätt förvaltningsrätt kammarrätt højesteret landsret byret areios
symvoulio dikastirio judecătoria vrhovni ustavni nejvyšší najvyšší správní
verzekeringsbank belastingdienst ministero ministerio ministère ministerstwo bundesamt bundesagentur
ufficio urząd hivatal
tribiwnlys llys llysoedd cúirt cuirt chúirt chuirt binse ard-chúirt ard-chuirt
""".split())
_MS_WEAK_WORDS = frozenset("""
tribunal corte conseil cour hof raad soud súd sud suda tiesa kohus oikeus korkein domstol supremo supremă curtea
curte hoge amt agentur agencia agenzia
""".split())
# the small joining words after the head of a court or public body name in the languages of the Member States
_MS_JOIN_WORDS = frozenset("""
de du des di del della delle dei degli dello do da dos das van voor der für pentru za u v w na
""".split())
# legal forms of the Member States as they are written after a company name (the forms of the EU company-law
# directive 2017/1132, annexes I and II, and their usual short forms)
_MS_LEGAL_FORM_RE = re.compile(
    r"(?:^|[ ,])(?:GmbH|gGmbH|mbH|AG|KG|KGaA|OHG|UG|SE|S\.?A\.?|S\.?A\.?S\.?|S\.?A\.?R\.?L\.?|S\.à[ ]r\.l\.|S\.?r\.?l\.?|"
    r"S\.?p\.?A\.?|S\.?L\.?U?\.?|B\.?V\.?|N\.?V\.?|AB|Oy|Oyj|A/S|ApS|AS|Kft\.?|Zrt\.?|Nyrt\.?|d\.o\.o\.|d\.d\.|"
    r"s\.r\.o\.|a\.s\.|sp\.[ ]z[ ]o\.o\.|S\.A\.|OOD|EOOD|AD|UAB|OÜ|SIA|EPE|Lda\.?|ULC|DAC|CLG)\.?$")


def _private_tail(surface: str) -> bool:
    """True when the name ends with a legal form or a head word of private bodies."""
    return _ends_with_org_head(surface) or _MS_LEGAL_FORM_RE.search(surface.rstrip(" ,.;:)")) is not None \
        or _MS_LEGAL_FORM_RE.search(surface.rstrip(" ,;:)")) is not None


def _member_state_body(s: str) -> bool:
    raw = _WORD_RE.findall(s)
    words = [w.lower() for w in raw]
    if not words or len(words) > 10:
        return False
    strong = [w in _MS_BODY_WORDS for w in words]
    weak = [w in _MS_WEAK_WORDS and not (raw[i].isupper() and not s.isupper()) for i, w in enumerate(words)]
    if any(strong):
        return True
    if not any(weak):
        return False
    if sum(weak) >= 2:
        return True  # "Tribunal Supremo", "Hoge Raad", "Corte Suprema" needs its second word in a list
    first = 1 if words[0] in ("the", "le", "la", "il", "el", "het", "de", "das", "der", "die") and len(words) > 1 else 0
    if not weak[first] or len(words) - first < 2:
        return False
    if words[first + 1] in _MS_JOIN_WORDS or s[s.lower().find(words[first]) + len(words[first]):][:3] in (" d'", " d’"):
        return True
    # the first word is the head and no other word is an English word or a first name ("Tribunal Constitucional")
    from . import en_cross_guard  # local: en_cross_guard imports locale
    from . import locale as lc

    b = lc.bundle("en")
    for w in words[first + 1:]:
        if w in b.vocab or w in b.common_words or w in b.all_first_names or w in b.surname_role \
                or w in b.org_generic or en_cross_guard.dictionary_word(w):
            return False
    return True


def public_or_court_body(surface: str) -> bool:
    """True when ``surface`` (a model name find) is a body of the European Union or a court or public body of a
    Member State named in its own language (see above). The body word is the head of the name: a private name
    that only holds such a word is not a public body."""
    s = _SPACES_RE.sub(" ", surface.strip())
    if not s:
        return False
    if "," in s:  # "European Commission, Directorate-General for Competition": every part is a body
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return len(parts) >= 2 and all(public_or_court_body(p) for p in parts)
    if _EU_BODY_RE.search(s) or _DG_RE.search(s):
        return True
    if _private_tail(s):
        return False  # before the short form "DG": "DG <NAME> LIMITED" is a company
    return _dg_short(s) or _member_state_body(s)


# 0.4.6 (round 3): a model name find that is only the name of a legal document ("Codicil", "Schedule") or that
# opens with a division of a statute or of a document and its number ("Subchapter V", "Chapter 11", "Title VII")
_DOC_WORDS = frozenset("""
codicil deed affidavit schedule annex annexe exhibit appendix memorandum agreement contract lease addendum recital
recitals indenture testament conveyance declaration
""".split())
_DIVISION_RE = re.compile(r"(?i)(?:sub)?(?:chapter|title|part|section|article|schedule|rule|regulation|paragraph|"
                          r"clause|division|subpart|subparagraph|subsection)s?[ \u00a0]+(?:[IVXLCDM]+|\d+[A-Za-z]?)\b")


def document_or_division(surface: str) -> bool:
    """0.4.6: a legal document word alone, or a division of a statute with its number, read as a name. A find
    that opens with a division and goes on with a name first loses the division (``cut_division_lead``)."""
    v = surface.strip(" \t \"'“”‘’()[].,;:")
    if _DIVISION_RE.match(v):
        return True
    return " " not in v and v.lower() in _DOC_WORDS


_LEAD_TOKEN_RE = re.compile(r"[^\s,;:()\[\]\"“”]+")


def cut_division_lead(text: str, s: int, e: int) -> tuple[int, int]:
    """Review fix (N27). A model name that opens with a division of a statute and its number and then holds a
    name ("Chapter 11 Trustee <first name> <surname>") starts at the name: the division and the ordinary words
    after it (a role, "of", a number) are law, the name is not. The name starts at the first capitalised word
    after the division that is no ordinary English word. Without such a word the find is left as it is, and
    ``document_or_division`` drops it whole. Returns ``(start, end)``."""
    lead = len(text[s:e]) - len(text[s:e].lstrip(" \t \"'“”‘’()["))
    m = _DIVISION_RE.match(text, s + lead, e)
    if m is None or m.end() >= e:
        return s, e
    from . import en_cross_guard  # local: en_cross_guard imports locale
    from . import locale as lc

    b = lc.bundle("en")
    for tok in _LEAD_TOKEN_RE.finditer(text, m.end(), e):
        w = tok.group().strip("'’.-")
        low = w.lower().replace("’", "'")
        if not w or not w[0].isupper() or not w.replace("-", "").replace("'", "").isalpha():
            continue
        if low in b.stopwords or low in b.roles or low in b.legal_terms or low in _COURT_WORDS \
                or low in _COURT_WORDS_WITH_HEAD or role_label(w) or _DIVISION_RE.match(text, tok.start(), e):
            continue
        if (low in b.vocab or low in b.common_words or en_cross_guard.dictionary_word(low)) \
                and low not in b.all_first_names:
            continue
        return tok.start(), e
    return s, e


_COURTESY_BEFORE_RE = re.compile(
    r"(?i)(?<![\w])(?:mr|mrs|ms|mx|miss|dr|prof|professor|sir|dame|lord|lady|judge|justice|hon|rev|capt|col|gen|sgt|lt)\.?[ \u00a0]+\Z"
)
_PLAIN_ALPHA_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
_COURT_BUILDING_START_RE = re.compile(
    r"^(?:(?:The[ \u00a0]+)?Rolls[ \u00a0]+Buildings?|"
    r"(?:The[ \u00a0]+)?Royal[ \u00a0]+Courts[ \u00a0]+of[ \u00a0]+Justice|"
    r"(?:The[ \u00a0]+)?Old[ \u00a0]+Bailey|"
    r"(?:The[ \u00a0]+)?Central[ \u00a0]+Criminal[ \u00a0]+Court|"
    r"Parliament[ \u00a0]+House|"
    r"(?:The[ \u00a0]+)?Four[ \u00a0]+Courts|"
    r"(?:The[ \u00a0]+)?Criminal[ \u00a0]+Courts[ \u00a0]+of[ \u00a0]+Justice|"
    r"Middlesex[ \u00a0]+Guildhall)(?![\w])"
)


_GREETING_BEFORE_RE = re.compile(
    r"(?i)(?:^|\n)[ \t]*(?:dear|hi|hey|hello|thanks|thank[ \t]+you|regards|kind[ \t]+regards|best[ \t]+regards|"
    r"warm[ \t]+regards|cheers|sincerely|best|yours)[ \t]*[,:]?[ \t]*$"
)


def _plain_english_person(text: str, s: int, e: int) -> bool:
    """0.4.6 (F2/F3): True when a model PERSON find (with no courtesy title before it) consists solely of ordinary
    English dictionary/legal/heading words with ZERO first names, common surname words, or frequent surnames
    ("Alternate Payee", "LEDGER - ARREARS", "Residual Estate", "Plan Participant")."""
    surface = text[s:e].strip(" \t\u00a0\"'“”‘’()[].,;:")
    if not surface or len(surface) > 80:
        return False
    if _COURTESY_BEFORE_RE.search(text, max(0, s - 20), s) or _GREETING_BEFORE_RE.search(text, max(0, s - 28), s):
        return False
    ws = _PLAIN_ALPHA_RE.findall(surface)
    if not ws:
        return False
    # Never drop if any token looks like an uppercase initial ("A. Smith")
    if any(len(w) == 1 and w.isupper() for w in ws):
        return False
    from . import en_cross_guard as cg  # local: en_cross_guard imports locale
    from . import en_orgs
    from . import locale as lc

    # Single-word contract role terms ("Holder", "Seller", "Buyer") are deferred to Masker._en_contract_word,
    # which drops them unless they match a real person's surname in the text ("Daniel Holder" -> "Later Holder").
    if len(ws) == 1 and ws[0].lower() in en_orgs.CONTRACT_TERMS:
        return False

    b = lc.bundle("en")
    for w in ws:
        low = w.lower().replace("’", "'")
        if low in b.all_first_names or low in b.common_words or low in b.surname_role:
            return False
        if not (cg.dictionary_word(low) or low in b.vocab or low in b.legal_terms or low in b.roles
                or low in b.org_generic or low in b.org_suffixes or low in b.stopwords):
            # Allow hyphenated ordinary words ("Non-Executive", "Co-Trustee")
            parts = [p for p in low.split("-") if p]
            if len(parts) < 2 or not all(
                    (cg.dictionary_word(p) or p in b.vocab or p in b.legal_terms or p in b.roles
                     or p in b.stopwords) and p not in b.all_first_names and p not in b.common_words
                    and p not in b.surname_role for p in parts):
                return False
    return True


def drop_model_find(text: str, s: int, e: int, kind: str, spans: Sequence[tuple[int, int]]) -> bool:
    """True when a model name find (PERSON or ORG) of English text is law, not a name: a role label, a find over
    a court name with its chamber or a rule citation (``spans`` = ``legal_spans(text)``), a name made only of
    court words, a formation of a court, or the acronym of a court defined in brackets. Also drops model ADDRESS
    finds opening with an official named court building (E15)."""
    if kind == "ADDRESS":
        return _COURT_BUILDING_START_RE.match(text[s:e].lstrip(" \t\u00a0\"'“”‘’(")) is not None
    if kind not in _NAME_KINDS:
        return False
    if _overlaps_legal(text, s, e, spans):
        return True
    surface = text[s:e]
    if role_label(surface) or contract_role_label(surface) or court_formation(surface) or court_acronym(text, s, e) \
            or (kind == "ORG" and public_or_court_body(surface)) or document_or_division(surface):
        return True
    if kind == "PERSON" and _plain_english_person(text, s, e):
        return True
    # "the Respondents": the model span may leave "the" outside; the label alone is checked above
    return court_words_only(surface) or public_body_words(surface)


def model_entity_in_legal_text(text: str, s: int, e: int, kind: str, source: str, protected,
                               spans: Sequence[tuple[int, int]]) -> bool:
    """A dictionary match of a name that only the model found (``source`` "ner"): True when it falls inside a
    protected interval or a legal span of the text, or is itself a role label or a court word. ``protected`` is
    the masker's ``IntervalSet`` of the text."""
    if source != "ner" or kind not in _NAME_KINDS:
        return False
    if protected.overlaps(s, e) or _overlaps_legal(text, s, e, spans):
        return True
    surface = text[s:e]
    return role_label(surface) or court_words_only(surface) or public_body_words(surface)


def model_source(d) -> str:
    """"ner" when the dictionary candidate ``d`` comes from a name that only the model found, else ""."""
    ent = getattr(d, "entity", None)
    if ent is not None:
        return "ner" if getattr(ent, "source", "") == "ner" else ""
    pend = getattr(d, "pending", None)
    if pend is not None and getattr(pend, "source", "") == "ner":
        return "ner"
    return ""


def cut_court_lines(text: str, s: int, e: int) -> tuple[int, int]:
    """A model name that runs over a line break and holds, on one side of the break, only court or department
    words ("Associate | Family" on one line, the firm's name on the next) loses that side: the words of a
    department line are not part of the name. Returns the new ``(start, end)``; ``start >= end`` when nothing
    is left."""
    while s < e:
        i = text.find("\n", s, e)
        if i < 0:
            break
        if court_words_only(text[s:i]):
            s = i + 1
            while s < e and text[s].isspace():
                s += 1
            continue
        j = text.rfind("\n", s, e)
        if court_words_only(text[j + 1:e]):
            e = j
            while e > s and text[e - 1].isspace():
                e -= 1
            continue
        break
    return s, e


# Post-nominal letters of the professional bodies, as they publish them (case counts): RICS (AssocRICS, MRICS,
# FRICS), Engineering Council (EngTech, IEng, CEng), IStructE, ICE, IMechE, IET, ICAEW and Chartered Accountants
# Ireland (ACA, FCA), ACCA, CIArb, CILEx, STEP (TEP), CIOB, RTPI, CIPD, the royal medical colleges, RIBA, King's or
# Queen's Counsel, US CPA, CFA, Esq., and the usual degrees. The honours of the Order of the Bath, of St Michael
# and St George, of the British Empire and of the Royal Victorian Order (KCB, CMG, KCMG, KBE, DBE, CBE, OBE, MBE,
# BEM, CVO, LVO, MVO), DL and JP (UK honours system, gov.uk "Order of wear"). The royal medical colleges (FRCR,
# FRCA, FRCOG, FRCPath, FRCGP, MRCGP, FRCOphth, FRCPCH, FRCEM, FFOM), the vets (MRCVS, FRCVS), the Royal Academy of
# Engineering (FREng), tax, insurance, banking and securities bodies (CTA, ACII, FCII, ACIB, MCSI, CAIA), CIMA
# (ACMA, FCMA, CGMA) and CIPFA. Short forms that are also surnames or words ("MA", "BA", "SC", "ATT", "MBA") are
# left out.
_POST_NOMINALS = frozenset("""
AssocRICS MRICS FRICS EngTech IEng CEng MIStructE FIStructE MICE FICE MIMechE FIMechE MIET FIET ACA FCA ACCA FCCA
ACIArb MCIArb FCIArb CILEx FCILEx TEP MCIOB FCIOB MRTPI FRTPI MCIPD FCIPD MRCS FRCS MRCP FRCP MRCPsych FRCPsych
RIBA KC QC CPA CFA Esq ESQ LLM LLB PhD MSc BSc
KCB CMG KCMG KBE DBE CBE OBE MBE BEM CVO LVO MVO DL JP
FRCR FRCA FRCOG FRCPath FRCGP MRCGP FRCOphth FRCPCH FRCEM FFOM MRCVS FRCVS FREng
CTA ACII FCII ACIB MCSI CAIA ACMA FCMA CGMA CIPFA
""".split())
# the last word of a bounded tail ("..., CEng" -> "CEng"); anchored at the end, so each step reads at most 40
# characters (no search over a long run of spaces or commas)
_TAIL_TOKEN_RE = re.compile(r"(?:^|[ ,])([A-Za-z]{2,10})\.?[ ]*\Z")
_NAME_WORD_RE = re.compile(r"[^\W\d_][\w'’\-]*")


def cut_post_nominals(text: str, s: int, e: int) -> tuple[int, int]:
    """A model name that ends with post-nominal letters ("... MRICS", "..., CEng MIStructE", "..., CPA") ends
    before them: the letters are a qualification, not part of the name. A name in capitals is left whole ("PAUL
    CPA" may be a surname), and so is a name that would keep fewer than two words. Returns ``(start, end)``."""
    surface = text[s:e]
    if surface.isupper():
        return s, e
    new_e = e
    for _ in range(4):
        tail_start = max(s, new_e - 40)
        tail = text[tail_start:new_e].rstrip(" ,")
        m = _TAIL_TOKEN_RE.search(tail)
        if m is None or m.group(1) not in _POST_NOMINALS:
            break
        new_e = tail_start + m.start(1)
        while new_e > s and text[new_e - 1] in " ,":
            new_e -= 1
    if new_e == e:
        return s, e
    if len(_NAME_WORD_RE.findall(text[s:new_e])) < 2:
        return s, e
    return s, new_e


def filter_model_cands(text: str, cands: Iterable, spans: Sequence[tuple[int, int]]) -> list:
    """The model candidates of English text without those ``drop_model_find`` refuses (a name over a line break
    first loses a side made only of court words, ``cut_court_lines``, and a name loses its post-nominal letters,
    ``cut_post_nominals``)."""
    out = []
    si = si_spans(text) + eu_act_spans(text)  # 0.4.6: EU act numbers and ECLI identifiers too
    for c in cands:
        if si and _overlaps(si, c.start, c.end):
            continue  # repair of round 2 (law_french S2): a statutory instrument number is public law
        if c.kind == "ORG" and text[c.start:c.end] == "Chambers":
            # repair of round 2 (law_french B1): the model read only the head of a barristers' set ("Property
            # Chambers"): the name starts with the capitalised words before it, so the set is masked whole
            m = _SET_BEFORE_RE.search(text, max(0, c.start - 60), c.start)
            if m is not None:
                c.start = m.start("name")
        if c.kind in _NAME_KINDS:
            b = text.find(" (", c.start, c.end)
            if b > c.start and c.end - b <= 24 and ")" not in text[b:c.end]:
                c.end = b  # 0.4.6: "European Medicines Agency ( EMA": the open bracket and what follows go
            if "\n" in text[c.start:c.end]:
                c.start, c.end = cut_court_lines(text, c.start, c.end)
            c.start, c.end = cut_post_nominals(text, c.start, c.end)
            c.start, c.end = cut_division_lead(text, c.start, c.end)  # review fix N27
            if c.end - c.start < 2:
                continue
        if not drop_model_find(text, c.start, c.end, c.kind, spans):
            out.append(c)
    return out
