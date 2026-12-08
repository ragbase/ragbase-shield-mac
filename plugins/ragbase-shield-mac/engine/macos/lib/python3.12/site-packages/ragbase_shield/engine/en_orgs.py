"""v0.4.5 round 2 (English only): organisation names, their legal form and head words, and contract words that are
not organisations.

Every function here runs only for a text read as English: the English rules of ``locale`` call
:func:`rule_sector_heads` and :func:`drop_contract_terms`, ``names.refine_rule_spans`` calls :func:`cover_form_end`
and :func:`extension_head` only when its language is "en", and the masker calls :class:`DefinedTerms` and
:func:`state_not_person` only when ``lang == "en"``. French text never reaches this module, so French output does not
move.

1. Legal forms that join the masked name (:func:`cover_form_end`). Since v0.3 the legal form stays readable
   ("COMPANY_A Ltd"). That is right for the forms that every common-law register uses and that say nothing about
   the company (Ltd, Limited, plc, LLC, LLP, LP, Inc, Corp, Corporation, Co, PLLC). A form that only one
   jurisdiction or one profession uses narrows the company down: the Irish forms of the Companies Act 2014 (DAC,
   CLG, UC, ULC, PUC, PULC, ICAV, Teoranta), the Welsh "Cyf", the UK CIC and CIO, the US professional and state
   forms (P.C., P.A., Chtd., PBC, LLLP, L3C, RLLP, N.A., F.S.B.), the Scottish firm suffix "WS" (Writers to the
   Signet) and "Company" written out as the last word of a name. Source: the ISO 20275 Entity Legal Forms code
   list (GLEIF) for Ireland, the United Kingdom and the US states; Companies House and CRO naming rules. These forms
   are masked with the name ("COMPANY_A" for "Quenby Data Systems DAC").
2. Sector head nouns (:data:`HEAD_PHRASES`): an organisation with no legal form often ends with the noun of its
   trade ("... Surveyors", "... Credit Union", "... Chiropractic & Rehab", "... Funeral Directors"). Source: the
   industry titles of NAICS 2022 (US) and UK SIC 2007, and the names the regulators give to regulated bodies (FCA
   register: credit union, building society, friendly society; Charity Commission and OSCR: sanctuary, hospice;
   Bar Standards Board: chambers). A capitalised phrase that ends with such a head and holds a word that is not a
   dictionary word is an organisation (:func:`rule_sector_heads`); a company span the rules found already runs to
   the end of such a head (:func:`extension_head`).
3. Contract words that are not organisations (:class:`DefinedTerms`, :func:`drop_contract_terms`): a quoted
   capitalised term introduced by a definition pattern ('(the "Closing")', '("Holder")', 'hereinafter "X"',
   '"X" means') is a defined term of the contract and stays readable, unless its words repeat words of the party
   name it follows (then it is that party's short name). The role and deal words of US and UK contracts stay
   readable too: the parties of a negotiable instrument (Uniform Commercial Code Article 3: maker, holder, payee,
   drawer, drawee, indorser), of a secured transaction (Article 9: debtor, secured party, obligor) and the deal
   terms of an asset or share purchase (closing, closing date, purchase price, purchased assets, excluded assets,
   assumed liabilities, excluded liabilities, effective date).
4. The 50 US state names (and the District of Columbia) are never a person on their own (:func:`state_not_person`):
   "Dayton, Ohio", "Ohio law", "a Texas corporation". A person span that opens with a state name followed by a
   common noun ("Florida Department ...") is a public body, not a person.
5. Company names and places: a company named after a county keeps its whole name (:func:`county_led`), and a
   one-word short form of a known company right before "County" names the county, not the company
   (:func:`place_after_short_form`). Two company readings that cross on one line are one name
   (:func:`join_crossing_orgs`).

All patterns are linear (literal alternations, bounded windows); no pattern can blow up on a long text.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Optional

from .normalize import fold_word

# ---------------------------------------------------------------------------------------------------- 1. legal forms
#: Folded keys (dots and spaces removed) of the English legal forms that are masked with the name. Not here: the
#: forms that stay readable (ltd, limited, plc, llc, llp, lp, inc, incorporated, corp, corporation, co, pllc) and
#: every non-English form.
COVERED_FORMS = frozenset({
    # Ireland (Companies Act 2014; ISO 20275 IE)
    "dac", "clg", "uc", "ulc", "puc", "pulc", "icav", "teoranta", "teo",
    # the Irish-language abbreviations of the same forms (ELF v1.6, IE): DAC, CLG, unlimited, PLC, ILP
    "cga", "ctr", "cn", "cpt", "cti", "ilp",
    # Wales and the UK (Companies Act 2006 s.58-59; CIC Regulations 2005; Charities Act 2011 CIO)
    "cyf", "cyfyngedig", "cic", "cio", "ccc",
    # ELF v1.6 GB: community benefit society, private fund LP, Welsh LLP, UK EIG; Welsh CIC (cwmni buddiant
    # cymunedol); Scottish CIO (Charities and Trustee Investment (Scotland) Act 2005)
    "bencom", "pflp", "pac", "ukeig", "cbc", "scio",
    # EU (Regulation 2157/2001 art. 11)
    "se",
    # United States (state business entity statutes; OCC and OTS bank names)
    "pc", "pa", "chtd", "pbc", "lllp", "l3c", "rllp", "na", "fsb",
    # ELF v1.6 US and the state statutes: professional service corporation, professional LLP, state savings bank,
    # limited cooperative association, "Chartered" (DC, Illinois, Kansas...), California and Louisiana APC and APLC,
    # Wisconsin S.C., Washington P.S.
    "psc", "pllp", "ssb", "lca", "chartered", "apc", "aplc", "sc", "ps", "rlllp", "spbllc",
    # Scotland: the post-nominal of the Society of Writers to His Majesty's Signet, used as a firm suffix
    "ws",
    # the written-out word at the end of a name ("Ostravel Title Insurance Company")
    "company", "companies",
})
#: Spelled-out forms masked with the name when they follow it directly (no comma): the folded words.
COVERED_SPELLED = (
    ("public", "unlimited", "company"), ("designated", "activity", "company"), ("unlimited", "company"),
    ("company", "limited", "by", "guarantee"), ("community", "interest", "company"),
    ("charitable", "incorporated", "organisation"), ("charitable", "incorporated", "organization"),
    ("building", "society"), ("friendly", "society"), ("community", "benefit", "society"),
    ("co-operative", "society"), ("cooperative", "society"), ("professional", "corporation"),
    ("professional", "association"), ("benefit", "corporation"), ("public", "benefit", "corporation"),
    ("credit", "union"), ("federal", "credit", "union"), ("savings", "and", "loan", "association"),
    ("savings", "bank"), ("national", "association"),
    ("a", "professional", "corporation"), ("a", "professional", "law", "corporation"),
    ("professional", "law", "corporation"), ("professional", "service", "corporation"),
    ("a", "benefit", "corporation"), ("low-profit", "limited", "liability", "company"),
    ("registered", "society"),
)
#: Spelled-out forms that a comma may come before (the way the statutes and the banks write them: "X, National
#: Association" (12 U.S.C. 22), "X, A Professional Corporation" (Cal. Corp. Code s.13409)).
_COMMA_SPELLED = frozenset({
    ("national", "association"), ("a", "professional", "corporation"), ("a", "professional", "law", "corporation"),
    ("professional", "corporation"), ("professional", "law", "corporation"), ("professional", "association"),
    ("professional", "service", "corporation"), ("a", "benefit", "corporation"),
})
#: Covered forms of two letters that are also a state code or a common abbreviation ("Columbia, SC", "P.S."):
#: only with dots.
_DOTS_ONLY = frozenset({"sc", "ps", "cn"})
_FORM_TOKEN_RE = re.compile(r"[^\W\d_][\w\-]*(?:\.[^\W\d_]{1,2})*\.?|&")
_GAP_RE = re.compile(r"[   ]{1,2}|,[   ]{1,2}")
_COVER_GAP_RE = re.compile(r"[   ]{1,2}")
_ENDS_NAME_RE = re.compile(r"[   ]{1,2}([^\W\d_][\w\-]*)")
_COVERED_SPELLED_SORTED = tuple(sorted(COVERED_SPELLED, key=len, reverse=True))
_COVERED_SPELLED_FIRST = frozenset(p[0] for p in COVERED_SPELLED)


def _key(tok: str) -> str:
    return fold_word(tok).replace(".", "")


def _letters_ok(tok: str) -> bool:
    """A form written in capitals, with dots, or capitalised; a two-letter form only in capitals or with dots
    ("PC", "P.C.", never "pc" or "Pa")."""
    core = tok.rstrip(".")
    letters = [c for c in core if c.isalpha()]
    if not letters or not letters[0].isupper():
        return False
    if len(letters) <= 2 and "." not in tok and not all(c.isupper() for c in letters):
        return False
    return True


def name_without_covered_form(value: str) -> Optional[str]:
    """Repair of round 2 (leaks S1): the company name ``value`` without the covered legal form at its end ("Exe
    Valley Building Society" -> "Exe Valley", "Tullagreen Marine DAC" -> "Tullagreen Marine"), or None when it has
    no such form or nothing distinctive is left. People name a company by this short form, also in lower case in
    a chat."""
    words = value.split()
    core: Optional[list[str]] = None
    folded = [fold_word(w.rstrip(",.")) for w in words]
    for phrase in sorted(COVERED_SPELLED, key=len, reverse=True):
        n = len(phrase)
        if len(words) > n and tuple(folded[-n:]) == phrase:
            core = words[:-n]
            break
    if core is None and len(words) > 1 and _key(words[-1].rstrip(",")) in COVERED_FORMS \
            and folded[-1] not in ("company", "companies") and _letters_ok(words[-1]):
        core = words[:-1]
    if not core:
        return None
    out = " ".join(core).rstrip(" ,")
    return out if len(out) >= 4 and out[:1].isupper() else None


def cover_form_end(text: str, end: int) -> Optional[int]:
    """End of a covered legal form written right after a company name that ends at ``end`` (same line), or None.

    "X DAC", "X, P.C.", "X WS", "X Company", "X Building Society", "X Federal Credit Union". A comma may come before
    an abbreviated form ("Vardock Pellmore, P.C."), never before a word form ("X, Company representative"). The form
    must end the name: a capitalised word right after it (not a legal form) means the form word is part of a longer
    phrase, and nothing is covered."""
    m = _GAP_RE.match(text, end)
    if m is None:
        return None
    comma = "," in m.group()
    pos = m.end()
    t = _FORM_TOKEN_RE.match(text, pos)
    if t is None:
        return None
    tok = t.group()
    tok_low = fold_word(tok.rstrip("."))
    key = tok_low.replace(".", "")
    may_spelled = tok[:1].isupper() and tok_low in _COVERED_SPELLED_FIRST
    if not may_spelled and key not in COVERED_FORMS:
        return None
    # spelled-out forms first (longest first)
    if may_spelled:
        words: list[tuple[str, int]] = [(tok_low, t.end() - (1 if tok.endswith(".") else 0))]
        g = _COVER_GAP_RE.match(text, t.end())
        if g is not None:
            p = g.end()
            for _ in range(4):
                w = _FORM_TOKEN_RE.match(text, p)
                if w is None:
                    break
                wg = w.group()
                words.append((fold_word(wg.rstrip(".")), w.end() - (1 if wg.endswith(".") else 0)))
                g = _COVER_GAP_RE.match(text, w.end())
                if g is None:
                    break
                p = g.end()
        for phrase in _COVERED_SPELLED_SORTED:
            n = len(phrase)
            if comma and phrase not in _COMMA_SPELLED:
                continue
            if len(words) >= n and tuple(w for w, _ in words[:n]) == phrase:
                e = words[n - 1][1]
                return e if _ends_name(text, e) else None
    if key not in COVERED_FORMS or not _letters_ok(tok):
        return None
    if key in _DOTS_ONLY and "." not in tok:
        return None
    if key == "chartered" and not comma:
        return None  # "X Chartered Surveyors": a qualifier; the US form is written ", Chartered"
    word_form = key in ("company", "companies")
    if word_form and comma:
        return None
    e = t.end()
    if tok.endswith(".") and not ("." in tok[:-1] or key in ("chtd",)):
        e -= 1  # "X Company." : the dot ends the sentence
    return e if _ends_name(text, e) else None


def _ends_name(text: str, e: int) -> bool:
    """No capitalised word follows on the same line (one or two spaces): "X Company Limited" or "X DAC Group" are
    longer names the other rules read; a lower-case word, a comma, a bracket or a line end is fine."""
    m = _ENDS_NAME_RE.match(text, e)
    if m is None:
        return True
    w = m.group(1)
    return not w[0].isupper() or _key(w) in ("ltd", "limited", "plc", "llc", "inc")


# ---------------------------------------------------------------------------------------------- 2. sector head nouns
#: Head phrases (folded words) that end an organisation name. Single words first, then phrases. A phrase is matched
#: on capitalised words; "&" or "and" may join two heads ("Chiropractic & Rehab").
HEAD_PHRASES: tuple[tuple[str, ...], ...] = tuple(tuple(p.split()) for p in (
    # property, land and professional services (NAICS 5413, 5312; UK SIC 68, 69, 71)
    "surveyors", "chartered surveyors", "valuers", "auctioneers", "conveyancers", "estate agents", "letting agents",
    "lettings", "realtors", "appraisals", "appraisers", "escrow", "title", "barristers", "chambers", "notaries",
    "accountancy", "bookkeeping", "actuaries", "underwriters", "insurers", "brokerage",
    # health and care (NAICS 621-623; UK SIC 86-88)
    "practice", "medical practice", "dental practice", "veterinary practice", "surgery", "dental surgery",
    "doctors surgery", "medical centre",
    "health centre", "physiotherapy", "physical therapy", "occupational therapy", "speech therapy", "therapy",
    "rehab", "rehabilitation", "chiropractic", "orthopaedics", "orthopedics", "imaging", "radiology", "pathology",
    "pharmacy", "chemists", "opticians", "optometry", "dentistry", "veterinary", "vets", "hospice", "care",
    "home care", "urgent care", "nursing home", "care home",
    # finance (NAICS 522; FCA register)
    "credit union", "thrift & loan", "thrift and loan", "savings & loan", "savings and loan", "mortgages",
    "lending", "loans", "finance",
    # trades and local services (NAICS 23, 56, 81; UK SIC 43, 81, 96)
    "roofing", "plumbing", "glazing", "joinery", "carpentry", "scaffolding", "landscaping", "haulage", "removals",
    "builders", "upholstery", "cleaning", "catering", "garage", "autos", "tyres", "couriers", "taxis",
    "tree care", "lawn care", "pest control", "funeral directors", "funeral home", "undertakers", "florists",
    "kennels", "nursery", "nurseries", "stables",
    # charities and member bodies (Charity Commission, OSCR, FCA mutuals)
    "sanctuary", "society", "association", "guild", "club", "mutual",
    # registered societies of the FCA mutuals register (Co-operative and Community Benefit Societies Act 2014,
    # Friendly Societies Act 1992, Building Societies Act 1986): the spelled form alone makes the name
    "community benefit society", "co-operative society", "cooperative society", "registered society",
    "friendly society", "building society",
))
#: Trade nouns that only come second, after "&" or "and" and a first head ("Plumbing and Heating"): the words of
#: the paired activities of UK SIC 2007 division 43 (43.21 electrical installation, 43.22 plumbing, heat and
#: air-conditioning installation, 43.33 floor and wall covering, 43.34 painting and glazing, 43.91 roofing) and of
#: NAICS 2022 238 (specialty trade contractors).
_SECOND_TRADES = frozenset({
    "heating", "electrical", "electrics", "drainage", "gas", "glazing", "decorating", "building", "ventilation",
    "cooling", "refrigeration", "air-conditioning", "maintenance", "repairs", "renovations", "installations",
    "fencing", "paving", "groundworks", "tiling", "flooring", "plastering", "painting", "cladding", "insulation",
    "guttering", "locksmiths", "demolition", "excavation", "storage", "recovery", "restoration",
})
_HEAD_FIRST: dict[str, list[tuple[str, ...]]] = {}
for _p in sorted(HEAD_PHRASES, key=len, reverse=True):
    _HEAD_FIRST.setdefault(_p[0], []).append(_p)
#: Last words of the head phrases: a company span the rules found runs over them (extension only).
_EXTENSION_HEADS = frozenset(p[-1] for p in HEAD_PHRASES) | frozenset({"union", "loan", "directors", "home"})
#: Heads that may only extend a found name, never make one: too often a surname, a room or a common noun alone.
_EXTEND_ONLY = frozenset({"title", "care", "finance", "club", "society", "association", "mutual", "therapy",
                          "lending", "loans", "imaging", "garage", "nursery", "chambers",
                          # review B3: a court practice ("the Chancery Practice") and a named operation ("Mohs
                          # Surgery") end in these words as often as a firm does; the two-word heads ("Dental
                          # Practice", "Dental Surgery") still make a name
                          "practice", "surgery"})
#: Words that are never the name word of a sector head (review B3): divisions of the courts and fields of law
#: ("the Chancery Practice", "Admiralty Practice"; CPR Part 2 and the court guides), and public health programmes
#: ("Medicaid Home Care", "Medicare Urgent Care"; Social Security Act titles XVIII, XIX, XXI; 10 U.S.C. ch. 55; NHS).
_NOT_NAME_WORDS = frozenset({
    "chancery", "admiralty", "probate", "equity", "patents", "patent", "family", "commercial", "criminal", "civil",
    "tax", "employment", "insolvency", "bankruptcy", "technology", "construction", "maritime", "immigration",
    "planning", "competition", "arbitration", "mediation", "litigation", "corporate", "regulatory", "chambers",
    "medicaid", "medicare", "tricare", "nhs", "chip", "schip", "va", "champva", "cobra",
})
#: Verbs of treatment: a capitalised phrase right after them is a treatment ("underwent Bankart Surgery"), never the
#: place of care (one goes "to" or "at" a clinic).
_TREATMENT_VERBS = frozenset({"underwent", "undergo", "undergoes", "undergoing", "had", "has", "have", "having",
                              "needed", "needs", "need", "require", "requires", "required", "received", "receive",
                              "receives", "prescribed", "recommended", "performed", "booked"})
_PREV_WORD_RE = re.compile(r"([A-Za-z]+)[ \u00a0]+$")


#: Words that qualify a trade and name nobody ("Chartered Surveyors", "Licensed Conveyancers", "Registered Nursing
#: Home"): professional titles of the regulators, not a name word.
_QUALIFIERS = frozenset({
    "chartered", "certified", "licensed", "registered", "qualified", "accredited", "approved", "authorised",
    "authorized", "professional", "independent", "local", "family", "general", "private", "public", "national",
    "regional", "county", "district", "community", "mobile", "emergency", "residential", "commercial",
    "domestic", "specialist", "consultant", "senior", "junior", "associate", "royal", "federal", "state",
})


_ROLE_NEXT_RE = re.compile(r"[ \u00a0]{1,2}([A-Za-z][a-z]+)")
#: Job title nouns that make a department of the word before them ("Finance Director", "Care Manager").
_ROLE_NOUNS = frozenset({"director", "directors", "manager", "managers", "officer", "officers", "partner",
                         "partners", "controller", "head", "lead", "assistant", "administrator", "coordinator",
                         "co-ordinator", "secretary", "clerk", "supervisor", "team", "department", "dept", "desk"})


def role_follows(text: str, e: int, b=None) -> bool:
    """A job title noun follows at ``e`` on the same line ("... Finance Director"): the word before it names a
    department, not the end of a company name (review S3)."""
    m = _ROLE_NEXT_RE.match(text, e)
    if m is None:
        return False
    low = m.group(1).lower()
    return low in _ROLE_NOUNS or (b is not None and low in b.roles)


def extension_head(low: str) -> bool:
    """``low`` (folded) is the last word of a sector head: a company span the rules found may run over it."""
    return low in _EXTENSION_HEADS


def _head_at(run, i: int) -> int:
    """Number of tokens of the head phrase that starts at ``run[i]`` (capitalised words, "&" inside), or 0."""
    t = run[i]
    if not t.cap or t.amp or t.comma or t.newline or t.column:
        return 0
    for phrase in _HEAD_FIRST.get(t.low, ()):
        n = len(phrase)
        if i + n > len(run):
            continue
        ok = True
        for k in range(1, n):
            x = run[i + k]
            if x.comma or x.newline or x.column:
                ok = False
                break
            if phrase[k] == "&":
                if not x.amp:
                    ok = False
                    break
            elif x.low != phrase[k] or not (x.cap or x.low == "and"):
                ok = False
                break
        if ok:
            return n
    return 0


def rule_sector_heads(rules, run) -> None:
    """English rule: capitalised name words, then a sector head phrase that ends the name ("Trevassa Vale Surveyors",
    "Hollenby Thrift & Loan", "Marrisk Tree Care", "Quenby Chiropractic & Rehab"). The name words follow the
    walk of the suffix rule (at most four, no comma, line break or column gap, no title or role word); one of them
    must be a word that is not a dictionary word (a coined name, a surname or a place name), and the phrase is not a
    job title, a document title or a clause heading (``rules.suffix_not_a_name``)."""
    n = len(run)
    b = rules.b
    i = 1
    heads = _HEAD_FIRST
    while i < n:
        t0 = run[i]
        if not t0.cap or t0.low not in heads:  # speed: most words open no head phrase (same answer as _head_at)
            i += 1
            continue
        width = _head_at(run, i)
        if not width or (width == 1 and run[i].low in _EXTEND_ONLY):
            i += 1
            continue
        e = i + width - 1
        # "& Rehab", "and Rehabilitation": a second head joined to the first
        if e + 2 < n and (run[e + 1].amp or run[e + 1].low == "and") and not run[e + 1].comma \
                and not run[e + 2].comma and not run[e + 2].newline:
            w2 = _head_at(run, e + 2)
            if w2:
                e = e + 1 + w2
            elif run[e + 2].cap and run[e + 2].low in _SECOND_TRADES:
                e = e + 2  # "Plumbing and Heating", "Painting & Decorating" (review S3)
        if e + 1 < n and run[e + 1].cap and not (run[e + 1].comma or run[e + 1].newline or run[e + 1].column) \
                and not rules.form(run[e + 1]) and _head_at(run, e + 1) == 0:
            i += 1  # the head word goes on into a longer phrase ("Practice Direction", "Surgery Hours")
            continue
        k = i - 1
        words = 0
        while k >= 0 and words < 4:
            w = run[k]
            if run[k + 1].comma or run[k + 1].column or run[k + 1].newline:
                break
            if w.amp or (w.low == "and" and not w.cap):
                if k - 1 >= 0 and run[k - 1].cap and rules.org_word(run[k - 1]):
                    k -= 1
                    continue
                break
            if _head_at(run, k):
                break  # "Royal Society of Licensed Valuers": the head phrase is not a name word
            if not w.cap or not rules.org_word(w) or rules.title(w) or w.low in b.titles \
                    or (w.low in b.stopwords and w.low not in b.org_generic):
                break
            if (w.low in b.roles or w.low in b.legal_terms) and not w.upper:
                break
            if b.lang == "en" and rules.role_caption(w):
                break  # close-out of round 2 (N3): "Defendants/Counter-Plaintiffs <X> Haulage LLC": the role stays
            words += 1
            k -= 1
        s = k + 1
        while s < i and not run[s].cap:
            s += 1
        if s >= i:
            i += 1
            continue
        heads = [run[j] for j in range(s, i) if run[j].cap and not run[j].amp]
        pw = _PREV_WORD_RE.search(rules.text, max(0, run[s].start - 30), run[s].start)
        if pw is not None and pw.group(1).lower() in _TREATMENT_VERBS:
            i += 1
            continue  # "underwent Bankart Surgery", "scheduled for Tommy John Surgery": a treatment
        strong = [h for h in heads if h.low not in _QUALIFIERS and h.low not in _NOT_NAME_WORDS and (
            rules.distinctive(h) or h.low in b.common_words or h.low in b.places
            or (h.low in b.all_first_names and h.low not in b.vocab))]
        if not strong or all(h.low in b.places for h in strong) and len(heads) == len(strong) == 1 \
                and run[i].low in ("society", "association", "club"):
            i += 1
            continue
        if rules.suffix_not_a_name(run, s, i):
            i += 1
            continue
        rules.add(run[s], run[e], "ORG", 4, "sector_head")
        i = e + 1


# ------------------------------------------------------------------------------------- 3. defined terms of contracts
#: Role and deal words of contracts that stay readable even where the text does not define them (UCC Articles 3
#: and 9; the deal terms of an asset or share purchase agreement). Folded phrases.
CONTRACT_TERMS = frozenset({
    "holder", "holders", "maker", "makers", "payee", "payees", "payor", "payer", "drawer", "drawee", "indorser",
    "endorser", "indorsee", "obligor", "obligors", "obligee", "secured party", "guarantor", "guarantors",
    "closing", "closing date", "closing statement", "purchase price", "purchased assets", "excluded assets",
    "assumed liabilities", "excluded liabilities", "effective date", "maturity date", "escrow agent",
    "escrow holder", "transferred assets", "acquired assets", "sale shares", "completion", "completion date",
    "consideration", "deposit", "earn-out", "earnout", "buyer", "seller", "purchaser", "vendor", "borrower",
    "lender", "landlord", "tenant", "licensor", "licensee", "assignor", "assignee", "trustor", "beneficiary",
    "beneficiaries", "trustee", "trustees", "grantor", "grantors", "grantee", "grantees", "mortgagor", "mortgagee",
    "member", "members", "manager", "managers",
    # 0.4.6 (F2/F3): ERISA/QDRO, probate, trust, lease, and fiduciary contract role terms
    "alternate payee", "alternate payees", "plan participant", "plan participants", "participant", "participants",
    "plan administrator", "plan administrators", "testator", "testators", "testatrix", "decedent", "decedents",
    "settlor", "settlors", "executor", "executors", "executrix", "guardian", "guardians", "conservator",
    "conservators", "personal representative", "personal representatives", "fiduciary", "fiduciaries",
    "remainderman", "remaindermen", "devisee", "devisees", "legatee", "legatees", "heir", "heirs",
    "lessor", "lessee", "sublessor", "sublessee", "franchisor", "franchisee", "indemnitor", "indemnitee",
    "pledgor", "pledgee", "bailor", "bailee", "attorney-in-fact",
})
# Definition patterns: '(the "X")', '("X")', '(each a "X")', '(together, the "X")', '(collectively, the "X")',
# '(hereinafter "X")', '(hereinafter referred to as the "X")', 'the "X"', '"X" means', '"X" shall mean'.
_QUOTE_OPEN = "\"“'‘"
#: A quote right before a capital letter: no definition pattern matches without one (a quick skip).
_QUOTE_CAP_RE = re.compile(r"[\"“'‘][A-Z]")
_TERM = r"(?P<q>[\"“'‘])(?P<t>[A-Z][\w&'’\-]{0,40}(?:[  ][A-Za-z&][\w&'’\-]{0,40}){0,5})[\"”'’]"
_DEF_BRACKET_RE = re.compile(
    r"\([  ]{0,4}(?:(?:each|any|either|together|collectively|jointly|severally|individually|all)"
    r"(?:[  ]+(?:and|or|with|of|them|the|such|other)){0,3}[  ]*,?[  ]*)?"
    r"(?:(?i:hereinafter|hereafter)(?:[  ]+(?i:referred[  ]+to[  ]+as|called|known[  ]+as))?"
    r"[  ]*,?[  ]*)?(?:(?:the|a|an|this|each|any)[  ]+)?" + _TERM)
# Every repeat is bounded (a clause number such as "1.12" has at most six parts of at most four digits), so the
# time stays linear on a long run of digits and dots (review B1: the unbounded prefix was quadratic).
_DEF_MEANS_RE = re.compile(r"(?:^|(?<=[\n.;:(]))[ \t ]{0,8}(?:\d{1,4}(?:\.\d{1,4}){0,5}\.?[ \t]{1,4})?" + _TERM +
                           r"[  ]+(?:means|shall[  ]+mean|has[  ]+the[  ]+meaning|"
                           r"includes|shall[  ]+have[  ]+the[  ]+meaning)\b")
_WORD_RE = re.compile(r"[^\W\d_][\w'’\-]*")
_SENT_STOP_RE = re.compile(r"[.;:!?\n]\s|\n")
_SMALL = frozenset({"the", "a", "an", "of", "and", "or", "&", "for", "to", "in", "on", "at", "by", "with"})


def _party_segment(text: str, start: int) -> str:
    """The clause before a definition at ``start``: back to the previous sentence end, a semicolon, a line break or
    the previous bracket, at most 200 characters."""
    lo = max(0, start - 200)
    seg = text[lo:start]
    cut = max(seg.rfind(". "), seg.rfind(";"), seg.rfind("\n"), seg.rfind(")"))
    return seg[cut + 1:] if cut >= 0 else seg


def _party_words(text: str, start: int) -> set[str]:
    """Folded capitalised words of the clause before a definition at ``start``."""
    return {fold_word(w) for w in _WORD_RE.findall(_party_segment(text, start)) if w[0].isupper()}


def _initials_of_party(term: str, text: str, start: int) -> bool:
    """An all-capital term made of the initials of the capitalised words before it, in order ("NFS" after
    "Northern Freight Solutions Limited"): the short name of that party, never a defined term (review S5)."""
    letters = term.replace(".", "").replace("&", "")
    if not (2 <= len(letters) <= 8 and letters.isalpha() and letters.isupper()):
        return False
    initials = "".join(w[0].upper() for w in _WORD_RE.findall(_party_segment(text, start))
                       if w[0].isupper() and fold_word(w) not in _SMALL)
    it = iter(initials)
    return all(c in it for c in letters)  # the term's letters appear in the initials, in order


#: English derivational endings of common nouns and adjectives (closing, completion, agreement, collateral,
#: premises, effective, guaranty...): a general property of English words, used only when the small vocabulary of
#: the bundle does not know a word of a bracket term. Six letters at least.
_PLAIN_ENDINGS = ("ing", "ion", "ment", "ance", "ence", "ity", "ness", "ship", "ive", "ure", "ary", "ory", "ery",
                  "al", "ee", "ty", "ises", "ments", "ings", "ions", "ances", "ences")
_LOWER_WORD_RE = re.compile(r"(?<![\w'’\-])[a-z][a-z'’\-]*")


class _WordKinds:
    """Is a word of a bracket term a plain word of the language, or a name word (a first name, a nickname, a
    surname-like word, a coined word)? Built once per text."""

    def __init__(self, text: str, b):
        self.b = b
        self._lower: Optional[frozenset] = None
        self.text = text
        nick: set[str] = set()
        if b is not None:
            for k, v in getattr(b, "nicknames", {}).items():
                nick.add(k)
                nick.update(v)
        self.nick = nick

    def lower_words(self) -> frozenset:
        if self._lower is None:
            self._lower = frozenset(_LOWER_WORD_RE.findall(self.text))
        return self._lower

    def plain(self, w: str) -> bool:
        b = self.b
        if b is None:
            return True  # no word lists: keep the round 2 reading
        if w in b.legal_terms or w in b.roles or w in b.org_generic or w in b.org_suffixes:
            return True
        if w in b.vocab and w not in b.all_first_names and w not in b.common_words:
            return True
        if w in b.all_first_names or w in b.common_words or w in self.nick:
            return False  # "Peggy", "Bobby", "Will": a nickname, not a defined term
        stem = w[:-1] if w.endswith("s") and len(w) > 4 else w
        if w in self.lower_words() or stem in self.lower_words():
            return True  # the text also writes the word in lower case: an ordinary word
        from . import en_cross_guard  # local: en_cross_guard imports locale

        if en_cross_guard.dictionary_word(w):
            return True  # 0.4.6 (F2): an ordinary English dictionary word (not a first name, surname word, or nickname)
        return len(w) >= 6 and w.endswith(_PLAIN_ENDINGS)


class DefinedTerms:
    """The defined terms of one English text, folded: the quoted terms a definition pattern introduces.

    A bracket term ('(the "Purchased Assets")') is a defined term only when it does not repeat a word of the party
    name it follows ('Ostravel Capital ("Ostravel")'), is not the initials of that name ('("NFS")'), and every
    significant word of it is a plain word of the language. A term that holds a first name, a nickname, a
    surname-like word or a coined word is a short name of a person or a company ('("Peggy")', '(the "Tolvane
    Group")') and is left to the alias rules (review B2). The contract role and deal words of :data:`CONTRACT_TERMS`
    always count. ``b`` is the English word bundle (``locale.bundle("en")``)."""

    def __init__(self, text: str, b=None):
        terms: set[str] = set()
        self.has_definition = False
        if _QUOTE_CAP_RE.search(text):
            kinds = _WordKinds(text, b)
            # speed: no "means" clause without one of its verbs, no bracket clause without "("
            means = "mean" in text or "includes" in text
            for rx in (_DEF_BRACKET_RE, _DEF_MEANS_RE):
                if (rx is _DEF_MEANS_RE and not means) or (rx is _DEF_BRACKET_RE and "(" not in text):
                    continue
                for m in rx.finditer(text):
                    term = m.group("t")
                    words = [fold_word(w) for w in _WORD_RE.findall(term)]
                    if not words:
                        continue
                    self.has_definition = True
                    key = " ".join(words)
                    if rx is _DEF_BRACKET_RE and key not in CONTRACT_TERMS:
                        party = _party_words(text, m.start())
                        sig = [w for w in words if w not in _SMALL and len(w) >= 3]
                        if any(w in party for w in sig):
                            continue  # 'Ostravel Capital ("Ostravel")': the short name of that party
                        if _initials_of_party(term, text, m.start()):
                            continue  # 'Northern Freight Solutions Limited ("NFS")'
                        if not all(kinds.plain(w) for w in sig or words):
                            continue  # '("Peggy")', '(the "Tolvane Group")': a short name, not a term
                    elif rx is _DEF_MEANS_RE and key not in CONTRACT_TERMS and _means_a_name(text, m.end(), words,
                                                                                             kinds):
                        continue  # "'Walt' means Walter Thelwell": the short name of a person or a company
                    terms.add(key)
        self.terms = frozenset(terms)
        #: the text reads like a contract: a definition, a drafting word ("Agreement", "hereby", "shall"), or two
        #: different capitalised role or deal words ("The Holder ... at Closing")
        self.contract = self.has_definition or (any(w in text for w in _CONTRACT_CUE_WORDS)
                                                and _CONTRACT_CUE_RE.search(text) is not None) \
            or _two_contract_words(text)

    @staticmethod
    def _key(surface: str) -> str:
        words = [fold_word(w) for w in _WORD_RE.findall(surface)]
        while words and words[0] in ("the", "a", "an", "this", "such"):
            words = words[1:]
        return " ".join(words)

    def covers(self, surface: str) -> bool:
        """``surface`` (a name candidate, "the" before it allowed) is a defined term of this text, or a contract
        role or deal word in a text that reads like a contract (review S1: "Holder" alone in a letter is a
        surname)."""
        if not self.terms and not self.contract:
            return False
        if surface.isascii() and surface.isalpha():
            key = surface.lower()
            if key in ("the", "a", "an", "this", "such"):
                return False
        else:
            key = self._key(surface)
            if not key:
                return False
        return key in self.terms or (self.contract and key in CONTRACT_TERMS)


# Speed (repair of round 2, B1): the defined terms of the last text, read once per mask call (the rules and the
# masker both ask for them). It holds client text, so ``masker.drop_text_caches`` empties it after each call.
_LAST_TERMS: list = [None]


def defined_terms(text: str, b=None) -> "DefinedTerms":
    """:class:`DefinedTerms` of ``text``, kept for the next call with the same text object."""
    got = _LAST_TERMS[0]
    if got is not None and got[0] is text and got[1] is b:
        return got[2]
    dt = DefinedTerms(text, b)
    _LAST_TERMS[0] = (text, b, dt)
    return dt


_CAP_WORD_RE = re.compile(r"\b[A-Z][A-Za-z\-]+")
# The first word of the definition after "means": a capitalised word right after the verb (a quote allowed).
_MEANS_HEAD_RE = re.compile(r"[ \t ]{1,4}[\"“'‘]?([A-Z][\w'’\-]{0,40})")


def _means_a_name(text: str, end: int, words: list[str], kinds: "_WordKinds") -> bool:
    """A "X means ..." clause that gives the short name of a person or a company (close-out of round 2, P1 of
    LOST_VS_BASE.md): the term is not made of plain words of the language (a first name, a nickname, a coined
    word) and the definition starts with a capitalised name word ("'Walt' means Walter Thelwell", '"Kestrelmoor"
    means Kestrelmoor Holdings Ltd'). A clause that defines a thing starts with a plain word or in lower case ('"Will"
    means the last will', '"Property" means Plot 4'), so its term stays a defined term."""
    sig = [w for w in words if w not in _SMALL and len(w) >= 3] or words
    if all(kinds.plain(w) for w in sig):
        return False
    m = _MEANS_HEAD_RE.match(text, end)
    if m is None:
        return False
    head = fold_word(m.group(1))
    return head in sig or not kinds.plain(head)


def _two_contract_words(text: str) -> bool:
    # speed: the distinct capitalised words of the text, read in one C pass (same answer as a walk over them)
    seen = {w.lower().rstrip("s") for w in set(_CAP_WORD_RE.findall(text)) if w.lower() in CONTRACT_TERMS}
    return len(seen) >= 2


_CONTRACT_CUE_WORDS = ("Agreement", "AGREEMENT", "hereby", "hereinafter", "hereto", "hereunder", "shall", "SHALL")
_CONTRACT_CUE_RE = re.compile(r"\b(?:Agreement|AGREEMENT|hereby|hereinafter|hereto|hereunder|shall|SHALL)\b")


def surnames_of(text: str, spans) -> frozenset:
    """Folded last words of the person readings of two words or more (``spans`` have start, end and kind): a
    contract word that is also the surname of a person of the text ("Daniel Holder ... Holder left") stays a name
    (review S1)."""
    out = set()
    for sp in spans:
        if sp.kind != "PERSON":
            continue
        ws = _WORD_RE.findall(text[sp.start:sp.end])
        if len(ws) >= 2:
            out.add(fold_word(ws[-1]))
    return frozenset(out)


def is_surname_mention(surface: str, surnames: frozenset) -> bool:
    ws = _WORD_RE.findall(surface)
    return len(ws) == 1 and fold_word(ws[0]) in surnames


_NEXT_CAP_RE = re.compile(r"[ \u00a0][A-Z][\w'’\-]*")
_STRONG_RULES = frozenset({"legal_form", "legal_form_after", "partnership", "field", "domain", "domain_form",
                           "acronym", "party_definition"})


def drop_contract_terms(text: str, spans: list, title_before, vocab_word=None, b=None) -> list:
    """The English rule spans (``names.RuleSpan``) without the company and person readings of a defined term or a
    contract word ("at Closing", "Holder's account", "Purchased Assets"). A span found by a strong company rule (a
    legal form, a partnership, a form field, a domain) stays; a person span after a civility title stays ("Mr
    Holder"), and so does a one-word mention of the surname of a person of the text ("Daniel Holder ... Holder").
    ``title_before(text, start)`` tells whether a title stands right before ``start``; ``b`` is the English word
    bundle."""
    if not spans:
        return spans
    dt = None
    surnames = surnames_of(text, spans)
    # "Kessler Brennan, S.C.": a company read by its legal form, and the last name word with the dotted form read as
    # "Surname, Initials". The form wins: the person reading ends exactly where the covered form ends.
    form_ends = {}
    for sp in spans:
        if sp.kind == "ORG" and sp.rule in _STRONG_RULES:
            fe = cover_form_end(text, sp.end)
            if fe is not None:
                form_ends[fe] = sp.start
    out = []
    for sp in spans:
        if sp.kind == "ORG":
            sp = operative_verb_trimmed(text, sp)  # round 3 (legal): "4. Orders <company> AB to bear its costs"
        if sp.kind == "PERSON" and sp.end in form_ends and form_ends[sp.end] < sp.start:
            continue
        if sp.kind in ("ORG", "PERSON") and sp.rule not in _STRONG_RULES and legal_prose_body(text, sp, b):
            continue  # round 3 (legal): a public body, a heading of the law or a bar named by its city
        if sp.kind == "PERSON" and vocab_word is not None and (
                state_not_person(text[sp.start:sp.end], vocab_word)
                or (_state_prefix([fold_word(w) for w in _WORD_RE.findall(text[sp.start:sp.end])])
                    and _NEXT_CAP_RE.match(text, sp.end))):
            continue  # "Florida law", "the Ohio Secured Records Office": a state, not a person
        if sp.kind in ("ORG", "PERSON") and sp.rule not in _STRONG_RULES:
            if dt is None:
                dt = defined_terms(text, b)
            surface = text[sp.start:sp.end]
            if dt.covers(surface) and not (sp.kind == "PERSON" and title_before(text, sp.start)) \
                    and not is_surname_mention(surface, surnames):
                continue
        out.append(sp)
    return out


# Round 3 (legal lane): the units of a public administration named by ordinary words ("the Human Rights Legal
# Service", "the Legal Aid Office", "the Law Reform Commission"). A company rule that reads only ordinary English
# words of the public dictionary, right before one of these head words, read the first words of a public body.
_PUBLIC_UNIT_HEADS = frozenset({"service", "services", "office", "department", "unit", "division", "directorate",
                                "section", "agency", "board", "commission", "committee", "council", "ministry",
                                "authority", "inspectorate", "bureau", "secretariat", "branch", "fund"})
_NEXT_HEAD_RE = re.compile(r"[ \u00a0]+([A-Z][a-z]+)\b")


# Round 3 (legal lane): the head words of a state body (AMENDMENT_01 state-body list, the police and the armed
# forces): a company reading of a weak rule ("at Federal Police headquarters": the trigger word "at") that holds
# one of them is a public body.
_STATE_WORDS = frozenset({"police", "gendarmerie", "ministry", "prosecutor", "prosecutors", "prosecution",
                          "procuracy", "procurator", "government", "parliament", "municipality", "prefecture",
                          "directorate", "governorship", "constabulary", "army", "navy", "ombudsman", "inspectorate"})
# Adjectives of a branch of the law: "RELEVANT DOMESTIC LAW", "International Law", "Comparative Law" (the headings
# of the judgments of the European Court of Human Rights) name the law, never a firm.
_LAW_ADJECTIVES = frozenset({"relevant", "domestic", "international", "national", "civil", "criminal",
                             "administrative", "constitutional", "comparative", "european", "applicable", "public",
                             "procedural", "substantive", "statutory", "customary", "ecclesiastical", "canon",
                             "humanitarian", "community", "union", "federal", "regional", "local", "municipal",
                             "military", "penal"})
_LAW_HEADS = frozenset({"law", "laws", "legal", "practice"})
_HEADING_ADJECTIVES = frozenset({"relevant", "applicable", "legal", "factual", "procedural", "contested", "main",
                                 "geographic", "geographical", "product", "affected"})


# Round 3 (legal lane): the verbs that open the operative part of a judgment of the EU courts and of the European
# Court of Human Rights ("1. Dismisses the action; 2. Orders <company> to bear its own costs"; "Holds that ..."):
# never the first word of a company name.
_OPERATIVE_VERBS = frozenset({"orders", "declares", "dismisses", "annuls", "rules", "refers", "holds", "finds",
                              "grants", "rejects", "upholds", "quashes", "remits", "sets", "condemns", "directs",
                              "decides", "requests", "considers", "joins", "strikes"})
_OPERATIVE_HEAD_RE = re.compile(r"([A-Z][a-z]+)[ \u00a0]+(?=[A-Z])")


def operative_verb_trimmed(text: str, sp):
    """The company span ``sp`` without a leading operative verb ("Orders Norrvik Fiberteknik AB"): the span starts
    at the next word. Other spans come back unchanged."""
    m = _OPERATIVE_HEAD_RE.match(text, sp.start, sp.end)
    if m is None or m.group(1).lower() not in _OPERATIVE_VERBS:
        return sp
    return type(sp)(m.end(), sp.end, sp.kind, sp.priority, sp.rule)


_COUNTRY_AFTER_TEMPLATE = r"(?<![\w]){w}[ \u00a0]*\([ \u00a0]*[A-Z][\w ]{{2,30}}?[ \u00a0]*\)"


def legal_prose_body(text: str, sp, b=None) -> bool:
    """Round 3 (legal): the reading ``sp`` of a weak name rule is a public body or a word of the law, not a private
    name: a company of ordinary words before a public unit ("the Human Rights Legal Service"), a company that holds
    the head word of a state body ("Federal Police"), a branch of the law ("RELEVANT DOMESTIC LAW"), or a person
    named "<city> Bar" (the bar of a city: "of the Geneva Bar")."""
    surface = text[sp.start:sp.end]
    words = [fold_word(w) for w in _WORD_RE.findall(surface)]
    if not words:
        return False
    if sp.kind == "PERSON":
        if len(words) == 2 and words[1] == "bar" and b is not None and words[0] in b.places:
            return True
        return False
    if public_unit_before(text, sp.start, sp.end):
        return True
    if any(w in _STATE_WORDS for w in words):
        return True
    if words[-1] in _LAW_HEADS and words[0] in _LAW_ADJECTIVES:
        return True
    if sp.rule == "suffix" and surface.isupper() and words[0] in _HEADING_ADJECTIVES:
        return True  # "3. RELEVANT MARKETS": a heading of a decision
    if sp.rule == "trigger" and len(words) == 1 and b is not None:
        # "arrived at Heraklion" where the text also writes "Heraklion (Greece)": a town with its country
        m = re.search(_COUNTRY_AFTER_TEMPLATE.format(w=re.escape(surface)), text)
        if m is not None:
            inner = fold_word(m.group(0)[len(surface):].strip(" \u00a0()"))
            return inner in b.places
    return False


def public_unit_before(text: str, start: int, end: int) -> bool:
    """Round 3 (legal): ``text[start:end]`` holds only ordinary English words and the next word is the head word of a
    public unit, so the span is the first part of the name of a public body."""
    m = _NEXT_HEAD_RE.match(text, end)
    if m is None or m.group(1).lower() not in _PUBLIC_UNIT_HEADS:
        return False
    from . import en_cross_guard  # local: en_cross_guard imports locale

    words = _WORD_RE.findall(text[start:end])
    return bool(words) and all(en_cross_guard.dictionary_word(fold_word(w)) for w in words)


# ------------------------------------------------------------------------------------------------- 4. US state names
US_STATES = frozenset({
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida",
    "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york", "north carolina", "north dakota", "ohio", "oklahoma",
    "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah",
    "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming", "district of columbia",
})


def _state_prefix(words: list[str]) -> int:
    for n in (3, 2, 1):
        if len(words) >= n and " ".join(words[:n]) in US_STATES:
            return n
    return 0


def state_not_person(surface: str, vocab_word) -> bool:
    """True when the person reading ``surface`` is a US state: the state name alone ("Florida", "NEW MEXICO"), or a
    state name followed by a common word that is no surname ("Ohio Secured Records Office", "Texas
    Workforce Commission"). ``vocab_word(folded)`` tells whether a word is a plain dictionary word (not a surname,
    not a first name). "Georgia Pellmore" or "Virginia Quenby" stay persons."""
    words = [fold_word(w) for w in _WORD_RE.findall(surface)]
    n = _state_prefix(words)
    if not n:
        return False
    rest = words[n:]
    # a given name, at most a middle name and a surname follow a state-like given name ("Georgia Mae Pellmore");
    # three or more words, or a dictionary word, make a public body ("Ohio Secured Records Office")
    return not rest or len(rest) >= 3 or any(vocab_word(w) for w in rest)


@lru_cache(maxsize=1)
def _states_re() -> "re.Pattern[str]":
    alt = "|".join(sorted((re.escape(s).replace("\\ ", "[  ]") for s in US_STATES), key=len, reverse=True))
    return re.compile(r"(?i)(?<![\w\-])(?:" + alt + r")(?![\w\-])")


def iter_states(text: str) -> Iterable[tuple[int, int]]:
    for m in _states_re().finditer(text):
        yield m.start(), m.end()


_COUNTY_LED_RE = re.compile(r"(?:[A-Z][\w'’\-]*[  ]){1,3}(?:County|Parish|Borough)[  ](?=[A-Z])")


def county_led(text: str, s: int, e: int, rule: str) -> bool:
    """A company named after a county ("Thornby Ridge County Mutual Insurance Company", "Marlow County Federal Credit
    Union"; Texas Insurance Code ch. 912 county mutual insurance companies): the county words open the span and
    capitalised company words follow up to a legal form or a sector head. The county name alone stays a place."""
    if rule not in ("legal_form", "sector_head"):
        return False
    m = _COUNTY_LED_RE.match(text, s, e)
    return m is not None and len(_WORD_RE.findall(text[m.end():e])) >= 2


# Repair of round 2 (leaks S8): "Fairmead Court Management Ltd", "Heron Court Ltd": a company read by its legal
# form whose name starts with the name of a building. "<Word> Court" is a court only when the word is a word of
# court names ("County Court", "Crown Court", "Supreme Court"); a management company of a block of flats takes the
# name of the block.
_BUILDING_LED_RE = re.compile(r"(?P<before>(?:[A-Z][\w'’\-]*[  ]){1,3})(?:Court|Courts|Tribunal)(?![\w])")


def building_led(text: str, s: int, e: int, rule: str) -> bool:
    """The company span ``[s, e)`` of the legal form rule starts with "<name> Court" and no word before "Court"
    is a word of court names: a company named after a building, not a court."""
    if rule != "legal_form":
        return False
    m = _BUILDING_LED_RE.match(text, s, e)
    if m is None:
        return False
    from . import en_model_legal as eml  # local: keeps the import order of the engine

    words = [w.lower().replace("’", "'") for w in _WORD_RE.findall(m.group("before"))]
    return bool(words) and not any(w in eml._COURT_WORDS or w in eml._COURT_WORDS_WITH_HEAD for w in words)


_PLACE_NOUN_AFTER_RE = re.compile(r"[  ](?:County|COUNTY|Parish|PARISH|Borough|BOROUGH|Township|TOWNSHIP)\b")


_PLACE_PREP_BEFORE_RE = re.compile(r"(?:\b(?:in|at|from|of|near|to|into|outside|inside|around)|,)[ \u00a0]+$")


def place_short_form(text: str, s: int, e: int, full: Optional[str], b=None) -> bool:
    """Round 3 (legal): a one-word dictionary match of a known company of several words that is a place written as
    a place ("a lawyer practising in Istanbul" when the company is "Istanbul Technical University"): the town, not
    the company."""
    if not full or len(full.split()) < 2 or not _WORD_RE.fullmatch(text, s, e) or b is None:
        return False
    if fold_word(text[s:e]) not in b.places:
        return False
    # only an institution named after its town ("Istanbul Technical University", "Lindau City Hospital"): a
    # company with a legal form keeps its short form masked everywhere ("Spokane Ridge LLC", v0.4 T5)
    words = [fold_word(w) for w in _WORD_RE.findall(full)]
    if not words or words[-1] not in _TOWN_INSTITUTION_HEADS:
        return False
    return _PLACE_PREP_BEFORE_RE.search(text, max(0, s - 12), s) is not None


_TOWN_INSTITUTION_HEADS = frozenset({"university", "college", "school", "hospital", "institute", "academy", "clinic",
                                     "centre", "center", "museum", "library", "polytechnic", "seminary", "infirmary"})


def place_after_short_form(text: str, s: int, e: int) -> bool:
    """A one-word mention of a known company that is the name of a county or borough here ("Marrisk County",
    "in and for Marrisk County"): a company named after a place ("Marrisk Point Boatworks") shares its first word with
    the place, and the place noun right after it shows the place."""
    if not _WORD_RE.fullmatch(text, s, e):
        return False
    return _PLACE_NOUN_AFTER_RE.match(text, e) is not None


# Repair of round 2 (general B2): a company name holds at most 4 links of "&" or "and" ("Hale, Holt, Marsh & Rowe
# and Sons" has two). A longer chain is a list, not one name, and the union of its pairs is never built: the work
# of the dictionary step grows with the cube of the length of one name.
_LINK_RE = re.compile(r"&|(?<![\w])and(?![\w])")
_MAX_LINKS = 4


def join_crossing_orgs(text: str, spans: list, make) -> list:
    """Two company spans that cross on one line ("Vardock & Lune Building Society" and "Lune Building Society of
    Kendal") are one name: the union replaces both, so that no part of the name is left readable between two
    readings. Only when one of them comes from a strong company rule (a legal form, a partnership). ``make(s, e,
    prio, rule)`` builds the new span. One sweep over the company spans sorted by start."""
    orgs = sorted((sp for sp in spans if sp.kind == "ORG"), key=lambda x: (x.start, x.end))
    if len(orgs) < 2:
        return spans
    drop: set[int] = set()
    joined = []
    cur = orgs[0]
    for sp in orgs[1:]:
        if cur.start < sp.start < cur.end < sp.end and "\n" not in text[cur.start:sp.end] \
                and (cur.rule in _STRONG_RULES or sp.rule in _STRONG_RULES) \
                and len(_LINK_RE.findall(text, cur.start, sp.end)) <= _MAX_LINKS:
            rule = cur.rule if cur.rule in _STRONG_RULES else sp.rule
            drop.update((id(cur), id(sp)))
            if joined and joined[-1] is cur:
                joined.pop()
            cur = make(cur.start, sp.end, max(cur.priority, sp.priority), rule)
            joined.append(cur)
        elif sp.end > cur.end:
            cur = sp
    if not joined:
        return spans
    return [sp for sp in spans if id(sp) not in drop] + joined
