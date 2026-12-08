"""English identifiers, round 2 of 0.4.5 (group "ids"): the rules that are not "a label, then the value".

Registered from ``detectors.py`` (one import line at its end, next to ``detectors_en_ids``), plus one hook in
``detect_candidates`` for English text (``repeat_ids``). The label rules of round 2 (recorder, APN, folio, UCC,
charity, USDOT, licence, firm, certificate, herd, holder, routing, tag and CDL labels) are in ``detectors_en_ids``.

French cannot move: every detector here carries ``langs = ("en",)`` and ``canary = False`` (the canary runs every
detector on any language), and stands down on a text that reads as French (``detectors_en_ids._french_text``).
``repeat_ids`` runs only from ``detect_candidates(text, lang="en")``.

Rules and their public sources (all examples in comments and tests are invented):

1. ``en_reg_bracket``: a Companies House number in brackets after a company legal form or "Companies House"
   ("Kestrel Joinery Ltd (SC612345)", "(no. NI612345)"), or after the place of registration ("incorporated in
   Scotland (SC612345)", "an overseas entity (OE001234)"). Source: Companies House company number prefixes (SC, NI,
   OC, SO, NC, FC, BR, OE for the register of overseas entities of 2022, R + 7 digits, 8 digits for England and
   Wales); the Irish CRO number (up to 6 digits).
2. ``en_bank_bracket``: an account number in brackets right after a bank, credit union or building society name
   ("Fenmoor Credit Union Ltd (55102938)"). Source: the head nouns of regulated deposit takers (Bank, Credit Union,
   Building Society, Savings and Loan, Thrift and Loan, Trust Company).
3. ``en_account_ending``: the last digits of a bank account after "account ending (in)" ("acct. ending xxxx4410").
   ("savings account, number ending 6604" too). A year after a bare "ending" is refused unless the digits are
   masked ("xx").
4. ``en_plate``: a DVLA current registration mark with its space and a real age identifier ("BK19 TXP": two
   letters, the half-year digits 02 to 29 or 51 to 79, three letters), and an Irish registration with its dashes
   and a county or city code ("231-KK-4471"). Sources: DVLA INF104 (vehicle registration numbers and number
   plates); the Irish Vehicle Registration Office index marks (Road Traffic Act 1992 regulations, county codes).
5. ``en_acas``: an Acas early conciliation certificate number ("R612345/26/44": R or MU, 6 digits, year, check
   pair). Source: Acas early conciliation certificate format.
6. ``en_recorder``: a US county recorder number written "year-sequence" ("2019-0412345") in a text that speaks of
   recording (recorded, recorder, instrument, deed, reconveyance, grantor...). Source: county recorder practice
   (California Government Code 27230 and the recorders' year-prefixed document numbers).
   ``en_charity_no``: a charity number with its own register shape and no cue: "NIC" + 6 digits (Charity
   Commission for Northern Ireland) and "CHY" + 4 to 6 digits (Irish Revenue charity number).
7. ``en_table_record``: a pipe-table column whose header names a record or register number ("Recording no.",
   "APN", "Folio", "Licence no.", "Charity no."): the cell is the value.
8. ``en_issuer_no``: an issuing body written as capitals before "No.", "#" or "ID" ("RICS no. 0612345", "NMLS ID
   612345", "CSLB Lic. # 1012345"): a register, licence or membership number. Statute and journal series ("SI",
   "OJ", "CETS"...) and public numbering series of products, securities, publications, patents and ships (OMB,
   CUSIP, ISIN, ISBN, ISSN, EAN, GTIN, UPC, SKU, CAS, EP, WO, PCT, IMO, MMSI, NDC, DOI...) are refused.
9. ``en_handle``: a user name after a platform name ("my GitHub (kp-dataworks)", "Instagram: @rowan.tates",
   "on Reddit as u/fen_walker", "her GitLab account - kp-dataworks - has"): a mark, a bracket, "@", "u/" or a dash
   pair after "account" or "handle" is needed.
10. ``en_domain``: a domain after the word "domain" ("the domain kestrelbay.example"), and a bare domain equal to
    the domain of an e-mail address of the same text (not a public mailbox provider).
11. ``repeat_ids``: an identifier found once by a rule of this group is the same identifier at every other place
    of the same text where it is written the same way ("a number that was masked once is masked in every later
    cell"). Only values with five or more digits, whole tokens, never an amount.
12. ``find_en_birthdate_leaders``: a full date of birth after a strong birth label and the leaders of a printed
    form (dots, an ellipsis, underscores) or a table cell bar after the colon ("Birth date ........ 4 April 1961",
    "D.O.B.: | 30/01/1958"). Here and not in the shared ``_EN_DOB_SEP`` of detectors.py, which the canary uses.
"""
from __future__ import annotations

import re
from typing import Iterable, Iterator

from . import detectors as det
from . import detectors_en_ids as eid
from .detectors import Candidate

__all__ = ["DETECTORS_EN_IDS_R2", "repeat_ids", "pair_after_note"]

_PRI = 9  # as the labelled ids of round 1
_SP = "  "

# --- 1. Companies House and CRO numbers in brackets after a legal form -------------------------------------------
_CH_PREFIX = ("AC|BR|CE|CS|FC|FE|GE|GN|GS|IC|IP|LP|NA|NC|NF|NI|NL|NO|NP|NR|NV|NZ|OC|OE|RC|SA|SC|SE|SF|SG|SI|SL|SO|SP"
              "|SR|SZ|ZC")
_REG_BRACKET_RE = re.compile(
    r"(?:\b(?:Ltd|LTD|Limited|LIMITED|LLP|plc|PLC|CIC|CIO|LP|Unlimited|DAC|CLG|ULC|UC)\.?|Companies[  ]House"
    # "a company incorporated in Scotland (SC612345)", "registered in England and Wales (No. 01234567)", "an
    # overseas entity (OE001234)": the register is named by the place of registration
    r"|\b(?i:incorporated|registered)[  ]in[  ](?:England[  ]and[  ]Wales|England|Wales|Scotland|Northern[  ]"
    r"Ireland|Ireland)|\b(?i:overseas[  ]entity))"
    r"[  ]?\([  ]?(?:(?i:company|co\.|reg(?:istered|istration)?\.?)[  ])?"
    r"(?P<mark>(?i:no\.?|number|#)[  :]{0,3})?"
    r"(?P<v>(?:" + _CH_PREFIX + r")[  ]?\d{6}|R\d{7}|\d{5,8})(?=[  ]?[),;])"
)

# --- 2. account number in brackets after a deposit taker's name ---------------------------------------------------
_BANK_BRACKET_RE = re.compile(
    r"\b(?:Bank|BANK|Credit[  ]Union|CREDIT[  ]UNION|Building[  ]Society|BUILDING[  ]SOCIETY|Bancorp|Savings"
    r"[  ](?:and|&)[  ]Loan|Thrift[  ](?:and|&)[  ]Loan|Trust[  ]Company|Savings[  ]Bank)"
    r"(?:,?[  ](?:Ltd\.?|Limited|plc|PLC|N\.A\.|FSB|DAC|Inc\.?))?[  ]?\("
    r"(?:(?i:account|acct\.?|a/c)(?:[  ](?i:no\.?|number))?[  :]{0,3})?(?P<v>\d{6,12})\)"
)

# --- 3. last digits of an account ---------------------------------------------------------------------------------
_ACC_ENDING_RE = re.compile(
    r"(?<![\w])(?i:account|acct\.?|a/c|checking|savings)(?:,?[  ](?i:number|no\.?|#))?,?[  ]"
    r"(?i:ending(?:[  ](?:in|with))?|that[  ]ends[  ]in|ends[  ]in)[  :]{1,3}"
    r"(?P<v>(?P<mask>[xX*•]{1,12}[  \-]?)?\d{3,4})(?![\w/\-])"
)

# --- 4. number plates without a label -----------------------------------------------------------------------------
# DVLA current format: memory tag (2 letters), age identifier (March: the year's last two digits; September: +50),
# space, 3 random letters. Three-letter words of capitals headings are refused ("FY25 AND").
_DVLA_RE = re.compile(r"(?<![A-Za-z0-9\-/])(?P<v>(?P<t>[A-Z]{2})(?:0[2-9]|[12]\d|5[1-9]|[67]\d)[  ](?P<r>[A-Z]{3}))"
                      r"(?![A-Za-z0-9\-/])")
_NOT_TAGS = frozenset({"FY", "CY", "PY", "HY", "QY", "AY", "TY", "SY", "MY", "NY", "UK", "US", "EU", "ID", "NO", "PO",
                       "WW", "KS"})
_NOT_RANDOM = frozenset("AND THE FOR NOT BUT ARE ALL ANY CAN HAS HAD WAS ITS OUR PER VIA AGE END NEW OLD ONE TWO "
                        "SIX TEN YES ETC INC LTD LLC LLP PLC USD GBP EUR VAT TAX DAY SET WAY OFF OUT".split())
# Irish index marks: year (2 digits, or 3 since 2013: the half-year 1 or 2), county or city code, serial.
_IE_CODES = ("C|CE|CN|CW|D|DL|G|KE|KK|KY|L|LD|LH|LK|LM|LS|MH|MN|MO|OY|RN|SO|T|TN|TS|W|WD|WH|WW|WX")
_IE_PLATE_RE = re.compile(r"(?<![\w\-/])(?P<v>\d{2}[12]?-(?:" + _IE_CODES + r")-\d{1,6})(?![\w\-/])")

# --- 5. Acas early conciliation certificate -----------------------------------------------------------------------
_CHARITY_SHAPE_RE = re.compile(r"(?<![\w/\-])(?P<v>NIC\d{6}|CHY[  ]?\d{4,6})(?![\w/]|[\-.]\d)")
_ACAS_RE = re.compile(r"(?<![\w/])(?P<v>(?:R|MU)\d{6}/\d{2}/\d{2})(?![\w/])")

# --- 6. US recorder "year-sequence" numbers in a recording text --------------------------------------------------
_RECORDER_RE = re.compile(r"(?<![\w\-/.$])(?P<v>(?:19|20)\d{2}-\d{6,8})(?![\w\-/]|\.\d)")
_RECORDING_WORDS_RE = eid._RECORDING_WORDS_RE

# --- 7. table columns of record and register numbers -------------------------------------------------------------
_TH_RECORD_RE = re.compile(
    r"\b(?:(?:recording|instrument|instr|document|doc|reception|filing|parcel|folio|title|company|registration|"
    r"reg|licen[cs]e|lic|charity|certificate|cert|permit|herd|flock|holding|holder|ucc|usdot|dot)\b.{0,12}"
    r"\b(?:no|nos|number|numbers|nr|#|id)\b|apn|folios?|usdot|cph|sbi)")
_CELL_VALUE_RE = re.compile(r"(?:[A-Z]{1,3}[\-  ]?)?\d[\d\-/]{3,18}[\dA-Z]")

# --- 8. an issuing body in capitals before a number mark ----------------------------------------------------------
_ISSUER_RE = re.compile(
    r"(?<![\w.&/\-])(?P<a>[A-Z]{2,6})[  ]"
    r"(?:(?:Lic(?:ense|ence)?\.?|Licen[cs]e|Reg(?:istration)?\.?|Registration|Member(?:ship)?|Firm|Provider|Permit"
    r"|Cert(?:ificate)?\.?|Practising|Practicing)[  ])?"
    r"(?:No\.?|no\.?|NO\.?|Number|number|#|ID|Id|Nr\.?)(?![\w])"
    r"[  ]{0,3}(?:[:#][  ]{0,3}|(?:\.[  ]?){2,40})?"
    r"(?P<v>(?:[A-Z]{1,3}[\-]?)?\d[\d\-]{3,14}[\dA-Z])(?![\w]|[\-/.][A-Za-z0-9])"
)
_ISSUER_STOP = frozenset({
    # statute, treaty, journal and standard series: public law, never a personal number
    "SI", "SSI", "SR", "NISR", "UKSI", "WSI", "ASP", "HC", "HL", "EU", "EC", "EEC", "EUR", "OJ", "ECLI", "ECHR",
    "ETS", "CETS", "UN", "UNTS", "ISO", "BS", "EN", "IEC", "ASTM", "IFRS", "IAS", "FRS", "SSAP", "ISA", "USC", "CFR",
    "FR", "PL", "HB", "SB", "AB", "HR", "LD", "SF", "CPR", "PD", "RSC", "CCR", "UCC", "TFEU", "TEU", "GDPR",
    # words in capitals, order and document references (the "refs" group)
    "NO", "THE", "AND", "PO", "INV", "REF", "CASE", "FILE", "CLAIM", "ORDER", "PAGE", "ITEM", "LOT", "ROOM", "UNIT",
    "TV", "PDF", "DOC", "FORM", "TEL", "FAX",
    # public numbering series of products, securities, publications, patents, ships, drugs and industries: the
    # number names a public thing, never a person (OMB control numbers, CUSIP, ISIN, ISBN, ISSN, GS1 EAN / GTIN /
    # UPC, SKU, MPN, ASIN, CAS registry, EPO and WIPO publications, PCT, IMO and MMSI ship numbers, FDA NDC, SIC
    # and NAICS codes, DOI, LEI, FIGI, SEDOL, ECLI)
    "OMB", "CUSIP", "ISIN", "ISBN", "ISSN", "EAN", "GTIN", "UPC", "SKU", "MPN", "ASIN", "CAS", "EP", "WO", "PCT",
    "IMO", "MMSI", "NDC", "SIC", "NAICS", "DOI", "LEI", "FIGI", "SEDOL", "US", "GB", "USPTO", "EPO", "WIPO", "PMID",
    "ARXIV", "FDA", "IRS",
})

# --- 9. handles after a platform name -----------------------------------------------------------------------------
# "X" is left out: its handles are written with "@", which the shared handle rule already masks.
_PLATFORMS = ("github", "gitlab", "bitbucket", "twitter", "instagram", "insta", "tiktok", "linkedin", "reddit",
              "telegram", "discord", "skype", "snapchat", "facebook", "bluesky", "mastodon", "youtube", "twitch",
              "kaggle", "substack", "wechat", "pinterest", "venmo", "cash app", "cashapp", "paypal", "vimeo",
              "flickr", "soundcloud", "patreon", "tumblr", "weibo", "xing", "quora")  # "Medium", "Signal", "Threads" are also common words: left out
_HANDLE_AFTER_RE = re.compile(
    r"(?<![\w])(?i:" + "|".join(_PLATFORMS) + r")"
    r"(?:[  ](?P<word>(?i:handle|account|username|user[  ]?name|user|profile|id|name|page|channel)))?"
    r"(?:[  ](?:is|was|as))?[  ]{0,2}(?:[:(][  ]{0,2}|(?P<dash>[\-–])[  ])?"
    r"(?:(?P<word2>(?i:handle|user(?:[  ]?name)?|account|id|profile))[  ]{0,2}[:=][  ]{0,2})?(?P<at>@|u/)?"
    r"(?P<h>[A-Za-z0-9][A-Za-z0-9_.\-]{1,38}[A-Za-z0-9_])(?![\w@]|\.[A-Za-z0-9])"
)

_USERNAME_LATER_RE = re.compile(
    r"(?<![\w])(?i:user[  ]?name|user[  ]?id|login(?:[  ](?:name|id))?|screen[  ]name)"
    r"(?:[  ][a-z]{1,12}){1,4}[  ](?:is|was)[  ]{1,2}"
    r"(?P<h>[A-Za-z0-9][A-Za-z0-9_.\-]{2,38}[A-Za-z0-9_])(?![\w@]|\.[A-Za-z0-9])")

# --- 10. domains ----------------------------------------------------------------------------------------------------
_HOST = r"[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?)*\.[a-z]{2,24}"
_DOMAIN_CUE_RE = re.compile(
    r"(?<![\w])(?i:domain|website|web[  ]site)(?:[  ](?i:name))?s?(?:[  ](?:is|was|at))?[  ]{0,2}:?[  ]{0,2}[\"“(]?"
    r"(?P<d>(?i:" + _HOST + r"))(?![\w\-@]|\.[A-Za-z0-9])")
# a file name after "website" is not a host ("the website brief.pdf")
_FILE_EXT = frozenset("pdf doc docx xls xlsx csv txt rtf odt eml msg zip jpg jpeg png gif tif tiff mp3 mp4 mov "
                      "wav html htm xml json ppt pptx".split())
_EMAIL_DOMAIN_RE = re.compile(r"[\w.+\-]@(?P<d>(?i:" + _HOST + r"))(?![\w\-]|\.[A-Za-z0-9])")
_PUBLIC_MAIL = frozenset({
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "hotmail.co.uk", "live.com", "live.co.uk", "msn.com",
    "yahoo.com", "yahoo.co.uk", "ymail.com", "icloud.com", "me.com", "mac.com", "aol.com", "proton.me",
    "protonmail.com", "gmx.com", "gmx.net", "mail.com", "zoho.com", "fastmail.com", "btinternet.com", "sky.com",
    "virginmedia.com", "talktalk.net", "eircom.net", "comcast.net", "verizon.net", "att.net", "example.com",
})


def _not_french(fn):
    def run(text: str) -> Iterator[Candidate]:
        if eid._french_text(text):
            return iter(())
        return fn(text)
    run.__name__ = fn.__name__
    run.__doc__ = fn.__doc__
    return run


@_not_french
def find_en_bracket_ids(text: str) -> Iterator[Candidate]:
    """Rules 1 and 2: a register number or an account number in brackets after the body that issued it."""
    if "(" not in text:
        return
    for m in _REG_BRACKET_RE.finditer(text):
        v = m.group("v")
        if v.isdigit() and len(v) < 6 and not m.group("mark"):
            continue  # "Ltd (12345)": five digits name a register only after "no."
        if eid._YEAR_RE.fullmatch(v) or det._is_amount(text, m.start("v"), m.end("v")):
            continue
        yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_reg_bracket")
    for m in _BANK_BRACKET_RE.finditer(text):
        # over the register-number reading of the same span ("Credit Union Ltd (12345678)" is an account)
        yield Candidate(m.start("v"), m.end("v"), "ACCOUNT_NUMBER", True, _PRI + 1, "en_bank_bracket")


@_not_french
def find_en_account_endings(text: str) -> Iterator[Candidate]:
    """Rule 3: "account ending 4410", "acct. ending xxxxxx4410"."""
    low = text.lower()
    if "end" not in low:
        return
    for m in det._scan_at_stems(_ACC_ENDING_RE, text, ("account", "acct", "a/c", "checking", "savings")):
        digits = m.group("v")[-4:] if m.group("v")[-4:].isdigit() else m.group("v")[-3:]
        if m.group("mask") is None and eid._YEAR_RE.fullmatch(digits):
            continue  # "the account ending 2026": a year, unless the digits are masked
        yield Candidate(m.start("v"), m.end("v"), "ACCOUNT_NUMBER", True, _PRI, "en_account_ending")


@_not_french
def find_en_shaped_records(text: str) -> Iterator[Candidate]:
    """Rules 4, 5 and 6: number plates, Acas certificates, recorder numbers in a recording text."""
    for m in det._scan_at_digit_runs(_DVLA_RE, text, (2,)):
        if m.group("t") in _NOT_TAGS or m.group("r") in _NOT_RANDOM:
            continue
        yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_plate")
    if "-" in text:
        for m in _IE_PLATE_RE.finditer(text):
            yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_plate")
    if "NIC" in text or "CHY" in text:
        for m in _CHARITY_SHAPE_RE.finditer(text):
            yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_charity_no")
    if "/" in text:
        for m in det._scan_at_digit_runs(_ACAS_RE, text, (1, 2)):
            yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_acas")
    if "-" in text and _RECORDING_WORDS_RE.search(text):
        for m in _RECORDER_RE.finditer(text):
            if det._is_amount(text, m.start("v"), m.end("v")):
                continue
            yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_recorder")


@_not_french
def find_en_table_records(text: str) -> Iterator[Candidate]:
    """Rule 7: the cells of a record or register number column."""
    if "|" not in text:
        return
    for cells, header in det._table_rows(text):
        for i, (s, e) in enumerate(cells):
            if s >= e:
                continue
            labels = det._cell_labels(cells, header, i, text)
            if not any(_TH_RECORD_RE.search(lab) for lab in labels):
                continue
            raw = text[s:e]
            cell = raw.strip(_SP + "\t")
            cs = s + len(raw) - len(raw.lstrip(_SP + "\t"))
            m = _CELL_VALUE_RE.fullmatch(cell)
            if not m or sum(c.isdigit() for c in cell) < 5:
                continue
            ce = cs + len(cell)
            if (eid._YEAR_RE.fullmatch(cell) or det._DATE_SHAPE_RE.fullmatch(cell)
                    or det._is_amount(text, cs, ce)):
                continue
            yield Candidate(cs, ce, "ID_CODE", True, _PRI, "en_table_record")


@_not_french
def find_en_issuer_numbers(text: str) -> Iterator[Candidate]:
    """Rule 8: "RICS no. 0612345", "NMLS ID 612345", "CSLB Lic. # 1012345"."""
    for m in _ISSUER_RE.finditer(text):
        if m.group("a") in _ISSUER_STOP:
            continue
        s, e = m.start("v"), m.end("v")
        v = m.group("v")
        if sum(c.isdigit() for c in v) < 5 or eid._YEAR_RE.fullmatch(v) or det._DATE_SHAPE_RE.fullmatch(v):
            continue
        if det._is_amount(text, s, e):
            continue
        yield Candidate(s, e, "ID_CODE", True, _PRI, "en_issuer_no")


@_not_french
def find_en_handles_domains(text: str) -> Iterator[Candidate]:
    """Rules 9 and 10: a user name after a platform name, a domain after "domain" or equal to an e-mail domain."""
    low = det.low_text(text)
    for m in det._scan_at_stems(_HANDLE_AFTER_RE, text, _PLATFORMS):
        h = m.group("h")
        # repair of round 2 (leaks S6): the mark may be followed by a space ("Skype: <handle>", "Skype (<handle>)")
        gap = text[m.end() - len(h) - 3:m.start("h")]
        cue = text[m.start("h") - 1:m.start("h")] in "(@:" or bool(m.group("at")) or bool(m.group("word")) \
            or gap.rstrip(_SP)[-1:] in ("(", ":")
        cue = cue or bool(m.group("word2"))
        if m.group("dash"):
            # "her GitHub account - kp-dataworks - holds": a dash pair around the handle, after "account" or "handle"
            cue = bool(m.group("word")) and text[m.end("h"):m.end("h") + 2] in (" -", " –")
        if not cue:
            continue  # "my GitHub repository": a handle needs "@", "(", ":" or "handle" before it
        if not eid._login_ok(h):
            continue
        yield Candidate(m.start("h"), m.end("h"), "USERNAME", True, _PRI, "en_handle")
    if "user" in low or "login" in low or "screen name" in low:
        # repair of round 2 (leaks S6): a user name some words after its label ("Her user name on the portal is
        # <value>"): the value has the shape of a login (a digit, "_" or "." inside), never a plain word
        for m in det._scan_at_stems(_USERNAME_LATER_RE, text, ("user", "login", "screen")):
            h = m.group("h")
            if any(c.isdigit() or c in "._" for c in h) and any(c.isalpha() for c in h):
                yield Candidate(m.start("h"), m.end("h"), "USERNAME", True, _PRI, "en_handle")
    if "domain" in low or "site" in low:
        for m in det._scan_at_stems(_DOMAIN_CUE_RE, text, ("domain", "website", "web site")):
            if det.url_is_public(m.group("d")) or m.group("d").rsplit(".", 1)[1].lower() in _FILE_EXT:
                continue
            yield Candidate(m.start("d"), m.end("d"), "URL", True, _PRI, "en_domain")
    if "@" in text:
        doms = {m.group("d").lower() for m in _EMAIL_DOMAIN_RE.finditer(text)}
        doms = {d for d in doms if d not in _PUBLIC_MAIL and not det.url_is_public(d)}
        if doms:
            alt = "|".join(re.escape(d) for d in sorted(doms, key=len, reverse=True)[:20])
            for m in re.finditer(r"(?i)(?<![\w@.\-/])(?:" + alt + r")(?![\w\-@]|\.[A-Za-z0-9])", text):
                yield Candidate(m.start(), m.end(), "URL", True, _PRI, "en_domain")


# --- 12. dates of birth after the leaders of a printed form ------------------------------------------------------
# "Birth date ........ 4 April 1961", "D.O.B.: | 30/01/1958", "Date of birth ______ 2 June 1961": a strong birth
# label (the shared English labels of detectors.py), an optional format hint and colon, then the leader (dots, an
# ellipsis, underscores, or a table cell bar after the colon), then a full date. All repeats are bounded.
_DOB_LABEL_RE = re.compile(
    r"(?P<lab>" + det._EN_DOB_STRONG_LABEL + r")"
    r"(?:[ \t]{0,4}\((?i:[dmy]{1,4}[/.\-][dmy]{1,4}[/.\-][dmy]{2,4})\))?[ \t]{0,4}"
)
_DOB_DATE_RE = re.compile(r"(?i:" + det._EN_DOB_FULL + r")" + det._EN_DOB_END)


def _skip(text: str, i: int, chars: str, most: int) -> int:
    """The index after at most ``most`` characters of ``chars`` from ``i`` (a bounded loop, no backtracking)."""
    n = min(len(text), i + most)
    while i < n and text[i] in chars:
        i += 1
    return i


def _after_leader(text: str, i: int) -> int:
    """Where the date may start after a form leader at ``i``, or -1. ":" then "|" (a table cell), or an optional
    ":" then dots (". . ." too), an ellipsis or underscores, then up to 8 spaces. Read by hand, so the work per
    label is bounded and nothing is tried twice."""
    colon = i < len(text) and text[i] == ":"
    if colon:
        i = _skip(text, i + 1, " \t", 4)
        if i < len(text) and text[i] == "|":
            return _skip(text, i + 1, " \t", 8)
    j = i
    if text.startswith("..", j) or text.startswith(". .", j):
        k = j
        for _ in range(80):
            if k < len(text) and text[k] == ".":
                k += 1
                if k < len(text) and text[k] in " \t" and text[k + 1:k + 2] == ".":
                    k += 1
            else:
                break
        j = k
    elif j < len(text) and text[j] == "…":
        j = _skip(text, j, "…", 40)
    elif text.startswith("__", j):
        j = _skip(text, j, "_", 80)
    else:
        return -1
    return _skip(text, j, " \t", 8)


@_not_french
def find_en_birthdate_leaders(text: str) -> Iterator[Candidate]:
    """Rule 12: a date of birth after the dot, ellipsis or underscore leaders of a form, or a cell bar."""
    if ".." not in text and ". ." not in text and "…" not in text and "__" not in text and "|" not in text:
        return
    low = text.lower()
    if not any(h in low for h in det._EN_DOB_HINTS):
        return
    # labels matched only at the first word of a label (the shared stem search of detectors.py)
    for m in det._scan_at_stems(_DOB_LABEL_RE, text, ("date", "birth", "year", "dob", "d.o.b", "born", "b.")):
        i = _after_leader(text, m.end())
        if i < 0:
            continue
        d = _DOB_DATE_RE.match(text, i)
        if d:
            yield Candidate(d.start(), d.end(), "BIRTHDATE", True, det.PRIORITY["BIRTHDATE"], "birthdate_en")


# --- 11. the same identifier again ------------------------------------------------------------------------------
_REPEAT_DETS = frozenset({"en_label_id", "en_reg_bracket", "en_bank_bracket", "en_recorder", "en_table_record",
                          "en_issuer_no", "en_acas", "en_plate", "en_charity_no"})
_REPEAT_KINDS = frozenset({"ID_CODE", "ACCOUNT_NUMBER", "VAT"})
# merge of round 2 (refs and ids): a file or claim reference of the refs group found once after its cue is the same
# reference where it is written again ("MRN 63019284 ... Patient ID 63019284"): one value, one code, never half
# masked. A value that a detector of this group also found keeps the kind of this group (one label, one detector).
_REPEAT_REF_DETS = frozenset({"en_ref_label", "en_docket", "en_cefile"})
_TOKEN_AFTER_RE = re.compile(r"[A-Za-z0-9]|[\-/.][A-Za-z0-9]")


def pair_after_note(text: str, cands: list) -> list:
    """Repair of round 2 (leaks S7): ``cands`` plus the second number of a pair after one label when a note in
    brackets stands between the two ("... WK703915 (leasehold) and WK12044 (freehold)")."""
    if ") and " not in text and ") or " not in text and ") & " not in text:
        return cands
    have = {(c.start, c.end) for c in cands}
    out = list(cands)
    for c in cands:
        if not c.valid or c.detector != "en_label_id" or c.kind not in _REPEAT_KINDS:
            continue
        m = _PAIR_NEXT_RE.match(text, c.end)
        if m is None or (m.start("v"), m.end("v")) in have:
            continue
        first, second = text[c.start:c.end], m.group("v")
        if first.rstrip("0123456789") != second.rstrip("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") \
                and first.rstrip("0123456789") != second.rstrip("0123456789"):
            continue  # another kind of number
        out.append(Candidate(m.start("v"), m.end("v"), c.kind, True, c.priority, c.detector))
        have.add((m.start("v"), m.end("v")))
    return out


def repeat_ids(text: str, cands: list) -> list:
    """Rule 11: every other place of ``text`` where a value of this group is written the same way. Only values
    with 5 or more digits and 6 or more characters, whole tokens, never an amount (so no year, no short count)."""
    seen: dict[str, tuple[str, int]] = {}
    taken = []
    refs: dict[str, tuple[str, int]] = {}
    ref_taken = []
    for c in cands:
        if c.detector in _REPEAT_DETS and c.kind in _REPEAT_KINDS and c.valid:
            v = text[c.start:c.end]
            if len(v) >= 6 and sum(ch.isdigit() for ch in v) >= 5 and len(seen) < 200:
                seen.setdefault(v, (c.kind, c.priority))
                taken.append((c.start, c.end))
        elif c.detector in _REPEAT_REF_DETS and c.kind == "CASE_REF" and c.valid:
            v = text[c.start:c.end]
            if len(v) >= 6 and sum(ch.isdigit() for ch in v) >= 5 and len(refs) < 200:
                refs.setdefault(v, (c.kind, c.priority))
                ref_taken.append((c.start, c.end))
    for v in list(refs):
        if v in seen:
            del refs[v]  # the identifier rule of this group already names the value
    if not seen and not refs:
        return cands
    out = list(cands)
    for group, spans in ((seen, taken), (refs, ref_taken)):
        for v, (kind, pri) in group.items():
            i = text.find(v)
            while i >= 0:
                j = i + len(v)
                before = text[i - 1:i]
                if (not before or not (before.isalnum() or (before in "-/." and text[i - 2:i - 1].isalnum()))) \
                        and not _TOKEN_AFTER_RE.match(text, j) \
                        and not any(s <= i and j <= e for s, e in spans) \
                        and not det._is_amount(text, i, j):
                    out.append(Candidate(i, j, kind, True, pri - 1, "en_repeat_id"))
                i = text.find(v, j)
    return out


# --- 13. Repair of round 2 (general S3, leaks S7): more cues from public standards ---------------------------------
# Each cue has its own value shape, taken from the body that issues the number:
# - "Student ID", "Student number": an identifier of 5 to 14 letters and digits with 4 digits or more.
# - "Prison number", "Prisoner number": HMPPS, one letter, four digits, two letters ("A1234BC").
# - "A-Number", "Alien Registration Number", "Alien number": USCIS, "A" and 7 to 9 digits, in groups or not.
# - "USCIS receipt number", "receipt number": three letters of a service centre and 10 digits ("EAC2190044718").
# - "Council tax account", "Council tax reference": 8 to 12 digits.
# - "Hospital number", "NHS number", "CHI number": a letter or none and 6 to 10 digits; the NHS number in its
#   3 3 4 groups (NHS Data Dictionary).
# - "Medicare number", "MBI": the Medicare Beneficiary Identifier of CMS, 11 characters in 4-3-4 groups.
# - "LEI": the ISO 17442 Legal Entity Identifier, 18 letters and digits and 2 check digits.
# - "D-U-N-S number", "DUNS": 9 digits, written 2-3-4 or plain.
# - "SSN ending in", "last four digits of (his) SSN": the 4 digits.
# - "UTRN": the HMRC stamp duty land tax return number, 9 digits, "M" and a letter.
# - a registered society number of the FCA Mutuals Register ("IP29441R": "IP", 5 digits, "R"), after "number".
# - a UK sort code and account number written as a pair ("20-44-18 61120934", "20-44-18 / 61120934": the Pay.UK
#   format of 6 and 8 digits): one value.
_NUM_MARK = r"(?:[  ]?(?i:numbers?|nos?\.?|num\.?|#|id|ref(?:erence)?\.?))?"
_CUE_SEP = r"[  ]{0,2}(?:[:#=\-–][  ]{0,2}|[  ](?:is|was|of)[  ]|[  ])"
_CUE_IDS = (
    ("ID_CODE", ("tudent", "TUDENT"), r"(?i:student)[  ]?(?i:numbers?|nos?\.?|id)", r"(?=[A-Z0-9\-]*\d{4})[A-Z0-9][A-Z0-9\-]{3,12}[A-Z0-9]"),
    ("ID_CODE", ("rison", "RISON"), r"(?i:prison(?:er)?)" + _NUM_MARK, r"[A-Z]\d{4}[A-Z]{2}"),
    ("ID_CODE", ("A-Number", "A-number", "lien", "LIEN"), r"(?:A-Number|A-number|(?i:alien(?:[  ]registration)?[  ](?:number|no\.?)))",
     r"A?[\-  ]?\d{3}[\-  ]?\d{3}[\-  ]?\d{1,3}"),
    ("ID_CODE", ("eceipt", "ECEIPT"), r"(?i:(?:USCIS[  ])?receipt[  ](?:number|no\.?))", r"[A-Z]{3}\d{10}"),
    ("ACCOUNT_NUMBER", ("ouncil", "OUNCIL"), r"(?i:council[  ]tax[  ](?:account|reference|ref\.?))" + _NUM_MARK, r"\d{8,12}"),
    ("ID_CODE", ("ospital", "OSPITAL", "NHS", "nhs", "CHI", "chi", "atient", "ATIENT"), r"(?i:hospital|NHS|CHI|patient)[  ](?i:numbers?|nos?\.?)",
     r"[A-Z]?\d{6,10}|\d{3}[  ]\d{3}[  ]\d{4}"),
    ("ID_CODE", ("edicare", "EDICARE", "MBI"), r"(?:(?i:medicare)" + _NUM_MARK + r"|MBI)",
     r"[1-9][A-Z][A-Z0-9]\d-?[A-Z][A-Z0-9]\d-?[A-Z]{2}\d{2}"),
    ("ID_CODE", ("LEI",), r"LEI(?:[  ](?i:code|number|no\.?))?", r"[A-Z0-9]{18}\d{2}"),
    ("ID_CODE", ("U-N-S", "DUNS", "D&B"), r"(?:D-U-N-S|DUNS|D&B)" + _NUM_MARK, r"\d{2}-\d{3}-\d{4}|\d{9}"),
    ("ID_CODE", ("UTRN",), r"UTRN", r"\d{9}M[A-Z]"),
    ("ID_CODE", ("egistered", "EGISTERED", "ociety", "OCIETY"), r"(?i:registered[  ](?:under[  ])?(?:number|no\.?)|society[  ](?:number|no\.?))", r"IP\d{5}R"),
)
_CUE_ID_RES = tuple(
    (kind, gates, re.compile(r"(?<![\w\-])" + cue + _CUE_SEP + r"(?P<v>" + val + r")(?![\w]|[\-/]\w)"))
    for kind, gates, cue, val in _CUE_IDS)
_CUE_ID_GATE = tuple({g for _, gates, _, _ in _CUE_IDS for g in gates})
_SSN_LAST_RE = re.compile(
    r"(?<![\w])(?:(?i:SSN|social[  ]security(?:[  ]number)?)[  ](?i:ending|ends)(?:[  ](?i:in|with))?"
    r"|(?i:last[  ](?:four|4)(?:[  ]digits)?[  ]of[  ](?:(?:his|her|their|the|my)[  ])?(?:SSN|social[  ]security"
    r"(?:[  ]number)?))[  ]?(?:[:\-]|is|are)?)[  ]{0,2}(?P<v>(?:[xX*]{0,7}[\-  ]?){0,2}\d{4})(?![\w\-])")
# An account number of 10 digits right after the word "account" is an account, also when its digits could be a
# North American telephone number ("account 7714420061"): a telephone number in prose has separators or a cue.
_ACCOUNT_10_RE = re.compile(r"(?<![\w])(?i:account|acct\.?|a/c)" + _NUM_MARK + r"[  ]{0,2}[:#]?[  ]{0,2}"
                            r"(?P<v>[2-9]\d{9})(?![\w]|[\-/.]\d)")
# The second number of a pair after one label, with a note in brackets between ("Title numbers WK703915
# (leasehold) and WK12044 (freehold)"): the same letters in front, or digits only like the first.
_PAIR_NEXT_RE = re.compile(r"[  ]\([^()\n]{1,30}\)[  ](?:and|or|&)[  ](?P<v>[A-Z]{0,4}\d{4,12}[A-Z]?)(?![\w]|[\-/]\w)")
_SORT_PAIR_RE = re.compile(r"(?<![\w\-/])(?P<v>\d{2}-\d{2}-\d{2}[  ]?/?[  ]?\d{8})(?![\w\-/])")


@_not_french
def find_en_cue_ids(text: str) -> Iterator[Candidate]:
    """Rule 13: identifiers after a cue of a public numbering scheme, each with the shape its issuer gives it."""
    for kind, gates, rx in _CUE_ID_RES:
        if any(w in text for w in gates):
            for m in rx.finditer(text):
                yield Candidate(m.start("v"), m.end("v"), kind, True, _PRI, "en_label_id")
    if "SSN" in text or "ecurity" in text:
        for m in _SSN_LAST_RE.finditer(text):
            yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "en_label_id")
    if "ccount" in text or "cct" in text or "a/c" in text or "A/C" in text or "CCOUNT" in text:
        for m in _ACCOUNT_10_RE.finditer(text):
            yield Candidate(m.start("v"), m.end("v"), "ACCOUNT_NUMBER", True, _PRI, "en_label_id")
    if "-" in text:
        for m in _SORT_PAIR_RE.finditer(text):
            yield Candidate(m.start("v"), m.end("v"), "ACCOUNT_NUMBER", True, _PRI, "en_label_id")


DETECTORS_EN_IDS_R2 = (find_en_bracket_ids, find_en_account_endings, find_en_shaped_records, find_en_table_records,
                       find_en_issuer_numbers, find_en_handles_domains, find_en_birthdate_leaders, find_en_cue_ids)
for _f in DETECTORS_EN_IDS_R2:
    _f.langs = ("en",)  # type: ignore[attr-defined]
    _f.canary = False  # type: ignore[attr-defined]
