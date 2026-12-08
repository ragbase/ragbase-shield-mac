"""Identifiers, post codes and address lines of short English texts (0.4.5 round 3, lane "pii").

Registered from ``detectors.py`` (one line at its end, added to ``DETECTORS_EN``). Every function carries
``langs = ("en",)`` and ``canary = False``: a text read as French never runs it, and the last canary of any text stays
as before, so the French output cannot move. The rules read the shapes and the label words of everyday English
texts (forms, e-mails, messages, notices); they hold no value and no name of any data set. Examples are invented.

1. ``find_digit_chains``: a number of 9 to 20 digits, written in one piece or in groups ("+91 98765 43210",
   "(555) 0123456", "123.456.7890", "12345 67890", "4000000000000002") is an identifier: a phone, an account, a
   card, a tax or social number. Refused: an amount (currency mark before, "%" or a money word after, a decimal
   tail ".25"), a list of years, groups of one digit joined by spaces. The kind follows the label word before it
   (phone or card words); else ID_CODE, which the masker drops inside protected legal text.
2. ``find_code_tokens``: a code of capitals and digits in one token ("AB12345CD", "XK7714302", "Q4410837A") or in
   groups with one separator ("SMITH.701015.J9.9AB", "QW 123456 A9 999"): an id card, a passport, a licence. Refused:
   a number with a unit ("250MG", "1080P"), a word or a known acronym with a version or a year ("WINDOWS10"),
   the number of a standard ("ISO27001"), a hashtag ("#EXPO2030"), a CELEX number of EU law, a hex colour after
   "#".
3. ``find_cued_values``: the value after a label word of a document or a card ("passport", "driver's license",
   "ID card", "national ID", "tax ID", "social security number", "card ending in", "phone", "zip code",
   "postal code"), also when its shape alone is too short or too plain for rules 1 and 2 ("ending in 4417",
   "Tax ID: 51207", "call 555-0147", "postal code: 99999").
4. ``find_postcodes``: a full UK postcode ("ZZ9 9ZZ", Royal Mail format) or a full Canadian postal code ("K9Z 9Z9",
   Canada Post format) alone; the four digits of an Australian post code after a town and its state ("Dunvale NSW
   9999"); a US ZIP+4 ("99999-1234"). An Irish Eircode is read after its label (rule 3) and at the end of a street
   line (rule 5); alone it is left to ``detectors_addr_en.find_en_irish``, which asks for a locality or a label
   (two groups of letters and digits are as often a part number).
5. ``find_address_lines``: a street line of a letter or a form: a house number and a street name ending in a street
   word ("4821 Quillfern Road"), the street then "#742" or "No. 58", a post office box ("PO Box 12"), a numbered
   rural road after an address word
   ("at Range Road 274"), with the unit, the town and the post code that follow on the same line; the value of an
   "Address:", "Street:" or "Building No.:" field.
6. ``find_continental_lines``: a street line of continental Europe or Ireland ("Quillfernintie 4, 99530 Dunvaara,
   Finland", "ul. Quillfernska 12, 00-950 Dunbrovo", "12, rue des Quillferns, L-9999 Dunbourg", "Unit 9, Quillfern
   Business Park, Dublin 24, Ireland"): the post code and the town after a comma or at a line start are the anchor;
   the street parts before them and the country after them join the span.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator

from . import detectors as det
from .detectors import Candidate

__all__ = ["DETECTORS_PII_EN", "find_digit_chains", "find_code_tokens", "find_cued_values", "find_postcodes",
           "find_address_lines", "find_continental_lines", "find_split_emails"]



def _shared(name: str):
    """A helper of ``detectors.py`` that this module uses: its public name when the module has one, else its
    internal name (review of round 3, P15: ``detectors.py`` gets the public names at the integration; only this
    block changes then). Every helper of another module is bound here, at one place."""
    public = getattr(det, name.lstrip("_"), None)
    return public if public is not None else getattr(det, name)


_digit_run_starts = _shared("_digit_run_starts")
_digit_run_info = _shared("_digit_run_info")
_scan_at_stems = _shared("_scan_at_stems")
_scan_at_digit_runs = _shared("_scan_at_digit_runs")
_low_text = _shared("_low_text")
_all_finds = _shared("_all_finds")
_US_STATE_NAMES = _shared("_US_STATE_NAMES")
_en_county = _shared("_en_county")
_en_street_refused = _shared("_en_street_refused")
_en_weak_street = _shared("_en_weak_street")
_EN_YEAR_RE = _shared("_EN_YEAR_RE")

# A find of this module ranks under every other detector of the same span: the specific detectors keep their kind
# and their code when they read the same characters.
_PRI = 2
_SP = "[   ]"

# ---------------------------------------------------------------------------
# Shared word tests
# ---------------------------------------------------------------------------

_CURRENCY_BEFORE_RE = re.compile(
    r"(?:[$£€¥₹₩₽¢]|\b(?:Rs|INR|USD|EUR|GBP|CAD|AUD|NZD|CHF|JPY|CNY|SGD|HKD|ZAR|AED|SAR|dollars?|pounds?|euros?)"
    r")[   ]?\.?[   ]?\Z", re.IGNORECASE)
_AMOUNT_AFTER_RE = re.compile(
    r"[   ]?(?:%|percent\b|per[   ]cent\b|dollars?\b|pounds?\b|euros?\b|rupees?\b|cents?\b|pence\b|"
    r"USD\b|EUR\b|GBP\b|CAD\b|AUD\b|INR\b|shares?\b|units?\b|tonnes?\b|tons?\b|kg\b|km\b|mg\b|ml\b|mL\b|"
    r"grams?\b|litres?\b|liters?\b|miles?\b|metres?\b|meters?\b|people\b|users?\b|views?\b|downloads?\b|"
    r"visitors?\b|times\b|years?\b|bytes?\b)")
_PHONE_CUE_RE = re.compile(
    r"(?i)(?:\b(?:phone|telephone|tel|mobile|cell|cellphone|fax|whats ?app|hotline|helpline|call|calling|called|"
    r"dial|ring|sms|contact number|contact no|reach(?:ed)?(?: (?:me|us|him|her|them))? (?:at|on))\b\.?|\bph\b\.?)"
    r"[^\n.;]{0,24}\Z")
_CARD_CUE_RE = re.compile(
    r"(?i)\b(?:card|visa|master ?card|amex|american express|discover|maestro|debit|credit|ending (?:in|with)|"
    r"ends (?:in|with))\b[^\n.;]{0,24}\Z")


def _kind_by_cue(text: str, start: int) -> str:
    lo = max(0, start - 40)
    if _PHONE_CUE_RE.search(text, lo, start):
        return "PHONE"
    if _CARD_CUE_RE.search(text, lo, start):
        return "CARD"
    return "ID_CODE"


# The alphabetic currency codes of ISO 4217: the codes in use and the codes of the former currencies of Europe
# and of the countries whose courts and contracts still quote them. A code counts only in capitals, next to the
# number, never on a line written in capitals, and only when the number is written in groups of three digits
# (:func:`_iso_code_ok`, :func:`_iso_before`, :func:`_iso_after`). The marks and codes of ``_CURRENCY_BEFORE_RE`` count
# before every number, as before.
_ISO_4217 = frozenset("""
    AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN BWP BYN BZD CAD CDF CHF
    CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG
    HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA
    MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD
    RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SLL SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH
    UGX USD UYU UZS VES VND VUV WST XAF XCD XOF XPF YER ZAR ZMW ZWL
    ATS BEF BGL BYR CSD CSK CYP DDM DEM EEK ESP FIM FRF GRD HRK IEP ITL LTL LUF LVL MTL NLG PLZ PTE ROL RUR SIT SKK
    SUR TRL UAK XEU YUD YUM ZWD
""".split())
_ISO_BEFORE_RE = re.compile(r"(?<![\w.\-/@])(?P<c>[A-Z]{3})" + _SP + r"?\Z")
_ISO_AFTER_RE = re.compile(_SP + r"?(?P<c>[A-Z]{3})(?![\w\-/@])")
_CAPS_WORD_END_RE = re.compile(r"(?P<w>[A-Za-z]{2,})[^A-Za-z\n\r]{0,3}\Z")
_CAPS_WORD_START_RE = re.compile(r"[^A-Za-z\n\r]{0,3}(?P<w>[A-Za-z]{2,})")
# a number written with groups of three digits ("1 500 000 000", "1.500.000.000"): the way an amount is written
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:(?:[ \u00a0\u202f]\d{3}){2,}|(?:\.\d{3}){2,})")


def _iso_code_ok(code: str, v: str) -> bool:
    """``code`` is a currency code and the number ``v`` is written as an amount, in groups of three digits. Three
    capitals before a number in one piece are as often the label of a reference ("<label> 482211093"), and some
    codes are English words ("PLEASE TRY 07700 900123" holds a phone)."""
    return code in _ISO_4217 and _THOUSANDS_RE.fullmatch(v.strip()) is not None


def _iso_before(text: str, s: int, v: str) -> bool:
    """A currency code of ISO 4217 in capitals right before the number at ``s``; the word before the code is not
    written in capitals (a line in capitals holds no code)."""
    m = _ISO_BEFORE_RE.search(text, max(0, s - 4), s)
    if m is None or not _iso_code_ok(m.group("c"), v):
        return False
    prev = _CAPS_WORD_END_RE.search(text, max(0, m.start() - 24), m.start())
    return prev is None or not prev.group("w").isupper()


def _iso_after(text: str, e: int, v: str) -> bool:
    """The same right after the number that ends at ``e`` ("1 500 000 000 ITL")."""
    m = _ISO_AFTER_RE.match(text, e)
    if m is None or not _iso_code_ok(m.group("c"), v):
        return False
    nxt = _CAPS_WORD_START_RE.match(text, m.end())
    return nxt is None or not nxt.group("w").isupper()


def _amount_at(text: str, s: int, e: int) -> bool:
    if _CURRENCY_BEFORE_RE.search(text, max(0, s - 12), s):
        return True
    if _AMOUNT_AFTER_RE.match(text, e) is not None:
        return True
    v = text[s:e]
    return _iso_before(text, s, v) or _iso_after(text, e, v)


# A number of 12 digits or more is an amount only when it is written as one, in groups of three digits. In one
# piece it stays an identifier also after a currency mark (no amount of money is written with 12 digits and no
# thousands mark); a card is written in groups of four, a phone in uneven groups.
_DIGIT_NEXT_RE = re.compile(r"[^\n\r\d]{0,3}\d")


def _long_amount(text: str, s: int, e: int) -> bool:
    """A number of 12 digits or more at ``s`` is an amount: groups of three digits, a currency mark or word next
    to it, no phone or card word before it, and the currency after it does not open the next number ("card
    4000000000000002 EUR 50": the code belongs to "50")."""
    if _THOUSANDS_RE.fullmatch(text[s:e]) is None or _kind_by_cue(text, s) != "ID_CODE":
        return False
    if _CURRENCY_BEFORE_RE.search(text, max(0, s - 12), s) or _iso_before(text, s, text[s:e]):
        return True
    m = _AMOUNT_AFTER_RE.match(text, e)
    end = m.end() if m else None
    if end is None and _iso_after(text, e, text[s:e]):
        end = _ISO_AFTER_RE.match(text, e).end()  # type: ignore[union-attr]
    return end is not None and _DIGIT_NEXT_RE.match(text, end) is None


@lru_cache(maxsize=1)
def _english_words() -> frozenset:
    """Folded English words that are no name: the vocabulary, stop words and legal terms of the English bundle."""
    from .locale import bundle

    b = bundle("en")
    return frozenset(b.vocab | b.stopwords | b.legal_terms | b.months_days)


def _dictionary_word(low: str) -> bool:
    if low in _english_words():
        return True
    # no ``except ImportError``: with no dictionary module a word in capitals would read as an identifier and a
    # common word as a town, in silence. The import is here because ``en_cross_guard`` imports ``detectors``.
    from .en_cross_guard import dictionary_word

    return dictionary_word(low)


# ---------------------------------------------------------------------------
# 1. Digit chains
# ---------------------------------------------------------------------------

_SEP = "(?:[   ]?[.\\-\u2011–][   ]?|[   ])"
_CHAIN_RE = re.compile(
    r"(?<![\w%/@,+])"
    r"(?:\+" + _SP + r"?)?"
    r"(?:\(\d{1,5}\)" + _SEP + r"?|\d{1,20})"
    r"(?:(?:" + _SEP + r"|" + _SEP + r"?\(\d{1,5}\)" + _SEP + r"?)\d{1,10}){0,7}"
    r"(?![\w@]|[.,:/\-]?\d)"
)
_GROUP_RE = re.compile(r"\d+")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
# A chain never starts right after ".", ":" or "-" (the middle of a number, a time, a range), unless a label of
# letters stands right before that mark ("ID-482211093", "Ref:482211093", "No.482211093"). The label is a word of
# its own: no letter, digit, dot, slash, "@" or hyphen before it (a web address, a file name, a compound).
_GLUED_LABEL_RE = re.compile(r"(?<![\w./@\-])(?P<label>[A-Za-z]{1,12})[.:\-]\Z")
_CURRENCY_LABEL_RE = re.compile(
    r"(?i)(?:Rs|INR|USD|EUR|GBP|CAD|AUD|NZD|CHF|JPY|CNY|SGD|HKD|ZAR|AED|SAR|dollars?|pounds?|euros?)\Z")


def _glued_start_ok(text: str, s: int) -> bool:
    """The chain at ``s`` may start there: no ".", ":" or "-" right before it, or a letter label before that mark
    (never a currency: "USD:482211093" is an amount)."""
    if s == 0 or text[s - 1] not in ".:-":
        return True
    m = _GLUED_LABEL_RE.search(text, max(0, s - 14), s)
    return m is not None and _CURRENCY_LABEL_RE.fullmatch(m.group("label")) is None


def _chain_ok(text: str, m: "re.Match[str]") -> bool:
    v = m.group()
    groups = _GROUP_RE.findall(v)
    digits = sum(len(g) for g in groups)
    if not 9 <= digits <= 20:
        return False
    body = v.lstrip("+   ")
    seps = re.findall(r"[^\d()]+", body)
    spaced = any(sp.strip("   ") == "" for sp in seps)
    if spaced:
        lead = 1 if v.startswith("+") else 0
        if len(groups) > 6 or any(len(g) < 2 for g in groups[lead:]):
            return False
    if len(groups) >= 2 and all(len(g) == 4 and _YEAR_RE.fullmatch(g) for g in groups):
        return False  # "1990 2000 2010", "2010 - 2015 - 2020": years
    if len(groups) == 2 and len(seps) == 1 and seps[0] in (".", ",") and (
            len(groups[1]) <= 2 or (seps[0] == "." and len(groups[0]) <= 2 and not groups[0].startswith("0"))):
        return False  # "1234567.50", "3.482211093": an amount or a decimal ratio
    if spaced and not v.startswith(("+", "0")) and len(re.findall(r"\d\.\d{2}(?!\d)", v)) >= 2:
        return False  # "1500000.00 2800000.00": two decimal amounts in a row (not "+08.72 308 8891" or "00-35.80 54 11")
    if digits <= 11:
        if _amount_at(text, m.start(), m.end()):
            return False
    elif _long_amount(text, m.start() + (len(v) - len(body)), m.end()):
        return False  # "USD 482 211 093 017", "12 500 000 000 000 ITL": an amount at any length
    return True


# the number of a customs heading ("TARIC code 8708 70 10 15") or of an entry of a public register ("registered under
# No 012 345 678", "notice No 2023-123456", "trade mark No ..."): public, not the identifier of a person
_TARIFF_SHAPE_RE = re.compile(r"[1-9]\d{3}[ \u00a0\u202f]\d{2}[ \u00a0\u202f]\d{2}(?:[ \u00a0\u202f]\d{2})?")
_TARIFF_NEAR_RE = re.compile(r"(?i)\b(?:taric|cn|combined[ \u00a0\u202f]nomenclature|tariffs?|subheadings?|headings?|customs)\b")
_REGISTER_BEFORE_RE = re.compile(r"(?i)\b(?:under|notices?|trade[ \u00a0\u202f]?marks?|patents?|designs?|applications?)[ \u00a0\u202f]+"
                                 r"(?:nos?|numbers?)\.?[ \u00a0\u202f]*\Z")


def _public_number(text: str, s: int, v: str) -> bool:
    if _REGISTER_BEFORE_RE.search(text, max(0, s - 30), s):
        return True
    return _TARIFF_SHAPE_RE.fullmatch(v) is not None and _TARIFF_NEAR_RE.search(text, max(0, s - 300), s) is not None


def find_digit_chains(text: str) -> Iterator[Candidate]:
    """Rule 1: numbers of 9 to 20 digits (see the module notes)."""
    runs = _digit_run_starts(text)
    if runs is not None and len(runs) == 0:
        return
    starts: set[int] = set()
    cands: list["re.Match[str]"] = []
    if runs is None:
        pos = 0
        while True:
            mm = _CHAIN_RE.search(text, pos)
            if mm is None:
                break
            if _glued_start_ok(text, mm.start()):
                cands.append(mm)
                pos = max(mm.end(), mm.start() + 1)
            else:
                pos = mm.start() + 1  # as when the pattern itself refused this start: the next start is tried
    else:
        for p in runs:
            starts.add(p)
            if p >= 1 and text[p - 1] in "(":
                starts.add(p - 1)
            if p >= 1 and text[p - 1] == "+":
                starts.add(p - 1)
            if p >= 2 and text[p - 2] == "+" and text[p - 1] in "   ":
                starts.add(p - 2)
        last = -1
        for p in sorted(starts):
            if p < last:
                continue
            mm = _CHAIN_RE.match(text, p)
            # a start after ".", ":" or "-" with no label is no start: the next run of digits is tried, as when
            # the pattern itself refused it ("at 12:30 482211093", "Pages 4-6 482211093": the number after is read)
            if mm is not None and _glued_start_ok(text, mm.start()):
                if _chain_ok(text, mm):
                    cands.append(mm)
                    last = mm.end()
                elif not re.match(r"\d(?:[\-–]\d)?[ \u00a0\u202f]+\d{9}", mm.group()):
                    last = mm.end()
    for m in cands:
        s = m.start()
        if not _chain_ok(text, m) or _product_before(text, s):
            continue
        v = m.group()
        if _public_number(text, s, v):
            continue
        if re.fullmatch(r"\d{5}-\d{4}", v):
            yield Candidate(s, m.end(), "ADDRESS", True, _PRI, "pii_zip4")  # a US ZIP+4
            continue
        yield Candidate(s, m.end(), _kind_by_cue(text, s), True, _PRI, "pii_digits")


# ---------------------------------------------------------------------------
# 2. Codes of capitals and digits
# ---------------------------------------------------------------------------

_CODE_RE = re.compile(r"(?<![\w\-./@#&])(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z0-9]{6,24}(?![\w@]|[\-./][A-Za-z0-9])")
_HASH_CODE_RE = re.compile(r"(?<=#)(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z0-9]{6,24}(?![\w@]|[\-./][A-Za-z0-9])")
_UNIT_RE = re.compile(
    r"\d+(?:KM|KG|MG|ML|GB|MB|TB|KB|MHZ|GHZ|KHZ|HZ|KW|KWH|MW|MWH|GW|PX|DPI|FPS|MM|CM|HP|CC|MAH|LBS|OZ|PM|AM|"
    r"TH|ST|ND|RD|K|M|B|X|P|D|V|W|A|S|H|G|L)")
# Technical and public names are read by their shape, never by a list of tokens:
# the number of a standard after the letters of a standards body ("ISO27001", "IEC62304"; ISO, IEC, national
# bodies and the internet standards);
_STANDARD_RE = re.compile(r"(?:ISO|IEC|IEEE|ANSI|NIST|ASTM|DIN|BSI|AFNOR|CEN|ETSI|ITU|RFC|FIPS)\d{3,6}")
# a hashtag: a word of three letters or more with a short number at its end ("#EXPO2030", "#SHA256")
_HASHTAG_RE = re.compile(r"[A-Z]{3,}\d{1,4}")
# a word or a known acronym with a number of at most four digits ("WINDOWS10", "AGENDA2030", "HTTP2")
_WORD_NUM_RE = re.compile(r"([A-Z]{3,})(\d{1,4})")
_CELEX_RE = re.compile(r"[1-9]\d{4}[A-Z]{1,2}\d{4}")
_CHEM_RE = re.compile(r"C\d{1,3}H\d{1,3}(?:[A-Z][a-z]?\d{0,3})*")  # "C17H26O4": a chemical formula
# a bank's BIC (ISO 9362: bank, country, location, optional branch) names an institution, not a person
_BIC_RE = re.compile(r"[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?")
# the short code of a public form or a model ("IHT400", "SH01", "ET1", "XPS13"): two to four capitals and two or
# three digits
_FORM_CODE_RE = re.compile(r"[A-Z]{2,4}\d{2,3}")
_FORM_BEFORE_RE = re.compile(r"(?i)\b(?:forms?|schedule|model|version|type|series|flight|route|bus|room)[ \u00a0\u202f]*\Z")


# a product, part or stock code ("Part number QR41C55102 and TB09D77810"), a barcode or a book number: public
_PRODUCT_CUE_RE = re.compile(
    r"(?i)\b(?:part|parts|product|products|model|models|sku|skus|item|items|catalog|catalogue|stock|"
    r"ean|upc|gtin|barcode|isbn|issn|asin|firmware|software|version|release|build|order|orders|invoice|invoices|"
    r"ticket|tickets|tracking|shipment|shipments|booking|container|containers|campaign|promo|coupon|project|"
    r"projects|job|jobs|po|purchase[ \u00a0\u202f]order|bill[ \u00a0\u202f]of[ \u00a0\u202f]lading|awb|waybill|flight|vessel|"
    r"voyage|sprint|release|epic|story|issue|build|meeting|conference|webinar|dial-in|passcode)\b"
    r"(?:[ \u00a0\u202f]*(?:numbers?|nos?\.?|#|codes?|ids?|refs?\.?|:))*[ \u00a0\u202f:#\-]*"
    r"(?:(?-i:[A-Z0-9][A-Z0-9\-./]*)(?:,|[ \u00a0\u202f]+and|[ \u00a0\u202f]+or)?[ \u00a0\u202f]+){0,3}\Z")
_DATE_VALUE_RE = re.compile(r"(?:19|20)\d{2}[\-/.]\d{1,2}[\-/.]\d{1,2}|\d{1,2}[\-/.]\d{1,2}[\-/.](?:19|20)?\d{2}\b")
_LETTER_YEAR_RE = re.compile(r"[A-Z]{1,4}(?:19|20)\d{2}|(?:19|20)\d{2}[A-Z]{1,2}\d?|Q[1-4](?:19|20)\d{2}")
# "FY2026", "EX2019", "2023Q2", "Q42025": a year or a quarter with letters


def _product_before(text: str, start: int) -> bool:
    return _PRODUCT_CUE_RE.search(text, max(0, start - 60), start) is not None


@lru_cache(maxsize=1)
def _acronyms() -> frozenset:
    from .locale import bundle

    return frozenset(bundle("en").acronyms)


def _word_or_acronym(letters: str) -> bool:
    """``letters`` (three capitals or more) are an English word or a known acronym of the bundle, and no label
    word of an identifier ("SSN", "PIN", "IBAN": the digits after one are the identifier)."""
    low = letters.lower()
    if _dictionary_word(low):
        return True
    return low in _acronyms() and low not in _ID_ACRONYMS and _CUE_RE.fullmatch(letters) is None


# acronyms that label an identifier or a secret
_ID_ACRONYMS = frozenset({"ids", "pin", "pins", "otp", "iban", "bic", "dob", "pob", "zip", "sso", "mfa", "nino", "itin",
                          "ssn", "ein", "tin", "vat", "nhs", "dvla", "hmrc", "irs", "ssa"})


def _code_ok(v: str, text: str = "", start: int = 0) -> bool:
    digits = sum(ch.isdigit() for ch in v)
    if digits < 2 and not (digits >= 1 and len(v) >= 8):
        return False
    if _LETTER_YEAR_RE.fullmatch(v):
        return False
    if text and _product_before(text, start):
        return False
    if _STANDARD_RE.fullmatch(v) or _UNIT_RE.fullmatch(v) or _CELEX_RE.fullmatch(v) or _FORM_CODE_RE.fullmatch(v) \
            or _CHEM_RE.fullmatch(v):
        return False
    if text and start > 0 and text[start - 1] == "#" and _HASHTAG_RE.fullmatch(v):
        return False
    if _BIC_RE.fullmatch(v) and digits <= 2:
        return False
    if text and _FORM_BEFORE_RE.search(text, max(0, start - 12), start):
        return False
    m = _WORD_NUM_RE.fullmatch(v)
    if m and _word_or_acronym(m.group(1)):
        return False  # "WINDOWS10", "AGENDA2030", "HTTP2": a word or a known acronym with a number
    m = re.fullmatch(r"(\d{1,4})([A-Z]{3,})", v)
    if m and _dictionary_word(m.group(2).lower()):
        return False  # "24HOURS", "3DAYS"
    return True


# the first group: five capitals, a group with a digit, or two to four capitals when a later group holds the
# digits ("QW 123456 A9 999": the letters are a part of the code)
_CHAIN_CODE_RE = re.compile(
    r"(?<![\w\-./@#])(?:[A-ZÀ-Þ]{5}|[A-Z]{2,4}|[A-Z0-9]{0,7}\d[A-Z0-9]{0,7})(?P<sep>[ .\-  ]|[   ][\-–][   ])[A-Z0-9]{1,8}(?:(?P=sep)[A-Z0-9]{1,8}){1,4}"
    r"(?![\w@]|[\-.][A-Za-z0-9])")


# a UK National Insurance number written in groups: two letters, six digits in one, two or three groups, one
# letter ("AB 123456 C", "AB 12 34 56 C"); the letters are tested by ``detectors.nino_valid`` (HMRC rules)
_NINO_GROUPS_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}(?:SP\d{6}|SP\d{2}SP\d{4}|SP\d{4}SP\d{2}|(?:SP\d{2}){3})SP[A-D](?![A-Za-z0-9])"
    .replace("SP", "[   ]"))


def _chain_code_ok(v: str, sep: str) -> bool:
    parts = v.split(sep)
    digits = sum(ch.isdigit() for ch in v)
    letters = sum(ch.isalpha() for ch in v)
    if digits < 6 or letters < 2:
        return False
    mixed = any(any(c.isdigit() for c in p) and any(c.isalpha() for c in p) for p in parts)
    lead = parts[0].isalpha() and 4 <= len(parts[0]) <= 6 and parts[1].isdigit() and len(parts[1]) >= 5
    long_digits = max((len(p) for p in parts if p.isdigit()), default=0) >= 5
    if not ((mixed and long_digits) or lead):
        return False  # "OOH-SPOT-Q1-2025-01": a campaign or a stock code of short groups
    if sep.strip() == "":
        for p in parts:
            if p.isalpha() and len(p) >= 2 and _dictionary_word(p.lower()) and p not in parts[:1]:
                return False  # a word of the sentence written in capitals
    return True


_LEAD_LETTERS_RE = re.compile(r"(?P<w>[A-Z]{2,4})(?P<sep>[ .\-\u00a0\u202f]|[ \u00a0\u202f][\-–][ \u00a0\u202f])")


def _label_letters(letters: str) -> bool:
    """Two to four capitals before a spaced code are a word, a known acronym or a label word, not a part of the
    code ("REF", "THE", "ID", "TAX")."""
    low = letters.lower()
    return (low in _english_words() or low in _acronyms() or low in _LABEL_ABBREVIATIONS
            or (len(low) >= 3 and _dictionary_word(low)))


# the short forms of the label words of a number ("Ref", "No", "Tel")
_LABEL_ABBREVIATIONS = frozenset({"ref", "refs", "no", "nos", "nr", "num", "tel", "fax", "acc", "acct", "reg", "doc",
                                  "docs", "ext", "id", "ids"})


# 0.4.6 (Track 4): structured UK/Canadian/international driver licence codes with mixed or doubled separators
# ("HANS- 762251 H9 591", "ANCA--171133-A9-927", "DIEU-520034D9269", "GEORG.500089.G9.467").
_DL_STRUCTURED_RE = re.compile(
    r"(?<![\w\-./@#])[A-ZÀ-Þ]{4,5}(?:--?|-[ \u00a0\u202f]|[ \u00a0\u202f.]|[ \u00a0\u202f]-[ \u00a0\u202f])"
    r"\d{6,7}[ \u00a0\u202f.\-]?[A-Z]\d[ \u00a0\u202f.\-]?\d{3}(?![\w@])")
# 0.4.6 (Track 4): random unpronounceable 9-14 char ALL-CAPS ID strings ("BYDJMWOZHR", "REENVVXOHN", "YJWJFFEKYGKHK")
# in short mixed-case prose (never on ALL-CAPS heading lines, never dictionary/place/org/acronym words).
_RANDOM_CAPS_ID_RE = re.compile(r"(?<![A-Za-z0-9\-./@#])[A-Z]{9,14}(?![A-Za-z0-9@])")
_CONSONANT4_RE = re.compile(r"[BCDFGHJKLMNPQRSTVWXZ]{4}")
_COMMON_DIGRAPH_RE = re.compile(r"CH|SH|TH|PH|GH|CK|NG|ST|TR|PR|CR|BR|GR|FR|DR|PL|CL|BL|GL|FL|SP|SC|SK|SL|SM|SN|SW|NT|ND|NC|MP|RT|RD|RN|RL|RM|RK|RS|LT|LD|LN|LM|LK|LS|CT|PT|FT|XT|NS|NF|NV|MN|NN|LL|SS|TT|RR|PP|CC|FF|GG|BB|DD")
_PERSONAL_ID_CUE_RE = re.compile(
    r"(?i)\b(?:your|their|my|his|her|latest|valid|recent|required|copy[ \u00a0\u202f]+of|proof[ \u00a0\u202f]+of|"
    r"such[ \u00a0\u202f]+as|reference|update|provide|including|confirm|file)[ \u00a0\u202f]+"
    r"(?:(?:your|their|my|the|old|new|latest)[ \u00a0\u202f]+)?(?:[A-Z0-9]{6,16}[ \u00a0\u202f]+and[ \u00a0\u202f]+)?\Z")
_ADJ_CAPS_BEFORE_RE = re.compile(r"[A-Z]{2,}[ \u00a0\u202f]+\Z")
_ADJ_CAPS_AFTER_RE = re.compile(r"[ \u00a0\u202f]+[A-Z]{2,}(?![a-z])")


def _random_caps_id_ok(text: str, s: int, e: int, v: str) -> bool:
    if not _letter_code_ok(v):
        return False
    # Never split an ALL-CAPS company name or heading ("<NAME> TIMBER MERCHANTS LIMITED")
    if _ADJ_CAPS_BEFORE_RE.search(text, max(0, s - 24), s) or _ADJ_CAPS_AFTER_RE.match(text, e):
        return False
    # Never fire on an ALL-CAPS heading line
    ls = text.rfind("\n", 0, s) + 1
    le = text.find("\n", e)
    line = text[ls:len(text) if le < 0 else le]
    if not any(c.islower() for c in line):
        return False
    vowels = sum(c in "AEIOU" for c in v)
    # Either very low vowel ratio (< 22%) or a 4-consonant cluster with no ordinary English digraphs
    if vowels / len(v) < 0.22:
        return True
    for cm in _CONSONANT4_RE.finditer(v):
        if _COMMON_DIGRAPH_RE.search(cm.group()) is None:
            return True
    return len(v) == 10 and vowels <= 3 and _PERSONAL_ID_CUE_RE.search(text, max(0, s - 56), s) is not None


_ALPHA_DIGIT_RE = re.compile(r"[A-Z]\d|\d[A-Z]")
_FIVE_DIGITS_RE = re.compile(r"\d{5}")
_UPPER_CHAR_RE = re.compile(r"[A-ZÀ-Þ]")
_TWO_UPPER_RE = re.compile(r"[A-Z]{2}")


def find_code_tokens(text: str) -> Iterator[Candidate]:
    """Rule 2: codes of capitals and digits (see the module notes)."""
    dinfo = _digit_run_info(text)
    if dinfo is not None:
        if not dinfo.starts:
            if len(text) <= 4000 and any(c.islower() for c in text) and _TWO_UPPER_RE.search(text):
                for m in _RANDOM_CAPS_ID_RE.finditer(text):
                    if _random_caps_id_ok(text, m.start(), m.end(), m.group()):
                        yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_code")
            return
    elif not any(c.isdigit() for c in text):
        return
    n_text = len(text)
    if n_text <= 4000 and any(c.islower() for c in text) and _TWO_UPPER_RE.search(text):
        for m in _RANDOM_CAPS_ID_RE.finditer(text):
            if _random_caps_id_ok(text, m.start(), m.end(), m.group()):
                yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_code")
    if dinfo is None or dinfo.max_ad_tok >= 6:
        ad_wins: list[list[int]] = []
        if dinfo is not None:
            for p in dinfo.ad_positions:
                ws = max(0, p - 26)
                we = min(n_text, p + 26)
                if ad_wins and ws <= ad_wins[-1][1]:
                    if we > ad_wins[-1][1]:
                        ad_wins[-1][1] = we
                else:
                    ad_wins.append([ws, we])
        else:
            for am in _ALPHA_DIGIT_RE.finditer(text):
                ws = max(0, am.start() - 26)
                we = min(n_text, am.end() + 26)
                if ad_wins and ws <= ad_wins[-1][1]:
                    if we > ad_wins[-1][1]:
                        ad_wins[-1][1] = we
                else:
                    ad_wins.append([ws, we])
        if ad_wins:
            if dinfo is None or dinfo.max_ad_tok >= 8:
                for ws, we in ad_wins:
                    for m in _CODE_RE.finditer(text, ws, we):
                        if len(m.group()) >= 8 and _code_ok(m.group(), text, m.start()):
                            yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_code")
            if "#" in text:
                for ws, we in ad_wins:
                    for m in _HASH_CODE_RE.finditer(text, ws, we):
                        v = m.group()
                        if (len(v) in (6, 8) and re.fullmatch(r"[0-9A-F]+", v)) or not _code_ok(v, text, m.start()):
                            continue  # "#FF5733": a colour
                        yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_code")
    # Every valid _chain_code_ok match holds a pure-digit part of at least 5 digits AND at least 2 uppercase
    # letters within ~70 chars, so skipping windows without 2 uppercase letters avoids scanning phone-heavy logs.
    chain_wins: list[list[int]] = []
    five_iter = dinfo.five_runs if dinfo is not None else ((dm.start(), dm.end()) for dm in _FIVE_DIGITS_RE.finditer(text))
    for ds, de in five_iter:
        ws = max(0, ds - 75)
        we = min(n_text, de + 75)
        u1 = _UPPER_CHAR_RE.search(text, ws, we)
        if u1 is None or _UPPER_CHAR_RE.search(text, u1.end(), we) is None:
            continue
        if chain_wins and ws <= chain_wins[-1][1]:
            if we > chain_wins[-1][1]:
                chain_wins[-1][1] = we
        else:
            chain_wins.append([ws, we])
    for ws, we in chain_wins:
        for dm in _DL_STRUCTURED_RE.finditer(text, ws, we):
            yield Candidate(dm.start(), dm.end(), "ID_CODE", True, _PRI, "pii_code_chain")
        pos = ws
        while pos < we:
            m = _CHAIN_CODE_RE.search(text, pos, we)
            if m is None:
                break
            pos = m.end()
            lead = _LEAD_LETTERS_RE.match(m.group())
            if lead and lead.group("sep").strip() == "" and _label_letters(lead.group("w")):
                # "REF 701015 J9 999": the first word is a word of the sentence or a label, the code starts after it
                pos = m.start() + lead.end()
                continue
            if _chain_code_ok(m.group(), m.group("sep")):
                if not _product_before(text, m.start()):
                    yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_code_chain")
            elif lead:
                pos = m.start() + lead.end()  # the letters are no part of a code: read the groups after them
    if _TWO_UPPER_RE.search(text):
        for m in _scan_at_digit_runs(_NINO_GROUPS_RE, text, (3,)):  # two letters and a space before the digits
            if det.nino_valid(m.group().replace("\u00a0", " ").replace("\u202f", " ")):
                yield Candidate(m.start(), m.end(), "ID_CODE", True, _PRI, "pii_nino_groups")


# ---------------------------------------------------------------------------
# 3. Values after a label word
# ---------------------------------------------------------------------------

_CUE_RE = re.compile(
    r"(?i)(?<![\w])(?:"
    r"(?P<doc>passports?|driv(?:er|ing|ers|er['’]s)[   \-]?licen[cs]es?|(?P<bare>licen[cs]e)|(?-i:DL)(?!-)|"
    r"(?:national|citizen|voter|resident|residence|government|state|personal|student|employee|staff|member|"
    r"patient|military)[   \-](?:issued[   \-])?(?:id|identity|identification)(?:[   \-]card)?|"
    r"id(?:entity)?[   \-]card|identification(?:[   \-](?:number|no\.?|card|code))?|"
    r"(?-i:ID)[   \-]?(?:number|no\.?|#)|aadhaa?r|(?-i:PAN)(?:[   \-]card)?|(?-i:NRIC|CNIC|NIC|DNI|NIE|CURP|RFC)|"
    r"tax(?:payer)?[   \-]?(?:id(?:entification)?|identifier|number|no\.?|reference|ref\.?|code|file|"
    r"registration)|(?-i:TIN|TFN|EIN|UTR|NIF|GSTIN|ITIN)|"
    r"social[   \-](?:security|insurance)|(?-i:SSN|SIN|NIN|NINO)|national[   \-]insurance|"
    r"medicare|health[   \-](?:card|insurance|number))"
    r"|(?P<card>(?:credit|debit|bank|payment|visa|master[   \-]?card|amex)[   \-]?card|"
    r"card[   \-](?:number|no\.?|#|ending)|"
    r"ending[   \-](?:in|with)|ends[   \-](?:in|with))"
    r"|(?P<phone>phone|telephone|tel\.?|mobile|cell(?:phone)?|fax|whats[   \-]?app|hotline|helpline|"
    r"contact[   \-](?:number|no\.?)|call(?:ing)?|reach(?:ed)?(?:[   \-](?:me|us|him|her|them))?"
    r"[   \-](?:at|on))"
    r"|(?P<zip>zip(?:[   \-‑]?codes?)?(?:[   ]+(?:areas?|districts?|zones?))?|postal[   \-‑]codes?|postal[   ](?:regions?|areas?|districts?|zones?)|post[   \-‑]?codes?|pin[   \-‑]?codes?|eircodes?)"
    r")(?![\w])")
# the first letters of every label word of ``_CUE_RE`` (speed: the pattern is tried only at the words holding one);
# case-sensitive (?-i:...) acronyms stay in _CUE_CASED_STEMS so lowercase words like "said"/"paid"/"tin" never fire.
_CUE_STEMS = ("passport", "driv", "licen", "national", "citizen", "voter", "resident", "government", "state",
              "personal", "student", "employee", "staff", "member", "patient", "military", "id card", "id-card",
              "id\u00a0card", "id\u202fcard", "identity", "identification", "aadha", "tax", "social", "medicare",
              "health", "credit", "debit", "bank", "payment", "visa", "master", "amex", "card", "ending", "ends",
              "phone", "tel", "mobile", "cell", "fax", "whats", "hotline", "helpline", "contact", "call", "reach",
              "zip", "post", "pin", "eircode")
_CUE_CASED_STEMS = ("DL", "ID", "PAN", "NRIC", "CNIC", "NIC", "DNI", "NIE", "CURP", "RFC", "TIN", "TFN", "EIN",
                    "UTR", "NIF", "GSTIN", "ITIN", "SSN", "SIN", "NIN")
_GAP_RE = re.compile(
    r"(?i)(?:[ \t  ]*(?:\([A-Za-z \u00a0\u202f]*(?-i:[a-z])[A-Za-z \u00a0\u202f]{1,26}\)|_{2,40}|\*{1,2}|[:#=(\-–—]|\b(?:numbers?|nos?|num|is|was|of|reads?|reading|ending|in|with|on|"
    r"file|as|at|provided|given|below|card|details?|records?|reference|ref|area|region)\b\.?)){0,5}[ \t  ]*")
# after a post code label also a bracket, form underscore blanks, a comma and the words of an example or a zone
# ("Postal code (ZIP): 99999", "Postal Code: __________ (e.g., V3T)", "postal codes (212663)")
_ZIP_GAP_RE = re.compile(
    r"(?i)(?:[ \t\u00a0\u202f]*(?:_{2,40}|\*{1,2}|[:#=()\-–—,]|\b(?:numbers?|nos?|is|was|of|in|areas?|zones?|districts?|regions?|such|as|"
    r"e\.g|like|reads?)\b\.?)){0,6}[ \t\u00a0\u202f]*")
_ID_VALUE_RE = re.compile(r"\+?[A-Z0-9](?:[A-Z0-9]|[ .\-/  ](?=[A-Z0-9])){2,30}")
_PHONE_VALUE_RE = re.compile(
    r"\+?[   ]?(?:\(\d{1,5}\)[ .\-  ]?)?\d(?:\d|[ .\-  ](?=\d)|[   ]?\(\d{1,5}\)[   ]?){5,22}"
    r"(?![\w])")
# an Irish Eircode: a routing key (one letter and two digits, or "D6W") and four characters of the Eircode set;
# read only after a post code label or at the end of a street line
_EIRCODE = r"(?:[AC-FHKNPRTV-Y]\d{2}|D6W)[ \u00a0\u202f]?[0-9AC-FHKNPRTV-Y]{4}"
_ZIP_VALUE_RE = re.compile(
    r"(?:" + _EIRCODE + r"|\d{5}(?:[ \-]\d{4})?|\d{6}|\d{3}[   ]\d{3}|\d{4}(?:[   ]?[A-Z]{2})?|"
    r"[A-Z]{1,2}\d[A-Z\d]?(?:[   ]?\d[A-Z]{2})?|[A-Z]\d[A-Z](?:[ \-  ]?\d[A-Z]\d)?)(?![\w\-])")


# an Indian PIN code (six digits, also "999 999"); the secret number after "PIN code"
_PIN_POSTAL_RE = re.compile(r"\d{6}|\d{3}[ \u00a0\u202f]\d{3}")
_PIN_SECRET_RE = re.compile(r"\d{4,8}(?![\w\-])")
# the gap after a label holds a number word or a field mark ("licence number", "Licence: ", "licence #")
_LABEL_GAP_RE = re.compile(r"(?i)[:#=]|\b(?:numbers?|nos?|num)\b")


def _trim_value(v: str) -> str:
    """Drop the trailing groups that are plain capital words ("123-45-6789 DOB" keeps the number)."""
    parts = re.split(r"([   ]+)", v)
    while len(parts) > 1 and parts[-1].isalpha():
        parts = parts[:-2]
    return "".join(parts).rstrip(" .-/  ")


def _id_value(v: str) -> bool:
    digits = sum(c.isdigit() for c in v)
    letters = sum(c.isalpha() for c in v)
    if digits >= 4:
        return True
    return digits >= 1 and letters >= 1 and len(v.replace(" ", "")) >= 5


# a value of capital letters only after a document word (a passport, a licence, an identity card)
_DOC_LETTERS_CUE_RE = re.compile(r"(?i)passport|licen[cs]e|\bdl\b|card|national|citizen|voter|resident|identi")
_LETTER_CODE_RE = re.compile(r"[A-Z]{6,20}(?![\w\-])")


def _letter_code_ok(v: str) -> bool:
    low = v.lower()
    if _dictionary_word(low) or low in _english_words():
        return False  # "ID card: REQUIRED", "licence SUSPENDED": a word in capitals
    from .locale import bundle

    b = bundle("en")
    return low not in b.acronyms and low not in b.vocab and low not in b.places and low not in b.org_generic


# the value written before its label word ("bring your 51207733 driver's license", "AB1234567 passport")
_CUE_AFTER_RE = re.compile(
    r"(?<![\w\-./@])(?P<v>\d{6,20}|(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,20})" + _SP + r"+(?i:"
    r"(?:driv(?:er|ing|ers|er['’]s)" + _SP + r"?licen[cs]e|passport|(?:national" + _SP + r")?id(?:entity)?" + _SP
    + r"card|national" + _SP + r"id|tax" + _SP + r"(?:id|number|identification)|social" + _SP
    + r"(?:security|insurance)" + _SP + r"(?:number|no)|licen[cs]e" + _SP + r"(?:number|no))\b)")


_CUE_AFTER_SUBS = ("licen", "passport", "card", "national", "tax", "social", "insurance")
_PERSONAL_DIGIT_ID_RE = re.compile(
    r"(?i)(?<![\w])(?:(?:copy|proof)[ \u00a0\u202f]+of[ \u00a0\u202f]+(?:your|their|my|his|her|the)|"
    r"(?:including|update|reference|provide|confirm|bring|enter|send)[ \u00a0\u202f]+(?:your|their|my|his|her|the)"
    r"(?:[ \u00a0\u202f]+(?:latest|valid|recent|current|new))?|"
    r"(?:^|[\n\r])[ \t]*[\-•][ \t]*(?:valid|recent|latest)|"
    r"and[ \u00a0\u202f]+your|partner[ \u00a0\u202f]+ids?)[ \u00a0\u202f]+(?P<v>\d{8,9})(?![\w.\-,]\d|[\w])")
_AREA_PC_RE = re.compile(
    r"(?<![\w])(?:"
    r"(?i:(?:in|across|within|from)[ \u00a0\u202f]+(?:the[ \u00a0\u202f]+)?)(?P<pc>[A-PR-UWYZ][A-HK-Y]?\d[A-HJKPSTUW\d]?|[A-Z]\d[A-Z]|\d{5,6})"
    r"(?=[ \u00a0\u202f]+(?i:areas?|districts?|zones?|regions?|borders?|postcodes?)\b)"
    r")|(?<![\w])(?i:(?:address[ \u00a0\u202f]+(?:at|in)|utility[ \u00a0\u202f]+bill[ \u00a0\u202f]+for|need[ \u00a0\u202f]+your|include[ \u00a0\u202f]+your|"
    r"enter[ \u00a0\u202f]+code|neighbou?rhoods?[ \u00a0\u202f]+such[ \u00a0\u202f]+as|shipped[ \u00a0\u202f]+to|coordinates[ \u00a0\u202f]+as|"
    r"plot[ \u00a0\u202f]+allocation[ \u00a0\u202f]+is|industrial[ \u00a0\u202f]+area[ \u00a0\u202f]*[–—\-]|"
    r"code:[ \u00a0\u202f]*_{3,40})[ \u00a0\u202f]+)(?P<pc_b>[A-PR-UWYZ][A-HK-Y]?\d{1,2}|[A-Z]\d[A-Z]|\d{5,6})(?![\w\-])")
_BLANK_PC_RE = re.compile(r"_{6,40}[ \u00a0\u202f]{1,4}(?P<pc>[A-CEGHJ-NPR-TVXY]\d[A-CEGHJ-NPR-TV-Z]|[A-PR-UWYZ][A-HK-Y]?\d{1,2})(?=[ \t]*[\n\r]|$)")


def find_cued_values(text: str) -> Iterator[Candidate]:
    """Rule 3: the value after a label word (see the module notes)."""
    if "\\n" in text:
        text = text.replace("\\n", " \n")
    if not any(c.isdigit() for c in text) and not _DOC_LETTERS_CUE_RE.search(text):
        return  # with no digit only a code of capital letters after a document word can be found
    low_text = _low_text(text)
    if any(s in low_text for s in _CUE_AFTER_SUBS):
        for m in _CUE_AFTER_RE.finditer(text):
            v = m.group("v")
            if v.isdigit() or _code_ok(v, text, m.start()):
                yield Candidate(m.start("v"), m.end("v"), "ID_CODE", True, _PRI, "pii_id_cue_after")
    # 0.4.6 (Track 4): personal 8-9 digit IDs after possessive/document cues ("copy of their 90494341",
    # "including your 24234994", "Update your 68946881", "reference your 90610405") in short texts.
    if len(text) <= 4000 and any(c.isdigit() for c in text):
        for m in _PERSONAL_DIGIT_ID_RE.finditer(text):
            s, e = m.start("v"), m.end("v")
            if not _amount_at(text, s, e) and not _DATE_VALUE_RE.match(m.group("v")):
                yield Candidate(s, e, "ID_CODE", True, _PRI, "pii_id_cue")
        for m in _AREA_PC_RE.finditer(text):
            grp = "pc" if m.group("pc") is not None else "pc_b"
            s, e = m.start(grp), m.end(grp)
            pc = m.group(grp)
            if not _amount_at(text, s, e) and not _EN_YEAR_RE.fullmatch(pc):
                yield Candidate(s, e, "ADDRESS", True, _PRI, "pii_zip")
        if "______" in text:
            for m in _BLANK_PC_RE.finditer(text):
                yield Candidate(m.start("pc"), m.end("pc"), "ADDRESS", True, _PRI, "pii_zip")
    for m in _scan_at_stems(_CUE_RE, text, _CUE_STEMS, _CUE_CASED_STEMS):
        g = (_ZIP_GAP_RE if m.group("zip") else _GAP_RE).match(text, m.end())
        p = g.end() if g else m.end()
        gap_txt = text[m.end():p]
        if p - m.end() > (60 if "_" in gap_txt else 36):
            continue
        if m.group("zip"):
            z = _ZIP_VALUE_RE.match(text, p)
            if m.group("zip")[:3].lower() == "pin" and not (z and _PIN_POSTAL_RE.fullmatch(z.group())):
                # "PIN code: 4417": the secret number of a card or a door, not a post code (an Indian PIN code
                # has six digits). The value is masked as an identifier, not as an address.
                sec = _PIN_SECRET_RE.match(text, p)
                if sec:
                    yield Candidate(sec.start(), sec.end(), "ID_CODE", True, _PRI, "pii_pin_cue")
                continue
            if z and any(c.isdigit() for c in z.group()):
                yield Candidate(z.start(), z.end(), "ADDRESS", True, _PRI, "pii_zip")
            continue
        if m.group("phone"):
            ph = _PHONE_VALUE_RE.match(text, p)
            if ph:
                v = ph.group().rstrip(" .-  ")
                if sum(c.isdigit() for c in v) >= 7 and not _amount_at(text, p, p + len(v)):
                    yield Candidate(p, p + len(v), "PHONE", True, _PRI, "pii_phone_cue")
            continue
        iv = _ID_VALUE_RE.match(text, p)
        if not iv:
            continue
        v = _trim_value(iv.group())
        if m.group("bare") and not _LABEL_GAP_RE.search(text, m.end(), p) \
                and 0 < sum(c.isdigit() for c in v) < 4:
            continue  # "the licence A1B2C of the software": "licence" alone, with no "driving", no "number" and no
            # field mark, names an identity paper only before a value with four digits or more (or a code of
            # capital letters, below)
        if v and not _id_value(v) and m.group("doc") and _DOC_LETTERS_CUE_RE.search(m.group("doc")):
            lv = _LETTER_CODE_RE.match(text, p)
            if lv and _letter_code_ok(lv.group()):
                # "ID card: QWERTYUIOP", "driver's license – QWERTYUIOP": after a document word the value is the
                # identifier also with no digit
                yield Candidate(p, lv.end(), "ID_CODE", True, _PRI, "pii_id_cue_letters")
            continue
        if not v or not _id_value(v) or re.match(r"OJ(?:[ \u00a0\u202f][A-Z])?[ \u00a0\u202f]\d", v):
            continue  # "driving licences (OJ L 403, ...)": the reference of the Official Journal
        if m.group("card"):
            if sum(c.isdigit() for c in v) < 4 or any(c.isalpha() for c in v) or re.fullmatch(r"(?:19|20)\d{2}", v):
                continue  # "Her visa ending in 2027": a year
            yield Candidate(p, p + len(v), "CARD", True, _PRI, "pii_card_cue")
            continue
        if _amount_at(text, p, p + len(v)) or re.fullmatch(r"(?:19|20)\d{2}", v) or _DATE_VALUE_RE.match(v):
            continue
        yield Candidate(p, p + len(v), "ID_CODE", True, _PRI, "pii_id_cue")


# ---------------------------------------------------------------------------
# 4. Post codes alone
# ---------------------------------------------------------------------------

_UK_POSTCODE_RE = re.compile(
    r"(?<![\w\-/])(?:[A-PR-UWYZ][A-HK-Y]?\d[A-HJKPSTUW\d]?|GIR)[   ]?\d[ABD-HJLNP-UW-Z]{2}(?![\w\-/])")
_CA_POSTCODE_RE = re.compile(
    r"(?<![\w\-/])[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][   \-]?\d[ABCEGHJ-NPRSTV-Z]\d(?![\w\-/])")


# an Indian PIN code after a town and a dash ("Quillnagar – 999999"), a post code in brackets after a town
# ("Dunbrook (K9Z)", "Brackenmoor (ZZ99)", "Dunvaara (99999)")
_TOWN_DASH_PIN_RE = re.compile(
    r"(?<![\w'’\-])(?P<town>[A-Z][a-z]{2,24}(?:[ \u00a0\u202f]+[A-Z][a-z]{2,24})?)[ \u00a0\u202f]*[–—\-][ \u00a0\u202f]*"
    r"(?P<pc>\d{6}|\d{3}[ \u00a0\u202f]\d{3})(?![\w\-.,]\d|[\w\-])")
_TOWN_BRACKET_PC_RE = re.compile(
    r"(?<![\w'’\-])(?P<town>(?:(?:Port|Fort|Mount|Saint|Sainte|New|North|South|East|West|Great|Little|Old|Royal|Grand|Upper|Lower|Lake|Cape|Point)[ \u00a0\u202f]+)?[A-Z][a-z]{2,24}(?:(?:-(?:on|upon|under|in|by)-|[ \u00a0\u202f]+(?:East|West|North|South|Town|City|Park|Hill|Springs|Bay|Falls))[A-Z]?[a-z]{0,24})?)"
    r"[ \u00a0\u202f]*\([ \u00a0\u202f]*(?P<pc>[A-Z]{1,2}\d[A-Z\d]?(?:[ \u00a0\u202f]?\d[A-Z]{2})?|"
    r"[A-CEGHJ-NPR-TVXY]\d[A-CEGHJ-NPR-TV-Z](?:[ \u00a0\u202f]?\d[A-CEGHJ-NPR-TV-Z]\d)?|\d{5}|\d{6})[ \u00a0\u202f]*\)")
# Canadian city + comma + 3-char FSA ("Calgary, V0N", "Mississauga, N0J")
_TOWN_COMMA_FSA_RE = re.compile(
    r"(?<![\w'’\-])(?P<town>[A-Z][a-z]{2,24}(?:[ \u00a0\u202f]+[A-Z][a-z]{2,24})?),[ \u00a0\u202f]*"
    r"(?P<pc>[A-CEGHJ-NPR-TVXY]\d[A-CEGHJ-NPR-TV-Z])(?![\w\-])")


# the four digits of an Australian post code after a town and a state or territory ("Dunvale NSW 9999"), or after
# a state of three letters alone ("VIC 9999")
_AU_TOWN_PC_RE = re.compile(
    r"(?<![\w'’\-])(?P<town>[A-Z][a-z]{2,24})(?:" + _SP + r"?,)?" + _SP + r"(?:NSW|VIC|QLD|TAS|ACT|WA|SA|NT)(?:" + _SP
    + r"?,)?" + _SP + r"(?P<pc>\d{4})(?![\w\-])")
_AU_STATE_MARKS = ("NSW", "VIC", "QLD", "TAS", "ACT", "WA ", "SA ", "NT ", "WA\u00a0", "SA\u00a0", "NT\u00a0",
                   "WA,", "SA,", "NT,")
_AU_STATE_PC_RE = re.compile(r"(?<![\w'’\-])(?:NSW|VIC|QLD|TAS)" + _SP + r"(?P<pc>\d{4})(?![\w\-])")


def _town_word_ok(word: str) -> bool:
    low = word.lower()
    if low in _town_places() or low.replace("-", " ") in _town_places():
        return True
    parts = word.split()
    if len(parts) >= 2 and (parts[-1].lower() in _PLACE_FORMING or parts[0].lower() in _PLACE_FORMING):
        return _city_ok(word, has_zip=True)
    if "-" in word:
        return _city_ok(word.replace("-", " "), has_zip=True)
    return _city_ok(word) and not _dictionary_word(low)


_NAME_BEFORE_RE = re.compile(r"(?<![\w'’\-])(?P<w>[A-Z][a-z]{1,24})\.?" + _SP + r"\Z")


def _person_word(text: str, m: "re.Match[str]") -> bool:
    """The word before a number in brackets names a person, not a town: it is no known place and it is a first
    name or a surname of the lexicon, or a title, a first name or another unknown capital word stands right
    before it ("Mr Thistlewood (482211)", "Kaverion Thistlewood (482211)")."""
    from .locale import bundle

    b = bundle("en")
    low = m.group("town").lower()
    if low in _town_places():
        return False
    if low in b.all_first_names or low in b.surname_role:
        return True
    prev = _NAME_BEFORE_RE.search(text, max(0, m.start() - 28), m.start())
    if prev is None:
        return False
    pl = prev.group("w").lower()
    return pl in b.titles or pl in b.all_first_names or pl in b.surname_role \
        or (pl not in _town_places() and not _dictionary_word(pl))


def _street_before_state(text: str, start: int) -> bool:
    before = text[max(0, start - 160):start].rstrip(" ,\u00a0\u202f")
    return any(c.end == len(before) and c.detector.startswith("pii_street") for c in find_address_lines(before))


def find_postcodes(text: str) -> Iterator[Candidate]:
    """Rule 4: full UK and Canadian post codes alone, the Australian post code after its state (see the module
    notes)."""
    dinfo = _digit_run_info(text)
    if dinfo is not None:
        if not dinfo.starts:
            return
    elif not any(c.isdigit() for c in text):
        return
    if (dinfo.max_ad_tok >= 2 if dinfo is not None else _ALPHA_DIGIT_RE.search(text)) or "GIR" in text:
        for m in _scan_at_digit_runs(_UK_POSTCODE_RE, text, (1, 2, 3, 4)):
            yield Candidate(m.start(), m.end(), "ADDRESS", True, _PRI, "pii_postcode_uk")
        for m in _scan_at_digit_runs(_CA_POSTCODE_RE, text, (1,)):
            yield Candidate(m.start(), m.end(), "ADDRESS", True, _PRI, "pii_postcode_ca")
    if any(st in text for st in _AU_STATE_MARKS):  # speed: most texts hold no state of Australia
        seen_au: set[int] = set()
        for m in _AU_TOWN_PC_RE.finditer(text):
            if _town_word_ok(m.group("town")) and not _amount_at(text, m.start("pc"), m.end("pc")):
                seen_au.add(m.start("pc"))
                yield Candidate(m.start("pc"), m.end("pc"), "ADDRESS", True, _PRI, "pii_postcode_au")
        for m in _AU_STATE_PC_RE.finditer(text):
            if m.start("pc") in seen_au or _amount_at(text, m.start("pc"), m.end("pc")):
                continue
            if _EN_YEAR_RE.fullmatch(m.group("pc")) and not _street_before_state(text, m.start()):
                continue
            yield Candidate(m.start("pc"), m.end("pc"), "ADDRESS", True, _PRI, "pii_postcode_au")
    if "-" in text or "–" in text or "—" in text:
        for m in _TOWN_DASH_PIN_RE.finditer(text):
            if not _town_word_ok(m.group("town")) or _amount_at(text, m.start("pc"), m.end("pc")):
                continue
            yield Candidate(m.start("pc"), m.end("pc"), "ADDRESS", True, _PRI, "pii_town_pin")
    if "(" in text:
        seen_bpc: set[int] = set()
        pos = text.find("(")
        while pos != -1:
            nxt = text[pos + 1:pos + 12].lstrip(" \u00a0\u202f")
            if nxt and (nxt[0].isdigit() or (len(nxt) >= 2 and nxt[0].isupper() and (nxt[1].isdigit() or (len(nxt) >= 3 and nxt[1].isupper() and nxt[2].isdigit())))):
                for m in _TOWN_BRACKET_PC_RE.finditer(text, max(0, pos - 45), min(len(text), pos + 20)):
                    if m.start("pc") in seen_bpc:
                        continue
                    seen_bpc.add(m.start("pc"))
                    if not _town_word_ok(m.group("town")) or _amount_at(text, m.start("pc"), m.end("pc")):
                        continue
                    if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?", m.group("pc")) and not re.fullmatch(r"[A-CEGHJ-NPR-TVXY]\d[A-CEGHJ-NPR-TV-Z]", m.group("pc")) \
                            and m.group("town").lower() not in _town_places() \
                            and (not re.fullmatch(r"[A-PR-UWYZ][A-HK-Y]\d{2}", m.group("pc")) or _person_word(text, m)):
                        continue  # "Johnson (IC3)", "Dani (L5)": a job level or a grade; Royal Mail 2-letter+2-digit ("NG22") ok after town
                    if m.group("pc").isdigit() and _person_word(text, m):
                        # "<Surname> (482211)": the number of a person (staff, member, file), not a post code. It is
                        # masked as an identifier; the kind ADDRESS needs a town
                        yield Candidate(m.start("pc"), m.end("pc"), "ID_CODE", True, _PRI, "pii_name_bracket_number")
                        continue
                    yield Candidate(m.start("pc"), m.end("pc"), "ADDRESS", True, _PRI, "pii_town_bracket_pc")
            pos = text.find("(", pos + 1)
    if "," in text and len(text) <= 4000:
        for m in _TOWN_COMMA_FSA_RE.finditer(text):
            town = m.group("town")
            if town.lower() in _town_places() and not _amount_at(text, m.start("pc"), m.end("pc")):
                yield Candidate(m.start("town"), m.end("pc"), "ADDRESS", True, _PRI, "pii_town_fsa")


# ---------------------------------------------------------------------------
# 5. Address lines
# ---------------------------------------------------------------------------

_STREET_TYPES = (
    "Road", "Rd", "Street", "St", "Lane", "Ln", "Drive", "Dr", "Avenue", "Ave", "Av", "Boulevard", "Blvd", "Way",
    "Court", "Ct", "Close", "Crescent", "Cres", "Place", "Pl", "Terrace", "Ter", "Trail", "Trl", "Circle", "Cir",
    "Highway", "Hwy", "Expressway", "Expy", "Freeway", "Fwy", "Parkway", "Pkwy", "Square", "Sq", "Grove",
    "Gardens", "Gdns", "Row", "Mews", "Walk", "Rise", "Hill", "View", "Vale", "Green", "Park", "Marg", "Path",
    "Nagar", "Chowk", "Bypass", "Line", "Loop", "Pike", "Alley", "Plaza", "Ridge", "Bend", "Cove", "Crossing",
    "Heights", "Meadow", "Meadows", "Estate", "Wynd", "Parade", "Promenade", "Quay", "Wharf", "Gate", "Broadway",
    "Causeway", "Esplanade", "Embankment", "Approach", "Drove", "Garth", "Hollow", "Landing", "Orchard", "Passage",
    "Spur", "Turnpike", "Colony", "Bagh", "Peth", "Wadi", "Gali", "Galli", "Salai", "Veedhi", "Vihar", "Enclave",
    "Extension", "Layout", "Villas", "Island", "Dell", "Coombe", "Beach", "Ride", "Bungalows", "Cottages",
    "Mansions", "Arcade", "Reach", "Moor", "Heath", "Common", "Quadrant",
)
_TYPES_ALT = "|".join(sorted(_STREET_TYPES, key=len, reverse=True))
_DIRS = r"(?:North|South|East|West|Northeast|Northwest|Southeast|Southwest|NE|NW|SE|SW|N|S|E|W)"
_CAP = (r"(?:[A-Z][A-Za-zÀ-ɏ'’\-]*|\d{1,3}(?:st|nd|rd|th|ème|e)|[A-Z]\.|"
        r"\d{1,3}(?=" + _SP + r"+(?:Highway|Hwy|Avenue|Ave|Street|St|Road|Rd|Line)\b))")
_STREET = (r"(?:" + _DIRS + _SP + r")?(?:" + _CAP + _SP + r"+){1,4}(?:" + _TYPES_ALT + r")\.?(?:" + _SP + r"+"
           + _DIRS + r"\.?)?(?![\w])")
_UNIT = (r"(?:,?" + _SP + r"*(?:\(" + _SP + r"*)?(?:Apt|Apartment|Unit|Suite|Ste|Flat|Floor|Fl|Room|Rm|Bldg|Building|Block|#)\.?"
         + _SP + r"*#?[A-Za-z0-9][\w\-]{0,5}\)?)" )
_NUM_FIRST_RE = re.compile(
    r"(?<![\w.,/\-#])(?P<num>\d{1,6}[A-Za-z]?(?:[\-/]\d{1,4}[A-Za-z]?)?)(?:" + _SP + r"+|\u2011)"
    r"(?P<street>" + _STREET + r"|Broadway(?![\w]))" + _UNIT + r"?")
_STREET_FIRST_RE = re.compile(
    r"(?<![\w\-])(?P<street>" + _STREET + r")" + _SP + r"*,?" + _SP + r"*(?:#" + _SP + r"?|(?:at" + _SP + r"+)?(?:No|Nr|Number|number|no)\.?:?"
    + _SP + r"*)(?P<num>\d{1,6}[A-Za-z]?)(?![\w])" + _UNIT + r"?")
# Canadian rural roads ("Range Road 274", "Township Road 45", "Concession 6", "1228 Range Road 274"): an address word or a town is enough
_RURAL_ROAD_RE = re.compile(
    r"(?<![\w\-])(?:\d{1,5}[A-Za-z]?" + _SP + r"+)?(?:(?:Range|Township|Concession|County|Rural|Side|Service)" + _SP + r"+(?:Road|Rd|Route|Rte)|Concession|"
    r"Sideroad|RR)" + _SP + r"+#?\d{1,4}[A-Z]?(?:" + _SP + r"+" + _DIRS + r"\.?)?(?:" + _SP + r"+\d{1,5}[A-Za-z]?)?(?![\w])" + _UNIT + r"?")
# other numbered roads ("1228 Highway 532", "59 Road 28 West", "Black Country Route 340", "US Highway 60 East 973")
_NUMBERED_ROAD_RE = re.compile(
    r"(?<![\w\-])(?:\d{1,5}[A-Za-z]?" + _SP + r"+)?(?:(?:Provincial|State|Private|Forest|Secondary|Regional|Municipal|US|Interstate)" + _SP
    + r"+|(?:[A-Z][a-z]{2,20}" + _SP + r"+){1,2}(?=Route\b))?(?:Road|Rd|Highway|Hwy|Route|Rte|Line)" + _SP
    + r"+#?\d{1,4}[A-Z]?(?:" + _SP + r"+" + _DIRS + r"\.?)?(?:" + _SP + r"+\d{1,5}[A-Za-z]?)?(?![\w])" + _UNIT + r"?")
# a post office box or a private bag with its number ("PO Box 12", "P.O. Box 12", "GPO Box 12", "Locked Bag 12")
_PO_BOX_RE = re.compile(
    r"(?<![\w\-])(?:(?:P\.?" + _SP + r"?O\.?|GPO|G\.P\.O\.|Post" + _SP + r"Office)" + _SP + r"?(?:Box|BOX)|"
    r"(?:Locked|Private|Mail)" + _SP + r"(?:Bag|BAG)|POB)" + _SP + r"*(?:(?:No|Number)\.?" + _SP + r"*|#" + _SP
    + r"?)?[A-Z]?\d{1,6}[A-Z]?(?![\w])")
_TYPE_AT_END_RE = re.compile(r"(?:" + _TYPES_ALT + r")\.?(?:" + _SP + r"+" + _DIRS + r"\.?)?\Z")
_BUILDING_STEMS = ("building", "bldg", "house", "plot", "flat", "apt", "apartment", "unit", "suite", "ste", "door",
                   "block", "villa", "shop", "stall", "room", "hotel", "locker")
_FIELD_STEMS = ("residential", "home", "mailing", "postal", "billing", "shipping", "delivery", "street", "current",
                "permanent", "office", "business", "work", "registered", "correspondence", "address", "building")
_BUILDING_STRONG = frozenset({"building", "bldg", "house", "flat", "apt", "apartment", "suite", "ste", "villa"})
# a street with no number after a word of place ("at the Quillfern Road", "on Larkspur Lane near ..."): only the
# street words that never name a building or a court
_STRONG_TYPES = (r"(?:Road|Rd|Street|Lane|Ln|Avenue|Ave|Drive|Boulevard|Blvd|Highway|Hwy|Expressway|Freeway|Parkway|"
                 r"Marg|Crescent|Terrace|Trail|Bypass|Turnpike|Villas)")
_STREET_STRONG = (r"(?:" + _CAP + _SP + r"+){1,3}" + _STRONG_TYPES + r"\.?(?:" + _SP + r"+" + _DIRS + r"\.?)?(?![\w])")
_PLACE_WORD_STREET_RE = re.compile(
    r"(?i:\b(?:at|on|along|off|near|via|onto|opposite|behind|beside|alongside|of|over|into|across|"
    r"(?:moved|relocated|move|go|going|went|drive|driving|return(?:ed)?|head(?:ed|ing)?)"
    r"(?:" + _SP + r"+[a-z]{3,16})?" + _SP + r"+to))"
    + _SP + r"+(?i:(?:the|a)" + _SP + r"+(?:(?:historic|old|new|former|nearby)" + _SP + r"+)?)?(?P<street>" + _STREET_STRONG + r")")
# the number after the street name ("Quillfern Road 274", "Delhi-Vadodara-Mumbai Expressway 766 clean", European order)
_STREET_NUM_AFTER_RE = re.compile(
    r"(?<![\w\-.,/#])(?:\d{1,6}[A-Za-z]?" + _SP + r"+)?(?P<street>" + _STREET + r")" + _SP + r"+(?P<num>\d{1,5}[A-Za-z]?)(?:" + _UNIT + r")?"
    r"(?![\w\-.,/]\d|[\w%])")
# a building number after its word ("building number 4417", "building number (1900)", "near building 12", "Suite 400")
_BUILDING_NUM_RE = re.compile(
    r"(?i:\b(?P<word>building|bldg|house|plot|flat|apt|apartment|unit|suite|ste|door|block|villa|shop|stall|room|hotel|locker)\b\.?)"
    + _SP + r"*(?P<mark>(?i:(?:no|nr|num|number)\b\.?" + _SP + r"*)?[:#\(]?)" + _SP
    + r"*(?P<num>\d{1,6}[A-Za-z]?)(?![\w/.\-]\d|\w)")
# French, Spanish, Italian and German streets written in English texts, street word first ("Rue des Quillfern 88", "Route du 7ème-Rang")
_TYPE_FIRST_RE = re.compile(
    r"(?<![\w\-])(?:(?P<pre>\d{1,6}[A-Za-z]?)[   ,]+)?(?P<street>(?:(?:Rue|Chemin|Rang|Allée|Impasse|Côte|Montée|"
    r"Ruelle|Sentier|Calle|Avenida|Strada|Viale|Corso|Via)" + _SP + r"+(?:(?:du|de" + _SP + r"la|de" + _SP
    + r"l['’]|des|de|d['’]|di|del|della|le|la|les|el)" + _SP + r"?)?|Route" + _SP + r"+(?:du|de" + _SP + r"la|de" + _SP
    + r"l['’]|des|de|d['’]|le|la|les)" + _SP + r"?)(?:[A-ZÀ-Þ\d][\w'’\-]*|\d{1,3}(?:er|ère|e|ème)(?:-[A-ZÀ-Þ][\w'’\-]*)?)(?:" + _SP
    + r"(?:[A-ZÀ-Þ][\w'’\-]*|de|du|des|la|le))" + r"{0,5})(?:(?:" + _SP + r"+(?:at" + _SP + r"+number" + _SP + r"+)?)(?P<num>\d{1,5}[A-Za-z]?))?(?![\w])")
_ADDR_CUE_RE = re.compile(
    r"(?i)\b(?:at|on|near|off|along|address|addressed|located|location|resides?|residing|residence|lives?|living|mail(?:ed)?|"
    r"ship(?:ped)?|deliver(?:ed|y)?|send|sent|venue|office|visit|based|situated|headquarters|hq)\b[^\n.;]{0,18}"
    r"\Z")
_CITY = r"(?:[A-Z][A-Za-zÀ-ɏ'’\-]{1,30})(?:" + _SP + r"(?:[A-Z][A-Za-zÀ-ɏ'’\-]{1,30})){0,3}"
_TAIL_CITY_RE = re.compile(_SP + r"?," + _SP + r"*(?P<city>" + _CITY + r")(?=" + _SP + r"*(?:[,.;:)|\n\r(–—\-]|$|"
                           + _SP + r"(?:\d|[A-Z]{1,2}\d|[A-Z]{2}\b|[a-z])))")
_TAIL_REGION_RE = re.compile(r"(?:(?:" + _SP + r"?,)?" + _SP + r"*(?P<reg>[A-Z]{2})(?![\w]))")
_TAIL_ZIP_RE = re.compile(
    r"(?:" + _SP + r"?,|" + _SP + r"*[–—\-])?" + _SP + r"*(?P<zip>\d{5}(?:-\d{4})?|\d{6}|\d{3}" + _SP + r"\d{3}|"
    r"[A-Z]{1,2}\d[A-Z\d]?" + _SP + r"?\d[A-Z]{2}|[A-Z]\d[A-Z]" + _SP + r"?\d[A-Z]\d|" + _EIRCODE + r")(?![\w\-])")
# after a town of a street line, a post code may also be written in part: a Canadian forward sortation area
# ("K9Z") or a UK outward code ("ZZ99")
_TAIL_PART_ZIP_RE = re.compile(
    r"(?:" + _SP + r"?,|" + _SP + r"*[–—\-])?" + _SP + r"*(?P<zip>[A-Z]\d[A-Z]|[A-Z]{1,2}\d[A-Z\d]?)(?![\w\-])")
_FIELD_RE = re.compile(
    r"(?i)(?<![\w])(?P<label>(?:residential|home|mailing|postal|billing|shipping|delivery|street|current|"
    r"permanent|office|business|work|registered|correspondence)?" + _SP + r"?address|street(?:" + _SP
    + r"(?:name|address))?|building" + _SP + r"(?:no\.?|number|#))" + _SP + r"*[:\-–]" + _SP + r"*")
_FIELD_END_RE = re.compile(r"[\n\r|•;]|" + _SP + r"[–—]" + _SP + r"|\.(?:" + _SP + r"|$)|$")
_FIELD_LABEL_INSIDE_RE = re.compile(
    r"(?i)[   ,(–—\-]+(?:zip|zip" + _SP + r"?code|postal" + _SP + r"code|post" + _SP + r"?code|pin" + _SP
    + r"?code|tel|phone|mobile|e-?mail|fax|contact)\b")
_ABBREV_DOT_RE = re.compile(r"(?:\b(?:St|Rd|Ave|Av|No|Nr|Apt|Dr|Mt|Ft|Blvd|Ln|Cres|Pl|Sq|Hwy|Ste|Bldg|Fl|Rm|[A-Z]))\Z")
_NOT_POSTAL_BEFORE_RE = re.compile(r"(?i)(?:e-?mail|ip|web|mac|internet|url|wallet|bitcoin|crypto)[ \u00a0\u202f\-]?\Z")
_STOP_CITY = frozenset({"box", "po", "p.o.", "bag", "postcode", "zip", "zipcode", "postal", "code", "pin", "pincode", "city", "town", "state",
                        "country", "region", "province", "district", "tel", "phone", "email", "e-mail", "contact",
                        "no", "number", "apt", "unit", "suite", "floor", "building", "block", "sector", "phase",
                        "area", "zone", "landmark", "near", "opposite", "behind", "beside", "next", "attn",
                        "the", "a", "an", "and", "or", "but", "please", "thanks", "thank", "we", "i", "you", "it",
                        "this", "that", "our", "your", "my", "his", "her", "their", "for", "to", "with", "from",
                        "if", "as", "at", "on", "in", "by", "so", "then", "dear", "hi", "hello", "regards"})


@lru_cache(maxsize=1)
def _town_refused_words() -> frozenset:
    from .locale import bundle

    b = bundle("en")
    return frozenset((b.vocab | b.legal_terms | b.roles | b.stopwords | b.months_days | b.titles | b.org_suffixes
                      | b.org_generic) - b.places - _PLACE_FORMING)


# words that form the names of towns ("Fort Qu'Appelle", "Saint-Lin", "Mount Forest", "Port Hope", "New Minas")
_PLACE_FORMING = frozenset({
    "fort", "saint", "sainte", "st", "ste", "mount", "mt", "lake", "lakes", "port", "new", "north", "south", "east",
    "west", "upper", "lower", "great", "little", "old", "royal", "grand", "cape", "point", "bay", "falls", "springs",
    "city", "town", "ville", "beach", "park", "heights", "valley", "river", "hill", "hills", "green", "harbour",
    "harbor", "island", "isle", "bridge", "ford", "wells", "village", "junction", "station", "creek", "glen", "vale",
    "forest", "field", "fields", "rock", "rocks", "ridge", "haven", "head", "end", "on", "upon", "under", "by", "in",
    "the", "de", "la", "le", "du", "des", "sur",
})


# the second locality of a street line: a US state, a Canadian province or territory, an Indian state or union
# territory, a nation of the UK (the county names of the UK and Ireland are read by detectors._en_county)
_REGIONS = frozenset(w.lower() for w in _US_STATE_NAMES) | frozenset({
    "ontario", "quebec", "québec", "british columbia", "alberta", "manitoba", "saskatchewan", "nova scotia",
    "new brunswick", "newfoundland and labrador", "newfoundland", "prince edward island", "yukon",
    "northwest territories", "nunavut", "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
    "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka", "kerala", "madhya pradesh",
    "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland", "odisha", "punjab", "rajasthan", "sikkim",
    "tamil nadu", "telangana", "tripura", "uttar pradesh", "uttarakhand", "west bengal", "delhi", "new delhi",
    "jammu and kashmir", "ladakh", "puducherry", "chandigarh", "england", "scotland", "wales", "northern ireland",
    "canada", "india", "united states", "usa", "united kingdom", "uk",
})


def _region_ok(town: str, after: str) -> bool:
    low = " ".join(town.lower().split())
    return low in _REGIONS or _en_county(town, after, True) == 1


@lru_cache(maxsize=1)
def _zip_city_refused_words() -> frozenset[str]:
    from .locale import bundle

    b = bundle("en")
    return (b.legal_terms | b.roles | b.stopwords | b.months_days | b.titles | b.org_suffixes) - b.places - _PLACE_FORMING


def _city_ok(city: str, *, has_zip: bool = False) -> bool:
    parts = city.split()
    first = parts[0].lower().strip("'’")
    if first in _STOP_CITY:
        return False
    if any(w.lower() in _STOP_CITY and not (has_zip and w.lower() in _PLACE_FORMING) for w in parts[1:]):
        return False
    if any(w.lower().strip("'’") in _NOT_TOWN_WORDS for w in parts):
        return False  # "..., Kettlewick County Court": a court or an office, not a town
    if any(w.lower() in ("street", "road", "lane", "avenue", "drive") for w in parts[1:]):
        return False
    if has_zip:
        # With a following postcode ("Maple V4R", "Oil Springs, N6B"), only refuse legal/role/stop/title words.
        bad = _zip_city_refused_words()
        return not any(w.lower().strip("'’.") in bad for w in parts)
    if len(parts) >= 2 and any(w.lower().strip("'’.") in _PLACE_FORMING for w in parts):
        bad = _zip_city_refused_words()
        return not any(w.lower().strip("'’.") in bad for w in parts)
    if any(w.lower().strip("'’.") in _town_refused_words() for w in parts):
        return False  # "..., Housing Act", "..., Respondent", "..., Purchase Price": legal text, a role, a word
    return True


_NOT_TOWN_WORDS = frozenset({"court", "courts", "tribunal", "registry", "office", "offices", "centre", "center", "hall",
                             "chambers", "building", "house", "ltd", "llp", "plc", "inc", "llc", "limited", "bank",
                             "council", "department", "ministry", "agency", "authority", "commission", "university",
                             "college", "school", "hospital", "clinic", "church", "station", "airport"})


# the codes of US states that are also English words: a state only when a US ZIP stands right after
_WORD_STATES = frozenset({"ID", "OR", "IN", "ME", "OK", "OH", "HI"})
_US_ZIP_NEXT_RE = re.compile(_SP + r"*\d{5}(?:-\d{4})?(?![\w\-])")
# the town, the state or territory and the four digits of an Australian address ("..., Dunvale NSW 9999")
_AU_STATES = "NSW|VIC|QLD|TAS|ACT|WA|SA|NT"
_TAIL_AU_RE = re.compile(_SP + r"?," + _SP + r"*(?P<city>" + _CITY + r")(?:" + _SP + r"?,)?" + _SP + r"+(?:"
                         + _AU_STATES + r")(?:" + _SP + r"?,)?" + _SP + r"+\d{4}(?![\w\-])")


_TAIL_ZIP_CITY_RE = re.compile(
    _SP + r"?," + _SP + r"*(?:(?:\d{6}|[A-PR-UWYZ][A-HK-Y]?\d[A-HJKPSTUW\d]?" + _SP + r"?\d[ABD-HJLNP-UW-Z]{2})"
    + _SP + r"+(?P<city>" + _CITY + r"))(?![\w])")
_TAIL_NL_CITY_PC_RE = re.compile(
    r"\r?\n[ \t]*(?P<city>" + _CITY + r")(?:(?:" + _SP + r"*,|" + _SP + r"*[–—\-])" + _SP
    + r"*(?:\d{5}(?:-\d{4})?|\d{6}|[A-CEGHJ-NPR-TVXY]\d[A-CEGHJ-NPR-TV-Z](?:" + _SP + r"?\d[A-CEGHJ-NPR-TV-Z]\d)?|"
    r"[A-PR-UWYZ][A-HK-Y]?\d[A-HJKPSTUW\d]?(?:" + _SP + r"?\d[ABD-HJLNP-UW-Z]{2})?))(?![\w\-])")
_TAIL_PAREN_UNIT_RE = re.compile(
    _SP + r"*\([ \u00a0\u202f]*(?:Suite|Ste|Apt|Apartment|Unit|Flat|Room|Rm|Floor|Fl)\.?[ \u00a0\u202f]*#?[A-Za-z0-9][\w\-]{0,5}\)")


def _tail(text: str, e: int) -> int:
    """End of the town, region and post code that follow a street line ``[.., e)`` on the same line (or next line
    when City + Postcode stands directly underneath a street line)."""
    pu = _TAIL_PAREN_UNIT_RE.match(text, e)
    if pu:
        e = pu.end()
    au = _TAIL_AU_RE.match(text, e)
    if au and _city_ok(au.group("city")):
        return au.end()
    zc = _TAIL_ZIP_CITY_RE.match(text, e)
    if zc and _city_ok(zc.group("city"), has_zip=True):
        return zc.end()
    m = _TAIL_CITY_RE.match(text, e)
    if m:
        city = m.group("city")
        me = m.end()
        z_after = _TAIL_ZIP_RE.match(text, me) or _TAIL_PART_ZIP_RE.match(text, me)
        if _city_ok(city, has_zip=z_after is not None):
            e = me
            m2 = _TAIL_CITY_RE.match(text, e)  # a second locality: "..., Brackenmoor, Ontario", "..., Leeds, Kent"
            if m2 and _city_ok(m2.group("city")) and _region_ok(m2.group("city"), text[m2.end():m2.end() + 12]):
                e = m2.end()
            r = _TAIL_REGION_RE.match(text, e)
            if r and (r.group("reg") not in _WORD_STATES or _US_ZIP_NEXT_RE.match(text, r.end())):
                e2 = r.end()
                z = _TAIL_ZIP_RE.match(text, e2)
                if z:
                    return z.end()
            z = _TAIL_ZIP_RE.match(text, e) or _TAIL_PART_ZIP_RE.match(text, e)
            if z:
                return z.end()
            return e
    z = _TAIL_ZIP_RE.match(text, e) or _TAIL_PART_ZIP_RE.match(text, e)
    if z:
        return z.end()
    nlc = _TAIL_NL_CITY_PC_RE.match(text, e)
    if nlc and _city_ok(nlc.group("city"), has_zip=True):
        return nlc.end()
    return e


def _street_ok(text: str, start: int, ss: int, se: int, num: str, end: int, route: bool = True,
               tail_end: int = -1) -> bool:
    """The street ``text[ss:se]`` (house number at ``start`` when ``num``) passes the English street guards of the
    shared detectors: no court or citation ("12 High Court", "[2019] UKSC 41 The Supreme Court", "Schedule 2 Crown
    Court"), no weak street word without a town or a cue ("7 Percent Rise", "4 July Parade"), no year without a town
    or a cue ("In 2023 Spring Road budgets rose"), never half a numbered route ("12 County Road 44")."""
    street = text[ss:se]
    tm = _TYPE_AT_END_RE.search(street)
    type_ = tm.group().split()[0] if tm else ""
    name = street[:tm.start()].strip() if tm else street
    if tail_end < 0:
        tail_end = _tail(text, end)
    if _en_street_refused(text, start, name, type_, ss + (tm.start() + len(type_) if tm else len(street))):
        return False
    if _en_weak_street(text, start, name, type_.rstrip("."), end, tail_end):
        return False
    if num and _EN_YEAR_RE.fullmatch(num) and tail_end == end \
            and not _ADDR_CUE_RE.search(text, max(0, start - 30), start):
        return False
    if route and re.match(r"[ \u00a0\u202f]+\d", text[se:se + 3]):
        return False
    return True


_CAP_WORD_RE = re.compile(r"[A-Z][a-zéèêëàâôûüçîï]{1,11}")
_STREET_TYPE_SET = frozenset(_STREET_TYPES)
_STRONG_TYPE_SET = frozenset({
    "Road", "Rd", "Street", "Lane", "Ln", "Avenue", "Ave", "Drive", "Boulevard", "Blvd", "Highway", "Hwy",
    "Expressway", "Freeway", "Parkway", "Marg", "Crescent", "Terrace", "Trail", "Bypass", "Turnpike", "Villas",
})
_TYPE_FIRST_SET = frozenset({"Rue", "Chemin", "Rang", "Allée", "Impasse", "Côte", "Montée", "Ruelle", "Sentier",
                             "Route", "Calle", "Avenida", "Strada", "Viale", "Corso", "Via"})


def _anchors(text: str) -> tuple[list[int], list[int], list[int]]:
    """The positions of the street words, strong street words and street words written first."""
    types, strong_types, firsts = [], [], []
    for m in _CAP_WORD_RE.finditer(text):
        w = m.group()
        if w in _STREET_TYPE_SET:
            pos = m.start()
            types.append(pos)
            if w in _STRONG_TYPE_SET:
                strong_types.append(pos)
        elif w in _TYPE_FIRST_SET:
            firsts.append(m.start())
    return types, strong_types, firsts


def _near(rx: "re.Pattern[str]", text: str, anchors: list[int], before: int, after: int):
    """The matches of ``rx`` that hold one of ``anchors``, read in a window around each (speed: a street pattern is
    tried only near a street word); left to right, never overlapping."""
    last = 0
    n = len(text)
    for p in anchors:
        if p < last:
            continue
        m = rx.search(text, max(last, p - before), min(n, p + after))
        while m is not None and m.end() <= p:
            m = rx.search(text, m.end(), min(n, p + after))
        if m is not None and m.start() <= p < m.end():
            last = m.end()
            yield m


_HAS_DIGIT_RE = re.compile(r"\d")
_PO_BOX_PROBES = ("Box", "BOX", "Bag", "BAG", "POB")
_RURAL_ROAD_PROBES = ("Range", "Township", "Concession", "County", "Rural", "Side", "Service", "Sideroad", "RR")
_RURAL_ROAD_GATE_RE = re.compile(r"(?:Road|Rd|Route|Rte|Concession|Sideroad|RR)[ \u00a0\u202f]+#?\d")
_NUM_ROAD_GATE_RE = re.compile(r"(?:Road|Rd|Highway|Hwy|Route|Rte|Line)[ \u00a0\u202f]+#?\d")
_FIELD_SHORT_STEMS = ("street", "building")


def find_address_lines(text: str) -> Iterator[Candidate]:
    """Rule 5: street lines with their town and post code (see the module notes)."""
    if "\\n" in text:
        text = text.replace("\\n", " \n")
    pr = _PRI
    types, strong_types, firsts = _anchors(text)
    if any(c.isdigit() for c in text):
        if types:
            for m in _near(_NUM_FIRST_RE, text, types, 120, 50):
                tail_end = _tail(text, m.end())
                if not _street_ok(text, m.start(), m.start("street"), m.end("street"), m.group("num"), m.end(),
                                  tail_end=tail_end):
                    continue
                yield Candidate(m.start(), tail_end, "ADDRESS", True, pr, "pii_street")
            types_after_digit = [p for p in types if _HAS_DIGIT_RE.search(text, p, p + 48)]
            if types_after_digit:
                for m in _near(_STREET_FIRST_RE, text, types_after_digit, 90, 40):
                    if not _street_ok(text, m.start(), m.start("street"), m.end("street"), "", m.end("street")):
                        continue
                    end = _tail(text, m.end())
                    link = text[m.end("street"):m.start("num")]
                    if any(c.isalpha() for c in link):
                        # "Kettlewick Street No. 58": two codes, the word "No." stays readable
                        yield Candidate(m.start("street"), m.end("street"), "ADDRESS", True, pr, "pii_street_num")
                        yield Candidate(m.start("num"), end, "ADDRESS", True, pr, "pii_street_num")
                    else:
                        yield Candidate(m.start(), end, "ADDRESS", True, pr, "pii_street_num")
        po_anchors = sorted({i for w in _PO_BOX_PROBES if w in text for i in _all_finds(text, w)})
        if po_anchors:
            for m in _near(_PO_BOX_RE, text, po_anchors, 20, 30):
                yield Candidate(m.start(), _tail(text, m.end()), "ADDRESS", True, pr, "pii_po_box")
        if any(w in text for w in _RURAL_ROAD_PROBES):
            rural_anchors = [gm.start() for gm in _RURAL_ROAD_GATE_RE.finditer(text)]
            if rural_anchors:
                for m in _near(_RURAL_ROAD_RE, text, rural_anchors, 36, 36):
                    e = _tail(text, m.end())
                    if e > m.end() or _ADDR_CUE_RE.search(text, max(0, m.start() - 30), m.start()):
                        yield Candidate(m.start(), e, "ADDRESS", True, pr, "pii_rural_road")
        if types or "Route" in text or "Rte" in text:
            num_road_anchors = [gm.start() for gm in _NUM_ROAD_GATE_RE.finditer(text)]
            if num_road_anchors:
                for m in _near(_NUMBERED_ROAD_RE, text, num_road_anchors, 48, 36):
                    e = _tail(text, m.end())
                    txt_m = m.group()
                    if e == m.end() and re.match(r"^(?:Route|Rte|Road|Rd|Line)\b", txt_m):
                        continue  # bare "Route 9" with no house number, no prefix, and no city/zip tail ("on Route 9, Box 14")
                    if e > m.end() or (len(text) <= 1500 and _ADDR_CUE_RE.search(text, max(0, m.start() - 30), m.start())):
                        yield Candidate(m.start(), e, "ADDRESS", True, pr, "pii_numbered_road")
        if types and types_after_digit:
            for m in _near(_STREET_NUM_AFTER_RE, text, types_after_digit, 100, 40):
                if _AMOUNT_AFTER_RE.match(text, m.end()):
                    continue
                if re.match(r"\d+[ \u00a0\u202f]+(?:County|State|Provincial|US|Interstate|Rural|Range|Township)\b", m.group()) \
                        and re.search(r"(?i)\b(?:the|all|these|those|our|their|several|many|other)[ \u00a0\u202f]+\Z", text[max(0, m.start() - 16):m.start()]):
                    continue  # "The 12 County Road 44 projects": count of projects, not a house number
                tail_end = _tail(text, m.end())
                if not _street_ok(text, m.start(), m.start("street"), m.end("street"), "", m.end(), route=False,
                                  tail_end=tail_end):
                    continue
                yield Candidate(m.start(), tail_end, "ADDRESS", True, pr, "pii_street_num_after")
        for m in _scan_at_stems(_BUILDING_NUM_RE, text, _BUILDING_STEMS):
            w_low = m.group("word").lower()
            mark = m.group("mark").strip()
            if w_low in ("hotel", "locker") and "#" not in mark:
                continue  # "hotel # 1214", "Locker #8": require explicit "#" for hotel/locker
            e = _tail(text, m.end())
            if not mark and e == m.end() \
                    and not _ADDR_CUE_RE.search(text, max(0, m.start() - 30), m.start()):
                continue  # "Unit 14 is let on a lease", "Infusion Suite 6C": a unit word alone is no address
            yield Candidate(m.start("num"), e, "ADDRESS", True, pr, "pii_building_num")
    if strong_types:
        for m in _near(_PLACE_WORD_STREET_RE, text, strong_types, 100, 30):
            words = re.findall(r"[A-Za-zÀ-ɏ'’\-]+", m.group("street"))[:-1]
            if not any(not _dictionary_word(w.lower().strip("'’-")) and w.lower() not in _english_words() for w in words):
                continue  # "on Main Street", "at the Market Road": a street of English words could be anywhere
            yield Candidate(m.start("street"), _tail(text, m.end()), "ADDRESS", True, pr, "pii_street_place")
    for m in _near(_TYPE_FIRST_RE, text, firsts, 12, 120):
        if m.group("pre") or m.group("num") or _ADDR_CUE_RE.search(text, max(0, m.start() - 30), m.start()):
            yield Candidate(m.start(), _tail(text, m.end()), "ADDRESS", True, pr, "pii_street_type_first")
    low = _low_text(text)
    if (":" in text or "-" in text or "–" in text) and ("address" in low or "street" in low or "building" in low):
        field_stems = _FIELD_STEMS if "address" in low else _FIELD_SHORT_STEMS
        for m in _scan_at_stems(_FIELD_RE, text, field_stems):
            if _NOT_POSTAL_BEFORE_RE.search(text, max(0, m.start() - 10), m.start()):
                continue  # "e-mail address:", "IP address:": not a postal address
            p = m.end()
            end = len(text)
            for f in _FIELD_END_RE.finditer(text, p):
                if text[f.start():f.start() + 1] == "." and _ABBREV_DOT_RE.search(text, max(p, f.start() - 4),
                                                                                  f.start()):
                    continue  # "12 St. John's Road": the dot of an abbreviation
                end = f.start()
                break
            cut = _FIELD_LABEL_INSIDE_RE.search(text, p, end)
            if cut:
                end = cut.start()  # "Address: 12 Quillfern Road, Dunbrook - ZIP 99999": the label word stays readable
            value = text[p:end].rstrip(" ,   –—-")
            if not value or len(value) > 90 or not value[:1].isalnum():
                continue
            label = m.group("label").lower()
            if label.startswith("building"):
                n = re.match(r"\d{1,6}[A-Za-z]?(?![\w])", value)
                if n:
                    yield Candidate(p, p + n.end(), "ADDRESS", True, pr, "pii_field_building")
                continue
            if label.startswith("street") and not label.endswith("address"):
                if re.fullmatch(r"(?:" + _CAP + _SP + r"*){1,6}", value) and value[:1].isupper():
                    yield Candidate(p, p + len(value), "ADDRESS", True, pr, "pii_field_street")
                continue
            if any(c.isdigit() for c in value) and value[:1].isalnum():
                yield Candidate(p, p + len(value), "ADDRESS", True, pr, "pii_field_address")


# ---------------------------------------------------------------------------
# 6. Street lines of continental Europe and Ireland
# ---------------------------------------------------------------------------
# "Quillfernintie 4, 99530 Dunvaara, Finland", "ul. Quillfernska 12, 00-950 Dunbrovo", "12, rue des Quillferns,
# L-9999 Dunbourg", "Quillfernstraat 12, 9999 ZZ Dunbrook", "Unit 9, Quillfern Business Park, Dublin 24, Ireland":
# the post code and the town after a comma (or at the start of a line) anchor the line; the street parts before the
# comma and the country after the town join it. Texts in the tokenised form of some legal corpora (one space around
# each comma, dot, hyphen and bracket: "Quillfernintie 4 , 99530 Dunvaara , Finland") read the same.

_O = r"[   ]?"
# the country letters written before a post code ("L-9999", "D-99999", "CH-9999", "NL-9999 ZZ")
_EU_PC_PREFIXES = ("A|B|D|E|F|I|L|P|S|AT|BE|BG|CH|CY|CZ|DE|DK|EE|ES|FI|FR|GR|HR|HU|IE|IS|IT|LI|LT|LU|LV|MC|NL|NO|PL|"
                   "PT|RO|SE|SI|SK")
_EU_PC = (r"(?:(?:" + _EU_PC_PREFIXES + r")" + _O + r"[\-–]" + _O + r")?(?:\d{2}" + _O + r"[\-–]" + _O + r"\d{3}(?!\d)|\d{3}[   ]\d{2}"
          r"(?!\d)|\d{4,5}(?:" + _O + r"[\-–]" + _O + r"\d{3}(?!\d))?)(?:[   ][A-Z]{2}(?![\w'’\-]))?")
_EU_TOWN_PARTS = frozenset({"am", "an", "der", "den", "de", "del", "della", "delle", "dei", "di", "da", "do", "la",
                            "le", "les", "sur", "sous", "en", "im", "bei", "ob", "upon", "on", "aan", "op", "ter",
                            "ten", "nad", "pod"})
_EU_TOWN_WORD = r"(?:[A-ZÀ-Þ][\w'’]*|['’]s[\-–][A-ZÀ-Þ][\w'’]*)"
_EU_TOWN = (_EU_TOWN_WORD + r"(?:(?:" + _O + r"[\-–]" + _O + r"|[   ](?:(?:"
            + "|".join(sorted(_EU_TOWN_PARTS, key=len, reverse=True)) + r")[   ]){0,2})" + _EU_TOWN_WORD + r"){0,3}")
_EU_ANCHOR_RE = re.compile(r"(?P<comma>,|\n)" + _O + r"(?P<pc>" + _EU_PC + r")[   ]+(?P<town>" + _EU_TOWN
                           + r")(?![\w'’])")
# the postal districts of Dublin ("Dublin 2", "Dublin 6W")
_DUBLIN_RE = re.compile(r"(?P<comma>,|\n)" + _O + r"(?P<town>Dublin)[   ](?P<pc>\d{1,2}W?)(?![\w])")
_COUNTRIES = (
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Czechia", "Denmark", "Estonia",
    "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg",
    "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovak Republic", "Slovenia", "Spain",
    "Sweden", "Norway", "Iceland", "Liechtenstein", "Switzerland", "United Kingdom", "UK", "Monaco", "Andorra",
    "San Marino", "Serbia", "Montenegro", "Albania", "North Macedonia", "Bosnia and Herzegovina", "Ukraine",
    "Moldova", "Turkey", "Türkiye", "Israel", "Canada", "United States", "USA", "Australia", "New Zealand",
    "India", "China", "Japan", "Singapore", "South Africa", "Brazil", "Mexico", "Argentina", "Morocco", "Tunisia",
    "Algeria", "Egypt", "United Arab Emirates", "UAE", "Deutschland", "Österreich", "España", "Italia", "Nederland",
    "België", "Belgique", "Suomi", "Sverige", "Danmark", "Norge", "Polska", "Česko", "Magyarország", "Schweiz",
    "Suisse", "Svizzera", "Éire",
)
_COUNTRY_ALT = "|".join(sorted((c.replace(" ", r"[   ]") for c in _COUNTRIES), key=len, reverse=True))
_COUNTRY_SET = frozenset(c.lower() for c in _COUNTRIES)
_EU_COUNTRY_RE = re.compile(_O + r"(?:,|\n)" + _O + r"(?:the[   ])?(?:" + _COUNTRY_ALT + r")(?![\w'’\-])")
# a region between the town and the country ("..., Dunvaara, Quillfern County, Ireland")
_EU_REGION_COUNTRY_RE = re.compile(_O + r",(?:" + _O + r"[A-ZÀ-Þ][\w'’\-]*){1,3}" + _O + r",?" + _O + r"(?:the[ \u00a0\u202f])?(?:"
                                   + _COUNTRY_ALT + r")(?![\w'’\-])")
_EU_COUNTRY_PAREN_RE = re.compile(_O + r"\(" + _O + r"(?:the[   ])?(?:" + _COUNTRY_ALT + r")" + _O + r"\)")
_CITY_STATES = frozenset({"luxembourg", "monaco", "singapore", "andorra", "san marino", "gibraltar"})
# the street words of continental Europe, written first ("rue des Quillferns", "Via Dunbrova") or at the end of one
# word ("Quillfernstraße", "Quillferninkatu")
_EU_STREET_WORDS = (
    "rue", "avenue", "av", "boulevard", "bd", "place", "chemin", "quai", "allée", "impasse", "route", "chaussée",
    "square", "cours", "passage", "via", "viale", "piazza", "piazzale", "corso", "largo", "vicolo", "calle",
    "avenida", "avda", "plaza", "paseo", "carrer", "passeig", "camino", "carretera", "rua", "praça", "travessa",
    "estrada", "strada", "calea", "straße", "strasse", "str", "weg", "gasse", "platz", "allee", "laan", "straat",
    "plein", "kade", "gracht", "steenweg", "dreef", "vej", "gade", "gatan", "vägen", "ulica", "ul", "aleja", "al",
    "plac", "pl", "osiedle", "os", "utca", "út", "tér", "ulice", "třída", "náměstí", "nám", "iela", "gatvė",
    "tänav", "odos", "leoforos", "bulevar", "bulevardul", "trg", "cesta", "útja", "körút", "körútja", "sétány",
    "fasor", "rakpart",
)
_EU_STREET_SET = frozenset(_EU_STREET_WORDS)
_EU_STREET_END_RE = re.compile(
    r"(?i)[a-zà-ÿ]{3}(?:straße|strasse|str|weg|gasse|platz|allee|ring|damm|laan|straat|plein|kade|gracht|singel|"
    r"steenweg|dreef|vej|gade|gatan|gata|vägen|väg|tie|katu|kuja|polku|utca|iela|gatvė|tänav|ulica|cesta)\Z")
_EU_SWL = "|".join(sorted(_EU_STREET_WORDS, key=len, reverse=True))
_EU_W = r"(?:[A-ZÀ-Þ][\w'’]*|[dl]['’][A-ZÀ-Þ][\w'’]*)"
_EU_ANY = r"(?:" + _EU_W + r"|(?:" + _EU_SWL + r")(?![\w]))"
_EU_PARTS = (r"(?:de|des|du|la|le|les|di|del|della|delle|dei|degli|da|do|dos|das|van|der|den|von|am|im|auf|zum|"
             r"zur|ter|ten|het|y|i|e|al|el|sul|sur|op|aan)")
_EU_JOIN = r"(?:" + _O + r"[\-–]" + _O + r"|[   ](?:" + _EU_PARTS + r"[   ]){0,2})"
_EU_STREET_RX = (r"(?:(?:ul|al|pl|os|ulica|aleja|plac|osiedle|str|nám|av|bd)" + _O + r"\." + _O + r")?" + _EU_ANY
                 + r"(?:" + _EU_JOIN + _EU_ANY + r"){0,4}")
_EU_NUM = r"\d{1,5}[A-Za-z]?(?:" + _O + r"[/\-–]" + _O + r"\d{1,5}[A-Za-z]?)?"
# the street then the house number ("Quillfernintie 4", "Via Dunbrova 12", "ul. Quillfernska 12/4")
_EU_SEG_NUM_RE = re.compile(r"(?<![\w'’.])" + _EU_STREET_RX + r"[   ]+(?P<num>" + _EU_NUM + r")\Z")
# the street word first and no number ("rue des Quillferns", "avenue Quill-Fern")
_EU_SEG_FIRST_RE = re.compile(r"(?<![\w'’])(?:\d{1,5}[A-Za-z]?" + _O + r",?[ \u00a0\u202f]+)?(?i:" + _EU_SWL
                              + r")(?![\w])\.?(?:" + _EU_JOIN + _EU_ANY + r"){1,4}\Z")
# an English street ("12 Quillfern Square", "Quillfern Business Park")
_EN_SEG_RE = re.compile(r"(?<![\w'’\-])(?:\d{1,5}[A-Za-z]?[   ]+)?" + _STREET + r"\Z")
# a unit, a box or a floor ("Unit 9", "Suite 4", "PO Box 12", "bus 3")
_EU_UNIT_SEG_RE = re.compile(
    r"(?<![\w'’])(?i:unit|suite|floor|building|block|apartment|apt|flat|office|room|bus|boîte|box|postbus|postfach|"
    r"po[   ]box|p\.[   ]?o\.[   ]?box|bp|casella[   ]postale|apartado)" + _O + r"\.?" + _O
    + r"\d{1,5}[A-Za-z]?\Z")
_NUM_SEG_RE = re.compile(r"(?<![\w'’])\d{1,5}[A-Za-z]?\Z")
# words of references and lists, never the name of a street before a number ("Article 4", "Case 12", "Table 2")
_EU_REF_WORDS = frozenset({
    "article", "articles", "art", "section", "sections", "case", "cases", "paragraph", "paragraphs", "para",
    "point", "points", "recital", "recitals", "annex", "annexes", "chapter", "chapters", "part", "parts", "title",
    "rule", "rules", "regulation", "regulations", "directive", "directives", "decision", "decisions", "judgment",
    "judgments", "order", "orders", "protocol", "schedule", "clause", "clauses", "page", "pages", "p", "pp", "no",
    "nos", "number", "numbers", "table", "tables", "figure", "figures", "item", "items", "line", "lines",
    "footnote", "footnotes", "note", "notes", "step", "steps", "phase", "stage", "level", "version", "volume",
    "vol", "issue", "series", "edition", "appendix", "exhibit", "tab", "row", "column", "question", "questions",
    "ground", "grounds", "plea", "pleas", "count", "counts", "lot", "lots", "claim", "claims", "act", "acts",
    "law", "laws", "code", "codes", "form", "forms", "type", "model", "class", "grade", "group", "round", "week",
    "year", "years", "day", "days", "month", "months", "hour", "hours", "minute", "minutes", "sheet", "box",
})


def _eu_street_word(w: str) -> bool:
    low = w.lower().rstrip(".")
    return low in _EU_STREET_SET or _EU_STREET_END_RE.search(w) is not None and not _dictionary_word(low)


def _eu_town_word_ok(word: str, first: bool) -> bool:
    low = word.lower().strip("'’")
    letters = sum(c.isalpha() for c in word)
    if letters < 2 or (word.isupper() and letters < 4):
        return False  # "OJ", "EU": letters of a reference
    if low in _STOP_CITY or low in _NOT_TOWN_WORDS or low in _town_refused_words() or low in _EU_REF_WORDS:
        return False
    if low in _COUNTRY_SET and not (first and low in _CITY_STATES):
        return False
    return word not in _STREET_TYPE_SET and low not in _EU_STREET_SET


def _eu_town_end(text: str, m: "re.Match[str]") -> int:
    """End of the town of the anchor ``m``, cut before a word that names no town (0 when the first word names none,
    or when a street word follows: "Suite 4, 1200 Quillfern Road" is a street line of rule 5)."""
    ts = m.start("town")
    end = 0
    words = list(re.finditer(r"['’]?[^\W\d_][\w'’]*", m.group("town")))
    for k, w in enumerate(words):
        if w.group().lower() in _EU_TOWN_PARTS and k:
            continue
        if not _eu_town_word_ok(w.group(), first=(end == 0)):
            if end == 0 or w.group() in _STREET_TYPE_SET:
                return 0
            break
        end = ts + w.end()
    nxt = re.match(r"[   ]+([A-Z][a-z]+)", text[m.end():m.end() + 16])
    if nxt and nxt.group(1) in _STREET_TYPE_SET:
        return 0
    return end


def _eu_country_end(text: str, e: int) -> int:
    c = _EU_COUNTRY_RE.match(text, e) or _EU_COUNTRY_PAREN_RE.match(text, e) or _EU_REGION_COUNTRY_RE.match(text, e)
    return c.end() if c else e


def _eu_trim_left(seg: str, s: int, kind: str) -> int:
    """Skip the words at the start of a street part that name no street ("In", "The", "At"); -1 when nothing is
    left."""
    while True:
        w = re.match(r"[^\W\d_][\w'’]*", seg[s:])
        if not w or kind == "unit":
            return s
        low = w.group().lower()
        if _eu_street_word(w.group()) or low in _STREET_TYPE_SET or low in ("unit", "suite", "floor", "building"):
            return s
        if low not in _town_refused_words() and low not in _EU_REF_WORDS:
            return s
        nx = re.match(r"[^\W\d_][\w'’]*[   ]+", seg[s:])
        if not nx or not re.match(r"[A-ZÀ-Þa-zà-ÿ]", seg[s + nx.end():s + nx.end() + 1]):
            return -1
        s += nx.end()


def _eu_seg_ok(seg: str, kind: str) -> bool:
    words = re.findall(r"[^\W\d_][\w'’]*", seg)
    if kind == "num":
        low = [w.lower() for w in words]
        if not low or any(w in _EU_REF_WORDS for w in low) or low[-1] in _b_months():
            return False
        if all(w in _town_refused_words() for w in low) and not any(_eu_street_word(w) for w in words):
            return False  # "Phase 2", "Room 4": English words with a number
    return True


@lru_cache(maxsize=1)
def _b_months() -> frozenset:
    from .locale import bundle

    return frozenset(bundle("en").months_days)


def _eu_parts_start(text: str, pos: int) -> tuple[int, str]:
    """Start and kind of the street parts that end at the comma or line end at ``pos`` (``pos``, "" when none)."""
    start, first_kind, prev = pos, "", ""
    for _ in range(3):
        e = pos
        while e > 0 and text[e - 1] in "   ":
            e -= 1
        lo = max(0, e - 90)
        cut = max(text.rfind(",", lo, e), text.rfind("\n", lo, e), text.rfind(";", lo, e), text.rfind(":", lo, e),
                  text.rfind("(", lo, e))
        s0 = cut + 1 if cut >= 0 else lo
        seg = text[s0:e]
        found = None
        if prev == "first":
            mm = _NUM_SEG_RE.search(seg)
            if mm:
                found = (mm, "num_only")
        if found is None:
            for kind, rx in (("unit", _EU_UNIT_SEG_RE), ("num", _EU_SEG_NUM_RE), ("first", _EU_SEG_FIRST_RE),
                             ("en", _EN_SEG_RE)):
                mm = rx.search(seg)
                if mm:
                    found = (mm, kind)
                    break
        if found is None:
            break
        mm, kind = found
        ms = _eu_trim_left(seg, mm.start(), kind)
        if ms < 0 or not _eu_seg_ok(seg[ms:], kind):
            break
        start = s0 + ms
        first_kind = first_kind or kind
        prev = kind
        if seg[:ms].strip() or cut < 0 or text[cut] not in ",\n":
            break
        pos = cut
    return start, first_kind


def _eu_pc_strong(pc: str) -> bool:
    """A post code that no year or count reads as: a country letter, five digits, a Polish, Czech, Portuguese or
    Dutch form."""
    return bool(re.match(r"[A-Z]", pc)) or bool(re.fullmatch(r"\d{5}", pc)) or not re.fullmatch(r"\d{4}", pc)


def find_continental_lines(text: str) -> Iterator[Candidate]:
    """Rule 6: street lines of continental Europe and Ireland (see the notes of section 6)."""
    if not any(c.isdigit() for c in text):
        return
    for rx in (_EU_ANCHOR_RE, _DUBLIN_RE):
        for m in rx.finditer(text):
            te = m.end() if rx is _DUBLIN_RE else _eu_town_end(text, m)
            if not te:
                continue
            ce = _eu_country_end(text, te)
            comma = m.start("comma")
            st, kind = _eu_parts_start(text, comma)
            pc = re.sub(r"[   ]", "", m.group("pc"))
            if not kind:
                if m.group("comma") != "," or rx is _DUBLIN_RE:
                    continue  # a line that starts with a number is no address without its street line
                if not re.match(r"[ \u00a0\u202f]*(?:[,.;:()\n\r]|\Z)", text[ce:ce + 8]):
                    continue  # "..., 25000 Quillfern shares": a town ends the line or the clause
                town = text[m.start("town"):te]
                place = " ".join(town.lower().split()) in _town_places()
                if not ((_eu_pc_strong(pc) and (place or not _dictionary_word(town.lower()))) or ce > te
                        or (place and not _EN_YEAR4_RE.fullmatch(pc))):
                    continue
                st = m.start("pc")
            elif _EN_YEAR4_RE.fullmatch(pc) and kind in ("num", "num_only") and ce == te:
                seg_words = re.findall(r"[^\W\d_][\w'’]*", text[st:comma])
                if not any(_eu_street_word(w) for w in seg_words):
                    continue  # "Quillfern 4, 2019 Dunbrook": a year, unless a street word or a country says more
            yield Candidate(st, ce, "ADDRESS", True, _PRI, "pii_eu_line")


_EN_YEAR4_RE = re.compile(r"(?:1[89]|20)\d{2}")


@lru_cache(maxsize=1)
def _town_places() -> frozenset:
    from .locale import bundle

    return frozenset(bundle("en").places)


# ---------------------------------------------------------------------------
# 7. Space-split e-mail local parts after an e-mail cue (0.4.6 Track 4)
# ---------------------------------------------------------------------------

_SPLIT_EMAIL_RE = re.compile(
    r"(?i)(?:(?:e-?mail(?:[ \u00a0\u202f]+(?:us|me|is|address))?[ \u00a0\u202f]*(?:at|is|:)?|"
    r"(?:send|write|reply|forward|feedback|details|electronically)[ \u00a0\u202f]+(?:to|via)|"
    r"to|via)[ \u00a0\u202f]+|<)"
    r"(?P<addr>(?-i:[a-z0-9][a-z0-9._\-]{1,20})[ \u00a0\u202f](?-i:[a-z0-9][a-z0-9._\-]{0,24}@[a-z0-9.\-]+\.[a-z]{2,10}))(?![\w])"
)
_SPLIT_EMAIL_BAD_PRE = frozenset({
    "to", "at", "is", "in", "on", "of", "by", "or", "an", "as", "me", "us", "my", "our", "via", "for", "from", "with",
    "email", "e-mail", "mail", "send", "write", "reply", "contact", "address", "reach", "forward", "please", "directly",
    "the", "this", "that", "here", "there", "your", "their", "his", "her", "its", "check", "use", "try", "see",
})


def find_split_emails(text: str) -> Iterator[Candidate]:
    """0.4.6 (Track 4): an e-mail address whose local part was broken by one space ("email us at bethlyvan ev@example.com")."""
    pos = text.find("@")
    if pos == -1:
        return
    pr = det.PRIORITY["EMAIL"]
    n = len(text)
    seen: set[int] = set()
    while pos != -1:
        ws, we = max(0, pos - 72), min(n, pos + 64)
        for m in _SPLIT_EMAIL_RE.finditer(text, ws, we):
            s = m.start("addr")
            if s in seen:
                continue
            addr = m.group("addr")
            pre = addr.split()[0]
            if pre in _SPLIT_EMAIL_BAD_PRE or (len(pre) >= 3 and _dictionary_word(pre)):
                continue
            seen.add(s)
            yield Candidate(s, m.end("addr"), "EMAIL", True, pr, "pii_split_email")
        pos = text.find("@", pos + 1)


DETECTORS_PII_EN = (find_digit_chains, find_code_tokens, find_cued_values, find_postcodes, find_address_lines,
                    find_continental_lines, find_split_emails)
for _f in DETECTORS_PII_EN:
    _f.langs = ("en",)  # type: ignore[attr-defined]
    _f.canary = False  # type: ignore[attr-defined]
