"""Person names of short everyday English texts: messages, letters, forms, notices (0.4.5 round 3, lane "pii").

The English rules of ``locale._Rules`` find a person through a first name of the lexicon, a title or a role word. In
a message or a form a name is often written with no title and with a first name that no list holds ("Dear Zarvenka,",
"Collector: Kaverion Thistlewood"). The place of the words then tells that they are a name. Each rule below reads
such a place; the words must look like a name: capitalised, no English word of the Shield lists or of the public
dictionary (``en_cross_guard.dictionary_word``), unless they are a first name or a surname of the lexicon; never a
title, a role, a legal form, a company word, a month or a place alone.

1. Greetings: "Dear X", "Hello X", "Hi X", "Hey X", "Good morning X", "Thank you X", with a title or not, the name
   ending at a comma, a stop, a line end or the end of the text.
2. Sign-offs: "Regards,", "Best regards,", "Sincerely,", "Yours faithfully,", "Thanks,", "Cheers," then the name on
   the next line (alone, or before a comma and a role), or on the same line at its end ("Thanks, X").
3. Field labels of forms and headers: "Name:", "Full name:", "First name:", "Surname:", "Patient:", "Applicant:",
   "Collector:", "Signed by:", "From:", "To:"... then the name up to the end of the field.
4. A name after a verb of authorship with "by": "led by X", "authored by X", "signed by X", "prepared by X".
5. A speaker or a writer: "X: '...'" at the start of a line, "X wrote:", "X said", "X replied".
6. Self-introductions: "My name is X", "I, X, agree...", "I'm X", "call me X".
7. A capitalised word written as a part of an e-mail address of the same text ("Contact zarvenka.q@... or
   Zarvenka"), and a full name right before a bracket with a contact word ("X Y (email: ...)").

Every span is a PERSON candidate of the rules (``source="rule"``), never over protected text or a code. English texts
only: the masker calls :func:`short_text_names` when the text is English.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator, Optional

from . import locale as lc
from .normalize import fold_word

__all__ = ["short_text_names", "name_like", "id_label_words"]

# the shared words that end the name of a place (bound here once, see the note at :func:`_in_dictionary`)
_PLACE_END_SHARED = getattr(lc, "PLACE_END_EN", None) or lc._PLACE_END_EN

_SP = "[   ]"
_L = "A-Za-zÀ-ɏ"
# one name word: a capital, at least one lower-case letter, inner apostrophes and hyphens ("Ng'ang'a", "Asante-Mensah").
# Every repeat is bounded and the capitals before the first lower-case letter are read once: a long run of
# capitals with no lower-case letter costs a fixed number of steps at each start (it was quadratic).
_WORD = (r"[A-ZÀ-Þ]{1,12}[a-zß-ɏ][" + _L + r"]{0,48}(?:(?:-|['’](?![sS](?![" + _L + r"])))[" + _L
         + r"]{1,48}){0,4}['’]?(?![" + _L + r"])")
# a word of a name written in capitals in a cued place of a form or a letter ("NAME: KAVERION THISTLEWOOD")
_CAPS_WORD_RE = re.compile(r"[A-ZÀ-Þ]{2,30}(?:[-'’][A-ZÀ-Þ]{1,30}){0,3}(?![" + _L + r"\d])")
# an initial of a name in a cued run ("K. Thistlewood", "Kaverion J. Thistlewood"; with no dot only between two
# name words)
_INITIAL_DOT_RE = re.compile(r"[A-ZÀ-Þ]\.(?![" + _L + r"\d])")
_INITIAL_END_RE = re.compile(r"[ \u00a0\u202f]*(?:$|[\n\r,;|])")
_INITIAL_BARE_RE = re.compile(r"[B-HJ-ZÀ-Þ](?![" + _L + r"\d.'’\-])")
_POSS_RE = re.compile(r"['’][sS](?![" + _L + r"])")
_WORD_RE = re.compile(_WORD)
_PARTICLES = frozenset({"de", "da", "di", "del", "della", "der", "den", "van", "von", "la", "le", "du", "dos", "das",
                        "bin", "ibn", "bint", "al", "el", "ap", "ab", "y", "e", "ten", "ter", "te", "mac", "mc", "ait", "ben"})
_PART_RE = re.compile(r"(?i:" + "|".join(sorted(_PARTICLES, key=len, reverse=True)) + r")(?=" + _SP + r")")
_GAP_RE = re.compile(_SP + r"{1,2}")
# French courtesy forms and common title abbreviations of English letters (the title list of the bundle holds the rest)
_TITLE_EXTRA = ("mme", "mlle", "mstr", "ofc", "mayoress", "magistrate")


@lru_cache(maxsize=1)
def _title_re() -> "re.Pattern[str]":
    """A title before a name, with its dot and the space after it. The words come from the title list of the
    English bundle (section ``[titles]`` of ``en_stopwords.txt``), so a title added there is read here too. A
    title is written with a first capital ("Dr", "Baroness") or in capitals before a name in capitals ("MR")."""
    words = sorted({t for t in (*_b().titles, *_TITLE_EXTRA) if t.isalpha()}, key=lambda t: (-len(t), t))
    alt = "|".join(re.escape(t.capitalize()) for t in words)
    alt_caps = "|".join(re.escape(t.upper()) for t in words)
    return re.compile(r"(?:(?:" + alt + r")(?![" + _L + r"])|(?:" + alt_caps + r")(?![" + _L + r"])(?=\.?" + _SP
                      + r"+[A-ZÀ-Þ]{2}))\.?" + _SP + r"+")
# words that never start or make a name in these places (also when the lists do not hold them)
_NOT_NAME = frozenset({
    "sir", "sirs", "madam", "madams", "all", "everyone", "everybody", "team", "teams", "colleague", "colleagues",
    "friend", "friends", "folks", "guys", "there", "both", "partner", "partners", "member", "members", "client",
    "clients", "customer", "customers", "user", "users", "valued", "applicant", "applicants", "candidate",
    "candidates", "parent", "parents", "student", "students", "resident", "residents", "neighbour", "neighbours",
    "neighbor", "neighbors", "sir/madam", "hiring", "manager", "managers", "support", "admin", "administrator",
    "reader", "readers", "subscriber", "subscribers", "guest", "guests", "attendee", "attendees", "participant",
    "participants", "patient", "patients", "doctor", "nurse", "officer", "director", "committee", "board",
    "council", "department", "office", "hr", "it", "ceo", "cfo", "cto", "coo", "chair", "chairman", "chairperson",
    "president", "secretary", "treasurer", "editor", "editors", "author", "authors", "organiser", "organizer",
    "organisers", "organizers", "host", "hosts", "you", "me", "us", "them", "him", "her", "god", "lord", "world",
    "everyone's", "again", "here", "now", "today", "tomorrow", "yesterday", "soon", "anyway", "also", "though",
    "unknown", "anonymous", "none", "n/a", "na", "tbd", "tba", "name", "names", "surname", "signature", "signed",
    "date", "email", "phone", "address", "number", "id", "ref", "subject", "re", "fw", "fwd", "note", "notes",
})


# A product, a tool or a trade name is read by general signals only, never by a list of brands (:func:`_coined`):
# a public tool of the bundle (``vendor_phrases``), an English prefix before an English word, a known acronym
# (``_never``). A company word after the words refuses the pair (``_ORG_AFTER_RE``, ``_company_after``). The way
# a word is written (a capital inside it, capitals before the small letters) is NOT a signal: a product name of a
# private company is written the same way, and it must stay masked.
@lru_cache(maxsize=1)
def _vendor_words() -> frozenset:
    """The words of the public tools and vendors of the English bundle (section ``[vendors]``)."""
    return frozenset(w for ph in _b().vendor_phrases for w in re.split(r"[^\w]+", ph) if len(w) >= 3)


# the nouns that name a kind of public body, court or official journal in the languages of Europe (a ministry,
# a court, a municipality, a tax office, a gazette), in their base form: never a word of a person's name. No
# adjective, no inflected form and no part of the name of one office is listed.
_PUBLIC_BODY = frozenset("""
    comune regione provincia ministero agenzia tribunale consiglio autorità garante ufficio prefettura
    questura gazzetta ufficiale ayuntamiento ministerio juzgado audiencia agencia consejería junta
    generalitat diputación tesorería hacienda boletín oficial ministère préfecture préfet direction
    moniteur officiel caisse commune mairie région département bundesamt bundesministerium
    finanzamt hauptzollamt zollamt landgericht amtsgericht oberlandesgericht bundesgerichtshof bundesfinanzhof
    bundesverwaltungsgericht verwaltungsgericht finanzgericht sozialgericht arbeitsgericht bundesarbeitsgericht
    bundessozialgericht bundesverfassungsgericht bundeskartellamt bundesanstalt bundesagentur landkreis gemeinde
    freistaat bezirksregierung bundesrepublik bundesgesetzblatt amtsblatt staatssecretaris ministerie gemeente
    rechtbank gerechtshof belastingdienst inspecteur staatsblad staatscourant gewest provincie
    waterschap autoriteit autoridade ministério câmara municipal supremo
    diário república instituto dyrektor izba urząd prezes rzecznik ministerstwo gmina powiat sąd wojewoda
    prokurator prokuratura ministerstvo úřad ředitelství soud správa hivatal
    bíróság kúria törvényszék igazgatóság tribunalul curtea ministerul primăria
    kommun kommune kaupunki ministeriö mahkemesi mahkeme skatteverket tullverket förvaltningsrätten
    kammarrätten verohallinto hallinto-oikeus skatteministeriet højesteret landsret agenția direcția
    vámhivatal fazenda douanes dogane
    verwaltungssenat schiedskommission landesgericht bezirksgericht gerichtshof kommission
    tribiwnlys llys llysoedd cúirt cuirt chúirt chuirt binse ard-chúirt ard-chuirt
""".split())
# legal Latin of English legal writing (the list of bench/tools/build_en_first_names_broad.py, LEGAL_LATIN)
_LATIN = frozenset("""
    ab actus ad alia amicus animus anno bene bona capax causa caveat certiorari cetera conveniens contra corpus
    culpa curiae curiam dat decisis delegatus delicti dicta die doli dolus domini durante ejusdem emptor erga esse
    expressio facie facto ferenda fide fit forum functus generis gestionis gratis habeas habet hoc ibid imperii
    incapax infra initio injuria inter interveniens ipso ius jure jus lata lege lex lis litem loci locus major
    materiae mens meruit minima mutandis mutatis nemo nisi nocendi non noscitur novus nunc officio omnes pacta
    parte pendens per personae possidendi prima pro proferentem quantum qua quo quod rata ratio ratione rea res
    servanda sic sine situs sociis standi stare sui sunt supra temporis testandi tunc ultra unius versus vide vires
    vis viz volenti absentia mercatoria
""".split())
# letters after a name (degrees, fellowships, honours, offices): never a word of the name
_POSTNOMINALS = frozenset({
    "phd", "dphil", "mba", "bsc", "msc", "llb", "llm", "lld", "ba", "ma", "bcl", "frcpath", "mrcp", "frcp", "frcs",
    "mrcs", "frcog", "mrcog", "frcpsych", "mrcpsych", "frcgp", "mrcgp", "fca", "aca", "acca", "fcca", "cima", "cfa",
    "mrics", "frics", "ceng", "ieng", "fimeche", "fice", "miet", "fiet", "cbe", "obe", "mbe", "kbe", "dbe", "kc", "qc",
    "jp", "mp", "msp", "frsa", "fsa", "frs", "freng", "fmedsci", "frcvs", "mrcvs", "bds", "mbbs", "mbchb", "md",
})
# words that start the name of a place ("San Jose", "Los Angeles", "New Minas", "Port Hope", "Fort Erie")
_PLACE_FIRST = frozenset({"san", "santa", "santo", "sao", "los", "las", "el", "la", "le", "new", "port", "fort",
                          "saint", "st", "ste", "sainte", "lake", "mount", "mt", "cape", "camp", "point", "north",
                          "south", "east", "west", "upper", "lower", "great", "little", "old", "royal", "grand",
                          "bad", "den", "des", "del", "di", "da", "rio", "porto", "puerto", "costa", "ciudad",
                          "ayios", "agios", "aghios", "ayia", "agia", "aghia", "sankt", "sint", "sveti", "sveta"})
# cities of two or three words that read as a name pair ("Ho Chi Minh", "Kuala Lumpur")
_CITIES = frozenset({"ho chi minh", "kuala lumpur", "tel aviv", "buenos aires", "hong kong", "abu dhabi",
                     "addis ababa", "dar es salaam", "phnom penh", "sri lanka", "costa rica", "baton rouge",
                     "des moines", "santa fe", "la paz", "rio de janeiro", "sao paulo", "salt lake", "palo alto",
                     "boca raton", "milton keynes", "stoke on trent", "newcastle upon tyne"})
# the local parts of the shared mailboxes of a role or a team: the mailbox names of RFC 2142 and the usual words
# of an office. A local part made only of English words is shared too (:func:`_shared_local`).
_ROLE_LOCALS = frozenset({
    "info", "contact", "contacts", "hello", "hi", "support", "help", "helpdesk", "desk", "service", "services",
    "sales", "admin", "administrator", "office", "team", "teams", "ops", "operations", "hr", "jobs", "careers",
    "billing", "accounts", "accounting", "finance", "invoices", "payments", "legal", "compliance", "privacy",
    "security", "abuse", "noc", "noreply", "no", "reply", "donotreply", "newsletter", "news", "media", "press",
    "marketing", "events", "bookings", "booking", "reservations", "orders", "order", "shop", "store", "returns",
    "feedback", "enquiries", "inquiries", "general", "mail", "post", "webmaster", "postmaster", "hostmaster",
    "it", "tech", "dev", "devops", "engineering", "data", "analytics", "research", "partners", "partnerships",
    "vendor", "vendors", "suppliers", "procurement", "purchasing", "logistics", "shipping", "dispatch", "alerts",
    "notifications", "updates", "reception", "frontdesk",
})
_LOCAL_SPLIT_RE = re.compile(r"[._\-+\d]+")


def _english_piece(piece: str) -> bool:
    """``piece`` of a local part is an English word and no clear first name."""
    b = _b()
    return piece not in b.all_first_names and (piece in b.vocab or piece in b.common_words
                                               or piece in _MODERN or _dict_word(piece))


@lru_cache(maxsize=2048)
def _shared_local(local: str) -> bool:
    """The local part of an e-mail address names a role or a team, not a person: one piece is a role word, or
    every piece of two pieces or more is an English word ("field.ops", "price-desk")."""
    pieces = [p for p in _LOCAL_SPLIT_RE.split(local) if p]
    if any(p in _ROLE_LOCALS for p in pieces):
        return True
    if _company_local(pieces):
        return True
    words = [p for p in pieces if len(p) >= 2]
    return len(words) >= 2 and all(_english_piece(p) for p in words)


def _company_local(pieces: list) -> bool:
    """A local part with a company word names a company, not a person ("quillfern.group", "dunvale-holdings",
    "quillfernltd"): a piece of at least three letters is a company word or legal form, or a joined local part
    ends with a legal form or a company word of at least six letters."""
    org = _org_words()
    if any(len(p) >= 3 and p in org for p in pieces):
        return True
    if len(pieces) == 1:
        loc = pieces[0]
        for n in range(3, min(len(loc) - 3, 12) + 1):
            tail = loc[-n:]
            if tail in _b().legal_forms or (n >= 6 and tail in org):
                return True
    return False


# ranks and offices that stand before a name (en_people_r2 ranks): never the first word of a name pair
_RANK_WORDS = frozenset({"deputy", "trooper", "inspector", "chief", "superintendent", "constable", "commander",
                         "sheriff", "undersheriff", "marshal", "investigator", "special", "police", "detective",
                         "sergeant", "officer", "agent", "warden", "ranger", "governor", "senator", "mayor"})
# words that end the name of a building or a place ("Greywell Tower", "Rhosyn Cottage", "Clifford Castle")
_PLACE_END = frozenset(_PLACE_END_SHARED | {
    "tower", "towers", "cottage", "cottages", "house", "lodge", "hall", "court", "mill", "mills", "barn", "grange",
    "villa", "villas", "mansion", "mansions", "building", "buildings", "centre", "center", "plaza", "park",
    "estate", "estates", "close", "lane", "street", "drive", "way", "place", "row", "mews", "walk", "rise", "hill",
    "view", "green", "wood", "woods", "field", "fields", "point", "bay", "creek", "river", "lake", "mount",
    "mountain", "ridge", "glen", "dale", "port", "haven", "end", "cross", "marsh", "heath", "grove", "orchard",
    "works", "yard", "wharf", "dock", "docks", "arcade", "gallery", "museum", "theatre", "theater", "arena",
    "stadium", "church", "temple", "mosque", "hotel", "inn", "tavern", "pub", "bistro", "cafe", "restaurant",
    "clinic", "surgery", "pharmacy", "library", "academy", "institute", "foundation", "trust", "fund", "group",
    "tehsil", "tahsil", "taluka", "taluk", "mandal", "panchayat", "zila", "zilla", "subdistrict", "municipality",
})
# a word made of an English prefix and an English word ("Subprocessor", "Coauthor", "Prepayment")
_PREFIX_RE = re.compile(r"(?:sub|co|re|pre|non|inter|multi|over|under|self|super|anti|counter|cross|post|semi|"
                        r"trans|ultra|un|dis|micro|macro|mega|mini|auto|bio|eco|tele|e)(?P<rest>[a-z]{5,})")


@lru_cache(maxsize=4096)
def _plain(word: str) -> bool:
    """``word`` is also an English word ("Rose", "Pet", "Hill"): a name pair needs one word that is no word at all."""
    low = fold_word(word).lower()
    return low in _b().vocab or _dict_word(low) or low in _b().common_words or low in _MODERN or low in _LATIN


# English words of today that the public dictionary (1934) does not hold (general words only: no product, no
# trade name, no term of one trade)
_MODERN = frozenset({
    "email", "emails", "website", "websites", "online", "offline", "smartphone", "checklist", "checklists",
    "workflow", "workflows", "dashboard", "dashboards", "podcast", "podcasts", "webinar", "webinars", "startup",
    "startups", "blockchain", "app", "apps", "login", "logins", "username", "password", "passwords", "wifi",
    "internet", "software", "hardware", "laptop", "laptops", "selfie", "vlog", "blog", "blogs", "blogger",
    "hashtag", "chatbot", "cyber", "cybersecurity", "ecommerce", "fintech", "healthtech", "edtech", "proptech",
    "biotech", "nanotech", "skincare", "haircare", "eldercare", "childcare", "homecare", "wellness", "mindfulness",
    "upskilling", "reskilling", "onboarding", "offboarding", "teambuilding", "brainstorm", "brainstorming",
    "toolkit", "toolkits", "roadmap", "roadmaps", "playbook", "playbooks", "lifecycle", "lifestyle", "workspace",
    "workplace", "workshop", "workshops", "worksheet", "worksheets", "timeline", "timelines", "deadline",
    "deadlines", "feedback", "helpline", "hotline", "newsletter", "newsletters", "webpage", "homepage", "inbox",
    "outbox", "spreadsheet", "spreadsheets", "database", "databases", "dataset", "datasets", "analytics",
    "metadata", "smartwatch", "touchscreen", "keyboard", "headset", "headphones", "earbuds", "livestream",
    "streaming", "download", "downloads", "upload", "uploads", "update", "updates", "upgrade", "upgrades",
    "eco", "vegan", "keto", "detox", "carpool", "rideshare", "coworking", "telehealth", "telemedicine",
    "microgreens", "upcycling", "pilates", "yoga", "hackathon", "meetup", "meetups",
    "esports", "gamification", "microlearning", "nanodegree", "bootcamp", "bootcamps", "escalation",
    "escalations", "disambiguation", "logline", "loglines", "standup", "standups", "carryover", "redline",
    "redlines", "submarket", "submarkets", "workstream", "workstreams", "rollout", "rollouts", "signoff", "kickoff",
    "handoff", "handover", "takeaway", "takeaways", "recap", "recaps", "followup", "debrief", "backlog", "backlogs",
    "deliverable", "deliverables", "stakeholder", "stakeholders", "blocker", "blockers", "action", "agenda", "update",
    "summary", "outcome", "outcomes", "decision", "decisions", "status", "owner", "note", "notes", "reminder",
    "demo", "demos", "playlist", "playlists", "tagline", "taglines", "devops", "midwest", "sandbox", "sandboxes",
    "bigender", "genderfluid", "agender", "cisgender", "transgender", "nonbinary", "pangender", "demigender",
    "intersex", "queer", "phishing", "ransomware", "malware", "spyware", "cryptocurrency", "microservices",
})


_PUBLIC_BODY_FOLDED = frozenset(fold_word(w).lower() for w in _PUBLIC_BODY)


@lru_cache(maxsize=8192)
def _public_body_word(word: str) -> bool:
    return fold_word(word).lower() in _PUBLIC_BODY_FOLDED


@lru_cache(maxsize=4096)
def _coined(word: str) -> bool:
    """``word`` is a word of today, a public tool of the bundle or an English word with a prefix: no name for the
    name-pair rule."""
    low = fold_word(word).lower()
    if low in _MODERN or low in _LATIN or low in _POSTNOMINALS or low in _PUBLIC_BODY_FOLDED:
        return True
    if low in _vendor_words():
        return True
    m = _PREFIX_RE.fullmatch(low)
    return m is not None and low not in _b().all_first_names and _dict_word(m.group("rest"))


@lru_cache(maxsize=1)
def _b() -> lc.Bundle:
    return lc.bundle("en")


@lru_cache(maxsize=1)
def _never() -> frozenset:
    b = _b()
    return frozenset(b.stopwords | b.months_days | b.greetings | b.titles | b.legal_terms | b.roles | b.org_suffixes
                     | b.org_generic | frozenset(b.legal_forms) | b.org_triggers | b.acronyms | _NOT_NAME
                     | _POSTNOMINALS)


@lru_cache(maxsize=8192)
def name_like(word: str) -> bool:
    """``word`` (as written) can be a word of a person's name in a name place."""
    if not _WORD_RE.fullmatch(word):
        return False
    low = fold_word(word).lower()
    if low.endswith("'s") or low.endswith("’s"):
        low = low[:-2]
    b = _b()
    if low in _never():
        return False
    if low in b.all_first_names or low in b.surname_role or low in b.common_words:
        return True
    if low in b.vocab or low in b.places:
        return False
    parts = [p for p in re.split(r"['’\-]", low) if p]
    if len(parts) > 1:
        if all(len(p) < 2 or (p not in b.all_first_names and p not in b.surname_role and _dict_word(p)) for p in parts):
            return False
    elif len(low) >= 2 and _dict_word(low):
        return False
    return True


@lru_cache(maxsize=8192)
def _surname_slot(word: str) -> bool:
    """``word`` can close a name after a name word in a strong name place, also when it is an English word
    ("Venere Rill,"): capitalised, no title, role, company, legal or function word, no place."""
    if not _WORD_RE.fullmatch(word):
        return False
    low = fold_word(word).lower()
    return low not in _never() and low not in _b().places and len(low) >= 2


def _dict_word(low: str) -> bool:
    # no ``except ImportError``: with no dictionary module every unknown word would read as a name, in silence.
    # The import is here because ``en_cross_guard`` imports modules that import this one.
    from . import en_cross_guard as cg

    if len(low) < 4:
        return low in _SHORT_WORDS or (low.isalpha() and _in_dictionary(cg)(low))  # "Sex", "Age", "Pet"
    return cg.dictionary_word(low)


# Helpers of other engine modules that this module uses. Each is bound at ONE place: the public name when the
# owner module has one, else its internal name (review of round 3, P15: the owner modules get public names at
# the integration; only these lines change then).
def _in_dictionary(cg):
    """The raw look-up of the public dictionary (words of two and three letters; ``dictionary_word`` starts at
    four)."""
    return getattr(cg, "in_dictionary", None) or cg._in_blob


def _scan_at_stems(rx: "re.Pattern[str]", text: str, stems: tuple, cased: tuple = ()):
    det = _det()
    return (getattr(det, "scan_at_stems", None) or det._scan_at_stems)(rx, text, stems, cased)



# English words of two and three letters (the public dictionary file of the engine starts at four letters)
_SHORT_WORDS = frozenset("""
age ago aid aim air all and any app apt arc are arm art ask ate awe axe bad bag ban bar bat bay bed bee beg bet bid
big bin bit bow box boy bud bug bun bus but buy bye cab can cap car cat cow cry cub cup cut dad day den dew did die
dig dim dip doc doe dog dot dry due dug dye ear eat egg ego end era eye fan far fat fax fee few fig fin fit fix fly
foe fog for fox fry fun fur gap gas gel gem get gig gin god got gum gun gut guy gym had ham has hat hay hen her hey
hid him hip his hit hog hop hot how hub hug hum hut ice icy ill ink inn ion its jab jam jar jaw jet job jog jug key
kid kin kit lab lad lag lap law lay led leg let lid lie lip lit log lot low mad man map mat may men met mid mix mob
mom mop mud mug mum nap net new nil nod nor not now nun nut oak oar odd off oil old one opt orb ore our out owe owl
own pad pal pan par paw pay pea pen per pet pie pig pin pit ply pod pop pot pro pub pun pup put rag ram ran rap rat
raw red rib rid rig rim rip rod rot row rub rug rum run rut sad sat saw say sea see set sew sex she shy sin sip sir
sit six ski sky sly sob sod son soy spa spy sub sum sun tab tag tan tap tar tax tea ten the tie tin tip toe ton too
top toy try tub tug two use van vat vet via vow war was wax way web wed wet who why wig win wit woe won wow yes yet
you zip zoo dob ref tel fwd url faq pdf gps atm ceo cfo cto vip diy etc aka asap rsvp ops org alt hub dev qa
kpi roi sla poc mvp crm erp api sdk ux ui hr pm vp svp evp cx bd gtm b2b b2c saas
am an as at be by do go he hi if in is it me my no of oh ok on or ox so to up us we
""".split())


@lru_cache(maxsize=4096)
def _caps_name_like(word: str) -> bool:
    """``word`` in capitals ("THISTLEWOOD") can be a word of a name in a cued place: its usual written form is
    name-like (so no acronym of the lists, no title, no role, no English word that is no name)."""
    return name_like(word[:1] + word[1:].lower())


@lru_cache(maxsize=1)
def _org_words() -> frozenset:
    b = _b()
    return frozenset(b.org_suffixes | b.org_generic | b.org_triggers | frozenset(b.legal_forms))


def _run(text: str, p: int, max_words: int = 4, title: bool = True, loose: bool = False, caps: bool = False,
         lone: bool = False) -> Optional[tuple[int, int, int]]:
    """A name run starting at ``p``: an optional title, then 1 to ``max_words`` name words (lower-case particles
    allowed between two of them). An initial with a dot may stand before a name word or between two ("K.
    Thistlewood", "Kaverion J. Thistlewood"); with no dot only between two name words. ``loose``: after a name
    word, the last word may also be an English word that can be a surname (:func:`_surname_slot`). ``caps``: the
    name may be written in capitals as a whole ("KAVERION THISTLEWOOD"); it then needs two words, or an initial,
    or a first name or a surname of the lexicon, one word that is no plain English word or a first name, and no
    company word after it (``lone``: one unknown word in capitals is accepted, for the caller that reads the given
    name after a comma); ``loose`` does not apply to a name in capitals. Returns (start of the name, end of the
    name, number of name words; an initial with a surname counts as two) or None."""
    if title:
        t = _title_re().match(text, p)
        if t:
            p = t.end()
    s = p
    e = None
    n = 0
    initials = 0
    upper: Optional[bool] = None  # the run is written in capitals (read at its first word)

    while n < max_words:
        m = None
        in_caps = False
        if upper is not True:
            m = _WORD_RE.match(text, p)
        if m is None and caps and upper is not False:
            m = _CAPS_WORD_RE.match(text, p)
            if m is not None:
                in_caps = True
        if m is None:
            # no word here: an initial ("K. Thistlewood", "Kaverion J. Thistlewood", "Kaverion J Thistlewood")
            im = None
            if initials < 3:
                im = _INITIAL_DOT_RE.match(text, p) or (_INITIAL_BARE_RE.match(text, p) if n else None)
            if im is None:
                break
            g = _GAP_RE.match(text, im.end())
            if g is None and text[im.end() - 1] != ".":
                break
            q = g.end() if g else im.end()
            nxt_m = _WORD_RE.match(text, q) if upper is not True else None
            nxt_caps = False
            if nxt_m is None and caps and upper is not False:
                nxt_m = _CAPS_WORD_RE.match(text, q)
                if nxt_m is not None:
                    nxt_caps = True
            if _INITIAL_DOT_RE.match(text, q) or (
                nxt_m is not None and (
                    (_caps_name_like(nxt_m.group()) if nxt_caps else name_like(nxt_m.group()))
                    or (loose and n and not nxt_caps and _surname_slot(nxt_m.group()))
                )
            ):
                initials += 1
                p = q
                continue
            if n and text[im.end() - 1] == "." and _INITIAL_END_RE.match(text, im.end()):
                e = im.end()  # "Thistlewood, Kaverion J." at the end of a field: the initial closes the name
            break
        if not (_caps_name_like(m.group()) if in_caps else name_like(m.group())):
            if loose and n and not in_caps and _surname_slot(m.group()):
                n += 1
                e = m.end()
            break
        upper = in_caps
        n += 1
        e = m.end()
        if _POSS_RE.match(text, e):
            break  # "Quillfeather's report": the possessive ends the name
        g = _GAP_RE.match(text, e)
        if not g:
            break
        q = g.end()
        pm = _PART_RE.match(text, q)
        if pm:
            # Allow multi-word particles ("van den Bosch", "de la Cruz", "Ait Ben")
            q_part = pm.end()
            for _ in range(2):
                g2 = _GAP_RE.match(text, q_part)
                if not g2:
                    q_part = -1
                    break
                pm2 = _PART_RE.match(text, g2.end())
                if pm2:
                    q_part = pm2.end()
                elif _WORD_RE.match(text, g2.end()):
                    q = g2.end()
                    break
                else:
                    break
        p = q
    if not n:
        return None
    if upper:
        b = _b()
        lows = [fold_word(w).lower() for w in re.findall(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", text[s:e])
                if len(w) > 1]
        known = any(w in b.all_first_names or w in b.surname_role for w in lows)
        if n < 2 and not initials and not known and not lone:
            return None  # one unknown word in capitals may be an acronym or a company
        if not any(w in b.all_first_names or not _plain(w.capitalize()) for w in lows):
            return None  # "PRICE CHANGE": English words in capitals
        g = _GAP_RE.match(text, e)
        nx = _CAPS_WORD_RE.match(text, g.end()) if g else None
        if nx and fold_word(nx.group()).lower() in _org_words():
            return None  # "ZARVEX TRADING LTD": a company
    if initials and n < 2:
        n = 2
    return s, e, n


_END_RE = re.compile(r"\*{0,2}[   ]*(?:$|[,!:;.?)\]\n\r|•<\"”'’]|[   ][–—\-][   ]|[   ]\()")
_ORG_AFTER_RE = re.compile(
    r"[   ,]*(?:&|and[   ]+(?:Co|Sons|Partners|Associates)\b|(?:Inc|Ltd|LLC|LLP|PLC|plc|Corp|Co|GmbH|AG|SA|"
    r"Group|Holdings|Limited|Company|Corporation|Foundation|Trust|Institute|University|College|School|Hospital|"
    r"Clinic|Centre|Center|Bank|Council|Association|Society|Club|Team|Agency|Services|Solutions|Systems|"
    r"Partners|Associates|Studio|Studios|Labs?|Media|Press|Publishing)\b)")


def _ends_clean(text: str, e: int) -> bool:
    return _END_RE.match(text, e) is not None and _ORG_AFTER_RE.match(text, e) is None


_GREET_RE = re.compile(
    r"(?:(?<=^)|(?<=[\n\r.!?;:\"“(\[|•–—>])|(?<=[\n\r.!?;:\"“(\[|•–—>][   ]))"
    r"[   \t]*(?P<g>Dear|Dearest|Hello|Hi|Hiya|Hey|Greetings|Good[   ](?:morning|afternoon|evening|day)|"
    r"Welcome|Congratulations|Congrats|Thanks|Thank[   ]you|Many[   ]thanks)"
    r"(?:,)?[   ]+\*{0,2}(?:(?:Engineer|Director|Manager|Officer|Coach|Chef|Pastor|Nurse)[   ]+)?(?=[A-ZÀ-Þ])")
_DEAR_ANY_RE = re.compile(
    r"(?<![\w])Dear[   ]+\*{0,2}(?:(?:Engineer|Director|Manager|Officer|Coach|Chef|Pastor|Nurse)[   ]+)?(?=[A-ZÀ-Þ])")
_SIGNOFF_RE = re.compile(
    r"(?i)(?<![\w])(?P<s>(?:(?:best|kind|kindest|warm|warmest|with[   ](?:kind|warm|best)|many|warm[   ]and)"
    r"[   ])?(?:regards|wishes)|sincerely|yours[   ](?:sincerely|faithfully|truly|respectfully|cordially)|"
    r"respectfully|cordially|cheers|thanks|thank[   ]you|many[   ]thanks|best|warmly|love|take[   ]care|"
    r"with[   ]gratitude|gratefully|all[   ]the[   ]best|until[   ]next[   ]time|signed)"
    r"(?:[   ]*[,!.])?(?P<nl>[   \t]*(?:\r?\n[   \t]*)+|[   ]+)(?=[A-ZÀ-Þ])")
_LABELS = (
    r"(?:full|first|given|middle|last|family|maiden|legal|preferred|nick|user)?[   ]?name|surname|forename|"
    r"(?:patient|customer|client|applicant|employee|student|participant|attendee|guest|member|holder|passenger|"
    r"traveller|traveler|tenant|landlord|owner|buyer|seller|driver|caller|visitor|volunteer|candidate|nominee|"
    r"contact|beneficiary|recipient|sender|account[   ]holder|card[   ]?holder|policy[   ]holder|"
    r"emergency[   ]contact|next[   ]of[   ]kin|guardian|parent|spouse|partner|user)(?:[   ]name)?|"
    r"collector|author|speaker|presenter|host|organi[sz]er|coordinator|supervisor|teacher|instructor|trainer|"
    r"tutor|mentor|coach|interviewer|interviewee|witness|signatory|signed(?:[   ]by)?|signature|"
    r"(?:prepared|submitted|approved|reviewed|requested|reported|completed|recorded|written|issued|checked|"
    r"verified|authori[sz]ed|attended|conducted|led)[   ]by|issued[   ]to|bill[   ]to|attn|attention|from|to|cc|"
    r"doctor|physician|nurse|therapist|consultant|counsel(?:l?or)?|referee|assessor|examiner|inspector|"
    r"agent|representative|rep|manager|lead|chair|moderator|reviewer|approver|requester|assignee|reporter")
_FIELD_RE = re.compile(
    r"(?i)(?:(?<=^)|(?<=[\n\r|•;,(\[\t])|(?<=[\n\r|•;,(\[\t][   ])|(?<=[   ][–—\-][   ])|"
    r"(?<=[.!?][   ]))[   ]*(?:\d{1,2}\.[   ]+)?(?P<lab>" + _LABELS + r")[   ]*(?:\([^)\n]{1,20}\)[   ]*)?[:=][   ]*"
    r"(?=[A-ZÀ-Þ])")
_COLON_RE = re.compile(r"[:=]")


# the last word of every label of ``_LABELS`` (speed: a colon is read only after one of them)
_LABEL_LAST = frozenset("""
name surname forename patient customer client applicant employee student participant attendee guest member holder
passenger traveller traveler tenant landlord owner buyer seller driver caller visitor volunteer candidate nominee
contact beneficiary recipient sender kin guardian parent spouse partner user collector author speaker presenter host
organiser organizer coordinator supervisor teacher instructor trainer tutor mentor coach interviewer interviewee
witness signatory signed signature by to attn attention from cc doctor physician nurse therapist consultant counsel
counsellor counselor referee assessor examiner inspector agent representative rep manager lead chair moderator
reviewer approver requester assignee reporter issued
""".split())
_WORD_BEFORE_COLON_RE = re.compile(r"([A-Za-z]+)[   ]*(?:\([^)\n]{1,20}\)[   ]*)?\Z")


def _field_matches(text: str):
    """The matches of ``_FIELD_RE``, tried only at the 60 characters before each colon that follows a label word
    (speed)."""
    if ":" not in text and "=" not in text:
        return
    last = -1
    n_text = len(text)
    for c in _COLON_RE.finditer(text):
        cs = c.start()
        if cs == 0:
            continue
        prev = text[cs - 1]
        if prev.isdigit():
            continue  # timestamps like "10:32" cannot end a label word
        if prev.isascii() and prev.isalpha():
            k = cs - 1
            while k > 0 and text[k - 1].isascii() and text[k - 1].isalpha():
                k -= 1
            if text[k:cs].lower() not in _LABEL_LAST:
                continue
        else:
            w = _WORD_BEFORE_COLON_RE.search(text, max(0, cs - 32), cs)
            if w is None or w.group(1).lower() not in _LABEL_LAST:
                continue
        lo = max(last, cs - 60, 0)
        m = _FIELD_RE.search(text, lo, min(n_text, c.end() + 40))
        while m is not None and m.end() <= cs:
            m = _FIELD_RE.search(text, m.end(), min(n_text, c.end() + 40))
        if m is not None and m.start() <= cs < m.end():
            last = m.end()
            yield m


_FIELD_END_RE = re.compile(
    r"[   ]*(?:$|[\n\r|•;,(<\[]|[   ]?[–—][   ]|[.!?](?:[   ]|$)|[   ]-[   ]|"
    r"(?<=[   ])(?:[A-Z][a-z]+[   ]?){1,3}:)")
_FIELD_COMMA_RE = re.compile(_SP + r"?," + _SP + r"{1,2}(?=[A-ZÀ-Þ])")
_BY_RE = re.compile(
    r"(?i)(?<![\w])(?:led|authored|written|signed|prepared|chaired|submitted|overseen|curated|drafted|presented|"
    r"hosted|organi[sz]ed|moderated|facilitated|coordinated|conducted|reviewed|review|approved|edited|compiled|issued|"
    r"endorsed|narrated|illustrated|photographed|interviewed|taught|delivered|verified|certified|witnessed|"
    r"attested|supervised|managed|founded|created|designed|developed|translated|recorded|reported|requested|"
    r"initiated|proposed|nominated|recommended|referred|introduced|invited|contacted|accompanied|assisted|"
    r"represented|sent|shared|posted|uploaded|filed|completed|filled|headed|run|guided|mentored|coached|"
    r"trained|treated|examined|seen|signed[   ]off|countersigned|co-?authored|co-?signed|spearheaded|"
    r"championed|inspired|commissioned|sponsored|funded|backed|hand[   ]?written|penned|composed|"
    r"performed|sung|played|directed|produced|starring)[   ]+by[   ]+(?:(?:myself|me|ourselves)"
    r"[   ]*,[   ]*)?(?=[A-ZÀ-Þ])")
_BY_AT_RE = re.compile(r"(?i)(?<=[   ])by[   ]+(?=[A-ZÀ-Þ(mo])")


_BY_LAST_WORDS = frozenset("""
led authored written signed prepared chaired submitted overseen curated drafted presented hosted organised organized
moderated facilitated coordinated conducted reviewed review approved edited compiled issued endorsed narrated illustrated
photographed interviewed taught delivered verified certified witnessed attested supervised managed founded created
designed developed translated recorded reported requested initiated proposed nominated recommended referred introduced
invited contacted accompanied assisted represented sent shared posted uploaded filed completed filled headed run
guided mentored coached trained treated examined seen off countersigned coauthored cosigned co-authored co-signed
spearheaded championed inspired commissioned sponsored funded backed handwritten hand-written penned composed
performed sung played directed produced starring
""".split())


def _by_matches(text: str):
    """The matches of ``_BY_RE``, tried only where " by " stands after a known authorship verb before a capital."""
    n_text = len(text)
    for b in _BY_AT_RE.finditer(text):
        bs = b.start()
        j = bs
        while j > 0 and text[j - 1] in " \u00a0\u202f":
            j -= 1
        k = j
        while k > 0 and (text[k - 1].isalpha() or text[k - 1] == "-"):
            k -= 1
        if text[k:j].lower() not in _BY_LAST_WORDS:
            continue
        m = _BY_RE.search(text, max(0, bs - 40), min(n_text, b.end() + 30))
        while m is not None and m.end() <= bs:
            m = _BY_RE.search(text, m.end(), min(n_text, b.end() + 30))
        if m is not None and m.start() <= bs < m.end():
            yield m


# the first letters of the words that start a sign-off and a greeting (as written) (speed: each
# pattern is tried only at the words that hold one, ``detectors._scan_at_stems``)
_SIGNOFF_STEMS = ("regards", "wishes", "sincerely", "yours", "respectfully", "cordially", "cheers", "thank", "best",
                  "warm", "love", "take", "with", "gratefully", "all", "until", "signed", "many", "kind")
_SIGNOFF_STEMS_ASCII = ("regards", "wishes", "sincerely", "yours", "respectfully", "cordially", "cheers", "thank",
                        "best", "warm regards", "warm wishes", "warmest", "warm and", "warmly", "love", "take care",
                        "with kind", "with warm", "with best", "with gratitude", "gratefully", "all the best",
                        "until next", "signed", "many regards", "many wishes", "many thanks", "kind regards",
                        "kind wishes", "kindest")
_GREET_STEMS = ("Dear", "Hello", "Hi", "Hey", "Greetings", "Good", "Welcome", "Congrat", "Thank", "Many")


# letters after a name on the line of a sign-off (a degree, an honour, an office: "PhD", "M.B.A.", "CEO") and a
# bracket ("(she/her)", "(Head of Sales)"): the name ends before them and the line may go on to its end
_LETTERS_AFTER_RE = re.compile(r",?" + _SP + r"{1,2}(?P<t>[A-Za-z](?:\.?[A-Za-z]){1,8}\.?)(?![" + _L + r"\d])")
_BRACKET_AFTER_RE = re.compile(_SP + r"{0,2}\([^()\n\r]{1,40}\)")

_NEXT_LINE_END_RE = re.compile(r"[   ]*(?:$|\r?\n|,|[   ][–—\-|][   ]|\|)")


def _after_letters(text: str, e: int) -> int:
    """The end of the letters and of the bracket that follow a name ending at ``e`` (``e`` when none follows).
    Letters: a listed post-nominal, or two to six capitals that are no company word."""
    k = e
    for _ in range(4):
        m = _LETTERS_AFTER_RE.match(text, k)
        if m is None:
            break
        tok = m.group("t").replace(".", "")
        low = tok.lower()
        if low not in _POSTNOMINALS and not (tok.isupper() and 2 <= len(tok) <= 6 and low not in _org_words()):
            break
        k = m.end()
    m = _BRACKET_AFTER_RE.match(text, k)
    return m.end() if m else k


def _det():
    from . import detectors as det  # here: detectors imports modules that import this one

    return det


_SPEECH_NEAR_RE = re.compile(r"[^\n:]{0,70}?(?::|\b(?:wrote|writes|said|says|replied|replies|asked|asks|added|adds|"
                             r"exclaimed|whispered|shouted|joked|laughed|smiled|sighed|nodded|told|tells|emailed|"
                             r"texted|messaged)\b)")
_SPEAKER_RE = re.compile(r"(?m)^[   \t>*\-•]*(?=[A-ZÀ-Þ])")
# a line of a dialogue or a chat log: a name of one or two words, then a colon and a message of three words or more
_DIALOGUE_LINE_RE = re.compile(r"(?m)^[ \t>*\-•]*(?P<head>[A-ZÀ-Þ][\w'’\-]+(?:[ \t][A-ZÀ-Þ][\w'’\-]+)?)[ \t]*:[ \t]*\S+[ \t]+\S+"
                               r"[ \t]+\S+")


def _speaker_head(head: str) -> bool:
    first = re.split(r"[ \t]", head, 1)[0]
    if fold_word(first).lower() in _b().all_first_names:
        return True
    return name_like(first) and not _plain(first) and not _coined(first)


def _dialogue(text: str) -> tuple[bool, bool]:
    """(a speaker repeats, the text has two lines or more with a name before a colon). One speaker before a colon
    on two lines or more makes a dialogue or a chat log. Two lines with two different head words are as often a
    glossary or a list of fields ("Term: three words or more"): a head word of such a text is a speaker only when
    its own line reads as speech (``_SPEECH_WORDS_RE``). A repeated English heading ("Note: ...") is no speaker."""
    seen: set[str] = set()
    repeat = False
    for m in _DIALOGUE_LINE_RE.finditer(text):
        if not _speaker_head(m.group("head")):
            continue
        key = fold_word(m.group("head")).lower()
        if key in seen:
            repeat = True
            break
        seen.add(key)
    return repeat, repeat or len(seen) >= 2


# words and marks of speech in the line of a chat: the first and the second person, an answer word, a greeting,
# a question or an exclamation. A glossary line is written in the third person.
_SPEECH_WORDS_RE = re.compile(r"(?:\bI\b|(?i:\b(?:you|your|yours|me|my|mine|i['’](?:m|ll|ve|d)|yes|yeah|yep|nope|ok|okay"
                              r"|thanks|thank|please|hi|hello|hey|sorry|sure|bye|lol)\b)|[?!])")
_SPEAKER_MID_RE = re.compile(r"(?<=['\"”’.!?:])[   ]+(?=[A-ZÀ-Þ])")
# a speaker after the date or the time stamp of a chat export ("11/02/2026 Kaverion Thistlewood (10:32 AM): ...",
# "2nd March 2026 Kaverion Thistlewood: '...'", "December/36 Xiaorui Marmeys (10:07 PM): ...", "June/81 Robertino says:")
_SPEAKER_STAMP_RE = re.compile(
    r"(?:\d{1,2}(?:(?:\d{0,2}[/.\-]\d{1,2}[/.\-]\d{1,4}(?:[T \xa0\u202f]\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?Z?)?)|"
    r"(?:st|nd|rd|th)?[ \xa0\u202f][A-Z][a-z]{2,8}[ \xa0\u202f]\d{4}|:\d{2}(?::\d{2})?(?:[ \xa0\u202f]?[AaPp][Mm])?)|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)/\d{2,4})"
    r"[ \xa0\u202f,\-–]+(?=[A-ZÀ-Þ])")
_SPEECH_AFTER_RE = re.compile(
    r"(?P<br>[   ]*\([^)\n]{1,30}\))?(?P<at>[   ]*@[   ]*\d{1,2}:\d{2}(?::\d{2})?(?:[   ]?[AaPp][Mm])?)?[   ]*(?:(?P<colon>:)[   ]*(?=[\'\"“‘A-Za-z(\[])|(?<=[   ])(?P<verb>wrote|writes|said|says|"
    r"replied|replies|asked|asks|added|adds|exclaimed|whispered|shouted|joked|laughed|smiled|sighed|"
    r"nodded|told|tells|emailed|texted|messaged)\b(?P<vcolon>[   ]?:)?)")
_TIME_RE = re.compile(r"\d{1,2}:\d{2}")
# ``weak``: "I am", "I'm" and "this is" stand as often before a project, a team, a product or a place as before a
# person ("This is Kestrel.", "I am Head of Sales"): one unknown word after them is no name (see rule 6)
_SELF_RE = re.compile(
    r"(?i)(?<![\w])(?:my" + _SP + r"+(?:full" + _SP + r"+)?name" + _SP + r"+is|name['’]s|(?P<weak>i" + _SP
    + r"+am|i['’]m|this" + _SP + r"+is)|call" + _SP + r"+me|signed(?:" + _SP + r"*,)?|undersigned(?:" + _SP
    + r"*,)?)" + _SP + r"+(?=[A-Z])")
_I_COMMA_RE = re.compile(r"(?:(?<=^)|(?<=[\n\r.!?\"“])|(?<=[\n\r.!?\"“][   ]))[   ]*I,[   ]+(?=[A-Z])")
_EMAIL_RE = re.compile(r"(?<![\w.+\-])([\w.+\-]{2,64})@[\w\-]+(?:\.[\w\-]+)+")
_CONTACT_BRACKET_RE = re.compile(
    r"(?i)[(,][   ]*(?:e-?mail|phone|tel|mobile|cell|age|aged|dob|d\.o\.b\.|born|id|ssn|contact|"
    r"ext|employee|staff|badge|passport|licen[cs]e)\b")


_SELF_STEMS_ASCII = ("my ", "name's", "name’s", "i am", "i'm", "i’m", "this is", "call me", "signed", "undersigned")
_SELF_STEMS_LOOSE = ("my", "name", "i ", "i\u00a0", "i\u202f", "i'm", "i’m", "this", "call", "signed", "undersigned")
_CONTACT_SUBS = ("mail", "phone", "tel", "mobile", "cell", "age", "dob", "d.o.b", "born", "id", "ssn", "contact",
                 "ext", "employee", "staff", "badge", "passport", "licen")


def _spans(text: str, *, model: bool = False) -> Iterator[tuple[int, int, str]]:
    low_text = _det().low_text(text)
    n_text = len(text)
    # 1. greetings
    for m in _scan_at_stems(_GREET_RE, text, (), _GREET_STEMS):
        r = _run(text, m.end(), 6, loose=True, caps=True)
        if r and _ends_clean(text, r[1]):
            yield r[0], r[1], "short_greeting"
    if "dear" in low_text:
        for m in _DEAR_ANY_RE.finditer(text):
            r = _run(text, m.end(), 6, loose=True)
            if r and _ends_clean(text, r[1]):
                yield r[0], r[1], "short_greeting"
    # 2. sign-offs: the name alone on the next line (or before ", role"), or at the end of the same line
    signoff_stems = _SIGNOFF_STEMS if ("\u00a0" in text or "\u202f" in text) else _SIGNOFF_STEMS_ASCII
    for m in _scan_at_stems(_SIGNOFF_RE, text, signoff_stems):
        p = m.end()
        r = _run(text, p, 5, loose=True, caps=True)
        if not r:
            continue
        s, e, n = r
        same_line = "\n" not in m.group("nl")
        e2 = _after_letters(text, e)  # "Kaverion Thistlewood MBA", "Zarvenka (she/her)": the name ends at ``e``
        after = text[e:e + 3]
        if same_line:
            if not any(re.match(r"[   ]*(?:[.!]?[   ]*(?:\r?\n|$))", text[k:k + 4]) for k in {e, e2}):
                continue
            if m.group("s").lower() in ("best", "love", "signed") and n < 2 and \
                    fold_word(text[s:e]).lower() not in _b().all_first_names:
                continue
        elif not _NEXT_LINE_END_RE.match(after) and not (e2 > e and _NEXT_LINE_END_RE.match(text, e2, e2 + 3)):
            if not (n_text <= _SHORT_TEXT and re.match(r"[ \u00a0\u202f]+(?:from|at|on|with)[ \u00a0\u202f]+(?:the[ \u00a0\u202f]+)?", text[e:e + 20])):
                continue
        if _ORG_AFTER_RE.match(text, e):
            continue
        yield s, e, "short_signoff"
    # 3. field labels
    for m in _field_matches(text):
        lab = m.group("lab").lower()
        r = _run(text, m.end(), 6, loose=True, caps=True)
        alone = r is None
        if alone:
            r = _run(text, m.end(), 2, caps=True, lone=True)  # "PATIENT: THISTLEWOOD, KAVERION"
        if not r:
            # "To: Comfort <2002P@outlook.com>": a display word right before "<email>" on To/From/Cc
            if lab in ("to", "from", "cc"):
                dm = re.match(r"(" + _WORD + r")(?=[ \u00a0\u202f]+<[^>\s@]+@[^>\s@]+>)", text[m.end():m.end() + 80])
                if dm and fold_word(dm.group(1)).lower() not in _never():
                    yield m.end(), m.end() + dm.end(1), "short_field"
            continue
        s, e, n = r
        if not _FIELD_END_RE.match(text, e) or _ORG_AFTER_RE.match(text, e):
            if not (n_text <= _SHORT_TEXT and lab == "user" and re.match(r"[ \u00a0\u202f]+posted\b", text[e:e + 12])):
                continue
        # "Name: Thistlewood, Kaverion": the given names after a comma (each part is a name, one code each)
        more: list[tuple[int, int]] = []
        k = e
        while len(more) < 3:
            c = _FIELD_COMMA_RE.match(text, k)
            r2 = _run(text, c.end(), 3, title=False, caps=True, lone=True) if c else None
            if not r2 or not _FIELD_END_RE.match(text, r2[1]) or _ORG_AFTER_RE.match(text, r2[1]):
                break
            more.append((r2[0], r2[1]))
            k = r2[1]
        if alone and not more:
            continue
        if lab in ("to", "from", "cc", "lead", "chair", "host", "agent", "rep", "manager") and n < 2 and not more \
                and fold_word(text[s:e]).lower() not in _b().all_first_names \
                and not re.match(r"[ \u00a0\u202f]+<[^>\s@]+@[^>\s@]+>", text[e:e + 80]):
            continue  # "To: Finance", "Lead: Kestrel": one unknown word after a header word may be a team
        yield s, e, "short_field"
        for s2, e2 in more:
            yield s2, e2, "short_field"
    # 4. authorship with "by"
    for m in _by_matches(text):
        r = _run(text, m.end(), 6)
        if r and _ORG_AFTER_RE.match(text, r[1]) is None:
            s, e, n = r
            w = text[s:e]
            if n >= 2 or fold_word(w).lower() in _b().all_first_names or _title_re().match(text, m.end()) \
                    or (n_text <= _SHORT_TEXT and n == 1 and name_like(w) and not _plain(w) and not _coined(w)
                        and fold_word(w).lower() not in _b().places):
                yield s, e, "short_by"
    # 5. speakers and writers
    dialogue = None  # read once (:func:`_dialogue`)
    has_colon = ":" in text
    if has_colon:
        spk_res = (_SPEAKER_RE, _SPEAKER_MID_RE, _SPEAKER_STAMP_RE) if any(c.isdigit() for c in text) else (_SPEAKER_RE, _SPEAKER_MID_RE)
    else:
        spk_res = (_SPEAKER_RE,)
    for rx in spk_res:
        colon_only = rx is not _SPEAKER_RE
        if rx is _SPEAKER_STAMP_RE:
            if text.count(":") <= 80:
                # Few colons: search only merged windows before each ":" (same-line colon is required below)
                c_wins: list[list[int]] = []
                ci = text.find(":")
                while ci >= 0:
                    ws = max(0, ci - 110)
                    if c_wins and ws <= c_wins[-1][1]:
                        if ci > c_wins[-1][1]:
                            c_wins[-1][1] = ci
                    else:
                        c_wins.append([ws, ci])
                    ci = text.find(":", ci + 1)
                it = (m for ws, we in c_wins for m in rx.finditer(text, ws, we))
            else:
                it = _det().scan_at_digit_runs(rx, text)
        else:
            it = rx.finditer(text)
        for m in it:
            pos = m.end()
            if colon_only:
                nl = text.find("\n", pos, min(n_text, pos + 70))
                lim = nl if nl >= 0 else min(n_text, pos + 70)
                if text.find(":", pos, lim) < 0:
                    continue  # _SPEAKER_MID_RE and _SPEAKER_STAMP_RE only yield when a colon follows on the same line
            elif not _SPEECH_NEAR_RE.match(text, pos):
                continue  # speed: no colon and no verb of speech in the next words
            r = _run(text, pos, 5, title=True)
            if not r or _ORG_AFTER_RE.match(text, r[1]) is not None:
                continue
            sp = _SPEECH_AFTER_RE.match(text, r[1])
            if not sp:
                continue
            if sp.group("colon"):
                rest = text[sp.end():sp.end() + 80].split("\n", 1)[0]
                quoted = rest[:1] in "'\"“‘"
                timed = bool(sp.group("at")) or _TIME_RE.search(sp.group("br") or "") is not None
                if rx is _SPEAKER_STAMP_RE and not (quoted or timed):
                    continue  # after a date, a speaker needs a quote or a time in brackets
                if not quoted and not timed and (rx is _SPEAKER_MID_RE or len(rest.split()) < 3
                                   or not re.search(r"[   ][a-z]", rest)):
                    continue  # "Sex: F", "Zip: 99999": a form field, not a speaker
                if not quoted and r[2] < 2 and not sp.group("at"):
                    word = text[r[0]:r[1]]
                    if (_plain(word) or _coined(word)) and fold_word(word).lower() not in _b().all_first_names:
                        continue  # "Escalation: we ...": a heading word
                    if dialogue is None:
                        dialogue = _dialogue(text)
                    if fold_word(word).lower() not in _b().all_first_names and not dialogue[0] and not (
                            dialogue[1] and _SPEECH_WORDS_RE.search(text[sp.end():sp.end() + 240].split("\n", 1)[0])):
                        # 0.4.6 (Track 4): in a short message, a single rare non-dictionary name opening a line with
                        # conversational speech ("Ladys: Can't wait for the celebration!") is a speaker.
                        if not (n_text <= _SHORT_TEXT and (rx is _SPEAKER_RE or (rx is _SPEAKER_STAMP_RE and timed))
                                and (_SHORT_CONV_RE.search(text[sp.end():sp.end() + 120].split("\n", 1)[0]) or timed)):
                            continue
            elif rx is _SPEAKER_MID_RE:
                continue
            elif rx is _SPEAKER_STAMP_RE:
                if not sp.group("vcolon"):
                    continue  # "June/81 Robertino says: '...'"
            elif r[2] < 2 and not sp.group("vcolon") and fold_word(text[r[0]:r[1]]).lower() not in _b().all_first_names:
                word = text[r[0]:r[1]]
                if not (n_text <= _SHORT_TEXT and name_like(word) and not _plain(word) and not _coined(word)
                        and sp.group("verb") in _HUMAN_SPEECH_VERBS):
                    continue  # "Northvale said": one unknown word before a verb may be a company ("X wrote:" is a writer)
            yield r[0], r[1], "short_speaker"
    # 5b. 0.4.6 (Track 4): short-text single rare-name human actions, dash sign-offs, and direct vocatives (Rapide only)
    if not model and n_text <= _SHORT_TEXT:
        for s, e, rule in _short_single_person(text):
            yield s, e, rule
    # 6. self-introductions
    self_stems = (_SELF_STEMS_LOOSE if ("\u00a0" in text or "\u202f" in text or "  " in text) else _SELF_STEMS_ASCII)
    for m in _scan_at_stems(_SELF_RE, text, self_stems):
        r = _run(text, m.end(), 3, caps=False)
        if not r:
            continue
        s, e, n = r
        if not _ends_clean(text, e) and n < 2:
            continue
        if m.group("weak") and n < 2 and s == m.end() \
                and fold_word(text[s:e]).lower() not in _b().all_first_names:
            continue  # "This is Kestrel.": one unknown word with no title needs a first name of the lexicon
        yield s, e, "short_self"
    if "I," in text:
        for m in _I_COMMA_RE.finditer(text):
            r = _run(text, m.end(), 3, caps=True)
            if not r:
                continue
            s, e, n = r
            if not text.startswith(",", e):
                continue
            yield s, e, "short_self"
    # 7. e-mail local parts, and a full name before a contact bracket
    locals_: list[str] = []
    if "@" in text:
        at_wins: list[list[int]] = []
        at = text.find("@")
        while at >= 0:
            ws = max(0, at - 66)
            we = min(n_text, at + 130)
            if at_wins and ws <= at_wins[-1][1]:
                if we > at_wins[-1][1]:
                    at_wins[-1][1] = we
            else:
                at_wins.append([ws, we])
            at = text.find("@", at + 1)
        for ws, we in at_wins:
            for m in _EMAIL_RE.finditer(text, ws, we):
                locals_.append(m.group(1).lower())
    if locals_:
        locals_ = [loc for loc in locals_ if not _shared_local(loc)]
        # pieces of a local part of two pieces or more ("zarvenka.q", "z.quillfeather"); a one-piece local part
        # ("denver@", "zarvenkaq@") is read only as the joined form of two name words (below)
        split = {loc: [q for q in _LOCAL_SPLIT_RE.split(loc) if q] for loc in set(locals_)}
        pieces = {p for parts in split.values() if len(parts) >= 2 for p in parts if len(p) >= 3}
        # the name words that start or end a joined local part ("zarvenka" of "zarvenkaquill"), read from the
        # local parts once: the test of a word of the text is then one look-up (it was one test per address)
        ends: set[str] = set()
        place_surnames: set[str] = set()
        places = _b().places
        for parts in split.values():
            j = "".join(parts)
            short_org_tail = len(parts) == 1 and any(j[-n:] in _org_words() for n in (4, 5))
            for n in range(4, len(j) - 2):
                ends.add(j[:n])
                tail = j[-n:]
                ends.add(tail)
                # A joined given name and surname can also spell a place name ending in a word such as "bank".
                if short_org_tail and tail in places and tail not in _never():
                    given = j[:-n].capitalize()
                    if name_like(given) and (not _plain(given) or given.lower() in _b().all_first_names):
                        place_surnames.add(tail)
        hits: list[list[int]] = []
        want = pieces | ends
        if want:
            ascii_only = text.isascii()
            all_first = _b().all_first_names
            for m in _WORD_RE.finditer(text):
                w = m.group()
                if len(w) < 3:
                    continue
                low = w.lower() if ascii_only else fold_word(w).lower()
                if low not in want:
                    continue
                if low not in place_surnames and (not name_like(w) or (_plain(w) and low not in all_first)):
                    continue  # "Field" of "field.ops@...": an English word, not a name
                if hits and _GAP_RE.fullmatch(text, hits[-1][1], m.start()):
                    hits[-1][1] = m.end()  # "Zarvenka Quillfeather": one name, one code
                else:
                    hits.append([m.start(), m.end()])
        for hs, he in hits:
            yield hs, he, "short_email_name"
    if ("(" in text or "," in text) and any(s in low_text for s in _CONTACT_SUBS):
        for m in _CONTACT_BRACKET_RE.finditer(text):
            e = m.start()
            # walk back over two or three name words that end right before the bracket
            k = e
            words = []
            while len(words) < 3:
                j = k
                while j > 0 and text[j - 1] in "   ":
                    j -= 1
                wm = re.search(_WORD + r"\Z", text[max(0, j - 40):j])
                if not wm:
                    break
                ws = j - len(wm.group())
                if not name_like(wm.group()):
                    break
                words.append((ws, j))
                k = ws
            if len(words) >= 2:
                yield words[-1][0], words[0][1], "short_contact_name"


_SHORT_CONV_RE = re.compile(
    r"(?:\bI\b|(?i:\b(?:i['’](?:m|ll|ve|d)|can['’]t|won['’]t|don['’]t|didn['’]t|we['’](?:ll|re)|that['’]s|"
    r"got[ \u00a0\u202f]+it|no[ \u00a0\u202f]+problem|thanks|thank[ \u00a0\u202f]+you|hey|hi|hello|sorry|sure|"
    r"true|great|awesome|agreed|exactly|you|your|me|my)\b)|[?!])"
)
_HUMAN_SPEECH_VERBS = frozenset({"asked", "asks", "replied", "replies", "texted", "emailed", "messaged", "wrote",
                                 "adds", "added", "whispered", "shouted", "joked", "laughed", "smiled", "sighed",
                                 "nodded", "exclaimed"})
_SHORT_ACTION_RE = re.compile(
    r"(?<![\w'’\-])(?P<w>" + _WORD + r"(?:" + _SP + r"(?:(?i:" + "|".join(sorted(_PARTICLES, key=len, reverse=True))
    + r")" + _SP + r"){0,2}" + _WORD + r"){0,3})" + _SP + r"+(?:"
    r"(?:just" + _SP + r"+|also" + _SP + r"+|recently" + _SP + r"+)?"
    r"(?:asked|asks|replied|wrote|adds|added|texted|emailed|e-mailed|phoned|messaged|prefers|welcomes|posted|"
    r"accessed" + _SP + r"+the" + _SP + r"+system|identified" + _SP + r"+as|"
    r"suggested" + _SP + r"+(?:we|that|to)|provided" + _SP + r"+a" + _SP + r"+copy)\b|"
    r"will" + _SP + r"+(?:draft|coordinate|send|review|prepare|lead|handle|follow|update|share|call)\b|"
    r"here," + _SP + r"+a\b|"
    r"\(born" + _SP + r"+on\b|\(ID:" + _SP + r"|\(email:|"
    r"from" + _SP + r"+[A-Z][a-z]+(?:" + _SP + r"+[A-Z][a-z]+)?" + _SP + r"+(?:received|asked|sent|replied|wrote|submitted)\b)"
)
_SHORT_PRE_PERSON_RE = re.compile(
    r"(?i:\b(?:message" + _SP + r"+from|according" + _SP + r"+to|including|grandma|grandpa|grandmother|grandfather|"
    r"with" + _SP + r"+you,|that" + _SP + r"+you,|subject:" + _SP + r"+(?:director|manager|engineer|officer|coach|doctor|professor))|"
    r"\b(?:got" + _SP + r"+it|thank(?:s|" + _SP + r"+you)|journey|welcome|congrats|sorry|please|hey|hi|hello),)"
    + _SP + r"+(?P<w>" + _WORD + r")(?=[!;,.\s'’\(])"
)
_SHORT_DASH_SIGNOFF_RE = re.compile(r"[.!?]" + _SP + r"+[–—]" + _SP + r"+(?P<w>" + _WORD + r")[ \u00a0\u202f]*\Z")


def _short_single_person(text: str) -> Iterator[tuple[int, int, str]]:
    """0.4.6 (Track 4): in short everyday texts (<= 1200 chars), a single rare name or 2-4 word name in an
    unmistakable personal-action, end-of-message dash sign-off, or direct-address frame."""
    places = _b().places
    for rx, rule in ((_SHORT_ACTION_RE, "short_action"), (_SHORT_DASH_SIGNOFF_RE, "short_signoff"),
                     (_SHORT_PRE_PERSON_RE, "short_greeting")):
        for m in rx.finditer(text):
            frag = m.group("w")
            ws = list(_WORD_RE.finditer(frag))
            if not ws:
                continue
            if len(ws) == 1:
                w = ws[0].group()
                low = fold_word(w).lower()
                if len(w) < 3 or low in places or low in _CITIES or not name_like(w) or _plain(w) or _coined(w):
                    continue
            else:
                if any(_public_body_word(x.group()) or _coined(x.group()) for x in ws):
                    continue
                first_low = fold_word(ws[0].group()).lower()
                last_low = fold_word(ws[-1].group()).lower()
                if first_low in _RANK_WORDS or first_low in _PLACE_FIRST or last_low in _PLACE_END:
                    continue
                if not all(_short_pair_word(x.group()) for x in ws):
                    continue
                if not any(name_like(x.group()) and not _plain(x.group()) for x in ws):
                    continue
            if _ORG_AFTER_RE.match(text, m.end("w")) or _THE_BEFORE_RE.search(text, max(0, m.start("w") - 12), m.start("w")):
                continue
            yield m.start("w"), m.end("w"), rule
    # 0.4.6 (Track 4): short-text sign-off where first word is a dictionary word but second is a rare surname
    # ("Best regards,\n\nSamsara Ambroz")
    for m in _SIGNOFF_RE.finditer(text):
        p = m.end()
        if "\n" not in m.group("nl"):
            continue
        w1 = _WORD_RE.match(text, p)
        if not w1 or fold_word(w1.group()).lower() in _never():
            continue
        g = _GAP_RE.match(text, w1.end())
        if not g:
            continue
        w2 = _WORD_RE.match(text, g.end())
        if w2 and name_like(w2.group()) and not _plain(w2.group()) and not _coined(w2.group()) \
                and _NEXT_LINE_END_RE.match(text[w2.end():w2.end() + 3]) and not _ORG_AFTER_RE.match(text, w2.end()):
            yield w1.start(), w2.end(), "short_signoff"


_RUN_RE = re.compile(r"(?<![\w'’\-])" + _WORD + r"(?:[   ]{1,2}(?:(?i:" + "|".join(sorted(_PARTICLES, key=len, reverse=True))
                     + r")[   ]{1,2}){0,2}" + _WORD + r")+")  # never across a table column
_NUM_BEFORE_RE = re.compile(
    r"(?:^|[\n\r])[ \t]*\d{1,5}[A-Za-z]?,?[   ]+\Z|(?<!/)\b(?!19\d{2}\b|20\d{2}\b)\d{1,5}[A-Za-z]?[   ]+\Z")
# the name of a public body in its own language, in brackets after the English name ("the Regional Court
# (<two words of that language>)"): a translation, not a person
_BODY_BRACKET_RE = re.compile(
    r"(?:Court|Courts|Prosecutor|Prosecutors|Office|Committee|Commission|Panel|Governor|Board|Council|Ministry|"
    r"Minister|Agency|Tribunal|Authority|Authorities|Service|Services|Fund|Institute|Institution|Inspectorate|"
    r"Department|Directorate|Chamber|Assembly|Parliament|Senate|Administration|Registry|Register|Police|Prison|"
    r"Municipality|Prefecture|Region|Province|District|County|Journal|Gazette|Act|Code|Law)"
    r"[ \u00a0\u202f]*\([ \u00a0\u202f]*\Z")
_THE_BEFORE_RE = re.compile(r"(?i)\b(?:the|a|an|this|our|their|its|of[   ]the)[   ]+\Z")
_THAT_BEFORE_RE = re.compile(r"(?i)\bthat[   ]+\Z")


# A name pair with no cue needs a second signal (0.4.6, review of round 3): in long prose two capital words that
# are no English words are as often a foreign place, a paper or a product as a person.
#: a short everyday text (a message, a note, a short letter): at most this many characters
_SHORT_TEXT = 1200
#: a line of a form, a list or a table: the pair starts it or follows a field mark, or the line is a few words long
_FORM_LINE_WORDS = 6
_LIST_PREFIX_RE = re.compile(r"(?:" + _SP + r"*(?:\d+\.|\([a-zA-Z]\))" + _SP + r")?"
                             + _SP[:-1] + r">*\-•]*\Z")
_FIELD_MARK_BEFORE_RE = re.compile(r"(?:[\n\r|\t•;]|:" + _SP + r"|" + _SP + r"{2}|" + _SP + r"[–—\-]" + _SP + r")"
                                   + _SP[:-1] + r">*\-•]*\Z")
_BRACKET_BEFORE_RE = re.compile(r"[(\[][ \u00a0\u202f]?\Z")
# a line of a table or a schedule: leader dots, a tab, or a column gap inside the line
_TABLE_LINE_RE = re.compile(r"\.{3,}|…|\t|\S[ \u00a0\u202f]{3,}\S")
_CAP_TOKEN_RE = re.compile(r"(?<![\w'’\-])[A-ZÀ-Þ][" + _L + r"'’\-]{1,60}")


class _PairSignals:
    """The second signal of a name pair: a first name or a surname of the lexicon, a repeat of one of its words
    that is no English word, a short text, a line of a form, a table or a schedule, or an opening bracket right
    before it."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.short = len(text) <= _SHORT_TEXT
        self._counts: Optional[dict[str, int]] = None

    def _count(self, word: str) -> int:
        if self._counts is None:
            counts: dict[str, int] = {}
            for m in _CAP_TOKEN_RE.finditer(self.text):
                w = m.group()
                if w.endswith(("'s", "’s")):
                    w = w[:-2]
                counts[w] = counts.get(w, 0) + 1
            self._counts = counts
        return self._counts.get(word, 0)

    def ok(self, words: list, s: int, e: int) -> bool:
        if self.short:
            return True
        b = _b()
        lows = [fold_word(w.group()).lower() for w in words]
        if lows[0] in b.all_first_names or any(w in b.surname_role for w in lows):
            return True
        if any(not _plain(w.group()) and self._count(w.group()) >= 2 for w in words):
            return True
        text = self.text
        ls = text.rfind("\n", 0, s) + 1
        le = text.find("\n", e)
        le = len(text) if le < 0 else le
        if _LIST_PREFIX_RE.match(text, ls, s) or _FIELD_MARK_BEFORE_RE.search(text, max(ls, s - 6), s):
            return True
        if _BRACKET_BEFORE_RE.search(text, max(ls, s - 3), s) is not None:
            return True  # "(Dunvarro Quellmark, 8 sessions)": a name given in brackets
        line = text[ls:le]
        return len(line.split()) <= _FORM_LINE_WORDS or _TABLE_LINE_RE.search(line) is not None


_CAP_NEXT_RE = re.compile(_SP + r"([A-ZÀ-Þ][" + _L + r"'’\-]{1,40})")


def _company_after(text: str, e: int) -> bool:
    """One of the two capital words right after ``e`` is a company word of the bundle ("<Name> <Name> Commercial
    Banking", "<Name> <Name> Properties"): the words before it are a part of the name of a company."""
    for _ in range(2):
        m = _CAP_NEXT_RE.match(text, e)
        if m is None:
            return False
        if fold_word(m.group(1)).lower() in _org_words():
            return True
        e = m.end()
    return False


def _pairs(text: str, *, model: bool = False) -> Iterator[tuple[int, int, str]]:
    """8. Two to four name words in a row, one of them no English word ("Kaverion Thistlewood"): a full name, also
    with no cue, when a second signal stands with it (:class:`_PairSignals`), or when it stands in a list next to
    a pair that has one ("Priya Quellmark, Dunvarro Thistlewood and Ottrella Varnock"). Not after an article ("the
    Quillfern Marsh"), not before a company word."""
    if model:
        for s, e, _words in _pair_candidates(text):
            yield s, e, "short_pair"
        return
    signals = _PairSignals(text)
    found: list[list] = []  # [start, end, has a second signal]
    for s, e, words in _pair_candidates(text):
        found.append([s, e, signals.ok(words, s, e)])
    for step, order in ((-1, range(1, len(found))), (1, range(len(found) - 2, -1, -1))):
        for i in order:
            j = i + step  # the name before (first pass) or after (second pass) in the list
            a, b = (found[j], found[i]) if j < i else (found[i], found[j])
            if not found[i][2] and found[j][2] and _LIST_LINK_RE.fullmatch(text, a[1], b[0]):
                found[i][2] = True
    for s, e, ok in found:
        if ok:
            yield s, e, "short_pair"


# what stands between two names of a list ("A B, C D", "A B and C D", "A B, and C D", "A B; C D"), also over one
# or two other names of the list that the pair rule does not read ("A B, Rose Brown and C D")
_LIST_LINK = r"(?:" + _SP + r"?[,;]" + _SP + r"{1,2}(?:and" + _SP + r")?|" + _SP + r"and" + _SP + r")"
_LIST_ITEM = r"[A-ZÀ-Þ][\w'’.\-]{0,40}(?:" + _SP + r"[A-ZÀ-Þ][\w'’.\-]{0,40}){1,3}"
_LIST_LINK_RE = re.compile(_LIST_LINK + r"(?:" + _LIST_ITEM + _LIST_LINK + r"){0,2}")


@lru_cache(maxsize=8192)
def _short_pair_word(word: str) -> bool:
    """In short texts, a companion word in a multi-word person name may be an archaic 1934 dictionary word
    (not in modern English ``b.vocab``, not a place, not a company/role/legal word) when paired next to a
    genuinely rare non-dictionary name word."""
    if name_like(word):
        return True
    if not _surname_slot(word) or _coined(word):
        return False
    low = fold_word(word).lower()
    return len(low) >= 3 and low not in _b().vocab


def _pair_candidates(text: str) -> Iterator[tuple[int, int, list]]:
    """The name pairs of :func:`_pairs` before the test of the second signal: (start, end, words)."""
    for m in _RUN_RE.finditer(text):
        words = list(_WORD_RE.finditer(text, m.start(), m.end()))
        if any(_public_body_word(w.group()) or fold_word(w.group()).lower() in ("tehsil", "tahsil", "taluka", "taluk", "mandal", "panchayat") for w in words):
            continue  # the name of a court, public body, or Indian administrative sub-district
        k = 0
        while k < len(words):
            j = k
            while j < len(words) and name_like(words[j].group()) and not _coined(words[j].group()):
                j += 1
                if _POSS_RE.match(text, words[j - 1].end()):
                    break  # "Larchmont Vale's Head": the possessive ends the name
            if j - k >= 2 and any(not _plain(w.group()) for w in words[k:j]):
                last = min(j, k + 5) - 1
                s, e = words[k].start(), words[last].end()
                first_low = fold_word(words[k].group()).lower()
                last_low = fold_word(words[last].group()).lower()
                that_ok = not _THAT_BEFORE_RE.search(text, max(0, s - 8), s) or all(
                    not _plain(w.group()) for w in words[k:last + 1]
                )
                if that_ok and not _THE_BEFORE_RE.search(text, max(0, s - 12), s) and _ORG_AFTER_RE.match(text, e) is None \
                        and not _BODY_BRACKET_RE.search(text, max(0, s - 24), s) \
                        and first_low not in _RANK_WORDS and last_low not in _PLACE_END \
                        and first_low not in _PLACE_FIRST and fold_word(text[s:e]).lower() not in _CITIES \
                        and not _NUM_BEFORE_RE.search(text, max(0, s - 10), s) \
                        and not _company_after(text, e):
                    yield s, e, words[k:last + 1]
            k = j + 1 if j == k else j


_ID_LABEL_WORDS = frozenset({
    "social", "security", "insurance", "national", "tax", "taxpayer", "identification", "identity", "health",
    "medical", "medicare", "personal", "public", "service", "citizen", "citizenship", "voter", "resident",
    "residence", "permit", "passport", "driver", "drivers", "driving", "licence", "license", "card", "number", "id",
    "credit", "debit", "bank", "account", "routing", "sort", "employer", "employee", "student", "member",
    "membership", "customer", "client", "patient", "policy", "unique", "reference", "registration", "government",
})
_ID_LABEL_AFTER_RE = re.compile(r"(?i)[ \u00a0\u202f]*(?:numbers?|nos?\b\.?|card|ids?\b|#|:|identifiers?|codes?)")


def id_label_words(text: str, s: int, e: int) -> bool:
    """``text[s:e]`` is made of the label words of an identifier and an identifier word follows it ("Social
    Insurance Number"): no name, no company (0.4.5 round 3, lane pii)."""
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text[s:e])
    if not words or not all(w.lower().replace("’", "'").split("'")[0] in _ID_LABEL_WORDS for w in words):
        return False
    return _ID_LABEL_AFTER_RE.match(text, e) is not None


def short_text_names(text: str, *, model: bool = False) -> list[tuple[int, int, str]]:
    """Return unique PERSON spans (start, end, rule). Without a model, uncued pairs need a second signal."""
    # Literal "\n" in JSON/chat exports has length 2, same as " \n", so normalizing preserves exact character offsets.
    if "\\n" in text:
        text = text.replace("\\n", " \n")
    seen: dict[tuple[int, int], str] = {}
    for s, e, rule in (*_spans(text, model=model), *_pairs(text, model=model)):
        if e > s and (s, e) not in seen:
            seen[(s, e)] = rule
    return [(s, e, r) for (s, e), r in sorted(seen.items())]
