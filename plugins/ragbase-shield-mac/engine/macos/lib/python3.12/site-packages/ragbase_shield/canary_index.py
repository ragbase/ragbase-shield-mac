"""The index of the last check across dossiers (v0.4.6, robust lane).

Every model-facing text goes through the last check (``Service._guard_full`` and its siblings): the rules masker of
EVERY registered dossier scans the text for that dossier's values. One process with N dossiers scans each text N
times, so the time per document grew with the number of dossiers (one-file dossiers of a batch: 20 ms per file
at the start, seconds per file after 2,000 dossiers).

:class:`CanaryIndex` answers, from one look at the text, which dossiers' scans CAN find something; only those are
scanned. It is exact, not a guess. A scan (``Masker._scan``) reports a known value only in one of these ways, and
the index keeps the keys of each one for every dossier with entities:

1. the whole folded token sequence of a variant of a value (the phrase matchers of the lexicon), in the token
   list of the text or of a glued-word window: a token trie of every variant. The variants of a company depend
   on the language the rules masker had when it built its lexicon, so the variants of both languages are kept;
2. a structured identifier of the text that ``Service._entity_for`` ties to an entity: the keys of ``_index``;
3. a handle or the path segment of a public URL that holds a name token (``Masker._handles``): every token;
4. a group of 2 to 4 capitals that are the initials of a known person (``en_people.initials_mentions``);
5. the lenient body of a structured value (single separators, OCR look-alikes): a substring search on a
   canonical form of the text (separators removed, look-alikes made equal).

A text where the masker may join a word broken over two lines (``masker.may_dehyphenate``) is checked the old
way, every dossier. In a text that belongs to a dossier (``primary``), a match of ANOTHER dossier that is one
token, a first name or one word that is not a whole value of that dossier, not after "@" and not a capitalised
distinctive name word, is dropped by ``Service._foreign_hit``: such a match alone makes no candidate.

A skipped scan still changes the rules masker of its dossier as the scan would: its language (``_lang``), and its
lexicon after a change of the dossier, which that language shapes. :class:`RulesState` does exactly that, in
the order of the scans, so a later real scan of that dossier gives what it would have given. Every dossier value
stays in memory only (like the lexicons of the maskers); nothing is written.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter
from typing import Any, Iterable, Optional

from .engine import directory as dr
from .engine import en_people as enp
from .engine import masker as mk
from .engine import names as nm
from .engine.normalize import fold_word, phrase_tokens
from .engine.types import MemoryStore, spreads

log = logging.getLogger(__name__)

#: The index is used once this many dossiers are registered (``RAGBASE_SHIELD_CANARY_INDEX``: "auto" (default),
#: "on" (always), "off" (never)). Under it the last check scans every dossier, as before.
MIN_DOSSIERS = 64

_Q = 4  # length of the substring keys of the lenient bodies
_RUN_RE = re.compile(r"\w+")
#: str.isspace() characters (the "\s" of the lenient body pattern) and its other separators ". - / nbsp".
_SEPARATORS = ("\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0         "
               "       　" + ".-/")
_CLS = {"S": 0, "P": 1, "O": 2}  # strong match; one-token person or company variant (may be a dropped foreign hit)


def _service_helpers():
    from . import service as sv  # the service imports this module: read its helpers at call time

    return sv._safe_norm, sv._variant_keys, sv._strong_name_word


def mode() -> str:
    """``RAGBASE_SHIELD_CANARY_INDEX``: "on", "off" or "auto" (the default)."""
    value = os.environ.get("RAGBASE_SHIELD_CANARY_INDEX", "").strip().lower()
    return value if value in ("on", "off") else "auto"


class _Entry:
    __slots__ = ("code", "num", "uuid", "rev", "drev", "ents", "base", "dir_items", "dir_cache", "has_ents",
                 "forced")

    def __init__(self, code: str, num: int, uuid: str):
        self.code, self.num, self.uuid = code, num, uuid
        self.rev: Any = None
        self.drev: Any = None
        self.ents: dict[str, tuple] = {}        # entity code -> (fingerprint, frozenset of items)
        self.base: Counter = Counter()          # items of the entities (with counts)
        self.dir_items: set = set()             # items of the directory people, kept until the next revision
        self.dir_cache: dict[tuple, frozenset] = {}
        self.has_ents = False
        self.forced = False                     # keys could not be read: always a candidate


class CanaryIndex:
    """Keys of the values of every dossier, for :meth:`candidates`. Thread-safe."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: dict[str, _Entry] = {}
        self.ent_codes: list[str] = []          # dossiers with entities, in the order they got their first one
        self.gen = 0                            # changes of any revision seen (the last check's epoch)
        self._km: Optional[mk.Masker] = None
        self._trie: dict = {}
        self._exact: dict[tuple, Counter] = {}
        self._handles: dict[str, Counter] = {}
        self._hlen: Counter = Counter()
        # lenient bodies: characters -> owners (the truth); canonical string -> characters; its key q-gram;
        # q-gram -> {canonical string: offset}; the bodies shorter than a q-gram
        self._bown: dict[tuple, Counter] = {}
        self._canon_of: dict[tuple, str] = {}
        self._bodies: dict[str, set] = {}
        self._bkey: dict[str, Optional[tuple]] = {}
        self._qidx: dict[str, dict[str, int]] = {}
        self._qcount: Counter = Counter()
        self._short: set[str] = set()
        self._forced: set[str] = set()
        self._rep: dict[str, str] = {}
        self._members: dict[str, set] = {}
        self._learned: set[str] = set()
        self._table: dict[int, Optional[str]] = {ord(c): None for c in _SEPARATORS}
        for c in "abcdefghijklmnopqrstuvwxyz0123456789@":
            self._learn(c)

    # ------------------------------------------------------------------ canonical characters (lenient bodies)
    def _find(self, c: str) -> str:
        return self._rep.get(c, c)

    def _learn(self, c: str) -> bool:
        """Join ``c`` with the characters its pattern class matches. True when two known classes merged (every
        canonical body string must then be made again)."""
        merged = False
        self._learned.add(c)
        for o in set(mk.lenient_class(c)) | {c}:
            ra, rb = self._find(c), self._find(o)
            if ra == rb:
                continue
            ma, mb = self._members.get(ra, {ra}), self._members.get(rb, {rb})
            if len(ma) > 1 and len(mb) > 1:
                merged = True
            if len(mb) > len(ma):
                ra, rb, ma, mb = rb, ra, mb, ma
            for x in mb:
                self._rep[x] = ra
                if x != ra:
                    self._table[ord(x)] = ra
            self._rep[ra] = ra
            self._members[ra] = ma | mb
            self._members.pop(rb, None)
        return merged

    def _canon(self, chars: Iterable[str]) -> str:
        return "".join(self._find(c) for c in chars)

    # ------------------------------------------------------------------ keys of one dossier
    def _key_masker(self) -> mk.Masker:
        if self._km is None:
            self._km = mk.Masker(MemoryStore(locale="fr"), locale="fr", use_ner=False)
        return self._km

    def _phrases(self, refs: Iterable[Any]) -> set:
        out = set()
        for ref in refs:
            toks = tuple(fold_word(t, confusables=True) for t in ref.variant.tokens)
            if not toks:
                continue
            weak = len(toks) == 1 and ref.kind in ("PERSON", "ORG") and ref.variant.need != "dotted"
            out.add(("p", toks, ("P" if ref.kind == "PERSON" else "O") if weak else "S"))
        return out

    def _entity_items(self, e: Any) -> frozenset:
        safe_norm, variant_keys, _strong = _service_helpers()
        items: set = set()
        for key in {e.norm, safe_norm(e.kind, e.value)}:
            if key:
                items.add(("x", ("k", e.kind, key)))
        if e.kind == "PERSON":
            sk = nm.surname_key(e.value)
            if sk:
                items.add(("x", ("s", sk)))
            for tok in nm.first_key(e.value).split():
                items.add(("x", ("f", tok)))
            if e.source != "ner":
                ps = enp.people([(e.value, e, True)])
                if ps and ps[0].surname and ps[0].firsts:
                    for g in nm._initials_groups(ps[0].value):
                        if 2 <= len(g) <= 4:
                            items.add(("x", ("i", "".join(g).upper())))
        if e.kind in ("PERSON", "ORG"):
            for toks in variant_keys(e.kind, e.value):
                items.add(("x", ("v", e.kind, toks)))
        if spreads(e.kind, e.value):
            km = self._key_masker()
            refs: list = []
            for lang in ("en", "fr"):
                km._lang = lang
                refs.extend(km._refs_for(e.kind, e.value, entity=e))
            items |= self._phrases(refs)
            if e.kind in mk._NAME_KINDS:
                for tok in mk._handle_tokens(e):
                    items.add(("h", tok))
            else:
                chars = tuple(mk.lenient_chars(e.kind, e.value))
                if chars:
                    items.add(("b", chars))
        return frozenset(items)

    def _dir_items(self, entry: _Entry, ents: list, directory: Optional[dr.Directory], drev: Any) -> set:
        """Variants and handles that the dossier directory gives its people (``Masker._dir_refs``)."""
        out: set = set()
        if directory is None:
            return out
        km = self._key_masker()
        for e in ents:
            if e.kind != "PERSON" or not spreads(e.kind, e.value):
                continue
            ck = (e.code, e.value, e.norm, e.source, drev)
            got = entry.dir_cache.get(ck)
            if got is None:
                items: set = set()
                person = mk._dir_person_for(directory, e)
                if person is not None:
                    items |= self._phrases(km._dir_refs(e, person))
                    for h in person.handles:
                        key = re.sub(r"[^a-z0-9]", "", h)
                        if len(key) >= 5 and not mk._dictionary_word(key):
                            items.add(("h", key))
                got = entry.dir_cache[ck] = frozenset(items)
            out |= got
        return out

    # ------------------------------------------------------------------ global structures
    def _apply(self, code: str, item: tuple, n: int) -> None:
        kind = item[0]
        if kind == "p":
            self._trie_add(item[1], code, item[2], n)
        elif kind == "x":
            c = self._exact.setdefault(item[1], Counter())
            c[code] += n
            if c[code] <= 0:
                del c[code]
                if not c:
                    del self._exact[item[1]]
        elif kind == "h":
            c = self._handles.get(item[1])
            if c is None:
                c = self._handles[item[1]] = Counter()
                self._hlen[len(item[1])] += 1
            c[code] += n
            if c[code] <= 0:
                del c[code]
                if not c:
                    del self._handles[item[1]]
                    self._hlen[len(item[1])] -= 1
                    if self._hlen[len(item[1])] <= 0:
                        del self._hlen[len(item[1])]
        elif kind == "b":
            self._body_add(item[1], code, n)

    def _trie_add(self, toks: tuple, code: str, cls: str, n: int) -> None:
        node = self._trie
        path = []
        for t in toks:
            path.append((node, t))
            node = node.setdefault(t, {})
        term = node.setdefault(None, {})
        counts = term.setdefault(code, [0, 0, 0])
        counts[_CLS[cls]] += n
        if counts[_CLS[cls]] < 0:
            counts[_CLS[cls]] = 0
        if not any(counts):
            del term[code]
        if not term:
            del node[None]
            for parent, t in reversed(path):  # prune the branch that holds nothing now
                child = parent[t]
                if child:
                    break
                del parent[t]

    def _body_add(self, chars: tuple, code: str, n: int) -> None:
        own = self._bown.get(chars)
        if own is None:
            if n <= 0:
                return
            merged = False
            for c in chars:
                if c not in self._learned:
                    merged = self._learn(c) or merged
            if merged:  # two known classes of look-alike characters joined: every canonical string again
                self._rebuild_bodies()
            own = self._bown[chars] = Counter()
            self._index_body(chars)
        own[code] += n
        if own[code] <= 0:
            del own[code]
        if not own:
            del self._bown[chars]
            self._unindex_body(chars)

    def _index_body(self, chars: tuple) -> None:
        body = self._canon(chars)
        self._canon_of[chars] = body
        group = self._bodies.get(body)
        if group is None:
            group = self._bodies[body] = set()
            grams = {body[i:i + _Q] for i in range(len(body) - _Q + 1)}
            self._qcount.update(grams)
            if len(body) < _Q:
                self._short.add(body)
                self._bkey[body] = None
            else:
                best = min(range(len(body) - _Q + 1), key=lambda i: (self._qcount[body[i:i + _Q]], -i))
                g = body[best:best + _Q]
                self._qidx.setdefault(g, {})[body] = best
                self._bkey[body] = (g, best)
        group.add(chars)

    def _unindex_body(self, chars: tuple) -> None:
        body = self._canon_of.pop(chars, None)
        if body is None:
            return
        group = self._bodies.get(body)
        if group is None:
            return
        group.discard(chars)
        if group:
            return
        del self._bodies[body]
        self._qcount.subtract({body[i:i + _Q] for i in range(len(body) - _Q + 1)})
        key = self._bkey.pop(body, None)
        if key is None:
            self._short.discard(body)
        else:
            hit = self._qidx.get(key[0])
            if hit is not None:
                hit.pop(body, None)
                if not hit:
                    del self._qidx[key[0]]

    def _rebuild_bodies(self) -> None:
        self._canon_of, self._bodies, self._bkey, self._qidx = {}, {}, {}, {}
        self._qcount, self._short = Counter(), set()
        for chars in self._bown:
            self._index_body(chars)

    # ------------------------------------------------------------------ dossiers
    def refresh(self, d: Any) -> bool:
        """Bring the keys of dossier ``d`` up to date. True when its revision changed (or it is new)."""
        with self.lock:
            entry = self.entries.get(d.code)
            if entry is not None and entry.uuid != d.uuid:
                self.forget(d.code)
                entry = None
            fresh = entry is None
            if entry is None:
                entry = self.entries[d.code] = _Entry(d.code, d.num, d.uuid)
            try:
                rev = d.revision[1]
                drev = d.directory_revision()
                if not fresh and entry.rev == rev and entry.drev == drev and not entry.forced:
                    return False
                ents = d.all()
                self._update(entry, ents, rev, drev, d)
                entry.forced = False
                self._forced.discard(d.code)
            except Exception as exc:  # noqa: BLE001 - this dossier is then scanned every time (exact)
                log.warning("RAGbase Shield: %s: last-check index not built (%s); scanned every time", d.code,
                            type(exc).__name__)
                entry.forced = True
                self._forced.add(d.code)
                entry.rev = None
                if not entry.has_ents:
                    entry.has_ents = True
                    self.ent_codes.append(d.code)
                self.gen += 1
                return True
            changed = fresh or entry.rev != rev
            if changed:
                self.gen += 1
            entry.rev, entry.drev = rev, drev
            return changed

    def _update(self, entry: _Entry, ents: list, rev: Any, drev: Any, d: Any) -> None:
        code = entry.code
        seen = set()
        for e in ents:
            seen.add(e.code)
            fp = (e.kind, e.value, e.norm, e.source)
            old = entry.ents.get(e.code)
            if old is not None and old[0] == fp:
                continue
            new = self._entity_items(e)
            if old is not None:
                for item in old[1] - new:
                    self._apply(code, item, -1)
                    entry.base[item] -= 1
                for item in new - old[1]:
                    self._apply(code, item, 1)
                    entry.base[item] += 1
            else:
                for item in new:
                    self._apply(code, item, 1)
                    entry.base[item] += 1
            entry.ents[e.code] = (fp, new)
        for gone in [c for c in entry.ents if c not in seen]:
            for item in entry.ents.pop(gone)[1]:
                self._apply(code, item, -1)
                entry.base[item] -= 1
        data = d.directory() if callable(getattr(d, "directory", None)) else None
        directory = dr.Directory.from_dict(data) if isinstance(data, dict) and data else None
        dir_now = self._dir_items(entry, ents, directory, drev)
        # a rules masker keeps the lexicon it built after the last revision change, with the directory of that time
        # (its key is the revision): the items of every directory seen since then stay
        target = dir_now if entry.rev != rev else (entry.dir_items | dir_now)
        for item in entry.dir_items - target:
            self._apply(code, item, -1)
        for item in target - entry.dir_items:
            self._apply(code, item, 1)
        entry.dir_items = set(target)
        if entry.rev != rev:
            entry.dir_cache = {k: v for k, v in entry.dir_cache.items() if k[-1] == drev}
        if ents and not entry.has_ents:
            entry.has_ents = True
            self.ent_codes.append(code)

    def forget(self, code: str) -> None:
        """A dossier left the registry."""
        with self.lock:
            entry = self.entries.pop(code, None)
            self._forced.discard(code)
            if entry is None:
                return
            for item, n in entry.base.items():
                if n:
                    self._apply(code, item, -n)
            for item in entry.dir_items:
                self._apply(code, item, -1)
            self.gen += 1  # ``ent_codes`` stays append-only (the states read it with a cursor)

    def has_entities(self, code: str) -> bool:
        entry = self.entries.get(code)
        return entry is not None and entry.has_ents

    # ------------------------------------------------------------------ the question
    def candidates(self, text: str, prep: Any, refine: bool) -> set[str]:
        """Codes of the dossiers whose last-check scan of ``text`` can keep a hit (see the module text). ``prep`` is
        ``prepare_scan(text)``. ``refine``: the text belongs to a dossier, whose own code the caller adds."""
        safe_norm, _variant_keys, strong_word = _service_helpers()
        out: set[str] = set()
        with self.lock:
            out.update(self._forced)
            exact = self._exact
            # 1. token sequences of the variants (the text tokens and the glued-word windows)
            trie = self._trie
            folded = prep.folded
            surface_cache: dict = {}
            views = [prep.ftoks] + list(prep.split or ())
            for view in views:
                n = len(view)
                for i in range(n):
                    node = trie.get(view[i][0])
                    j = i
                    while node is not None:
                        term = node.get(None)
                        if term:
                            if j == i and refine:
                                self._one_token(text, folded, view[i], term, out, exact, safe_norm, strong_word,
                                                surface_cache)
                            else:
                                out.update(term)
                        j += 1
                        if j >= n:
                            break
                        node = node.get(view[j][0])
            # 2. structured identifiers tied to an entity
            for sp in prep.structured:
                kind, val = sp.kind, sp.value
                keys = [("k", kind, safe_norm(kind, val))]
                if kind == "PERSON":
                    sk = nm.surname_key(val)
                    if sk:
                        keys += [("s", sk), ("f", sk)]
                if kind in ("PERSON", "ORG"):
                    keys.append(("v", kind, phrase_tokens(val, confusables=True)))
                for k in keys:
                    got = exact.get(k)
                    if got:
                        out.update(got)
            # 3. initials
            for m in _RUN_RE.finditer(text):
                g = m.group()
                if 2 <= len(g) <= 4:
                    got = exact.get(("i", g))
                    if got:
                        out.update(got)
            # 4. handles and URL segments
            if self._handles and ("@" in text or "://" in text or "www." in text):
                lens = [n for n in self._hlen if n > 0]
                for _s, _e, body in mk.handle_parts(text):
                    for ln in lens:
                        for i in range(len(body) - ln + 1):
                            got = self._handles.get(body[i:i + ln])
                            if got:
                                out.update(got)
            # 5. lenient bodies
            if self._bown:
                ct = text.translate(self._table)
                qidx = self._qidx
                for i in range(len(ct) - _Q + 1):
                    hit = qidx.get(ct[i:i + _Q])
                    if hit:
                        for body, off in hit.items():
                            st = i - off
                            if st >= 0 and ct.startswith(body, st):
                                for chars in self._bodies[body]:
                                    out.update(self._bown[chars])
                for body in self._short:
                    if body in ct:
                        for chars in self._bodies[body]:
                            out.update(self._bown[chars])
        return out

    @staticmethod
    def _one_token(text: str, folded: Any, tok: tuple, term: dict, out: set, exact: dict, safe_norm, strong_word,
                   cache: dict) -> None:
        """A match of one token: every owner with a strong variant; an owner whose one-token person or company
        variant only matched counts when ``Service._foreign_hit`` would keep the hit."""
        weak = []
        for code, counts in term.items():
            if counts[0]:
                out.add(code)
            elif code not in out:
                weak.append((code, counts))
        if not weak:
            return
        key = (tok[1], tok[2])
        got = cache.get(key)
        if got is None:
            s, e = folded.span(tok[1], tok[2])
            word = text[s:e].strip()
            keep_all = not word or any(c.isspace() for c in word) or (s > 0 and text[s - 1] == "@") \
                or (word[0].isupper() and strong_word(fold_word(word)))
            got = cache[key] = (keep_all, word)
        keep_all, word = got
        for code, counts in weak:
            if keep_all:
                out.add(code)
                continue
            for kind, k in (("PERSON", 1), ("ORG", 2)):
                if counts[k] and code in exact.get(("k", kind, safe_norm(kind, word)), ()):
                    out.add(code)  # the whole value of that dossier: the hit stays
                    break


class RulesState:
    """What the last-check scans of ONE rules-masker cache would have done to the maskers they did not run.

    The cache is the service's (``Service._rule_maskers``) or a background reading's own. ``members`` are the
    dossiers with entities that a pass of this cache reached; each pass (``finish``) then sets, for the dossiers
    reached but not scanned: the lexicon rebuilt after a change (``Masker._lexicon``, which reads the masker's
    language of the time), then the language of the text at that dossier (``Masker._language_of``). The
    languages are kept per masker setting; when every member already holds the language of the text, nothing is
    done."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.seq = 0
        self.members: dict[str, Any] = {}
        self.num: dict[str, int] = {}
        self.cfg: dict[str, tuple] = {}
        self.by_cfg: dict[tuple, set] = {}
        self.common: dict[tuple, Any] = {}
        self.odd: dict[tuple, set] = {}
        self.dirty: set[str] = set()
        self.pending: dict[str, int] = {}
        self.ent_seen = 0
        self.waiting: set[str] = set()
        self._index: Optional[CanaryIndex] = None  # the index whose ``ent_codes`` ``ent_seen`` counts

    def begin(self) -> int:
        with self.lock:
            self.seq += 1
            return self.seq

    def note_change(self, code: str) -> None:
        with self.lock:
            if code not in self.pending:
                self.pending[code] = self.seq

    def used(self, code: str) -> None:
        self.dirty.add(code)

    def forget(self, code: str) -> None:
        with self.lock:
            self.pending.pop(code, None)
        self.waiting.discard(code)
        self.dirty.discard(code)
        m = self.members.pop(code, None)
        self.num.pop(code, None)
        cfg = self.cfg.pop(code, None)
        if m is not None and cfg is not None:
            self.by_cfg.get(cfg, set()).discard(code)
            self.odd.get(cfg, set()).discard(code)

    @staticmethod
    def _cfg(m: Any) -> tuple:
        return (getattr(m, "language", "auto"), getattr(m, "locale", "fr") == "en")

    def _join(self, code: str, m: Any, num: int) -> None:
        self.num[code] = num
        cfg = self._cfg(m)
        old = self.cfg.get(code)
        if old is not None and old != cfg:
            self.by_cfg.get(old, set()).discard(code)
            self.odd.get(old, set()).discard(code)
        self.members[code] = m
        self.cfg[code] = cfg
        self.by_cfg.setdefault(cfg, set()).add(code)
        self._place(code, m, cfg)

    def _place(self, code: str, m: Any, cfg: tuple) -> None:
        common = self.common.get(cfg, _UNSET)
        if common is _UNSET:
            self.common[cfg] = m._lang
            self.odd.setdefault(cfg, set()).discard(code)
        elif m._lang == common:
            self.odd.setdefault(cfg, set()).discard(code)
        else:
            self.odd.setdefault(cfg, set()).add(code)

    def finish(self, index: CanaryIndex, cache: dict, seq: int, yielded: set, segments: list, stop: Optional[int],
               by_code: Any, rules) -> None:
        """End of pass ``seq``. ``yielded``: codes the pass gave to the real scan; ``segments``: [(after this dossier
        number, text)], the text versions of the pass (the first one after -1); ``stop``: the number of the last
        dossier the pass reached (None: every one); ``by_code``: ``code -> Dossier`` of the registered dossiers;
        ``rules(d)``: the rules masker of ``d`` in this cache (made when missing, as the scan would make it)."""
        def reached(num: int) -> bool:
            return stop is None or num <= stop

        langs: dict = {}

        def seg_of(num: int) -> int:
            k = 0
            for idx in range(len(segments)):
                if segments[idx][0] < num:
                    k = idx
            return k

        def lang_at(m: Any, k: int) -> Any:
            key = (self._cfg(m), k)
            got = langs.get(key, _UNSET)
            if got is _UNSET:
                got = langs[key] = m._language_of(segments[k][1])
            return got

        with self.lock:
            pending = [c for c, t in self.pending.items() if t < seq]
        if self._index is not index:  # a new index (made again, or by another thread): read its whole list
            self._index = index
            self.ent_seen = 0
        # 1. dossiers that got entities: the first pass that reaches them (a new masker, or one a label made)
        new_codes = index.ent_codes[self.ent_seen:]
        self.ent_seen += len(new_codes)
        self.waiting.update(c for c in new_codes if c not in self.members)
        if self.waiting:
            for code in sorted(self.waiting, key=_num_of):
                d = by_code.get(code)
                if d is None:
                    self.waiting.discard(code)
                    continue
                if not reached(d.num):
                    continue
                if code in yielded:
                    got = cache.get(code)
                    self.waiting.discard(code)
                    if got is not None:
                        self._join(code, got[1], d.num)
                    with self.lock:
                        self.pending.pop(code, None)
                    continue
                ents = list(d.all())
                if not ents:  # no entity yet (a forced entry): the last check does not reach it
                    continue
                self.waiting.discard(code)
                m = rules(d)
                m._lexicon(ents)
                m._chat_hint = None
                m._lang = lang_at(m, seg_of(d.num))
                m._eml_cache = None
                self._join(code, m, d.num)
                with self.lock:
                    self.pending.pop(code, None)
        # 2. changed dossiers: the lexicon their scan would have rebuilt (it reads the masker's language of the time)
        done = []
        for code in pending:
            m = self.members.get(code)
            if m is None:
                if code not in self.waiting:
                    done.append(code)
                continue
            num = self.num.get(code, 0)
            if not reached(num):
                continue
            done.append(code)
            if code in yielded:
                continue
            d = by_code.get(code)
            if d is None:
                continue
            ents = list(d.all())
            if ents:
                m._lexicon(ents)
        if done:
            with self.lock:
                for code in done:
                    if self.pending.get(code, seq) < seq:
                        del self.pending[code]
        # 3. maskers that ran for real (this pass, or a label since the last one): their language as it is now
        for code in self.dirty | yielded:
            m = self.members.get(code)
            if m is None:
                continue
            got = cache.get(code)
            if got is None or got[1] is not m:  # a new masker in the cache: it starts as a new member
                self.forget(code)
                if index.has_entities(code):
                    self.waiting.add(code)
                continue
            self._place(code, m, self.cfg[code])
        self.dirty = set()
        # 4. the language of the text, for the members the pass reached and did not scan
        for cfg, codes in self.by_cfg.items():
            if not codes:
                continue
            sample = self.members[next(iter(codes))]
            seg_langs = {lang_at(sample, k) for k in range(len(segments))}
            odd = self.odd.setdefault(cfg, set())
            if len(seg_langs) == 1:
                lang = next(iter(seg_langs))
                if self.common.get(cfg, _UNSET) == lang:
                    for code in list(odd):
                        if not reached(self.num.get(code, 0)):
                            continue
                        if code not in yielded:
                            self.members[code]._lang = lang
                        odd.discard(code)
                    continue
                if stop is None:
                    for code in codes:
                        if code not in yielded:
                            self.members[code]._lang = lang
                    self.common[cfg] = lang
                    odd.clear()
                    continue
            # several languages in one pass, or a pass that stopped early with another language: one by one
            for code in codes:
                num = self.num.get(code, 0)
                if reached(num) and code not in yielded:
                    m = self.members[code]
                    m._lang = lang_at(m, seg_of(num))
            count = Counter(self.members[c]._lang for c in codes)
            lang = count.most_common(1)[0][0]
            self.common[cfg] = lang
            self.odd[cfg] = {c for c in codes if self.members[c]._lang != lang}


def _num_of(code: str) -> int:
    try:
        return int(code.split("_")[1])
    except (IndexError, ValueError):
        return 0


_UNSET = object()
