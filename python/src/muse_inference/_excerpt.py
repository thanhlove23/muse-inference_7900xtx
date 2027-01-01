"""Bounded, extractive prompt augmentation for long, plain-text Glimmer turns."""

import ctypes
import logging
import os
import re
from array import array
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

from . import _excerpt_compare as comparison
from ._excerpt_files import (
    FILE_HEADER,
    USER_HEADER,
    FileRead,
    apply_batch,
    select_sources,
    unsafe,
    without_filenames,
)
from ._excerpt_index import IndexCache, Offsets
from ._excerpt_records import format_for, parse

_LOG = logging.getLogger(__name__)
_MIN_PREFIX = 8192
_THRESHOLD = 32768
_LIMIT = 262144
_MAX_TAIL = 256
_WORD = re.compile(r"[\w]+(?:[=:.@-][\w]+)*")
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*(?:[=:.@-]\w+)*", re.ASCII)
# Used only to keep a prior instruction out of the evidence pool. The
# current search query may also be a noun phrase with no special syntax.
_PAST_REQUEST = re.compile(
    r"[?？](?=\s|$)|(?:^|\n)(?:please[ \t]+)?(?:find|show|tell|give|compare|list|return)\b|"
    r"(?:(?:알려|찾아|보여|뽑아|답해|말해|설명해|정리해|비교해|확인해|출력해)[ \t]*(?:줘요?|주세요|주십시오)|"
    r"(?:답|대답|출력|비교|정리|설명|확인)(?:하세요|하시오))[.!。！]?$",
    re.I,
)
_HEADER = "[원문 발췌]"
_FOOTER = "발췌 끝"
# The vendor builds image bindings and exact replay segments before checking
# context length. Only the plain-text case is eligible for an added quotation.
active_request = ContextVar("muse_excerpt_request", default=None)


@dataclass(frozen=True)
class Source:
    text: str
    question: str
    after_tools: bool = False
    earlier: tuple[str, ...] = ()
    files: tuple[FileRead, ...] = ()
    session: str | None = None
    targets: tuple[comparison.Target, ...] = ()


def _long(text):
    return len(text) >= _MIN_PREFIX // 4 and len(text.encode("utf-8")) >= _MIN_PREFIX


def _text_only(content):
    return isinstance(content, str) or (
        isinstance(content, list) and bool(content) and all(
            isinstance(part, dict) and part.keys() == {"type", "text"}
            and part["type"] == "text" and isinstance(part["text"], str)
            for part in content
        )
    )


def _history(messages):
    """Only accept complete, unambiguous call batches. Keep the two sources separate."""
    batch, results = (), {}
    pending = {}
    seen = set()
    files = {}
    turns = []
    for message in messages:
        calls = getattr(message, "tool_calls", None)
        result_id = getattr(message, "tool_call_id", None)
        content = message.content
        if not _text_only(content) and not (calls and content in (None, [])):
            return None
        if isinstance(content, list):
            content = "".join(part["text"] for part in content)
        if message.role == "tool":
            if calls or result_id not in pending:
                return None
            function = pending.pop(result_id)
            if getattr(message, "name", None) not in (None, function.name):
                return None
            results[result_id] = content
            if not pending:
                apply_batch(files, ((c.function, results[c.id]) for c in batch))
        elif result_id is not None or pending:
            return None
        elif calls:
            if message.role != "assistant":
                return None
            batch, results = calls, {}
            for call in calls:
                if not call.id or call.id in seen:
                    return None
                pending[call.id] = call.function
                seen.add(call.id)
        elif message.role == "user":
            turns.append(content)
    return None if pending else (turns, files, bool(seen))


def _inline_source(last, after_tools):
    """Split the same user-provided document and question on initial use and replay."""
    if _long(last) or format_for(last):
        # Prefer a blank-line separator. Also accept a final question on its own line.
        for sep in ("\r\n\r\n", "\n\n", "\n"):
            text, found, question = last.rpartition(sep)
            if not found or not 0 < len(question.strip()) <= 2048:
                continue
            if sep == "\n" and _WORD.fullmatch(question.strip()) and "=" in question:
                before, gap, sentence = text.rpartition("\n")
                if gap and sentence.strip() and "=" not in sentence and len(sentence) < 512:
                    text, question = before, sentence + sep + question
            if _long(text) or format_for(text):
                return Source(text.rstrip(), question.strip(), after_tools)
    return None


def _complete_records(text, engine, session):
    """Protect the last row even if a data field looks like a question."""
    kind = format_for(text)
    if not kind:
        return False
    lookup = getattr(engine, "_records", None)
    records = lookup(text, session) if lookup else parse(text, kind)
    return bool(records.starts)


def _prior_document(text, engine, session):
    # A previous pasted question can share instructions such as "digits only"
    # with an unrelated new query. Keep it in messages, out of the search index.
    if not _PAST_REQUEST.search(text, max(0, len(text) - 2050)):
        return text
    prior = _inline_source(text, False)
    if prior is None or not _PAST_REQUEST.search(prior.question):
        return text
    # A request can be a data field, even across line breaks.
    if _complete_records(text, engine, session):
        return text
    return prior.text


def source_for(messages, *, engine=None, session=None):
    """Select only documents present in the current request."""
    if not messages or messages[-1].role != "user":
        return None
    history = _history(messages)
    if not history:
        return None
    turns, files, after_tools = history
    last = turns[-1].strip()
    if not last or unsafe(last) or _complete_records(last, engine, session):
        return None
    inline = _inline_source(last, after_tools)
    if inline:
        # The temporary suffix starts inside this user turn. A file quote
        # would need its own tool frame before the entire pasted document.
        # Do not substitute the paste for a read or keep half a comparison.
        allow_user, _ = select_sources(files, inline.question)
        if not allow_user:
            return None
        if comparison.requested(inline.question):
            if comparison.plan(inline.question, [inline.text], files) is not None:
                return None
        return inline
    if len(last) <= 2048:
        compare = comparison.requested(last)
        allow_user, reads = select_sources(files, last)
        documents = []
        originals = []
        for content in reversed(turns[:-1] if allow_user or compare else []):
            primary = _long(content) or format_for(content)
            if not primary and "\n" not in content.strip():
                # A one-line pasted record can conflict with a later file.
                if not (files or compare) or not any(ch.isdigit() for ch in content) or content.rstrip().endswith("?"):
                    continue
            if unsafe(content):
                if after_tools:
                    continue
                return None
            document = content.strip()
            if not document:
                continue
            originals.append(document)
            documents.append(_prior_document(document, engine, session) if primary else document)
            if primary and not after_tools and not compare:
                break
        if compare:
            targets = comparison.plan(last, documents, files)
            if targets is not None:
                # Targets are numbered oldest-first, history newest-first.
                targets = tuple(replace(t, origin=originals[-t.ordinal]) if t.ordinal else t
                                for t in targets)
                return Source("", last, after_tools, targets=targets) if targets else None
            if not allow_user:
                documents.clear()
        if documents:
            return Source(documents[0], last, after_tools, tuple(documents[1:]), reads)
        if reads:
            return Source("", last, True, files=reads)
    return None


_SUFFIX = r"(?:입니다|에서|에게|으로|은|는|이|가|을|를|의|에|와|과)"
_PARTICLE = re.compile(r"(?<=[가-힣A-Za-z0-9_])" + _SUFFIX + "$")
_GENERIC = frozenset("a an the this that what which when who is in at from with for of to and please find only "
                     "show give tell me file read how where does did was are it id compare between both each versus difference".split())
_REVISION = re.compile(r"(?:^|\s)(?:정정|수정본|correction|corrected|revised)\b", re.I)
_ORDER_FIELD = r"(?:주문[ _-]*(?:번호|아이디|id)|order[ _-]*(?:number|id|no\.?)|id)"
_ORDER_LABEL = (r"(?<![A-Za-z0-9_])(?:" + _ORDER_FIELD +
                r"|order(?=\s*#))(?:은|는|이|가)?(?:\s*[:=#])?\s*")
_NUMBER = r"[0-9]+(?![A-Za-z0-9_년월일원-]|\.[0-9]|\s*자리)"
_LEADING_ORDER = re.compile(r"^\s*(?:에서\s+)?([0-9]{4,})(?:의)?\s+(?:주문|배송|발송|반품)")
_ORDER_KEYS = re.compile(
    r"(?!id=)" + _ORDER_LABEL + r"(" + _NUMBER +
    r"(?:\s*(?:와|과|및|,|/|and|vs\.?)\s*" + _NUMBER + r")*)", re.I,
)
_ROW_KEY = re.compile(_ORDER_LABEL + r"(" + _NUMBER + r")", re.I)
_RELATION = r"(?:담당\s*팀|담당자?|책임자|팀장|항만|목적지|owner|assignee|manager|team|port|destination)"
_LINK_FIELD = re.compile(
    r"(?<!\w)" + _RELATION + r"(?:은|는)?[\s:=]+([가-힣]{2,12}|[A-Za-z0-9_][A-Za-z0-9_.-]*)", re.I,
)
_RELATED_FIELD = re.compile(
    r"승인|상태|도시|위치|지역|주소|소속|연락처|이메일|전화|"
    r"\b(?:approval|authorization|status|city|location|address|contact|email|phone|where)\b", re.I,
)
_ENTITY_LABEL = re.compile(r"(?:^|\b(?:for|of)\s+)(?:team|팀|항만|port|destination)\s+", re.I)


def _terms(text):
    terms = set()
    for word in _WORD.findall(text):
        term = _PARTICLE.sub("", word).casefold()
        if len(term) > 1 and term not in _GENERIC:
            terms.add(term)
    return terms


def _identifiers(question):
    # Keep leading zeroes. Only a labelled key introduces a numeric list,
    # so dates, quantities and answer-length instructions are not lookups.
    keys = []

    def collect(match):
        keys.extend(re.findall(r"[0-9]+", match[1]))
        return " "

    question = _ORDER_KEYS.sub(collect, question)
    if leading := _LEADING_ORDER.match(question):
        keys.insert(0, leading[1])
    # ASCII boundaries separate a name from an attached Korean particle.
    terms = dict.fromkeys(word for word in _IDENTIFIER.findall(question)
                          if 3 <= len(word) <= 128 and not (word.isalpha() and word.islower())
                          and word.casefold() not in _GENERIC)
    if keys:
        return tuple(dict.fromkeys([*keys, *terms]))
    return tuple(terms) if len(terms) <= 8 else ()


def _has_key(document, line, records, word):
    if records and records.kind != "text":
        values = [str(v) for k, v in records.fields(document, line)
                  if re.fullmatch(_ORDER_FIELD, k.strip(), re.I)]
    else:
        values = _ROW_KEY.findall(line)
        if not values:
            # Unlabelled text tables may use the first column as their key.
            return _heading(line) == word
    return values == [word]


def _matching_lines(document, word, records=None):
    # A literal prefix keeps scans fast even when the document is long.
    key = None
    if records and records.kind != "text" and "=" in word:
        key, word = word.split("=", 1)
    literal = re.escape(word)
    if re.fullmatch(r"[가-힣]+", word):
        literal = r"(?<![가-힣])" + literal + r"(?=" + _SUFFIX + r"?(?![가-힣]))"
    pattern = re.compile(literal + r"(?![\w-]|\.\w)", re.ASCII)
    lines = []
    for match in pattern.finditer(document):
        i = match.start()
        if i and document[i - 1].isascii() and (document[i - 1].isalnum() or document[i - 1] in "_-"):
            continue
        if records:
            line = records.at(document, i)
            if not line or len(line) > 1024 or (key and not records.field_matches(document, line, key, word)):
                continue
        else:
            a = document.rfind("\n", 0, i) + 1
            b = document.find("\n", i)
            b = len(document) if b < 0 else b
            if b - a > 1024:
                return []
            line = document[a:b].rstrip("\r")
        if unsafe(line):
            continue
        if word.isdecimal() and not key and not _has_key(document, line, records, word):
            continue
        if word.isdecimal() and line in lines:
            continue
        if len(lines) == 3:
            return []
        lines.append(line)
    return lines


def _related_names(document, row, records):
    if records and records.kind != "text":
        for field, value in records.fields(document, row):
            if re.fullmatch(_RELATION, field.strip(), re.I) and isinstance(value, str):
                if re.fullmatch(r"[\w.-]{2,128}", value):
                    yield value
    else:
        for name in _LINK_FIELD.findall(row):
            yield _PARTICLE.sub("", name.rstrip("."))


def _link_target(document, row, records, name):
    if records and records.kind != "text":
        return any(
            str(value) == name and re.fullmatch(r"id|name|key|이름|성명|팀명", field.strip(), re.I)
            for field, value in records.fields(document, row)
        )
    # A shared assignee in a different order is not an assignee record.
    row = row.lstrip()
    if label := _ENTITY_LABEL.search(row):
        row = row[label.end():]
    return _heading(row) == name.casefold()


def _referenced_rows(document, identifiers, question, count, records=None):
    """Look up rare literal names and keys independently of the page boundaries."""
    result = []
    if len(identifiers) > 8:
        return []
    terms = _terms(question)
    for word in identifiers:
        matches = {line: len(_terms(line) & terms) for line in _matching_lines(document, word, records)}
        if not matches:
            if not word.isalpha():
                return []
            continue
        # An explicit correction supersedes the old row. Equally plausible
        # names do not justify guessing one of them.
        revisions = [line for line in matches if _REVISION.search(line)]
        best = max(matches.values())
        winners = revisions or [line for line, score in matches.items() if score == best]
        if len(winners) != 1 or count(winners[0]) > 48:
            return []
        if winners[0] not in result:
            result.append(winners[0])
            if len(result) > 3:
                return []
    if len(result) == 1 and _RELATED_FIELD.search(question):
        linked = set()
        for name in _related_names(document, result[0], records):
            if name in identifiers or name.casefold() in terms:
                continue
            for line in _matching_lines(document, name, records):
                if line != result[0] and _link_target(document, line, records, name):
                    linked.add(line)
        if len(linked) == 1:
            extra, = linked
            if count(extra) <= 48:
                result.append(extra)
    return result


def choose_lines(lines, question, count):
    """Select at most three complete original lines, covering distinct query terms."""
    remaining = _terms(question)
    rows = {s: _terms(s) for s in lines if s.strip() and len(s) <= 1024 and "<|" not in s
            and _HEADER not in s and _FOOTER not in s}
    result = []
    while remaining and len(result) < 3 and rows:
        best = max(rows, key=lambda s: len(rows[s] & remaining))
        terms = rows.pop(best)
        if not terms & remaining:
            break
        if count(best) <= 48:
            result.append(best)
            remaining -= terms
    return result


def _search(document, candidates, question, identifiers, count, medium, records):
    """A literal code or an unambiguous co-occurrence must support a short-context quote."""
    header = ""
    if records:
        candidates = records.rows(document)
        if records.header:
            header = records.row(document, 0)
            if len(header) > 1024 or count(header) > 48:
                return []
    if identifiers:
        rows = _referenced_rows(document, identifiers, question, count, records)
        if medium and rows and not any(not word.isalpha() and (word in rows[0] or "=" in word)
                                       for word in identifiers):
            if len(_terms(header + " " + rows[0]) & _terms(question)) < 2:
                return []
    elif subjects := comparison.subjects(question):
        rows = []
        for subject, subquery in subjects:
            lines = records.rows(document) if records else document.splitlines()
            selected = _best_row(lines, subquery, count, True, header)
            if not selected or subject not in _terms(selected[0]) or selected[0] in rows:
                return []
            rows.extend(selected)
    elif not medium and not records:
        rows = choose_lines(candidates, question, count)
        if not rows and len(_terms(question)) >= 2:
            # Page selection can miss a short, distinctive line at a boundary.
            # Require the same strong evidence as for a medium-length prefix.
            rows = _best_row(document.splitlines(), question, count, True, "")
    else:
        rows = _best_row(candidates, question, count, medium, header)
    # A shared field (반품 기한) cannot justify a different or missing
    # subject (부산). Apply this to ranked pages as well as indexed rows.
    if rows and not identifiers and not comparison.subjects(question):
        required = _terms(comparison.named_subject(question))
        if required:
            rows = [row for row in rows if required.issubset(_terms(row))]
    if rows and header:
        return [header, *rows] if len(rows) <= 2 else []
    return rows


def _heading(line):
    word = _WORD.match(line.lstrip())
    return _PARTICLE.sub("", word[0]).casefold() if word else ""


def _best_row(candidates, question, count, medium, header):
    terms = _terms(question)
    best, score, tied = None, 0, False
    headings = set()
    for line in candidates:
        if len(line) > 1024 or unsafe(line):
            continue
        hits = _terms(line) & terms
        if medium and hits and (heading := _heading(line)) in hits:
            headings.add(heading)
        value = len(hits)
        if value > score:
            best, score, tied = line, value, False
        elif value == score:
            tied = True
    if tied or not best or count(best) > 48:
        return []
    # A different row may name the queried subject while the winner only
    # matches generic field words, e.g. 부산 반품 기한 vs 서울 반품 기한.
    if headings and not headings.issubset(_terms(best)):
        return []
    if score >= 2 or (terms & _terms(header)) - _terms(best):
        return [best]
    # A single field label must not stand in for an absent subject. Allow
    # an exact named owner in a long document, or a one-term lookup.
    if not medium and (len(terms) == 1 or terms.intersection(_LINK_FIELD.findall(best))):
        return [best]
    return []


def _lines(text, offsets, starts, lo, hi):
    for pos in starts:
        # The model prepends BOS, which was stripped by the server renderer.
        left, right = max(0, pos - 1 - 32), min(len(offsets), pos - 1 + 160)
        if left >= right:
            continue
        start, end = offsets[left][0], offsets[right - 1][1]
        if end <= lo or start >= hi:
            continue
        a = text.rfind("\n", max(lo, start - 256), min(hi, start))
        b = text.find("\n", max(lo, end), min(hi, end + 256))
        if a < lo:
            if start - lo > 256:
                continue
            a = lo - 1
        if b < lo and hi - end <= 256:
            b = hi
        if b < lo or b > hi:
            continue
        yield from text[a + 1:b].splitlines()


@dataclass(frozen=True)
class _Quote:
    text: str
    rows: list[str]
    frame: str = ""


def _supported(targets, quotes, texts):
    """Count distinct rendered sources even when two documents are byte-identical."""
    files = Counter(q.frame for q in quotes if q.frame)
    for frame, needed in files.items():
        if needed > 1 and sum(text.count(frame) for text in texts) < needed:
            return False
    pasted = Counter(t.origin or t.document for t in targets if t.document)
    if pasted:
        for text in texts:
            for part in text.split(USER_HEADER)[1:]:
                content, end, _ = part.partition("<|eot|>")
                if end and content.strip() in pasted:
                    pasted[content.strip()] -= 1
        if any(n > 0 for n in pasted.values()):
            return False
    # Field words alone cannot support a different or absent subject.
    for target, quote in zip(targets, quotes):
        if target.subject and not _terms(target.subject).issubset(_terms(" ".join(quote.rows))):
            return False
    # Common questions must retain the named subject in every document.
    if len({t.question for t in targets}) == 1:
        terms = _terms(targets[0].question)
        required = {_heading(row) for q in quotes for row in q.rows} & terms
        if any(not required.issubset(_terms(" ".join(q.rows))) for q in quotes):
            return False
    return True


class Excerpts:
    """Search only complete request-local documents, reusing their numeric indexes."""

    def __init__(self, tokenizer_dir, library=None):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        if self.tokenizer.token_to_id("<|begin_of_text|>") != 200000 or self.tokenizer.get_vocab_size() != 202048:
            raise ValueError("Long-context excerpts require the bundled Glimmer 1.5 tokenizer")
        path = library or Path(__file__).parent / "_native/libmuse_excerpt.so"
        rank = ctypes.CDLL(str(path)).muse_rank_excerpt
        rank.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        rank.restype = ctypes.c_int
        self._rank = rank
        self._index = IndexCache()

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _length(self, text, session):
        return self._index.get(text, session, "length", lambda: (len(self._encode(text).ids), ()))

    def _tokens(self, text, session):
        def build():
            encoded = self._encode(text)
            values = array("q", [200000])
            values.extend(encoded.ids)
            offsets = Offsets(encoded.offsets)
            return (values, offsets), (values, offsets.values)

        return self._index.get(text, session, "tokens", build)

    def _records(self, text, session, path=""):
        kind = format_for(text, path) or ("text" if path else "")
        if not kind:
            return None

        def build():
            records = parse(text, kind)
            return records, (records.starts, records.ends, records.lines)

        return self._index.get(text, session, kind, build)

    def add(self, prompt, source, budget, *, history=()):
        if source is None or budget <= _MIN_PREFIX:
            return prompt
        question = source.question
        at = prompt.rfind(question)
        if at < 0 or len(prompt) - at > 4096:
            return prompt
        tail = prompt[at:]
        query = self._encode(tail).ids
        if not 1 <= len(query) <= _MAX_TAIL:
            return prompt
        limit = min(budget, _LIMIT)
        # Leave room for BOS, the question and the full excerpt allowance.
        max_prefix = limit - 1 - len(query) - _MAX_TAIL
        texts = []
        earlier = 0
        # Exact assistant tokens are opaque. They count toward the budget
        # but are never decoded, searched or stored in the document cache.
        for part in history:
            if part.keys() == {"ids"}:
                earlier += len(part["ids"])
            elif part.keys() == {"text"}:
                texts.append(part["text"])
                earlier += self._length(part["text"], source.session)
            else:
                return prompt
            if earlier > max_prefix:
                return prompt
        texts.append(prompt[:at])
        length = earlier + self._length(texts[-1], source.session)
        if not _MIN_PREFIX <= length <= max_prefix:
            return prompt
        quotes = []
        if source.targets:
            # Each subquery gets just its own source. Require complete evidence
            # for every leg, including when one read was lost during replay.
            for target in source.targets:
                part = Source(target.document, target.question, files=target.reads, session=source.session)
                quote = self._quote(part, texts, query, True, target)
                if not quote:
                    return prompt
                quotes.append(quote)
            if not _supported(source.targets, quotes, texts):
                return prompt
        else:
            quote = self._quote(source, texts, query, length <= _THRESHOLD)
            if not quote:
                return prompt
            quotes.append(quote)

        tools = [q.text for q in quotes if q.frame]
        tail = "".join(q.text for q in quotes if not q.frame) + prompt[at:]
        if tools:
            # Never put file bytes in the user message, including on replay.
            header = prompt.rfind(USER_HEADER, 0, at)
            if header < 0 or prompt[header + len(USER_HEADER):at].strip():
                return prompt
            tail = "".join(tools) + prompt[header:at] + tail
            at = header
        if len(self._encode(tail).ids) > _MAX_TAIL:
            return prompt
        result = prompt[:at] + tail
        if history and earlier + len(self._encode(result).ids) + 1 > limit:
            return prompt
        return result

    def _quote(self, source, texts, query, medium, target=None):
        """Choose one document. Suppress ambiguous cross-source matches."""
        question = without_filenames(source.question)
        identifiers = _identifiers(question)

        def count(row):
            return len(self._encode(row).ids)

        ordinal = target.ordinal if target else 0
        quote = None
        for document in (source.text, *source.earlier):
            if not document or not any(document in text for text in texts):
                continue
            records = self._records(document, source.session)
            candidates = ()
            if not identifiers and not records:
                candidates = document.splitlines() if ordinal else self._candidates(document, query, source.session)
            rows = _search(document, candidates, question, identifiers, count, medium, records)
            if rows:
                label = [f"[사용자 자료 {ordinal}]"] if ordinal else []
                quote = _Quote("\n".join([_HEADER, *label, *rows, _FOOTER]) + "\n\n", rows)
                break

        for item in source.files:
            wire = item.rendered_name(texts)
            if not wire:
                continue
            records = self._records(item.text, source.session, item.path)
            if item.first > 1 and records.kind == "csv":
                # An arbitrary offset may start inside a quoted field.
                continue
            rows = _search(item.text, (), question, identifiers, count, medium, records)
            if not rows:
                continue
            if quote:
                return None
            labelled = []
            for row in rows:
                start = item.first + records.number(item.text, row) - 1
                end = start + row.count("\n")
                label = f"{start}-{end}" if start != end else str(start)
                labelled.append(f"{label}: {row}")
            body = "\n".join([FILE_HEADER + item.path + "]", *labelled, _FOOTER])
            quote = _Quote(item.frame(body, wire), rows, item.frame(item.raw, wire))
        return quote

    def _candidates(self, document, query, session):
        # Isolate the document in both rendering paths. PHOTON cannot see
        # unrelated tool results, system prompts or prior assistant turns.
        prefix, offsets = self._tokens(document, session)
        if len(prefix) - 1 <= _THRESHOLD:
            return document.splitlines()
        ids = prefix + array("q", query)
        starts = (ctypes.c_int32 * 16)()
        size = self._rank((ctypes.c_int64 * len(ids)).from_buffer(ids), len(ids), len(query), starts, 16)
        if size <= 0 or size > 16:
            return ()
        return _lines(document, offsets, starts[:size], 0, len(document))


def attach(template, tokenizer_dir):
    if os.getenv("MUSE_EXCERPT") == "1" and Path(tokenizer_dir).name == "glimmer_1_5":
        template.excerpts = Excerpts(tokenizer_dir)


def request_context(req, limit, *, engine=None):
    # Pi advertises its tools on every request, even in a plain text chat.
    # A completed tool exchange is eligible again on the next user question.
    if not limit or getattr(req, "response_format", None) or not req.messages:
        return None
    if getattr(req, "tool_choice", None) not in (None, "auto", "none"):
        return None
    session = getattr(req, "session_id", None)
    try:
        source = source_for(req.messages, engine=engine, session=session)
    except (ValueError, RuntimeError, OverflowError, MemoryError):
        _LOG.warning("Excerpt selection unavailable. Keeping the original prompt.")
        return None
    if source is None:
        return None
    return replace(source, session=session), limit - max(req.resolved_max_tokens(), 0)


def with_excerpt(template, prompt):
    context = active_request.get()
    engine = getattr(template, "excerpts", None)
    if not context or not engine:
        return prompt
    try:
        if prompt.text is None:
            parts = prompt.segments
            if not parts or parts[-1].keys() != {"text"}:
                return prompt
            last = parts[-1]["text"]
            text = engine.add(last, *context, history=parts[:-1])
            if text is last:
                return prompt
            return type(prompt)(segments=[*parts[:-1], {"text": text}])
        text = engine.add(prompt.text, *context)
    except (ValueError, RuntimeError, OverflowError, MemoryError):
        _LOG.warning("Excerpt unavailable. Keeping the original prompt.")
        return prompt
    if text is prompt.text:
        return prompt
    return type(prompt)(text=text)
