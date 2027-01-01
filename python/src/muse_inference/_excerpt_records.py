"""Offsets for verbatim CSV and JSON quotations, relative to the supplied text."""

import csv
import io
import json
import re
from array import array
from bisect import bisect_right

_JSON_START = re.compile(r'\s*(?:\[\s*\{|\{\s*")')
_SPACE = re.compile(r"[ \r\n\t]*")


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _invalid_number(value):
    raise ValueError("Invalid JSON number")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_keys, parse_constant=_invalid_number)


def _header(fields):
    return len(fields) >= 2 and all(
        re.fullmatch(r"[^\W\d](?:[^\W\d]|[ .-]){0,63}", field.strip()) and len(field.split()) <= 4
        for field in fields
    )


def format_for(text, path=""):
    suffix = path.rsplit(".", 1)[-1].lower()
    if suffix in ("csv", "json", "jsonl"):
        return suffix
    if _JSON_START.match(text):
        return "json"
    first = text.find("\n", 0, 1024)
    if first > 0 and "," in text[:first] and "," in text[first : first + 1024]:
        # Commas alone are common in prose. Require a plausible header or
        # explicit quoting for an unlabelled paste.
        try:
            fields = next(csv.reader([text[:first]], strict=True))
            if _header(fields) or (len(fields) > 1 and '"' in text[:first]):
                return "csv"
        except csv.Error:
            pass
    return ""


class Records:
    """Only retain character offsets and line numbers. No decoded field values."""

    def __init__(self, kind):
        self.kind = kind
        self.starts = array("I")
        self.ends = array("I")
        self.lines = array("I")
        self.header = False

    def append(self, start, end, line):
        self.starts.append(start)
        self.ends.append(end)
        self.lines.append(line)

    def row(self, text, i):
        return text[self.starts[i] : self.ends[i]]

    def rows(self, text):
        for i in range(int(self.header), len(self.starts)):
            yield self.row(text, i)

    def at(self, text, position):
        i = bisect_right(self.starts, position) - 1
        if (
            i >= int(self.header)
            and position < self.ends[i]
            and self.ends[i] - self.starts[i] <= 1024
        ):
            return self.row(text, i)
        return None

    def number(self, text, row):
        start = text.find(row)
        i = bisect_right(self.starts, start) - 1
        if i >= 0 and self.starts[i] == start and self.ends[i] == start + len(row):
            return self.lines[i]
        # A complete record may also occur earlier inside a quoted value.
        return next(self.lines[i] for i in range(len(self.starts)) if self.row(text, i) == row)

    def fields(self, text, row):
        """Decode only a matched row. Never retain values in the index."""
        if self.header:
            fields = next(csv.reader(io.StringIO(self.row(text, 0), newline="")))
            values = next(csv.reader(io.StringIO(row, newline="")))
            return zip(fields, values)
        if self.kind in ("json", "jsonl"):
            return json.loads(row).items()
        return ()

    def field_matches(self, text, row, key, value):
        return next((str(v) == value for k, v in self.fields(text, row) if k == key), False)


def _csv(text, records):
    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, strict=True)
    width = 0
    start = 0
    line = 1
    for fields in reader:
        end = stream.tell()
        if fields:
            if not width:
                width = len(fields)
                records.header = _header(fields)
            if len(fields) != width or width < 2:
                raise ValueError("Inconsistent columns")
            stop = end
            while stop > start and text[stop - 1] in "\r\n":
                stop -= 1
            records.append(start, stop, line)
        start, line = end, reader.line_num + 1


def _array_start(text, start, item):
    """Descend unambiguous wrapper objects, stopping before any array member."""
    while isinstance(item, dict):
        children = [key for key, value in item.items() if isinstance(value, (list, dict))]
        if len(children) != 1 or "id" in item:
            return None
        (child,) = children
        cursor = _SPACE.match(text, start + 1).end()
        for key in item:
            _, end = _DECODER.raw_decode(text, cursor)
            colon = _SPACE.match(text, end).end()
            start = _SPACE.match(text, colon + 1).end()
            if key == child:
                break
            _, stop = _DECODER.raw_decode(text, start)
            comma = _SPACE.match(text, stop).end()
            cursor = _SPACE.match(text, comma + 1).end()
        item = item[child]
    return start if isinstance(item, list) and item and isinstance(item[0], dict) else None


def _json(text, records, lines_only):
    # Validate the entire envelope, then locate original slices without
    # splitting on punctuation inside strings or re-serializing fields.
    pos = _SPACE.match(text).end()
    line = 1 + text.count("\n", 0, pos)
    while pos < len(text):
        item, end = _DECODER.raw_decode(text, pos)
        following = _SPACE.match(text, end).end()
        if following < len(text):
            if "\n" not in text[end:following]:
                raise ValueError("Missing record separator")
            lines_only = True
        array_start = None if lines_only else _array_start(text, pos, item)
        if array_start is not None:
            cursor = array_start
            while text[cursor] != "]":
                start = _SPACE.match(text, cursor + 1).end()
                entry, stop = _DECODER.raw_decode(text, start)
                if not isinstance(entry, dict):
                    raise ValueError("Expected an array of objects")
                line += text.count("\n", pos, start)
                records.append(start, stop, line)
                pos, cursor = start, _SPACE.match(text, stop).end()
            return
        if not isinstance(item, dict):
            raise ValueError("Expected a JSON object")
        records.append(pos, end, line)
        line += text.count("\n", pos, following)
        pos = following


def parse(text, kind):
    records = Records(kind)
    try:
        if kind == "text":
            start = 0
            for line, row in enumerate(text.splitlines(keepends=True), 1):
                records.append(start, start + len(row.rstrip("\r\n")), line)
                start += len(row)
        elif kind == "csv":
            _csv(text, records)
        else:
            _json(text, records, kind == "jsonl")
    except (csv.Error, ValueError, RecursionError):
        # A partial or malformed record must never fall through to line search.
        return Records(kind)
    return records
