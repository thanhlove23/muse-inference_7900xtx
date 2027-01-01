"""Recognise completed text reads in the supplied history. No file-system access."""

import json
import posixpath
import re
from dataclasses import dataclass, replace

USER_HEADER = "<|start|>user<|message|>"
FILE_HEADER = "[도구 결과 발췌: "
_UNSAFE = re.compile(
    r"<\||<image>|<video>|</?tool_output\b|</?atem:|\[원문 발췌\]|\[도구 결과 발췌|\[사용자 자료 \d+\]|발췌 끝"
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069\ud800-\udfff]|\r(?!\n)",
    re.I,
)
_ERROR = re.compile(
    r"\s*(?:\[?(?:error|failed to read|permission denied|file not found|no such file|"
    r"ENOENT|EACCES|EISDIR|is a directory|binary file|read image file|오류|읽기 실패|"
    r"file does not exist|could not read|read directory|<tool_use_error|unable to read)\b|"
    r'\{\s*(?:"(?:error|isError|is_error)"\s*:|"success"\s*:\s*false))',
    re.I,
)
_OPEN_CODE = re.compile(r"Read file (.+), lines (\d{1,9})-(\d{1,9})")
_PI_TAIL = re.compile(r"\n\n\[Showing lines [^\n]*Use offset=\d+ to continue\.\]\s*$")
_WRITES = {
    "write",
    "edit",
    "write_file",
    "edit_file",
    "patch",
    "apply_patch",
    "delete_file",
    "move_file",
}
_PASTED = re.compile(
    r"붙여\s*넣|붙인|붙였|처음(?:에)?\s*표|사용자(?:가|의)?\s*(?:표|자료|원문)|\bpast(?:e|ed)\b",
    re.I,
)
_READ = re.compile(
    r"파일|읽(?:은|었던|어온|어본)|도구\s*결과|\b(?:file|read_file|tool output|you read|read from)\b",
    re.I,
)
_FILE_NAME = re.compile(
    r"[\w./-]+\.(?:txt|csv|jsonl?|md|log|py|ya?ml|tsv|toml|js|ts|rs|cpp|java|sql|html)(?![a-z0-9_])",
    re.I,
)


def unsafe(text):
    return _UNSAFE.search(text) is not None


@dataclass(frozen=True)
class FileRead:
    path: str
    name: str
    raw: str
    text: str
    first: int

    def frame(self, body, wire):
        # Match the two Glimmer render modes (original names and wire names).
        # Only fixed, allowlisted tool names can reach this point.
        return (
            f'<|start|>tool {wire}<|message|><tool_output name="{wire}">\n'
            + body
            + "\n</tool_output><|eot|>"
        )

    def rendered_name(self, parts):
        for wire in (f"{self.name}.{self.name}", self.name):
            frame = self.frame(self.raw, wire)
            if any(frame in part for part in parts):
                return wire
        return None


def _numbered(text, separator, first, last):
    rows = []
    for line in text.splitlines():
        number, sep, row = line.partition(separator)
        if not sep or number.strip() != str(first + len(rows)):
            return None
        rows.append(row)
    if last is not None and last != first + len(rows) - 1:
        return None
    return "\n".join(rows)


def _decode(path, name, args, raw):
    first = args.get("offset", 1)
    if type(first) is not int or not 1 <= first <= 2**31 or unsafe(raw) or _ERROR.match(raw):
        return None
    text = raw
    if name == "read_file":
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        if (
            not isinstance(data, dict)
            or data.get("success") is False
            or any(
                data.get(k)
                for k in (
                    "error",
                    "is_error",
                    "isError",
                    "not_found",
                    "is_binary",
                    "is_image",
                    "is_directory",
                )
            )
        ):
            return None
        text = data.get("content")
        if not isinstance(text, str) or unsafe(text):
            return None
        if "offset" not in args:
            start = re.match(r"\s*(\d{1,9})\|", text)
            if not start or not int(start[1]):
                return None
            first = int(start[1])
        text = _numbered(text, "|", first, None)
        total = data.get("total_lines")
        if total is not None and (
            type(total) is not int or not text or first + text.count("\n") > total
        ):
            return None
    elif raw.startswith("Read file "):
        header, _, body = raw.partition("\n")
        match = _OPEN_CODE.fullmatch(header.rstrip("\r"))
        if not match or match[1] != path or not int(match[2]):
            return None
        if "offset" in args and first != int(match[2]):
            return None
        first = int(match[2])
        text = _numbered(body, ": ", first, int(match[3]))
    else:
        text = _PI_TAIL.sub("", raw)
    if not text or not text.strip() or _ERROR.match(text):
        return None
    return FileRead(path, name, raw, text, first)


def apply_batch(files, calls):
    """Commit results in call order, regardless of their order on the wire."""
    changed = set()
    for function, raw in calls:
        name = function.name
        if name not in _WRITES and name not in ("read", "read_file"):
            continue
        try:
            args = json.loads(function.arguments or "{}")
        except (ValueError, RecursionError):
            args = {}
        if not isinstance(args, dict):
            args = {}
        path = args.get("path") or args.get("filePath") or args.get("file_path")
        if (
            not isinstance(path, str)
            or not path.strip()
            or unsafe(path)
            or re.search(r"[\[\]\r\n\t<>]", path)
        ):
            if name in _WRITES:
                files.clear()
                return
            continue
        key = posixpath.normpath(path)
        if name in _WRITES:
            changed.add(key)
        item = None if key in changed else _decode(path, name, args, raw)
        if item is None:
            files.pop(key, None)
            continue
        # A fresh read from line 1 replaces all old chunks. A later offset
        # supersedes the old suffix; no reconstruction across gaps.
        chunks = files.setdefault(key, [])
        while chunks and chunks[-1].first >= item.first:
            chunks.pop()
        if chunks:
            old = chunks[-1]
            n = item.first - old.first
            if old.text.count("\n") >= n:
                chunks[-1] = replace(old, text="".join(old.text.splitlines(keepends=True)[:n]))
        chunks.append(item)


def without_filenames(question):
    return _FILE_NAME.sub(" ", question)


def select_sources(files, question):
    """Resolve explicit provenance before matching any row."""
    named = _FILE_NAME.findall(question)
    pasted = _PASTED.search(question)
    file_requested = bool(named or _READ.search(question))
    if pasted:
        return not file_requested, ()
    selected = []
    for chunks in files.values():
        path = chunks[-1].path
        base = posixpath.basename(path)
        if named and not any(p == path or p == base for p in named):
            continue
        selected.append(chunks)
    if named and (len(set(named)) != 1 or len(selected) != 1):
        return False, ()
    if file_requested and not named:
        # A filename stem in natural speech can distinguish two named reads.
        by_stem = [
            chunks
            for chunks in selected
            if len(stem := posixpath.splitext(posixpath.basename(chunks[-1].path))[0]) >= 2
            and stem in question
        ]
        selected = by_stem or selected
    return not file_requested, tuple(item for chunks in selected for item in reversed(chunks))
