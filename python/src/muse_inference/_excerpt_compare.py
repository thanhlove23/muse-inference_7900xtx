"""Resolve explicit comparisons before retrieval. Never infer a missing source."""

import posixpath
import re
from dataclasses import dataclass

from ._excerpt_files import _FILE_NAME, _PASTED, _READ, FileRead, without_filenames

_COMPARE = re.compile(
    r"비교|각각|차이|얼마나\s*(?:달라|변경|바뀌)|며칠\s*(?:달라|변경|바뀌)|"
    r"\b(?:compare|difference|versus|vs|both|each|respectively|changed)\b",
    re.I,
)
_PLURAL = re.compile(
    r"(?<!\w)(두|세|네|양쪽|[2-9]|\d{2,})\s*(?:개(?:의)?\s*)?(?:자료|파일|문서|표)|"
    r"\b(two|three|four|both|\d+)\s+(?:files|documents|tables)\b",
    re.I,
)
_SUBJECTS = re.compile(
    r"^\s*(?:(?:파일)?(?:에서|의)\s+)?([가-힣]{2,12})(?:와|과)\s+([가-힣]{2,12}?)"
    r"(?:의)?\s+(.+)"
)
_JOIN = re.compile(
    r"\b(?:compare|and|or|between|in|from|versus|vs|with|then|to|both|each)\b|"
    r"(?:에서|의|와|과|및|대비|각각)(?=\s|$)",
    re.I,
)


@dataclass(frozen=True)
class Target:
    question: str
    document: str = ""
    reads: tuple[FileRead, ...] = ()
    ordinal: int = 0
    subject: str = ""
    # Exact user turn for replay checks, including any old question removed
    # from the searchable document. Never stored in the index.
    origin: str = ""


def requested(question):
    refs = _FILE_NAME.findall(question)
    return bool(
        len(refs) > 1
        or _COMPARE.search(question)
        or _PLURAL.search(question)
        or (refs and _PASTED.search(question) and re.search(r"와|과|\band\b", question))
    )


def subjects(question):
    """Two rows with a common field, e.g. 서울과 부산의 배송일은 각각?"""
    match = _SUBJECTS.match(question)
    if not match or not _COMPARE.search(question):
        return ()
    left, right, field = match.groups()
    if left == right or left.endswith(("표", "자료", "파일", "문서")):
        return ()
    return ((left, f"{left} {field}"), (right, f"{right} {field}"))


def named_subject(clause):
    # After coordinated filenames, a clause may begin with particles left
    # by removing the paths, e.g. " 와  에서 광주 반품 기한".
    clause = re.split(r"(?:에서|(?:표|자료|파일|문서)(?:와|과|의))\s+", clause)[-1]
    clause = re.sub(r"^(?:[\s,]|(?:와|과|및|의|에서|각각)(?=\s))*", "", clause)
    match = re.match(r"([가-힣]{2,12})\s+(?=[가-힣]{2,})", clause)
    return match[1] if match else ""


def _questions(question, refs):
    """Separate per-file questions. Leave coordinated filenames on the same query."""
    common = without_filenames(question)
    if len(refs) < 2:
        return [common]
    # "Compare AX1 in A.csv with BX2 in B.json" places each subject first.
    before = [
        question[start : ref.start()]
        for start, ref in zip([0, *(r.end() for r in refs[:-1])], refs)
    ]
    if all(re.search(r"\b(?:in|from)\s*$", clause, re.I) for clause in before):
        parts = [_JOIN.sub(" ", clause).strip() for clause in before]
        if all(parts):
            return parts
    after = [
        question[ref.end() : end]
        for ref, end in zip(refs, [*(r.start() for r in refs[1:]), len(question)])
    ]
    parts = [_JOIN.sub(" ", clause).strip(" \n\t,:;") for clause in after]
    if not all(re.search(r"\w{2}", part) for part in parts):
        return [common] * len(refs)
    # "A.txt의 서울과 B.txt의 부산 배송일" shares only the final predicate.
    words = parts[-1].split(maxsplit=1)
    if len(words) == 2 and re.fullmatch(r"[가-힣]+", words[0]):
        for i, part in enumerate(parts[:-1]):
            if re.fullmatch(r"[가-힣]+", part):
                parts[i] += " " + words[1]
    return parts


def plan(question, documents, files):
    """None means ordinary retrieval. An empty tuple vetoes a partial comparison."""
    refs = list(_FILE_NAME.finditer(question))
    pasted = bool(_PASTED.search(question))
    explicit_files = bool(refs or _READ.search(question) or re.search(r"\bfiles\b", question, re.I))
    plural = _PLURAL.search(question)
    if not plural:
        if not refs and not pasted and not explicit_files:
            if documents and files:
                return ()
            if len(documents) + len(files) <= 1:
                return None
        if len(refs) == 1 and not pasted:
            return None
        if not refs and not pasted and explicit_files and len(files) <= 1:
            return None
        if pasted and not explicit_files and len(documents) <= 1:
            return None
    if not explicit_files and not pasted and files and documents:
        return ()

    common = without_filenames(question)
    targets = []
    if refs:
        if len(refs) > 3:
            return ()
        seen = set()
        for ref, query in zip(refs, _questions(question, refs)):
            candidates = [
                chunks
                for chunks in files.values()
                if ref[0] in (chunks[-1].path, posixpath.basename(chunks[-1].path))
            ]
            if len(candidates) != 1 or candidates[0][-1].path in seen:
                return ()
            (chunks,) = candidates
            seen.add(chunks[-1].path)
            subject = named_subject(query) if len(refs) > 1 else ""
            targets.append(Target(query, reads=tuple(reversed(chunks)), subject=subject))
    elif explicit_files or (files and not pasted and not documents):
        if len(files) > 3:
            return ()
        for chunks in files.values():
            targets.append(Target(common, reads=tuple(reversed(chunks))))
    if pasted or (not explicit_files and not targets):
        if not documents or (targets and len(documents) != 1):
            return ()
        targets.extend(
            Target(common, document=text, ordinal=i)
            for i, text in enumerate(reversed(documents), 1)
        )
    if plural:
        count = (plural[1] or plural[2]).casefold()
        if count in {"세", "three", "3"}:
            expected = 3
        elif count in {"두", "양쪽", "two", "both", "2"}:
            expected = 2
        else:
            return ()
        if len(targets) != expected:
            return ()
    if not refs and not plural and len(targets) != 2:
        return ()
    return tuple(targets) if 2 <= len(targets) <= 3 else ()
