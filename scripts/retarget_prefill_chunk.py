#!/usr/bin/env python3
"""Retarget the audited Glimmer native INT4 PTN from 510 to 1024 tokens."""

import argparse
import hashlib
import os
import shutil
import struct
import tempfile
import zipfile
import zlib
from pathlib import Path

STOCK = "23bde222bf2d83f815addf0d9eb43370f80ee414b308cfe1f61fc9030459353c"
TARGET = "978c8375414b927e31b2f60ba08afd7bfcabaebd422c3673886804be7edf4346"
# Complement of the 3,397 audited S-axis offsets among aligned int64 511s.
# These fields include logits_to_keep and its downstream R-axis bounds.
KEEP = {
    227824, 227976, 228128, 228280, 228432, 228592, 539120,
    1641648, 1641800, 1641952, 1642104, 1642256, 1642416, 1953264,
}


def retarget(graph, chunk):
    if hashlib.sha256(graph).hexdigest() != STOCK:
        raise ValueError("Expected the stock Glimmer native INT4 program.ptg")
    result = bytearray(graph)
    for offset, (value,) in enumerate(struct.iter_unpack("<q", graph)):
        pos = offset * 8
        if value == 511 and pos not in KEEP:
            struct.pack_into("<q", result, pos, chunk + 1)
    if hashlib.sha256(result).hexdigest() != TARGET:
        raise ValueError("Unexpected retargeted graph")
    return result


def edits(source, chunk):
    # Preserve ZIP64 offsets and alignment by changing only the stored graph
    # and its two CRCs. The stock graph comes first in both ZIP directories.
    with zipfile.ZipFile(source) as archive:
        info = archive.getinfo("program.ptg")
        if (archive.infolist()[0] is not info or info.header_offset != 0
                or info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 9
                or info.compress_size != info.file_size or info.file_size != 2831360):
            raise ValueError("Unsupported PTN layout")
        graph = retarget(archive.read(info), chunk)
        central = archive.start_dir
    source.seek(0)
    header = source.read(30)
    name, extra = struct.unpack_from("<HH", header, 26)
    source.seek(central)
    directory = source.read(46)
    old = struct.pack("<I", info.CRC)
    if (header[:4] != b"PK\x03\x04" or directory[:4] != b"PK\x01\x02"
            or header[14:18] != old or directory[16:20] != old):
        raise ValueError("Inconsistent ZIP headers")
    crc = zlib.crc32(graph)
    print(f"program.ptg M={chunk} CRC32 {crc:08x}")
    packed = struct.pack("<I", crc)
    return [(14, packed), (30 + name + extra, graph), (central + 16, packed)]


def write_copy(source, dst, changes):
    size = source.seek(0, os.SEEK_END)
    source.seek(0)
    if dst.exists():
        raise FileExistsError(dst)
    output = tempfile.NamedTemporaryFile(dir=dst.parent, delete=False)
    try:
        with output:
            for pos, data in changes:
                if pos < source.tell() or pos + len(data) > size:
                    raise ValueError("Truncated PTN or overlapping edits")
                while source.tell() < pos:
                    block = source.read(min(8 << 20, pos - source.tell()))
                    if not block:
                        raise ValueError("Truncated PTN")
                    output.write(block)
                output.write(data)
                source.seek(pos + len(data))
            shutil.copyfileobj(source, output, 8 << 20)
            if source.tell() != size or output.tell() != size:
                raise ValueError("Unexpected PTN copy size")
        os.link(output.name, dst)
    finally:
        os.unlink(output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, help="New PTN file (must not exist)")
    parser.add_argument("--chunk", type=int, choices=[1024], default=1024)
    parser.add_argument("--dry-run", action="store_true", help="Check the graph without copying weights")
    args = parser.parse_args()
    if not args.dry_run and not args.dst:
        parser.error("--dst is required unless using --dry-run")
    try:
        with args.src.open("rb") as source:
            changes = edits(source, args.chunk)
            if not args.dry_run:
                write_copy(source, args.dst, changes)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
