"""Read the clang zstd offload bundle from a local ELF, no GPU initialization."""

import ctypes
import ctypes.util
import pathlib
import re
import struct
import subprocess
import sys

path = pathlib.Path(sys.argv[1])
section = re.search(
    r"\.hip_fatbin\s+PROGBITS\s+\w+\s+([\da-f]+)\s+([\da-f]+)",
    subprocess.check_output(["readelf", "-SW", str(path)], text=True),
)
assert section
start, size = map(lambda x: int(x, 16), section.groups())
blob = path.read_bytes()[start : start + size]
zstd = ctypes.CDLL(ctypes.util.find_library("zstd"))
zstd.ZSTD_decompress.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)
zstd.ZSTD_decompress.restype = ctypes.c_size_t
p = 0
tags, kernels = set(), set()
code_objects = []
while (p := blob.find(b"CCOB", p)) != -1:
    _, version, codec, packed, unpacked, _ = struct.unpack_from("<4sHHQQQ", blob, p)
    assert (version, codec) == (3, 1) and 32 < packed <= size - p and unpacked <= 2**31
    buffer = ctypes.create_string_buffer(unpacked)
    assert (
        zstd.ZSTD_decompress(buffer, unpacked, blob[p + 32 : p + packed], packed - 32) == unpacked
    )
    payload = buffer.raw
    assert payload.startswith(b"__CLANG_OFFLOAD_BUNDLE__")
    (n,) = struct.unpack_from("<Q", payload, 24)
    ix = 32
    for _ in range(n):
        offset, length, taglen = struct.unpack_from("<QQQ", payload, ix)
        ix += 24
        tag = payload[ix : ix + taglen]
        ix += taglen
        if not re.match(rb"^hip(?:v[0-9]+)?-amdgcn-amd-amdhsa--", tag):
            continue
        if not tag.endswith(b"--gfx1100"):
            continue
        tags.add(tag)
        code = payload[offset : offset + length]
        assert code.startswith(b"\x7fELF") and struct.unpack_from("<H", code, 18)[0] == 224
        assert struct.unpack_from("<I", code, 48)[0] & 0xFF == 0x41  # EF_AMDGPU_MACH_AMDGCN_GFX1100
        if any(
            s in code
            for s in (b"muse_pair_q4k", b"mul_mat_q", b"fattn", b"flash_attn", b"muse_q4k_check")
        ):
            code_objects.append(code)
    p += packed
print("Device targets:", ", ".join(x.decode() for x in sorted(tags)))
assert {tag.rsplit(b"--", 1)[-1] for tag in tags} == {b"gfx1100"}

assert code_objects
for i, code in enumerate(code_objects):
    pathlib.Path(f"{sys.argv[2]}-{i}.co").write_bytes(code)
