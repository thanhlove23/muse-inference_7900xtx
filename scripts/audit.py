import hashlib
import os
import re
import struct
import subprocess as sp
import sys
from collections import Counter
from pathlib import Path

base = Path(sys.argv[1]).resolve()
D = Path(__file__).resolve().parents[1]
os.chdir(D)
os.environ["TMPDIR"] = str(D / "build")
lib = Path("build/libggml-hip.so")


def read(*cmd):
    return sp.check_output(cmd, text=True)


def symbols(path):
    dynamic = read("nm", "-D", "--defined-only", path)
    exports = sorted(
        x.split()[1:]
        for x in dynamic.splitlines()
        if re.match(r"^(ggml_|_Z\d+ggml_)", x.split()[-1])
    )
    kernels = sorted(
        x.split()[1:]
        for x in read("nm", "--defined-only", path).splitlines()
        if re.search("muse_pair_q4k|mul_mat_q|fattn|flash_attn", x)
        and x.split()[1] in ("T", "t", "W")
    )
    needed = re.findall(r"NEEDED.*?\[(.*?)\]", read("readelf", "-d", path))
    print(path, len(exports), len(kernels), needed)
    return exports, kernels, needed


orig = symbols(base)
assert orig == symbols(lib) and len(orig[0]) == 364 and len(orig[2]) == 9
assert "hipblasLt" not in read("nm", "-D", lib)
for file, prefix in [("build/muse_prefill.o", "new"), (lib, "lib")]:
    for p in Path("build").glob(prefix + "-*.co"):
        p.unlink()
    sp.run([sys.executable, "scripts/extract.py", file, "build/" + prefix], check=True)
    objs = list(Path("build").glob(prefix + "-*.co"))
    (co,) = [p for p in objs if b"muse_q4k_check_uniform_kernel" in p.read_bytes()]
    if prefix == "new":
        ref = co.read_bytes()
    else:
        assert ref == co.read_bytes()
        names = read("nm", "--defined-only", *objs)
        for pat in ["muse_pair_q4kIL9ggml_type12", "mul_mat_q", "flash_attn"]:
            count = sum(" T " in line and pat in line for line in names.splitlines())
            print(pat, count)
            assert count
    meta = read("/opt/rocm/llvm/bin/llvm-readobj", "--notes", co)
    isa = read("/opt/rocm/llvm/bin/llvm-objdump", "--mcpu=gfx1100", "-d", co)
    Path("build/" + prefix + ".isa").write_text(isa)
    print(file, hashlib.sha256(ref).hexdigest(), "WMMA", isa.count("v_wmma"))
    assert "scratch_" not in isa and "v_wmma_i32" in isa
    expected = set(
        "dequant_q4k_uniform_to_f16 dequant_q4k_general_to_f16 f32_to_f16_vec f16_to_f32_vec quantize_a8_k256 tile64x128_k64 muse_q4k_check_uniform_kernel".split()
    )
    decode = {
        "pack_a_wmma",
        "wmma_v2_pipe",
        "reduce_parts",
        "wmma_v3_coal_n64",
        "wmma_v3_coal_n128",
    }
    expected.update(decode)
    bodies = re.split(r"^[0-9a-f]+ <([^>]+)>:", isa, flags=re.M)
    bodies = dict(zip(bodies[1::2], bodies[2::2]))
    for part in meta.split("  - .args:")[1:]:
        fields = dict(re.findall(r"^    \.(\w+):\s+(\S+)", part, re.M))
        name = fields["name"]
        body = bodies[name]
        name = next((x for x in decode if x in name), name)
        expected.remove(name)
        vals = [
            int(fields[x])
            for x in "vgpr_count sgpr_count group_segment_fixed_size private_segment_fixed_size vgpr_spill_count sgpr_spill_count".split()
        ]
        barriers = body.count("s_barrier")
        print(name, *vals, "barriers", barriers)
        if name in decode:
            assert barriers == 0
        if name.startswith("wmma_"):
            regs, count, overlap = {
                "wmma_v2_pipe": (103, 16, 2),
                "wmma_v3_coal_n64": (173, 16, 16),
                "wmma_v3_coal_n128": (248, 32, 32),
            }[name]
            tail, wait, _ = body.rsplit("global_load_b128", 1)[1].partition("vmcnt(0)")
            print("prefetch", name, tail.count("v_wmma_f32"))
            assert wait and tail.count("v_wmma_f32") == overlap
            assert vals[0] == regs and body.count("v_wmma_f32") == count
        if name == "reduce_parts":
            assert "load_b128" in body and "store_b128" in body
        assert vals[3:] == [0] * 3
        assert vals[2] == (
            12288 if name == "tile64x128_k64" else 8192 if name.startswith("wmma_v3") else 0
        )
    assert not expected
# Compare opaque compressed payloads without unpacking any reference code.


def bundles(path):
    data = path.read_bytes()
    result = Counter()
    start = 0
    while (start := data.find(b"CCOB\x03\0\x01\0", start)) != -1:
        size = struct.unpack_from("<Q", data, start + 8)[0]
        assert 32 < size <= len(data) - start
        result[hashlib.sha256(data[start : start + size]).digest()] += 1
        start += size
    return result


original = bundles(base)
assert (
    sum(original.values()) == 142
    and sum(bundles(lib).values()) == 143
    and bundles(lib) == original + bundles(Path("build/muse_prefill.o"))
)
assert bundles(Path("build/mmq.o")) <= original
print("Original compressed bundles identical:", sum(original.values()), "+ one new")
