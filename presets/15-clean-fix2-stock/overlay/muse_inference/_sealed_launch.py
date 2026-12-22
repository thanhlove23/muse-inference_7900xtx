"""Private 15-clean launcher contract. Ordinary CLI calls do not opt in."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import stat
import subprocess

HERE = Path(__file__).resolve(strict=True).parents[1]
NATIVE = HERE / "muse_inference/_native"
VD_RELATIVE = "muse_inference/_native/libggml-hip.so"
WORKER = "muse_glimmer_batching_worker"
GPU_LOCK = "/tmp/ember-mxfp4-gpu.lock"
LEASE_ENV = "MUSE_FINAL14_GPU_LEASE_FD"
GPU = Path("/sys/bus/pci/devices/0000:03:00.0")
TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
SONAMES = ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5", "libhsa-runtime64.so.1")
_protected_fd = None


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def adopt_gpu_lease():
    """Keep the inherited open-file description; ordinary children do not inherit it."""
    global _protected_fd
    raw = os.environ.pop(LEASE_ENV, None)
    if raw is None:
        return
    require(raw.isascii() and raw.isdecimal() and 3 <= (fd := int(raw)) < 2**31,
            "invalid 15-clean GPU lease descriptor")
    attest_lease(Path("/proc/self"), fd)
    os.set_inheritable(fd, False)
    _protected_fd = fd


def attest_lease(proc, fd):
    flags = (proc/"fdinfo"/str(fd)).read_text()
    descriptor = (proc/"fd"/str(fd)).stat()
    lock = os.stat(GPU_LOCK, follow_symlinks=False)
    require(stat.S_ISREG(lock.st_mode) and os.path.samestat(descriptor, lock)
            and any(s.split()[2:5] == ["FLOCK", "ADVISORY", "WRITE"]
                    for s in flags.splitlines() if s.startswith("lock:")),
            "15-clean GPU lease is not the inherited exclusive lock")


def lease_active():
    return _protected_fd is not None


def owner_spawn_options(env):
    """Pass only the existing lease to the two deliberate GPU-owner execs."""
    if not lease_active():
        return env, ()
    owned_env = dict(os.environ if env is None else env)
    owned_env.pop(LEASE_ENV, None)
    return owned_env, (_protected_fd,)


def gpu_visibility(gpu, topology):
    """Prove the only KFD GPU is the exact PCI function the launcher charges."""
    require((gpu/"vendor").read_text().strip() == "0x1002"
            and (gpu/"device").read_text().strip() == "0x744c",
            "GPU is not the pinned RX 7900 XTX")
    nodes = []
    for node in sorted(topology.iterdir()):
        if not node.name.isdecimal():
            continue
        fields = dict(line.split(None, 1) for line in (node/"properties").read_text().splitlines())
        if int((node/"gpu_id").read_text()):
            nodes.append(fields)
    # A fixed single-card preset: refuse unqualified multi-GPU routing rather than
    # silently let a different HIP ordinal spend a different card's VRAM.
    require(len(nodes) == 1, "15-clean requires exactly one unambiguous KFD GPU")
    fields = nodes[0]
    domain, bus, slot_func = gpu.name.split(":")
    slot, function = slot_func.split(".")
    location = (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function, 16)
    try:
        minor, uid = int(fields["drm_render_minor"]), int(fields["unique_id"])
        require(int(fields["domain"]) == int(domain, 16) and int(fields["location_id"]) == location
                and int(fields["vendor_id"]) == 0x1002 and int(fields["device_id"]) == 0x744C
                and int(fields["gfx_target_version"]) == 110000 and 128 <= minor < 256
                and 0 < uid < 2**64 and (gpu/"drm"/f"renderD{minor}").is_dir()
                and (gpu/"drm"/f"renderD{minor}").resolve(strict=True).is_relative_to(gpu.resolve(strict=True)),
                "KFD PCI identity/render node does not match the monitored GPU")
    except KeyError as err:
        raise RuntimeError("KFD GPU identity is incomplete") from err
    return {"ROCR_VISIBLE_DEVICES": f"GPU-{uid:016x}", "HIP_VISIBLE_DEVICES": "0"}


def file_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def pin_file(path, digest, *, map_dev=False):
    path = Path(path)
    require(path.resolve(strict=True) == path, f"noncanonical pinned file: {path.name}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        i = os.fstat(fd)
        require(stat.S_ISREG(i.st_mode) and file_identity(i) == file_identity(path.stat())
                and hashlib.file_digest(f, "sha256").hexdigest() == digest,
                f"pinned bytes/inode mismatch: {path.name}")
        device = None
        if map_dev:
            # btrfs st_dev and /proc/maps major:minor can describe different
            # superblocks. Calibrate from this exact read-only FD, not any DSO
            # execution or broad acceptance of an alternate device number.
            with mmap.mmap(fd, mmap.PAGESIZE, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ):
                rows = (s.split(None, 5) for s in Path("/proc/self/maps").read_text().splitlines())
                devices = [r[3] for r in rows if len(r) == 6 and r[1] == "r--s" and int(r[2],16) == 0
                           and int(r[4]) == i.st_ino and r[5] == str(path)]
                require(len(devices) == 1, f"ambiguous exact FD map: {path.name}")
                device = devices[0]
        require(path.resolve(strict=True) == path and file_identity(i) == file_identity(path.stat())
                == file_identity(os.fstat(fd)), f"pinned file replaced during check: {path.name}")
        return (str(path), file_identity(i), device)


def pins(sealed, *, map_dev=False):
    hip_hash = sealed["private_hip_sha256"]
    require(sealed["environment"]["MUSE_W3_VD_HIP_PATH"] == VD_RELATIVE,
            "VDirect must name the preset-relative HIP DSO")
    hip = pin_file(HERE/VD_RELATIVE, hip_hash, map_dev=map_dev)
    worker = pin_file(NATIVE/WORKER, sealed["build"])
    loader = pin_file(Path(sealed["providers"][2]["path"]), sealed["providers"][2]["sha256"], map_dev=map_dev)
    by_name = dict(zip(SONAMES, [sealed["providers"][1], *sealed["providers"][3:]], strict=True))
    rocm = {}
    for soname, v in by_name.items():
        actual = Path(v["path"])
        require(Path("/opt/rocm/lib", soname).resolve(strict=True) == actual,
                f"system ROCm SONAME changed: {soname}")
        rocm[soname] = pin_file(actual, v["sha256"], map_dev=map_dev)
    dirs = {str(Path(v[0]).parent) for v in rocm.values()}
    require(len(dirs) == 1, "mixed ROCm runtime provider directories")
    return hip, worker, loader, rocm, f"{NATIVE}:{dirs.pop()}"


def verify_loader(hip, loader, rocm, ld_path):
    """Resolve the DSO's actual dependencies without running its code."""
    q = subprocess.run([loader[0], "--list", hip[0]], check=True, capture_output=True,
                        stdin=subprocess.DEVNULL, timeout=10, text=True,
                        env={"PATH":"/usr/bin:/bin", "LANG":"C.UTF-8", "LD_LIBRARY_PATH":ld_path})
    actual = {}
    for line in q.stdout.splitlines():
        if " => " in line:
            soname, rhs = line.strip().split(" => ", 1)
            if soname in rocm:
                require(soname not in actual, f"duplicate resolved ROCm SONAME: {soname}")
                actual[soname] = str(Path(rhs.rsplit(" (",1)[0]).resolve(strict=True))
    require(actual == {k:v[0] for k,v in rocm.items()}, "dynamic loader did not select the pinned ROCm providers")


def support_pins(sealed):
    hip, _, loader, rocm, ld_path = pins(sealed)
    verify_loader(hip, loader, rocm, ld_path)
    return {"MUSE_W3_VD_HIP_PATH":hip[0], "LD_LIBRARY_PATH":ld_path}


def _live_paths():
    sealed = json.loads((HERE/"config.json").read_text())
    return pins(sealed, map_dev=True)


def rocm_dir():
    """The sealed launch does not consult installed wheel provider discovery."""
    return Path(os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[1])


def validate_worker_environment(env):
    hip_path = str(HERE/VD_RELATIVE)
    require(env.get("MUSE_W3_VD_HIP_PATH") == hip_path and
            env.get("LD_LIBRARY_PATH") == f"{NATIVE}:{Path('/opt/rocm/lib').resolve(strict=True)}" and
            all(env.get(k) == v for k,v in gpu_visibility(GPU,TOPOLOGY).items()) and
            not ({"LD_PRELOAD","LD_AUDIT","CUDA_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL"} & env.keys()),
            "worker GPU/ROCm environment differs from 15-clean launcher")


def check_maps(raw, pins_by_prefix):
    count = dict.fromkeys(pins_by_prefix, 0)
    for s in raw.splitlines():
        r = s.split(None, 5)
        if len(r) != 6:
            continue
        path = r[5]
        name = Path(path.removesuffix(" (deleted)")).name
        match = next((p for p in pins_by_prefix if name.startswith(p)), None)
        if match is None:
            continue
        expected, info, dev = pins_by_prefix[match]
        require((path, int(r[4]), r[3]) == (expected, info[1], dev),
                f"native process maps a different provider: {match}")
        count[match] += "x" in r[1]
    require(all(v == 1 for v in count.values()), "native provider executable mappings missing/duplicate")


def attest_worker(pid, env):
    """Called after the private native READY, before handing service the client."""
    validate_worker_environment(env)
    hip, worker, loader, rocm, _ = _live_paths()
    root = Path(f"/proc/{pid}")
    def identity():
        a = (root/"stat").read_text().rsplit(")",1)[1].split()
        require(a[0] not in ("Z","X") and int(a[1]) == os.getpid()
                and int(a[2]) == int(a[3]) == os.getpgrp(),
                "private native worker is not the current HTTP child")
        exe = root/"exe"
        require(str(exe.readlink()) == worker[0] and file_identity(exe.stat()) == worker[1],
                "private native worker ELF/inode changed")
        return int(a[19])
    before = identity()
    attest_lease(root, _protected_fd)
    check_maps((root/"maps").read_text(), {
        "libggml-hip.so":hip, "ld-linux-x86-64.so.2":loader,
        "libamdhip64.so.":rocm[SONAMES[0]], "libhipblas.so.":rocm[SONAMES[1]],
        "librocblas.so.":rocm[SONAMES[2]], "libhsa-runtime64.so.":rocm[SONAMES[3]],
    })
    require(identity() == before, "private native PID changed during loader attestation")
