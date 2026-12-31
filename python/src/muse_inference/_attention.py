"""Single process-wide mode. The two backends use the same weights and excerpt adapter."""

import argparse
import hashlib

MODES = ("dense", "dosa")


class SelectMode(argparse.Action):
    """Reject accidental mode overrides from merged command lines."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "specify --mode only once")
        setattr(namespace, self.dest, values)


def add_mode_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode", metavar="dosa", choices=("dosa",), action=SelectMode,
        help="Enable DoSA prefill, full reads for eligible follow-ups and R7 verification. "
        "Omit for Dense. Both modes use automatic excerpts.",
    )


def profile(mode: str, defaults: dict[str, str]) -> dict[str, str]:
    if mode not in MODES:
        raise ValueError("Use --mode dosa or omit the option")
    namespace = defaults["MUSE_NV4_PREFIX_NAMESPACE"]
    if len(namespace) != 64 or any(x not in "0123456789abcdef" for x in namespace):
        raise ValueError("Invalid KV namespace")
    if mode == "dense":
        return defaults.copy()
    # B is a different worker with a different query path from the old R13 DoSA.
    # Exclude R13's sampling controls and keep B's tested R10 behavior.
    flags = {k: v for k, v in defaults.items() if not k.startswith(("MUSE_KEEP_", "MUSE_LAB_"))}
    dosa_hip = "77e5ef109676628c5479143e07edf9b11fc5b1449033b6610972db4f14c50886"
    flags.update(
        MUSE_ATTENTION_MODE=mode,
        MUSE_NV4_PREFIX_NAMESPACE=hashlib.sha256(f"{namespace}:dosa:{dosa_hip}".encode()).hexdigest(),
        MUSE_DOSA_SPARSE="1",
        MUSE_R7_FOLDED_GQA="1",
        MUSE_SWA_KV_PATCH="1",
        MUSE_REPEAT_BREAKER="1",
    )
    return flags
