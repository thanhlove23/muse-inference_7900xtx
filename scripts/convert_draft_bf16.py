"""Losslessly compact BF16-representable F32 DFlash2 weights using pure Python stdlib."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/src"))
from muse_inference.dflash_bf16 import compact_draft_bf16


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input DFlash2 .ptn package")
    parser.add_argument("output", type=Path, help="Output compacted .ptn path")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists")
    args = parser.parse_args()
    count, saved = compact_draft_bf16(args.input, args.output, overwrite=args.overwrite)
    print(f"{args.output} ({count} F32->BF16 lossless weights; saved {saved / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
