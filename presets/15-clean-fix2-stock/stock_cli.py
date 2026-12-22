"""Console entry point for the stock RDNA3 wheel."""

import json
import os
import sys
from pathlib import Path

from .cli import main as cli_main


def main():
    args = sys.argv[1:]
    if args == ["serve"]:
        package = Path(__file__).resolve().parent
        config = json.loads((package / "stock.json").read_text())
        for name, value in config["environment"].items():
            if name == "MUSE_COMPACT_DFLASH_BF16":
                # The wheel discovers a draft which may still need BF16 compaction.
                continue
            if name == "MUSE_W3_VD_HIP_PATH":
                value = str(package / "_native/libggml-hip.so")
            os.environ.setdefault(name, value)
        # Let the installed CLI resolve the local model and its companion.
        argv = config["argv"]
        args = argv[argv.index("serve"):]
        for flag in ("--model", "--dflash-draft"):
            i = args.index(flag)
            del args[i:i + 2]
    return cli_main(args)
