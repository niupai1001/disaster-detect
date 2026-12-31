"""Stage 79 joint descriptor v13. Census, then immutable step-zero checks."""

import argparse
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Dataset verification requires Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        choices=("environment", "stats", "census", "check", "equivalence"),
        default="check",
    )
    parser.add_argument(
        "--arch", choices=("base", "scratch_wide", "shallow_phys"), default="base"
    )
    parser.add_argument(
        "--entry-mode", choices=("single", "dual", "xband_integral"), default="xband_integral"
    )
    parser.add_argument("--desc-mode", choices=("phys", "id"), default="phys")
    parser.add_argument("--seed", type=int, default=73)
    opts = parser.parse_args()
    if opts.command == "equivalence":
        from pd_here_stage79_v3.equivalence import verify

        verify()
        sys.exit(0)
    if opts.command == "environment":
        from pd_here_stage79_v3.gate import inspect_environment

        sys.exit(0 if inspect_environment() else 2)
    if opts.command in ("stats", "census"):
        from pd_here_stage79_v3.statistics79 import collect

        collect()
        if opts.command == "census":
            from pd_here_stage79_v3.census import census

            census()
    else:
        from pd_here_stage79_v3.gate import check

        check(opts.desc_mode, opts.seed, opts.arch, opts.entry_mode)
