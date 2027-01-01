import argparse
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    import torch

    torch.set_num_threads(1)
    from pd_here_stage79_v3.runtime import run

    p = argparse.ArgumentParser(
        description="Joint v16 only. Requires matching passed zero-step gates."
    )
    p.add_argument(
        "--name", required=True, help="New run name beginning with s79joint_"
    )
    p.add_argument(
        "--arch", choices=("base", "scratch_wide", "shallow_phys"), default="base"
    )
    p.add_argument(
        "--entry-mode", choices=("single", "dual", "xband_integral"), default="single"
    )
    p.add_argument("--desc-mode", choices=["phys", "id"], required=True)
    p.add_argument("--pair-mode", choices=["u", "j_nocj", "j_cj"], required=True)
    p.add_argument("--total-steps", type=int, default=14000)
    p.add_argument("--decay-steps", type=int)
    p.add_argument("--fork-decay-from", type=Path)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--init-prefix", type=Path)
    p.add_argument("--exclude-same-sat-landsat", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execution", choices=["graph", "eager"], default="graph")
    p.add_argument("--seed", type=int, default=73)
    run(**vars(p.parse_args()))
