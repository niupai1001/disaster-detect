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
        description="Joint 19 from-scratch 14K pure physical Cross-JEPA vs single-scene"
    )
    p.add_argument("--name", required=True)
    p.add_argument("--pair-mode", choices=("u", "j_xjepa"), required=True)
    p.add_argument("--total-steps", type=int, default=14000)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--decay-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
