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

    p = argparse.ArgumentParser(description="Joint 18 equal-exposure 12K continuation")
    p.add_argument("--name", required=True)
    p.add_argument("--pair-mode", choices=("u_eq", "j_fix"), required=True)
    p.add_argument("--stop-at", type=int, default=16000)
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--resume", action="store_true")
    q.add_argument("--fork-v17-from", dest="fork_v17_from_path", type=Path)
    run(**vars(p.parse_args()))
