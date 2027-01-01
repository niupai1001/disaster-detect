import argparse
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=1")
    import torch

    torch.set_num_threads(1)
    from pd_here_stage79_v3.v20b.runtime_b import run

    p = argparse.ArgumentParser(description="Joint 20b synchronous regional contrast")
    p.add_argument("--name", required=True)
    p.add_argument("--pair-mode", choices=("route_b",), required=True)
    p.add_argument("--total-steps", type=int, default=14000)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--decay-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
