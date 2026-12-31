"""Training entry point for Stage 79 v2. Gate 0 lives in gate79_v2.py."""

import argparse, os, sys, ssl, asyncio
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--input-mode", choices=("single", "dual"), default="dual")
    p.add_argument(
        "--backbone", choices=("swin_base", "dinov3_convnext_base"), default="swin_base"
    )
    p.add_argument("--cross-f-weight", type=float, default=0.0)
    p.add_argument("--execution", choices=("graph", "eager"), default="graph")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute-authorized-training", action="store_true")
    a = p.parse_args()
    if not a.execute_authorized_training:
        p.error("Explicit training authorization required")
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    import torch

    torch.set_num_threads(1)
    from pd_here_stage79_v2.runtime import run

    run(
        a.run,
        resume=a.resume,
        input_mode=a.input_mode,
        execution=a.execution,
        backbone=a.backbone,
        cross_f_weight=a.cross_f_weight,
        workers=a.workers,
    )
