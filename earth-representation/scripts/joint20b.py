"""Zero-update Joint 20 tools."""

import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES=1")
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise ValueError("Expected check")
    from pd_here_stage79_v3.v20b.gate_b import check

    check()
