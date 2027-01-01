"""Zero-update Joint 20 tools."""

import sys, os
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
if __name__ == "__main__":
    if sys.argv[1:] == ["census"]:
        from pd_here_stage79_v3.sampling20 import census20

        census20()
    elif sys.argv[1:] == ["check"]:
        from pd_here_stage79_v3.gate20 import check

        check()
    else:
        raise ValueError("Expected census or check")
