"""Joint v18 calibration and zero-update verification."""

import os, sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import torch

torch.set_num_threads(1)
torch.manual_seed(73)
torch.use_deterministic_algorithms(True)
if __name__ == "__main__":
    if sys.argv[1:] == ["calibrate"]:
        from pd_here_stage79_v3.calibration import calibrate

        from pd_here_stage79_v3.calibration import prepare

        prepare()
        calibrate()
    elif sys.argv[1:] == ["audit"]:
        from pd_here_stage79_v3.calibration import prepare, support_audit

        prepare()
        support_audit()
    elif sys.argv[1:] == ["check"]:
        from pd_here_stage79_v3.gate18 import check

        check()
    else:
        raise ValueError("Expected calibrate, audit or check")
