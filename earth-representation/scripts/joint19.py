"""Zero-update Joint 19 tools."""
import sys, os
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
sys.path.append(str(Path(__file__).resolve().parents[1]/"src"))
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
if __name__=="__main__":
    if sys.argv[1:]==["census"]:
        from pd_here_stage79_v3.support19 import census19
        census19()
    elif sys.argv[1:]==["check"]:
        from pd_here_stage79_v3.gate19 import check
        check()
    else: raise ValueError("Expected census or check")

