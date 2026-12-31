import os, sys, ssl, asyncio
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch

torch.set_num_threads(1)
if __name__ == "__main__":
    if sys.argv[1:] == ["stats"]:
        from pd_here_stage79_v3.statistics79 import collect

        collect()
    elif sys.argv[1:] == ["census"]:
        from pd_here_stage79_v3.census import census

        census()
    else:
        from pd_here_stage79_v3.gate import check

        check()
