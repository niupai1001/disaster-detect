"""PD-HERE command line."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = next((v.partition("=")[2] for v in sys.argv if v.startswith("--gpu=")), "0")
    if "--gpu" in sys.argv:
        gpu = sys.argv[sys.argv.index("--gpu") + 1]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from pd_here.verify import main

    main()
