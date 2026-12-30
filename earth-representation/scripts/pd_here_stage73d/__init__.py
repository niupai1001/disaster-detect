"""Stage 73D: Stage 73 stability + EO unified multi-target objectives + light FPN + 1-layer cross-band attention."""

from pd_here_stage73 import OUT, ROOT, SHA

DEST = OUT / "stage73d"
ARMS = ("s73_entry", "xband_entry")

__all__ = ["ARMS", "DEST", "OUT", "ROOT", "SHA"]
