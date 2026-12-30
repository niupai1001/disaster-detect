"""Exact Stage 76 EO-30K 5K loader with full-dataset RAM cache (bit-identical tensors, zero disk thrash)."""

from functools import lru_cache

from pd_here_stage76.data_eo30k import Data as Stage76Data


class CachedData(Stage76Data):
    """Identical views, sampling stream, and ordering to Stage 76 `Data`, but caches all ~16.5K 5K views in RAM."""

    def __init__(self, cache_size: int | None = 20000):
        super().__init__()
        self.get = lru_cache(cache_size)(self._get)


__all__ = ["CachedData"]
