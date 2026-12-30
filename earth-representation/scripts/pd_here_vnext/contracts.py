from dataclasses import dataclass
import torch

T = torch.Tensor


@dataclass(frozen=True)
class Grid:
    n: int
    dx: float
    dy: float
    x: float = 0.0
    y: float = 0.0

    def __post_init__(self):
        if min(self.n, self.dx, self.dy) <= 0:
            raise ValueError("positive grid required")


@dataclass(frozen=True)
class Observation:
    # BCHW. One stack of independent scenes on the same grid, ordered identically across views.
    x: T
    qa: T
    bands: tuple
    grid: Grid
    obs_id: str | tuple[str, ...]


@dataclass
class State:
    h: T
    weight: T
    grid: Grid
    sources: tuple


@dataclass(frozen=True)
class Query:
    bands: tuple
    grid: Grid


@dataclass
class Prediction:
    mean: T
    logvar: T
    hidden: T
    hidden_logvar: T
    valid: T
