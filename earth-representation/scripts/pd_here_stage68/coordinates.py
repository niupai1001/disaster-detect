"""Unified 3-axis orthogonal high-dimensional signed coordinate space p(xi) = (u_E, u_S, u_T) in R^192."""

from functools import lru_cache

from pd_here_stage65.coordinates import (
    DOMAINS,
    H,
    displacement,
    electromagnetic,
    layout_table,
    lift,
    point,
    stokes,
    temporal,
)

__all__ = [
    "DOMAINS",
    "H",
    "displacement",
    "electromagnetic",
    "layout_table",
    "lift",
    "point",
    "spectral_group",
    "stokes",
    "temporal",
]


@lru_cache(4096)
def spectral_group(layout):
    """Assign each band in a layout to one of 3 spectral groups (VIS / NIR-RE / SWIR-Other) for 60-B async masking."""
    from pd_here_vnext.measurement import phys

    scale = {"nm": 0.001, "um": 1.0, "µm": 1.0, "μm": 1.0, "m": 1e6, "cm": 1e4}
    groups = []
    for b in layout:
        a = phys(b)
        if a.center.summary:
            um = float(a.center.summary[0]) * scale.get(a.center.unit, 1.0)
            if um < 0.70:
                groups.append(0)  # Blue / Green / Red
            elif um < 1.25:
                groups.append(1)  # Red-edge / NIR
            else:
                groups.append(2)  # SWIR / Thermal / Microwave
        else:
            groups.append(2)
    return tuple(groups)
