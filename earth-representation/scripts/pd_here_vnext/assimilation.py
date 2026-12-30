import torch
from torch import nn
from .contracts import State
from .geometry import project


class Fusion(nn.Module):
    def __init__(self, learned=False):
        super().__init__()
        self.reliability = nn.Linear(513, 1) if learned else None
        if learned:
            nn.init.constant_(self.reliability.bias, -1.38629436)

    def forward(self, views, grid):
        # Fuse individual observations only. Duplicate aliases must be identical.
        if any(isinstance(v[0], tuple) for v in views):
            n = len(views[0][1])
            if any(
                not isinstance(k, tuple) or len(k) != n or len(h) != n
                for k, h, _, _ in views
            ):
                raise ValueError("one acquisition id per example required")
            # One or two sources: FP32 addition is commutative. Reuse a single
            # batched reduction whenever every row has unique acquisitions.
            keys = tuple(tuple(sorted(ids)) for ids in zip(*(v[0] for v in views)))
            if len(views) <= 2 and all(
                all(ids) and len(set(ids)) == len(ids) for ids in keys
            ):
                fused = self(
                    [(str(j), h, q, g) for j, (_, h, q, g) in enumerate(views)], grid
                )
                return State(fused.h, fused.weight, grid, keys)
            rows = [
                self(
                    [(k[i], h[i : i + 1], q[i : i + 1], g) for k, h, q, g in views],
                    grid,
                )
                for i in range(n)
            ]
            return State(
                torch.cat([r.h for r in rows]),
                torch.cat([r.weight for r in rows]),
                grid,
                tuple(r.sources for r in rows),
            )
        by_id = {}
        for key, h, q, g in views:
            if not key:
                raise ValueError("missing acquisition id")
            if key in by_id:
                a, b, c = by_id[key]
                if c != g or not torch.equal(a, h) or not torch.equal(b, q):
                    raise ValueError("conflicting duplicate")
            by_id[key] = (h, q, g)
        if not by_id:
            raise ValueError("pass an all-invalid view for an empty batch")
        with torch.autocast(h.device.type, enabled=False):
            raw = []
            num = []
            den = []
            for k in sorted(by_id):
                h, q, g = by_id[k]
                if grid.dx < g.dx or grid.dy < g.dy:
                    raise ValueError("no evidence upsampling")
                v, m = project(h, q, g, grid)
                wt = (
                    m
                    if self.reliability is None
                    else m
                    * (0.25 + 3.75 * self.reliability(torch.cat([v, m], -1)).sigmoid())
                )
                raw.append(v.masked_fill(wt == 0, 0))
                num.append(wt * v)
                den.append(wt)
            w = torch.stack(den).sum(0)
            s = v if len(num) == 1 else torch.stack(num).sum(0) / w.clamp_min(1e-12)
            if len(num) > 1:
                # A missing peer contributes nothing, including no rounding from x*w/w.
                s = torch.where(
                    (torch.stack(den) > 0).sum(0) == 1, torch.stack(raw).sum(0), s
                )
            return State(s.masked_fill(w == 0, 0), w, grid, tuple(sorted(by_id)))
