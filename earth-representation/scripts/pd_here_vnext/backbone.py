from pathlib import Path
import hashlib
import torch
from torch import nn
import timm
from timm.models.swin_transformer import checkpoint_filter_fn
from .measurement import Entry
from .data import pack
from .assimilation import Fusion

SHA = "d5e6bcfda4c1d73bc325829745d2fabe1ef1bc9e58f651b2fd0fa9feb56a20f6"


class Encoder(nn.Module):
    widths = (128, 256, 512, 1024)

    def __init__(self, pretrained=False, learned=False):
        super().__init__()
        self.entry = Entry()
        self.fusion = Fusion(learned)
        self.mask = nn.Parameter(torch.zeros(128))
        m = timm.create_model(
            "swin_base_patch4_window7_224.ms_in22k",
            pretrained=False,
            num_classes=0,
            strict_img_size=False,
        )
        if pretrained:
            path = (
                Path(__file__).resolve().parents[2]
                / "weights/pd_here_s60/swin_base_patch4_window7_224_22k/official.pth"
            )
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                    raise ValueError("22K checksum")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            sd = checkpoint_filter_fn(ck.get("model", ck), m)
            m.layers.load_state_dict(
                {k[7:]: v for k, v in sd.items() if k.startswith("layers.")},
                strict=True,
            )
        self.layers = m.layers
        self.exits = nn.ModuleList(nn.LayerNorm(d) for d in self.widths)

    def pyramid(self, x, q, layouts, depth=4):
        tok, ok, balance, diag = self.entry(x, q, layouts)
        side = int(x.size(1) ** 0.5)
        if side not in (28, 56):
            raise ValueError("use 112 or 224 pixel views")
        h = torch.where(ok[..., None], tok, self.mask).reshape(len(x), side, side, 128)
        levels = []
        for i, layer in enumerate(self.layers):
            if i >= depth:
                break
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=getattr(self, "mixed", False) and i >= 2,
                cache_enabled=False,
            ):
                if getattr(self, "mixed", False) and i >= 2:
                    with torch.autocast("cuda", enabled=False):
                        h = layer.downsample(h.float())
                    if i == 2:
                        for j, block in enumerate(layer.blocks):
                            with torch.autocast(
                                "cuda",
                                dtype=torch.bfloat16,
                                enabled=j >= 10,
                                cache_enabled=False,
                            ):
                                h = block(h)
                    else:
                        h = layer.blocks(h)
                else:
                    h = layer(h)
            levels.append(self.exits[i](h.flatten(1, 2).float()).float())
        return levels, balance, diag

    def encode(self, values, qa, coords, layouts, indices, depth=4):
        ids, valid = indices[0]

        # Historical adapters supply dense raster order or packed indices.
        def restore(t):
            out = t.new_zeros((len(t), 3137, *t.shape[2:]))
            return out.scatter(
                1, ids.long().masked_fill(~valid, 3136)[..., None, None].expand_as(t), t
            )[:, :3136]

        return self.pyramid(restore(values), restore(qa), layouts, depth)[0]

    def forward(self, obs):
        if obs.x.shape[-2:] != (obs.grid.n * 16,) * 2:
            raise ValueError("inconsistent geometry")
        levels, bal, diag = self.pyramid(
            pack(obs.x), pack(obs.qa), (obs.bands,) * len(obs.x)
        )
        cov = (
            torch.nn.functional.avg_pool2d(obs.qa.any(1, True).float(), 16, 16)
            .flatten(2)
            .transpose(1, 2)
        )
        return (obs.obs_id, levels[2], cov, obs.grid), levels, bal, diag

    def assimilate(self, observations, grid):
        return self.fusion([self(o)[0] for o in observations], grid)
