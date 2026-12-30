"""Strict single-source export & load for Stage 77 (no FPN, no head, no teacher, format-checked)."""

from __future__ import annotations

import torch

from . import SHA
from .model import Encoder

FORMAT = "stage77_v1"


def save(net, folder, step: int, tag: str | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    if tag is not None:
        names = ((f"ema_{tag}", net.teacher), (f"online_{tag}", net.encoder))
    elif not step:
        names = (("ema_ep00", net.teacher),)
    else:
        names = (("ema_last", net.teacher), ("online_last", net.encoder))
    out_ema = None
    for product, encoder in names:
        path = folder / (product + ".pt")
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": encoder.state_dict(),
                "config": encoder.config,
                "product": product,
                "steps": int(step),
                "panel_sha": SHA,
                "format": FORMAT,
            },
            tmp,
        )
        tmp.replace(path)
        if product.startswith("ema_"):
            out_ema = path
    return out_ema


def load(path, device: str = "cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if ck.get("format") != FORMAT:
        raise ValueError(
            f"Incompatible checkpoint format {ck.get('format')!r} != {FORMAT!r} (refusing silent load)"
        )
    assert ck["panel_sha"] == SHA
    with torch.random.fork_rng(devices=[]):
        net = Encoder(**ck["config"])
    net.load_state_dict(ck["model"], strict=True)
    return net.to(device).eval(), ck
