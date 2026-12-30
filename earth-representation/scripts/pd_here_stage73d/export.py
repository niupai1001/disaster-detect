"""Strict single-source export & load for Stage 73D (no FPN, no head, no teacher)."""

from __future__ import annotations

import torch

from . import SHA
from .model import Encoder


def save(net, folder, step: int):
    folder.mkdir(parents=True, exist_ok=True)
    for product, encoder in (("ema_last", net.teacher), ("online_last", net.encoder)):
        path = folder / (product + ".pt")
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": encoder.state_dict(),
                "config": encoder.config,
                "product": product,
                "steps": int(step),
                "panel_sha": SHA,
                "format": "stage73d_v1",
            },
            tmp,
        )
        tmp.replace(path)
    return folder / "ema_last.pt"


def load(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ck["panel_sha"] == SHA and ck["format"] == "stage73d_v1"
    with torch.random.fork_rng(devices=[]):
        net = Encoder(**ck["config"])
    net.load_state_dict(ck["model"], strict=True)
    return net.to(device).eval(), ck
