"""QA-only valid tokens, equal weighting of scenes for both cosine metrics."""

import torch
from torch.nn import functional as F
from pd_here_stage73.diagnostics import erank
from .batch import bundle


def panel(d, stats, bad, payload):
    sites = set()
    ids = []
    for s in d.m["train"]:
        for i in d.m["by"][s]:
            if i in bad or d.obs[i]["payload"] != payload:
                continue
            if payload == "S2_MSI" and not i.startswith("anc_s2:"):
                continue
            if s not in sites:
                sites.add(s)
                ids.append(i)
        if len(ids) == 16:
            break
    assert len(ids) == 16
    return bundle(d, [(i, []) for i in ids], stats, None, cross=False)


def metrics(x, ok):
    z = x[ok]
    n = ok.sum(1).double()
    assert (n >= 2).all()
    unit = F.normalize(x, dim=-1) * ok[..., None]
    sums = unit.double().sum(1)
    within = (sums.square().sum(1) - unit.double().square().sum((1, 2))) / (n * (n - 1))
    avg = F.normalize((x.double() * ok[..., None]).sum(1), dim=1)
    sim = avg @ avg.T
    return dict(
        rank=erank(z),
        cos=float((sim.sum() - sim.trace()) / (len(x) * (len(x) - 1))),
        within=float(within.mean()),
    )


@torch.no_grad()
def diagnose(enc, b, full=False):
    was = enc.training
    enc.eval()
    try:
        tok, _ = enc.tokens(b, True)
        levels = enc.backbone_forward(tok)
        ok = b.qa.any((2, 3))
        result = {}
        if full:
            x = tok.flatten(1, 2)
            avg = (x * ok[..., None]).sum(1) / ok.sum(1, True)
            rms = x[ok].square().mean().sqrt()
            result.update(
                r_sp=float((x - avg[:, None])[ok].square().mean().sqrt() / rms),
                r_const=float(x[ok].mean(0).square().mean().sqrt() / rms),
                **{"tok_" + k: v for k, v in metrics(x, ok).items()},
            )
        for lv, f in enumerate(levels):
            if lv < 2 and not full:
                continue
            mask = F.max_pool2d(ok.float().view(-1, 1, 56, 56), 2**lv).flatten(1).bool()
            result.update({f"C{lv}_" + k: v for k, v in metrics(f, mask).items()})
        return result
    finally:
        enc.train(was)


def criteria(p, z):
    if p == "S2_MSI":
        return (
            z["r_sp"] >= 0.15
            and z["r_const"] <= 0.85
            and z["tok_within"] < 0.95
            and z["C2_rank"] >= 25
            and z["C3_rank"] >= 15
            and z["C2_cos"] <= 0.90
            and z["C3_cos"] <= 0.95
        )
    if p == "S1_SAR":
        return z["C2_rank"] >= 20 and z["C3_rank"] >= 15 and z["C2_cos"] <= 0.92
    return z["C2_rank"] >= 10 and z["C3_rank"] >= 8


@torch.no_grad()
def sensitivity(enc, b, lo, hi):
    from copy import copy

    def run(x):
        a = copy(b)
        a.x = x
        h, _ = enc.tokens(a, True)
        f = enc.backbone_forward(h)[2]
        return h.flatten(1, 2), f

    mask = b.qa.any((2, 3))
    masks = (mask, F.max_pool2d(mask.view(-1, 1, 56, 56).float(), 4).flatten(1).bool())

    def compare(a, c):
        out = {}
        for name, x, y, q in zip(("tok", "C2"), a, c, masks):
            out[name + "_rms_diff"] = float((x[q] - y[q]).square().mean().sqrt())
            out[name + "_cos_distance"] = float(
                1 - F.cosine_similarity(x[q], y[q]).mean()
            )
        return out

    out = {
        "uniform": compare(run(torch.full_like(b.x, lo)), run(torch.full_like(b.x, hi)))
    }
    if lo < 1:
        out["zero_raw"] = compare(run(b.x), run(torch.zeros_like(b.x)))
    return out
