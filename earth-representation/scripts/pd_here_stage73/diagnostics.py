"""Zero-backbone-update diagnostics. No test targets, retrieval or blind cohorts."""

import json

import torch
import torch.nn.functional as F
from pd_here_stage68.model import Encoder as Old68
from pd_here_stage72.model import Encoder as Old72
from pd_here_vnext.data import pack

from . import ROOT
from .batch import peers, prepare
from .entry import bound
from .model import Encoder


def legacy(stage):
    folder = "stage68_paired_phys_sub80" if stage == 68 else "stage72_full_sub80"
    path = ROOT / "training-runs/pd_here" / folder / "ema_last.pt"
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    net = (Old68 if stage == 68 else Old72)()
    net.load_state_dict(ck["model"])
    return net.eval().cuda()


def mados():
    folder = ROOT / "training-runs/pd_here/_pangaea_tier2_cache"
    data = torch.load(
        folder / "mados.pt", map_location="cpu", mmap=True, weights_only=False
    )
    ids = json.loads((folder / "splits_10pct_seed234.json").read_bytes())["mados"]
    channels = [
        data["meta"]["bands"].index(b)
        for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
    ]
    for split, ix in [
        ("train", ids),
        ("val", list(range(min(96, len(data["val"]["images"]))))),
    ]:
        for j in range(0, len(ix), 8):
            idx = ix[j : j + 8]
            x = (
                data[split]["images"][idx][:, channels].float().cuda()
                * data["meta"]["scale_to_reflectance"]
            )
            y = data[split]["targets"][idx].view(-1, 1, 240, 240).float().cuda()
            y = F.interpolate(y, size=56, mode="nearest")[:, 0].flatten(1).long()
            x = F.interpolate(x.clamp(0, 2), size=224, mode="bilinear")
            yield split, pack(x), y


@torch.no_grad()
def fit_entry(entry, old, p):
    def rows():
        for j in range(0, 32, 4):
            b = prepare(
                [peers(p, "s2_landsat", i)[0] for i in range(j, j + 4)], 0, full=True
            )
            yield b.x, b.visible, b.layouts, old.entry(b.x, b.visible, b.layouts)[0]

    entry.ridge(rows())


def erank(x):
    a = x.double() - x.double().mean(0)
    d = torch.linalg.eigvalsh(a.T @ a).clamp_min(0)
    p = d / d.sum().clamp_min(1e-18)
    return float((-torch.special.xlogy(p, p)).sum().exp())


def probe(train, val):
    x, y = train
    z, t = val
    mu = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    x = F.pad((x - mu) / scale, (0, 1), value=1).double()
    z = F.pad((z - mu) / scale, (0, 1), value=1).double()
    labels = F.one_hot(y, 15).double()
    gram = x.T @ x
    gram.diagonal().add_(0.001 * len(x))
    pred = (z @ torch.linalg.solve(gram, x.T @ labels)).argmax(1)
    hist = torch.bincount(t * 15 + pred, minlength=225).reshape(15, 15)
    den = hist.sum(1) + hist.sum(0) - hist.diag()
    return float((hist.diag() / den.clamp_min(1))[den > 0].mean() * 100)


@torch.no_grad()
def compare(p, s):
    bands = peers(p, "s2_landsat", 0)[0].bands
    old = legacy(68)
    torch.manual_seed(73)
    new = Encoder(True, s=s).cuda().eval()
    fit_entry(new.entry, old, p)
    result = {}
    for stage, model in [(68, old), (73, new), (72, legacy(72))]:
        for rescale in [False, True] if stage != 73 else [False]:
            bank = {"train": [], "val": []}
            ranks = []
            rms = []
            for split, x, y in mados():
                q = x.isfinite()
                layout = [bands] * len(x)
                if stage == 73:
                    h, c = model.tokens(x, q, layout)
                    z = model.stage(0, h, c, first=True)
                else:
                    h = model.entry(x, q, layout)[0].view(len(x), 56, 56, -1)
                    if rescale:
                        h = bound(h, h.new_zeros(())) if stage == 68 else h / 3.11
                    blk = model.layers[0].blocks[0]
                    blk.attn.radial = h.new_ones(len(x))
                    z = blk(h)
                h, z = h.flatten(1, 2), z.flatten(1, 2)
                valid = (y >= 0) & (y < 15)
                bank[split].append((h[valid], z[valid], y[valid]))
                if split == "val":
                    rms.append(h.square().mean())
                    dark = x.mean((2, 3)) < 0.08
                    ranks.extend(erank(f[d]) for f, d in zip(h, dark) if d.sum() >= 128)
            train, val = [
                [torch.cat(items) for items in zip(*a)] for a in bank.values()
            ]
            p0, p1 = [probe((train[j], train[2]), (val[j], val[2])) for j in range(2)]
            key = {68: "old_68", 72: "old_72", 73: "new_73_ridge"}[stage] + (
                "_scaled" if rescale else ""
            )
            result[key] = {
                "rms": float(torch.stack(rms).mean().sqrt()),
                "dark_rank": float(torch.tensor(ranks).median()),
                "dark_scenes": len(ranks),
                "entry_miou": p0,
                "block1_miou": p1,
                "gain_pp": p1 - p0,
                "train_tokens": len(train[2]),
                "val_tokens": len(val[2]),
            }
            print(key, result[key], flush=True)
            del bank, train, val
    result["gain_change_pp"] = (
        result["old_72_scaled"]["gain_pp"] - result["old_72"]["gain_pp"]
    )
    result["protocol"] = (
        "MADOS official 10% train ids, first 96 val scenes, nearest 56 labels, unweighted standardized closed-form ridge 1e-3 mIoU. Dark patch mean<.08 median scene covariance entropy rank. Stage72 fixed /3.11. Old full EMA vs new fresh 22K + ridge from 32 paired train sources. Not the historical probe protocol."
    )
    return result


@torch.no_grad()
def health(net, p, baseline):
    bands = peers(p, "s2_landsat", 0)[0].bands
    x = next(x for split, x, y in mados() if split == "val")
    q = x.isfinite()
    layout = [bands] * len(x)
    h, _ = net.tokens(x, q, layout)
    all_levels = net.pyramid(x, q, layout)[0]
    net.shallow = True
    shallow = net.pyramid(x, q, layout)[0]
    net.shallow = False
    assert all(torch.equal(a, b) for a, b in zip(all_levels[:2], shallow[:2])) and all(
        not z.count_nonzero() for z in shallow[2:]
    )
    old = baseline.pyramid(x, q, layout)[0]
    return {
        "rms": float(h.square().mean().sqrt()),
        "rank": erank(h.flatten(1, 2)[x.mean((2, 3)) < 0.08]),
        "spatial_variance_ratio_vs_68": [
            float(a.var(1).mean() / b.var(1).mean())
            for a, b in zip(all_levels[2:], old[2:])
        ],
    }
