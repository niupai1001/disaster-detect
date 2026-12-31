"""Paired zero-update mechanism audit. Run after both signed base gates."""

import hashlib
import torch
from .gate import Inputs, DEST, BS, Model, allrows, bundle, panel, frozen, read, save
from .runtime import require_gate


def conflict(single, mean, diff, w0):
    g, m, d = [x.double().view(-1, 33, 128) for x in (single, mean, diff)]
    result = {}
    for name, cols in (
        ("all", slice(None)),
        ("pixel", slice(16)),
        ("missing", slice(16, 32)),
        ("bias", slice(32, 33)),
    ):
        a, b, c = (x[:, cols].flatten() for x in (g, m, d))
        err = (a - (b + c)).abs()
        norms = b.norm() * c.norm()
        result[name] = dict(
            max_abs=float(err.max()),
            relative_inf=float(err.max() / a.abs().max().clamp_min(1e-30)),
            max_relative_eps1e_12=float((err / a.abs().clamp_min(1e-12)).max()),
            mean_norm=float(b.norm()),
            diff_norm=float(c.norm()),
            w0_norm=float(w0.norm()) if name in ("pixel", "all") else 0.0,
            cosine=float(b.dot(c) / norms) if norms else None,
        )
    return result


def verify():
    torch.use_deterministic_algorithms(True)
    data = Inputs()
    data.use_ids = False
    stats, bad = frozen()
    rows = list(allrows(data, bad, 10))
    for i in range(len(rows) // BS):
        batch = bundle(
            data,
            rows[i * BS : (i + 1) * BS],
            stats,
            2750,
            cross=True,
            cross_latent=True,
        )
        if (
            batch.cross is not None
            and batch.latent is not None
            and all(len(x[-1]) for x in batch.latent.maps)
        ):
            break
    else:
        raise RuntimeError("No complete cross batch")
    report = dict(
        updates=0,
        seed=73,
        batch=batch.ids,
        batch_index=i,
        panels={},
        validation={},
        gradients={},
    )
    models, cards, hashes = [], [], []
    for mode in ("single", "dual"):
        folder = require_gate("phys", 73, "base", mode)
        cards.append(read(folder / "scorecard.json")["tasks"])
        torch.manual_seed(73)
        net = Model(True, "phys", "base", mode).cuda().eval()
        h = {
            k: hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
            for k, p in net.named_parameters()
        }
        assert {k: v for k, v in h.items() if not k.startswith("teacher.")} == read(
            folder / "preflight.json"
        )["initial"]
        hashes.append(h)
        models.append(net)
    assert all(hashes[1][k] == v for k, v in hashes[0].items())
    report.update(shared_sha256=hashes[0], shared=len(hashes[0]), mismatches=0)
    with torch.no_grad():
        for key in ("S2_MSI", "S1_SAR", "L8_TIRS"):
            b = panel(data, stats, bad, key)
            features = []
            for model in models:
                enc = model.encoder
                tok, desc = enc.tokens(b, True)
                features.append(
                    [tok, *enc.backbone_forward(tok, enc.condition(b, desc, True))]
                )
            gaps = [float((a - b).abs().max()) for a, b in zip(*features)]
            assert max(gaps) < 1e-6
            report["panels"][key] = dict(zip(("tok", "C0", "C1", "C2", "C3"), gaps))
    grads = []
    for net in models:
        net.train()
        torch.manual_seed(7903)
        losses = net(batch, 0.5, 0.5)
        e = net.encoder.entry
        ps = [e.generate.weight]
        if e.entry_mode == "dual":
            ps.extend([e.generate_mean.weight, e.w0])
        objectives = (
            losses["fine"] + 0.5 * losses["deep"],
            losses["cross_y"] + 0.5 * losses["cross_f"],
        )
        grads.append(
            [
                torch.autograd.grad(y, ps, retain_graph=j == 0)
                for j, y in enumerate(objectives)
            ]
        )
        del losses, objectives
    for i, key in enumerate(("fine+0.5deep", "cross_y+0.5cross_f")):
        d, m, w = grads[1][i]
        assert torch.isfinite(w).all() and w.norm() > 0
        r = conflict(grads[0][i][0], m, d, w)
        report["gradients"][key] = r
        assert r["all"]["max_abs"] < 1e-5
    for key in cards[0]:
        x, y = (c[key]["val_scores"] for c in cards)
        report["validation"][key] = dict(
            single=x, dual=y, max_abs=max(abs(i - j) for i, j in zip(x, y, strict=True))
        )
    report["identical_scores"] = all(
        t["max_abs"] == 0 for t in report["validation"].values()
    )
    save(DEST / "entry_equivalence.json", report)
    print(report["panels"], report["gradients"], report["validation"], flush=True)
    assert report["identical_scores"]
