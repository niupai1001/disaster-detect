"""Frozen v20 evaluation: apples-to-apples C2 Ridge probes, self-readout & counterfactual swap."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .batch import bundle
from .contrast20 import Joint20, pack
from .data import REFERENCES, Inputs, matched, params, save, sha, transform
from .evaluation import RIDGE_ALPHAS, _fit_ridge, _site_mse, load_encoder
from .probe18 import candidates, center, metrics
from .support19 import legal, support


def poly2_log_features(raw):
    """Degree-2 polynomial + log expansion of 10-band reflectance (75 dims)."""
    x = raw.double()
    logs = torch.log(x.clamp_min(1e-4))
    prods = []
    c = x.size(-1)
    for i in range(c):
        for j in range(i, c):
            prods.append(x[:, i : i + 1] * x[:, j : j + 1])
    return torch.cat([x, logs, *prods], dim=-1)


@torch.no_grad()
def extract_cross_sar(d, sites, enc):
    out = defaultdict(list)
    cands = list(candidates(d, sites, "S1_SAR"))
    features = extract32(d, [a for _, a, _, _ in cands], enc)
    for site, a, k, g in cands:
        src, v = d.get(a), d.get(k)
        src = replace(src, q=src.q.all(0).expand_as(src.q))
        v = replace(v, q=v.q.all(0).expand_as(v.q))
        cells = list(matched(src, v, src.q, g))
        if not cells:
            continue
        c = cells[0][1]
        w = c.weight.double()
        w /= w.sum()
        if c.size < 2 or float(1 / w.square().sum()) < 1.8:
            continue
        h = features[a].cuda()
        z = c.read(h.T.reshape(512, 14, 14)).cpu()
        raw = c.read(src.x, 0, True)
        poly = poly2_log_features(raw)
        y = torch.stack([item[-1] for item in cells], 1)
        cal = torch.tensor(params(v, v.q, REFERENCES))
        t = transform(y, *cal.unbind(-1))
        assert [band.rx_pol for band in v.bands] == ["V", "H"]
        targets = [
            ("VV", t[:, 0]),
            ("VH", t[:, 1]),
            (
                "VV_VH_dB",
                10 * torch.log10(y[:, 0].clamp_min(1e-10) / y[:, 1].clamp_min(1e-10)),
            ),
        ]
        for name, target in targets:
            out[name].append(
                (
                    site,
                    center(z, w),
                    center(raw, w),
                    center(target, w),
                    w,
                    center(poly, w),
                )
            )
    return out, len({s for s, *_ in cands})


@torch.no_grad()
def extract_self_grid(d, sites, payload, enc):
    """Fresh 14x14 C2 self-readout on held-out h1 scenes (same-modality retention check)."""
    out = defaultdict(list)
    features = extract32(
        d,
        [
            k
            for site in sites
            for k in d.m["by"].get(site, [])
            if d.obs[k]["payload"] == payload
        ],
        enc,
        skip_invalid=True,
    )
    for site in sorted(sites):
        for obs_id in d.m["by"].get(site, []):
            if d.obs[obs_id]["payload"] != payload:
                continue
            try:
                v = d.get(obs_id)
            except ValueError:
                continue
            q_all = v.q.all(0)
            if not q_all.any():
                continue
            # Aggregate pixels onto the 14x14 C2 grid using exact centered canvas geometry.
            n = v.n
            off = (224 - n) // 2
            canvas_x = torch.zeros((len(v.bands), 224, 224), dtype=torch.float64)
            canvas_q = torch.zeros((224, 224), dtype=torch.float64)
            canvas_x[:, off : off + n, off : off + n] = v.x.double() * q_all.double()
            canvas_q[off : off + n, off : off + n] = q_all.double()
            cell_q = canvas_q.view(14, 16, 14, 16).sum((1, 3)).flatten()
            keep = cell_q >= 128.0  # >= 50% of 16x16 cell valid
            if int(keep.sum()) < 4:
                continue
            w = cell_q[keep]
            w = w / w.sum()
            if float(1.0 / w.square().sum()) < 4.0:
                continue
            cell_x = (
                canvas_x.view(len(v.bands), 14, 16, 14, 16)
                .sum((2, 4))
                .flatten(1)[:, keep]
                / cell_q[keep]
            ).T  # [M, B]
            h = features[obs_id][keep]  # [M, 512]
            cal = torch.tensor(params(v, v.q, REFERENCES), dtype=torch.float64)
            t = transform(cell_x, *cal.unbind(-1))
            if payload == "S1_SAR":
                assert [band.rx_pol for band in v.bands] == ["V", "H"]
                targets = [
                    ("S1_self_VV", t[:, 0]),
                    ("S1_self_VH", t[:, 1]),
                    (
                        "S1_self_VV_VH_dB",
                        10
                        * torch.log10(
                            cell_x[:, 0].clamp_min(1e-10)
                            / cell_x[:, 1].clamp_min(1e-10)
                        ),
                    ),
                ]
            else:
                names = [s.replace("B0", "B") for s in v.band_names]
                if not {"B4", "B8", "B11", "B12"} <= set(names):
                    continue
                i4, i8, i11, i12 = [names.index(k) for k in ("B4", "B8", "B11", "B12")]
                targets = [
                    ("S2_self_B4", t[:, i4]),
                    ("S2_self_B8", t[:, i8]),
                    ("S2_self_B11", t[:, i11]),
                    ("S2_self_B12", t[:, i12]),
                    ("S2_self_B8_minus_B4", t[:, i8] - t[:, i4]),
                ]
            for name, target in targets:
                out[name].append(
                    (site, center(h, w), center(cell_x, w), center(target, w), w, None)
                )
            break  # 1 scene per site to keep site weights uniform
    return out


def fit_ridge_split(train, test, col):
    sites = sorted({r[0] for r in train})
    assert set(sites).isdisjoint(r[0] for r in test)
    errors = []
    for alpha in RIDGE_ALPHAS:
        e = []
        for i in range(4):
            val = set(sites[i::4])
            t = [r for r in train if r[0] not in val]
            e.append(
                _site_mse(
                    [r for r in train if r[0] in val], col, *_fit_ridge(t, col, alpha)
                )
            )
        errors.append(np.mean(e))
    alpha = RIDGE_ALPHAS[int(np.argmin(errors))]
    norm, beta, mu, sd = _fit_ridge(train, col, alpha)
    return [(r, norm(r[col]) @ beta * sd + mu) for r in test], float(alpha)


def eval_cv4(rows, col):
    sites = sorted({r[0] for r in rows})
    preds, alphas = [], []
    for i in range(4):
        va_sites = set(sites[i::4])
        tr = [r for r in rows if r[0] not in va_sites]
        va = [r for r in rows if r[0] in va_sites]
        p, a = fit_ridge_split(tr, va, col)
        preds.extend(p)
        alphas.append(a)
    return dict(metrics(preds), alphas=alphas)


def run_probe(ckpt: Path, out: Path):
    enc, ck = load_encoder(ckpt)
    d = Inputs()
    train327, n_tr = extract_cross_sar(d, d.m["train"], enc)
    fit64, n_fit = extract_cross_sar(d, d.m["fit"], enc)
    val_h1, n_h1 = extract_cross_sar(d, d.m["h1"], enc)
    assert set(val_h1) == {"VV", "VH", "VV_VH_dB"}

    cross = {}
    for name in ("VV", "VH", "VV_VH_dB"):
        item = {}
        for split_name, tr_rows in (
            ("train327_to_h1", train327[name]),
            ("fit64_to_h1", fit64[name]),
        ):
            sub = dict(fit_sites=len({r[0] for r in tr_rows}))
            for col, label in ((1, "C2"), (2, "raw10_linear"), (5, "raw10_poly2_log")):
                preds, alpha = fit_ridge_split(tr_rows, val_h1[name], col)
                sub[label] = dict(metrics(preds), alpha=alpha)
            item[split_name] = sub
        cross[name] = item
        c2 = item["train327_to_h1"]["C2"]
        print(
            f"[v20-probe] {name} train327->h1 sites={c2['sites']} within_r2={c2['within_r2']:.4f} r={c2['r']:.4f}",
            flush=True,
        )

    self_readout = {}
    for payload in ("S1_SAR", "S2_MSI"):
        rows_map = extract_self_grid(d, d.m["h1"], payload, enc)
        for name, rows in rows_map.items():
            self_readout[name] = eval_cv4(rows, 1)
            print(
                f"[v20-probe] {name} sites={self_readout[name]['sites']} within_r2={self_readout[name]['within_r2']:.4f}",
                flush=True,
            )

    assert "S2_self_B4" in self_readout and "S1_self_VV" in self_readout
    report = dict(
        version=20,
        ckpt=str(ckpt),
        sha=sha(ckpt),
        step=ck.get("step"),
        candidates=dict(train=n_tr, fit=n_fit, h1=n_h1),
        cross_sar=cross,
        self_readout_h1=self_readout,
    )
    save(out, report)
    return report


@torch.no_grad()
def run_cond_swap(ckpt: Path, out: Path):
    """Zero-training counterfactual target physical-condition swap on held-out h1 edges."""
    torch.use_deterministic_algorithms(True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert ck.get("version") == 20 and ck["config"]["pair_mode"] == "route_a"
    net = Joint20("route_a", False).cuda().eval()
    net.load_state_dict(ck["net"], strict=True)
    d = Inputs()
    edges = []
    for site in sorted(d.m["h1"]):
        views = {}
        for a, b, ok, _, _ in d.m["edges"].get(site, []):
            if not ok:
                continue
            x, y = d.obs[a], d.obs[b]
            if not legal(x, y):
                continue
            try:
                for i in (a, b):
                    if i not in views:
                        views[i] = d.get(i)
            except ValueError:
                continue
            first = a < b
            m = support(views[a], views[b]) if first else support(views[b], views[a])
            if m is not None:
                edges.append(
                    (site, a, b, f"{x['payload']}->{y['payload']}", y["payload"])
                )
    assert len(edges) >= 4
    net.queue.restore(ck["fifo"], "cuda")
    # Round-robin payloads. Only retain batches that admit a target derangement.
    groups = defaultdict(list)
    for e in edges:
        groups[e[4]].append(e)
    rows = []
    diff = 0.0
    while sum(map(bool, groups.values())) > 1:
        batch = []
        for _ in range(10):
            avail = sorted((v for v in groups.values() if v), key=len, reverse=True)
            if len(avail) < 2:
                break
            batch.extend([avail[0].pop(), avail[1].pop()])
        b = pack(d, [(e[1], e[2]) for e in batch], "cuda", directed=True)
        proof, matched, swapped = swap_stats(net, b, [i ^ 1 for i in range(len(batch))])
        diff = max(diff, proof["candidate_diff"])
        for edge, a, z in zip(batch, matched, swapped):
            rows.append(dict(site=edge[0], direction=edge[3], matched=a, swapped=z))

    def summary(rows):
        by = defaultdict(list)
        for r in rows:
            by[r["site"]].append([r["matched"], r["swapped"]])
        x = np.stack([np.mean(v, axis=0) for v in by.values()])
        rng = np.random.default_rng(73)
        delta = x[:, 1] - x[:, 0]
        boot = np.stack(
            [delta[rng.integers(len(x), size=len(x))].mean(0) for _ in range(2000)]
        )
        return dict(
            sites=len(x),
            edges=len(rows),
            matched=x[:, 0].mean(0).tolist(),
            swapped=x[:, 1].mean(0).tolist(),
            delta_ci95=np.percentile(boot, [2.5, 97.5], axis=0).tolist(),
        )

    report = dict(
        version=20,
        sha=sha(ckpt),
        metrics=["loss", "top1", "cos"],
        candidate_diff=diff,
        unmatched=len(edges) - len(rows),
        overall=summary(rows),
        directions={
            k: summary([r for r in rows if r["direction"] == k])
            for k in sorted({r["direction"] for r in rows})
        },
        rows=rows,
    )
    save(out, report)
    return report


@torch.no_grad()
def swap_stats(net, b, perm):
    def run(swap):
        out = []
        losses = net.pair_loss(b, diagnostic=out, swap=swap)
        stats = []
        for loss, (q, k, bank, pi) in zip(losses, out):
            scores = q @ k.T
            top = scores if bank is None else torch.cat([scores, q @ bank.T], 1)
            stats.append(
                [
                    float(loss),
                    float(
                        pi
                        @ (
                            top.argmax(1) == torch.arange(len(q), device=q.device)
                        ).float()
                    ),
                    float(pi @ scores.diag()),
                ]
            )
        return out, stats

    a, x = run(None)
    z, y = run(perm)

    def err(i):
        return max(
            [float((u[i] - w[i]).abs().max()) for u, w in zip(a, z) if u[i] is not None]
            or [0.0]
        )

    proof = dict(
        query_diff=err(0),
        target_diff=err(1),
        bank_diff=err(2),
        candidate_diff=max(err(1), err(2)),
    )
    assert proof["candidate_diff"] == 0 and proof["query_diff"] > 0
    return proof, x, y


@torch.no_grad()
def extract32(d, ids, enc, bs=32, skip_invalid=False):
    groups = defaultdict(list)
    out = {}
    for k in dict.fromkeys(ids):
        try:
            x = d.get(k)
        except ValueError:
            if skip_invalid:
                continue
            raise
        groups[len(x.bands)].append(k)
    for group in groups.values():
        for i in range(0, len(group), bs):
            keys = group[i : i + bs]
            b = bundle(d, [(k, []) for k in keys], REFERENCES, None, cross=False)
            if bs == 1:
                h = enc(b, True)[0][2].cpu()
            else:
                # Preserve BS1 GEMM and attention reductions. Batch IO, replay
                # independent lanes on-device and transfer the whole block once.
                from types import SimpleNamespace

                def lane(i):
                    return [t[i : i + 1] for t in (b.x, b.qa, b.scale, *b.raw)]

                if i == 0:
                    buffers = [t.clone() for t in lane(0)]
                    one = SimpleNamespace(
                        x=buffers[0],
                        qa=buffers[1],
                        scale=buffers[2],
                        raw=tuple(buffers[3:]),
                    )
                    tokens = enc.tokens(one, True)[0]
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            enc.backbone_forward(tokens)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        result = enc.backbone_forward(tokens)[2]
                block = []
                for j in range(len(keys)):
                    for dst, src in zip(buffers, lane(j)):
                        dst.copy_(src)
                    tokens.copy_(enc.tokens(one, True)[0])
                    graph.replay()
                    block.append(result.clone())
                h = torch.cat(block).cpu()
            out.update(zip(keys, h, strict=True))
    return out
