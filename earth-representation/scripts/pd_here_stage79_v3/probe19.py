"""Frozen v19 evaluation: apples-to-apples C2 Ridge probes, self-readout & counterfactual swap."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

from .batch import bundle
from .data import DEST, REFERENCES, Inputs, matched, params, save, sha, transform
from .evaluation import RIDGE_ALPHAS, _fit_ridge, _site_mse, load_encoder
from .geometry import eligible
from .probe18 import candidates, center, metrics
from .support19 import legal, support
from .xjepa import Joint19, make_pair, spatial_variance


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
        b = bundle(d, [(a, [])], REFERENCES, None, cross=False)
        h = enc(b, True)[0][2][0]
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
                canvas_x.view(len(v.bands), 14, 16, 14, 16).sum((2, 4)).flatten(1)[:, keep]
                / cell_q[keep]
            ).T  # [M, B]
            b = bundle(d, [(obs_id, [])], REFERENCES, None, cross=False)
            h = enc(b, True)[0][2][0][keep].cpu()  # [M, 512]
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
                names = list(getattr(v, "band_names", ()))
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
        for split_name, tr_rows in (("train327_to_h1", train327[name]), ("fit64_to_h1", fit64[name])):
            sub = dict(fit_sites=len({r[0] for r in tr_rows}))
            for col, label in ((1, "C2"), (2, "raw10_linear"), (5, "raw10_poly2_log")):
                preds, alpha = fit_ridge_split(tr_rows, val_h1[name], col)
                sub[label] = dict(metrics(preds), alpha=alpha)
            item[split_name] = sub
        cross[name] = item
        c2 = item["train327_to_h1"]["C2"]
        print(
            f"[v19-probe] {name} train327->h1 sites={c2['sites']} within_r2={c2['within_r2']:.4f} r={c2['r']:.4f}",
            flush=True,
        )

    self_readout = {}
    for payload in ("S1_SAR", "S2_MSI"):
        rows_map = extract_self_grid(d, d.m["h1"], payload, enc)
        for name, rows in rows_map.items():
            self_readout[name] = eval_cv4(rows, 1)
            print(
                f"[v19-probe] {name} sites={self_readout[name]['sites']} within_r2={self_readout[name]['within_r2']:.4f}",
                flush=True,
            )

    report = dict(
        version=19,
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
    assert ck.get("version") == 19 and ck["config"]["pair_mode"] == "j_xjepa"
    net = Joint19(False, "phys", "base", "single").cuda().eval()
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
                edges.append((site, a, b, f"{x['payload']}->{y['payload']}", y["payload"]))
    assert len(edges) >= 4, f"Too few h1 cross-payload edges: {len(edges)}"

    # Process in deterministic chunks of 20 so every chunk has diverse target payloads to swap.
    # Shuffle deterministically across sites first so chunks mix directions.
    rng = np.random.default_rng(73)
    perm = rng.permutation(len(edges)).tolist()
    ordered = [edges[i] for i in perm]

    by_site = defaultdict(lambda: defaultdict(list))
    by_dir = defaultdict(lambda: defaultdict(list))
    max_teacher_diff = 0.0
    for start in range(0, len(ordered), 20):
        chunk = ordered[start : start + 20]
        if len(chunk) < 2:
            continue
        pairs = [(a, b) for _, a, b, _, _ in chunk]
        pair = make_pair(d, pairs, "cuda")
        # Build deterministic derangement preferring a different target payload.
        dst_pays = [row[4] for row in chunk]
        n = len(chunk)
        swap_idx = []
        for idx in range(n):
            alt = [j for j in range(n) if dst_pays[j] != dst_pays[idx]]
            if alt:
                swap_idx.append(alt[idx % len(alt)])
            else:
                swap_idx.append((idx + 1) % n)
        ix_t = torch.tensor(swap_idx, device="cuda", dtype=torch.long)

        diag_m, diag_s = [], []
        loss_m = net.pair_loss(pair, diagnostic=diag_m).cpu().numpy()
        loss_s = (
            net.pair_loss(
                pair,
                diagnostic=diag_s,
                swap=lambda t, rel, ix=ix_t: (t[ix], rel[ix]),
            )
            .cpu()
            .numpy()
        )
        # Per-pair centered cosine for matched vs swapped.
        def per_pair_cos(diag):
            p2 = torch.zeros(n, device="cuda")
            t2 = torch.zeros(n, device="cuda")
            dot = torch.zeros(n, device="cuda")
            for _, _, pi, ix, a, z in diag:
                p2.index_add_(0, ix, a.square().mean(-1) * pi)
                t2.index_add_(0, ix, z.square().mean(-1) * pi)
                dot.index_add_(0, ix, (a * z).mean(-1) * pi)
            return (dot / (p2.sqrt() * t2.sqrt()).clamp_min(1e-12)).cpu().numpy()

        for (_, y0, _, _, _, z0), (_, y1, _, _, _, z1) in zip(
            diag_m, diag_s, strict=True
        ):
            max_teacher_diff = max(
                max_teacher_diff,
                float((y0 - y1).abs().max()),
                float((z0 - z1).abs().max()),
            )
        cos_m = per_pair_cos(diag_m)
        cos_s = per_pair_cos(diag_s)
        for k, (site, _, _, dkey, _) in enumerate(chunk):
            rec = (
                float(loss_m[k]),
                float(loss_s[k]),
                float(cos_m[k]),
                float(cos_s[k]),
                int(dst_pays[swap_idx[k]] != dst_pays[k]),
            )
            by_site[site]["rows"].append(rec)
            by_dir[dkey]["rows"].append(rec)

    assert max_teacher_diff == 0.0
    sites = sorted(by_site)
    mat = np.array(
        [np.mean(by_site[s]["rows"], axis=0) for s in sites], dtype=np.float64
    )  # [S, 5]: lm, ls, cm, cs, diff_payload_rate
    delta_loss = mat[:, 1] - mat[:, 0]
    delta_cos = mat[:, 2] - mat[:, 3]
    boot = np.random.default_rng(73).integers(len(sites), size=(2000, len(sites)))
    dl_ci = np.quantile(delta_loss[boot].mean(1), [0.025, 0.975]).tolist()
    dc_ci = np.quantile(delta_cos[boot].mean(1), [0.025, 0.975]).tolist()

    per_dir = {}
    for dkey, bucket in sorted(by_dir.items()):
        arr = np.array(bucket["rows"], dtype=np.float64)
        per_dir[dkey] = dict(
            edges=len(arr),
            loss_matched=float(arr[:, 0].mean()),
            loss_swapped=float(arr[:, 1].mean()),
            delta_loss=float((arr[:, 1] - arr[:, 0]).mean()),
            cos_matched=float(arr[:, 2].mean()),
            cos_swapped=float(arr[:, 3].mean()),
            delta_cos=float((arr[:, 2] - arr[:, 3]).mean()),
            diff_payload_rate=float(arr[:, 4].mean()),
        )

    report = dict(
        version=19,
        ckpt=str(ckpt),
        sha=sha(ckpt),
        step=ck.get("step"),
        sites=len(sites),
        edges=sum(len(by_site[s]["rows"]) for s in sites),
        teacher_swap_diff=max_teacher_diff,
        loss_matched=float(mat[:, 0].mean()),
        loss_swapped=float(mat[:, 1].mean()),
        delta_loss=float(delta_loss.mean()),
        delta_loss_ci95=dl_ci,
        cos_matched=float(mat[:, 2].mean()),
        cos_swapped=float(mat[:, 3].mean()),
        delta_cos=float(delta_cos.mean()),
        delta_cos_ci95=dc_ci,
        diff_payload_swap_rate=float(mat[:, 4].mean()),
        per_direction=per_dir,
    )
    print(
        f"[v19-cond-swap] sites={report['sites']} edges={report['edges']} "
        f"loss {report['loss_matched']:.4f}->{report['loss_swapped']:.4f} (d={report['delta_loss']:+.4f}) "
        f"cos {report['cos_matched']:.4f}->{report['cos_swapped']:.4f} (d={report['delta_cos']:+.4f})",
        flush=True,
    )
    save(out, report)
    return report
