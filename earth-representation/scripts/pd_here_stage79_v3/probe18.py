"""Split-restricted, station-weighted, frozen C2 probes. No model updates."""

from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .calibration import CAL, META, ROOT17, digest, reference
from .data import Inputs, REFERENCES, read, save, transform, params
from .model import FrozenReadout
from .physics import physical
from .geometry import eligible
from .batch import bundle
from .evaluation import load_encoder, _fit_ridge, _site_mse, RIDGE_ALPHAS
from .data import matched
from dataclasses import replace


def allowed(src, dst):
    return src == "S2_MSI" and dst in ("SLSTR_LST", "S1_SAR")


def candidates(d, sites, pay):
    if not allowed("S2_MSI", pay):
        raise ValueError("Unapproved probe target")
    for s in sites:
        for a, b, ok, g, _ in d.m["edges"].get(s, []):
            x, y = d.obs[a], d.obs[b]
            if (
                ok
                and allowed(x["payload"], y["payload"])
                and y["payload"] == pay
                and eligible(x, y)
            ):
                yield s, a, b, g


def center(x, w):
    return x.double() - w.double() @ x.double()


@torch.no_grad()
def extract(d, sites, pay, enc, ref):
    out = defaultdict(list)
    candidates18 = list(candidates(d, sites, pay))
    for site, a, k, g in candidates18:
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
        desc = ref.operator(physical([v], [d.obs[k]], "cuda"))[0]
        direct = z @ (ref.matrix.mean(0) @ desc.T).cpu()
        y = torch.stack([a[-1] for a in cells], 1)
        cal = torch.tensor(params(v, v.q, REFERENCES))
        t = transform(y, *cal.unbind(-1))

        def put(name, target, pred):
            out[name].append(
                (
                    site,
                    center(z, w),
                    center(raw, w),
                    center(target, w),
                    w,
                    center(pred, w),
                )
            )

        if pay == "S1_SAR":
            assert [b.rx_pol for b in v.bands] == ["V", "H"]
            for j, name in enumerate(["VV", "VH"]):
                put(name, t[:, j], direct[:, j])
            # Physical polarization ratio. Fixed direction is a differential
            # log-power approximation, without access to target scene means.
            put(
                "VV_VH_dB",
                10 * torch.log10(y[:, 0].clamp_min(1e-10) / y[:, 1].clamp_min(1e-10)),
                10 / np.log(10) * (direct[:, 0] - direct[:, 1]),
            )
        else:
            put("SLSTR_LST", t[:, 0], direct[:, 0])
    return out, len({s for s, *_ in candidates18})


def fit(train, test, col):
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
    return [(r, norm(r[col]) @ beta * sd + mu) for r in test], alpha


def metrics(pairs):
    by = defaultdict(list)
    for r, p in pairs:
        y, w = r[3], r[4]
        p = center(p, w)
        by[r[0]].append([float(w @ a) for a in (y * y, p * p, y * p, (y - p) ** 2)])
    moments = np.stack([np.mean(by[s], 0) for s in sorted(by)])

    def score(m):
        a, b, c, e = m.T
        return np.stack([1 - e / a, c / np.sqrt(a * b)], -1)

    boot = np.random.default_rng(73).integers(len(by), size=(2000, len(by)))
    ci = np.quantile(score(moments[boot].mean(1)), [0.025, 0.975], axis=0)
    r2, r = score(moments.mean(0))
    return dict(
        within_r2=r2,
        r=r,
        ci95_r2=ci[:, 0].tolist(),
        ci95_r=ci[:, 1].tolist(),
        sites=len(by),
        cells=sum(len(r[4]) for r, p in pairs),
        target_variance=moments[:, 0].mean(),
        site_moments=dict(zip(sorted(by), moments.tolist())),
    )


def run(ckpt, calibration, out):
    meta = read(META)
    assert digest(calibration) == meta["calibration_sha"]
    state = torch.load(calibration, weights_only=True, map_location="cpu")
    ref = FrozenReadout(state).cuda()
    enc = (
        reference(ckpt)
        if ckpt.resolve().parent == ROOT17.resolve()
        else load_encoder(ckpt)[0]
    )
    d = Inputs()
    train, n = extract(d, d.m["fit"], "S1_SAR", enc, ref)
    val, k = extract(d, d.m["h1"], "S1_SAR", enc, ref)
    internal, t = extract(d, state["internal_slstr_holdout"], "SLSTR_LST", enc, ref)
    report = dict(
        version=18,
        ckpt=str(ckpt),
        sha=digest(ckpt),
        calibration=meta["calibration_sha"],
        fit_candidates=n,
        h1_candidates=k,
        internal_candidates=t,
        space="transformed physical values; VV_VH_dB physical, direct ratio log-power approximation; direct uses mean B_A/B_B",
        internal_cross_holdout_note="v17 may have seen these sites; not geographically independent",
    )
    assert set(val) == {"VV", "VH", "VV_VH_dB"} and internal
    for name, rows in {**val, **internal}.items():
        item = dict(fixed=metrics([(r, r[5]) for r in rows]))
        if name in val:
            splits = [(train[name], rows)]
            item["fit_sites"] = len({r[0] for r in train[name]})
        else:
            groups = sorted({r[0] for r in rows})
            splits = [
                (
                    [r for r in rows if r[0] not in groups[i::4]],
                    [r for r in rows if r[0] in groups[i::4]],
                )
                for i in range(4)
            ]
        for col, label in [(1, "C2"), (2, "raw")]:
            preds, alphas = zip(*(fit(tr, va, col) for tr, va in splits))
            item[label] = dict(metrics(sum(preds, [])), alphas=alphas)
        report[name] = item
        print(
            name,
            item["C2"]["sites"],
            item["C2"]["within_r2"],
            item["C2"]["r"],
            flush=True,
        )
    save(out, report)
