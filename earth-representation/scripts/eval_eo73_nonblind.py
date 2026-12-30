"""Stage73 EO V2. Frozen EMA. Stage74 nonblind protocols, native readouts only."""

from __future__ import annotations
import os, sys, time, json, hashlib, gc, random
from pathlib import Path
from unittest.mock import patch
import eval_pd_here_stage74 as ref
import torch
import torch.nn.functional as F
import numpy as np
from eo_unified_prediction_v1.encoder import load
from pd_here_stage73.diagnostics import mados, probe, erank
from pd_here_stage73.batch import panel, peers

root = ref.ROOT / "outputs/eo_unified_prediction_v2/s73_eo_v2_dev16_seed73"
out = root / "nonblind"


def sha(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def unpack(t):
    return (
        t.view(len(t), 56, 56, -1, 4, 4)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(len(t), -1, 224, 224)
    )


class Frozen:
    device = "cuda"
    extract_maps = ref.FastEncoder74.extract_maps

    def __init__(self, net):
        self.enc = net.requires_grad_(False).eval()

    @torch.no_grad()
    def encode_images(self, x_nchw, bands, dx, dy, depth=4, qa_nchw=None):
        x = x_nchw.cuda().float()
        q = x.isfinite()
        if qa_nchw is not None:
            q = q & qa_nchw.cuda().bool()
        pad = (0, 224 - x.shape[-1], 0, 224 - x.shape[-2])
        assert min(pad) >= 0
        x, q = F.pad(x.masked_fill(~q, 0), pad), F.pad(q, pad)
        bands = ref._wrap_optical(bands)
        assert len(bands) == x.shape[1]
        levels = []
        for xx, qq in zip(x.split(16), q.split(16)):
            mask = qq.flatten(1).any(1)
            if not mask.any():
                levels.append(
                    [
                        x.new_zeros(len(xx), (56 >> i) ** 2, 128 << i)
                        for i in range(depth)
                    ]
                )
                continue
            n = int(mask.sum())
            feats = self.enc(
                xx[mask], qq[mask], [bands] * n, [(float(dx), float(dy))] * n
            )[0]
            row = []
            for f in feats[:depth]:
                z = x.new_zeros(len(xx), f.size(1), *f.shape[2:])
                z[mask] = f
                row.append(z.flatten(2).transpose(1, 2))
            levels.append(row)
        return [torch.cat(v) for v in zip(*levels)], None


@torch.no_grad()
def geometry(fast, p):
    enc = fast.enc
    bands = peers(p, "s2_landsat", 0)[0].bands
    bank = {"train": [], "val": []}
    ranks, rms = [], []
    for split, x, y in mados():
        xx = unpack(x)
        q = xx.isfinite()
        n = len(x)
        ps = enc.descriptor([bands] * n, [10.0] * n)
        one = xx.new_ones(n, len(bands))
        h = enc.entry(
            xx, q, q.flatten(2).any(2), torch.zeros_like(q), ps, one, one * 0, one * 0.1
        )[0]
        z = enc.layers[0].blocks[0](h)
        assert torch.isfinite(z).all()
        valid = (y >= 0) & (y < 15)
        bank[split].append(
            (h.flatten(1, 2)[valid].cpu(), z.flatten(1, 2)[valid].cpu(), y[valid].cpu())
        )
        if split == "val":
            rms.append(h.square().mean())
            dark = x.mean((2, 3)) < 0.08
            ranks.extend(
                erank(f[d]) for f, d in zip(h.flatten(1, 2), dark) if d.sum() >= 128
            )
    tr, va = (
        [torch.cat(items).cuda() for items in zip(*bank[k])] for k in ["train", "val"]
    )
    a, b = [probe((tr[j], tr[2]), (va[j], va[2])) for j in range(2)]
    return dict(
        entry_miou=a,
        block1_miou=b,
        gain_pp=b - a,
        rms=float(torch.stack(rms).mean().sqrt()),
        dark_rank=float(torch.tensor(ranks).median()),
        dark_scenes=len(ranks),
    )


from eval_pd_here_stage74 import _train_multiseed_linear, _eval_logits_k


def run_fewband_fast(fast_enc: FastEncoder74, ev68):
    t0 = time.perf_counter()
    device = fast_enc.device
    rows, img_post, targets, valid_post = ev68.db1.load_sen12_official_single()
    bands10 = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
    subsets = {
        "3b_no_nir_visre": (("B02", "B03", "B05"), [0, 1, 3]),
        "3b_no_nir_swir": (("B02", "B04", "B11"), [0, 2, 8]),
        "3b_with_nir": (("B03", "B04", "B08"), [1, 2, 6]),
        "4b_with_nir": (("B02", "B03", "B04", "B08"), [0, 1, 2, 6]),
        "4b_no_nir_swir": (("B02", "B03", "B04", "B11"), [0, 1, 2, 8]),
    }
    for nm, (bn, _) in subsets.items():
        assert set(bn) != {"B02", "B03", "B04"}, f"Forbidden exact RGB: {nm}"

    idx_tr = torch.tensor(
        [i for i, r in enumerate(rows) if r["split"] == "train"], device=device
    )
    idx_va = torch.tensor(
        [i for i, r in enumerate(rows) if r["split"] == "val"], device=device
    )
    idx_te = torch.tensor(
        [i for i, r in enumerate(rows) if r["split"] == "test"], device=device
    )
    y_all = torch.where(valid_post, targets, torch.full_like(targets, -1)).to(
        device, dtype=torch.long
    )

    def extract_bank(bnames, imgs):
        specs = tuple(
            ev68.ea.bench.sen12_specs()[ev68.ea.bench.BANDS.index(b)] for b in bnames
        )
        chunks = [[] for _ in range(4)]
        for i in range(0, len(imgs), 64):
            xb = imgs[i : i + 64]
            qb = valid_post[i : i + 64, None].expand_as(xb)
            maps = fast_enc.extract_maps(xb, specs, 10.0, 10.0, qa_nchw=qb)
            for li, f in enumerate(maps):
                chunks[li].append(f.to("cpu", dtype=torch.bfloat16))
        return [torch.cat(c, 0).pin_memory() for c in chunks]

    bank10 = extract_bank(bands10, img_post)
    ch = [128, 256, 512, 1024]
    seeds = (1234, 2025, 3037)
    head10 = _train_multiseed_linear(
        bank10, y_all, idx_tr, idx_va, ch, seeds, ev68, epochs=40, device=device
    )
    with torch.no_grad():
        lgs, gts = [], []
        for ids in idx_te.cpu().split(64):
            lgs.append(head10([f[ids].to(device).float() for f in bank10], (128, 128)))
            gts.append(y_all[ids.to(device)])
        base10_fg = _eval_logits_k(lgs, gts, 0.0, ev68.bv)
    mean10 = sum(base10_fg) / 3
    print("10band", base10_fg, flush=True)
    out = {
        "ten_band_linear_3seed": {
            "mean_fg_iou": round(mean10, 3),
            "per_seed": base10_fg,
        },
        "subsets": {},
    }

    thresh_grid = np.linspace(-3.0, 3.0, 61)
    te_cpu, va_cpu = idx_te.cpu(), idx_va.cpu()

    for name, (bnames, bidx) in subsets.items():
        bank_sub = extract_bank(bnames, img_post[:, bidx])
        drift = {}
        for lv in range(4):
            a = bank10[lv][te_cpu].float()
            b = bank_sub[lv][te_cpu].float()
            drift[f"C{lv}"] = {
                "cos": round(float(F.cosine_similarity(a, b, dim=1).mean()), 4),
                "norm_ratio": round(
                    float(b.norm(dim=1).mean() / a.norm(dim=1).mean().clamp_min(1e-6)),
                    4,
                ),
            }
        with torch.no_grad():
            va_lgs, va_gts, te_lgs, te_gts = [], [], [], []
            for ids in va_cpu.split(64):
                va_lgs.append(
                    head10([f[ids].to(device).float() for f in bank_sub], (128, 128))
                )
                va_gts.append(y_all[ids.to(device)])
            for ids in te_cpu.split(64):
                te_lgs.append(
                    head10([f[ids].to(device).float() for f in bank_sub], (128, 128))
                )
                te_gts.append(y_all[ids.to(device)])
            zs_raw = _eval_logits_k(te_lgs, te_gts, 0.0, ev68.bv)
            best_t = [0.0] * 3
            best_v = [-1.0] * 3
            for th in thresh_grid:
                vs = _eval_logits_k(va_lgs, va_gts, float(th), ev68.bv)
                for s, v in enumerate(vs):
                    if v > best_v[s]:
                        best_v[s], best_t[s] = v, float(th)
            zs_sw = [
                _eval_logits_k(
                    [lg[s : s + 1] for lg in te_lgs], te_gts, best_t[s], ev68.bv
                )[0]
                for s in range(3)
            ]
        head_sub = _train_multiseed_linear(
            bank_sub, y_all, idx_tr, idx_va, ch, seeds, ev68, epochs=40, device=device
        )
        with torch.no_grad():
            rlgs, rgts = [], []
            for ids in te_cpu.split(64):
                rlgs.append(
                    head_sub([f[ids].to(device).float() for f in bank_sub], (128, 128))
                )
                rgts.append(y_all[ids.to(device)])
            refit_fg = _eval_logits_k(rlgs, rgts, 0.0, ev68.bv)
        zm, sm, rm = sum(zs_raw) / 3, sum(zs_sw) / 3, sum(refit_fg) / 3
        out["subsets"][name] = {
            "bands": list(bnames),
            "drift": drift,
            "zs_raw_fg": round(zm, 3),
            "zs_raw_ret": round(100.0 * zm / mean10, 2),
            "zs_sweep_fg": round(sm, 3),
            "zs_sweep_ret": round(100.0 * sm / mean10, 2),
            "refit_fg": round(rm, 3),
            "refit_ret": round(100.0 * rm / mean10, 2),
        }
        del bank_sub, head_sub
        torch.cuda.empty_cache()
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


@torch.no_grad()
def run_nonblind_retrieval_fast(fast_enc: FastEncoder74, ev68):
    t0 = time.perf_counter()
    s65 = ev68.s65_eval
    specs = ev68.ev._build_sensor_specs()

    out = {}
    for name in ("s2_landsat_300", "s2_venus_300"):
        assert "spot" not in name and "enmap" not in name
        raw = torch.load(
            ev68.ev.CACHE_DIR / (name + ".pt"),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        d = s65.cache_view(name, raw, True)
        spacings = d["spacing_xy_m"].tolist()

        def encode(side, d=d, spacings=spacings):
            tail = "_128" if side + "_x_128" in d else ""
            x_all, q_all = d[side + "_x" + tail], d[side + "_qa" + tail]
            bands = specs[d[side + "_sensor"]]
            outs = []
            # Group contiguous/same-spacing chunks (all pairs share spacing within pool or batch cleanly)
            assert len(x_all) == 300 and len(set(map(tuple, spacings))) == 1, (
                name,
                len(x_all),
                len(set(map(tuple, spacings))),
            )
            dx, dy = spacings[0]
            for i in range(0, len(x_all), 64):
                xb = x_all[i : i + 64].to(
                    fast_enc.device, dtype=torch.float32, non_blocking=True
                )
                qb = q_all[i : i + 64].to(
                    fast_enc.device, dtype=torch.bool, non_blocking=True
                )
                if tail and xb.shape[-2:] != (224, 224):
                    xb = F.interpolate(
                        xb, size=(224, 224), mode="bilinear", align_corners=False
                    )
                    qb = (
                        F.interpolate(qb.float(), size=(224, 224), mode="nearest") > 0.5
                    )
                lv, _ = fast_enc.encode_images(xb, bands, dx, dy, depth=3, qa_nchw=qb)
                outs.append(lv[2].float().cpu())
            return torch.cat(outs, 0), s65._indep_pool_mask(q_all, bool(tail))

        a, ma = encode("src")
        b, mb = encode("tgt")
        for mname, fa, fb in (("native", a, b),):
            x, y = s65._scene_mean(fa, ma), s65._scene_mean(fb, mb)
            res = {
                **s65._three_way_global(x, y),
                "src": s65.cone(x),
                "tgt": s65.cone(y),
                "spatial_top1": s65._spatial_ret(fa, fb, ma & mb),
            }
            out[f"{name}__{mname}"] = res
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def run_sar_thermal_fast(fast_enc: FastEncoder74, ev68, p):
    t0 = time.perf_counter()
    from pd_here_stage68 import data as data68

    s65 = ev68.s65_eval
    sar = s65.sar
    area, grid, overlap = s65.area, s65.grid, s65.overlap
    keys = ("C2", "C3", "C2+C3")

    def enc_views(views):
        x, q = (torch.cat(z) for z in zip(*(v.packed() for v in views)))
        assert all(
            v.bands == views[0].bands and v.pitch == views[0].pitch for v in views
        )
        levels, _ = fast_enc.encode_images(
            unpack(x), views[0].bands, views[0].pitch, views[0].pitch, qa_nchw=unpack(q)
        )
        w = F.avg_pool2d(
            q.to(fast_enc.device).any(2).float().view(len(views), 56, 56, 16).mean(-1),
            4,
        ).flatten(1)
        c2 = levels[2].float()
        c3 = (
            F.interpolate(
                levels[3].float().mT.reshape(-1, 1024, 7, 7), (14, 14), mode="nearest"
            )
            .flatten(2)
            .mT
        )
        c23 = torch.cat(
            (F.normalize(c2, dim=-1, eps=1e-6), F.normalize(c3, dim=-1, eps=1e-6)), -1
        )
        return {"C2": c2, "C3": c3, "C2+C3": c23}, w, views

    split_names = ["VAL_SAR", "TEST_SAR"]
    raw = [
        [
            r
            for r in p.sync
            if r["sar_split"] == s and r.get("has_s1") and r.get("has_thermal")
        ]
        for s in split_names
    ]

    def extract_sar(split, expected):
        scale = (np.zeros((1, 1, 1)), np.ones((1, 1, 1)))
        rows = sar.load_sync_split_raw(split, scale, scale, max_items=None)
        assert [r["id"] for r in rows] == [r["id"] for r in expected]
        parts = {lv: [] for lv in keys}
        for start in range(0, len(rows), 64):
            group = rows[start : start + 64]
            views = [
                data68.view(r["s1_db"], r["s1_v"], data68.radar(), 10, 20, None, True)
                for r in group
            ]
            feats, w, v = enc_views(views)
            mat = overlap(grid(v[0]), (10, 0), 14).cuda().expand(len(w), -1, -1)
            means = []
            for r in group:
                valid = r["s2_qa"] & np.isfinite(r["s2"])
                n_v = valid.sum((1, 2))
                means.append(
                    np.where(valid, r["s2"], 0).sum((1, 2))
                    / np.where(n_v > 0, n_v, np.nan)
                )
            means_t = torch.tensor(np.stack(means))
            base_labels = torch.from_numpy(np.stack([r["cls14"] for r in group])).long()
            for lv in keys:
                h = feats[lv]
                z, cov = area(
                    h.mT.reshape(-1, h.size(-1), 14, 14), w.view(-1, 1, 14, 14), mat
                )
                labels = base_labels.clone()
                labels[cov.flatten(1).cpu() <= 0] = -1
                parts[lv].append(
                    (
                        z.flatten(2).transpose(1, 2).cpu(),
                        labels,
                        s65.pool(h, w),
                        means_t,
                    )
                )
        return {lv: [torch.cat(v) for v in zip(*pts)] for lv, pts in parts.items()}

    tr_all, te_all = (
        extract_sar(split_names[0], raw[0]),
        extract_sar(split_names[1], raw[1]),
    )

    def valid_means(split):
        keep = torch.isfinite(split[3]).all(1)
        return split[2][keep], split[3][keep]

    sar_res = {}
    for lv in keys:
        tr, te = tr_all[lv], te_all[lv]
        reg = s65.regression(*valid_means(tr), *valid_means(te))
        prb = sar.eval_linear_probe(*tr[:2], *te[:2])
        sar_res[lv] = {
            "miou": prb["miou_mean"],
            "oa": prb["oa_mean"],
            "s1_to_ref": round(reg["mae"], 4),
        }

    splits = [
        [i for i, r in enumerate(p.gold) if r["split"] == s] for s in ("VAL", "TEST")
    ]

    def extract_th(idx):
        res = {lv: [] for lv in keys}
        for start in range(0, len(idx), 64):
            pairs = [data68.gold(p, i) for i in idx[start : start + 64]]
            feats_by_lv = {lv: [] for lv in keys}
            targets = []
            for rows in zip(*pairs):
                feats, w, _ = enc_views(rows)
                for lv in keys:
                    feats_by_lv[lv].append(s65.pool(feats[lv], w))
                targets.append(
                    torch.stack(
                        [v.x.sum((1, 2)) / v.q.sum((1, 2)).clamp_min(1) for v in rows]
                    )
                )
            for lv in keys:
                res[lv].append(feats_by_lv[lv] + targets)
        return {lv: [torch.cat(v) for v in zip(*pts)] for lv, pts in res.items()}

    val_all, test_all = extract_th(splits[0]), extract_th(splits[1])
    th_res = {}
    for lv in keys:
        a, b, ya, yb = val_all[lv]
        x, y, yx, yy = test_all[lv]
        th_res[lv] = {
            "lst_to_ref": round(s65.regression(b, ya, y, yx)["mae"], 4),
            "ref_to_k": round(s65.regression(a, yb, x, yy)["mae"], 2),
        }
    return {
        "sar": sar_res,
        "thermal": th_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main(gpu, part):
    with patch.object(
        sys,
        "argv",
        [
            "eval_pd_here_stage68.py",
            "--arm",
            "paired_phys",
            "--gpu",
            str(gpu),
            "--dry-check",
        ],
    ):
        import eval_pd_here_stage68 as ev
    ev.args.dry_check = ev.s65_eval.args.dry_check = False
    ev.s65_eval.data = ev.data
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix(
        "gpu-"
    ) == dev.lower().removeprefix("gpu-")
    ck = root / "ema_last.pt"
    status = json.loads((root / "status.json").read_text())
    shaema = sha(ck)
    assert shaema == status["matched_exports"]["ema_last"] and status["step"] == 3840
    fast = Frozen(load(ck, "cuda"))
    out.mkdir(exist_ok=True)
    meta = dict(
        run=root.name,
        step=3840,
        sha256=shaema,
        script=sha(Path(__file__)),
        protocol=sha(Path(ref.__file__)),
        device=dev,
    )
    print(meta, flush=True)
    if part == "check":
        for name in ("s2_landsat_300", "s2_venus_300"):
            raw = torch.load(
                ev.ev.CACHE_DIR / (name + ".pt"),
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )
            print(
                name,
                len(set(map(tuple, raw["spacing_xy_m"].tolist()))),
                raw["spacing_xy_m"][0],
                list(raw)[:16],
            )
        v = peers(panel(), "s2_landsat", 0)[0]
        x, q = v.packed()
        a = fast.encode_images(unpack(x), v.bands, v.pitch, v.pitch, qa_nchw=unpack(q))[
            0
        ]
        b = fast.enc.pyramid(x.cuda(), q.cuda(), [v.bands], pitch=[v.pitch])[0]
        for aa, bb in zip(a, b):
            torch.testing.assert_close(aa, bb, atol=2e-5, rtol=2e-5)
        print("PASS", flush=True)
        return
    todo = {
        "multi": ["retrieval", "sar_thermal", "fewband"],
        "seg": ["geometry", "mados", "hls", "sen1floods11"],
    }[part]
    for task in todo:
        dest = out / (task + ".json")
        if dest.exists():
            r = json.loads(dest.read_text())
            assert (
                all(r[k] == v for k, v in meta.items() if k != "device")
                and r["task"] == task
            )
            continue
        t = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(73)
        random.seed(73)
        np.random.seed(73)
        print("start", task, flush=True)
        if task == "retrieval":
            value = run_nonblind_retrieval_fast(fast, ev)
        elif task == "geometry":
            value = geometry(fast, panel())
        elif task == "sar_thermal":
            value = run_sar_thermal_fast(fast, ev, ev.Panel())
        elif task == "fewband":
            value = run_fewband_fast(fast, ev)
        else:
            value = ref.run_seg_joint(
                fast, ev, task, modes=("native", "shallow"), frac=0.1, epochs=80
            )
        assert all(v.grad is None for v in fast.enc.parameters())
        report = dict(
            **meta,
            task=task,
            elapsed=time.perf_counter() - t,
            peak=torch.cuda.max_memory_allocated(),
            result=value,
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(dest)
        print(task, report["elapsed"], str(value)[:360], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    (out / (part + "_complete.json")).write_text(
        json.dumps(dict(**meta, tasks=todo), indent=2)
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
