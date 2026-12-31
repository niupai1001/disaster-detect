"""Standalone entry: scorecard via official adapter API, or H1/probe for a run."""

import gc, sys, os, ssl, asyncio, time
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    for idx, arg in enumerate(list(sys.argv)):
        if arg == "--gpu" and idx + 1 < len(sys.argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[idx + 1]
            if mode in ("h1", "probe"):
                del sys.argv[idx : idx + 2]
            break
        if arg.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = arg.split("=", 1)[1]
            if mode in ("h1", "probe"):
                del sys.argv[idx]
            break
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    import torch
    from torch.nn import functional as F
    from pd_here_stage68.data import View
    from pd_here_vnext.data import pack
    from pd_here_stage72.batch import _is_exact_rgb, _wavelength_um
    from pd_here_stage79_v2 import evaluation as ev
    from pd_here_stage79_v2.batch import physical
    from pd_here_stage79_v2.data import Inputs, save, OUT, lookup, root_lookup, robust

    torch.set_num_threads(1)

    class FastScoreAdapter(ev.ScoreAdapter):
        """Bit-exact accelerated ScoreAdapter: caches static layout physics without locking a CUDA Graph pool."""

        def __init__(self, ckpt, adapter, ref_module, ev_module):
            super().__init__(ckpt, adapter, ref_module, ev_module)
            self._layout_cache = {}

        @torch.no_grad()
        def encode(self, x_nchw, bands, dx, dy, qa_nchw=None):
            bands = self.ref._wrap_optical(
                tuple(
                    self.spec[self.ev.ea.bench.BANDS.index(b)]
                    if isinstance(b, str)
                    else b
                    for b in bands
                )
            )
            assert not _is_exact_rgb([_wavelength_um(b) for b in bands])
            x = x_nchw.cuda().float()
            q = torch.isfinite(x)
            if qa_nchw is not None:
                q &= qa_nchw.cuda().bool()
            assert len(bands) == x.size(1)
            pad = (0, 224 - x.size(-1), 0, 224 - x.size(-2))
            assert min(pad) >= 0
            if max(pad) > 0:
                x = F.pad(x.masked_fill(~q, 0), pad)
                q = F.pad(q, pad)
            else:
                x = x.masked_fill(~q, 0)
            n = len(x)
            stats = self.meta["stats"]
            key = (bands, float(dx), float(dy))
            cached = self._layout_cache.get(key)
            if cached is None:
                v0 = View(
                    x[0],
                    q[0],
                    bands,
                    (float(dx), float(dy)),
                    max(float(dx), float(dy)),
                    None,
                )
                raw1 = physical([v0], [{}], x.device)
                if bands[0].quantity != "dn":
                    sc1 = torch.tensor(
                        [[lookup(stats, b) for b in bands]],
                        dtype=torch.float32,
                        device=x.device,
                    )
                    lsc1 = torch.tensor(
                        [[root_lookup(stats, b) for b in bands]],
                        dtype=torch.float32,
                        device=x.device,
                    )
                else:
                    sc1, lsc1 = None, None
                cached = (raw1, sc1, lsc1)
                self._layout_cache[key] = cached
            raw1, sc1, lsc1 = cached
            raw = tuple(
                t.expand(n, *(-1 for _ in range(t.ndim - 1))).contiguous()
                for t in raw1
            )
            if bands[0].quantity == "dn":
                scale = []
                lin_scale = []
                for ix in range(n):
                    v = x[ix][q[ix]].cpu().numpy()
                    c, s = robust(v) if len(v) else (0.0, 1.0)
                    s = max(s, 1.0)
                    scale.append([[c, s, 1.0, 1.0]] * len(bands))
                    lin_scale.append([[c, s]] * len(bands))
                sc = torch.tensor(scale, dtype=torch.float32, device=x.device)
                lsc = torch.tensor(lin_scale, dtype=torch.float32, device=x.device)
            else:
                sc = sc1.expand(n, -1, -1).contiguous()
                lsc = lsc1.expand(n, -1, -1).contiguous()
            b = SimpleNamespace(x=pack(x), qa=pack(q), scale=sc, lin_scale=lsc, raw=raw)
            h, _ = self.enc.tokens(b, full=True)
            return self.enc.backbone_forward(h)

    def _safe_try_pin_gpu(lvs, device, max_bytes=10 * 1024**3):
        """Cap pinned VRAM so Windows WDDM never spills tensors into shared system RAM."""
        if device.type != "cuda":
            return lvs
        total = sum(t.numel() * t.element_size() for t in lvs)
        alloc = torch.cuda.memory_allocated(device)
        free_mem = torch.cuda.mem_get_info(device)[0]
        if total + alloc <= max_bytes and total < int(free_mem * 0.45):
            return [t.to(device) for t in lvs]
        return lvs

    def _forward_fused(ws, bias0, feat_a, feat_b, ix, bitemp_mode, target_hw, device):
        ix_a = ix.to(feat_a[0].device) if ix.device != feat_a[0].device else ix
        ix_b = (
            (ix.to(feat_b[0].device) if ix.device != feat_b[0].device else ix)
            if feat_b is not None
            else None
        )
        out = None
        base_hw = None
        for k, (fp, w) in enumerate(zip(feat_a, ws)):
            a = fp[ix_a].to(device, dtype=torch.float32, non_blocking=True)
            bias = bias0 if k == 0 else None
            if bitemp_mode == "post_only":
                lg = F.conv2d(a, w, bias)
            elif bitemp_mode == "repeat_post":
                w0, w1, _ = w.chunk(3, dim=1)
                lg = F.conv2d(a, w0 + w1, bias)
            elif bitemp_mode == "real_bitemp":
                w0, w1, w2 = w.chunk(3, dim=1)
                b = feat_b[k][ix_b].to(device, dtype=torch.float32, non_blocking=True)
                lg = F.conv2d(a, w0 + w2, bias) + F.conv2d(b, w1 - w2)
            else:
                raise ValueError(f"Unknown bitemp_mode: {bitemp_mode}")
            if k == 0:
                out = lg
                base_hw = lg.shape[-2:]
            else:
                if lg.shape[-2:] != base_hw:
                    lg = F.interpolate(
                        lg, size=base_hw, mode="bilinear", align_corners=False
                    )
                out = out + lg
        if out.shape[-2:] != target_hw:
            out = F.interpolate(
                out, size=target_hw, mode="bilinear", align_corners=False
            )
        return out

    @torch.no_grad()
    def _eval_split_fused(
        ws,
        bias0,
        feat_a,
        feat_b,
        masks,
        unit_idx,
        n_units,
        num_classes,
        ignore_index,
        bitemp_mode,
        batch_size,
        device,
        n_seeds,
    ):
        cc = num_classes * num_classes
        unit_cms_gpu = torch.zeros(
            (n_seeds, n_units * cc), dtype=torch.int64, device=device
        )
        target_hw = tuple(masks.shape[-2:])
        n = len(masks)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            ix = torch.arange(start, end, device=feat_a[0].device)
            logits = _forward_fused(
                ws, bias0, feat_a, feat_b, ix, bitemp_mode, target_hw, device
            )
            bsz, _, h_sz, w_sz = logits.shape
            preds = logits.view(bsz, n_seeds, num_classes, h_sz, w_sz).argmax(dim=2)
            y = masks[start:end].to(device, dtype=torch.int64, non_blocking=True)
            u = unit_idx[start:end].to(device, dtype=torch.int64, non_blocking=True)
            valid = (y != ignore_index) & (y >= 0) & (y < num_classes)
            base_offset = (
                u[:, None, None].expand_as(y)[valid] * cc + y[valid] * num_classes
            )
            for s_i in range(n_seeds):
                unit_cms_gpu[s_i] += torch.bincount(
                    base_offset + preds[:, s_i][valid], minlength=n_units * cc
                )
        unit_cms_np = (
            unit_cms_gpu.view(n_seeds, n_units, num_classes, num_classes).cpu().numpy()
        )
        total_cms = [unit_cms_np[s_i].sum(axis=0) for s_i in range(n_seeds)]
        per_seed_unit_cms = [unit_cms_np[s_i] for s_i in range(n_seeds)]
        return total_cms, per_seed_unit_cms

    def fast_train_eval_linear_readout(
        tr_feat,
        tr_mask,
        va_feat,
        va_mask,
        te_feat,
        te_mask,
        va_units,
        te_units,
        num_classes,
        ignore_index,
        metric_kind,
        seeds=(73, 173, 273),
        epochs=40,
        batch_size=64,
        lr=1e-2,
        weight_decay=1e-4,
        tr_feat_pre=None,
        va_feat_pre=None,
        te_feat_pre=None,
        bitemp_mode="post_only",
    ):
        """Mathematically equivalent fused multi-seed FP32 readout (no cat alloc, fused AdamW)."""
        import numpy as np
        import eo_scorecard.readout as ro

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dims = tuple(f.shape[1] for f in tr_feat)
        mult = 1 if bitemp_mode == "post_only" else 3
        target_hw = tuple(tr_mask.shape[-2:])
        n_seeds = len(seeds)

        tr_a = _safe_try_pin_gpu(tr_feat, device)
        tr_b = _safe_try_pin_gpu(tr_feat_pre, device) if tr_feat_pre is not None else None
        va_a = _safe_try_pin_gpu(va_feat, device)
        va_b = _safe_try_pin_gpu(va_feat_pre, device) if va_feat_pre is not None else None
        te_a = _safe_try_pin_gpu(te_feat, device)
        te_b = _safe_try_pin_gpu(te_feat_pre, device) if te_feat_pre is not None else None
        tr_m_gpu = tr_mask.to(device, dtype=torch.long) if tr_a[0].is_cuda else tr_mask

        va_uniq = sorted(set(va_units))
        te_uniq = sorted(set(te_units))
        va_u_map = {u: i for i, u in enumerate(va_uniq)}
        te_u_map = {u: i for i, u in enumerate(te_uniq)}
        va_u_idx = torch.tensor([va_u_map[u] for u in va_units], dtype=torch.int64)
        te_u_idx = torch.tensor([te_u_map[u] for u in te_units], dtype=torch.int64)

        init_heads = []
        gens = []
        for seed in seeds:
            ro._seed_all(seed)
            init_heads.append(
                ro.NativeMultiScaleLinearHead(dims, num_classes, mult=mult)
            )
            gens.append(torch.Generator(device="cpu").manual_seed(seed))

        ws = [
            torch.nn.Parameter(
                torch.cat([h.convs[k].weight.detach() for h in init_heads], dim=0).to(
                    device
                )
            )
            for k in range(len(dims))
        ]
        bias0 = torch.nn.Parameter(
            torch.cat([h.convs[0].bias.detach() for h in init_heads], dim=0).to(device)
        )
        del init_heads

        opt = torch.optim.AdamW(
            [*ws, bias0],
            lr=lr,
            weight_decay=weight_decay,
            fused=(device.type == "cuda"),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=1e-4
        )

        best_vals = [-1.0] * n_seeds
        best_ws = [None] * n_seeds
        best_b0 = [None] * n_seeds
        n_tr = len(tr_mask)

        for ep in range(epochs):
            perm_cpu = torch.randperm(n_tr, generator=gens[0])
            perm_dev = perm_cpu.to(tr_a[0].device)
            for s in range(0, n_tr, batch_size):
                ix = perm_dev[s : s + batch_size]
                y = (
                    tr_m_gpu[ix]
                    if tr_m_gpu.is_cuda
                    else tr_mask[perm_cpu[s : s + batch_size]].to(
                        device, dtype=torch.long
                    )
                )
                opt.zero_grad(set_to_none=True)
                out = _forward_fused(
                    ws, bias0, tr_a, tr_b, ix, bitemp_mode, target_hw, device
                )
                if n_seeds == 1:
                    loss = F.cross_entropy(out, y, ignore_index=ignore_index)
                else:
                    bsz, _, h_sz, w_sz = out.shape
                    loss = (
                        F.cross_entropy(
                            out.view(bsz, n_seeds, num_classes, h_sz, w_sz)
                            .transpose(1, 2)
                            .reshape(bsz, num_classes, n_seeds * h_sz, w_sz),
                            y.unsqueeze(1)
                            .expand(bsz, n_seeds, h_sz, w_sz)
                            .reshape(bsz, n_seeds * h_sz, w_sz),
                            ignore_index=ignore_index,
                        )
                        * n_seeds
                    )
                loss.backward()
                opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
                va_cms, _ = _eval_split_fused(
                    ws,
                    bias0,
                    va_a,
                    va_b,
                    va_mask,
                    va_u_idx,
                    len(va_uniq),
                    num_classes,
                    ignore_index,
                    bitemp_mode,
                    batch_size,
                    device,
                    n_seeds,
                )
                for s_i, cm in enumerate(va_cms):
                    v_score = ro.metric_from_cm(cm, metric_kind)
                    if v_score > best_vals[s_i]:
                        best_vals[s_i] = v_score
                        sl = slice(s_i * num_classes, (s_i + 1) * num_classes)
                        best_ws[s_i] = [w.detach()[sl].cpu().clone() for w in ws]
                        best_b0[s_i] = bias0.detach()[sl].cpu().clone()

        with torch.no_grad():
            for s_i in range(n_seeds):
                assert best_ws[s_i] is not None and best_b0[s_i] is not None
                sl = slice(s_i * num_classes, (s_i + 1) * num_classes)
                for k, w in enumerate(ws):
                    w[sl].copy_(best_ws[s_i][k].to(device))
                bias0[sl].copy_(best_b0[s_i].to(device))

        va_cms, va_u_arr = _eval_split_fused(
            ws,
            bias0,
            va_a,
            va_b,
            va_mask,
            va_u_idx,
            len(va_uniq),
            num_classes,
            ignore_index,
            bitemp_mode,
            batch_size,
            device,
            n_seeds,
        )
        te_cms, te_u_arr = _eval_split_fused(
            ws,
            bias0,
            te_a,
            te_b,
            te_mask,
            te_u_idx,
            len(te_uniq),
            num_classes,
            ignore_index,
            bitemp_mode,
            batch_size,
            device,
            n_seeds,
        )

        val_scores = [round(ro.metric_from_cm(cm, metric_kind), 4) for cm in va_cms]
        test_scores = [round(ro.metric_from_cm(cm, metric_kind), 4) for cm in te_cms]
        test_f1s = (
            [round(ro.metric_from_cm(cm, "fg_f1"), 4) for cm in te_cms]
            if num_classes == 2
            else []
        )
        val_unit_cms = {
            u: [va_u_arr[s_i][u_i].tolist() for s_i in range(n_seeds)]
            for u_i, u in enumerate(va_uniq)
        }
        test_unit_cms = {
            u: [te_u_arr[s_i][u_i].tolist() for s_i in range(n_seeds)]
            for u_i, u in enumerate(te_uniq)
        }

        out = {
            "metric": metric_kind,
            "seeds": list(seeds),
            "val_scores": val_scores,
            "val_mean": round(float(np.mean(val_scores)), 4),
            "val_sd": round(
                float(np.std(val_scores, ddof=1)) if len(val_scores) > 1 else 0.0, 4
            ),
            "test_scores": test_scores,
            "test_mean": round(float(np.mean(test_scores)), 4),
            "test_sd": round(
                float(np.std(test_scores, ddof=1)) if len(test_scores) > 1 else 0.0, 4
            ),
            "n_val_units": len(va_uniq),
            "n_test_units": len(te_uniq),
            "val_unit_cms": val_unit_cms,
            "test_unit_cms": test_unit_cms,
        }
        if test_f1s:
            out["test_f1_scores"] = test_f1s
            out["test_f1_mean"] = round(float(np.mean(test_f1s)), 4)
        return out

    _WITH_STANDARDIZED = False

    def safe_paired_readout(*args, **kw):
        """Fast exact linear readout; runs optional standardized pass only when requested."""
        t_ro = time.perf_counter()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        result = fast_train_eval_linear_readout(*args, **kw)
        pk1 = torch.cuda.max_memory_allocated() / 1024**3
        print(
            f"[READOUT] mode={kw.get('bitemp_mode', 'single')} seeds={len(kw.get('seeds', ()))} raw={time.perf_counter() - t_ro:.1f}s peak={pk1:.2f}GiB",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        if not _WITH_STANDARDIZED:
            return result
        args = list(args)

        def normalize(sets, chunk=256):
            levels = [[] for _ in sets]
            for tensors in zip(*sets):
                t0 = tensors[0]
                c = t0.shape[1]
                n_pix = t0.shape[0] * t0.shape[2] * t0.shape[3]
                s1 = torch.zeros(c, dtype=torch.float64, device="cuda")
                for i in range(0, len(t0), chunk):
                    blk = t0[i : i + chunk].cuda().float()
                    s1 += blk.sum(dim=(0, 2, 3)).double()
                mu = (s1 / n_pix).view(1, c, 1, 1).float()
                s2 = torch.zeros(c, dtype=torch.float64, device="cuda")
                for i in range(0, len(t0), chunk):
                    blk = t0[i : i + chunk].cuda().float()
                    s2 += (blk - mu).square().sum(dim=(0, 2, 3)).double()
                sd = (
                    (s2 / max(n_pix - 1, 1))
                    .sqrt()
                    .view(1, c, 1, 1)
                    .float()
                    .clamp_min(1e-5)
                )
                for out, x in zip(levels, tensors):
                    y = torch.empty_like(x, dtype=torch.float16, device="cpu")
                    for i in range(0, len(x), chunk):
                        blk = x[i : i + chunk].cuda().float()
                        y[i : i + chunk] = ((blk - mu) / sd).half().cpu()
                    out.append(y)
            return levels

        args[0], args[2], args[4] = normalize(args[:6:2])
        keys = ("tr_feat_pre", "va_feat_pre", "te_feat_pre")
        if kw.get(keys[0]) is not None:
            kw.update(zip(keys, normalize([kw[k] for k in keys])))
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_st = time.perf_counter()
        result["standardized"] = fast_train_eval_linear_readout(*args, **kw)
        pk2 = torch.cuda.max_memory_allocated() / 1024**3
        print(
            f"[READOUT] mode={kw.get('bitemp_mode', 'single')} seeds={len(kw.get('seeds', ()))} std={time.perf_counter() - t_st:.1f}s peak={pk2:.2f}GiB",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return result

    if mode == "scorecard":
        import eval_eo_scorecard as card
        import eo_scorecard.readout as ro

        if "--with-fewband" in sys.argv:
            raise ValueError("No blind few-band tests")
        if "--with-standardized" in sys.argv:
            _WITH_STANDARDIZED = True
            sys.argv.remove("--with-standardized")
        if not any(a == "--seeds" or a.startswith("--seeds=") for a in sys.argv):
            sys.argv.extend(["--seeds", "73"])
        ro._try_pin_gpu = _safe_try_pin_gpu
        card.FrozenEncoderAdapter = FastScoreAdapter
        card.train_eval_linear_readout = safe_paired_readout
        card.main()
    elif mode in ("h1", "probe"):
        from pd_here_stage79_v2.runtime import signature
        from pd_here_stage79_v2.model import Model

        folder = OUT / sys.argv[1]
        d = Inputs()
        if mode == "h1":
            ck = torch.load(
                folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True
            )
            sig = ck["signature"]
            input_mode = sig.get("input_mode", "dual")
            execution = sig.get("execution", "graph")
            backbone = sig.get("backbone", "swin_base")
            cross_f_weight = sig.get("cross_f_weight", 0.0)
            assert sig == signature(input_mode, execution, backbone, cross_f_weight)
            net = Model(
                False,
                input_mode=input_mode,
                backbone=backbone,
                cross_f_weight=cross_f_weight,
            )
            net.load_state_dict(ck["net"])
            report = ev.h1(d, net.cuda().eval(), ev.frozen()[0], True)
        else:
            enc, ck = ev.load_encoder(folder / "ema_last.pt")
            report = ev.probe(d, enc, ck["stats"])
        save(folder / (mode + ".json"), dict(step=ck["step"], report=report))
    else:
        raise ValueError(mode)
