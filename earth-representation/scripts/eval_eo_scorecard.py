"""Unified EO Model Evaluation Scorecard CLI (aligned with EO_100K Guide Section 5).

Features:
  - Exports ONLY the frozen single-source encoder (no query head, no predictor, no teacher).
  - Layer 1 (Primary Decision Gate): All 3/3 primary endpoints (`sen1floods11_s1`, `chesapeake_naip`,
    `sen12_landslides` 3-arm matched-capacity control) + secondary official splits (`sen1floods11_s2`,
    `mados`, `hls`), using GPU-resident native-resolution exact multi-scale linear readout & 3 paired seeds.
  - Layer 2 (Diagnostics & Auto Stop-Condition): Fast non-blind retrieval (S2<->L8, S2<->VENuS) +
    SAR/Thermal probes (+ optional fewband full+dropped absolute scores), automatically feeding
    `layer2_improved` into the Section 5.3 Stop-Condition verdict engine.
  - Multi-milestone adapter supporting Baseline 9 (stage27a3) through Stage 73D.
  - Blind sets (SPOT, EnMAP, exact 3-band RGB) remain strictly sealed.
"""

from __future__ import annotations

import argparse
import asyncio  # noqa: F401
import gc
import hashlib
import json
import os
import ssl  # noqa: F401
import sys
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    for _idx, _arg in enumerate(sys.argv):
        if _arg == "--gpu" and _idx + 1 < len(sys.argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_idx + 1]
            break
        if _arg.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = _arg.split("=", 1)[1]
            break

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([
    str(ROOT / "scripts"),
    str(ROOT / "training-runs" / "pd_here" / "stage1_benchmark_suite"),
    str(ROOT / "src"),
    str(ROOT / "src" / "pd_here_s60"),
])

from eo_scorecard import DEFAULT_SEEDS, MARGINS_FILE, SCORECARD_DIR
from eo_scorecard.datasets import (
    check_missing_primary_datasets,
    load_chesapeake_naip,
    load_pangaea_official,
    load_sen1floods11_s1,
    load_sen12_landslides,
)
from eo_scorecard.layer2 import detect_layer2_improvement, run_layer2_diagnostics
from eo_scorecard.readout import extract_pyramid_native, train_eval_linear_readout
from eo_scorecard.stats import (
    derive_margins_from_val_repeats,
    evaluate_verdict,
    load_margins,
    metric_from_cm,
    paired_cluster_bootstrap,
    paired_delta_diff_bootstrap,
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


class FrozenEncoderAdapter:
    """Strictly single-source frozen encoder adapter across Baseline 9 -> Stage 73D."""

    ADAPTERS = ("auto", "baseline9", "stage59c", "stage65", "stage68", "stage72", "stage73", "stage73c", "stage73d", "stage73e", "stage74_clean", "stage75", "stage76", "stage77")

    def __init__(self, ckpt: Path, adapter: str, ref_module, ev_module):
        self.adapter = adapter
        self.ref = ref_module
        self.ev = ev_module
        self._s2_specs = ev_module.ea.bench.sen12_specs()
        self._s2_names = ev_module.ea.bench.BANDS
        self.supports_multimodal = adapter not in ("baseline9", "stage59c")
        self._is_legacy_encode = adapter in ("baseline9", "stage59c")

        if adapter == "auto":
            from pd_here.spec import load_encoder

            enc, self.meta = load_encoder(ckpt)
        elif adapter == "stage77":
            from pd_here_stage77.export import load as load77

            enc, self.meta = load77(ckpt, "cuda")
        elif adapter == "stage76":
            from pd_here_stage76.export import load as load76

            enc, self.meta = load76(ckpt, "cuda")
        elif adapter == "stage75":
            from pd_here_stage75.export import load as load75

            enc, self.meta = load75(ckpt, "cuda")
        elif adapter == "stage74_clean":
            from pd_here_stage74_clean.export import load as load74clean

            enc, self.meta = load74clean(ckpt, "cuda")
        elif adapter == "stage73e":
            from pd_here_stage73e.export import load as load73e

            enc, self.meta = load73e(ckpt, "cuda")
        elif adapter == "stage73d":
            from pd_here_stage73d.export import load as load73d

            enc, meta = load73d(ckpt, "cuda")
            self.meta = meta
        elif adapter in ("stage73", "stage73c"):
            from pd_here_stage73.export import load as load73

            enc, meta = load73(ckpt, "cuda")
            self.meta = meta
        elif adapter == "stage72":
            from pd_here_stage72.export import load as load72

            enc, meta = load72(ckpt, restore_rng=False)
            enc = enc.cuda()
            self.meta = meta
        elif adapter == "stage68":
            from pd_here_stage68.export import load as load68

            enc, meta = load68(ckpt)
            enc = enc.cuda()
            self.meta = meta
        elif adapter == "stage65":
            from pd_here_stage65.export import load as load65

            enc, meta = load65(ckpt)
            enc = enc.cuda()
            self.meta = meta
        elif adapter == "baseline9":
            from pd_here_stage27_descriptor import Stage27DescriptorSwin

            enc = Stage27DescriptorSwin(load_pretrained=False).cuda()
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            enc.load_state_dict(ck.get("model", ck), strict=True)
            self.meta = {"adapter": "baseline9"}
        elif adapter == "stage59c":
            from pd_here_stage12_swin import SWIN_SPECS
            from pd_here_stage56 import Stage56A

            SWIN_SPECS["swin_base"]["widths"] = (128, 256, 512, 1024)
            ev_module.ea.WIDTHS = (128, 256, 512, 1024)
            enc = Stage56A(load_pretrained=False).cuda()
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            enc.load_state_dict(ck.get("model", ck), strict=True)
            self.meta = {"adapter": "stage59c"}
        else:
            raise ValueError(f"Unknown adapter: {adapter}")

        self.enc = enc.requires_grad_(False).eval()
        if hasattr(self.enc, "amp"):
            self.enc.amp = True
        self._fine_idx = torch.arange(3136, device="cuda")

    def _resolve_bands(self, bands):
        resolved = tuple(
            self._s2_specs[self._s2_names.index(b)] if isinstance(b, str) else b
            for b in bands
        )
        if self._is_legacy_encode:
            # Stage27 / Stage56A expect raw Physics objects (not Stage68 Band wrappers)
            return tuple(getattr(b, "physics", b) for b in resolved)
        return self.ref._wrap_optical(resolved)

    @torch.no_grad()
    def encode(self, x_nchw: torch.Tensor, bands, dx: float, dy: float, qa_nchw: torch.Tensor | None = None):
        x = x_nchw.cuda().float()
        q = x.isfinite()
        if qa_nchw is not None:
            q = q & qa_nchw.cuda().bool()
        pad = (0, 224 - x.shape[-1], 0, 224 - x.shape[-2])
        assert min(pad) >= 0, f"Unexpected input size {tuple(x.shape[-2:])}"
        x = F.pad(x.masked_fill(~q, 0.0), pad)
        q = F.pad(q, pad)
        b_objs = self._resolve_bands(bands)
        assert len(b_objs) == x.shape[1]

        if self._is_legacy_encode:
            xp = x.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 3136, len(b_objs), 16)
            qp = q.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 3136, len(b_objs), 16)
            bsz = len(xp)
            idx = (self._fine_idx.unsqueeze(0).expand(bsz, -1), qp.any((2, 3)))
            coords = self.ev.ea.bench.positions(float(dx), 1)[0].cuda().expand(bsz, -1, -1, -1)
            layouts = tuple(b_objs for _ in range(bsz))
            with torch.autocast("cuda", torch.bfloat16):
                levels = self.enc.encode(xp, qp, coords, layouts, (idx, None, None, None), depth=4)
            return [lv.float() for lv in levels]

        if getattr(b_objs[0], "quantity", None) == "gamma0":
            x = torch.where(q, x.asinh(), torch.zeros_like(x))
        xp = x.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 3136, len(b_objs), 16)
        qp = q.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(len(x), 3136, len(b_objs), 16)
        if self.adapter in ("stage65", "stage68", "stage72"):
            with torch.autocast("cuda", torch.bfloat16):
                levels = self.enc.pyramid(xp, qp, [b_objs] * len(xp), depth=4)[0]
        elif self.adapter == "stage77" or (self.adapter == "auto" and self.meta["spec"]["entry_mode"] != "stage76_legacy"):
            levels = self.enc.pyramid(
                xp,
                qp,
                [b_objs] * len(xp),
                depth=4,
                pitch=[(float(dx), float(dy))] * len(xp),
                dates=[None] * len(xp),
            )[0]
        else:
            levels = self.enc.pyramid(xp, qp, [b_objs] * len(xp), depth=4)[0]
        return [lv.float() for lv in levels]


def _restore_cms(raw_unit_cms: dict[str, list]) -> dict[str, list[np.ndarray]]:
    return {u: [np.asarray(m, dtype=np.int64) for m in cms] for u, cms in raw_unit_cms.items()}


def compare_scorecards(cand: dict, base: dict, margins_path: Path = MARGINS_FILE) -> dict:
    """Compare candidate vs baseline with paired cluster bootstrap, Holm correction, and Layer 2 Stop-Condition."""
    margins = load_margins(margins_path)
    comparisons = {}
    primary_for_verdict = {}

    c_s12 = cand["tasks"].get("sen12_landslides", {})
    b_s12 = base["tasks"].get("sen12_landslides", {})
    temporal_did = None
    if c_s12.get("status") == "OK" and b_s12.get("status") == "OK":
        m_fn = lambda cm: metric_from_cm(cm, "fg_iou")
        for mode in ("post_only", "repeat_post", "real_bitemp"):
            comparisons[f"sen12_{mode}"] = paired_cluster_bootstrap(
                _restore_cms(c_s12[mode]["test_unit_cms"]),
                _restore_cms(b_s12[mode]["test_unit_cms"]),
                m_fn,
            )
        primary_for_verdict["sen12_bitemp_real"] = comparisons["sen12_real_bitemp"]
        temporal_did = paired_delta_diff_bootstrap(
            _restore_cms(c_s12["real_bitemp"]["test_unit_cms"]),
            _restore_cms(c_s12["repeat_post"]["test_unit_cms"]),
            _restore_cms(b_s12["real_bitemp"]["test_unit_cms"]),
            _restore_cms(b_s12["repeat_post"]["test_unit_cms"]),
            m_fn,
        )
        comparisons["sen12_delta_temp_did"] = temporal_did

    for task in ("sen1floods11_s1", "chesapeake_naip", "sen1floods11_s2", "mados", "hls"):
        ct = cand["tasks"].get(task, {})
        bt = base["tasks"].get(task, {})
        if ct.get("status") == "OK" and bt.get("status") == "OK":
            mk = ct["metric"]
            res = paired_cluster_bootstrap(
                _restore_cms(ct["test_unit_cms"]),
                _restore_cms(bt["test_unit_cms"]),
                lambda cm, _mk=mk: metric_from_cm(cm, _mk),
            )
            comparisons[task] = res
            if task in ("sen1floods11_s1", "chesapeake_naip"):
                primary_for_verdict[task] = res

    l2_check = detect_layer2_improvement(cand.get("layer2"), base.get("layer2"))
    verdict = evaluate_verdict(
        primary_for_verdict,
        margins=margins,
        temporal_did=temporal_did,
        layer2_improved=l2_check["improved"],
    )
    return {
        "candidate": cand["name"],
        "baseline": base["name"],
        "margins_used": margins,
        "layer2_check": l2_check,
        "comparisons": comparisons,
        "verdict": verdict,
    }


def render_markdown(scorecard: dict, comparison: dict | None = None) -> str:
    lines = [
        f"# EO Evaluation Scorecard — `{scorecard['name']}`",
        "",
        f"- **Checkpoint**: `{scorecard['ckpt']}` (`sha256: {scorecard['sha256'][:12]}...`)",
        f"- **Protocol**: Frozen single-source encoder + unified native-resolution multi-scale linear readout, official splits, seeds `{scorecard['seeds']}`",
        f"- **Total Runtime**: `{scorecard.get('total_elapsed_s', '-')}s` | **Blind sets**: SPOT, EnMAP, exact 3-band RGB strictly sealed.",
        "",
        "## Layer 1: Frozen Multi-Scale Linear Readout (Official Splits)",
        "",
        "| Task | Status | Metric | Val (Mean ± SD) | Test (Mean ± SD) | Units |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name, t in scorecard["tasks"].items():
        if t.get("status") != "OK":
            lines.append(f"| {name} | `{t.get('status', 'MISSING')}` | - | - | - | - |")
            continue
        if name == "sen12_landslides":
            for m in ("post_only", "repeat_post", "real_bitemp"):
                r = t[m]
                lines.append(
                    f"| sen12 ({m}) | OK | {r['metric']} | {r['val_mean']:.2f} ± {r['val_sd']:.2f} | "
                    f"{r['test_mean']:.2f} ± {r['test_sd']:.2f} | {r['n_test_units']} events |"
                )
            lines.append(
                f"| **sen12 Δ_temp (real - repeat)** | OK | Δ IoU | {t['val_delta_temp']:+.2f} | "
                f"{t['test_delta_temp']:+.2f} | {t['real_bitemp']['n_test_units']} events |"
            )
        else:
            lines.append(
                f"| {name} | OK | {t['metric']} | {t['val_mean']:.2f} ± {t['val_sd']:.2f} | "
                f"{t['test_mean']:.2f} ± {t['test_sd']:.2f} | {t['n_test_units']} |"
            )

    l2 = scorecard.get("layer2")
    if l2:
        ret = l2.get("retrieval", {})
        st = l2.get("sar_thermal", {})
        lines.extend([
            "",
            "## Layer 2: Non-Blind Diagnostics (Stop-Condition Guard Only)",
            "",
            (
                f"- **Retrieval**: S2↔L8 `top1={ret.get('s2_l8_top1')}` (`gc={ret.get('s2_l8_gc_top1')}`), "
                f"S2↔VENµS `top1={ret.get('s2_venus_top1')}` (`gc={ret.get('s2_venus_gc_top1')}`)"
            ),
            f"- **SAR / Thermal**: `SAR C2+C3 mIoU={st.get('sar_c2c3_miou')}`, `Thermal C2={st.get('thermal_c2_k')} K`",
        ])

    if comparison is not None:
        v = comparison["verdict"]
        lines.extend([
            "",
            f"## Paired Bootstrap Comparison vs `{comparison['baseline']}`",
            "",
            f"- **Verdict**: `{v['tier']}` (`replace_baseline={v['replace_baseline']}`, `all_3_primary={v['all_3_primary_present']}`)",
            f"- **Reason**: {v['reason']}",
            f"- **Layer 2 Signals**: `{comparison.get('layer2_check', {})}`",
            f"- **Temporal Awareness Supported**: `{v['temporal_awareness_claim_supported']}`",
            "",
            "| Endpoint | Candidate | Baseline | Δ (pp) | 95% CI | p-value |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for k, r in comparison["comparisons"].items():
            if "did" in r:
                lines.append(
                    f"| {k} | {r['cand_delta_temp']:+.2f} | {r['base_delta_temp']:+.2f} | "
                    f"{r['did']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_value']:.4f} |"
                )
            else:
                lines.append(
                    f"| {k} | {r['cand_mean']:.2f} | {r['base_mean']:.2f} | "
                    f"{r['delta']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_value']:.4f} |"
                )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--adapter", choices=FrozenEncoderAdapter.ADAPTERS, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    ap.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument(
        "--tasks",
        type=str,
        default="sen1floods11_s1,chesapeake_naip,sen12_landslides,sen1floods11_s2,mados,hls",
    )
    ap.add_argument("--no-layer2", action="store_true")
    ap.add_argument("--with-fewband", action="store_true")
    ap.add_argument("--calibrate-margins", action="store_true")
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    want_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = args.out_dir or (SCORECARD_DIR / args.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    with patch.object(
        sys, "argv", ["eval_pd_here_stage68.py", "--arm", "paired_phys", "--gpu", "0", "--dry-check"]
    ):
        import eval_pd_here_stage68 as ev
    ev.args.dry_check = ev.s65_eval.args.dry_check = False
    ev.s65_eval.data = ev.data
    import eval_pd_here_stage74 as ref

    torch.set_num_threads(4)
    adapter = FrozenEncoderAdapter(args.ckpt, args.adapter, ref, ev)
    assert all(not p.requires_grad for p in adapter.enc.parameters())

    extract = extract_pyramid_native
    probe = train_eval_linear_readout
    if args.adapter == "auto":
        from pd_here.verify import extract_effective, paired_readout

        probe = paired_readout
        if adapter.meta["spec"]["entry_mode"] != "stage76_legacy":
            extract = extract_effective
    t0 = time.perf_counter()
    scorecard = {
        "name": args.name,
        "adapter": args.adapter,
        "ckpt": str(args.ckpt),
        "sha256": sha256_file(args.ckpt),
        "seeds": list(seeds),
        "epochs": args.epochs,
        "missing_external_audit": check_missing_primary_datasets(),
        "tasks": {},
    }

    # 1) Sen12Landslides 3-arm bi-temporal matched-capacity readout
    if "sen12_landslides" in want_tasks:
        t_s = time.perf_counter()
        ds = load_sen12_landslides()
        if ds["status"] != "READY":
            scorecard["tasks"]["sen12_landslides"] = ds
        else:
            sp = ds["splits"]
            feats = {}
            for split_name in ("train", "val", "test"):
                feats[f"{split_name}_post"] = extract(
                    adapter.encode, sp[split_name]["x_post"], ds["bands"], ds["dx"], ds["dy"],
                    qa=sp[split_name]["valid_post"],
                )
                feats[f"{split_name}_pre"] = extract(
                    adapter.encode, sp[split_name]["x_pre"], ds["bands"], ds["dx"], ds["dy"],
                    qa=sp[split_name]["valid_pre"],
                )
                # Free raw image tensors immediately once frozen features are extracted (cuts ~10+ GiB RAM).
                for _raw_k in ("x_post", "x_pre", "valid_post", "valid_pre"):
                    sp[split_name].pop(_raw_k, None)
            gc.collect()
            res = {"status": "OK"}
            for mode in ("post_only", "repeat_post", "real_bitemp"):
                res[mode] = probe(
                    feats["train_post"], sp["train"]["mask"],
                    feats["val_post"], sp["val"]["mask"],
                    feats["test_post"], sp["test"]["mask"],
                    sp["val"]["units"], sp["test"]["units"],
                    num_classes=2, ignore_index=ds["ignore_index"], metric_kind="fg_iou",
                    seeds=seeds, epochs=args.epochs,
                    tr_feat_pre=feats["train_pre"] if mode == "real_bitemp" else None,
                    va_feat_pre=feats["val_pre"] if mode == "real_bitemp" else None,
                    te_feat_pre=feats["test_pre"] if mode == "real_bitemp" else None,
                    bitemp_mode=mode,
                )
            res["val_delta_temp"] = round(res["real_bitemp"]["val_mean"] - res["repeat_post"]["val_mean"], 4)
            res["test_delta_temp"] = round(res["real_bitemp"]["test_mean"] - res["repeat_post"]["test_mean"], 4)
            res["elapsed_s"] = round(time.perf_counter() - t_s, 1)
            scorecard["tasks"]["sen12_landslides"] = res
            print(
                f"[SCORECARD] sen12_landslides ({res['elapsed_s']}s): "
                f"post={res['post_only']['test_mean']:.2f}, rep={res['repeat_post']['test_mean']:.2f}, "
                f"real={res['real_bitemp']['test_mean']:.2f}, d_temp={res['test_delta_temp']:+.2f}",
                flush=True,
            )
            del feats
            gc.collect()
            torch.cuda.empty_cache()

    # 2) Official segmentation linear readouts (sen1floods11_s1, chesapeake_naip, sen1floods11_s2, mados, hls)
    for ds_name in ("sen1floods11_s1", "chesapeake_naip", "sen1floods11_s2", "mados", "hls"):
        if ds_name not in want_tasks:
            continue
        if ds_name == "sen1floods11_s1" and not adapter.supports_multimodal:
            scorecard["tasks"][ds_name] = {"status": "SKIPPED_OPTICAL_ONLY"}
            continue
        t_s = time.perf_counter()
        if ds_name == "sen1floods11_s1":
            ds = load_sen1floods11_s1()
        elif ds_name == "chesapeake_naip":
            ds = load_chesapeake_naip()
        else:
            ds = load_pangaea_official(ds_name, ev.pt)
        if ds["status"] != "READY":
            scorecard["tasks"][ds_name] = ds
            continue
        sp = ds["splits"]
        b_in = ds["legacy_band_names"] if (ds_name == "chesapeake_naip" and adapter._is_legacy_encode) else ds["bands"]
        tr_f = extract(
            adapter.encode, sp["train"]["x"], b_in, ds["dx"], ds["dy"], qa=sp["train"].get("qa")
        )
        sp["train"].pop("x", None)
        sp["train"].pop("qa", None)
        va_f = extract(
            adapter.encode, sp["val"]["x"], b_in, ds["dx"], ds["dy"], qa=sp["val"].get("qa")
        )
        sp["val"].pop("x", None)
        sp["val"].pop("qa", None)
        te_f = extract(
            adapter.encode, sp["test"]["x"], b_in, ds["dx"], ds["dy"], qa=sp["test"].get("qa")
        )
        sp["test"].pop("x", None)
        sp["test"].pop("qa", None)
        gc.collect()
        res = probe(
            tr_f, sp["train"]["mask"], va_f, sp["val"]["mask"], te_f, sp["test"]["mask"],
            sp["val"]["units"], sp["test"]["units"],
            num_classes=ds["num_classes"], ignore_index=ds["ignore_index"], metric_kind=ds["metric_kind"],
            seeds=seeds, epochs=args.epochs,
        )
        res["status"] = "OK"
        res["elapsed_s"] = round(time.perf_counter() - t_s, 1)
        scorecard["tasks"][ds_name] = res
        print(
            f"[SCORECARD] {ds_name} ({res['elapsed_s']}s): "
            f"val={res['val_mean']:.2f}+-{res['val_sd']:.2f}, test={res['test_mean']:.2f}+-{res['test_sd']:.2f}",
            flush=True,
        )
        del tr_f, va_f, te_f
        gc.collect()
        torch.cuda.empty_cache()

    # 3) Layer 2 fast non-blind diagnostics (for automatic Section 5.3 Stop-Condition guard)
    if not args.no_layer2:
        l2 = run_layer2_diagnostics(adapter, ev, run_fewband=args.with_fewband)
        scorecard["layer2"] = l2
        print(f"[SCORECARD] layer2 ({l2['total_elapsed_s']}s): {l2['retrieval']} | {l2['sar_thermal']}", flush=True)

    for ext_name, info in scorecard["missing_external_audit"].items():
        if ext_name not in scorecard["tasks"] and not info["ready"]:
            scorecard["tasks"][ext_name] = {"status": "MISSING_DATA", **info}

    scorecard["total_elapsed_s"] = round(time.perf_counter() - t0, 1)

    if args.calibrate_margins:
        val_map = {}
        if scorecard["tasks"].get("sen12_landslides", {}).get("status") == "OK":
            val_map["sen12_bitemp_real"] = scorecard["tasks"]["sen12_landslides"]["real_bitemp"]["val_scores"]
        for k in ("sen1floods11_s1", "chesapeake_naip", "sen1floods11_s2", "mados", "hls"):
            if scorecard["tasks"].get(k, {}).get("status") == "OK":
                val_map[k] = scorecard["tasks"][k]["val_scores"]
        margins_obj = derive_margins_from_val_repeats(val_map, baseline_name=args.name)
        SCORECARD_DIR.mkdir(parents=True, exist_ok=True)
        MARGINS_FILE.write_text(json.dumps(margins_obj, indent=2), encoding="utf-8")
        print(f"[SCORECARD] Froze non-inferiority margins -> {MARGINS_FILE}", flush=True)

    comparison = None
    if args.compare is not None and args.compare.exists():
        base_sc = json.loads(args.compare.read_text(encoding="utf-8"))
        comparison = compare_scorecards(scorecard, base_sc)
        (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(render_markdown(scorecard, comparison), encoding="utf-8")
    print(f"[SCORECARD DONE] -> {out_dir / 'scorecard.md'} ({scorecard['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
