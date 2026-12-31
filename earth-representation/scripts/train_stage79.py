"""One 5K/16 Stage 79 screen, encoder ABI identical to P1A."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from collections import Counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import torch
from pd_here import SHA, h1, train as tr
from pd_here.spec import config, groups, identity, save, load_encoder
from pd_here_stage79.model import SPEC, create, fit_response
from encoder_v3.latent_response.tvlp_writer import RunWriter

RUN = "s79_5k16_f"
DEST = tr.DEST.parent / "stage79"
FOLDER = DEST / RUN
VIEW = ROOT / "training-runs/pd_here/viewer" / RUN
KEYS = ("fine", "deep", "self_f", "cross_x", "cross_f", "total")


def signature():
    h = hashlib.sha256(identity().encode())
    for p in [
        Path(__file__),
        Path(__file__).parent / "pd_here_stage79/model.py",
        *sorted((ROOT / "scripts/pd_here_stage76").glob("*.py")),
    ]:
        h.update(p.read_bytes())
    return (
        h.hexdigest(),
        SHA,
        dict(architecture="s79_physical_fit_context_v1", **config(SPEC)),
    )


def product(net, folder, i, tag=None):
    path = save(net, folder, i, tag)
    for f in (path, path.with_name(path.name.replace("ema_", "online_"))):
        ck = torch.load(f, map_location="cpu", weights_only=True)
        ck.update(stage79=signature(), run=RUN)
        tmp = f.with_suffix(".tmp")
        torch.save(ck, tmp)
        tmp.replace(f)
    return path


def batches(*args, **kwargs):
    # Preserve the complete target batch for identical BF16 teacher reductions.
    for b, p in tr.lean_batches(*args, **kwargs):
        if p is not None:
            p.used_latent_dst = list(range(len(p.dst.views)))
        yield b, p


def check(data):
    import statistics
    from tempfile import TemporaryDirectory

    net = create().train()
    opt = groups(net, SPEC)
    assert len(data.split["train"]) == 5000 and len(data.split["h1"]) == 359
    with TemporaryDirectory(dir=DEST) as tmp:
        path = product(net, Path(tmp), 0)
        enc, ck = load_encoder(path)
        assert ck["stage79"] == signature()
        b, p = next(batches(data, data.plan(10), 10, end=1))
        with torch.no_grad():
            levels = enc.pyramid(b.x, b.visible, b.layouts, prepared=tr.lengths(b))[0]
            assert [x.shape[-1] for x in levels] == [128, 256, 512, 1024]
            fake = torch.where(b.visible, b.x, torch.full_like(b.x, 91))
            assert torch.equal(
                enc.tokens(fake, b.visible, b.layouts, tr.lengths(b)),
                enc.tokens(b.x, b.visible, b.layouts, tr.lengths(b)),
            )
            deep = net.readout(levels, True)

            class Audit:
                calls = 0

                def response(self, net, pair, deep, q, pred, y):
                    assert torch.isfinite(pred).all()
                    self.calls += 1

                def latent(self, *args):
                    pass

            audit = Audit()
            tr.pair_losses(net, p, levels, deep, audit)
            assert audit.calls == 1
            src = net.head.describe(p.src.views, p.src.layouts)
            dst = net.head.describe(p.dst.views, p.dst.layouts)
            zero = fit_response(src, dst, p.src.available, torch.zeros_like(p.src.comp))
            assert not zero[..., :64].any() and torch.isfinite(zero).all()
            q = torch.randn(3, 256, device="cuda")
            x = torch.randn_like(q)
            geo = torch.zeros(3, 4, device="cuda")
            assert not net.head.cross(torch.cat([x, x], -1), q, geo)[:, 1].any()
        del enc, ck, levels, deep
        from copy import copy

        mini = copy(data)
        mini.split = {**data.split, "h1": data.split["h1"][:2]}
        assert h1.evaluate(mini, net.eval())["groups"]
        net.train()
        print("encoder, hidden isolation, context and response OK", flush=True)
        rng = torch.cuda.get_rng_state()

        def replay(accel):
            torch.cuda.set_rng_state(rng)
            m = tr.step(net, opt, (b, p), 2500, 4000, update=False, accel=accel)
            grad = {
                k: v.grad.clone()
                for k, v in net.named_parameters()
                if k
                in (
                    "head.kernel.weight",
                    "head.response.2.weight",
                    "encoder.entry.U",
                    "readout.base.coarse.0.weight",
                )
            }
            assert len(grad) == 4 and all(
                torch.isfinite(g).all() and g.abs().max() > 0 for g in grad.values()
            )
            return torch.stack([m[k] for k in KEYS]), grad

        ref, g = replay(None)
        accel = tr.GraphAccel(net)
        actual, h = replay(accel)
        print("eager/graph", ref.tolist(), actual.tolist(), flush=True)
        torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-5)
        for k in g:
            torch.testing.assert_close(h[k], g[k], rtol=1e-3, atol=1e-5)
        tr.checkpoint(Path(tmp) / "resume.pt", net, opt, 0, signature(), [], {})
        assert tr.restore(Path(tmp) / "resume.pt", net, opt, signature())[0] == 0
    print("gradient and restore OK", flush=True)
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for j, pkg in enumerate(batches(data, data.plan(10), 10, start=232)):
        torch.cuda.synchronize()
        start = time.perf_counter()
        metrics = tr.step(net, opt, pkg, 2500 + j, 4000, update=False, accel=accel)
        torch.cuda.synchronize()
        if j >= 4:
            timings.append(1000 * (time.perf_counter() - start))
    assert not opt.state and len(timings) == 14
    report = dict(
        signature=signature(),
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        updates=0,
        losses=dict(zip(KEYS, actual.tolist())),
        ms=timings,
        median_ms=statistics.median(timings),
        step_std_ms=statistics.pstdev(timings),
        scenes_s=20000 / statistics.median(timings),
        peak_GiB=torch.cuda.max_memory_reserved() / 2**30,
        passed=True,
    )
    tr.write(DEST, "preflight", report)
    print(json.dumps(report), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "train", "h1"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.device_count() == 1
    DEST.mkdir(exist_ok=True)
    data = tr.CompactData()
    if args.action == "check":
        return check(data)
    sig = signature()
    path = FOLDER / "resume.pt"
    if args.action == "h1":
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert ck["signature"] == sig and ck["step"] == 4000
        net = create(False)
        net.load_state_dict(ck["net"])
        result = h1.evaluate(data, net.eval())
        result.update(spec=sig[2], step=4000, split=SHA)
        return tr.write(FOLDER, "h1_cond", result)
    gate = json.loads((DEST / "preflight.json").read_bytes())
    assert gate["passed"] and gate["gpu"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    assert gate["signature"] == json.loads(json.dumps(sig))
    net = create().train()
    opt = groups(net, SPEC)
    accel = tr.GraphAccel(net)
    FOLDER.mkdir(exist_ok=args.resume)
    meta = dict(
        run_id=RUN,
        parent="s76_p1_5k16_f",
        git_head=tr.git_head(),
        signature=sig,
        dataset_id="eo30k_5k_v1",
        dataset_name="EO-30K 5K v1",
        preflight=gate,
        authorization="current subset model screen",
        selection="EMA last Scorecard, online H1",
        workers=4,
        parameters=tr.parameter_manifest(net, opt),
    )
    if args.resume:
        i, history, tracker = tr.restore(path, net, opt, sig)
    else:
        i, history, tracker = 0, [], {}
        tr.write(FOLDER, "config_snapshot", meta)
        product(net, FOLDER, 0)
    from pd_here_stage73.batch import peers, prepare

    panel = tr.frozen_panel()
    probe = prepare([peers(panel, "s2_landsat", k)[0] for k in range(16)], 0, full=True)
    formulas = dict(
        fine="masked pixel Huber",
        deep="masked C2 Huber",
        self_f="EMA source C2/C3 Huber",
        cross_x="area weighted response Huber + conditional centered Huber",
        cross_f="EMA target C2/C3 Huber",
        total="fine + .5 deep + sf self_f + cf (cross_x + .5 cross_f)",
        batch_total="step total",
    )
    metrics = {
        k: dict(
            name=k,
            direction="min",
            role="loss",
            split="train",
            unit="normalized",
            canonical_name=k,
            definition=f + " / EO30K frozen 5K P1A QA and mask",
            aggregation="valid sources, mean active steps"
            if k != "batch_total"
            else "single step",
        )
        for k, f in formulas.items()
    }
    with RunWriter(
        VIEW,
        experiment=dict(id=meta["dataset_id"], name=meta["dataset_name"]),
        variant=dict(
            id=RUN,
            kind="modification",
            name="Stage 79 联合卷积与相对响应预测",
            description="P1A + physical fit and background/local readout",
        ),
        config=meta,
        metrics=metrics,
        charts=["total", "cross_x", "cross_f", "self_f"],
        resume=args.resume,
    ) as writer:
        assert i % 250 == 0
        for epoch in range(i // 250, 16):
            start = time.perf_counter()
            sums, seen = {}, Counter()
            torch.cuda.reset_peak_memory_stats()
            for pkg in batches(
                data, data.plan(epoch), epoch, latent=epoch >= 5, need_pair=epoch >= 5
            ):
                m = tr.step(
                    net,
                    opt,
                    pkg,
                    i,
                    4000,
                    diag=i % 250 == 0,
                    grad_tracker=tracker,
                    accel=accel,
                )
                for k, v in m.items():
                    sums[k] = sums.get(k, 0) + v
                    seen[k] += 1
                i += 1
                if i == 1 or i % 25 == 0:
                    writer.log(i, dict(batch_total=float(m["total"])))
                    tr.write(
                        FOLDER,
                        "progress",
                        dict(
                            step=i,
                            epoch=epoch + 1,
                            gpu=gate["gpu"],
                            loss=float(m["total"]),
                        ),
                    )
            assert i == (epoch + 1) * 250
            row = {k: float(v) / seen[k] for k, v in sums.items()}
            with torch.random.fork_rng(devices=[0]):
                row.update(
                    online_fixed=tr._fixed_probe_cached(net.encoder, probe),
                    ema_fixed=tr._fixed_probe_cached(net.teacher, probe),
                )
            row.update(
                epoch=epoch + 1,
                step=i,
                weights=tr.weights(i - 1, "f"),
                seconds=time.perf_counter() - start,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            history.append(row)
            if epoch + 1 in (5, 16):
                product(net, FOLDER, i, f"ep{epoch + 1:02d}")
            if i == 4000:
                product(net, FOLDER, i)
            tr.checkpoint(path, net, opt, i, sig, history, tracker)
            tr.write(FOLDER, "history", history)
            tr.write(FOLDER, "first_nonzero_grad_epoch", tracker)
            writer.log(i, {k: row[k] for k in KEYS if k in row}, epoch=epoch + 1)
            tr.write(
                FOLDER, "status", dict(status="DONE" if i == 4000 else "RUNNING", **row)
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
