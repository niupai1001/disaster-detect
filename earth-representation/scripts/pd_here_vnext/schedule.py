"""Read the frozen 3478-scene panel directly. The two instruments retain separate QA."""

from pathlib import Path
import hashlib, json, random, os
from functools import lru_cache
from dataclasses import replace
import torch
import numpy as np

from .contracts import Grid
from .data import read_pair

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/pd_here_s60"
DEST = OUT / "stage63"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Panel:
    def __init__(self):
        import evaluate_retrieval_300 as ev

        ev._add_paths()
        import encoder_adapter as ea
        from encoder_v4.data import Physics

        self.pad = Physics()
        root = Path(os.environ["LOCALAPPDATA"]) / "pd_here_mmap/cohort3478_0e06975b5611"
        manifest = json.loads((root / "manifest.json").read_bytes())
        assert sha(root / "meta.pt") in json.dumps(manifest)
        meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=False)
        self.geo = meta["geometry"]
        self.tr = meta["train"]
        self.meta = {r["id"]: r for r in meta["scene_meta"]}
        self.bands = {k: tuple(r["band_specs"]) for k, r in self.meta.items()}
        assert len(self.tr) == 3478 and not {r["id"] for r in self.tr} & {
            r["id"] for r in meta["val"]
        }
        self.raw = {
            k: np.memmap(
                root / (k + ".bin"), dtype=meta["shard_specs"][k]["np_dtype"], mode="r"
            )
            for k in ("target", "valid")
        }
        self.batches = []
        for ep in range(1, 81):
            flat = [r["id"] for b in ea.P.ordered_batches(self.tr, ep) for r in b]
            self.batches.append([flat[i : i + 32] for i in range(0, len(flat), 32)])
        assert all(len(b) == 109 and len(b[-1]) == 22 for b in self.batches)
        self.wide = sorted(
            [r["id"] for r in self.tr], key=lambda k: -len(self.bands[k])
        )[:32]
        path = OUT / "stage6_preflight/pairs_frozen_v2_ready.json"
        rows = [
            r
            for r in json.loads(path.read_bytes())["families"]["s2_landsat"]
            if r["dt_days"] == 0
        ]
        assert len(rows) == 1303 and all(r["s2_date"] == r["other_date"] for r in rows)
        self.plan = []
        rng = random.Random(5824)
        queue = []
        for _ in range(80 * 28):
            used = set()
            batch = []
            while len(batch) < 4:
                if not queue:
                    queue = rows.copy()
                    rng.shuffle(queue)
                r = queue.pop()
                keys = {r["s2_id"], r["other_id"]}
                if used & keys:
                    queue.insert(0, r)
                    continue
                used.update(keys)
                batch.append(r)
            self.plan.append(batch)
        self.digest = hashlib.sha256(
            json.dumps(
                self.batches + [[r["id"] for r in b] for b in self.plan]
            ).encode()
        ).hexdigest()
        assert (
            self.digest
            == json.loads((OUT / "stage60/verified.json").read_bytes())["data_sha"]
        )
        self.identity = [self.digest, sha(path), sha(root / "manifest.json")]
        spec = ev._build_sensor_specs()
        self.spec = tuple(spec["S2_10b"]), tuple(spec["LANDSAT8_OLI_7b"][1:7])
        self.resident = None
        assert all(b.center.summary for r in self.tr for b in self.bands[r["id"]])
        self.width = max(len(self.bands[r["id"]]) for r in self.tr)

    def preload(self):
        # Keep original fp32 data. No quantization or stochastic preparation.
        self.resident = {}
        for k, x in self.raw.items():
            dst = torch.empty(
                len(x),
                dtype=torch.bool if k == "valid" else torch.float32,
                device="cuda",
            )
            for off in range(0, len(x), 2**24):
                dst[off : off + 2**24].copy_(
                    torch.from_numpy(x[off : off + 2**24].copy())
                )
            self.resident[k] = dst

    def single(self, step, wide=False):
        ep, st = divmod(step, 109)
        rows = self.wide if wide else self.batches[ep][st]
        width = max(len(self.bands[k]) for k in rows)
        layouts = tuple(
            self.bands[k] + (self.pad,) * (width - len(self.bands[k])) for k in rows
        )

        def load(key):
            if self.resident is not None:
                return self.gather(tuple(rows), width, key)
            dst = np.zeros((len(rows), 3136, width, 16), dtype=self.raw[key].dtype)
            for i, k in enumerate(rows):
                e = self.meta[k]["fields"][key]
                dst[i, :, : len(self.bands[k])] = self.raw[key][
                    e["offset"] : e["offset"] + e["count"]
                ].reshape(e["shape"])
            return torch.from_numpy(dst).cuda()

        x, q = load("target"), load("valid")
        grids = tuple(
            Grid(14, 16 * dx, 16 * dy)
            for dy, dx in (self.geo[k]["spacing_yx_m"] for k in rows)
        )
        return x, q, layouts, grids, self.hidden(q, layouts, step)

    def gather(self, rows, width, key):
        src = self.resident[key]
        info = torch.tensor(
            [(self.meta[k]["fields"][key]["offset"], len(self.bands[k])) for k in rows],
            dtype=torch.long,
            device="cuda",
        )
        j = torch.arange(width, device="cuda")
        ix = (
            info[:, 0, None, None] // 16
            + torch.arange(3136, device="cuda")[None, :, None] * info[:, 1, None, None]
            + j
        )
        ok = j < info[:, 1, None, None]
        return src.view(-1, 16)[ix.masked_fill(~ok, 0)].masked_fill(~ok[..., None], 0)

    def hidden(self, q, layouts, step):
        g = torch.Generator(device=q.device).manual_seed(580000 + step * 2)
        n, _, b, _ = q.shape
        valid = q.any((1, 3))
        identity = (torch.rand(n, 5, device=q.device, generator=g)[:, 3] < 0.25) & (
            valid.sum(1) >= 2
        )
        order = torch.rand(n, 196, device=q.device, generator=g).argsort().argsort()
        shared = order[:, None, :] < 98
        score = torch.rand(n, 3, 196, device=q.device, generator=g).masked_fill(
            shared, 2.0
        )
        selected = shared | (score.argsort().argsort() < 49)
        slots = []
        drops = []
        rng = random.Random(594000 + step * 7)
        for layout, legal in zip(
            layouts, torch.cat([valid, identity[:, None]], 1).tolist()
        ):
            idx = [j for j, ok in enumerate(legal[:-1]) if ok]
            slot, wl = grouping(layout, tuple(idx))
            slots.append(slot)
            keep = set(idx)
            if legal[-1]:
                count = len(idx)
                u = rng.random() if count >= 6 else 1.0
                if u < 1 / 3:
                    keep = {j for j in idx if wl[j] <= 1.2}
                elif u < 2 / 3:
                    keep = {
                        min(idx, key=lambda j: abs(wl[j] - w))
                        for w in (0.490, 0.560, 0.665, 0.842)
                    }
                if not 3 <= len(keep) < count:
                    keep = set(
                        rng.sample(idx, rng.randint(3 if count >= 6 else 1, count - 1))
                    )
            drops.append([j in idx and j not in keep for j in range(b)])
        slot = torch.tensor(slots, device=q.device)
        mask = selected.gather(1, slot[:, :, None].expand(-1, -1, 196)).transpose(1, 2)
        return (mask & ~identity[:, None, None]) | torch.tensor(drops, device=q.device)[
            :, None
        ]

    @lru_cache(40)
    def pair_cpu(self, index):
        rows = self.plan[index]
        pairs = [read_pair(ROOT, r, *self.spec, "cpu") for r in rows]

        def stack(k):
            v = [pair[k] for pair in pairs]
            assert all(o.grid == v[0].grid for o in v)
            return replace(
                v[0],
                x=torch.cat([o.x for o in v]),
                qa=torch.cat([o.qa for o in v]),
                obs_id=tuple(o.obs_id for o in v),
            )

        return stack(0), stack(1)

    def pair(self, step):
        ep, st = divmod(step, 109)
        index = ep * 28 + st // 4
        a, b = [replace(o, x=o.x.cuda(), qa=o.qa.cuda()) for o in self.pair_cpu(index)]
        ids = torch.tensor(
            [
                [
                    int((r["lon"] + 180) * 10) * 2000 + int((r["lat"] + 90) * 10),
                    r.get("event_id", -1),
                ]
                for r in self.plan[index]
            ],
            device="cuda",
        )
        return a, b, ids


@lru_cache(4096)
def grouping(layout, idx):
    from pd_here_stage8_masking import groups
    from pd_here_stage5_masking import _band_center_um

    wl = [_band_center_um(b) or 0.0 for b in layout]
    slot = [0] * len(layout)
    if idx:
        for group, part in enumerate(groups(tuple(layout[i] for i in idx))):
            for j in part:
                slot[idx[j]] = group
    return slot, wl
