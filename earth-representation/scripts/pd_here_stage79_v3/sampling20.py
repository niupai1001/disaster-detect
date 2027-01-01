"""Deterministic, support-weighted station rotation on registered arrows."""

import heapq
import math
import random
from collections import Counter, defaultdict

from .data import DEST, Inputs, read, save, sha
from .sampling import Streams
from .support19 import legal, support


class Streams20(Streams):
    def __init__(self, d, grid, paired=True, seed=73):
        super().__init__(d, grid, False, seed)
        if not paired:
            return
        doc = read(DEST / "support20.json")
        self.edges = set(map(tuple, doc["edges"]))
        self.neff = dict(zip(map(tuple, doc["edges"]), doc["effective"], strict=True))
        self.sites = defaultdict(list)
        for x, y in sorted(self.edges):
            assert legal(d.obs[x], d.obs[y])
            if (y, x) in self.edges and x > y:
                continue
            self.sites[d.obs[x]["site_id"]].append((x, y))
        self.position = 0
        self.iterator = self._pairs()

    def _pairs(self):
        # Equal site mass before sqrt support correction. Each site sweeps
        # through shuffled pairs, paying inverse-support cost per visit.
        rng = random.Random(self.seed + 2000)
        heap = []
        for s in sorted(self.sites):
            rng.shuffle(self.sites[s])
            heap.append((rng.random() / 7, s, 0))
        heapq.heapify(heap)
        while True:
            batch = []
            next_visit = []
            for _ in range(10):
                tick, s, k = heapq.heappop(heap)
                edges = self.sites[s]
                if k == len(edges):
                    rng.shuffle(edges)
                    k = 0
                pair = edges[k]
                batch.append(pair)
                next_visit.append(
                    (tick + 1 / math.sqrt(min(49, self.neff[pair])), s, k + 1)
                )
            for item in next_visit:
                heapq.heappush(heap, item)
            yield batch


def census20():
    from .census import lock
    from .runtime import partitions

    old = DEST.parent / "stage79_joint_v19"
    g = read(old / "preflight.json")
    assert g["passed"] and partitions() == g["partitions"] and len(partitions()) == 10
    DEST.mkdir(exist_ok=True)
    for name in ["availability", "index", "census"]:
        p = old / (name + ".json")
        assert sha(p) == g["signature"][name]
        meta = read(p)
        meta["version"] = 20
        if name != "census":
            save(DEST / p.name, meta)
    assert sha(old / "support19.json") == g["support_sha"]
    doc = read(old / "support19.json")
    d = Inputs()
    grid = read(DEST / "availability.json")["grid"]
    ids = set(d.m["train"])
    assert len(ids) == 3000 and ids.isdisjoint(d.m["h1"])
    eff = []
    cache = {}
    for x, y in doc["edges"]:
        s = d.obs[x]["site_id"]
        assert (
            s in ids
            and legal(d.obs[x], d.obs[y])
            and any((x, y) == (i, j) for i, j, _ in d.m["eligible"][s])
        )
        a, b = sorted((x, y))
        if (a, b) not in cache:
            cache[a, b] = support(d.get(a), d.get(b))["neff"]
        eff.append(cache[a, b])
    assert min(eff) >= 4 and len(eff) == 3271
    doc.update(version=20, effective=eff)
    save(DEST / "support20.json", doc)
    meta["support20"] = meta.pop("support19")
    meta["support20"]["version"] = 20
    meta.update(
        lock=lock(),
        index=sha(DEST / "index.json"),
        support_sha=sha(DEST / "support20.json"),
    )
    save(DEST / "census.json", meta)
    s = Streams20(d, grid)
    counts = Counter()
    sites = Counter()
    low = 0
    visited = set()
    for i in range(12999):
        batch = s.pairs(i)
        assert len({d.obs[x]["site_id"] for x, y in batch}) == 10
        for x, y in batch:
            sites[d.obs[x]["site_id"]] += 1
            low += int(s.neff[x, y] < 10)
            for a, b in [(x, y), (y, x)]:
                if (a, b) in s.edges:
                    counts[d.obs[a]["payload"] + "->" + d.obs[b]["payload"]] += 1
                    visited.add((a, b))
    assert len(counts) == 16 and visited == s.edges
    plan = dict(
        version=20,
        exposures=counts,
        station_count=len(sites),
        max_visits=max(sites.values()),
        low_fraction=low / 129990,
        edges=len(visited),
        one_way=sum((b, a) not in visited for a, b in visited),
    )
    assert plan["one_way"] == 27
    save(DEST / "sampling_plan.json", plan)
    print(plan, flush=True)
