"""Random-access single epochs and deterministic, direction-balanced edge cycles."""

from collections import Counter, defaultdict, deque
import random

from .geometry import eligible

QUOTA = (10, 5, 3, 2)
OPTICAL = {
    "S2_MSI",
    "L8_OLI",
    "L9_OLI2",
    "L5_TM",
    "L7_ETM",
    "MODIS_AQUA",
    "MODIS_TERRA",
}


def bucket(n, payload):
    if n == 224:
        return int(payload not in OPTICAL)
    if 88 <= n <= 128:
        return 2
    if n <= 75:
        return 3
    raise ValueError((n, payload))


class Streams:
    def __init__(self, d, grid, paired=False, seed=73, latent=True):
        self.seed, self.grid, self.obs = seed, grid, d.obs
        self.pools = [defaultdict(list) for _ in QUOTA]
        self.steps = len(d.m["train"]) // 20
        for site in d.m["train"]:
            for k in d.m["by"][site]:
                if k in grid:
                    self.pools[bucket(grid[k][0], d.obs[k]["payload"])][site].append(k)
        self.full = [i for group in self.pools[0].values() for i in group]
        if paired:
            from .data import read, DEST

            index = read(DEST / "index.json")
            unavailable = set(map(tuple, index["no_support" if latent else "no_value"]))
            self.directions = defaultdict(list)
            for site in d.m["train"]:
                for x, y, g in d.m["eligible"][site]:
                    if (
                        x in grid
                        and y in grid
                        and (x, y) not in unavailable
                        and eligible(d.obs[x], d.obs[y], d.exclude)
                    ):
                        self.directions[
                            d.obs[x]["payload"], d.obs[y]["payload"]
                        ].append((x, y, g))
            self.iterator = self._pairs()
            self.position = 0

    def single(self, epoch):
        rows = []
        queues = []
        for i, pool in enumerate(self.pools):
            # Continuous rotation over shuffled site cycles, independent of resume.
            def stream(i=i, pool=pool):
                k = epoch * self.steps * QUOTA[i]
                cycle, offset = divmod(k, len(pool))
                while True:
                    sites = sorted(pool)
                    random.Random(f"{self.seed}:{i}:{cycle}").shuffle(sites)
                    for site in sites[offset:]:
                        ids = pool[site]
                        yield ids[cycle % len(ids)]
                    offset = 0
                    cycle += 1

            queues.append(stream())
        for step in range(self.steps):
            seen = set()
            batch = []
            for count, q in zip(QUOTA, queues):
                for _ in range(count):
                    for attempt in range(16):
                        k = next(q)
                        o = self.obs[k]
                        keys = (o["site_id"], o.get("parent_product") or k)
                        if not seen.intersection(keys):
                            break
                    seen.update(keys)
                    batch.append((k, []))
            random.Random(f"{self.seed}:{epoch}:{step}").shuffle(batch)
            rows.extend(batch)
        return rows

    def _pairs(self):
        # Shuffle each direction once per sweep. Smooth quotas between uniform
        # directions and uniform edges. Defer colliding sources, never drop edges.
        rng = random.Random(self.seed + 169)
        queues = {k: deque() for k in self.directions}
        ticks = Counter()
        groups = [
            [k for k in sorted(queues) if (k[0] == k[1]) == same]
            for same in (False, True)
        ]
        stride = {k: len(self.directions[k]) ** -0.65 for k in queues}
        while True:
            used = set()
            batch = []
            for keys in groups:
                for _ in range(10):
                    for key in sorted(keys, key=lambda x: ticks[x]):
                        q = queues[key]
                        if not q:
                            edges = self.directions[key][:]
                            rng.shuffle(edges)
                            q.extend(edges)
                        for _ in range(len(q)):
                            if q[0][0] not in used:
                                break
                            q.rotate(-1)
                        if q[0][0] not in used:
                            break
                    else:
                        raise ValueError("Too few distinct legal sources")
                    x, y, g = q.popleft()
                    used.add(x)
                    batch.append((x, [(y, g)]))
                    ticks[key] += stride[key]
            yield batch

    def pairs(self, step):
        if step < self.position:
            raise ValueError("Pair sequence must be monotone")
        while self.position <= step:
            rows = next(self.iterator)
            self.position += 1
        return rows

    def audit(self, counts):
        n = sum(counts.values())
        freq = sorted(counts.get(i, 0) for i in self.full)
        return dict(
            sites=len({self.obs[k]["site_id"] for k in counts}),
            buckets=[
                sum(
                    c
                    for k, c in counts.items()
                    if bucket(self.grid[k][0], self.obs[k]["payload"]) == j
                )
                for j in range(4)
            ],
            optical_repeats={
                str(p): freq[round((len(freq) - 1) * p)] for p in (0.5, 0.95, 1)
            },
            qa_canvas=sum(c * self.grid[k][1] for k, c in counts.items()) / max(n, 1),
        )
