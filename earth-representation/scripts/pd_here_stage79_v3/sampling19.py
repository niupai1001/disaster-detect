"""Site-first deterministic rotation. Only registered arrows may run."""
from collections import defaultdict,deque
import random
from .data import DEST,read,sha
from .sampling import Streams
from .support19 import legal


class Streams19(Streams):
    def __init__(self,d,grid,paired,seed=73):
        super().__init__(d,grid,False,seed)
        if not paired: return
        path=DEST/'support20.json'
        assert sha(path)==read(DEST/'census.json')['support_sha']
        self.sites=defaultdict(lambda:defaultdict(list))
        self.edges=set(map(tuple,read(path)['edges']))
        train=set(d.m['train'])
        for a,b in sorted(self.edges):
            x,y=d.obs[a],d.obs[b]
            s=x['site_id']
            assert s in train and legal(x,y) and any((a,b)==(i,j) for i,j,_ in d.m['eligible'][s])
            if (b,a) in self.edges and b<a: continue
            self.sites[s][tuple(sorted((x['payload'],y['payload'])))].append((a,b))
        self.position=0
        self.iterator=self._pairs()

    def _pairs(self):
        rng=random.Random(self.seed+1900)
        cycles={}
        for s,groups in self.sites.items():
            dirs=sorted(groups)
            rng.shuffle(dirs)
            cycles[s]=deque(dirs)
            for edges in groups.values(): rng.shuffle(edges)
        # Alternate orientations across visits. Single-direction records
        # never imply a licence to synthesize their reverse.
        flip=set()
        used=set()
        batch=[]
        while True:
            order=sorted(self.sites)
            rng.shuffle(order)
            order.sort(key=lambda s:s in used)
            for s in order:
                dirs=cycles[s]
                edges=self.sites[s][dirs[0]]
                a,b=edges[0]
                if (b,a) in self.edges and (a,b) not in flip:
                    flip.add((a,b))
                else:
                    if (a,b) in flip:
                        flip.remove((a,b))
                        a,b=b,a
                    edges.append(edges.pop(0))
                dirs.rotate(-1)
                used.add(s)
                batch.append((a,b))
                if len(batch)==20:
                    assert len(used)==20
                    yield batch
                    batch=[]
                    used=set()
