"""Area intersections on registered, north-up, co-centred crop grids."""
from collections import Counter, defaultdict
import math
import statistics
import numpy as np
from .geometry import eligible, overlay
from .data import Inputs, DEST, V17, read, save, sha


def legal(x,y):
    return (x["site_id"] == y["site_id"] and x["payload"] != y["payload"]
            and eligible(x,y,True))


def support(a,b):
    # Use each native QA pixel intersection once. Coarser tokens define
    # disjoint regions. A straddling fine token is assigned exclusively to
    # its largest intersection (discard its other fragments).
    i,j,w,_ = overlay(a.n,a.pitch,b.n,b.pitch)
    valid = a.q.any(0).numpy().ravel()[i] & b.q.any(0).numpy().ravel()[j]
    i,j,w=i[valid],j[valid],w[valid]
    if not w.size: return None
    def ids(view,ix):
        y,x=divmod(ix,view.n)
        offset=(224-view.n)//2
        return [((y+offset)//s)*(224//s)+(x+offset)//s for s in (4,8,16,32)]
    aa,bb=ids(a,i),ids(b,j)
    # Visit coarser physical pitches first. Pick the deepest compatible
    # fine layer without ever subdividing the coarser side.
    for k in range(3,-1,-1):
        acoarse=a.pitch>=b.pitch
        pc,pf=(a.pitch,b.pitch) if acoarse else (b.pitch,a.pitch)
        r=pc*(4<<k)
        if w.sum()+1.e-6 < 4*0.5*r*r: continue
        for l in range(min(3,k+int(math.log2(pc/pf)+1e-9)),-1,-1):
            c,f=(aa[k],bb[l]) if acoarse else (bb[k],aa[l])
            keys,inv=np.unique(c.astype(np.int64)*3136+f,return_inverse=True)
            mass=np.bincount(inv.ravel(),weights=w)
            coarse,fine=divmod(keys,3136)
            order=np.lexsort((coarse,-mass,fine))
            ix=order[np.unique(fine[order],return_index=True)[1]]
            den=np.bincount(coarse[ix],weights=mass[ix])
            keep=np.flatnonzero(den>=0.5*r*r-1.e-6)
            if len(keep)<4: continue
            area=den[keep]
            eff=area.sum()**2/(area@area)
            if eff<4.: continue
            ix=ix[np.isin(coarse[ix],keep)]
            row=np.searchsorted(keep,coarse[ix])
            return dict(coarse=k,fine=l,a_coarse=bool(acoarse),neff=float(eff),
                        ids=keep,pi=area/area.sum(),row=row,col=fine[ix],
                        weights=mass[ix]/area[row])
    return None


def census19():
    from .runtime import partitions
    from .census import lock
    from .sampling19 import Streams19
    DEST.mkdir(exist_ok=True)
    gate=read(V17/'s79joint_ep00_base_single_phys_73/preflight.json')
    assert gate['passed'] and gate['partitions']==partitions() and len(partitions())==10
    for name in ('availability','index','census'):
        path=V17/(name+'.json')
        assert sha(path)==gate['signature'][name]
        meta=read(path)
        assert meta['version']==17
        meta['version']=19
        if name!='census': save(DEST/path.name,meta)
    d=Inputs()
    grid=read(DEST/'availability.json')['grid']
    assert len(d.m['train'])==3000 and set(d.m['train']).isdisjoint(d.m['h1'])
    stats=defaultdict(lambda:dict(loaded_edges=0,supported_edges=0,rejected_edges=0,
                                   levels=Counter(),eff=[]))
    edges=[]
    for site in sorted(d.m['train']):
        views={}
        cache={}
        for x,y,_ in d.m['eligible'][site]:
            if x not in grid or y not in grid or not legal(d.obs[x],d.obs[y]): continue
            key=d.obs[x]['payload']+'->'+d.obs[y]['payload']
            z=stats[key]; z['loaded_edges']+=1
            a,b=sorted((x,y))
            if (a,b) not in cache:
                for i in (a,b):
                    if i not in views: views[i]=d.get(i)
                cache[a,b]=support(views[a],views[b])
            m=cache[a,b]
            if m is None:
                z['rejected_edges']+=1
                continue
            u,v=m['coarse'],m['fine']
            if (a==x)!=m['a_coarse']: u,v=v,u
            z['levels'][f'C{u}->C{v}']+=1
            z['eff'].append(m['neff'])
            z['supported_edges']+=1
            edges.append([x,y])
    for z in stats.values():
        e=z.pop('eff')
        z['median_neff']=statistics.median(e) if e else None
    summary=dict(version=19,updates=0,sites=len(d.m['train']),directions=stats,
        minimum_coverage=0.5,minimum_neff=4,geometry='registered co-centred native QA grids',
        eligible=len(edges),loaded=sum(z['loaded_edges'] for z in stats.values()))
    save(DEST/'support19.json',dict(**summary,edges=edges))
    meta['v17_ledger']=meta.pop('ledger')
    meta.update(index=sha(DEST/'index.json'),lock=lock(),source_census_sha=sha(path),
                support19=summary,support_sha=sha(DEST/'support19.json'))
    save(DEST/'census.json',meta)
    streams=Streams19(d,grid,True)
    counts=Counter()
    sites=Counter()
    for step in range(12999):
        for a,b in streams.pairs(step):
            counts[d.obs[a]['payload']+'->'+d.obs[b]['payload']]+=1
            sites[d.obs[a]['site_id']]+=1
    assert all(counts[k] for k,z in stats.items() if z['supported_edges'])
    save(DEST/'sampling_plan.json',dict(**summary,exposures=counts,station_count=len(sites),
          max_pairs_per_site=max(sites.values()),median_pairs_per_site=statistics.median(sites.values())))
    print(summary,flush=True)

