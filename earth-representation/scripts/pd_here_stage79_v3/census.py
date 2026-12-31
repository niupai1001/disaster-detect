from .geometry import *
from pd_here_stage79_v2.batch import frozen,allrows
from collections import defaultdict,Counter
import hashlib
def lock():
 paths=[OUT/'stats.json',OUT/'manifest.json',*sorted(Path(__file__).parent.with_name("pd_here_stage79_v2").glob("*.py"))]
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def census():
 DEST.mkdir(exist_ok=True)
 d=Inputs();stats,bad=frozen();m=d.m
 assert len(m["train"])==3000 and not set(m["train"])&set(m["h1"])
 assert not any(m["audit"][k] for k in ("site_overlap","parent_overlap","forbidden_train","geo_overlap"))
 ledger=defaultdict(Counter);sites=defaultdict(set);vocab=set(); counts=Counter()
 for s in m["train"]:
  for i in m['by'][s]:
   if i not in bad:
    v=d.get(i)
    vocab.update((d.obs[i]['payload'],j) for j in range(len(v.bands)))
  for i,j,g in m['eligible'][s]:
   x,y=d.obs[i],d.obs[j];assert stratum(x,y)!='held'
   if eligible(x,y):
    counts["legal"]+=1;sites["legal"].add(s)
    if abs(days(x,y))<=7 and max(x['window_days'] or 0,y['window_days'] or 0)<=7:
     counts['near']+=1;counts['near_landsat']+=stratum(x,y)=='landsat'
 for ix,(i,es) in enumerate(allrows(d,bad)):
  x=d.obs[i];a=d.get(i);q=visible(a,i,0)
  for j,g in es:
   y=d.obs[j]
   if not eligible(x,y):continue
   b=d.get(j);key=x['payload']+'->'+y['payload'];k=stratum(x,y)
   vs=list(matched(a,b,q,g));z=list(latent(a,b,q))
   for name in ('all',k,key):
    t=ledger[name];t['loaded']+=1
    for tag,n in zip(('value','C2','C3'),(sum(c.size for _,c,_ in vs),len(z[0][0]),len(z[1][0]))):
     t[tag+'_cells']+=n;t[tag+'_edges']+=int(n>0)
     if n:sites[name+'_'+tag].add(x['site_id'])
  if ix%1000==0:print(ix,flush=True)
 for k in ('S2_MSI->SLSTR_LST','S1_SAR->VIIRS_LST'):
  print(k,ledger[k]);assert ledger[k]['value_edges'] and not ledger[k]['C2_edges'] and not ledger[k]['C3_edges']
 print(counts,ledger['all'],flush=True)
 save(DEST/'census.json',dict(lock=lock(),geometry=sha(Path(__file__).with_name('geometry.py')),audit=m['audit'],counts=counts,sites={k:len(v) for k,v in sites.items()},ledger=ledger,vocab=sorted(vocab),seed=0,updates=0))
