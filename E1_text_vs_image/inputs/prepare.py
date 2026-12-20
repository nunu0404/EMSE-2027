"""Prepare blinded (no rating or label) jobs from the archive's main sample."""
import pandas as pd,sys
from pathlib import Path
root=Path(sys.argv[1])
p=pd.read_csv(next(root.rglob('rq1_pairs_9000_seed42.csv')))
d=pd.read_csv(next(root.rglob('rq2_pairs_3000_seed42.csv')))
assert p.protocol_pair_id.nunique()==9000 and p.pair_id.nunique()==9000
p['pilot']=p.pair_id.isin(d.pair_id)
assert p.pilot.sum()==3000
p['label_audit']=False
for _,g in p[p.pilot].groupby(['language','difficulty']):
    p.loc[g.sample(100,random_state=20261216).index,'label_audit']=True
for order in ['AB','BA']:
    a,b=('snippet_i','snippet_j') if order=='AB' else ('snippet_j','snippet_i')
    t=p[['protocol_pair_id','language','pilot','label_audit']].copy()
    t['order']=order
    t['first']=p[a];t['second']=p[b]
    t.to_csv('jobs_'+order+'.csv',index=False)
p[['protocol_pair_id','human_preference','difficulty','pair_id']].to_csv('scoring_key.csv',index=False)
