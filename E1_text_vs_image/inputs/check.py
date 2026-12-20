from pathlib import Path
import csv,sys
root=Path(sys.argv[1])
def read(p,k):
    with open(p,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    d={x[k]:x for x in rows}
    assert len(d)==len(rows)
    return d
p=read(root/'data/pairs/rq1_pairs_9000_seed42.csv','protocol_pair_id')
s=read(root/'data/snippets/snippets_552_with_human_ratings.csv','rq0_id')
assert len(p)==9000 and len(s)==552
dig={Path(x.strip()[66:]).stem:x[:64] for x in open('replay.sha256') if x.strip().endswith('.png')}
for order in ['AB','BA']:
    q=read('jobs_'+order+'.csv','protocol_pair_id')
    assert p.keys()==q.keys()
    for k,x in p.items():
        a,b=x['snippet_i'],x['snippet_j']
        assert dig[a]==x['image_i_sha256'] and dig[b]==x['image_j_sha256']
        assert s[a]['raw_code'] and s[b]['raw_code']
        assert (q[k]['first'],q[k]['second'])==((a,b) if order=='AB' else (b,a))
        assert q[k]['order']==order and q[k]['language']==x['language']
    for lang in ['java','python','cuda']:
        assert sum(j['language']==lang and j['pilot']=='True' for j in q.values())==1000
print('Validated 18,000 jobs and both image hashes against the replay inventory')
