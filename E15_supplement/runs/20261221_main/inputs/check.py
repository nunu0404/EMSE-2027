import csv,sys,math,collections,numpy as np
from pathlib import Path
out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
data=collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
 if r['scope']=='full':data[r['model_key']].append(r)
assert len(data)==5
assert all({tuple(sorted((x["snippet_i"],x["snippet_j"]))) for x in rows}=={tuple(sorted((x["snippet_i"],x["snippet_j"]))) for x in data["qwen"]} for rows in data.values())
c=csv.writer(open(out/'coverage.csv','w')); c.writerow(['judge','run','coverage_pct','accuracy_macro_pct','missing','ties'])
d=csv.writer(open(out/'agreement.csv','w'));d.writerow(['judge','n','both_accept','text_only_accept','image_only_accept','both_defer','expected_discordance','kappa','lo','hi'])
for model,rows in data.items():
 assert len(set(r['protocol_pair_id'] for r in rows))==len(rows)==8809
 langs=[[r for r in rows if r['language']==l] for l in ['java','python','cuda']]
 assert sum(map(len,langs))==8809
 for t in ['text','image_rerun','image_archive']:
  acc=[];miss=ties=0
  for group in langs:
   ranked=[]
   for r in group:
    m=float(r[t+'_content_margin_c'] or 'nan')
    miss+=not math.isfinite(m);ties+=m==0
    ranked.append((-abs(m) if math.isfinite(m) else math.inf,r['protocol_pair_id'],int(r[t+'_avg_correct']=='True')))
   v=[i[2] for i in sorted(ranked)]
   def at(q):
    n=q*len(v);i=int(n);return (sum(v[:i])+(v+[0])[i]*(n-i))/n
   acc.append([at(q/100) for q in (25,50,75,100)])
  for q,x in zip((25,50,75,100),np.mean(acc,axis=0)):c.writerow([model,t,q,round(100*x,6),miss,ties])
 rng=np.random.default_rng(20261221)
 counts=np.zeros((10001,4))
 for group in langs:
  keys,ix=np.unique([[r['cluster_i'],r['cluster_j']] for r in group],return_inverse=True);i,j=ix.reshape(-1,2).T
  assert (i!=j).all()
  codes=np.array([2*(r['text_accepted']=='False')+(r['image_rerun_accepted']=='False') for r in group])
  counts[0]+=np.bincount(codes,minlength=4)
  for s in range(1,10001,200):
   w=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=200)
   z=w[:,i]*w[:,j]
   for b in range(4):counts[s:s+200,b]+=z[:,codes==b].sum(axis=1)
 n=counts.sum(axis=1);a,b,e,f=counts.T
 expected=((a+b)*(b+f)+(a+e)*(e+f))/n
 k=1-(b+e)/expected
 d.writerow([model,int(n[0]),*map(int,counts[0]),expected[0],k[0],*np.quantile(k[1:],[.025,.975])])
