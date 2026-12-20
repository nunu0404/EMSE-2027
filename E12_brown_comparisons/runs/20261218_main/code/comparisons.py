"""Descriptive study audit. Optional --prepare creates local blinded inputs."""
from pathlib import Path
import hashlib, sys, urllib.request
import pandas as pd
root=Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
def read(name,file_id,sha):
    path=root/(name+'.csv')
    if not path.exists():
        data=urllib.request.urlopen('https://osf.io/download/'+file_id+'/?direct=1',timeout=90).read()
        if hashlib.sha256(data).hexdigest()!=sha: raise ValueError(name)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha: raise ValueError(name)
    return pd.read_csv(path)
d=read('decisions','wb6pj','92147c8b386ca04288fd16dc89f7d470222bc97f1602a2f62420bce82b7a45d8')
a,b=d.chosen,d.notChosen
freq=pd.concat([a,b]).value_counts()
assert not d.excluded.any() and d.JudgeId.nunique()==20 and d.groupby('JudgeId').size().eq(40).all()
assert len(d)==len({tuple(sorted(pair)) for pair in zip(a,b)})==800 and (a!=b).all()
assert (len(freq),freq.min(),freq.max())==(80,19,22)
print('20 participants, 40 decisions each, 800 unique unordered pairs, 80 methods with 19-22 appearances')
if '--prepare' in sys.argv:
    import random,json
    r=read('rank','kzqjh','f717429c55f9c384f6e24ab834dd55b6fc82d19485a2fab59a2ff9e01bbbc345')
    m=read('methods','678a7ae8555081ebffc0df32','c0520f379b9ae1e77d21401596257f25b670aa08e490f2f2b29e51ea423ff0a5')
    assert r.QRCode.is_unique and r.Id.is_unique and set(freq.index)==set(r.QRCode)
    source=m.set_index('SubmissionNum',verify_integrity=True).SourceCode
    rng=random.Random(42)
    ids=sorted(freq.index);rng.shuffle(ids)
    keys={q:'M%03d'%i for i,q in enumerate(ids)}
    code={keys[q]:source.loc[int(s.removeprefix('submission'))] for q,s in zip(r.QRCode,r.Id)}
    assert len(set(code.values()))==80 and all(x.strip() for x in code.values())
    (root/'code.json').write_text(json.dumps(code,sort_keys=True,indent=2))
    rows=[];labels=[]
    for n,i in enumerate(rng.sample(range(len(d)),len(d))):
        x,y=sorted([keys[a[i]],keys[b[i]]])
        pid='P%04d'%n
        rows.append([pid,x,y]);labels.append([pid,keys[a[i]],d.JudgeId[i]])
    pd.DataFrame(rows,columns=['pair','X','Y']).to_csv(root/'pairs.csv',index=False)
    pd.DataFrame(labels,columns=['pair','winner','judge']).to_csv(root/'heldout.csv',index=False)
