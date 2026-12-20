"""Paired secondary analysis of blur and type size. No new model calls."""
import sys,json,re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
root=Path(sys.argv[1]);rq=root/'results/rq2_reliability'
ext=rq/'reduced_grid_extensions/blur12_extension'
def read(f):return pd.read_csv(f,keep_default_na=False)
p=read(root/'data/pairs/rq2_pairs_3000_seed42.csv').set_index('protocol_pair_id')
s=read(root/'data/snippets/snippets_552_with_human_ratings.csv').set_index('rq0_id').raw_code
g=s.str.split().str.join(' ')
assert len(p)==3000 and p.index.is_unique
assert (read(ext/'replay_gate/replay_comparison.csv').parsed_choice_identical==120).all()
base='monokai_dark__fs20__wrap80__lnon'
conds={base:'base',base.replace('20','24'):'font',base.replace('80','60'):'wrap',**{f'gaussian_sigma_{i}':str(i) for i in [1,2,4]}}
models={'qwen':'Qwen2.5-VL-7B','gemma':'Gemma-3-12B','gemma4':'Gemma4-12B','internvl3_5':'InternVL3.5-8B','internvl':'InternVL3-8B'}
summ=read(ext/'summary/cell_summary.csv').set_index(['model','language','condition'])
old=read('render.csv').set_index(['model','language','factor'])
stats=[];trans=[];effects=[];compare=[]
for m,name in models.items():
    rows=[]
    def add(c,i,o,a,b,v):
        if c not in conds:return
        rows.append((conds[c],i,o,a,b,v if v in ['A','B'] else ''))
    if m in ['qwen','internvl']:
        pat='Qwen' if m=='qwen' else 'OpenGV'
        paths=list(rq.glob('raw_inference/*/raw/'+pat+'*full_20260721.jsonl'))
    else:
        ab=read(next((rq/'reduced_grid_3models').rglob(name+'_pair_level.csv')))
        for x in ab.itertuples():
            if m!='gemma4':
                for order,first,second,sel in [('AB',x.snippet_i,x.snippet_j,x.selected_ab),('BA',x.snippet_j,x.snippet_i,x.selected_ba)]:
                    assert sel in ('',first,second)
                    add(x.condition,x.pair_id,order,first,second,{first:'A',second:'B'}.get(sel,''))
                continue
            add(x.condition,x.pair_id,'AB',x.snippet_first_ab,x.snippet_second_ab,x.parsed_choice_ab)
            add(x.condition,x.pair_id,'BA',x.snippet_first_ba,x.snippet_second_ba,x.parsed_choice_ba)
        paths=[ext/'raw_calls'/({'gemma':'gemma3','gemma4':'gemma4','internvl3_5':'internvl35'}[m]+'_blur12_raw.jsonl')]
    for f in paths:
        for line in f.open():
            j=json.loads(line)
            add(j['condition'],j['pair_id'],j['order'],j['snippet_first'],j['snippet_second'],j['parsed_choice'])
    calls=pd.DataFrame(rows,columns=['condition','pair','order','a','b','vote'])
    assert len(calls)==36000 and not calls.duplicated(['condition','pair','order']).any(),(m,len(calls))
    states={};chosen={};ok={}
    for condition in ['base','1','2','4','font','wrap']:
        c=calls[calls.condition==condition]
        picks=[]
        for order in ['AB','BA']:
            d=c[c.order==order].set_index('pair').loc[p.index]
            assert (d.a==(p.snippet_i if order=='AB' else p.snippet_j)).all()
            assert (d.b==(p.snippet_j if order=='AB' else p.snippet_i)).all()
            picks.append(np.select([d.vote=='A',d.vote=='B'],[d.a,d.b],default=''))
        a,b=picks;parsed=(a!='')&(b!='');valid=parsed&(a==b);correct=valid&(a==p.human_preference.values)
        states[condition]=np.where(valid,np.where(correct,'correct','wrong'),'deferred')
        ok[condition]=valid;chosen[condition]=a
        both=ok['base']&valid
        for lang in ['java','python','cuda','all']:
            l=(p.language==lang).values if lang!='all' else np.ones(len(p),bool)
            n=l.sum();v=(valid&l).sum();k=(correct&l).sum()
            if condition in ('1','2') and lang!='all':
                chk=summ.loc[(name,lang,'gaussian_sigma_'+condition)]
                assert (v,k)==(chk.n_valid,chk.n_correct_valid)
            if condition not in ('1','2'):
                chk=old.loc[(m,lang,'blur' if condition=='4' else condition)]
                assert (v,k)==(round(n*(1-chk.reject)),round(n*chk.effective))
            stats.append([m,condition,lang,n,v,k,(~parsed&l).sum(),((a!=b)&parsed&l).sum(),v/n,k/v,k/n,(both&l).sum(),(both&l&(a!=chosen['base'])).sum(),(c.vote=='A').sum()/max(1,(c.vote!='').sum()) if lang=='all' else None])
        for x in ['correct','wrong','deferred']:
            for y in ['correct','wrong','deferred']:
                trans.append([m,condition,x,y,((states['base']==x)&(states[condition]==y)).sum()])
    joint=ok['base']&ok['wrap']&ok['4']&ok['font']
    compare.append([m,joint.sum(),*[(joint&(chosen[c]!=chosen['base'])).sum() for c in ['font','wrap','4']]])
    rng=np.random.default_rng(20261217);boot=[]
    metrics=np.column_stack([np.column_stack([ok[c],states[c]=='correct']).astype(float)-np.column_stack([ok['base'],states['base']=='correct']).astype(float) for c in ['1','2','4','font','wrap']])
    for lang,group in p.groupby('language'):
        ids=np.array([group.snippet_i.map(g),group.snippet_j.map(g)])
        keys,inv=np.unique(ids,return_inverse=True);i,j=inv.reshape(2,-1)
        w=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=2000)
        wt=w[:,i]*w[:,j];wt[:,i==j]=w[:,i[i==j]]
        boot.append((np.einsum('ij,jk->ik',wt,metrics[p.index.get_indexer(group.index)]))/wt.sum(1,keepdims=True))
    for col,(est,draw) in enumerate(zip(metrics.mean(0),np.mean(boot,axis=0).T)):
        effects.append([m,['1','2','4','font','wrap'][col//2],['coverage','yield'][col%2],100*est,*np.quantile(100*draw,[.025,.975])])
def save(data,labels,file):pd.DataFrame(data,columns=labels.split()).to_csv(file+'.csv',index=False)
save(stats,'model setting language n accepted correct parse_failed_pairs disagree coverage accepted_accuracy yield jointly_accepted reversals first_fraction_all','legibility')
save(trans,'model setting before after count','legibility_transitions')
save(effects,'model setting metric delta_pp lower upper','legibility_intervals')
save(compare,'model common_n font_reversals wrap_reversals blur4_reversals','legibility_common')
def score(x,y):
    def toks(z):return Counter(re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\sA-Za-z_0-9]',z))
    a,b=toks(x),toks(y)
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
ocr=read(rq/'audit/blur_ocr_raw.csv')
assert len(ocr)==240 and not ocr.duplicated(['engine','rq0_id','condition']).any()
ocr['source_f1']=[score(s[i],t) for i,t in zip(ocr.rq0_id,ocr.ocr_text)]
ocr['empty']=ocr.ocr_text.str.strip()==''
paired=read(rq/'audit/blur_ocr_pairwise.csv')
assert np.allclose([score(a,b) for a,b in zip(paired.baseline_ocr,paired.ocr_text)],paired.token_f1_vs_clean_ocr)
r=ocr.merge(paired[['engine','rq0_id','condition','token_f1_vs_clean_ocr']],on=['engine','rq0_id','condition'],how='left',validate='one_to_one')
r.groupby(['engine','condition']).agg(n=('source_f1','size'),empty=('empty','sum'),source_f1=('source_f1','mean'),clean_ocr_f1=('token_f1_vs_clean_ocr','mean')).to_csv('legibility_ocr.csv')
print('Verified 180,000 order-level observations and 240 OCR records')
