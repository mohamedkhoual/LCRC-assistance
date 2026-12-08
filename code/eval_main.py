import numpy as np, pandas as pd, sys, json
from lcrc import *
from common_splits import common_splits
k=int(sys.argv[1]) if len(sys.argv)>1 else 3
co=pd.read_pickle(f'scored_k{k}.pkl'); A,G,D=0.10,0.05,0.10
rows=[]; sp=common_splits(co)
for s,(f,cal,te) in enumerate(sp):
    c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)]
    for sc in ['p_final','p_base']:
        pc,yc,lc=c[sc].to_numpy(),c.y.to_numpy(),c.learner_id.to_numpy()
        pt,yt,lt=t[sc].to_numpy(),t.y.to_numpy(),t.learner_id.to_numpy()
        cuts=np.nanquantile(c.prior_overall_accuracy,[1/3,2/3]); lvc=level_of(c.prior_overall_accuracy.to_numpy(),cuts); lvt=level_of(t.prior_overall_accuracy.to_numpy(),cuts)
        rules={}
        rules['RCI-C']=(0.5,0.8)
        q=np.quantile(pc,[1/3,2/3]); rules['RCI-Q']=(q[0],q[1])
        rules['Episode CP']=(thresh_over_ep(pc,yc,G),thresh_under_ep(pc,yc,A))
        rules['Ours pooled']=(thresh_over(pc,lc,yc,G),thresh_under(pc,lc,yc,A))
        rules['LTT pooled']=(thresh_over_hp(pc,lc,yc,G,D),thresh_under_hp(pc,lc,yc,A,D))
        for name,(t1,t2) in rules.items():
            m,_=metrics(decide(pt,t1,t2),yt,lt,lvt); rows.append(dict(split=s,score=sc,rule=name,t1=t1,t2=t2,**m))
        # per level
        d=np.ones(len(pt),int); th={}
        for v in range(3):
            mc=lvc==v; ul=np.array([f'{a}_{v}' for a in lc[mc]])
            t1=thresh_over(pc[mc],ul,yc[mc],G); t2=thresh_under(pc[mc],ul,yc[mc],A); th[v]=(t1,t2)
            mt=lvt==v; d[mt]=decide(pt[mt],t1,t2)
        m,_=metrics(d,yt,lt,lvt); rows.append(dict(split=s,score=sc,rule='Ours per level',**m))
        # episode unit per level
        d=np.ones(len(pt),int)
        for v in range(3):
            mc=lvc==v; t1=thresh_over_ep(pc[mc],yc[mc],G); t2=thresh_under_ep(pc[mc],yc[mc],A)
            mt=lvt==v; d[mt]=decide(pt[mt],t1,t2)
        m,_=metrics(d,yt,lt,lvt); rows.append(dict(split=s,score=sc,rule='Episode per level',**m))
R=pd.DataFrame(rows); R.to_csv(f'res_main_k{k}.csv',index=False)
pd.set_option('display.width',250)
print(R.groupby(['score','rule'])[['under','over','worst','autonomy','all_low','under_ep','t1','t2']].mean().round(1))
