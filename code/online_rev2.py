import numpy as np, pandas as pd
from online import temporal_split
from online2 import simulate2
from lcrc import thresh_under, thresh_over, decide, metrics
co=pd.read_pickle('scored_k3.pkl')
cal,te=temporal_split(co); c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)].reset_index(drop=True)
T1=thresh_over(c.p_final.to_numpy(),c.learner_id.to_numpy(),c.y.to_numpy(),0.05); T2=thresh_under(c.p_final.to_numpy(),c.learner_id.to_numpy(),c.y.to_numpy(),0.10)
p,y,lid=t.p_final.to_numpy(),t.y.to_numpy(),t.learner_id.to_numpy()
td=t.submit_time.to_numpy().astype('datetime64[s]').astype(np.int64)
d0=pd.to_datetime(t.t_kth_opportunity).to_numpy().astype('datetime64[s]').astype(np.int64)-td
rows=[]
for f in [1,16]:
    for eta in [0.05,0.2]:
        for m in ['online','online_proj']:
            r,_=simulate2(p,y,lid,td,td+f*d0,T1,T2,method=m,eta=eta); rows.append(dict(delay=f,eta=eta,method=m,**r))
print(pd.DataFrame(rows)[['delay','eta','method','under','over','autonomy','cert','t2max']].round(3))
# batch drift: fixed batch thresholds on successive quarters of the deployment period (by learner first failure)
first=t.groupby('learner_id').submit_time.min(); q=pd.qcut(first.rank(method='first'),4,labels=False)
t['win']=t.learner_id.map(q)
out=[]
for w in range(4):
    s=t[t.win==w]; m,_=metrics(decide(s.p_final.to_numpy(),T1,T2),s.y.to_numpy(),s.learner_id.to_numpy())
    out.append(dict(window=w+1,start=first[q==w].min(),end=first[q==w].max(),**{k:m[k] for k in ['under','over','autonomy','n_nonrec_learners']}))
# also calibration-period itself (in-sample-ish, random half) for reference
print(pd.DataFrame(out).round(1))
pd.DataFrame(rows).to_csv('res_online_proj.csv',index=False); pd.DataFrame(out).to_csv('res_drift_windows.csv',index=False)
