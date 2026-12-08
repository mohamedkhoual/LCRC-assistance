import numpy as np, pandas as pd
from online import temporal_split
from online2 import simulate2
from lcrc import thresh_under, thresh_over
co=pd.read_pickle('scored_k3.pkl')
cal,te=temporal_split(co); c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)].reset_index(drop=True)
T1=thresh_over(c.p_final.to_numpy(),c.learner_id.to_numpy(),c.y.to_numpy(),0.05); T2=thresh_under(c.p_final.to_numpy(),c.learner_id.to_numpy(),c.y.to_numpy(),0.10)
p,y,lid=t.p_final.to_numpy(),t.y.to_numpy(),t.learner_id.to_numpy()
td=t.submit_time.to_numpy().astype('datetime64[s]').astype(np.int64)
d0=pd.to_datetime(t.t_kth_opportunity).to_numpy().astype('datetime64[s]').astype(np.int64)-td
cps=np.quantile(td,np.linspace(0.1,0.9,9)).astype(np.int64)
rows=[]; cpr=[]
rng=np.random.default_rng(2026)
DAY=86400
delays={'observed (x1)':d0,'immediate (x0)':np.zeros_like(d0),'observed x4':4*d0,'observed x16':16*d0,'observed x64':64*d0,
        'lognormal, median 1 day':(np.exp(rng.normal(np.log(DAY),2,len(d0)))).astype(np.int64),
        'lognormal, median 7 days':(np.exp(rng.normal(np.log(7*DAY),2,len(d0)))).astype(np.int64),
        'lognormal, median 30 days':(np.exp(rng.normal(np.log(30*DAY),2,len(d0)))).astype(np.int64),
        'adversarial: LOW errors x16':None}
for name,dl in delays.items():
    for m in ['fixed','aci','online']:
        if dl is None:
            # adversarial: delay of non-recovered failures that would be LOW at start thresholds x16
            adv=np.where((y==0)&(p>T2),16*d0,d0); tl=td+adv
        else: tl=td+dl
        r,cp=simulate2(p,y,lid,td,tl,T1,T2,method=m,checkpoints=cps)
        rows.append(dict(setting='delay',delay=name,method=m,eta=0.05,init='batch',**r))
        for q in cp: cpr.append(dict(delay=name,method=m,**q))
for eta in [0.005,0.01,0.02,0.05,0.1,0.2,0.5]:
    for name in ['observed (x1)','observed x16']:
        for m in ['aci','online']:
            r,_=simulate2(p,y,lid,td,td+delays[name],T1,T2,method=m,eta=eta)
            rows.append(dict(setting='eta',delay=name,method=m,eta=eta,init='batch',**r))
for (i1,i2,lab) in [(0.5,0.8,'RCI-C (0.50, 0.80)'),(T1,0.90,'tau2(0)=0.90'),(T1,T2,'batch'),(T1,1.0,'tau2(0)=1.00'),(0.0,1.0,'(0, 1): no HIGH, no LOW')]:
    for m in ['fixed','aci','online']:
        r,_=simulate2(p,y,lid,td,td+d0,i1,i2,method=m)
        rows.append(dict(setting='init',delay='observed (x1)',method=m,eta=0.05,init=lab,**r))
R=pd.DataFrame(rows); R.to_csv('res_online_rev.csv',index=False); pd.DataFrame(cpr).to_csv('res_online_checkpoints.csv',index=False)
pd.set_option('display.width',300); pd.set_option('display.max_rows',200)
print(R[['setting','delay','method','eta','init','under','over','autonomy','W','n','cert','bound','exc_share2','t2max','t2min','t1min','us_per_event']].round(3).to_string())
