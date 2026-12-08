import numpy as np, pandas as pd, sys
from lcrc import *
from common_splits import common_splits
from scipy.stats import wilcoxon
co=pd.read_pickle(sys.argv[1]); A,G=0.10,0.05; rows=[]
for s,(f,cal,te) in enumerate(common_splits(co)):
    c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)]
    pc,yc,lc=c.p_final.to_numpy(),c.y.to_numpy(),c.learner_id.to_numpy(); pt,yt,lt=t.p_final.to_numpy(),t.y.to_numpy(),t.learner_id.to_numpy()
    cuts=np.nanquantile(c.prior_overall_accuracy,[1/3,2/3]); lvc=level_of(c.prior_overall_accuracy.to_numpy(),cuts); lvt=level_of(t.prior_overall_accuracy.to_numpy(),cuts)
    q=np.quantile(pc,[1/3,2/3])
    R={'RCI-C (fixed costs)':(0.5,0.8),'RCI-Q (terciles)':(q[0],q[1]),'Label-free plug-in':thresh_plugin(pc,lc,A,G),
       'Episode CP':(thresh_over_ep(pc,yc,G),thresh_under_ep(pc,yc,A)),'Ours, pooled':(thresh_over(pc,lc,yc,G),thresh_under(pc,lc,yc,A))}
    for n,(t1,t2) in R.items():
        m,_=metrics(decide(pt,t1,t2),yt,lt,lvt); rows.append(dict(split=s,rule=n,**m))
    d=np.ones(len(pt),int)
    for v in range(3):
        mc=lvc==v; ul=np.array([f'{a}_{v}' for a in lc[mc]]); mt=lvt==v
        d[mt]=decide(pt[mt],thresh_over(pc[mc],ul,yc[mc],G),thresh_under(pc[mc],ul,yc[mc],A))
    m,_=metrics(d,yt,lt,lvt); rows.append(dict(split=s,rule='Ours, per level',**m))
R=pd.DataFrame(rows); R.to_csv(sys.argv[2],index=False)
order=['RCI-C (fixed costs)','RCI-Q (terciles)','Label-free plug-in','Episode CP','Ours, pooled','Ours, per level']
S=R.groupby('rule').agg(under=('under','mean'),q05=('under',lambda s:s.quantile(.05)),q95=('under',lambda s:s.quantile(.95)),over=('over','mean'),worst=('worst','mean'),autonomy=('autonomy','mean'),all_low=('all_low','mean'),exc=('under',lambda s:(s>10).mean()*100),nnr=('n_nonrec_learners','mean')).reindex(order)
pd.set_option('display.width',250); print(S.round(1))
P=R.pivot(index='split',columns='rule',values='under'); d=P['Episode CP']-P['Ours, pooled']; print('EpCP-pooled median',round(d.median(),1),'p',wilcoxon(d).pvalue)
W=R.pivot(index='split',columns='rule',values='worst'); d=W['Ours, pooled']-W['Ours, per level']; print('worst diff median',round(d.median(),1),'p',wilcoxon(d).pvalue)
