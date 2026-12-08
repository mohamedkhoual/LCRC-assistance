import numpy as np, pandas as pd
from lcrc import *
import common_splits as cs
co=pd.read_pickle('scored_k3.pkl'); out=[]
for seed in range(2026,2036):
    u=[];w=[];a=[]
    for f,cal,te in cs.common_splits(co,seed=seed):
        c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)]
        pc,yc,lc=c.p_final.values,c.y.values,c.learner_id.values
        m,_=metrics(decide(t.p_final.values,thresh_over(pc,lc,yc,.05),thresh_under(pc,lc,yc,.1)),t.y.values,t.learner_id.values,level_of(t.prior_overall_accuracy.values,np.nanquantile(c.prior_overall_accuracy,[1/3,2/3])))
        u.append(m['under']);w.append(m['worst']);a.append(m['autonomy'])
    out.append((seed,np.mean(u),np.mean(w),np.mean(a)))
O=pd.DataFrame(out,columns=['seed','under','worst','auton']); print(O.round(2)); print(O.describe().round(2))
