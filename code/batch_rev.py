import numpy as np, pandas as pd, sys
from lcrc import *
from common_splits import common_splits
from scipy.special import logit, expit
A,G,D=0.10,0.05,0.10
co=pd.read_pickle('scored_k3.pkl')
rng=np.random.default_rng(7)
co['p_rand']=co.p_final.to_numpy()[rng.permutation(len(co))]
co['p_cube']=co.p_final**3; co['p_root']=co.p_final**(1/3); co['p_temp']=expit(logit(co.p_final.clip(1e-6,1-1e-6))/2)
sp=common_splits(co)

def perlevel(pc,yc,lc,lvc,pt,lvt,kind='lcrc',nsub=None,rng=None):
    d=np.ones(len(pt),int); sizes=[]
    for v in np.unique(np.concatenate([lvc,lvt])):
        mc=lvc==v; ul=np.array([f'{a}_{v}' for a in lc[mc]]); p_,y_=pc[mc],yc[mc]
        if nsub is not None:
            units=np.unique(ul[y_==0]); keep=set(rng.choice(units,min(nsub,len(units)),replace=False))
            units1=np.unique(ul[y_==1]); keep1=set(rng.choice(units1,min(nsub,len(units1)),replace=False))
            k0=np.array([u in keep for u in ul])&(y_==0); k1=np.array([u in keep1 for u in ul])&(y_==1)
            t2=thresh_under(p_[k0],ul[k0],y_[k0],A); t1=thresh_over(p_[k1],ul[k1],y_[k1],G)
        elif kind=='lcrc': t1=thresh_over(p_,ul,y_,G); t2=thresh_under(p_,ul,y_,A)
        elif kind=='ep': t1=thresh_over_ep(p_,y_,G); t2=thresh_under_ep(p_,y_,A)
        sizes.append(len(np.unique(ul[y_==0])))
        mt=lvt==v; d[mt]=decide(pt[mt],t1,t2)
    return d,sizes

rows=[]
for s,(f,cal,te) in enumerate(sp):
    c=co[co.learner_id.isin(cal)]; t=co[co.learner_id.isin(te)]; tr=co[co.fold!=f]
    yc,lc=c.y.to_numpy(),c.learner_id.to_numpy(); yt,lt=t.y.to_numpy(),t.learner_id.to_numpy()
    acc_c=c.prior_overall_accuracy.to_numpy(); acc_t=t.prior_overall_accuracy.to_numpy()
    cuts_cal=np.nanquantile(acc_c,[1/3,2/3]); cuts_tr=np.nanquantile(tr.prior_overall_accuracy,[1/3,2/3])
    cuts_q4=np.nanquantile(tr.prior_overall_accuracy,[.25,.5,.75]); cuts_fix=np.array([0.6,0.8])
    lv_main_t=level_of(acc_t,cuts_cal)
    for sc in ['p_final','p_base','p_rand','p_cube','p_root','p_temp']:
        pc,pt=c[sc].to_numpy(),t[sc].to_numpy()
        R={}
        R['RCI-C']=(0.5,0.8); R['Label-free plug-in']=thresh_plugin(pc,lc,A,G)
        R['Episode CP']=(thresh_over_ep(pc,yc,G),thresh_under_ep(pc,yc,A))
        R['Learner-level naive']=(thresh_over_naive(pc,lc,yc,G),thresh_under_naive(pc,lc,yc,A))
        R['Ours pooled']=(thresh_over(pc,lc,yc,G),thresh_under(pc,lc,yc,A))
        R['LTT pooled']=(thresh_over_hp(pc,lc,yc,G,D),thresh_under_hp(pc,lc,yc,A,D))
        R['LTT joint (Bonferroni)']=(thresh_over_hp(pc,lc,yc,G,D/2),thresh_under_hp(pc,lc,yc,A,D/2))
        if sc!='p_final': R={k:v for k,v in R.items() if k in ('RCI-C','Label-free plug-in','Episode CP','Ours pooled')}
        for name,(t1,t2) in R.items():
            m,_=metrics(decide(pt,t1,t2),yt,lt,lv_main_t); rows.append(dict(split=s,score=sc,rule=name,t1=t1,t2=t2,**m))
        for cutname,cuts in ([('cal terciles',cuts_cal),('train-fold terciles',cuts_tr),('train-fold quartiles',cuts_q4),('fixed 0.6/0.8',cuts_fix)] if sc=='p_final' else [('cal terciles',cuts_cal)]):
            lvc=level_of(acc_c,cuts); lvt=level_of(acc_t,cuts)
            d,sz=perlevel(pc,yc,lc,lvc,pt,lvt)
            m,_=metrics(d,yt,lt,lvt); rows.append(dict(split=s,score=sc,rule=f'Ours per level [{cutname}]',min_units=min(sz),max_units=max(sz),**m))
    # small groups (final score, cal terciles)
    lvc=level_of(acc_c,cuts_cal); pc,pt=c.p_final.to_numpy(),t.p_final.to_numpy()
    r2=np.random.default_rng(1000+s)
    for nsub in [10,20,40,80]:
        d,_=perlevel(pc,yc,lc,lvc,pt,lv_main_t,nsub=nsub,rng=r2)
        m,_=metrics(d,yt,lt,lv_main_t); rows.append(dict(split=s,score='p_final',rule=f'Per level, {nsub} units/level',**m))
    # trade-off grid pooled
    for a in [0.05,0.10,0.15,0.20]:
        for g in [0.02,0.05,0.10,0.20]:
            t1=thresh_over(pc,lc,yc,g); t2=thresh_under(pc,lc,yc,a); d=decide(pt,t1,t2)
            m,_=metrics(d,yt,lt); rows.append(dict(split=s,score='grid',rule=f'a={a},g={g}',alpha=a,gamma=g,t1=t1,t2=t2,high=(d==0).mean()*100,medium=(d==1).mean()*100,**m))
R=pd.DataFrame(rows); R.to_csv('res_batch_rev.csv',index=False); print('done',len(R))
