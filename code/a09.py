import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from sklearn.metrics import roc_auc_score
from scores import lr
from sklearn.model_selection import GroupKFold
rows=[]; sid=0
for f in ['../data/assist2009_updated_train.csv','../data/assist2009_updated_test.csv']:
    lines=open(f).read().strip().split('\n')
    for i in range(0,len(lines),3):
        sk=[int(x) for x in lines[i+1].strip(',').split(',')]; c=[int(x) for x in lines[i+2].strip(',').split(',')]
        for o,(a,b) in enumerate(zip(sk,c)): rows.append((sid,o,a,b))
        sid+=1
df=pd.DataFrame(rows,columns=['user_id','order','skill','is_correct'])
g=df.groupby('user_id'); n=g.cumcount()
df['prior_overall_accuracy']=(g.is_correct.cumsum()-df.is_correct)/n.replace(0,np.nan)
gs=df.groupby(['user_id','skill']); ns=gs.cumcount()
df['prior_skill_accuracy']=(gs.is_correct.cumsum()-df.is_correct)/ns.replace(0,np.nan); df['log_prior_skill_n']=np.log1p(ns)
df['recent_failure_ratio']=(1-df.is_correct).groupby(df.user_id).transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean())
wrong=(df.is_correct==0).astype(int); blk=df.is_correct.groupby(df.user_id).cumsum()
df['consecutive_failures']=wrong.groupby([df.user_id,blk]).cumsum().groupby(df.user_id).shift(1).fillna(0)
df['log_n_prior']=np.log1p(n)
# Elo (sequential per learner; learners processed in id order as a proxy for time)
th={};nth={};tc={};ntc={};b={};nb={}; K=lambda m:1/(1+0.05*m)
E=np.zeros((len(df),4)); u=df.user_id.values; s=df.skill.values; y=df.is_correct.values
for i in range(len(df)):
    a=th.get(u[i],0.);c=(u[i],s[i]);ac=tc.get(c,0.);bb=b.get(s[i],0.); p=1/(1+np.exp(-(a+ac-bb))); E[i]=(p,a,ac,bb); e=y[i]-p
    th[u[i]]=a+K(nth.get(u[i],0))*e; nth[u[i]]=nth.get(u[i],0)+1; tc[c]=ac+K(ntc.get(c,0))*e; ntc[c]=ntc.get(c,0)+1; b[s[i]]=bb-K(nb.get(s[i],0))*e; nb[s[i]]=nb.get(s[i],0)+1
df[['elo_p','elo_learner','elo_lc','elo_item']]=E
# Recovery@3 on same skill
nxt=[df.groupby(['user_id','skill']).is_correct.shift(-j) for j in (1,2,3)]
df['n_el']=sum(x.notna().astype(int) for x in nxt)
df['y']=(pd.concat(nxt,axis=1).max(axis=1)==1).astype(int)
co=df[(df.is_correct==0)&(df.n_el>=3)].copy(); co['learner_id']=co.user_id; co['skill']=co.skill.astype(str)
print('episodes',len(co),'learners',co.learner_id.nunique(),'recovery',co.y.mean().round(3),'nonrec learners',co[co.y==0].learner_id.nunique())
NUMB=['prior_overall_accuracy','prior_skill_accuracy','recent_failure_ratio','consecutive_failures']; NUMF=NUMB+['log_prior_skill_n','log_n_prior','elo_p','elo_learner','elo_lc','elo_item']
yv=co.y.values; pb=np.zeros(len(co)); pf=np.zeros(len(co)); fold=np.zeros(len(co),int)
for fi,(tr,te) in enumerate(GroupKFold(5).split(co,yv,co.learner_id)):
    m=lr(NUMB,['skill']).fit(co.iloc[tr][NUMB+['skill']],yv[tr]); pb[te]=m.predict_proba(co.iloc[te][NUMB+['skill']])[:,1]
    m=lr(NUMF,['skill']).fit(co.iloc[tr][NUMF+['skill']],yv[tr]); pf[te]=m.predict_proba(co.iloc[te][NUMF+['skill']])[:,1]; fold[te]=fi
print('AUC base',round(roc_auc_score(yv,pb),3),'final',round(roc_auc_score(yv,pf),3))
co.assign(p_base=pb,p_final=pf,fold=fold).to_pickle('scored_a09.pkl')
