import sys; sys.path.insert(0,'../recal_gr')
import pandas as pd, numpy as np, time
from recal import predict
from recal.cohort import FEATURES
from sklearn.metrics import roc_auc_score
df=pd.read_pickle('interactions.pkl'); it=pd.read_pickle('items.pkl')
df=df.merge(it[['problem_id','item_type','n_options','loc_chapter']],on='problem_id',how='left')
# global time order
df=df.sort_values(['submit_time','user_id','order'],kind='mergesort').reset_index(drop=True)
g=df.groupby('problem_id',sort=False)['is_correct']
df['item_prior_n']=g.cumcount(); df['item_prior_acc']=(g.cumsum()-df.is_correct)/df.item_prior_n.replace(0,np.nan)
# Elo
t=time.time()
th={}; nth={}; tc={}; ntc={}; b={}; nb={}
P=np.empty(len(df)); TH=np.empty(len(df)); TC=np.empty(len(df)); B=np.empty(len(df))
K=lambda n:1/(1+0.05*n)
u=df.user_id.to_numpy(); q=df.problem_id.to_numpy(); y=df.is_correct.to_numpy(); cs=df.concepts.to_numpy()
for i in range(len(df)):
    uu=u[i]; qq=q[i]; c=(uu, cs[i][0] if len(cs[i]) else '')
    a=th.get(uu,0.); ac=tc.get(c,0.); bb=b.get(qq,0.)
    p=1/(1+np.exp(-(a+ac-bb))); P[i]=p; TH[i]=a; TC[i]=ac; B[i]=bb
    e=y[i]-p
    th[uu]=a+K(nth.get(uu,0))*e; nth[uu]=nth.get(uu,0)+1
    tc[c]=ac+K(ntc.get(c,0))*e; ntc[c]=ntc.get(c,0)+1
    b[qq]=bb-K(nb.get(qq,0))*e; nb[qq]=nb.get(qq,0)+1
df['elo_p']=P; df['elo_learner']=TH; df['elo_lc']=TC; df['elo_item']=B
print('elo',time.time()-t)
# learner time features
df=df.sort_values(['user_id','order'],kind='mergesort').reset_index(drop=True)
dt=df.groupby('user_id').submit_time.diff().dt.total_seconds()
df['log_time_since_prev']=np.log1p(dt.clip(lower=0))
newsess=(dt.isna())|(dt>1800)
df['session_id']=newsess.groupby(df.user_id).cumsum()
df['pos_in_session']=df.groupby(['user_id','session_id']).cumcount()
keep=['user_id','order','item_type','n_options','loc_chapter','item_prior_n','item_prior_acc','elo_p','elo_learner','elo_lc','elo_item','log_time_since_prev','pos_in_session','course_id','submit_time']
for k in (2,3,5):
    co=pd.read_pickle(f'cohort_k{k}.pkl')
    co=co.drop(columns=[c for c in keep if c in co.columns and c not in ('user_id','order')]).merge(df[keep],on=['user_id','order'],how='left')
    co['item_type']=co.item_type.astype(str); co['course']=co.course_id.astype(str)
    co['log_item_n']=np.log1p(co.item_prior_n)
    co.to_pickle(f'cohort_feat_k{k}.pkl'); print(k,len(co))
