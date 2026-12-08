import sys; sys.path.insert(0,'../recal_gr')
import pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from recal.cohort import NUMERIC, CATEGORICAL
ENR_NUM=['n_options','loc_chapter','item_prior_acc','log_item_n','log_time_since_prev','pos_in_session']
ENR_CAT=['item_type','course']
ELO=['elo_p','elo_learner','elo_lc','elo_item']
def lr(num,cat):
    pre=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),num),
                           ("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=3),cat)])
    return make_pipeline(pre,LogisticRegression(C=1.0,max_iter=2000))
def oof(co,num,cat):
    y=co.y.to_numpy(); p=np.zeros(len(co)); fold=np.zeros(len(co),int)
    for f,(tr,te) in enumerate(GroupKFold(5).split(co,y,co.learner_id)):
        m=lr(num,cat).fit(co.iloc[tr][num+cat],y[tr]); p[te]=m.predict_proba(co.iloc[te][num+cat])[:,1]; fold[te]=f
    return p,fold
if __name__=='__main__':
    for k in (3,2,5):
        co=pd.read_pickle(f'cohort_feat_k{k}.pkl')
        pb,fold=oof(co,NUMERIC,CATEGORICAL); pf,_=oof(co,NUMERIC+ENR_NUM+ELO,CATEGORICAL+ENR_CAT)
        pe,_=oof(co,NUMERIC+ENR_NUM,CATEGORICAL+ENR_CAT)
        print(k,'base',round(roc_auc_score(co.y,pb),4),'enr',round(roc_auc_score(co.y,pe),4),'final',round(roc_auc_score(co.y,pf),4))
        co.assign(p_base=pb,p_final=pf,fold=fold).to_pickle(f'scored_k{k}.pkl')
