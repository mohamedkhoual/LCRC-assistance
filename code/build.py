import sys, json, time
sys.path.insert(0, '../recal_gr')
import pandas as pd, numpy as np
from run_all import load_mooc
from recal import cohort
U="../data/MOOCRadar/"  # folder with student-problem-fine.json and problem.json
t=time.time()
df=load_mooc(U+"student-problem-fine.json", U+"problem.json")
print(df.columns.tolist(), len(df), time.time()-t)
print(df.head(3).T)
df.to_pickle('interactions.pkl')
for k in (2,3,5):
    co,f,_=cohort.build_cohort(df,k=k)
    print(k, f['cohort_episodes'], f['cohort_learners'])
    co.to_pickle(f'cohort_k{k}.pkl')
