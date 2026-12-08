import pandas as pd, re, numpy as np
pr=pd.read_json('../data/MOOCRadar/problem.json',lines=True)
def ext(s):
    s=str(s)
    t=re.search(r"'type':\s*'?(\d+)",s); loc=re.search(r"'location':\s*'([^']*)'",s)
    o=re.search(r"'option':\s*\"?\{([^}]*)\}",s)
    nopt=len(re.findall(r"'[^']*':",o.group(1))) if o else 0
    return (int(t.group(1)) if t else -1, loc.group(1) if loc else '', nopt)
r=[ext(x) for x in pr.detail]
it=pd.DataFrame(r,columns=['item_type','location','n_options']); it['problem_id']=pr.problem_id
it['loc_chapter']=pd.to_numeric(it.location.str.split('.').str[0],errors='coerce')
print(it.item_type.value_counts(), it.n_options.value_counts().head(), it.loc_chapter.describe())
it.to_pickle('items.pkl')
