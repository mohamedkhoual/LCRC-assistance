import numpy as np, pandas as pd
from lcrc import thresh_under, thresh_over, decide

def temporal_split(co):
    first = co.groupby('learner_id').submit_time.min().sort_values(kind='mergesort')
    L = first.index.to_numpy(); h = len(L)//2
    return set(L[:h]), set(L[h:])

def simulate(t, t1_0, t2_0, alpha=0.10, gamma=0.05, eta=0.05, method='online', label_time=None, score='p_final', record=False):
    """method: 'fixed', 'aci' (episode-level), 'online' (learner-level telescoping). Labels arrive at label_time."""
    p = t[score].to_numpy(); y = t.y.to_numpy(); lid = t.learner_id.to_numpy()
    td = t.submit_time.to_numpy().astype('datetime64[s]').astype(np.int64)
    tl = (label_time if label_time is not None else pd.to_datetime(t.t_kth_opportunity)).to_numpy().astype('datetime64[s]').astype(np.int64) if not isinstance(label_time, np.ndarray) else label_time
    N = len(p)
    # events: (time, type 0=decision 1=label, idx)
    ev = np.concatenate([np.stack([td, np.zeros(N, np.int64), np.arange(N)], 1), np.stack([tl, np.ones(N, np.int64), np.arange(N)], 1)])
    ev = ev[np.lexsort((ev[:, 2], ev[:, 1], ev[:, 0]))]
    t1, t2 = t1_0, t2_0; dec = np.full(N, -1)
    k0 = {}; e0 = {}; k1 = {}; e1 = {}
    pend0 = 0; W = 0; pend1 = 0; W1 = 0
    path = [] if record else None
    for tm, typ, i in ev:
        if typ == 0:
            dec[i] = decide(np.array([p[i]]), t1, t2)[0]
            if y[i] == 0: pend0 += 1; W = max(W, pend0)
            else: pend1 += 1; W1 = max(W1, pend1)
        else:
            j = lid[i]
            if y[i] == 0:
                pend0 -= 1
                if method == 'online':
                    kk = k0.get(j, 0); ee = e0.get(j, 0); rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 2); k0[j] = kk; e0[j] = ee
                    t2 += eta*(ee/kk - rold - alpha*(kk == 1))
                elif method == 'aci':
                    t2 += eta*(int(dec[i] == 2) - alpha)
                else:
                    k0[j] = k0.get(j, 0)+1; e0[j] = e0.get(j, 0)+int(dec[i] == 2)
            else:
                pend1 -= 1
                if method == 'online':
                    kk = k1.get(j, 0); ee = e1.get(j, 0); rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 0); k1[j] = kk; e1[j] = ee
                    t1 -= eta*(ee/kk - rold - gamma*(kk == 1))
                elif method == 'aci':
                    t1 -= eta*(int(dec[i] == 0) - gamma)
            if record: path.append((tm, t1, t2))
    f = pd.DataFrame({'l': lid, 'y': y, 'd': dec})
    nr = f[f.y == 0].groupby('l').d.apply(lambda s: (s == 2).mean())
    rc = f[f.y == 1].groupby('l').d.apply(lambda s: (s == 0).mean())
    n = len(nr); n1 = len(rc)
    out = dict(under=nr.mean()*100, under_ep=(dec[y == 0] == 2).mean()*100, over=rc.mean()*100,
               autonomy=(dec == 2).mean()*100, W=W, n=n, W1=W1, n1=n1, t2_end=t2, t1_end=t1,
               cert=abs(t2-t2_0)/(eta*n), bound=(1+eta*W)/(eta*n),
               realized_dev=abs(nr.mean()-alpha))
    if record: out['path'] = path
    return out
