import numpy as np, pandas as pd, time
from lcrc import decide

def simulate2(p, y, lid, td, tl, t1_0, t2_0, alpha=0.10, gamma=0.05, eta=0.05, method='online', checkpoints=None):
    """Event simulation. td, tl: int64 seconds. Returns summary + checkpoint diagnostics + excursion stats."""
    N = len(p)
    ev = np.concatenate([np.stack([td, np.zeros(N, np.int64), np.arange(N)], 1), np.stack([tl, np.ones(N, np.int64), np.arange(N)], 1)])
    ev = ev[np.lexsort((ev[:, 2], ev[:, 1], ev[:, 0]))]
    t1, t2 = t1_0, t2_0; dec = np.full(N, -1)
    lidc = pd.factorize(lid)[0]; nL = lidc.max()+1
    k0 = np.zeros(nL, int); e0 = np.zeros(nL, int); k1 = np.zeros(nL, int); e1 = np.zeros(nL, int)
    pend0 = 0; W = 0; pend1 = 0; W1 = 0; n_up = 0; n_exc2 = 0; n_exc1 = 0; t2max = t2; t2min = t2; t1min = t1; t1max = t1
    revealed = np.zeros(N, bool)
    cps = sorted(checkpoints) if checkpoints is not None else []; ci = 0; cpout = []
    tt = time.perf_counter()
    for tm, typ, i in ev:
        while ci < len(cps) and tm > cps[ci]:
            cpout.append(_checkpoint(cps[ci], dec, revealed, y, lidc, nL, t2, t2_0, eta, W)); ci += 1
        if typ == 0:
            dec[i] = decide(np.array([p[i]]), t1, t2)[0]
            if y[i] == 0: pend0 += 1; W = max(W, pend0)
            else: pend1 += 1; W1 = max(W1, pend1)
        else:
            j = lidc[i]; revealed[i] = True; n_up += 1
            if y[i] == 0:
                pend0 -= 1
                if method == 'online':
                    kk = k0[j]; ee = e0[j]; rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 2); k0[j] = kk; e0[j] = ee
                    t2 += eta*(ee/kk - rold - alpha*(kk == 1))
                elif method == 'online_proj':
                    kk = k0[j]; ee = e0[j]; rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 2); k0[j] = kk; e0[j] = ee
                    t2 = min(1.0, max(0.0, t2 + eta*(ee/kk - rold - alpha*(kk == 1))))
                elif method == 'aci':
                    t2 += eta*(int(dec[i] == 2) - alpha)
            else:
                pend1 -= 1
                if method == 'online':
                    kk = k1[j]; ee = e1[j]; rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 0); k1[j] = kk; e1[j] = ee
                    t1 -= eta*(ee/kk - rold - gamma*(kk == 1))
                elif method == 'online_proj':
                    kk = k1[j]; ee = e1[j]; rold = ee/kk if kk else 0.
                    kk += 1; ee += int(dec[i] == 0); k1[j] = kk; e1[j] = ee
                    t1 = min(1.0, max(0.0, t1 - eta*(ee/kk - rold - gamma*(kk == 1))))
                elif method == 'aci':
                    t1 -= eta*(int(dec[i] == 0) - gamma)
            n_exc2 += (t2 > 1) or (t2 < 0); n_exc1 += (t1 > 1) or (t1 < 0)
            t2max = max(t2max, t2); t2min = min(t2min, t2); t1min = min(t1min, t1); t1max = max(t1max, t1)
    el = time.perf_counter() - tt
    while ci < len(cps):
        cpout.append(_checkpoint(cps[ci], dec, revealed, y, lidc, nL, t2, t2_0, eta, W)); ci += 1
    f = pd.DataFrame({'l': lidc, 'y': y, 'd': dec})
    nr = f[f.y == 0].groupby('l').d.apply(lambda s: (s == 2).mean())
    rc = f[f.y == 1].groupby('l').d.apply(lambda s: (s == 0).mean())
    n = len(nr)
    return dict(under=nr.mean()*100, under_ep=(dec[y == 0] == 2).mean()*100, over=rc.mean()*100, autonomy=(dec == 2).mean()*100,
                W=W, n=n, W1=W1, n1=len(rc), cert=abs(t2-t2_0)/(eta*n), bound=(1+eta*W)/(eta*n),
                exc_share2=n_exc2/max(n_up, 1)*100, exc_share1=n_exc1/max(n_up, 1)*100, t2max=t2max, t2min=t2min, t1min=t1min, t1max=t1max,
                us_per_event=el/len(ev)*1e6), cpout

def _checkpoint(T, dec, revealed, y, lidc, nL, t2, t2_0, eta, W):
    """At time T: revealed learner-level mean (certificate side), observable bracket, eventual value of decisions taken by T, Cor. bound."""
    decided = dec >= 0
    nonrec_rev = decided & revealed & (y == 0)
    pend = decided & ~revealed
    K = np.bincount(lidc[nonrec_rev], minlength=nL); E = np.bincount(lidc[nonrec_rev], weights=(dec[nonrec_rev] == 2), minlength=nL)
    QL = np.bincount(lidc[pend], weights=(dec[pend] == 2), minlength=nL); QN = np.bincount(lidc[pend], weights=(dec[pend] != 2), minlength=nL)
    Q = QL + QN
    has = K > 0; n = has.sum()
    rev_mean = (E[has]/K[has]).mean() if n else np.nan
    # eventual: decisions taken by T, all labels
    nonrec_dec = decided & (y == 0)
    Kf = np.bincount(lidc[nonrec_dec], minlength=nL); Ef = np.bincount(lidc[nonrec_dec], weights=(dec[nonrec_dec] == 2), minlength=nL)
    hf = Kf > 0; ev_mean = (Ef[hf]/Kf[hf]).mean()
    n0 = ((K == 0) & (Q > 0)).sum()
    bnd = (Q[has]/(K[has]+Q[has])).sum()/n + n0/(n+n0) if n else np.nan
    return dict(T=T, n=n, rev_mean=rev_mean*100, eventual=ev_mean*100, gap=abs(ev_mean-rev_mean)*100, pend_bound=bnd*100, pending=int(pend.sum()))
