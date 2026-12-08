"""Learner-level conformal risk control: batch thresholds, rules, metrics."""
import numpy as np, pandas as pd

def _lvl_thresh_under(p, lid, y, alpha, unit_w=None):
    """tau2 = inf{tau: n/(n+1) Rhat(tau) + 1/(n+1) <= alpha}, Rhat = mean_j L_j(tau)."""
    m = y == 0
    p0, l0 = p[m], lid[m]
    if len(p0) == 0: return 1.0
    codes, inv = np.unique(l0, return_inverse=True); n = len(codes)
    mj = np.bincount(inv); w = 1.0 / (n * mj[inv])
    if alpha < 1/(n+1): return 1.0
    # Rhat(tau) = sum_{e: p_e > tau} w_e ; need sum <= (alpha(n+1)-1)/n
    budget = (alpha*(n+1) - 1) / n
    o = np.argsort(-p0); ps = p0[o]; cw = np.cumsum(w[o])
    # tau must be >= ps[i] for all i with cumsum above budget: choose smallest tau s.t. mass of p>tau <= budget
    # mass(p>tau) = cw[number of ps > tau -1]
    k = np.searchsorted(cw, budget + 1e-12, side='right')  # max #top scores allowed above tau
    # allowed top-k scores strictly above tau -> tau = ps[k] (scores equal to ps[k] are not > tau)
    if k >= len(ps): return 0.0
    # ties: all with score == ps[k] are not counted; but scores above ps[k] number could exceed k if ties at ps[k-1]..; handle
    tau = ps[k]
    return float(tau)

def thresh_under(p, lid, y, alpha): return _lvl_thresh_under(p, lid, y, alpha)

def thresh_over(p, lid, y, gamma):
    """tau1 = sup{tau: n1/(n1+1) Ghat(tau) + 1/(n1+1) <= gamma}, G_j = share of recovered with p < tau."""
    # mirror: q = 1-p, recovered episodes as 'y==0' role, HIGH iff p<tau  <=> q > 1-tau
    t = _lvl_thresh_under(1 - p, lid, 1 - y, gamma)
    return float(1 - t)

def thresh_under_ep(p, y, alpha):
    p0 = np.sort(p[y == 0])[::-1]; n = len(p0)
    k = int(np.floor(alpha*(n+1) - 1))  # number allowed strictly above tau
    if k < 0: return 1.0
    if k >= n: return 0.0
    return float(p0[k])

def thresh_over_ep(p, y, gamma):
    return float(1 - thresh_under_ep(1 - p, 1 - y, gamma))

def thresh_under_hp(p, lid, y, alpha, delta):
    m = y == 0; p0, l0 = p[m], lid[m]
    codes, inv = np.unique(l0, return_inverse=True); n = len(codes)
    w = 1.0/(n*np.bincount(inv)[inv]); c = np.sqrt(np.log(1/delta)/(2*n))
    budget = alpha - c
    if budget < 0: return 1.0
    o = np.argsort(-p0); ps = p0[o]; cw = np.cumsum(w[o])
    k = np.searchsorted(cw, budget + 1e-12, side='right')
    return 0.0 if k >= len(ps) else float(ps[k])

def thresh_over_hp(p, lid, y, gamma, delta):
    return float(1 - thresh_under_hp(1 - p, lid, 1 - y, gamma, delta))

def decide(p, t1, t2):
    """0=HIGH,1=MEDIUM,2=LOW."""
    d = np.ones(len(p), int)
    d[p > t2] = 2
    d[p < np.minimum(t1, t2)] = 0
    return d

def metrics(d, y, lid, level=None):
    low = d == 2; high = d == 0
    f = pd.DataFrame({'l': lid, 'y': y, 'low': low, 'high': high})
    nr = f[f.y == 0].groupby('l').low.mean()
    rc = f[f.y == 1].groupby('l').high.mean()
    out = {'under': nr.mean()*100, 'over': rc.mean()*100, 'autonomy': low.mean()*100,
           'all_low': (nr == 1).mean()*100, 'under_ep': low[y == 0].mean()*100,
           'n_nonrec_learners': len(nr)}
    if level is not None:
        f['lv'] = level
        per = f[f.y == 0].groupby(['lv', 'l']).low.mean().groupby('lv').mean()*100
        out['worst'] = per.max()
        for k, v in per.items(): out[f'under_lv{k}'] = v
        perg = f[f.y == 1].groupby(['lv', 'l']).high.mean().groupby('lv').mean()*100
        for k, v in perg.items(): out[f'over_lv{k}'] = v
    return out, nr

def level_of(acc, cuts):
    a = np.where(np.isnan(acc), -1, acc)
    return np.digitize(a, cuts)  # 0 weak,1 middle,2 strong

def thresh_under_naive(p, lid, y, alpha):
    """learner-level empirical quantile without finite-sample correction: inf{tau: Rhat(tau) <= alpha}."""
    m = y == 0; p0, l0 = p[m], lid[m]
    codes, inv = np.unique(l0, return_inverse=True); n = len(codes)
    w = 1.0/(n*np.bincount(inv)[inv]); o = np.argsort(-p0); ps = p0[o]; cw = np.cumsum(w[o])
    k = np.searchsorted(cw, alpha + 1e-12, side='right')
    return 0.0 if k >= len(ps) else float(ps[k])

def thresh_over_naive(p, lid, y, gamma):
    return float(1 - thresh_under_naive(1 - p, lid, 1 - y, gamma))

def thresh_plugin(p, lid, alpha, gamma):
    """label-free plug-in: thresholds where the model-estimated rates sum(1-p)1{p>t}/sum(1-p) and sum(p)1{p<t}/sum(p) equal the targets."""
    w0 = (1 - p) / (1 - p).sum(); w1 = p / p.sum()
    o = np.argsort(-p); ps = p[o]; cw = np.cumsum(w0[o]); k = np.searchsorted(cw, alpha + 1e-12, side='right')
    t2 = 0.0 if k >= len(ps) else float(ps[k])
    o = np.argsort(p); ps = p[o]; cw = np.cumsum(w1[o]); k = np.searchsorted(cw, gamma + 1e-12, side='right')
    t1 = 1.0 if k >= len(ps) else float(ps[k])
    return t1, t2
