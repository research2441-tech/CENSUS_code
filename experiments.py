"""Experiment driver for CENSUS (all numbers in the manuscript come from here)."""
import numpy as np, pickle, time, sys, os, warnings
from multiprocessing import Pool
from scipy.stats import spearmanr
from census import *
warnings.filterwarnings('ignore')

OUT = 'results'
os.makedirs(OUT, exist_ok=True)
_R = None; _REG = None


def fly_fixed(o, seed, F, **kw):
    c = Campaign(o, seed, **kw)
    for j in range(F):
        c.fly([FIXED_ORDER[j % 7]] * o.rows)
    return c


def calib():
    """Reality calibration (one labelled calibration orchard) and the regression baseline
    (five hand-counted calibration orchards of medium canopy density)."""
    global _R, _REG
    if _R is None:
        oc = Orchard(999, density=1.0)
        cc = fly_fixed(oc, 5, 5)
        _R = Reality().fit(associate([f['det'] for f in cc.flights]))
        X, y = [], []
        for s in range(901, 906):
            o = Orchard(s, density=1.0); c = fly_fixed(o, s + 7, 5)
            tm = associate([f['det'] for f in c.flights])
            Xt, yt = reg_features(o, c, tm, o.noisy_map(0.3, s))
            X.append(Xt); y.append(yt)
        X = np.vstack(X); y = np.concatenate(y)
        _REG = np.linalg.lstsq(X, y, rcond=None)[0]
    return _R, _REG


def reg_features(o, c, tm, lad):
    w = _R(tm) if _R is not None else np.ones(len(tm.pos))
    keep = w > 0.8
    tree = assign_tree(o, tm.pos, tm.row)
    X, y = [], []
    Z = design(c, lad, tm.pos, tm.row, tree, 'nore', None)
    for t in range(o.rows * o.trees):
        s = keep & (tree == t)
        vol = 4 / 3 * np.pi * np.prod(o.axes[t])
        lt = Z[s][:, :, 1].mean() if s.any() else -1.0
        X.append([1.0, s.sum(), vol, s.sum() * lt]); y.append((o.tree == t).sum())
    return np.array(X), np.array(y, float)


def identity_metrics(o, c, tm, keep):
    gt = tm.gt_major()
    seen = np.unique(np.concatenate([f['det']['gt'] for f in c.flights])); seen = seen[seen >= 0]
    own = gt[keep & (gt >= 0)]
    uniq = np.unique(own)
    pur = []
    for i in np.where(keep)[0]:
        g = np.array(tm.gt[i]); r = g[g >= 0]
        if len(r): pur.append(np.bincount(r).max() / len(g))
    return dict(seen=len(seen), owned=len(uniq), dup=(len(own) - len(uniq)) / max(len(uniq), 1),
                loss=(len(seen) - len(uniq)) / max(len(seen), 1), purity=float(np.mean(pur)),
                fp_kept=int((keep & (gt < 0)).sum()), tracks=int(keep.sum()))


def coverage_sim(o, c, tm, keep, Nhat, rng):
    """Targeted pollination after each flight; returns (true, naive, census) coverage."""
    gt = tm.gt_major(); H = tm.H()
    first = np.argmax(H > 0, axis=1)
    pol = np.zeros(o.N, bool)
    tree = cKDTree(o.pos)
    q = np.zeros(len(tm.pos))
    for i in np.where(keep)[0]:
        q[i] = 0.85
        if gt[i] >= 0:
            if rng.random() < 0.85: pol[gt[i]] = True
            for k in tree.query_ball_point(o.pos[gt[i]], 0.05):
                if k != gt[i] and rng.random() < 0.25: pol[k] = True
        else:
            for k in tree.query_ball_point(tm.pos[i], 0.05):
                if rng.random() < 0.25: pol[k] = True
    return dict(true=pol.mean(), naive=q[keep].sum() / keep.sum(), census=q[keep].sum() / Nhat)


def run_main(cfg):
    R, REG = calib()
    t = {}
    o = Orchard(cfg['seed'], density=cfg.get('density', 1.0), het=cfg.get('het', 0.5),
                clusters_mean=cfg.get('clusters_mean', 26), clu_sd=cfg.get('clu_sd', 0.022))
    t0 = time.time()
    c = fly_fixed(o, cfg['seed'] + 1000, cfg.get('F', 5), pose_bias=cfg.get('pose_bias', 0.04),
                  fp_rate=cfg.get('fp', 0.03), a0_shift=cfg.get('a0', 0.0))
    t['flights'] = time.time() - t0
    lad = o.noisy_map(cfg.get('sigma_m', 0.3), cfg['seed'] + 2000)
    t0 = time.time()
    tm = associate([f['det'] for f in c.flights], **cfg.get('assoc', {}))
    t['assoc'] = time.time() - t0
    w = R(tm); keep = w > 0.8
    tree = assign_tree(o, tm.pos, tm.row)
    H = tm.H()
    T = o.rows * o.trees
    truth_t = np.array([(o.tree == k).sum() for k in range(T)])
    res = dict(cfg=cfg, N=o.N, truth_t=truth_t, ident=identity_metrics(o, c, tm, keep), time=t)
    meth = {}
    sv = np.array([max(H[keep & (tree == k)].sum(0)) if (keep & (tree == k)).any() else 0 for k in range(T)])
    meth['SV'] = dict(N=sv.sum(), t=sv)
    mv = np.array([(keep & (tree == k)).sum() for k in range(T)])
    meth['MVT'] = dict(N=mv.sum(), t=mv)
    ch = np.array([chao_mh(H[keep & (tree == k)]) if (keep & (tree == k)).sum() > 1 else mv[k] for k in range(T)])
    meth['CHAO'] = dict(N=ch.sum(), t=ch)
    Xr, _ = reg_features(o, c, tm, lad)
    rg = Xr @ REG
    meth['REG'] = dict(N=rg.sum(), t=rg)
    if cfg.get('full_methods', True):
        for name, kind in [('HUG-Mt', 'Mt'), ('HUG-G', 'full')]:
            t0 = time.time()
            e = run_census(c, tm, R, lad, kind=kind)
            g = np.array([e['groups'].get(k, (0, 0))[0] for k in range(T)])
            meth[name] = dict(N=e['N'], se=e['se'], t=g)
            t['fit_' + name] = time.time() - t0
    variants = cfg.get('census_variants', {'CENSUS': {}})
    for name, kw in variants.items():
        t0 = time.time()
        setup_kw = {k: kw[k] for k in ('eps', 'thr') if k in kw}
        model_kw = {k: kw[k] for k in ('re', 'geometry', 'facing', 'counts') if k in kw}
        cc = ClusterCensus(**model_kw)
        if kw.get('const_size'):
            cc.size_pmf_orig = cc.size_pmf
        cc.setup(c, tm, R, lad, **setup_kw)
        if kw.get('const_size'):
            cc.dep = np.full_like(cc.dep, 0.6)
        cc.fit(); e = cc.estimate()
        g = np.array([e['groups'].get(k, (0, 0))[0] for k in range(T)])
        meth[name] = dict(N=e['N'], se=e['se'], t=g, K=e['K'])
        t['fit_' + name] = time.time() - t0
        if name == 'CENSUS':
            res['cover'] = coverage_sim(o, c, tm, keep, e['N'], np.random.default_rng(cfg['seed']))
            res['cc_diag'] = dict(Pdet=cc.Pdet, per=cc.per, dep=cc.dep, ntr=cc.ntr)
    res['meth'] = meth
    return res


# ---------------------------------------------------------------- unseen-mass layer and planner
def cluster_cell_terms(cc, camp, lad, cells, ctree, crow, extra_pass=None):
    X = cluster_design(camp, lad, cells, crow, ctree, cc.geometry, cc.facing)
    if extra_pass is not None:
        X = extra_pass
    dep = camp.o.depth(cells, ctree)
    Z0 = np.zeros(X.shape[:2])
    lik, miss, post_m, miss_m, pm = cc._terms(cc.th, X=X, C=Z0, dep=dep)
    m = np.arange(1, cc.M + 1)
    Em_miss = (miss_m * m).sum(1) / np.maximum(miss_m.sum(1), 1e-300)
    return 1 - miss, Em_miss, dep


def census_layer(cc, est, camp, lad, cells, ctree, crow, n_keep):
    Pv, Emv, dep = cluster_cell_terms(cc, camp, lad, cells, ctree, crow)
    tc = cKDTree(cells)
    _, nn = tc.query(cc.cen, k=1)
    nv = np.bincount(nn, minlength=len(cells)).astype(float)
    Xg = np.c_[np.ones(len(cells)), dep, dep ** 2, cells[:, 2] - 1.75]
    off = np.log(Pv + 1e-6)
    def f(g):
        eta = Xg @ g + off; mu = np.exp(eta)
        return (mu - nv * eta).sum() + 1e-3 * g @ g, Xg.T @ (mu - nv) + 2e-3 * g
    g = minimize(f, np.zeros(4), jac=True, method='L-BFGS-B').x
    lam = np.exp(Xg @ g)
    u = lam * (1 - Pv) * Emv
    deficit = np.maximum(cc.Em_obs - cc.ntr, 0)
    u = u + np.bincount(nn, weights=deficit, minlength=len(cells))
    tot = max(est['N'] - n_keep, 1e-6)
    return u * tot / max(u.sum(), 1e-9)


def ht_layer(c, tm, R, lad, cells, n_keep, Nhat):
    e = run_census(c, tm, R, lad, kind='full')
    keep = e['w'] > 0.8
    tcell = cKDTree(cells); u = np.zeros(len(cells))
    idx = tcell.query_ball_point(tm.pos[keep], r=0.3)
    wts = (1 / e['ps'][keep] - 1)
    for i, ii in enumerate(idx):
        if len(ii):
            d = np.linalg.norm(cells[ii] - tm.pos[keep][i], axis=1)
            k = np.exp(-0.5 * (d / 0.15) ** 2); u[ii] += wts[i] * k / k.sum()
    return u * max(Nhat - n_keep, 1e-6) / max(u.sum(), 1e-9)


def vis_layer(c, lad, cells, ctree, crow, n_keep, Nhat):
    best = np.zeros(len(cells))
    for f in c.flights:
        pr = np.array([f['passes'][r] for r in crow])
        for pas in np.unique(pr):
            s = pr == pas
            cov = view_covariates(c.o, lad, cells[s], crow[s], ctree[s], PASSES[pas])
            best[s] = np.maximum(best[s], np.exp(cov['logT']))
    u = 1 - best
    return u * max(Nhat - n_keep, 1e-6) / max(u.sum(), 1e-9)


def agg(cells, vals, size=0.4):
    key = np.floor(cells / size).astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return np.bincount(inv.ravel(), weights=vals)


def run_layer(cfg):
    R, _ = calib()
    o = Orchard(cfg['seed'], density=cfg['density'])
    c = fly_fixed(o, cfg['seed'] + 1000, cfg.get('F', 3))
    lad = o.noisy_map(0.3, cfg['seed'] + 2000)
    tm = associate([f['det'] for f in c.flights])
    w = R(tm); keep = w > 0.8
    cc = ClusterCensus().setup(c, tm, R, lad); cc.fit(); est = cc.estimate()
    cells, ctree, crow = canopy_cells(o)
    gt = tm.gt_major(); owned = np.zeros(o.N, bool); owned[gt[keep & (gt >= 0)]] = True
    truth = true_unseen_cells(o, owned, cells).astype(float)
    n_keep = keep.sum()
    layers = dict(CENSUS=census_layer(cc, est, c, lad, cells, ctree, crow, n_keep),
                  HT=ht_layer(c, tm, R, lad, cells, n_keep, est['N']),
                  VIS=vis_layer(c, lad, cells, ctree, crow, n_keep, est['N']))
    ta = agg(cells, truth)
    out = dict(cfg=cfg, truth_total=truth.sum())
    for k, u in layers.items():
        ua = agg(cells, u)
        rho = spearmanr(ua, ta).correlation
        top = np.argsort(-ua)[:max(1, int(0.1 * len(ua)))]
        out[k] = dict(rho=rho, top10=ta[top].sum() / ta.sum(), mae=np.abs(ua - ta).mean())
    if cfg.get('keep_maps'):
        out['maps'] = dict(cells=cells, truth=truth, **{k: v for k, v in layers.items()}, ctree=ctree)
    return out


def pass_matrix(c, lad, pts, rows, trees, pas, illum=0.0):
    cov = view_covariates(c.o, lad, pts, rows, trees, PASSES[pas])
    return np.c_[np.ones(len(pts)), cov['logT'], cov['rng'] - 1.2, cov['elev'], np.full(len(pts), illum), cov['facing']]


def allowed(u):
    """Passes not yet flown in this row; once all seven are used, the least-used ones."""
    cnt = np.bincount(np.array(u, int), minlength=7) if len(u) else np.zeros(7, int)
    return np.where(cnt == cnt.min())[0]


def run_planner(cfg):
    R, _ = calib()
    o = Orchard(cfg['seed'], density=cfg['density'])
    pol = cfg['policy']
    rng = np.random.default_rng(cfg['seed'] + 77)
    c = Campaign(o, cfg['seed'] + 1000)
    lad = o.noisy_map(0.3, cfg['seed'] + 2000)
    cells, ctree, crow = canopy_cells(o)
    obs_count = np.zeros(len(cells))
    used = [[] for _ in range(o.rows)]
    hist = []
    stop_row = [None] * o.rows
    for j in range(cfg.get('F', 8)):
        if j < 2:
            choice = [j] * o.rows
        else:
            choice = []
            for r in range(o.rows):
                if pol == 'fixed':
                    choice.append(FIXED_ORDER[j % 7])
                elif pol == 'random':
                    cand = allowed(used[r])
                    choice.append(int(rng.choice(cand)))
                elif pol == 'nbv':
                    s = crow == r
                    gains = []
                    for pas in range(7):
                        cov = view_covariates(o, lad, cells[s], crow[s], ctree[s], PASSES[pas])
                        gains.append((np.exp(-obs_count[s]) * (np.exp(cov['logT']) > 0.3)).sum())
                    cand = allowed(used[r]); g = np.array(gains); choice.append(int(cand[np.argmax(g[cand])]))
                elif pol == 'census':
                    s = crow == r
                    gains = []
                    sk = (cc.rows == r)
                    for pas in range(7):
                        Xc = pass_matrix(c, lad, cells[s], crow[s], ctree[s], pas)
                        pc = expit(Xc @ cc.th[:6])
                        Xk = pass_matrix(c, lad, cc.cen[sk], cc.rows[sk], cc.tree[sk], pas)
                        pk = expit(Xk @ cc.th[:6])
                        defk = np.maximum(cc.Em_obs[sk] - cc.ntr[sk], 0)
                        gains.append((u[s] * pc).sum() + (defk * pk).sum())
                    cand = allowed(used[r]); g = np.array(gains); choice.append(int(cand[np.argmax(g[cand])]))
        c.fly(choice)
        for r in range(o.rows):
            used[r].append(choice[r])
            s = crow == r
            cov = view_covariates(o, lad, cells[s], crow[s], ctree[s], PASSES[choice[r]])
            obs_count[s] += (np.exp(cov['logT']) > 0.3)
        seen = np.unique(np.concatenate([f['det']['gt'] for f in c.flights])); seen = seen[seen >= 0]
        rec = dict(flight=j + 1, seen_frac=len(seen) / o.N, seen_row=[np.isin(np.where(o.row == r)[0], seen).mean() for r in range(o.rows)])
        if j >= 1:
            tm = associate([f['det'] for f in c.flights])
            w = R(tm); keep = w > 0.8
            cc = ClusterCensus().setup(c, tm, R, lad); cc.fit(); est = cc.estimate()
            u = census_layer(cc, est, c, lad, cells, ctree, crow, keep.sum())
            rec['Nhat'] = est['N']; rec['se'] = est['se']; rec['rel'] = (est['N'] - o.N) / o.N
            unm = []
            for r in range(o.rows):
                tt = [t for t in est['groups'] if t // o.trees == r]
                Nr = sum(est['groups'][t][0] for t in tt); se_r = np.sqrt(sum(est['groups'][t][1] ** 2 for t in tt))
                nr = (keep & (tm.row == r)).sum()
                up = 1 - nr / (Nr + 1.96 * se_r)
                unm.append(up)
                if stop_row[r] is None and up < cfg.get('tau', 0.15):
                    stop_row[r] = dict(flight=j + 1, seen=rec['seen_row'][r])
            rec['unmapped_ub'] = unm
        hist.append(rec)
    return dict(cfg=cfg, hist=hist, stop=stop_row, used=used, N=o.N)


def run_scaling(cfg):
    R, _ = calib()
    o = Orchard(cfg['seed'], density=1.0, rows=cfg['rows'], trees=cfg['trees'])
    t = {}
    t0 = time.time(); c = fly_fixed(o, 5, 5); t['flights'] = time.time() - t0
    lad = o.noisy_map(0.3, 3)
    t0 = time.time(); tm = associate([f['det'] for f in c.flights]); t['assoc'] = time.time() - t0
    t0 = time.time(); cc = ClusterCensus().setup(c, tm, R, lad); t['covariates'] = time.time() - t0
    t0 = time.time(); cc.fit(); e = cc.estimate(); t['fit'] = time.time() - t0
    return dict(cfg=cfg, N=o.N, K=cc.K, t=t, rel=(e['N'] - o.N) / o.N)


def pmap(fn, jobs, name):
    t0 = time.time()
    with Pool(2, initializer=calib) as p:
        out = p.map(fn, jobs, chunksize=1)
    pickle.dump(out, open(f'{OUT}/{name}.pkl', 'wb'))
    print(name, len(out), 'jobs', round(time.time() - t0), 's', flush=True)
    return out


ABL = {'CENSUS': {}, 'noGeom': {'geometry': False}, 'noFacing': {'facing': False}, 'noRE': {'re': False},
       'constSize': {'const_size': True}, 'trackCounts': {'counts': 'tracks'}}

if __name__ == '__main__':
    which = sys.argv[1:] or ['main', 'flights', 'robust', 'assoc', 'shift', 'layer', 'planner', 'scaling']
    dens = {'sparse': 0.6, 'medium': 1.0, 'dense': 1.6}
    if 'main' in which:
        jobs = [dict(seed=100 + 10 * i + d, density=v, regime=k, census_variants=ABL) for d, (k, v) in enumerate(dens.items()) for i in range(10)]
        pmap(run_main, jobs, 'main')
    if 'flights' in which:
        jobs = [dict(seed=400 + i, density=1.0, F=F) for F in [2, 3, 4, 6, 7] for i in range(10)]
        pmap(run_main, jobs, 'flights')
    if 'robust' in which:
        jobs = []
        for key, levels in [('pose_bias', [0.0, 0.02, 0.08]), ('sigma_m', [0.0, 0.6, 0.9]), ('het', [0.0, 1.0]),
                            ('fp', [0.0, 0.08]), ('a0', [-0.7, -1.4]), ('clu_sd', [0.015, 0.035])]:
            for lv in levels:
                for i in range(10):
                    jobs.append({'seed': 500 + i, 'density': 1.0, key: lv, 'sweep': key, 'level': lv, 'full_methods': True})
        pmap(run_main, jobs, 'robust')
    if 'assoc' in which:
        A = {'raw': dict(bias_correct=False, use_app=False, split_repair=False),
             'bias': dict(bias_correct=True, use_app=False, split_repair=False),
             'bias+app': dict(bias_correct=True, use_app=True, split_repair=False),
             'full': dict(bias_correct=True, use_app=True, split_repair=True)}
        jobs = [dict(seed=600 + i, density=1.0, assoc=a, assoc_name=k, full_methods=True) for k, a in A.items() for i in range(10)]
        pmap(run_main, jobs, 'assoc')
    if 'shift' in which:
        jobs = [dict(seed=700 + i, density=1.0, clusters_mean=40, regime='heavy bloom') for i in range(10)] + \
               [dict(seed=720 + i, density=1.0, clusters_mean=16, regime='light bloom') for i in range(10)]
        pmap(run_main, jobs, 'shift')
    if 'layer' in which:
        jobs = [dict(seed=800 + 10 * i + d, density=v, regime=k, keep_maps=(i == 0)) for d, (k, v) in enumerate(dens.items()) for i in range(8)]
        pmap(run_layer, jobs, 'layer')
    if 'planner' in which:
        jobs = [dict(seed=850 + i, density=v, regime=k, policy=p) for k, v in [('medium', 1.0), ('dense', 1.6)]
                for p in ['fixed', 'random', 'nbv', 'census'] for i in range(8)]
        pmap(run_planner, jobs, 'planner')
    if 'scaling' in which:
        jobs = [dict(seed=1, rows=r, trees=t) for r, t in [(2, 4), (3, 6), (6, 6), (6, 12)]]
        out = [run_scaling(j) for j in jobs]
        pickle.dump(out, open(f'{OUT}/scaling.pkl', 'wb')); print('scaling done')


def run_cover(cfg):
    """Pollination coverage: truth (targeted delivery + spray spill-over), naive, and CENSUS
    with and without the within-cluster spill-over term (assumed spill-over probabilities)."""
    R, _ = calib()
    o = Orchard(cfg['seed'], density=cfg['density'])
    c = fly_fixed(o, cfg['seed'] + 1000, 5)
    lad = o.noisy_map(0.3, cfg['seed'] + 2000)
    tm = associate([f['det'] for f in c.flights])
    w = R(tm); keep = w > 0.8
    cc = ClusterCensus().setup(c, tm, R, lad); cc.fit(); e = cc.estimate()
    rng = np.random.default_rng(cfg['seed'])
    gt = tm.gt_major(); pol = np.zeros(o.N, bool); tree = cKDTree(o.pos)
    for i in np.where(keep)[0]:
        if gt[i] >= 0 and rng.random() < 0.85: pol[gt[i]] = True
        centre = o.pos[gt[i]] if gt[i] >= 0 else tm.pos[i]
        for k in tree.query_ball_point(centre, 0.05):
            if k != gt[i] and rng.random() < cfg.get('s_true', 0.25): pol[k] = True
    kp = np.where(keep)[0]
    tt = cKDTree(tm.pos[kp])
    a = np.array([len(x) - 1 for x in tt.query_ball_point(tm.pos[kp], 0.05)])
    out = dict(cfg=cfg, true=pol.mean(), naive=0.85, direct=0.85 * keep.sum() / e['N'], N=o.N, Nhat=e['N'])
    lab = cc.lab[kp]
    deficit = np.maximum(cc.Em_obs - cc.ntr, 0)
    for s in [0.15, 0.25, 0.35]:
        qplus = 1 - (1 - 0.85) * (1 - s) ** a
        abar = np.array([np.mean(a[lab == k] + 1) for k in range(cc.K)])
        rho = 1 - (1 - s) ** abar
        out['spill%.2f' % s] = (qplus.sum() + (deficit * rho).sum()) / e['N']
        out['naive_spill%.2f' % s] = qplus.mean()
    return out


if __name__ == '__main__' and 'cover' in sys.argv[1:]:
    dens = {'sparse': 0.6, 'medium': 1.0, 'dense': 1.6}
    jobs = [dict(seed=100 + 10 * i + d, density=v, regime=k) for d, (k, v) in enumerate(dens.items()) for i in range(10)]
    pmap(run_cover, jobs, 'cover')


def run_sens(cfg):
    """Hyperparameter sensitivity, tree-level interval coverage and per-cluster failure analysis."""
    import census
    R, _ = calib()
    o = Orchard(cfg['seed'], density=cfg.get('density', 1.0))
    c = fly_fixed(o, cfg['seed'] + 1000, 5)
    lad = o.noisy_map(0.3, cfg['seed'] + 2000)
    tm = associate([f['det'] for f in c.flights])
    out = dict(cfg=cfg, N=o.N, sens={})
    T = o.rows * o.trees
    truth_t = np.array([(o.tree == k).sum() for k in range(T)])
    def fit(eps=0.10, thr=0.8, score=0.5, nodes=15):
        census.GH_T, census.GH_W = np.polynomial.hermite_e.hermegauss(nodes)
        census.GH_W = census.GH_W / census.GH_W.sum()
        cc = ClusterCensus(score_thr=score).setup(c, tm, R, lad, eps=eps, thr=thr); cc.fit(); e = cc.estimate()
        census.GH_T, census.GH_W = np.polynomial.hermite_e.hermegauss(15); census.GH_W = census.GH_W / census.GH_W.sum()
        return cc, e
    for key, vals in [('eps', [0.07, 0.10, 0.13]), ('thr', [0.6, 0.7, 0.8, 0.9]), ('score', [0.3, 0.5, 0.7]), ('nodes', [7, 15, 25])]:
        for v in vals:
            t0 = time.time()
            cc, e = fit(**{key: v})
            out['sens'][(key, v)] = dict(rel=(e['N'] - o.N) / o.N, cov=abs(e['N'] - o.N) < 1.96 * e['se'], t=time.time() - t0, K=e['K'])
            if key == 'thr' and v == 0.8:
                g = e['groups']
                est_t = np.array([g.get(k, (0, 1))[0] for k in range(T)]); se_t = np.array([g.get(k, (0, 1))[1] for k in range(T)])
                out['tree_cov'] = float(np.mean(np.abs(est_t - truth_t) < 1.96 * se_t))
                out['tree_rel'] = ((est_t - truth_t) / truth_t).tolist()
                # per-cluster truth: true flowers within the cluster region
                rad = np.zeros(cc.K)
                keep = cc.lab >= 0
                for i in np.where(keep)[0]:
                    rad[cc.lab[i]] = max(rad[cc.lab[i]], np.linalg.norm(tm.pos[i] - cc.cen[cc.lab[i]]))
                kt = cKDTree(cc.cen)
                dd, nn = kt.query(o.pos, k=1)
                inside = (dd <= rad[nn] + 0.04) & (cc.rows[nn] == o.row)
                m_true = np.bincount(nn[inside], minlength=cc.K)
                out['clusters'] = dict(Pdet=cc.Pdet.tolist(), Em=cc.Em_obs.tolist(), m_true=m_true.tolist(), ntr=cc.ntr.tolist(), per=cc.per.tolist(), dep=cc.dep.tolist())
                # true clusters with no detection at all
                seen = np.unique(np.concatenate([f['det']['gt'] for f in c.flights])); seen = seen[seen >= 0]
                clu_seen = np.unique(o.clu[seen])
                out['missed_clusters'] = int(len(np.unique(o.clu)) - len(clu_seen))
                out['missed_flowers'] = int((~np.isin(o.clu, clu_seen)).sum())
                out['ht_part'] = float(((1 - cc.Pdet) / cc.Pdet * cc.Em_miss).sum())
    return out


if __name__ == '__main__' and 'sens' in sys.argv[1:]:
    jobs = [dict(seed=950 + i, density=1.0) for i in range(10)]
    pmap(run_sens, jobs, 'sens')


def run_fail(cfg):
    R, _ = calib()
    o = Orchard(cfg['seed'], density=cfg.get('density', 1.0))
    c = fly_fixed(o, cfg['seed'] + 1000, 5)
    lad = o.noisy_map(0.3, cfg['seed'] + 2000)
    tm = associate([f['det'] for f in c.flights])
    cc = ClusterCensus().setup(c, tm, R, lad); cc.fit(); e = cc.estimate()
    gt = tm.gt_major()
    size = np.bincount(o.clu)
    # share of each true cluster's owned tracks that fall in each region
    keep = cc.lab >= 0
    own = keep & (gt >= 0)
    tc = o.clu[gt[own]]; rk = cc.lab[own]
    tot = np.bincount(tc, minlength=len(size)).astype(float)
    m_true = np.zeros(cc.K)
    np.add.at(m_true, rk, size[tc] / tot[tc])
    return dict(cfg=cfg, Pdet=cc.Pdet.tolist(), Em=cc.Em_obs.tolist(), per=cc.per.tolist(), m_true=m_true.tolist(), dep=cc.dep.tolist(), ntr=cc.ntr.tolist(), N=o.N, Nhat=e['N'])


if __name__ == '__main__' and 'fail' in sys.argv[1:]:
    jobs = [dict(seed=950 + i, density=d) for i in range(6) for d in (0.6, 1.0, 1.6)]
    pmap(run_fail, jobs, 'fail')
