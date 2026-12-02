"""Turns results/*.pkl into numbers.json (every number quoted in the manuscript) and stats."""
import pickle, json, numpy as np
from scipy.stats import wilcoxon, friedmanchisquare

L = lambda n: pickle.load(open(f'results/{n}.pkl', 'rb'))
rng = np.random.default_rng(0)
out = {}
METH = ['SV', 'MVT', 'CHAO', 'REG', 'HUG-Mt', 'HUG-G', 'CENSUS']
ABL = ['CENSUS', 'noFacing', 'noRE', 'constSize', 'trackCounts', 'noGeom']


def rel(r, m): return (r['meth'][m]['N'] - r['N']) / r['N']
def tmape(r, m): return float(np.mean(np.abs(r['meth'][m]['t'] - r['truth_t']) / r['truth_t']))
def cov(r, m): return float(abs(r['meth'][m]['N'] - r['N']) < 1.96 * r['meth'][m]['se']) if 'se' in r['meth'][m] else np.nan
def ciw(r, m): return float(2 * 1.96 * r['meth'][m]['se'] / r['N']) if 'se' in r['meth'][m] else np.nan


def summ(rs, m):
    e = np.array([rel(r, m) for r in rs])
    return dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), sd=float(e.std(ddof=1)),
                tmape=float(np.mean([tmape(r, m) for r in rs])), cov=float(np.nanmean([cov(r, m) for r in rs])),
                ciw=float(np.nanmean([ciw(r, m) for r in rs])))


M = L('main')
reg = {}
for r in M: reg.setdefault(r['cfg']['regime'], []).append(r)
out['main'] = {g: {m: summ(rs, m) for m in METH + ABL[1:]} for g, rs in reg.items()}
out['main']['all'] = {m: summ(M, m) for m in METH + ABL[1:]}
out['ident_main'] = {g: {k: float(np.mean([r['ident'][k] for r in rs])) for k in rs[0]['ident']} for g, rs in reg.items()}
out['flowers_per_orchard'] = [int(np.min([r['N'] for r in M])), int(np.max([r['N'] for r in M]))]
out['clusters_found'] = float(np.mean([r['meth']['CENSUS']['K'] for r in M]))

# statistics: CENSUS vs each baseline on per-orchard absolute error (n = 30)
st = {}
pv = []
for m in ['SV', 'MVT', 'CHAO', 'REG', 'HUG-Mt', 'HUG-G']:
    a = np.array([abs(rel(r, 'CENSUS')) for r in M]); b = np.array([abs(rel(r, m)) for r in M])
    d = b - a
    w = wilcoxon(a, b)
    n = len(d); rk = np.argsort(np.argsort(np.abs(d))) + 1
    rb = (rk[d > 0].sum() - rk[d < 0].sum()) / (n * (n + 1) / 2)
    boots = [rng.choice(d, n).mean() for _ in range(5000)]
    st[m] = dict(mean_diff=float(d.mean()), ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))], p=float(w.pvalue), rb=float(rb), wins=int((d > 0).sum()))
    pv.append((m, w.pvalue))
# Holm
order = sorted(pv, key=lambda x: x[1]); k = len(order)
adj = {}; run = 0
for i, (m, p) in enumerate(order):
    run = max(run, min(1, (k - i) * p)); adj[m] = run
for m in st: st[m]['p_holm'] = float(adj[m])
fr = friedmanchisquare(*[[abs(rel(r, m)) for r in M] for m in METH])
out['stats'] = st; out['friedman'] = dict(chi2=float(fr.statistic), p=float(fr.pvalue))
# tree-level paired comparison CENSUS vs REG (540 trees)
a = np.concatenate([np.abs(r['meth']['CENSUS']['t'] - r['truth_t']) / r['truth_t'] for r in M])
b = np.concatenate([np.abs(r['meth']['REG']['t'] - r['truth_t']) / r['truth_t'] for r in M])
out['tree_vs_reg'] = dict(p=float(wilcoxon(a, b).pvalue), census=float(a.mean()), reg=float(b.mean()), n=len(a))
# ablation stats vs full
abl = {}
for m in ABL[1:]:
    a = np.array([abs(rel(r, 'CENSUS')) for r in M]); b = np.array([abs(rel(r, m)) for r in M])
    abl[m] = dict(p=float(wilcoxon(a, b).pvalue), d=float((b - a).mean()))
out['abl_stats'] = abl

# flights
Fr = L('flights') + [r for r in M if r['cfg']['regime'] == 'medium']
fl = {}
for r in Fr: fl.setdefault(r['cfg'].get('F', 5), []).append(r)
out['flights'] = {int(F): {m: summ(rs, m) for m in ['MVT', 'CHAO', 'REG', 'HUG-G', 'CENSUS']} for F, rs in sorted(fl.items())}
out['flights_seen'] = {int(F): float(np.mean([r['ident']['seen'] / r['N'] for r in rs])) for F, rs in sorted(fl.items())}

# robustness
Rb = L('robust'); rob = {}
for r in Rb: rob.setdefault(r['cfg']['sweep'], {}).setdefault(r['cfg']['level'], []).append(r)
base = [r for r in M if r['cfg']['regime'] == 'medium']
defaults = dict(pose_bias=0.04, sigma_m=0.3, het=0.5, fp=0.03, a0=0.0, clu_sd=0.022)
out['robust'] = {}
for sw, lv in rob.items():
    lv = dict(lv); lv[defaults[sw]] = base
    out['robust'][sw] = {float(k): {m: summ(rs, m) for m in ['MVT', 'CHAO', 'REG', 'HUG-G', 'CENSUS']} for k, rs in sorted(lv.items())}

# association
A = L('assoc'); asc = {}
for r in A: asc.setdefault(r['cfg']['assoc_name'], []).append(r)
out['assoc'] = {k: dict(ident={kk: float(np.mean([r['ident'][kk] for r in rs])) for kk in rs[0]['ident']},
                        **{m: summ(rs, m) for m in ['MVT', 'HUG-G', 'CENSUS']}) for k, rs in asc.items()}

# bloom-intensity shift
S = L('shift'); sh = {}
for r in S: sh.setdefault(r['cfg']['regime'], []).append(r)
out['shift'] = {k: {m: summ(rs, m) for m in ['MVT', 'CHAO', 'REG', 'HUG-G', 'CENSUS']} for k, rs in sh.items()}
out['shift_N'] = {k: float(np.mean([r['N'] for r in rs])) for k, rs in sh.items()}

# coverage index
C = L('cover'); cv = {}
for r in C: cv.setdefault(r['cfg']['regime'], []).append(r)
keys = ['true', 'naive', 'direct', 'spill0.15', 'spill0.25', 'spill0.35', 'naive_spill0.25']
out['cover'] = {g: {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs], ddof=1))] for k in keys} for g, rs in cv.items()}
out['cover_err'] = {g: {k: float(np.mean([abs(r[k] - r['true']) for r in rs])) for k in keys[1:]} for g, rs in cv.items()}

# unseen layer
Ly = L('layer'); ly = {}
for r in Ly: ly.setdefault(r['cfg']['regime'], []).append(r)
out['layer'] = {g: {m: dict(rho=float(np.mean([r[m]['rho'] for r in rs])), top10=float(np.mean([r[m]['top10'] for r in rs])), mae=float(np.mean([r[m]['mae'] for r in rs]))) for m in ['CENSUS', 'HT', 'VIS']} for g, rs in ly.items()}

# planner
P = L('planner'); pl = {}
for r in P: pl.setdefault((r['cfg']['regime'], r['cfg']['policy']), []).append(r)
out['planner'] = {}
for (g, p), rs in pl.items():
    seen = np.array([[h['seen_frac'] for h in r['hist']] for r in rs])
    err = np.array([[abs(h.get('rel', np.nan)) for h in r['hist']] for r in rs])
    f85 = [next((h['flight'] for h in r['hist'] if h['seen_frac'] >= 0.9), 99) for r in rs]
    stops = [s for r in rs for s in r['stop']]
    sf = [s['flight'] for s in stops if s]; ss = [s['seen'] for s in stops if s]
    out['planner'].setdefault(g, {})[p] = dict(seen=seen.mean(0).tolist(), seen_sd=seen.std(0, ddof=1).tolist(),
        abserr=np.nanmean(err, 0).tolist(), f90=float(np.mean(f85)), stop_flight=float(np.mean(sf)) if sf else None,
        stop_seen=float(np.mean(ss)) if ss else None, stop_frac=len(sf) / len(stops))
# paired planner test: seen fraction after flight 4 census vs nbv
for g in out['planner']:
    a = [r['hist'][3]['seen_frac'] for r in pl[(g, 'census')]]; b = [r['hist'][3]['seen_frac'] for r in pl[(g, 'nbv')]]
    c = [r['hist'][3]['seen_frac'] for r in pl[(g, 'fixed')]]
    out['planner'][g]['test4_nbv'] = float(wilcoxon(a, b).pvalue) if np.any(np.array(a) != np.array(b)) else 1.0
    out['planner'][g]['test4_fixed'] = float(wilcoxon(a, c).pvalue) if np.any(np.array(a) != np.array(c)) else 1.0

# timing
out['time'] = {k: float(np.mean([r['time'][k] for r in M])) for k in M[0]['time']}
Sc = L('scaling')
out['scaling'] = [dict(rows=s['cfg']['rows'], trees=s['cfg']['trees'], N=s['N'], K=s['K'], **{k: float(v) for k, v in s['t'].items()}) for s in Sc]
json.dump(out, open('numbers.json', 'w'), indent=1, default=float)

# sensitivity and failure analysis
S = L('sens')
out['sens'] = {}
for k in S[0]['sens']:
    r = np.array([s['sens'][k]['rel'] for s in S])
    out['sens'][f'{k[0]}={k[1]}'] = dict(bias=float(r.mean()), mae=float(np.abs(r).mean()), cov=float(np.mean([s['sens'][k]['cov'] for s in S])), t=float(np.mean([s['sens'][k]['t'] for s in S])), K=float(np.mean([s['sens'][k]['K'] for s in S])))
out['tree_cov'] = float(np.mean([s['tree_cov'] for s in S]))
out['missed_clusters'] = float(np.mean([s['missed_clusters'] for s in S])); out['missed_flowers'] = float(np.mean([s['missed_flowers'] for s in S]))
Fl = L('fail')
P_ = np.concatenate([s['Pdet'] for s in Fl]); E_ = np.concatenate([s['Em'] for s in Fl]); Mt = np.concatenate([s['m_true'] for s in Fl]); nt = np.concatenate([s['ntr'] for s in Fl])
out['fail'] = dict(n=int(len(P_)), err=float((E_ - Mt).mean()), mae=float(np.abs(E_ - Mt).mean()),
                   by_ntr={int(n): [float((E_ - Mt)[nt == n].mean()), int((nt == n).sum())] for n in range(1, 9)},
                   frac_single=float((nt == 1).mean()), frac_big=float((nt >= 7).mean()))
json.dump(out, open('numbers.json', 'w'), indent=1, default=float)
print('sens', out['sens']); print(out['fail'])
