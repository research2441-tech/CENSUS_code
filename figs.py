"""Grayscale publication figures for CENSUS (reads numbers.json and results/*.pkl)."""
import json, pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'axes.labelsize': 8, 'legend.fontsize': 7, 'legend.frameon': False, 'mathtext.fontset': 'stix'})
import os
N = json.load(open('numbers.json')) if os.path.exists('numbers.json') else {}
GR = ['0.0', '0.25', '0.45', '0.62', '0.78']
MK = ['o', 's', '^', 'D', 'v', 'P', 'X']
LS = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1))]
NAMES = {'SV': 'Single view', 'MVT': 'Multi-view tracks', 'CHAO': 'Chao $M_h$', 'REG': 'Calibrated regression',
         'HUG-Mt': 'Huggins $M_t$', 'HUG-G': 'Flower-level CR', 'CENSUS': 'CENSUS'}


# ------------------------------------------------------------------ Fig. 1 architecture
def box(ax, x, y, w, h, text, fill='white', lw=0.8, bold=False, fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.06', fc=fill, ec='black', lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.15)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y), c=(x + w / 2, y + h / 2))


def arrow(ax, p, q, dashed=False, rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=lw, color='black',
                                 linestyle=(0, (4, 2)) if dashed else '-', connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def fig_arch():
    fig = plt.figure(figsize=(7.0, 3.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 7.2); ax.axis('off')
    W, H = 2.75, 0.95
    xs = [0.45, 3.85, 7.25, 10.65]
    fs = 6.7
    a1 = box(ax, xs[0], 5.75, W, H, 'Multi-pass RGB-D flights\n(7 candidate passes per row)', fill='0.92', fs=fs)
    a2 = box(ax, xs[1], 5.75, W, H, 'Blossom detector: score,\n3-D centroid, petal normal', fs=fs)
    a3 = box(ax, xs[2], 5.75, W, H, 'Pose-bias ICP + Hungarian\nassociation per flight', fs=fs)
    a4 = box(ax, xs[3], 5.75, W, H, 'Flower tracks with\nreality weights $r_i$', fs=fs)
    b1 = box(ax, xs[0], 3.6, W, H, 'Canopy leaf-area map\n(depth fusion, voxels)', fs=fs)
    b2 = box(ax, xs[1], 3.6, W, H, 'Ray-marched transmittance\n$T$, range, elevation, facing', fs=fs)
    b4 = box(ax, xs[2], 3.6, W, H, 'Identity-free recounts\n$c_{kj}$ per cluster and flight', fs=fs)
    b3 = box(ax, xs[3], 3.6, W, H, 'Blossom-cluster regions\n(single linkage on tracks)', fs=fs)
    c4 = box(ax, xs[0], 1.45, W, H, 'Expected-discovery\nplanner + stop rule', fs=fs)
    c3 = box(ax, xs[1], 1.45, W, H, 'Unseen-mass layer $u_v$\nand coverage index $\\hat{C}$', fs=fs)
    c1 = box(ax, xs[2], 1.45, W, H, 'Zero-truncated N-mixture\n(geometry + random effect)', fill='0.85', bold=True, fs=fs)
    c2 = box(ax, xs[3], 1.45, W, H, 'Population $\\hat{N}$ with 95% CI\nper tree, row and orchard', fill='0.92', fs=fs)
    # sensing chain (left to right)
    arrow(ax, a1['r'], a2['l']); arrow(ax, a2['r'], a3['l']); arrow(ax, a3['r'], a4['l'])
    # depth stream to canopy map, map to ray marching
    arrow(ax, a1['b'], b1['t']); arrow(ax, b1['r'], b2['l'])
    # tracks define cluster regions; bias-corrected detections are recounted inside them
    arrow(ax, a4['b'], b3['t'])
    arrow(ax, a3['b'], b4['t'])
    arrow(ax, b3['l'], b4['r'])
    # counts and geometry covariates feed the estimator
    arrow(ax, b4['b'], c1['t'])
    yk = 2.85
    ax.plot([b2['b'][0], b2['b'][0]], [b2['b'][1], yk], color='black', lw=0.8)
    ax.plot([b2['b'][0], c1['l'][0] - 0.35], [yk, yk], color='black', lw=0.8)
    ax.plot([c1['l'][0] - 0.35, c1['l'][0] - 0.35], [yk, c1['l'][1]], color='black', lw=0.8)
    arrow(ax, (c1['l'][0] - 0.35, c1['l'][1]), c1['l'])
    # estimator to population; population routed below the row to the unseen-mass layer
    arrow(ax, c1['r'], c2['l'])
    yb = 0.95
    ax.plot([c2['b'][0], c2['b'][0]], [c2['b'][1], yb], color='black', lw=0.8)
    ax.plot([c2['b'][0], c3['b'][0]], [yb, yb], color='black', lw=0.8)
    arrow(ax, (c3['b'][0], yb), c3['b'])
    arrow(ax, c3['l'], c4['r'])
    # dashed feedback: planner requests the next pass from the flight layer
    xf = 0.18
    ax.plot([c4['l'][0], xf], [c4['l'][1], c4['l'][1]], color='black', lw=0.8, linestyle=(0, (4, 2)))
    ax.plot([xf, xf], [c4['l'][1], a1['l'][1]], color='black', lw=0.8, linestyle=(0, (4, 2)))
    arrow(ax, (xf, a1['l'][1]), a1['l'], dashed=True)
    ax.text(xf + 0.06, 4.05, 'next pass', rotation=90, fontsize=6.3, va='center', ha='left', style='italic')
    ax.text(7.0, 6.95, '(a) sensing and identity', ha='center', fontsize=7, style='italic')
    ax.text(5.22, 4.86, '(b) occlusion geometry and identity-free counting', ha='center', fontsize=7, style='italic')
    ax.text(7.0, 0.38, '(c) population estimation and mission control', ha='center', fontsize=7, style='italic')
    fig.savefig('figs/fig1_arch.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 2 unseen-mass maps
def fig_maps():
    L = pickle.load(open('results/layer.pkl', 'rb'))
    r = [x for x in L if 'maps' in x and x['cfg']['regime'] == 'dense'][0]
    m = r['maps']; cells = m['cells']; t = 7
    s = m['ctree'] == t
    P = cells[s]
    xs = np.unique(np.round(P[:, 0], 3)); zs = np.unique(np.round(P[:, 2], 3))
    def grid(v):
        G = np.full((len(zs), len(xs)), np.nan)
        for (x, y, z), val in zip(P, v[s]):
            i = np.searchsorted(zs, round(z, 3)); j = np.searchsorted(xs, round(x, 3))
            G[i, j] = (0 if np.isnan(G[i, j]) else G[i, j]) + val
        return G
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.1), sharey=True, gridspec_kw=dict(wspace=0.42, left=0.065, right=0.955, bottom=0.2, top=0.86))
    for ax, key, title in zip(axs, ['truth', 'CENSUS', 'HT', 'VIS'], ['(a) unmapped flowers (truth)', '(b) CENSUS layer', '(c) flower-level HT layer', '(d) visibility heuristic']):
        G = grid(m[key])
        vmax = np.nanpercentile(G, 98) if np.nanmax(G) > 0 else 1
        im = ax.imshow(G, origin='lower', cmap='Greys', vmin=0, vmax=vmax, extent=[xs[0] - 0.1, xs[-1] + 0.1, zs[0] - 0.1, zs[-1] + 0.1], aspect='equal')
        ax.set_title(title, fontsize=7.5, pad=4); ax.set_xlabel('across-row x (m)')
        if ax is axs[0]: ax.set_ylabel('height z (m)')
        else: ax.tick_params(labelleft=False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6)
    fig.savefig('figs/fig2_maps.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 3 main comparison
def fig_main():
    M = pickle.load(open('results/main.pkl', 'rb'))
    meths = ['SV', 'MVT', 'CHAO', 'HUG-Mt', 'HUG-G', 'REG', 'CENSUS']
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.2, top=0.86)
    regs = ['sparse', 'medium', 'dense']
    width = 0.11
    for gi, g in enumerate(regs):
        rs = [r for r in M if r['cfg']['regime'] == g]
        for mi, m in enumerate(meths):
            e = 100 * np.array([(r['meth'][m]['N'] - r['N']) / r['N'] for r in rs])
            x = gi + (mi - 3) * width
            ax.boxplot(e, positions=[x], widths=width * 0.8, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=str(0.15 + 0.12 * mi) if m != 'CENSUS' else 'white', lw=0.6),
                       medianprops=dict(color='black' if mi > 3 else 'white', lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.axhline(0, color='black', lw=0.6, ls=':')
    ax.set_xticks(range(3)); ax.set_xticklabels(['sparse canopy', 'medium canopy', 'dense canopy'])
    ax.set_ylabel('relative error of $\\hat{N}$ (%)'); ax.set_xlim(-0.5, 2.5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=str(0.15 + 0.12 * i) if m != 'CENSUS' else 'white', ec='black', lw=0.6) for i, m in enumerate(meths)]
    ax.legend(handles, [NAMES[m] for m in meths], ncol=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=6.8, handlelength=1.2, columnspacing=1.0)
    fig.savefig('figs/fig3_main.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 4 flights
def fig_flights():
    F = N['flights']; Fs = sorted(int(k) for k in F)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.28, left=0.075, right=0.99, bottom=0.17, top=0.74))
    ms = ['MVT', 'CHAO', 'REG', 'HUG-G', 'CENSUS']
    for i, m in enumerate(ms):
        b = [100 * F[str(f)][m]['bias'] for f in Fs]; sd = [100 * F[str(f)][m]['sd'] / np.sqrt(10) * 1.96 for f in Fs]
        axs[0].errorbar(Fs, b, yerr=sd, color=GR[i % 5] if m != 'CENSUS' else 'black', marker=MK[i], ms=3.5, lw=0.9 if m != 'CENSUS' else 1.4,
                        ls='-' if m == 'CENSUS' else LS[(i + 1) % 6], capsize=2, label=NAMES[m], mfc='white' if m != 'CENSUS' else 'black')
    axs[0].set_ylim(-55, 55)
    axs[0].axhline(0, color='black', lw=0.5, ls=':')
    axs[0].set_xlabel('number of flights $F$'); axs[0].set_ylabel('bias of $\\hat{N}$ (%), mean $\\pm$ 95% CI')
    axs[0].set_title('(a) bias against flight budget', fontsize=7.5)
    axs[0].legend(ncol=5, loc='lower center', bbox_to_anchor=(1.12, 1.13), fontsize=6.6, columnspacing=0.9, handlelength=2.2)
    for i, m in enumerate(['HUG-G', 'CENSUS']):
        c = [F[str(f)][m]['cov'] for f in Fs]
        axs[1].plot(Fs, c, color='black' if m == 'CENSUS' else '0.5', marker=MK[3 + i], ms=3.5, lw=1.2, ls='-' if m == 'CENSUS' else '--', label=NAMES[m] + ' coverage')
    sf = [N['flights_seen'][str(f)] for f in Fs]
    axs[1].plot(Fs, sf, color='0.3', marker='o', ms=3, lw=0.9, ls=':', label='fraction of flowers seen')
    axs[1].axhline(0.95, color='black', lw=0.5, ls=(0, (1, 2)))
    axs[1].set_ylim(-0.03, 1.08); axs[1].set_xlabel('number of flights $F$'); axs[1].set_ylabel('proportion')
    axs[1].set_title('(b) 95% interval coverage and sensing coverage', fontsize=7.5)
    axs[1].legend(loc='center right', fontsize=6.4)
    fig.savefig('figs/fig4_flights.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 5 robustness
def fig_robust():
    Rb = N['robust']
    panels = [('pose_bias', 'flight pose bias $\\sigma_b$ (cm)', 100), ('sigma_m', 'leaf-area map noise $\\sigma_m$', 1),
              ('het', 'latent heterogeneity $\\sigma_h$', 1), ('fp', 'false-positive rate (%)', 100),
              ('a0', 'illumination shift of logit', 1), ('clu_sd', 'cluster spread (cm)', 100)]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9), gridspec_kw=dict(wspace=0.32, hspace=0.62, left=0.075, right=0.99, bottom=0.1, top=0.88))
    ms = ['MVT', 'CHAO', 'REG', 'HUG-G', 'CENSUS']
    for ax, (k, lab, sc), tag in zip(axs.ravel(), panels, 'abcdef'):
        lv = sorted(Rb[k], key=float)
        x = [float(v) * sc for v in lv]
        for i, m in enumerate(ms):
            y = [100 * Rb[k][v][m]['mae'] for v in lv]
            ax.plot(x, y, color='black' if m == 'CENSUS' else GR[i % 5], marker=MK[i], ms=3.2, lw=1.4 if m == 'CENSUS' else 0.9, ls='-' if m == 'CENSUS' else LS[(i + 1) % 6],
                    mfc='black' if m == 'CENSUS' else 'white', label=NAMES[m])
        ax.set_xlabel(lab); ax.set_ylabel('MAE of $\\hat{N}$ (%)'); ax.set_title(f'({tag})', fontsize=7.5, loc='left')
        if k == 'pose_bias':
            ax.set_yscale('log'); ax.set_yticks([3, 5, 10, 20, 50]); ax.set_yticklabels(['3', '5', '10', '20', '50']); ax.minorticks_off()
    axs[0, 0].legend(ncol=5, loc='lower left', bbox_to_anchor=(0.0, 1.14), fontsize=6.8, columnspacing=1.1, handlelength=2.2)
    fig.savefig('figs/fig5_robust.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 6 coverage index
def fig_cover():
    C = N['cover']; regs = ['sparse', 'medium', 'dense']
    keys = [('true', 'simulated truth'), ('naive', 'naive (mapped flowers)'), ('direct', 'CENSUS, no spill-over'), ('spill0.25', 'CENSUS, spill-over $s$=0.25')]
    fig, ax = plt.subplots(figsize=(3.4, 2.3)); fig.subplots_adjust(left=0.15, right=0.99, bottom=0.14, top=0.76)
    w = 0.19
    for i, (k, lab) in enumerate(keys):
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, [C[g][k][0] for g in regs], w * 0.92, yerr=[C[g][k][1] for g in regs], color=['white', '0.3', '0.6', '0.85'][i], ec='black', lw=0.6,
               hatch='///' if i == 0 else None, capsize=1.5, error_kw=dict(lw=0.6), label=lab)
    ax.set_xticks(range(3)); ax.set_xticklabels(['sparse', 'medium', 'dense']); ax.set_ylim(0.5, 0.95)
    ax.set_ylabel('pollination coverage')
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.45, 1.0), fontsize=6.4, columnspacing=0.8)
    fig.savefig('figs/fig6_cover.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 7 planner
def fig_planner():
    P = N['planner']; pols = [('fixed', 'fixed order'), ('random', 'random (no repeat)'), ('nbv', 'volumetric NBV'), ('census', 'CENSUS expected discovery')]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.25, left=0.075, right=0.99, bottom=0.17, top=0.75))
    for ax, g, tag in zip(axs, ['medium', 'dense'], 'ab'):
        for i, (p, lab) in enumerate(pols):
            y = np.array(P[g][p]['seen']); sd = np.array(P[g][p]['seen_sd'])
            x = np.arange(1, len(y) + 1)
            ax.errorbar(x + (i - 1.5) * 0.06, y, yerr=1.96 * sd / np.sqrt(8), color='black' if p == 'census' else GR[i + 1], marker=MK[i], ms=3.2,
                        lw=1.4 if p == 'census' else 0.9, ls='-' if p == 'census' else LS[i + 1], capsize=1.5, mfc='black' if p == 'census' else 'white', label=lab)
        ax.axhline(0.9, color='black', lw=0.5, ls=(0, (1, 2)))
        ax.set_xlabel('flight index'); ax.set_ylabel('fraction of flowers seen'); ax.set_title(f'({tag}) {g} canopy', fontsize=7.5)
        ax.set_ylim(0.35, 1.0)
    axs[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(1.1, 1.13), fontsize=6.8, columnspacing=1.0, handlelength=2.2)
    fig.savefig('figs/fig7_planner.png', dpi=300); plt.close(fig)


# ------------------------------------------------------------------ Fig. 8 identity diagnostics
def fig_identity():
    A = N['assoc']; order = [('raw', 'raw\ngating'), ('bias', '+ pose-bias\nICP'), ('bias+app', '+ appearance\ncost'), ('full', '+ split\nrepair')]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.3, left=0.075, right=0.99, bottom=0.24, top=0.84))
    x = np.arange(4); w = 0.36
    axs[0].bar(x - w / 2, [100 * A[k]['ident']['dup'] for k, _ in order], w, color='0.35', ec='black', lw=0.6, label='duplicate tracks')
    axs[0].bar(x + w / 2, [100 * A[k]['ident']['loss'] for k, _ in order], w, color='white', ec='black', lw=0.6, hatch='///', label='flowers lost to merges')
    axs[0].set_xticks(x); axs[0].set_xticklabels([l for _, l in order]); axs[0].set_ylabel('rate (%)'); axs[0].set_title('(a) identity errors', fontsize=7.5)
    axs[0].legend(loc='upper right', fontsize=6.6)
    for i, (m, lab) in enumerate([('MVT', 'multi-view tracks'), ('HUG-G', 'flower-level CR'), ('CENSUS', 'CENSUS')]):
        y = [100 * A[k][m]['bias'] for k, _ in order]
        axs[1].plot(x, y, color='black' if m == 'CENSUS' else GR[i + 1], marker=MK[i], ms=3.5, lw=1.4 if m == 'CENSUS' else 0.9, ls='-' if m == 'CENSUS' else LS[i + 1], label=lab, mfc='black' if m == 'CENSUS' else 'white')
    axs[1].axhline(0, color='black', lw=0.5, ls=':'); axs[1].set_yscale('symlog', linthresh=10)
    axs[1].set_ylim(-30, 400); axs[1].set_yticks([-20, 0, 10, 100]); axs[1].set_yticklabels(['-20', '0', '10', '100']); axs[1].minorticks_off()
    axs[1].set_xticks(x); axs[1].set_xticklabels([l for _, l in order]); axs[1].set_ylabel('bias of $\\hat{N}$ (%)'); axs[1].set_title('(b) consequence for population estimates', fontsize=7.5)
    axs[1].legend(loc='upper right', fontsize=6.6)
    fig.savefig('figs/fig8_identity.png', dpi=300); plt.close(fig)


def fig_fail():
    Fl = pickle.load(open('results/fail.pkl', 'rb'))
    P_ = np.concatenate([s['Pdet'] for s in Fl]); E_ = np.concatenate([s['Em'] for s in Fl]); Mt = np.concatenate([s['m_true'] for s in Fl])
    nt = np.concatenate([s['ntr'] for s in Fl]); dep = np.concatenate([s['dep'] for s in Fl])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.27, left=0.075, right=0.99, bottom=0.2, top=0.88))
    data = [(E_ - Mt)[nt == n] for n in range(1, 9)]
    axs[0].boxplot(data, positions=range(1, 9), widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor='0.85', lw=0.6), medianprops=dict(color='black', lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    axs[0].plot(range(1, 9), [d.mean() for d in data], 'kD', ms=3.5, label='mean')
    axs[0].axhline(0, color='black', lw=0.5, ls=':')
    axs[0].set_xlabel('tracks in cluster region'); axs[0].set_ylabel('$\\mathbb{E}[m_k\\mid\\mathbf{c}_k]-m_k$ (flowers)')
    axs[0].set_title('(a) cluster-size error by region occupancy', fontsize=7.5); axs[0].legend(loc='lower left', fontsize=6.6)
    bins = [0.0, 0.45, 0.6, 0.7, 0.8, 0.9, 1.05]
    cen = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
    mae = [np.abs(E_ - Mt)[(dep >= a) & (dep < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
    bia = [(E_ - Mt)[(dep >= a) & (dep < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
    axs[1].plot(cen, mae, 'k-o', ms=3.5, lw=1.2, label='mean absolute error')
    axs[1].plot(cen, bia, color='0.45', marker='s', ms=3.5, lw=0.9, ls='--', mfc='white', label='mean error')
    axs[1].axhline(0, color='black', lw=0.5, ls=':')
    axs[1].set_xlabel('normalised canopy depth of cluster $\\delta_k$'); axs[1].set_ylabel('flowers per cluster')
    axs[1].set_title('(b) error against canopy depth', fontsize=7.5); axs[1].legend(loc='center left', fontsize=6.6)
    fig.savefig('figs/fig9_fail.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    import os, sys
    os.makedirs('figs', exist_ok=True)
    for f in (sys.argv[1:] or ['arch', 'maps', 'main', 'flights', 'robust', 'cover', 'planner', 'identity']):
        globals()['fig_' + f]()
        print('fig', f)

