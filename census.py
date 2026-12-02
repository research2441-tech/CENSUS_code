"""CENSUS: occlusion-aware flower-level pollination state mapping with multi-flight
capture-recapture estimation of unseen blossoms.  Simulator + estimator + baselines.
All quantities in metres.  Deterministic given seeds."""
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.special import expit
from scipy.spatial import cKDTree

VOX = 0.1          # canopy leaf-area voxel (m)
G_PROJ = 0.5       # leaf projection function
ROW_SP, TREE_SP = 3.5, 1.5
STANDOFF = 1.2
PASSES = [('W', 1.6), ('E', 1.6), ('W', 1.1), ('E', 1.1), ('W', 2.3), ('E', 2.3), ('T', 3.9)]
FIXED_ORDER = list(range(7))


# ---------------------------------------------------------------- orchard
class Orchard:
    def __init__(self, seed, density=1.0, rows=3, trees=6, het=0.5, clusters_mean=26, clu_sd=0.022):
        rng = np.random.default_rng(seed)
        self.rows, self.trees = rows, trees
        self.nx, self.ny, self.nz = int(rows * ROW_SP / VOX) + 2, int(trees * TREE_SP / VOX) + 20, 40
        lad = np.zeros((self.nx, self.ny, self.nz))
        gx = (np.arange(self.nx) + 0.5) * VOX
        gy = (np.arange(self.ny) + 0.5) * VOX - 1.0
        gz = (np.arange(self.nz) + 0.5) * VOX
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing='ij')
        self.centres, self.axes = [], []
        fl_pos, fl_tree, fl_norm, fl_clu = [], [], [], []
        cid = 0
        for r in range(rows):
            for t in range(trees):
                c = np.array([(r + 0.5) * ROW_SP, (t + 0.5) * TREE_SP, 1.75 + rng.normal(0, 0.05)])
                ax = np.array([0.80, 0.75, 0.95]) * rng.uniform(0.9, 1.1, 3)
                self.centres.append(c); self.axes.append(ax)
                rho = np.sqrt(((X - c[0]) / ax[0]) ** 2 + ((Y - c[1]) / ax[1]) ** 2 + ((Z - c[2]) / ax[2]) ** 2)
                inside = rho < 1.0
                shell = 0.55 + 0.9 * np.clip(rho, 0, 1) ** 2
                lad_t = density * 2.2 * shell * rng.lognormal(0, 0.35, X.shape)
                lad = np.where(inside, np.maximum(lad, lad_t), lad)
                k = rng.poisson(clusters_mean)
                for _ in range(k):
                    # radial depth biased to periphery but with interior clusters
                    rr = rng.beta(2.6, 1.4) * 0.97
                    d = rng.normal(size=3); d /= np.linalg.norm(d)
                    if d[2] < -0.6:
                        d[2] *= -0.5; d /= np.linalg.norm(d)
                    cp = c + rr * ax * d
                    nf = rng.choice([4, 5, 6], p=[0.25, 0.5, 0.25])
                    for f in range(nf):
                        fp = cp + rng.normal(0, clu_sd, 3)
                        nrm = d + rng.normal(0, 0.8, 3); nrm[2] += 0.4; nrm /= np.linalg.norm(nrm)
                        fl_pos.append(fp); fl_tree.append(r * trees + t); fl_norm.append(nrm); fl_clu.append(cid)
                    cid += 1
        self.lad = lad
        self.pos = np.array(fl_pos); self.tree = np.array(fl_tree); self.norm = np.array(fl_norm); self.clu = np.array(fl_clu)
        self.N = len(self.pos)
        self.h = rng.normal(0, het, self.N)                 # latent detectability (size, petal state)
        self.app = rng.normal(0, 1, (self.N, 8))            # appearance embedding
        self.row = self.tree // trees
        self.centres = np.array(self.centres); self.axes = np.array(self.axes)
        self.rng = rng

    def noisy_map(self, sigma_m, seed):
        rng = np.random.default_rng(seed)
        m = self.lad * rng.lognormal(0, sigma_m, self.lad.shape) if sigma_m > 0 else self.lad.copy()
        return m

    def radial_unit(self, x, tree):
        c = self.centres[tree]
        d = x - c
        return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)

    def depth(self, x, tree):
        c, ax = self.centres[tree], self.axes[tree]
        return np.sqrt((((x - c) / ax) ** 2).sum(1))


# ---------------------------------------------------------------- ray casting
def transmittance(lad, src, dst, step=0.05, stop=0.06):
    """Beer-Lambert transmittance from camera src (K,3) to flower dst (K,3) through LAD grid."""
    v = dst - src
    L = np.linalg.norm(v, axis=1)
    n = int(np.ceil(L.max() / step))
    s = np.linspace(0, 1, n)[None, :]
    usable = (1 - stop / L)[:, None]
    pts = src[:, None, :] + (s * usable)[..., None] * v[:, None, :]
    idx = np.floor(pts / VOX).astype(int)
    idx[..., 1] += 10
    nx, ny, nz = lad.shape
    ok = (idx[..., 0] >= 0) & (idx[..., 0] < nx) & (idx[..., 1] >= 0) & (idx[..., 1] < ny) & (idx[..., 2] >= 0) & (idx[..., 2] < nz)
    idx = np.clip(idx, 0, [nx - 1, ny - 1, nz - 1])
    vals = np.where(ok, lad[idx[..., 0], idx[..., 1], idx[..., 2]], 0.0)
    ds = (L * usable[:, 0]) / max(n - 1, 1)
    tau = G_PROJ * vals.sum(1) * ds
    return np.exp(-tau)


def pass_geometry(orch, pts, rows_of_pts, pas, nframes=5, frame_dy=0.45):
    """Best-frame geometry of every point for pass pas=(side,height).  Returns list of
    (camera positions (K,F,3))."""
    side, hgt = pas
    rx = (rows_of_pts + 0.5) * ROW_SP
    K = len(pts)
    offs = (np.arange(nframes) - nframes // 2) * frame_dy
    cam = np.zeros((K, nframes, 3))
    ybase = np.round(pts[:, 1] / frame_dy) * frame_dy
    cam[:, :, 1] = ybase[:, None] + offs[None, :]
    if side == 'W':
        cam[:, :, 0] = (rx - STANDOFF)[:, None]; cam[:, :, 2] = hgt
    elif side == 'E':
        cam[:, :, 0] = (rx + STANDOFF)[:, None]; cam[:, :, 2] = hgt
    else:
        cam[:, :, 0] = rx[:, None]; cam[:, :, 2] = hgt
    return cam


def view_covariates(orch, lad, pts, rows_of_pts, trees_of_pts, pas, normals=None):
    """Per-point covariates of the best frame of a pass: log T, range, |elevation|, facing,
    cos(true normal) if normals given."""
    cam = pass_geometry(orch, pts, rows_of_pts, pas)
    K, F, _ = cam.shape
    src = cam.reshape(-1, 3); dst = np.repeat(pts, F, axis=0)
    T = transmittance(lad, src, dst).reshape(K, F)
    vec = dst.reshape(K, F, 3) - cam
    rng_ = np.linalg.norm(vec, axis=2)
    vd = vec / rng_[..., None]
    elev = np.abs(np.arcsin(np.clip(vd[..., 2], -1, 1)))
    rad = orch.radial_unit(pts, trees_of_pts)
    facing = -(vd * rad[:, None, :]).sum(2)
    score = np.log(T + 1e-3) - 0.6 * (rng_ - 1.0) - 0.5 * elev + 0.5 * facing
    b = np.argmax(score, axis=1)
    ii = np.arange(K)
    out = dict(logT=np.log(T[ii, b] + 1e-3), rng=rng_[ii, b], elev=elev[ii, b], facing=facing[ii, b])
    if normals is not None:
        out['cosn'] = np.clip(-(vd[ii, b] * normals).sum(1), -1, 1)
    return out


TRUE_COEF = dict(a0=0.9, logT=1.15, cosn=1.3, rng=-0.9, elev=-0.9, illum=0.55)


def true_detect_prob(cov, h, illum, a0_shift=0.0):
    z = (TRUE_COEF['a0'] + a0_shift + TRUE_COEF['logT'] * cov['logT'] + TRUE_COEF['cosn'] * cov['cosn']
         + TRUE_COEF['rng'] * (cov['rng'] - 1.2) + TRUE_COEF['elev'] * cov['elev'] + TRUE_COEF['illum'] * illum + h)
    return expit(z)


# ---------------------------------------------------------------- flights
class Campaign:
    """Runs flights over an orchard and keeps raw detections."""

    def __init__(self, orch, seed, pose_bias=0.04, fp_rate=0.03, a0_shift=0.0, pos_noise=1.0, nrm_noise=0.35):
        self.nrm_noise = nrm_noise
        self.o = orch
        self.rng = np.random.default_rng(seed)
        self.pose_bias, self.fp_rate, self.a0_shift, self.pos_noise = pose_bias, fp_rate, a0_shift, pos_noise
        self.flights = []          # list of dict(passes per row, illum, dets)
        self._cov_cache = {}

    def true_cov(self, pas):
        if pas not in self._cov_cache:
            o = self.o
            self._cov_cache[pas] = view_covariates(o, o.lad, o.pos, o.row, o.tree, PASSES[pas], o.norm)
        return self._cov_cache[pas]

    def fly(self, pass_per_row):
        o, rng = self.o, self.rng
        illum = float(rng.normal(0, 1))
        dets = []
        bias = rng.normal(0, self.pose_bias, 3) if self.pose_bias > 0 else np.zeros(3)
        for r in range(o.rows):
            pas = pass_per_row[r]
            cov = self.true_cov(pas)
            sel = np.where(o.row == r)[0]
            sub = {k: v[sel] for k, v in cov.items()}
            p = true_detect_prob(sub, o.h[sel], illum, self.a0_shift)
            hit = rng.random(len(sel)) < p
            ids = sel[hit]
            T = np.exp(sub['logT'][hit])
            sig = self.pos_noise * (0.006 + 0.012 * (1 - T))
            xyz = o.pos[ids] + bias + rng.normal(0, 1, (len(ids), 3)) * sig[:, None]
            app = o.app[ids] + rng.normal(0, 0.55, (len(ids), 8))
            nrm = o.norm[ids] + rng.normal(0, self.nrm_noise, (len(ids), 3))
            score = rng.beta(6, 2, len(ids))
            # false positives: leaf / bud confusions on the visible canopy surface
            nfp = rng.poisson(self.fp_rate * max(len(ids), 1))
            if nfp:
                tt = rng.choice(np.arange(r * o.trees, (r + 1) * o.trees), nfp)
                d = rng.normal(size=(nfp, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
                side_x = {'W': -1, 'E': 1, 'T': 0}[PASSES[pas][0]]
                if side_x: d[:, 0] = np.abs(d[:, 0]) * side_x
                else: d[:, 2] = np.abs(d[:, 2])
                fxyz = o.centres[tt] + rng.uniform(0.75, 1.0, (nfp, 1)) * o.axes[tt] * d + bias
                xyz = np.vstack([xyz, fxyz]); app = np.vstack([app, rng.normal(0, 1.2, (nfp, 8))])
                fn = rng.normal(size=(nfp, 3)); nrm = np.vstack([nrm, fn])
                score = np.concatenate([score, rng.beta(2, 4, nfp)]); ids = np.concatenate([ids, -np.ones(nfp, int)])
                rows_ = np.full(len(ids), r)
            else:
                rows_ = np.full(len(ids), r)
            dets.append(dict(xyz=xyz, app=app, score=score, gt=ids, row=rows_, nrm=nrm))
        D = {k: np.concatenate([d[k] for d in dets]) for k in dets[0]}
        self.flights.append(dict(passes=list(pass_per_row), illum=illum, det=D, bias=bias))
        return D


# ---------------------------------------------------------------- association
class TrackMap:
    def __init__(self, bias_correct=True, use_app=True, gate=3.2, split_repair=True, sig=0.016):
        self.bc, self.ua, self.gate, self.sr, self.sig = bias_correct, use_app, gate, split_repair, sig
        self.pos = np.zeros((0, 3)); self.app = np.zeros((0, 8)); self.n = np.zeros(0); self.nrm = np.zeros((0, 3))
        self.hist = []; self.score = []; self.gt = []; self.row = np.zeros(0, int)
        self.F = 0
        self.biases = []

    def _cost(self, xyz, app):
        d = np.linalg.norm(xyz[:, None, :] - self.pos[None, :, :], axis=2) / self.sig
        c = d ** 2
        if self.ua:
            da = np.linalg.norm(app[:, None, :] - self.app[None, :, :], axis=2) ** 2 / (8 * (0.55 ** 2 * 2))
            c = c + 2.0 * da
        return c, d

    def add_flight(self, D):
        j = self.F; self.F += 1
        for h in self.hist: h.append(0)
        xyz, app = D['xyz'].copy(), D['app']
        if len(self.pos) == 0:
            self.biases.append(np.zeros(3))
            self._new(np.arange(len(xyz)), xyz, D, j); return
        if self.bc:
            b = np.zeros(3)
            tree = cKDTree(self.pos)
            for it in range(15):
                dd, nn = tree.query(xyz - b, k=1)
                # mutual nearest neighbours only: removes the selection bias of one-way matching
                rt = cKDTree(xyz - b); _, back = rt.query(self.pos[nn], k=1)
                mutual = back == np.arange(len(xyz))
                gate = np.quantile(dd[mutual], 0.6) if mutual.sum() > 10 else np.inf
                good = mutual & (dd <= gate)
                res = (xyz - b)[good] - self.pos[nn[good]]
                step = np.median(res, axis=0)
                b = b + step
                if np.linalg.norm(step) < 1e-4:
                    break
            xyz = xyz - b
        else:
            b = np.zeros(3)
        self.biases.append(b)
        assigned = np.full(len(xyz), -1)
        for r in np.unique(D['row']):
            di = np.where(D['row'] == r)[0]; ti = np.where(self.row == r)[0]
            if len(ti) == 0 or len(di) == 0: continue
            dpos = np.linalg.norm(xyz[di][:, None, :] - self.pos[ti][None, :, :], axis=2) / self.sig
            c = dpos ** 2
            if self.ua:
                da = np.linalg.norm(app[di][:, None, :] - self.app[ti][None, :, :], axis=2) ** 2 / (2 * 0.55 ** 2 * 8)
                c = c + 2.0 * (da - 1.0)
            big = 1e6
            cc = np.where(dpos < self.gate, c, big)
            a, b_ = linear_sum_assignment(cc)
            ok = cc[a, b_] < big
            assigned[di[a[ok]]] = ti[b_[ok]]
        for k in np.where(assigned >= 0)[0]:
            t = assigned[k]
            n = self.n[t]
            self.pos[t] = (self.pos[t] * n + xyz[k]) / (n + 1)
            self.app[t] = (self.app[t] * n + app[k]) / (n + 1)
            self.nrm[t] = self.nrm[t] + D['nrm'][k]
            self.n[t] = n + 1
            self.hist[t][j] = 1; self.score[t].append(D['score'][k]); self.gt[t].append(D['gt'][k])
        self._new(np.where(assigned < 0)[0], xyz, D, j)

    def _new(self, idx, xyz, D, j):
        for k in idx:
            h = [0] * self.F; h[j] = 1
            self.hist.append(h); self.score.append([D['score'][k]]); self.gt.append([D['gt'][k]])
        self.pos = np.vstack([self.pos, xyz[idx]]); self.app = np.vstack([self.app, D['app'][idx]]); self.nrm = np.vstack([self.nrm, D['nrm'][idx]])
        self.n = np.concatenate([self.n, np.ones(len(idx))]); self.row = np.concatenate([self.row, D['row'][idx]])

    def repair(self):
        """Merge track pairs that are spatially compatible and never co-detected in a flight."""
        if not self.sr or len(self.pos) < 2: return 0
        H = np.array(self.hist)
        tree = cKDTree(self.pos)
        pairs = tree.query_pairs(r=2.4 * self.sig, output_type='ndarray')
        if len(pairs) == 0: return 0
        merged = 0; dead = np.zeros(len(self.pos), bool)
        dd = np.linalg.norm(self.pos[pairs[:, 0]] - self.pos[pairs[:, 1]], axis=1)
        for (a, b), d in sorted(zip(map(tuple, pairs), dd), key=lambda x: x[1]):
            if dead[a] or dead[b] or self.row[a] != self.row[b]: continue
            if (H[a] & H[b]).any(): continue
            da = np.linalg.norm(self.app[a] - self.app[b]) ** 2 / (8 * 0.55 ** 2 * (1 / self.n[a] + 1 / self.n[b]))
            if da > 1.6: continue
            na, nb = self.n[a], self.n[b]
            self.pos[a] = (self.pos[a] * na + self.pos[b] * nb) / (na + nb)
            self.app[a] = (self.app[a] * na + self.app[b] * nb) / (na + nb)
            self.n[a] = na + nb; H[a] = H[a] | H[b]; self.nrm[a] = self.nrm[a] + self.nrm[b]
            self.score[a] += self.score[b]; self.gt[a] += self.gt[b]
            dead[b] = True; merged += 1
        keep = ~dead
        self.hist = [list(H[i]) for i in np.where(keep)[0]]
        self.score = [self.score[i] for i in np.where(keep)[0]]; self.gt = [self.gt[i] for i in np.where(keep)[0]]
        self.pos, self.app, self.n, self.row, self.nrm = self.pos[keep], self.app[keep], self.n[keep], self.row[keep], self.nrm[keep]
        return merged

    def normals(self):
        return self.nrm / (np.linalg.norm(self.nrm, axis=1, keepdims=True) + 1e-9)

    def H(self):
        return np.array(self.hist, dtype=float)

    def gt_major(self):
        out = []
        for g in self.gt:
            g = np.array(g); r = g[g >= 0]
            out.append(np.bincount(r).argmax() if len(r) and (len(r) >= len(g) / 2) else -1)
        return np.array(out)


def assign_tree(orch, pos, row):
    trees = np.arange(orch.rows * orch.trees)
    out = np.zeros(len(pos), int)
    for r in np.unique(row):
        sel = np.where(row == r)[0]
        tt = trees[trees // orch.trees == r]
        d = ((pos[sel][:, None, :] - orch.centres[tt][None]) / orch.axes[tt][None]) ** 2
        out[sel] = tt[np.argmin(d.sum(2), axis=1)]
    return out


# ---------------------------------------------------------------- reality calibration
class Reality:
    """Platt-type calibration of P(track is a real flower | detector scores)."""
    def fit(self, tm):
        s = np.array([np.mean(x) for x in tm.score]); m = np.array([np.max(x) for x in tm.score])
        y = (tm.gt_major() >= 0).astype(float)
        X = np.c_[np.ones(len(s)), s, m]
        def nll(w):
            z = X @ w; return np.sum(np.logaddexp(0, z) - y * z) + 1e-3 * w @ w
        self.w = minimize(nll, np.zeros(3), method='BFGS').x
        return self

    def __call__(self, tm):
        s = np.array([np.mean(x) for x in tm.score]); m = np.array([np.max(x) for x in tm.score])
        return expit(np.c_[np.ones(len(s)), s, m] @ self.w)


# ---------------------------------------------------------------- Huggins estimator
def design(camp, lad_hat, pos, row, tree, kind='full', nrm=None):
    """Per-track per-flight covariate tensor X (n, F, d)."""
    o = camp.o
    cols = []
    cache = {}
    for f in camp.flights:
        pr = np.array([f['passes'][r] for r in row])
        lt = np.zeros(len(pos)); rg = np.zeros(len(pos)); el = np.zeros(len(pos)); fc = np.zeros(len(pos)); cn = np.zeros(len(pos))
        for pas in np.unique(pr):
            sel = np.where(pr == pas)[0]
            cov = view_covariates(o, lad_hat, pos[sel], row[sel], tree[sel], PASSES[pas], None if nrm is None else nrm[sel])
            lt[sel], rg[sel], el[sel], fc[sel] = cov['logT'], cov['rng'], cov['elev'], cov['facing']
            if nrm is not None: cn[sel] = cov['cosn']
        il = np.full(len(pos), f['illum'])
        cols.append(np.c_[lt, rg - 1.2, el, fc, il, cn])
    X = np.stack(cols, axis=1)                       # n, F, 5
    n, F, _ = X.shape
    one = np.ones((n, F, 1))
    if kind in ('full', 'nore'):                      # map geometry + measured petal normal
        Z = np.concatenate([one, X[:, :, [0, 1, 2, 4, 5]]], axis=2)
    elif kind in ('facing', 'facing_nore'):           # radial-facing proxy instead of measured normal
        Z = np.concatenate([one, X[:, :, [0, 1, 2, 4, 3]]], axis=2)
    elif kind in ('Mt', 'Mth'):                       # flight fixed effects only
        Z = np.tile(np.eye(F)[None], (n, 1, 1))
    return Z

RE_KINDS = ('full', 'facing', 'Mth')
GH_T, GH_W = np.polynomial.hermite_e.hermegauss(15)
GH_W = GH_W / GH_W.sum()


def _cl(theta, H, Z, w, re):
    """Weighted conditional log-likelihood (Huggins) with optional logit-normal random effect."""
    d = Z.shape[2]
    beta = theta[:d]
    eta = Z @ beta
    if re:
        su = np.exp(theta[d])
        e = eta[..., None] + su * GH_T[None, None, :]          # n,F,K
        p = expit(e)
        lik = np.exp((H[..., None] * np.log(p + 1e-12) + (1 - H[..., None]) * np.log1p(-p + 1e-12)).sum(1))  # n,K
        ps = -np.expm1(np.log1p(-p + 1e-12).sum(1))            # n,K
        num = lik @ GH_W; den = ps @ GH_W
        return (w * (np.log(num + 1e-300) - np.log(den + 1e-12))).sum(), den
    p = expit(eta)
    ps = -np.expm1(np.log1p(-p + 1e-12).sum(1))
    ll = (H * np.log(p + 1e-12) + (1 - H) * np.log1p(-p + 1e-12)).sum(1) - np.log(ps + 1e-12)
    return (w * ll).sum(), ps


def huggins_fit(H, Z, w=None, re=False, ridge=1e-3):
    n, F, d = Z.shape
    w = np.ones(n) if w is None else w
    k = d + (1 if re else 0)
    th0 = np.zeros(k)
    if re: th0[d] = np.log(0.5)
    def f(th):
        return -_cl(th, H, Z, w, re)[0] + ridge * th[:d] @ th[:d]
    bounds = [(None, None)] * d + ([(np.log(0.02), np.log(4.0))] if re else [])
    res = minimize(f, th0, method='L-BFGS-B', bounds=bounds)
    th = res.x
    eps = 1e-3; I = np.zeros((k, k))
    for a in range(k):
        for b in range(a, k):
            ea = np.zeros(k); ea[a] = eps; eb = np.zeros(k); eb[b] = eps
            v = (f(th + ea + eb) - f(th + ea - eb) - f(th - ea + eb) + f(th - ea - eb)) / (4 * eps * eps)
            I[a, b] = I[b, a] = v
    return th, I


def marginal_pstar(Z, th, re):
    d = Z.shape[2]
    eta = Z @ th[:d]
    if re:
        p = expit(eta[..., None] + np.exp(th[d]) * GH_T[None, None, :])
        return (-np.expm1(np.log1p(-p + 1e-12).sum(1))) @ GH_W
    p = expit(eta)
    return -np.expm1(np.log1p(-p + 1e-12).sum(1))


def pstar_of(Z, beta, re=False):
    return marginal_pstar(Z, beta, re), None


def huggins_N(H, Z, w, th, I, re=False, groups=None):
    ps = marginal_pstar(Z, th, re)
    Nhat = (w / ps).sum()
    k = len(th); eps = 1e-4
    J = np.zeros((len(ps), k))
    for a in range(k):
        e = np.zeros(k); e[a] = eps
        J[:, a] = (marginal_pstar(Z, th + e, re) - marginal_pstar(Z, th - e, re)) / (2 * eps)
    D = -(w[:, None] / ps[:, None] ** 2 * J).sum(0)
    Iinv = np.linalg.pinv(I)
    var = (w * (1 - ps) / ps ** 2).sum() + D @ Iinv @ D
    out = dict(N=Nhat, se=np.sqrt(max(var, 0)), ps=ps)
    if groups is not None:
        Ng = {}
        for gk in np.unique(groups):
            s_ = groups == gk
            Dg = -(w[s_, None] / ps[s_, None] ** 2 * J[s_]).sum(0)
            vg = (w[s_] * (1 - ps[s_]) / ps[s_] ** 2).sum() + Dg @ Iinv @ Dg
            Ng[gk] = ((w[s_] / ps[s_]).sum(), np.sqrt(max(vg, 0)))
        out['groups'] = Ng
    return out


def chao_mh(H, w=None):
    k = H.sum(1)
    f1 = (k == 1).sum(); f2 = (k == 2).sum()
    S = len(H)
    if f2 > 0:
        return S + f1 ** 2 / (2 * f2)
    return S + f1 * (f1 - 1) / 2


# ---------------------------------------------------------------- unseen mass layer
def canopy_cells(orch, step=0.2):
    cells, trees, rows = [], [], []
    for t in range(orch.rows * orch.trees):
        c, ax = orch.centres[t], orch.axes[t]
        g = [np.arange(c[i] - ax[i], c[i] + ax[i] + 1e-9, step) for i in range(3)]
        P = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
        rho = np.sqrt((((P - c) / ax) ** 2).sum(1))
        P = P[rho < 0.98]
        cells.append(P); trees.append(np.full(len(P), t)); rows.append(np.full(len(P), t // orch.trees))
    return np.vstack(cells), np.concatenate(trees), np.concatenate(rows)


def unseen_layer(camp, lad_hat, beta, kind, tm_pos, tm_tree, w, ps, Nhat, cells, ctree, crow, step=0.2, mode='glm', cell_nrm=None):
    o = camp.o
    n_obs = w.sum()
    if mode == 'glm':
        Zc = design(camp, lad_hat, cells, crow, ctree, kind, cell_nrm)
        pc = cell_pstar(Zc, beta, kind)
        # count tracks per cell
        tc = cKDTree(cells)
        _, nn = tc.query(tm_pos, k=1)
        ncell = np.bincount(nn, weights=w, minlength=len(cells))
        dep = o.depth(cells, ctree)
        Xg = np.c_[np.ones(len(cells)), dep, dep ** 2, cells[:, 2] - 1.75]
        off = np.log(pc + 1e-6)
        def f(g):
            eta = Xg @ g + off
            mu = np.exp(eta)
            return (mu - ncell * eta).sum() + 1e-3 * g @ g, Xg.T @ (mu - ncell) + 2e-3 * g
        g = minimize(f, np.zeros(4), jac=True, method='L-BFGS-B').x
        lam = np.exp(Xg @ g)
        u = lam * (1 - pc)
        u = u * (Nhat - n_obs) / max(u.sum(), 1e-9)
        return u, pc
    if mode == 'ht':
        tc = cKDTree(cells)
        u = np.zeros(len(cells))
        idx = tc.query_ball_point(tm_pos, r=0.3)
        for i, ii in enumerate(idx):
            if len(ii):
                d = np.linalg.norm(cells[ii] - tm_pos[i], axis=1)
                k = np.exp(-0.5 * (d / 0.15) ** 2); k /= k.sum()
                u[ii] += w[i] * (1 / ps[i] - 1) * k
        return u, None
    if mode == 'vis':
        # visibility heuristic: (1 - best transmittance over flown passes)
        best = np.zeros(len(cells))
        for f in camp.flights:
            pr = np.array([f['passes'][r] for r in crow])
            for pas in np.unique(pr):
                s = pr == pas
                cov = view_covariates(o, lad_hat, cells[s], crow[s], ctree[s], PASSES[pas])
                best[s] = np.maximum(best[s], np.exp(cov['logT']))
        u = 1 - best
        u = u * (Nhat - n_obs) / max(u.sum(), 1e-9)
        return u, None


def true_unseen_cells(orch, detected_mask, cells):
    tc = cKDTree(cells)
    _, nn = tc.query(orch.pos[~detected_mask], k=1)
    return np.bincount(nn, minlength=len(cells))


# ---------------------------------------------------------------- full pipeline
def cell_pstar(Zc, th, kind):
    """Population-averaged detection probability of a hypothetical flower in each cell:
    the petal normal is unknown for an unseen flower, so cos(n) is integrated over the
    empirical distribution of measured normals (passed as columns of Zc replicated)."""
    return marginal_pstar(Zc, th, kind in RE_KINDS)


def run_census(camp, tm, reality, lad_hat, kind='full', use_reality=True):
    o = camp.o
    H = tm.H()
    w = reality(tm) if use_reality else np.ones(len(H))
    tree = assign_tree(o, tm.pos, tm.row)
    nrm = tm.normals() if kind in ('full', 'nore') else None
    Z = design(camp, lad_hat, tm.pos, tm.row, tree, kind, nrm)
    re = kind in RE_KINDS
    th, I = huggins_fit(H, Z, w, re=re)
    est = huggins_N(H, Z, w, th, I, re=re, groups=tree)
    est.update(beta=th, w=w, tree=tree, Z=Z, kind=kind, re=re, H=H)
    return est


# ---------------------------------------------------------------- pipeline + spike-in identity calibration
def associate(dets, bias_correct=True, use_app=True, split_repair=True):
    tm = TrackMap(bias_correct=bias_correct, use_app=use_app, split_repair=split_repair)
    for D in dets:
        tm.add_flight(D)
    tm.merged = tm.repair()
    return tm


def pipeline(camp, reality, lad_hat, dets=None, kind='full', use_reality=True, assoc=None):
    dets = [f['det'] for f in camp.flights] if dets is None else dets
    tm = associate(dets, **(assoc or {}))
    est = run_census(camp, tm, reality, lad_hat, kind=kind, use_reality=use_reality)
    return tm, est


def spike_in(camp, tm, est, lad_hat, frac=0.08, seed=0):
    """Generate virtual flowers beside mapped tracks and return augmented detection streams."""
    rng = np.random.default_rng(seed)
    o = camp.o
    w = est['w']; good = np.where(w > 0.9)[0]
    K = max(10, int(frac * len(good)))
    base = rng.choice(good, K)
    # sibling offsets drawn from the empirical nearest-neighbour distance between tracks
    tree = cKDTree(tm.pos)
    dnn = tree.query(tm.pos[good], k=2)[0][:, 1]
    d = rng.choice(dnn, K)
    u = rng.normal(size=(K, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    xs = tm.pos[base] + d[:, None] * u
    rows = tm.row[base]; trees_ = est['tree'][base]
    nrm_all = tm.normals()[good]
    nrm = nrm_all[rng.integers(0, len(good), K)]
    Z = design(camp, lad_hat, xs, rows, trees_, est['kind'], nrm if est['kind'] in ('full', 'nore') else None)
    th = est['beta']; dd = Z.shape[2]
    eta = Z @ th[:dd]
    if est['re']:
        eta = eta + np.exp(th[dd]) * rng.normal(size=(K, 1))
    p = expit(eta)
    Y = rng.random(p.shape) < p
    app = rng.normal(0, 1, (K, 8))
    scores_pool = np.concatenate([tm.score[i] for i in good])
    out = []
    for j, f in enumerate(camp.flights):
        D = f['det']; sel = np.where(Y[:, j])[0]
        covT = np.exp(Z[sel, j, 1]) if est['kind'] not in ('Mt', 'Mth') else np.full(len(sel), 0.5)
        sig = camp.pos_noise * (0.006 + 0.012 * (1 - covT))
        b = tm.biases[j]
        xyz = xs[sel] + b + rng.normal(0, 1, (len(sel), 3)) * sig[:, None]
        a = app[sel] + rng.normal(0, 0.55, (len(sel), 8))
        nn_ = nrm[sel] + rng.normal(0, camp.nrm_noise, (len(sel), 3))
        out.append(dict(xyz=np.vstack([D['xyz'], xyz]), app=np.vstack([D['app'], a]),
                        score=np.concatenate([D['score'], rng.choice(scores_pool, len(sel))]),
                        gt=np.concatenate([D['gt'], np.full(len(sel), -2)]), row=np.concatenate([D['row'], rows[sel]]),
                        nrm=np.vstack([D['nrm'], nn_])))
    return out, K


def fixed_beta_N(camp, tm, reality, lad_hat, est, use_reality=True):
    """Horvitz-Thompson total of a (possibly augmented) track map at the detection model of est."""
    o = camp.o
    w = reality(tm) if use_reality else np.ones(len(tm.pos))
    tree = assign_tree(o, tm.pos, tm.row)
    nrm = tm.normals() if est['kind'] in ('full', 'nore') else None
    Z = design(camp, lad_hat, tm.pos, tm.row, tree, est['kind'], nrm)
    ps = marginal_pstar(Z, est['beta'], est['re'])
    return (w / ps).sum(), w, ps, tree


def census_sic(camp, reality, lad_hat, kind='full', reps=3, frac=0.08, seed=0, assoc=None, base=None, use_reality=True):
    """CENSUS with spike-in identity calibration.  Virtual flowers are inserted into the raw
    detection stream, the association is re-run, and the Horvitz-Thompson total is re-evaluated
    at the fitted detection model; kappa = (N_aug - N_hat)/K is the identity-channel recovery."""
    tm, est = base if base is not None else pipeline(camp, reality, lad_hat, kind=kind, assoc=assoc, use_reality=use_reality)
    N0, _, _, _ = fixed_beta_N(camp, tm, reality, lad_hat, est, use_reality)
    kap = []
    for r in range(reps):
        dets, K = spike_in(camp, tm, est, lad_hat, frac, seed + r)
        tm2 = associate(dets, **(assoc or {}))
        N2, _, _, _ = fixed_beta_N(camp, tm2, reality, lad_hat, est, use_reality)
        kap.append((N2 - N0) / K)
    kap = np.array(kap); k = float(np.clip(kap.mean(), 0.5, 1.5))
    Nc = est['N'] / k
    se_k = kap.std(ddof=1) / np.sqrt(reps) if reps > 1 else 0.0
    se = Nc * np.sqrt((est['se'] / est['N']) ** 2 + (se_k / k) ** 2)
    groups = {g: (v[0] / k, v[1] / k) for g, v in est['groups'].items()}
    return dict(N=Nc, se=se, kappa=k, kappas=kap, N_raw=est['N'], se_raw=est['se'], groups=groups, tm=tm, est=est)


# ---------------------------------------------------------------- identity-robust capture-recount (cluster N-mixture)
def cluster_tracks(tm, keep, eps=0.07):
    """Single-linkage grouping of retained flower tracks into blossom clusters (same row)."""
    idx = np.where(keep)[0]
    lab = -np.ones(len(tm.pos), int)
    if len(idx) == 0:
        return lab, 0
    tree = cKDTree(tm.pos[idx])
    pairs = tree.query_pairs(eps, output_type='ndarray')
    parent = np.arange(len(idx))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in pairs:
        if tm.row[idx[a]] != tm.row[idx[b]]: continue
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    roots = np.array([find(a) for a in range(len(idx))])
    _, lab_ = np.unique(roots, return_inverse=True)
    lab[idx] = lab_
    return lab, lab_.max() + 1


def cluster_design(camp, lad_hat, pts, rows, tree, geometry=True, facing=True):
    """Cluster-level per-flight covariates: intercept, log T, range, |elevation|, illumination,
    and the radial-facing cosine of the cluster with respect to each pass."""
    if not geometry:
        return design(camp, lad_hat, pts, rows, tree, 'Mt', None)
    X = design(camp, lad_hat, pts, rows, tree, 'facing', None)      # one, logT, rng, elev, illum, facing
    return X if facing else X[:, :, :5]


class ClusterCensus:
    """Zero-truncated N-mixture on per-flight cluster counts with occlusion-geometry detection
    covariates and a cluster-level logit-normal random effect.  Cluster size m in {1..M} with a
    shifted-Poisson law whose mean depends on canopy depth."""

    def __init__(self, M=14, re=True, size_model='spois', geometry=True, facing=True, counts='detections', score_thr=0.5):
        self.M, self.re, self.size_model, self.geometry, self.facing = M, re, size_model, geometry, facing
        self.counts, self.score_thr = counts, score_thr

    def setup(self, camp, tm, reality, lad_hat, eps=0.10, thr=0.8, dets=None):
        dets = [f['det'] for f in camp.flights] if dets is None else dets
        o = camp.o
        w = reality(tm)
        keep = w > thr
        lab, K = cluster_tracks(tm, keep, eps)
        H = tm.H()
        F = H.shape[1]
        cen = np.zeros((K, 3)); ntr = np.zeros(K); rows = np.zeros(K, int); C_tr = np.zeros((K, F))
        for i in np.where(keep)[0]:
            k = lab[i]; C_tr[k] += H[i]; cen[k] += tm.pos[i]; ntr[k] += 1; rows[k] = tm.row[i]
        cen /= ntr[:, None]
        if self.counts == 'detections':
            # identity-free recounts: score-filtered detections of each flight binned into cluster regions
            rad = np.zeros(K)
            for i in np.where(keep)[0]:
                rad[lab[i]] = max(rad[lab[i]], np.linalg.norm(tm.pos[i] - cen[lab[i]]))
            rad = rad + 0.04
            C = np.zeros((K, F))
            kt = cKDTree(cen)
            for j, D in enumerate(dets):
                ok = D['score'] > self.score_thr
                x = D['xyz'][ok] - tm.biases[j]
                dd, nn = kt.query(x, k=1)
                inside = (dd <= rad[nn]) & (rows[nn] == D['row'][ok])
                np.add.at(C[:, j], nn[inside], 1)
        else:
            C = C_tr
        tree = assign_tree(o, cen, rows)
        X = cluster_design(camp, lad_hat, cen, rows, tree, self.geometry, self.facing)
        dep = o.depth(cen, tree)
        self.C, self.X, self.dep, self.cen, self.tree, self.rows, self.ntr, self.lab, self.K = C, X, dep, cen, tree, rows, ntr, lab, K
        self.M = int(max(self.M, C.max() + 8))
        return self

    def _unpack(self, th):
        d = self.X.shape[2]
        beta = th[:d]; i = d
        su = np.exp(th[i]) if self.re else 0.0; i += 1 if self.re else 0
        g = th[i:i + 2]
        return beta, su, g

    def size_pmf(self, g, dep):
        m = np.arange(1, self.M + 1)
        mu = np.exp(g[0] + g[1] * (dep - 0.6))                  # mean of m-1
        from scipy.stats import poisson
        P = poisson.pmf(m[None, :] - 1, mu[:, None])
        return P / P.sum(1, keepdims=True)

    def _terms(self, th, X=None, C=None, dep=None):
        X = self.X if X is None else X; C = self.C if C is None else C; dep = self.dep if dep is None else dep
        beta, su, g = self._unpack(th)
        eta = X @ beta                                           # K,F
        T = GH_T if self.re else np.array([0.0]); Wt = GH_W if self.re else np.array([1.0])
        p = expit(eta[..., None] + su * T[None, None, :])        # K,F,U
        m = np.arange(1, self.M + 1)
        from scipy.special import gammaln
        lp = np.log(p + 1e-12); lq = np.log1p(-p + 1e-12)
        # log Binomial(c; m, p) for all m: K,F,U,M
        cc = C[..., None, None]
        mm = m[None, None, None, :]
        lbin = np.where(cc <= mm, gammaln(mm + 1) - gammaln(cc + 1) - gammaln(np.maximum(mm - cc, 0) + 1)
                        + cc * lp[..., None] + (mm - cc) * lq[..., None], -np.inf)
        lprod = lbin.sum(1)                                      # K,U,M
        lmiss = (m[None, None, :] * lq.sum(1)[..., None])        # K,U,M : log P(all zero | m,u)
        pm = self.size_pmf(g, dep)                               # K,M
        lik_um = np.exp(lprod) * pm[:, None, :]                  # K,U,M
        miss_um = np.exp(lmiss) * pm[:, None, :]
        lik = (lik_um.sum(2) * Wt[None, :]).sum(1)               # K
        miss = (miss_um.sum(2) * Wt[None, :]).sum(1)
        post_m = (lik_um * Wt[None, :, None]).sum(1)             # K,M (unnormalised posterior of m)
        miss_m = (miss_um * Wt[None, :, None]).sum(1)            # K,M joint P(m, missed)
        return lik, miss, post_m, miss_m, pm

    def nll(self, th):
        lik, miss, *_ = self._terms(th)
        d = self.X.shape[2]
        return -(np.log(lik + 1e-300) - np.log1p(-miss + 1e-12)).sum() + 1e-3 * (th[:d] @ th[:d])

    def fit(self):
        d = self.X.shape[2]
        th0 = np.r_[np.zeros(d), [np.log(0.5)] if self.re else [], [np.log(3.0), 0.0]]
        bounds = [(None, None)] * d + ([(np.log(0.02), np.log(3.0))] if self.re else []) + [(None, None), (-5, 5)]
        res = minimize(self.nll, th0, method='L-BFGS-B', bounds=bounds)
        self.th = res.x
        k = len(self.th); eps = 1e-3; I = np.zeros((k, k)); f = self.nll; th = self.th
        for a in range(k):
            for b in range(a, k):
                ea = np.zeros(k); ea[a] = eps; eb = np.zeros(k); eb[b] = eps
                I[a, b] = I[b, a] = (f(th + ea + eb) - f(th + ea - eb) - f(th - ea + eb) + f(th - ea - eb)) / (4 * eps * eps)
        self.I = I
        return self

    def totals(self, th=None):
        th = self.th if th is None else th
        lik, miss, post_m, miss_m, pm = self._terms(th)
        m = np.arange(1, self.M + 1)
        Em_obs = (post_m * m).sum(1) / post_m.sum(1)            # E[m | counts, detected]
        Pdet = 1 - miss
        Em_miss = (miss_m * m).sum(1) / np.maximum(miss_m.sum(1), 1e-300)
        per = Em_obs + (1 - Pdet) / Pdet * Em_miss               # flowers represented by cluster k
        return per, Em_obs, Pdet, Em_miss

    def estimate(self):
        per, Em_obs, Pdet, Em_miss = self.totals()
        N = per.sum()
        k = len(self.th); eps = 1e-4; J = np.zeros((self.K, k))
        for a in range(k):
            e = np.zeros(k); e[a] = eps
            J[:, a] = (self.totals(self.th + e)[0] - self.totals(self.th - e)[0]) / (2 * eps)
        Iinv = np.linalg.pinv(self.I)
        D = J.sum(0)
        var_ht = ((1 - Pdet) / Pdet ** 2 * Em_miss ** 2).sum()
        # posterior variance of m within detected clusters
        _, _, post_m, _, _ = self._terms(self.th)
        m = np.arange(1, self.M + 1)
        pn = post_m / post_m.sum(1, keepdims=True)
        var_m = (pn * m ** 2).sum(1) - Em_obs ** 2
        var = var_ht + var_m.sum() + D @ Iinv @ D
        self.per, self.Pdet, self.Em_obs, self.Em_miss = per, Pdet, Em_obs, Em_miss
        groups = {}
        for t in np.unique(self.tree):
            s = self.tree == t
            Dg = J[s].sum(0)
            vg = ((1 - Pdet[s]) / Pdet[s] ** 2 * Em_miss[s] ** 2).sum() + var_m[s].sum() + Dg @ Iinv @ Dg
            groups[t] = (per[s].sum(), np.sqrt(max(vg, 0)))
        return dict(N=N, se=np.sqrt(max(var, 0)), groups=groups, K=self.K)


def census_cluster(camp, reality, lad_hat, tm=None, assoc=None, **kw):
    tm = associate([f['det'] for f in camp.flights], **(assoc or {})) if tm is None else tm
    cc = ClusterCensus(**kw).setup(camp, tm, reality, lad_hat).fit()
    out = cc.estimate(); out['cc'] = cc; out['tm'] = tm
    return out
