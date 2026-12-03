"""All local maxima of ln p_S (lossy / dark-count detection, m = 3) on Omega_mu.

Coordinates theta = s (1,1,1) + u1 e1 + u2 e2 with e1 = (1,-1,0)/sqrt2, e2 = (1,1,-2)/sqrt6.  smax is nondecreasing
in s, so the boundary is s = s_mu(u1, u2).  Grid: (u1, u2) in [-U, U]^2 and depth d = s_mu - s in {0} U geomspace.
Discrete local maxima (26-neighborhood) are refined as in maxfind2: interior by modified Newton with exact
derivatives (classification by negative definite Hessian and Newton distance), boundary by Nelder-Mead on
phi(u) = f(theta(s_mu(u), u)), accepted if phi is lower on a ring of 24 points around the maximizer and df/ds > 0.
"""
import numpy as np
import numba as nb
from scipy.optimize import minimize
from . import lossy_nb as L

E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
ONE = np.ones(3)


@nb.njit(cache=True)
def _smax_su3(B, s, u1, u2):
    th = np.empty(3)
    a = 1.0 / np.sqrt(2.0)
    b = 1.0 / np.sqrt(6.0)
    th[0] = s + a * u1 + b * u2
    th[1] = s - a * u1 + b * u2
    th[2] = s - 2.0 * b * u2
    return L.smax2_of(B, th)


@nb.njit(cache=True)
def bscalar3(B, u1, u2, cap):
    lo, hi = -80.0, 40.0
    for it in range(200):
        mid = 0.5 * (lo + hi)
        if _smax_su3(B, mid, u1, u2) <= cap:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return lo


@nb.njit(parallel=True, cache=True)
def bgrid3(B, U1, U2, cap):
    out = np.empty((U1.shape[0], U2.shape[0]))
    for i in nb.prange(U1.shape[0]):
        for j in range(U2.shape[0]):
            out[i, j] = bscalar3(B, U1[i], U2[j], cap)
    return out


@nb.njit(cache=True)
def _cands3(F, bounded):
    n1, n2, nd = F.shape
    out = np.zeros((n1 * n2 * nd // 4 + 16, 4), dtype=np.int64)
    c = 0
    for i in range(n1):
        for j in range(n2):
            for k in range(nd):
                v = F[i, j, k]
                if not np.isfinite(v):
                    continue
                ok = True
                edge = 0
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        for dk in range(-1, 2):
                            if di == 0 and dj == 0 and dk == 0:
                                continue
                            ii = i + di
                            jj = j + dj
                            kk = k + dk
                            if ii >= 0 and ii < n1 and jj >= 0 and jj < n2 and kk >= 0 and kk < nd:
                                if F[ii, jj, kk] > v:
                                    ok = False
                            else:
                                if not (bounded and kk < 0 and ii >= 0 and ii < n1 and jj >= 0 and jj < n2):
                                    edge = 1
                if ok and c < out.shape[0]:
                    out[c, 0] = i
                    out[c, 1] = j
                    out[c, 2] = k
                    out[c, 3] = edge
                    c += 1
    return out[:c]


def theta_su3(s, u1, u2):
    return s * ONE + u1 * E1 + u2 * E2


class Problem3:
    def __init__(self, B, n, eta=1.0, delta=0.0, mu=1.0):
        self.B = np.ascontiguousarray(B, dtype=np.complex128)
        self.n = tuple(int(v) for v in n)
        self.eta = eta
        self.delta = delta
        self.mu = float(mu)
        self.cap = self.mu if self.mu < 1 else 1.0
        self.capeval = self.mu * (1 + 1e-10) if self.mu < 1 else 1.0

    def f(self, th):
        return L.lnp(self.B, th, self.n, self.eta, self.delta, cap=self.capeval)

    def full(self, th):
        return L.full(self.B, th, self.n, self.eta, self.delta)

    def smax(self, th):
        return L.smax(self.B, th)

    def s_mu(self, u1, u2):
        return bscalar3(self.B, float(u1), float(u2), self.cap)


def refine_interior3(P, th0, maxit=200, maxstep=2.0):
    th = np.array(th0, float)
    f, g, H = P.full(th)
    status = "maxit"
    for it in range(maxit):
        ev = np.linalg.eigvalsh(H)
        if ev[-1] < 0:
            step = -np.linalg.solve(H, g)
        else:
            # saddle-free Newton: curvature magnitudes |w| in the eigenbasis give an ascent step that leaves flat
            # saddles quickly (the line search below guarantees the increase)
            w, V = np.linalg.eigh(H)
            step = V @ ((V.T @ g) / np.maximum(np.abs(w), 1e-8))
        if np.max(np.abs(step)) < 1e-11:
            status = "small_step"
            break
        mx = np.max(np.abs(step))
        t = 1.0 if mx < maxstep else maxstep / mx
        acc = False
        slope = g @ step
        for _ in range(80):
            trial = th + t * step
            if P.smax(trial) < P.cap:
                ft = P.f(trial)
                if np.isfinite(ft) and ft >= f + 1e-4 * t * slope - 4e-16 * abs(f):
                    acc = True
                    break
            t *= 0.5
        if not acc:
            status = "stalled"
            break
        th = trial
        f, g, H = P.full(th)
    ev = np.linalg.eigvalsh(H)
    if ev[-1] < 0:
        stp = np.linalg.solve(H, g); ndist = float(np.linalg.norm(stp)); dec2 = float(-(g @ stp))
    else:
        ndist, dec2 = np.inf, np.inf
    near_bdry = (P.cap - P.smax(th)) < 1e-7
    is_max = bool(ev[-1] < 0 and (ndist < 1e-6 or dec2 / 2 < 1e-13 * max(1.0, abs(f))))
    return dict(theta=th, f=f, grad=g, hess_ev=ev, status=status, newton_dist=ndist, decrement2=dec2, kind="interior",
                near_boundary=bool(near_bdry and P.mu < 1), is_max=is_max)


def refine_boundary3(P, u0, scale):
    def phi(u):
        s = P.s_mu(u[0], u[1])
        v = P.f(theta_su3(s, u[0], u[1]))
        return -v if np.isfinite(v) else 1e300
    r = minimize(phi, np.asarray(u0, float), method="Nelder-Mead",
                 options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000, initial_simplex=np.array([u0, u0 + [scale, 0], u0 + [0, scale]])))
    u = r.x
    s = P.s_mu(u[0], u[1])
    th = theta_su3(s, u[0], u[1])
    f, g, H = P.full(th)
    dfds = float(g.sum())
    h = 1e-4
    ring = [-phi(u + h * np.array([np.cos(a), np.sin(a)])) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    strict = all(v < f for v in ring)
    return dict(theta=th, f=f, u=u, s=s, dfds=dfds, strict=bool(strict), kind="boundary",
                is_max=bool(strict and dfds > 0))


def probe3(P, r, us_g, ds_g, width=2, sub=5):
    """Fine local search around the maximum r, as maxfind2.probe: a patch of +-width grid cells in u1 and u2 and +-width
    depth rows, subdivided sub times (with the boundary row if there is a bound); every discrete local maximum of the
    patch that is not on its edge is refined with steps no longer than the patch spacing."""
    th = np.asarray(r["theta"], float)
    u1c, u2c = float(th @ E1), float(th @ E2)
    du = float(us_g[1] - us_g[0])
    dc = P.s_mu(u1c, u2c) - float(th @ ONE) / 3.0
    off = du * np.arange(-width * sub, width * sub + 1) / sub
    u1p = u1c + off
    u2p = u2c + off
    u1p = u1p[(u1p >= us_g[0] - 1e-12) & (u1p <= us_g[-1] + 1e-12)]
    u2p = u2p[(u2p >= us_g[0] - 1e-12) & (u2p <= us_g[-1] + 1e-12)]
    dpos = ds_g[ds_g > 0]
    lr = np.log(dpos[1] / dpos[0])
    if dc < dpos[0] * np.exp(width * lr):
        dp = dpos[0] * np.exp(lr * np.arange(0, 2 * width * sub + 1) / sub)
    else:
        dp = dc * np.exp(lr * np.arange(-width * sub, width * sub + 1) / sub)
        dp = dp[(dp >= dpos[0]) & (dp <= dpos[-1])]
    if P.mu < 1:
        dp = np.concatenate(([0.0], dp))
    if len(u1p) < 3 or len(u2p) < 3 or len(dp) < 3:
        return []
    SB = bgrid3(P.B, u1p, u2p, P.cap)
    S = SB[:, :, None] - dp[None, None, :]
    U1 = np.broadcast_to(u1p[:, None, None], S.shape)
    U2 = np.broadcast_to(u2p[None, :, None], S.shape)
    TH = (S[..., None] * ONE + U1[..., None] * E1 + U2[..., None] * E2).reshape(-1, 3)
    Fv = L.grid_lnp(P.B, TH, P.n, P.eta, P.delta, cap=P.capeval).reshape(S.shape)
    Fw = np.where(np.isfinite(Fv), Fv, -np.inf)
    n1, n2, nd_ = Fw.shape
    h = du / sub
    out = []
    for (i, j, k, e) in _cands3(Fw, P.mu < 1):
        if e or i in (0, n1 - 1) or j in (0, n2 - 1) or k == nd_ - 1 or (P.mu >= 1 and k == 0):
            continue
        if P.mu < 1 and k == 0:
            q = refine_boundary3(P, np.array([u1p[i], u2p[j]]), h)
            if not q["is_max"] and q["dfds"] <= 0:
                q = refine_interior3(P, theta_su3(q["s"] - min(1e-3, h), q["u"][0], q["u"][1]), maxstep=h)
        else:
            q = refine_interior3(P, theta_su3(S[i, j, k], u1p[i], u2p[j]), maxstep=h)
            if q["near_boundary"]:
                q = refine_boundary3(P, np.array([q["theta"] @ E1, q["theta"] @ E2]), h)
        if q["is_max"]:
            out.append(q)
    return out


def find_maxima3(P, U=10.0, du=0.25, nd=28, dmin=1e-6, dmax=20.0):
    us = np.arange(-U, U + 1e-12, du)
    SB = bgrid3(P.B, us, us, P.cap)
    ds = np.geomspace(dmin, dmax, nd)
    if P.mu < 1:
        ds = np.concatenate(([0.0], ds))
    S = SB[:, :, None] - ds[None, None, :]
    U1 = np.broadcast_to(us[:, None, None], S.shape)
    U2 = np.broadcast_to(us[None, :, None], S.shape)
    TH = (S[..., None] * ONE + U1[..., None] * E1 + U2[..., None] * E2).reshape(-1, 3)
    Fv = L.grid_lnp(P.B, TH, P.n, P.eta, P.delta, cap=P.capeval).reshape(S.shape)
    Fw = np.where(np.isfinite(Fv), Fv, -np.inf)
    cands = _cands3(Fw, P.mu < 1)
    results = []
    for (i, j, k, edge) in cands:
        if P.mu < 1 and k == 0:
            r = refine_boundary3(P, np.array([us[i], us[j]]), du)
            if not r["is_max"] and r["dfds"] <= 0:
                r = refine_interior3(P, theta_su3(r["s"] - 1e-3, r["u"][0], r["u"][1]))
        else:
            r = refine_interior3(P, theta_su3(S[i, j, k], us[i], us[j]))
            if r["near_boundary"]:
                th = r["theta"]
                u0 = np.array([th @ E1, th @ E2])
                r = refine_boundary3(P, u0, du)
        r["grid"] = (int(i), int(j), int(k))
        r["grid_edge"] = bool(edge)
        results.append(r)
        if (not r["is_max"]) and r["kind"] == "interior" and r["hess_ev"][-1] > 0:
            f0, g0, H0 = P.full(r["theta"])
            w, V = np.linalg.eigh(H0)
            for col in range(3):
                if w[col] <= 0:
                    continue
                for sign in (1.0, -1.0):
                    for h in (1e-2, 5e-2, 2e-1):
                        th0 = r["theta"] + sign * h * V[:, col]
                        if P.smax(th0) >= P.cap or not np.isfinite(P.f(th0)):
                            continue
                        q = refine_interior3(P, th0)
                        if q["near_boundary"]:
                            q = refine_boundary3(P, np.array([q["theta"] @ E1, q["theta"] @ E2]), du)
                        if q["is_max"]:
                            q["grid"] = r["grid"]; q["grid_edge"] = r["grid_edge"]; q["escaped"] = True
                            results.append(q)
                            break
    # fine local search around every maximum found, repeated for maxima that the local search adds
    def distinct(rs):
        kept = []
        for q in sorted(rs, key=lambda q: -q["f"]):
            if all(np.linalg.norm(q["theta"] - x["theta"]) > 1e-4 for x in kept):
                kept.append(q)
        return kept
    queue = distinct([r for r in results if r["is_max"]])
    probed = []
    for _ in range(3):
        added = []
        for r in queue:
            if any(np.linalg.norm(r["theta"] - x) <= 1e-4 for x in probed):
                continue
            probed.append(np.asarray(r["theta"], float))
            for q in probe3(P, r, us, ds):
                if all(np.linalg.norm(q["theta"] - x["theta"]) > 1e-4 for x in results if x["is_max"]):
                    q["grid"] = r["grid"]
                    q["grid_edge"] = r["grid_edge"]
                    q["probe"] = True
                    results.append(q)
                    added.append(q)
        if not added:
            break
        queue = distinct(added)
    maxima = []
    for r in sorted([r for r in results if r["is_max"]], key=lambda r: -r["f"]):
        if all(np.linalg.norm(r["theta"] - q["theta"]) > 1e-4 for q in maxima):
            maxima.append(r)
    return dict(maxima=maxima, candidates=results, grid_shape=Fw.shape)
