"""All local maxima of ln p_S (lossy / dark-count detection, m = 2) on the squeezing-bounded set
Omega_mu = {theta : smax(Lambda B Lambda) <= mu}  (mu = 1: the open admissible set Omega).

Coordinates theta = (s + u/2, s - u/2).  smax is nondecreasing in s, so for every u the boundary is s = s_mu(u).
Grid: u in [-U, U], depth d = s_mu(u) - s in {0} U geomspace(dmin, dmax) (d = 0 only for mu < 1).
Discrete local maxima (8-neighborhood) are refined:
  interior -> damped Newton / gradient ascent with the exact derivatives of lossy_nb.full (staying in Omega_mu);
  boundary -> 1-D maximization of phi(u) = f(theta(s_mu(u), u)), accepted if df/ds >= 0 (KKT multiplier >= 0).
A refined point is a local maximum if (interior) the exact Hessian is negative definite, or (boundary) phi has a
strict local maximum along the boundary and df/ds > 0.  Mountain-pass heights between maxima are estimated on the grid
by a union-find watershed.
"""
import numpy as np
import numba as nb
from scipy.optimize import minimize_scalar
from . import lossy_nb as L


@nb.njit(cache=True)
def _smax_su(B, s, u):
    th = np.empty(2)
    th[0] = s + 0.5 * u
    th[1] = s - 0.5 * u
    return L.smax2_of(B, th)


@nb.njit(parallel=True, cache=True)
def boundary_s(B, U, cap):
    out = np.empty(U.shape[0])
    for i in nb.prange(U.shape[0]):
        lo, hi = -80.0, 40.0
        for it in range(200):
            mid = 0.5 * (lo + hi)
            if _smax_su(B, mid, U[i]) <= cap:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-14:
                break
        out[i] = lo
    return out


@nb.njit(cache=True)
def boundary_s_scalar(B, u, cap):
    lo, hi = -80.0, 40.0
    for it in range(200):
        mid = 0.5 * (lo + hi)
        if _smax_su(B, mid, u) <= cap:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return lo


@nb.njit(cache=True)
def _grid_candidates(F, bounded):
    nu, nd = F.shape
    out = np.zeros((nu * nd, 3), dtype=np.int64)
    c = 0
    for i in range(nu):
        for k in range(nd):
            v = F[i, k]
            if not np.isfinite(v):
                continue
            ok = True
            edge = 0
            for di in range(-1, 2):
                for dk in range(-1, 2):
                    if di == 0 and dk == 0:
                        continue
                    ii = i + di
                    kk = k + dk
                    if ii >= 0 and ii < nu and kk >= 0 and kk < nd:
                        if F[ii, kk] > v:
                            ok = False
                    else:
                        if not (bounded and kk < 0):
                            edge = 1
            if ok:
                out[c, 0] = i
                out[c, 1] = k
                out[c, 2] = edge
                c += 1
    return out[:c]


@nb.njit(cache=True)
def _find_root(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@nb.njit(cache=True)
def _watershed_nb(F):
    """returns array of (top_a, top_b, pass_value) for every merge of two components."""
    nu, nd = F.shape
    flatF = F.ravel()
    order = np.argsort(-flatF)
    parent = -np.ones(nu * nd, dtype=np.int64)
    top = -np.ones(nu * nd, dtype=np.int64)
    res = np.zeros((nu * nd, 3))
    nres = 0
    for idx in range(order.shape[0]):
        flat = order[idx]
        if not np.isfinite(flatF[flat]):
            break
        i = flat // nd
        k = flat % nd
        parent[flat] = flat
        top[flat] = flat
        roots = np.empty(8, dtype=np.int64)
        nr = 0
        for di in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dk == 0:
                    continue
                ii = i + di
                kk = k + dk
                if ii >= 0 and ii < nu and kk >= 0 and kk < nd:
                    q = ii * nd + kk
                    if parent[q] >= 0:
                        r = _find_root(parent, q)
                        dup = False
                        for t in range(nr):
                            if roots[t] == r:
                                dup = True
                        if not dup:
                            roots[nr] = r
                            nr += 1
        if nr == 0:
            continue
        # main = root with highest top
        best = 0
        for t in range(1, nr):
            if flatF[top[roots[t]]] > flatF[top[roots[best]]]:
                best = t
        main = roots[best]
        parent[flat] = main
        for t in range(nr):
            if t == best:
                continue
            r = roots[t]
            res[nres, 0] = top[main]
            res[nres, 1] = top[r]
            res[nres, 2] = flatF[flat]
            nres += 1
            parent[r] = main
    return res[:nres]


def theta_su(s, u):
    return np.array([s + 0.5 * u, s - 0.5 * u])


class Problem:
    def __init__(self, B, n, eta=1.0, delta=0.0, mu=1.0):
        self.B = np.ascontiguousarray(B, dtype=np.complex128)
        self.n = tuple(int(v) for v in n)
        self.eta = eta
        self.delta = delta
        self.mu = float(mu)
        self.capeval = self.mu * (1 + 1e-10) if self.mu < 1 else 1.0

    def f(self, th):
        return L.lnp(self.B, th, self.n, self.eta, self.delta, cap=self.capeval)

    def full(self, th):
        return L.full(self.B, th, self.n, self.eta, self.delta)

    def smax(self, th):
        return L.smax(self.B, th)

    def s_mu(self, u):
        return boundary_s(self.B, np.atleast_1d(np.asarray(u, float)), self.mu if self.mu < 1 else 1.0)

    def s_mu1(self, u):
        return boundary_s_scalar(self.B, float(u), self.mu if self.mu < 1 else 1.0)


def refine_interior(P, th0, maxit=200, maxstep=2.0):
    """Modified Newton ascent inside Omega_mu with the exact derivatives.  Classification does not depend on how the
    iteration stopped: a point is a local maximum if the exact Hessian is negative definite and the Newton step to
    the stationary point is shorter than 1e-6 (rounding of the gradient near the boundary of Omega limits the attainable
    gradient norm, so a gradient-norm test alone would misclassify genuine maxima)."""
    th = np.array(th0, float)
    cap = P.mu if P.mu < 1 else 1.0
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
            if P.smax(trial) < cap:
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
        step = np.linalg.solve(H, g)
        ndist = float(np.linalg.norm(step))
        dec2 = float(-(g @ step))            # squared Newton decrement: predicted remaining gain is dec2/2
    else:
        ndist, dec2 = np.inf, np.inf
    near_bdry = (cap - P.smax(th)) < 1e-7
    # local maximum: negative definite Hessian and a stationary point within rounding accuracy, measured either by the
    # Newton step or, for ill-conditioned (flat) directions, by the predicted remaining gain
    is_max = bool(ev[-1] < 0 and (ndist < 1e-6 or dec2 / 2 < 1e-13 * max(1.0, abs(f))))
    return dict(theta=th, f=f, grad=g, hess_ev=ev, status=status, newton_dist=ndist, decrement2=dec2,
                near_boundary=bool(near_bdry and P.mu < 1), is_max=is_max)


def refine_boundary(P, u_lo, u_hi):
    def phi(u):
        s = P.s_mu1(u)
        v = P.f(theta_su(s, u))
        return -v if np.isfinite(v) else 1e300
    r = minimize_scalar(phi, bounds=(u_lo, u_hi), method="bounded", options=dict(xatol=1e-11))
    u = r.x
    s = P.s_mu1(u)
    th = theta_su(s, u)
    f, g, H = P.full(th)
    dfds = g[0] + g[1]
    h = 1e-4
    fm, fp = -phi(u - h), -phi(u + h)
    strict = (fm < f) and (fp < f)
    interior_edge = (abs(u - u_lo) < 1e-7) or (abs(u - u_hi) < 1e-7)
    return dict(theta=th, f=f, u=u, s=s, dfds=dfds, strict=bool(strict), edge=bool(interior_edge),
                is_max=bool(strict and dfds > 0 and not interior_edge), phi_curv=(fm + fp - 2 * f) / h ** 2)


def escape(P, r, U):
    out = []
    if r["kind"] == "interior" and r.get("status") != "stalled" or r["kind"] == "interior":
        ev = r.get("hess_ev")
        if ev is None or ev[-1] <= 0:
            return out
        f, g, H = P.full(r["theta"])
        w, V = np.linalg.eigh(H)
        v = V[:, -1]
        for sign in (1.0, -1.0):
            for h in (1e-3, 1e-2, 5e-2, 2e-1):
                th0 = r["theta"] + sign * h * v
                if P.smax(th0) >= (P.mu if P.mu < 1 else 1.0):
                    continue
                if not np.isfinite(P.f(th0)) or P.f(th0) < r["f"] - 1e-12 * abs(r["f"]):
                    continue
                q = refine_interior(P, th0)
                q["kind"] = "interior"
                if q["near_boundary"]:
                    ub = float(q["theta"][0] - q["theta"][1])
                    q = refine_boundary(P, ub - 0.2, ub + 0.2)
                    q["kind"] = "boundary"
                if q["is_max"]:
                    out.append(q)
                    break
    elif r["kind"] == "boundary" and r.get("u") is not None:
        u0 = float(r["u"])
        def phi(u):
            v = P.f(theta_su(P.s_mu1(u), u))
            return v if np.isfinite(v) else -np.inf
        f0 = phi(u0)
        for sign in (1.0, -1.0):
            # walk along the boundary while phi increases, then refine in the last bracket
            step = 1e-3
            u_prev, f_prev = u0, f0
            u = u0 + sign * step
            fu = phi(u)
            if not fu > f0:
                continue
            while abs(u - u0) < 2 * U:
                step *= 1.6
                un = u + sign * step
                fn = phi(un)
                if not fn > fu:
                    lo, hi = sorted((u_prev, un))
                    q = refine_boundary(P, lo, hi)
                    q["kind"] = "boundary"
                    if q["is_max"]:
                        out.append(q)
                    break
                u_prev, u, fu = u, un, fn
    return out


def probe(P, r, us_g, ds_g, width=4, sub=10, subd=4):
    """Fine local search around the maximum r.  ln p_S is evaluated on a patch of +-width grid cells in u, subdivided
    sub times, and +-width grid rows in depth, subdivided subd times (from the smallest grid depth, with the boundary row
    if there is a bound, for points on or very close to the boundary), and every discrete local maximum of the patch that
    is not on its edge
    is refined with steps no longer than the patch spacing.  This finds pairs of maxima that are closer than the grid
    spacing, or separated by a saddle so shallow that the refinement from a single grid point reaches only one of them."""
    th = np.asarray(r["theta"], float)
    uc = float(th[0] - th[1])
    du = float(us_g[1] - us_g[0])
    dc = P.s_mu1(uc) - 0.5 * (th[0] + th[1])
    up = uc + du * np.arange(-width * sub, width * sub + 1) / sub
    up = up[(up >= us_g[0] - 1e-12) & (up <= us_g[-1] + 1e-12)]
    dpos = ds_g[ds_g > 0]
    lr = np.log(dpos[1] / dpos[0])
    if dc < dpos[0] * np.exp(width * lr):
        dp = dpos[0] * np.exp(lr * np.arange(0, 2 * width * subd + 1) / subd)
    else:
        dp = dc * np.exp(lr * np.arange(-width * subd, width * subd + 1) / subd)
        dp = dp[(dp >= dpos[0]) & (dp <= dpos[-1])]
    if P.mu < 1:
        dp = np.concatenate(([0.0], dp))
    if len(up) < 3 or len(dp) < 3:
        return []
    S = P.s_mu(up)[:, None] - dp[None, :]
    UU = np.broadcast_to(up[:, None], S.shape)
    TH = np.stack([S + 0.5 * UU, S - 0.5 * UU], axis=-1).reshape(-1, 2)
    Fv = L.grid_lnp(P.B, TH, P.n, P.eta, P.delta, cap=P.capeval).reshape(S.shape)
    Fw = np.where(np.isfinite(Fv), Fv, -np.inf)
    nu_, nd_ = Fw.shape
    h = du / sub
    out = []
    for (i, k, e) in _grid_candidates(Fw, P.mu < 1):
        if e or i == 0 or i == nu_ - 1 or k == nd_ - 1 or (P.mu >= 1 and k == 0):
            continue
        if P.mu < 1 and k == 0:
            q = refine_boundary(P, up[i - 1], up[i + 1])
            q["kind"] = "boundary"
            if not q["is_max"] and q["dfds"] <= 0:
                q = refine_interior(P, theta_su(q["s"] - min(1e-3, h), q["u"]), maxstep=h)
                q["kind"] = "interior"
        else:
            q = refine_interior(P, theta_su(S[i, k], up[i]), maxstep=h)
            q["kind"] = "interior"
            if q["near_boundary"]:
                ub = float(q["theta"][0] - q["theta"][1])
                q = refine_boundary(P, ub - 2 * h, ub + 2 * h)
                q["kind"] = "boundary"
        if q["is_max"]:
            out.append(q)
    return out


def _watershed(F, valid):
    """Union-find over the grid in descending order; returns {(max_i, max_j): pass height} for grid-local maxima."""
    nu, nd = F.shape
    order = np.argsort(-F, axis=None)
    parent = -np.ones(nu * nd, dtype=np.int64)
    top = {}
    passes = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for flat in order:
        if not valid.flat[flat]:
            break
        i, k = divmod(int(flat), nd)
        parent[flat] = flat
        top[flat] = flat
        roots = set()
        for di in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dk == 0:
                    continue
                ii, kk = i + di, k + dk
                if 0 <= ii < nu and 0 <= kk < nd:
                    q = ii * nd + kk
                    if parent[q] >= 0:
                        roots.add(find(q))
        roots = list(roots)
        if not roots:
            continue
        # merge: the component with the highest top absorbs the others
        roots.sort(key=lambda r: -F.flat[top[r]])
        main = roots[0]
        parent[flat] = main
        for r in roots[1:]:
            a, b = top[main], top[r]
            passes[(min(a, b), max(a, b))] = F.flat[flat]
            parent[r] = main
    return passes


def find_maxima(P, U=16.0, du=0.1, nd=48, dmin=1e-6, dmax=24.0, with_passes=False):
    us = np.arange(-U, U + 1e-12, du)
    sb = P.s_mu(us)
    ds = np.geomspace(dmin, dmax, nd)
    if P.mu < 1:
        ds = np.concatenate(([0.0], ds))
    S = sb[:, None] - ds[None, :]
    UU = np.broadcast_to(us[:, None], S.shape)
    TH = np.stack([S + 0.5 * UU, S - 0.5 * UU], axis=-1).reshape(-1, 2)
    Fv = L.grid_lnp(P.B, TH, P.n, P.eta, P.delta, cap=P.capeval).reshape(S.shape)
    valid = np.isfinite(Fv)
    Fw = np.where(valid, Fv, -np.inf)
    nu_, nd_ = Fw.shape
    cands = [(int(i), int(k), Fw[i, k], bool(e)) for (i, k, e) in _grid_candidates(Fw, P.mu < 1)]
    results = []
    for (i, k, v, edge) in cands:
        if P.mu < 1 and k == 0:
            r = refine_boundary(P, us[max(i - 1, 0)], us[min(i + 1, nu_ - 1)])
            r["kind"] = "boundary"
            if not r["is_max"] and r["dfds"] <= 0:
                # the maximum is inside: step inwards and refine
                th0 = theta_su(r["s"] - 1e-3, r["u"])
                r = refine_interior(P, th0)
                r["kind"] = "interior"
        else:
            th0 = theta_su(S[i, k], us[i])
            r = refine_interior(P, th0)
            r["kind"] = "interior"
            if r["near_boundary"]:
                ub = np.clip((r["theta"][0] - r["theta"][1]), -U, U)
                rb = refine_boundary(P, ub - 2 * du, ub + 2 * du)
                rb["kind"] = "boundary"
                r = rb
        r["grid"] = (int(i), int(k))
        r["grid_edge"] = bool(edge)
        results.append(r)
        # saddle escape: a refinement that ends at a stationary point which is not a maximum is restarted along the
        # ascent directions, so that flat pairs of maxima next to a saddle are not missed
        if not r["is_max"]:
            for extra in escape(P, r, U):
                extra["grid"] = (int(i), int(k))
                extra["grid_edge"] = bool(edge)
                extra["escaped"] = True
                results.append(extra)
    # points outside the grid range (reached only by walking along a plateau) are suprema at infinity, where a
    # heralding mode is damped to the vacuum and its count is supplied by dark counts; they are not maxima
    for r in results:
        if r["is_max"]:
            th = np.asarray(r["theta"], float)
            u_r = th[0] - th[1]
            depth = P.s_mu1(u_r) - 0.5 * (th[0] + th[1])
            if abs(u_r) > U + du or depth > dmax:
                r["is_max"] = False
                r["at_infinity"] = True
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
            for q in probe(P, r, us, ds):
                if all(np.linalg.norm(q["theta"] - x["theta"]) > 1e-4 for x in results if x["is_max"]):
                    q["grid"] = r["grid"]
                    q["grid_edge"] = r["grid_edge"]
                    q["probe"] = True
                    results.append(q)
                    added.append(q)
        if not added:
            break
        queue = distinct(added)
    # deduplicate maxima
    maxima = []
    for r in sorted([r for r in results if r["is_max"]], key=lambda r: -r["f"]):
        if all(np.linalg.norm(r["theta"] - q["theta"]) > 1e-4 for q in maxima):
            maxima.append(r)
    passes = {}
    if len(maxima) > 1 or with_passes:
        for a, b, v in _watershed_nb(Fw):
            passes[(int(min(a, b)), int(max(a, b)))] = float(v)
    return dict(maxima=maxima, candidates=results, grid_shape=Fw.shape, passes=passes, us=us, ds=ds, F=Fw)


def summarize(P, res):
    out = []
    for q in res["maxima"]:
        th = q["theta"]
        s = P.smax(th)
        out.append(dict(theta=[float(th[0]), float(th[1])], lnp=float(q["f"]), kind=q["kind"], smax=float(s),
                        dB=float(10 * np.log10((1 + s) / (1 - s)))))
    return out
