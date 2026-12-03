"""Common analysis of one map point (generator, pattern, efficiency, dark counts, squeezing bound) for m = 2."""
import sys, os, json, time
import numpy as np

from . import maxfind2 as MF
from . import lossy_nb as L
from scipy.optimize import minimize_scalar


def mu_from_dB(dB):
    if dB is None:
        return 1.0
    g = 10 ** (dB / 10)
    return (g - 1) / (g + 1)


def dB_from_sigma(s):
    return float(10 * np.log10((1 + s) / (1 - s)))


def singular_values(B, th):
    lam = np.concatenate(([1.0], np.exp(np.asarray(th) / 2)))
    A = lam[:, None] * B * lam[None, :]
    return np.linalg.svd(A, compute_uv=False)


def pass_between(res, i_best, i_second):
    """grid mountain-pass height between two refined maxima (watershed replay)."""
    if not res["passes"]:
        return None
    nd = res["grid_shape"][1]
    ga = res["maxima"][i_best]["grid"]
    gb = res["maxima"][i_second]["grid"]
    a0, b0 = ga[0] * nd + ga[1], gb[0] * nd + gb[1]
    merges = sorted(((a, b, v) for (a, b), v in res["passes"].items()), key=lambda t: -t[2])
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    # the watershed tops are grid-local maxima; refined maxima came from candidates that may not be tops exactly,
    # so attach each refined maximum to the top with the highest value among merges involving nearby points
    for (a, b, v) in merges:
        if find(a0) == find(b0):
            break
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            if find(a0) == find(b0):
                return float(v)
    return None


def symmetric_axis_max(P):
    """max of f on the symmetry axis u = 0 inside Omega_mu (pass between mirror maxima of symmetric generators)."""
    s0 = P.s_mu1(0.0)
    ds = np.concatenate(([0.0] if P.mu < 1 else [], np.geomspace(1e-9, 30, 400)))
    vals = np.array([P.f(np.array([s0 - d, s0 - d])) for d in ds])
    i = int(np.nanargmax(vals))
    if i == 0 and P.mu < 1:
        return float(vals[0]), 0.0
    lo = ds[max(i - 1, 0)]
    hi = ds[min(i + 1, len(ds) - 1)]
    r = minimize_scalar(lambda d: -P.f(np.array([s0 - d, s0 - d])), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-13))
    return float(max(-r.fun, vals[i])), float(r.x)


def axis_saddle(P, depth):
    """For a permutation-symmetric problem: is the best point on the symmetry axis a saddle in the transverse direction?
    Interior axis point: exact Hessian eigenvalue in direction (1,-1)/sqrt 2 (> 0 means saddle).  Boundary axis point:
    second difference of phi(u) = f(theta(s_mu(u), u)) at u = 0 (> 0 means a local minimum along the boundary)."""
    s0 = P.s_mu1(0.0)
    if depth > 0 or P.mu >= 1:
        th = np.array([s0 - depth, s0 - depth])
        f, g, H = P.full(th)
        v = np.array([1.0, -1.0]) / np.sqrt(2)
        return dict(kind="interior", curvature=float(v @ H @ v), saddle=bool(v @ H @ v > 0))
    phi = lambda u: P.f(MF.theta_su(P.s_mu1(u), u))
    f0 = phi(0.0)
    vals = []
    for h in (4e-3, 2e-3, 1e-3):
        vals.append((phi(h) + phi(-h) - 2 * f0) / h ** 2)
    curv = vals[-1]
    return dict(kind="boundary", curvature=float(curv), curvature_h=[float(v) for v in vals], saddle=bool(curv > 0))


def analyze(B, n, eta, delta, dB, symmetric=False, grid=None):
    mu = mu_from_dB(dB)
    P = MF.Problem(B, n, eta, delta, mu)
    kw = grid or {}
    res = MF.find_maxima(P, **kw)
    maxima = []
    for q in res["maxima"]:
        th = q["theta"]
        sv = singular_values(np.asarray(B), th)
        corner = bool(mu < 1 and sv[1] > mu * (1 - 1e-6))
        maxima.append(dict(theta=[round(float(th[0]), 10), round(float(th[1]), 10)], lnp=float(q["f"]), kind=q["kind"],
                           smax=float(sv[0]), s2=float(sv[1]), dB=dB_from_sigma(min(sv[0], 1 - 1e-16)), corner=corner,
                           dfds=float(q.get("dfds", np.nan)) if q["kind"] == "boundary" else None))
    rec = dict(n=list(map(int, n)), eta=float(eta), delta=float(delta), dB=dB, mu=mu, n_max=len(maxima), maxima=maxima,
               n_candidates=len(res["candidates"]), grid_edge=any(c["grid_edge"] for c in res["candidates"]))
    if len(maxima) >= 2:
        rec["gap_best_second"] = maxima[0]["lnp"] - maxima[1]["lnp"]
        rec["grid_pass"] = pass_between(res, 0, 1)
    if symmetric:
        val, depth = symmetric_axis_max(P)
        rec["axis_max"] = val
        rec["axis_depth"] = depth
        rec["axis_saddle"] = axis_saddle(P, depth)
    return rec


def run_jsonl(path, items, fn):
    from .data_io import limit
    items = limit(items)
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    with open(path, "a") as fh:
        for key, args in items:
            if key in done:
                continue
            t0 = time.time()
            rec = fn(*args)
            rec["key"] = key
            rec["time"] = round(time.time() - t0, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
