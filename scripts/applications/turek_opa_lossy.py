"""The settings of turek_opa.py (Turek, Sun and Yao, arXiv:2605.23617, Table V) with lossy detectors in the idler and
partner modes (applications to published schemes for the journal version; not in arXiv:2611.36011v1).

With detectors of efficiency eta the damping changes the heralded state (Sec. VI E).  For each setting and efficiency
the script gives, with F the fidelity of the heralded state with the state heralded by ideal detection and theta = 0
the published source:
  published      p_S and F of the published source;
  ideal optimum  p_S and F at the damping optimum for ideal detection;
  equal F        the largest p_S over theta = (theta_idler, theta_partner) subject to F(theta) >= F(0);
  F - 0.01       the same subject to F(theta) >= F(0) - 0.01;
  equal p_S      the largest F subject to p_S(theta) >= p_S(0).
The maxima are found on a grid in theta and refined by SLSQP.  Under a minute."""
import sys
import numpy as np
from scipy.optimize import minimize
from heralding_damping import applications as ap
from heralding_damping.data_io import write_json, limit
from turek_opa import source, TABLE_V

ETAS = (0.99, 0.98, 0.95, 0.90)
T1, T2 = np.linspace(-7, 3, 401), np.linspace(-7, 6, 521)       # grid in theta_idler and theta_partner


def on_grid(L, eta):
    """p_S, F and sigma_max on the grid T1 x T2 (zero outside the admissible set)."""
    X1 = np.exp(np.outer(T1, np.arange(L.W.shape[0]))); X2 = np.exp(np.outer(T2, np.arange(L.W.shape[1])))
    g = L.response(eta)
    num, num_F = X1 @ (g * L.W) @ X2.T, X1 @ (g * L.O) @ X2.T
    lam = np.ones((len(T1), len(T2), 3)); lam[..., 1] = np.exp(T1 / 2)[:, None]; lam[..., 2] = np.exp(T2 / 2)[None, :]
    At = lam[..., :, None] * L.A * lam[..., None, :]
    ev = np.linalg.eigvalsh(np.eye(3) - At @ np.conj(np.swapaxes(At, -1, -2)))
    ok = ev.min(-1) > 1e-12
    log_norm = -0.5 * np.log(np.where(ok[..., None], ev, 1.0)).sum(-1)
    return np.where(ok, num * np.exp(-log_norm), 0.0), np.where(ok, num_F / num, 0.0)


def constrained(L, eta, grid, maximize_F, bound):
    """max p_S subject to F >= bound (maximize_F = False), or max F subject to p_S >= bound: best grid point, then SLSQP."""
    p, F = grid
    objective, constraint = (F, p) if maximize_F else (p, F)
    feasible = (p > 0) & (constraint >= bound)
    i, j = np.unravel_index(np.argmax(np.where(feasible, objective, 0)), p.shape)
    x0 = np.array([T1[i], T2[j]])
    pick = (lambda v: v[1]) if maximize_F else (lambda v: np.log(v[0]) if v[0] > 0 else -1e6)
    other = (lambda v: np.log(v[0]) - np.log(bound) if v[0] > 0 else -1.0) if maximize_F else (lambda v: v[1] - bound if np.isfinite(v[1]) else -1.0)
    res = minimize(lambda x: -pick(L.evaluate(x, eta)), x0, method="SLSQP", constraints=[dict(type="ineq", fun=lambda x: other(L.evaluate(x, eta)))],
                   options=dict(ftol=1e-12, maxiter=300))
    best, value = x0, objective[i, j]
    v = L.evaluate(res.x, eta)
    if v[0] > 0 and other(v) >= -1e-7 and (v[1] if maximize_F else v[0]) > value:
        best = res.x
    return best


if __name__ == "__main__":
    A = source()
    rows = [tuple(int(c) for c in a.split(",")) for a in sys.argv[1:]] or limit(TABLE_V)
    out = {}
    for (m, n) in rows:
        L = ap.LossyHerald(A, None, (n, m))
        theta_ideal = ap.optimum(A, (n, m))
        p_ideal = L.evaluate((0.0, 0.0), 1.0)[0]
        print(f"== (m,n) = ({m},{n}): ideal detection p_S = {p_ideal:.4e}, optimum x{L.evaluate(theta_ideal, 1.0)[0] / p_ideal:.4g} at theta = ({theta_ideal[0]:.3f}, {theta_ideal[1]:.3f})")
        out[f"{m},{n}"] = {}
        for eta in ETAS:
            grid = on_grid(L, eta)
            p0, F0 = L.evaluate((0.0, 0.0), eta)
            pI, FI = L.evaluate(theta_ideal, eta)
            rec = dict(p0=p0, F0=F0, p_ideal_optimum=pI, F_ideal_optimum=FI)
            line = f"  eta = {eta:.2f} | published: p_S = {p0:.4e}, F = {F0:.4f} | ideal optimum: gain {pI / p0:.4g}, F = {FI:.4f}"
            for name, args in (("equal F", (False, F0)), ("F - 0.01", (False, F0 - 0.01)), ("equal p_S", (True, p0))):
                th = constrained(L, eta, grid, *args)
                p, F = L.evaluate(th, eta)
                line += f" | {name}: gain {p / p0:.4g}, F = {F:.4f}, {L.squeezing_dB(th):.2f} dB"
                rec[name] = dict(gain=p / p0, F=F, squeezing_dB=L.squeezing_dB(th), theta=[float(x) for x in th])
            print(line, flush=True)
            out[f"{m},{n}"][f"{eta:.2f}"] = rec
    write_json(out, "data/applications_turek_opa_lossy.json", indent=1)
