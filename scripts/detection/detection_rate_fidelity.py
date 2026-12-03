"""Rate against fidelity under detector loss (Sec. VI E, Fig. 7, Suppl. Sec. S4), and the fidelity at the several-maxima examples (Sec. S4).

1. The best configuration with the pattern (3,3) of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026) (row 2 of
   qst_configs.ROWS), efficiencies 0.9, 0.95, 0.99, no bound:
   - along the damping direction theta = theta*_eta - t (1,1), 0 <= t <= 4, from the maximum of p_S under loss;
   - the largest p_S under loss subject to a fidelity F >= F0 (SLSQP, finite-difference gradients), for a grid of F0,
     started from the point of the damping line with the smallest fidelity above F0 and from four random points
     around it (seed 1).  For this configuration every start ends on the damping line (theta_1 = theta_2), so the
     constrained optimum is the point of the damping line with F = F0.
2. Fidelity and p_S under loss at the several-maxima examples of Sec. S4: at every local maximum, at
   the best point on the symmetry axis and at the damping that is optimal for ideal detection.
The fidelity is that of the heralded state under loss with the state heralded by ideal detection (fidelity_tools).
Output: detection_rate_fidelity.json."""
import sys, os, json, time
import numpy as np
from scipy.optimize import minimize
from heralding_damping.data_io import write_json, limit
from heralding_damping.detection_common import analyze, mu_from_dB, symmetric_axis_max
from heralding_damping import maxfind2 as MF
from heralding_damping import lossy_nb as L
from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix, sigma_max
from heralding_damping.fidelity_tools import fidelity
from heralding_damping.qst_configs import ROWS

out = dict(trade_off=[], examples=[])
rng = np.random.default_rng(1)

# 1. rate against fidelity
n1, n2, nu, s1, s2, *_ = ROWS[2]
B = eq2_matrix([s1, s2], {(0, 1): nu}); n = (n1, n2)
th_ideal = maximize(B, np.array(n, float))[0]
for eta in limit((0.9, 0.95, 0.99)):
    t0 = time.time()
    a = analyze(B, n, eta, 0.0, None)
    th_star = np.array(a["maxima"][0]["theta"])
    curve = []
    for t in np.round(np.arange(0.0, 4.01, 0.1), 3):
        F, p = fidelity(B, th_star - t, n, eta)
        curve.append(dict(t=float(t), F=F, p=p))
    F_star, p_star = curve[0]["F"], curve[0]["p"]
    F_ideal, p_at_ideal = fidelity(B, th_ideal, n, eta)
    front = []
    grid_F0 = sorted(set([float(F) for F in np.linspace(F_star, 0.995, 16)[1:] if F < 0.995] + [F for F in (0.8, 0.9, 0.95, 0.98, 0.99) if F > F_star + 1e-3]))
    for F0 in limit(grid_F0):
        # start from the point of the damping curve with the smallest fidelity above F0
        start = next((c for c in curve if c["F"] >= F0), curve[-1])
        x_line = th_star - start["t"]
        cons = [dict(type="ineq", fun=lambda x, F0=F0: fidelity(B, x, n, eta)[0] - F0),
                dict(type="ineq", fun=lambda x: 1.0 - 1e-9 - sigma_max(damped_matrix(B, x)[0]))]
        runs = []
        for k in range(5):
            x0 = x_line if k == 0 else x_line + rng.normal(size=2) * 0.4
            if sigma_max(damped_matrix(B, x0)[0]) >= 1:
                x0 = x0 - 1.0
            r = minimize(lambda x: -L.lnp(B, x, n, eta, 0.0), x0, method="SLSQP", constraints=cons,
                         options=dict(maxiter=300, ftol=1e-10, eps=1e-6))
            F, p = fidelity(B, r.x, n, eta)
            runs.append(dict(theta=r.x.tolist(), F=F, p=p, success=bool(r.success) and F >= F0 - 1e-7))
        ok = [x for x in runs if x["success"]]
        best = max(ok, key=lambda x: x["p"]) if ok else runs[0]
        spread = max(abs(x["p"] / best["p"] - 1) for x in ok) if ok else None
        off_axis = max(abs(x["theta"][0] - x["theta"][1]) for x in ok) if ok else None
        front.append(dict(F0=float(F0), theta=best["theta"], F=best["F"], p=best["p"], p_curve=start["p"], F_curve=start["F"],
                          success=bool(ok), starts=len(runs), successful_starts=len(ok), p_spread=spread, max_off_axis=off_axis))
        print(f"eta={eta} F0={F0:.4f}: constrained p={best['p']:.3e} (F={best['F']:.4f}, theta={np.round(best['theta'], 3)}), "
              f"{len(ok)}/{len(runs)} starts, relative spread of p {spread:.1e}, largest |theta_1-theta_2| {off_axis:.1e}; "
              f"damping curve p={start['p']:.3e} (F={start['F']:.4f})", flush=True)
    out["trade_off"].append(dict(config=2, n=list(n), eta=eta, theta_star=th_star.tolist(), F_star=F_star, p_star=p_star,
                                 theta_ideal=th_ideal.tolist(), F_at_ideal=F_ideal, p_at_ideal=p_at_ideal, curve=curve, front=front,
                                 time=time.time() - t0))
    print(f"eta={eta}: F at the p_S maximum {F_star:.4f} (p {p_star:.3e}); at the ideal-detection optimum {F_ideal:.4f} (p {p_at_ideal:.3e})", flush=True)

# 2. fidelity at the several-maxima examples
def symmetric_point(B, n, eta, dB):
    P = MF.Problem(B, n, eta, 0.0, mu_from_dB(dB))
    val, depth = symmetric_axis_max(P)
    s0 = P.s_mu1(0.0)
    return np.array([s0 - depth, s0 - depth]), val

examples = [(-0.8, 3.0, (4, 4), 0.3, None), (-0.8, 3.0, (4, 4), 0.3, 10),
            (-0.8, 16.0, (24, 24), 0.85, 10), (-0.8, 16.0, (24, 24), 0.9, 14)]
for s, nu, nn, eta, dB in limit(examples):
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    a = analyze(B, nn, eta, 0.0, dB, symmetric=True)
    # number the maxima in the order of theta_1 - theta_2: analyze() lists them by height, and the equally high maxima
    # of these symmetric sources would otherwise be numbered in an order that depends on round-off
    a["maxima"].sort(key=lambda q: q["theta"][0] - q["theta"][1])
    th_sym, val_sym = symmetric_point(B, nn, eta, dB)
    th_id = maximize(B, np.array(nn, float))[0] if dB is None else maximize_capped(B, np.array(nn, float), mu_from_dB(dB))[0]
    rows = []
    for label, th in [(f"maximum {i + 1}", np.array(m["theta"])) for i, m in enumerate(a["maxima"])] + [("symmetric point", th_sym), ("ideal-detection optimum", th_id)]:
        F, p = fidelity(B, th, nn, eta, K=max(60, 3 * max(nn)))
        rows.append(dict(label=label, theta=th.tolist(), F=F, p=p, lnp=float(L.lnp(B, th, nn, eta, 0.0, cap=1.0))))
        print(f"s={s} nu={nu} n={nn} eta={eta} dB={dB} {label}: theta={np.round(th, 4)} F={F:.4f} p={p:.4e}", flush=True)
    out["examples"].append(dict(s=s, nu=nu, n=list(nn), eta=eta, dB=dB, n_max=a["n_max"], rows=rows))
write_json(out, "data/detection_rate_fidelity.json", indent=1)
print("done")
