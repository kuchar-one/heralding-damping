"""Ideal detection with a squeezing bound for the configurations of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026): the 24 two-mode configurations (patterns
(3,3), (4,2), (4,3), (5,2)) and the three-mode configurations of its Sec. 5 with patterns (n,n,n), n = 1..5; bound from
1 to 30 dB in 0.5 dB steps."""
import sys, os, json, time
import numpy as np
from heralding_damping.data_io import output_path, limit
from heralding_damping import maximize, maximize_capped, damped_matrix, mean_photon_numbers, log_pS, sigma_max, eq2_matrix
from heralding_damping.capped_tools import kkt_fit, mu_from_dB, dB_from_sigma
from heralding_damping.qst_configs import ROWS
cfgs = []
for ci, (n1, n2, nu, s1, s2, X1, X2, pS) in enumerate(ROWS):
    cfgs.append((f"qst2_{ci}", eq2_matrix([s1, s2], {(0, 1): nu}), np.array([n1, n2], float)))
three = {"a": ((6/7, -5/11, 2/3), (1j, 1j, 1j)), "b": ((6/7, -5/11, 2/3), (1, 1, 1)), "c": ((1, 1, 1), (2, 2, 2))}
for name, (nu, s) in three.items():
    B = eq2_matrix(list(s), {(0, 1): nu[0], (0, 2): nu[1], (1, 2): nu[2]})
    for nn in range(1, 6):
        cfgs.append((f"qst3{name}_n{nn}", B, np.full(3, float(nn))))
dBs = [x / 2 for x in range(2, 61)]
out = output_path("data/bounded_qst.jsonl")
with open(out, "w") as fh:
    for name, B, n in limit(cfgs):
        t0 = time.time()
        th_u, val_u, info_u = maximize(B, n)
        lp_u = float(log_pS(B, n, th_u)); s_u = float(sigma_max(damped_matrix(B, th_u)[0]))
        rec = dict(name=name, n=n.tolist(), unbounded=dict(theta=th_u.tolist(), lnp=lp_u, smax=s_u, dB=dB_from_sigma(s_u)), bounds=[])
        prev = None
        for dB in dBs:
            mu = mu_from_dB(dB)
            if s_u <= mu:
                rec["bounds"].append(dict(dB=dB, active=False, lnp_ratio=0.0, theta=th_u.tolist())); continue
            th, info = maximize_capped(B, n, mu, theta0=prev)
            th2, info2 = maximize_capped(B, n, mu, theta0=th, t0=info["t"], gap=1e-11, t_max=1e11)
            prev = th2 - 1e-9
            k = kkt_fit(B, th2, n, mu)
            A = damped_matrix(B, th2)[0]
            rec["bounds"].append(dict(dB=dB, active=True, lnp_ratio=float(log_pS(B, n, th2) - lp_u), theta=th2.tolist(),
                                      means=mean_photon_numbers(A)[1:].tolist(), degenerate=bool(k["degenerate"]), xi=float(k["xi"]),
                                      kkt_res=float(k["rel_residual"]), newton=info["newton_iterations"]))
        rec["time"] = time.time() - t0
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(name, round(rec["unbounded"]["dB"], 2), round(rec["time"], 1), flush=True)
print("done")
