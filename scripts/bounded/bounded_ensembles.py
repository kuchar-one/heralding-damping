"""Ideal detection with a squeezing bound, decibel by decibel (1..30 dB): random ensembles of Table S1 (complex and real B,
m = 2, 3, 5, 8, 12) with warm starts across the bound, per-instance output."""
import sys, os, json, time
import numpy as np
from heralding_damping.data_io import output_path, limit_count

from heralding_damping import maximize, maximize_capped, damped_matrix, mean_photon_numbers, log_pS, sigma_max
from heralding_damping.capped_tools import kkt_fit, random_instance, mu_from_dB, dB_from_sigma

kind = sys.argv[1]; m = int(sys.argv[2]); N = limit_count(int(sys.argv[3]))
dBs = list(range(1, 31))
rng = np.random.default_rng(20260916 + 1000 * m + (0 if kind == "complex" else 7))
out = output_path(f"data/bounded_{kind}_m{m}.jsonl")
done = set()
if os.path.exists(out):
    for line in open(out):
        done.add(json.loads(line)["inst"])
with open(out, "a") as fh:
    for inst in range(N):
        B, n = random_instance(rng, m, kind)
        if inst in done:
            continue
        t0 = time.time()
        th_u, val_u, info_u = maximize(B, n)
        lp_u = float(log_pS(B, n, th_u))
        s_u = float(sigma_max(damped_matrix(B, th_u)[0]))
        rec = dict(inst=inst, kind=kind, m=m, n=n.tolist(), unbounded=dict(lnp=lp_u, smax=s_u, dB=dB_from_sigma(s_u), newton=info_u["iterations_total"]),
                   bounds=[])
        theta_prev = None
        for dB in dBs:
            mu = mu_from_dB(dB)
            r = dict(dB=dB)
            if s_u <= mu:
                r.update(active=False, lnp_ratio=0.0, mean_ratio_median=1.0, mean_ratio_min=1.0, degenerate=False)
                rec["bounds"].append(r)
                continue
            ta = time.time()
            th, info = maximize_capped(B, n, mu, theta0=theta_prev)
            r["newton"] = info["newton_iterations"]; r["stages"] = info["stages"]; r["time_s"] = time.time() - ta
            th2, info2 = maximize_capped(B, n, mu, theta0=th, t0=info["t"], gap=1e-11, t_max=1e11)
            theta_prev = th2 - 1e-9      # strictly feasible start for the next (looser) bound
            A = damped_matrix(B, th2)[0]
            means = mean_photon_numbers(A)[1:]
            k = kkt_fit(B, th2, n, mu)
            r.update(active=True, lnp_ratio=float(log_pS(B, n, th2) - lp_u), mean_ratio_median=float(np.median(means / n)),
                     mean_ratio_min=float(np.min(means / n)), theta_shift=float(np.max(np.abs(th2 - th))),
                     degenerate=bool(k["degenerate"]), xi=float(k["xi"]), kkt_res=float(k["rel_residual"]),
                     kkt_rank=int(k.get("rank_of_basis", 1)), xi_eigs=k.get("Xi_eigs"), s_gap=float(k["gap"]))
            rec["bounds"].append(r)
        rec["time"] = time.time() - t0
        fh.write(json.dumps(rec) + "\n"); fh.flush()
print("done", kind, m)
