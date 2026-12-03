"""Barrier method: suboptimality of the exact central points theta_tau against the bound sum_i c_i ln(mu/sigma_i)/tau <= (m+1)/tau
of Sec. S3 of the Supplemental Material (10 dB, warm-started path); tau times the suboptimality approaches the number of singular values at the bound."""
import numpy as np
from heralding_damping.capped_tools import *
from heralding_damping import photon_covariance
mu = mu_from_dB(10.0)
rng = np.random.default_rng(3)
worst = 0; nviol = 0; total = 0
scaled = {}
for kind, m in (("complex", 2), ("complex", 5), ("real", 3), ("real", 8)):
    for inst in range(4):
        B, n = random_instance(rng, m, kind)
        thstar, _ = maximize_capped(B, n, mu, gap=1e-11, t_max=1e11)
        fstar = log_pS(B, n, thstar)
        th = None
        seq = []
        for tau in (1.0, 10.0, 100.0, 1e3, 1e4):
            th, info = maximize_capped(B, n, mu, theta0=th, t0=tau, gap=(m + 1) / tau * 1.000001, tol=1e-15, maxiter=500)
            A = damped_matrix(B, th)[0]; Am = A / mu
            g = tau * (n - mean_photon_numbers(A)[1:]) - 2.0 * mean_photon_numbers(Am)[1:]
            S = tau * photon_covariance(A)[1:, 1:] + 2.0 * photon_covariance(Am)[1:, 1:]
            dec = float(g @ np.linalg.solve(S, g))
            s = np.linalg.svd(A, compute_uv=False)
            c = 2 * s**2 / (mu**2 - s**2)
            bound_fine = float(np.sum(c * np.log(mu / s)) / tau)
            gap = fstar - log_pS(B, n, th)
            total += 1
            ok = gap <= bound_fine * (1 + 1e-6) + 1e-9
            nviol += (not ok)
            worst = max(worst, gap / bound_fine)
            scaled.setdefault(tau, []).append(gap * tau)
            seq.append(gap * tau)
            if not ok or inst == 0:
                print(kind, m, inst, "tau", tau, "decrement", f"{dec:.1e}", "gap", f"{gap:.4e}", "fine bound", f"{bound_fine:.4e}", "(m+1)/tau", f"{(m+1)/tau:.1e}", "ok" if ok else "VIOLATION")
        sv = np.linalg.svd(damped_matrix(B, thstar)[0], compute_uv=False)
        print(kind, m, inst, "sigma_1 - sigma_2 at the optimum", f"{sv[0] - sv[1]:.1e}", "; tau * gap for tau = 1 ... 1e4:",
              " ".join(f"{v:.3f}" for v in seq))
print("violations", nviol, "of", total, "; max gap / fine bound", worst)
for tau, v in scaled.items():
    print(f"tau {tau:g}: tau * gap between {min(v):.3f} and {max(v):.3f} over {len(v)} instances")
