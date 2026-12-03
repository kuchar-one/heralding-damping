"""Several signal modes (Suppl. Sec. S5): nearly ideal detectors (Prop. 5) with S = 2 signal and m = 2 heralding modes.

For ten random sources and the efficiencies eta = 0.9 and 0.99 (no dark counts), the lossy optimum is located by
maximizing ln p_S from the recursion (S17) (Nelder-Mead, started at the ideal-detection optimum for the pattern n/eta),
and the Hessian of ln p_S (finite differences) is checked to be negative definite on the segment from the
ideal-detection optimum to the lossy optimum.  This refines check T5b of multisignal_checks.py, which ends the segment
at the ideal-detection optimum for n/eta.  Console output: logs/multisignal_t5b.log."""
import numpy as np
from scipy.optimize import minimize

from heralding_damping.multisignal import rand_B, newton, admissible_start, lossy_p, moments

rng = np.random.default_rng(7)


def hess(f, th, e=1e-4):
    I = np.eye(2)
    return np.array([[(f(th+e*(I[i]+I[j]))-f(th+e*(I[i]-I[j]))-f(th-e*(I[i]-I[j]))+f(th-e*(I[i]+I[j])))/(4*e*e) for j in range(2)] for i in range(2)])


worst_all = -np.inf
for trial in range(10):
    B = rand_B(rng, 2, 2); n = tuple(int(x) for x in rng.integers(1, 5, size=2))
    th_i = newton(B, 2, n, admissible_start(B, 2, 2))[0]
    for eta in (0.9, 0.99):
        L = lambda th: np.log(lossy_p(B, th, 2, n, eta)) if moments(B, th, 2) is not None else -np.inf
        th0 = newton(B, 2, np.array(n) / eta, th_i)[0]
        res = minimize(lambda th: -L(th), th0, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        th_l = res.x
        g = np.array([(L(th_l + 1e-5*np.eye(2)[i]) - L(th_l - 1e-5*np.eye(2)[i]))/2e-5 for i in range(2)])
        worst = max(np.linalg.eigvalsh(hess(L, th_i + x*(th_l - th_i))).max() for x in np.linspace(0, 1, 11))
        worst_all = max(worst_all, worst)
        # Nelder-Mead stops when its simplex is below xatol; the finite-difference gradient there is round-off (1e-8 to
        # 1e-6, different on every machine), so only the bound 1e-5 is printed
        gmax = np.abs(g).max()
        print(f"   trial {trial} n={n} eta={eta}: |grad| at lossy optimum {'< 1e-5' if gmax < 1e-5 else f'{gmax:.1e}'}, distance from the n/eta start {np.abs(th_l-th0).max():.2e}, largest Hessian eigenvalue on the segment {worst:.2e}")
print(f"   largest Hessian eigenvalue over all cases: {worst_all:.2e}")
