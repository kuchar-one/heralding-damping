"""landscape.pdf (Fig. 3, one column): the objective over the plane of logarithmic damping
parameters for the two-heralding-mode instance of Fig. 3: B_00 = 0, B_0j = 1, real
s_1 = 2/5, s_2 = -3/10, nu = 3/5, pattern n = (1, 1), theta_j = ln X_j.  (Earlier versions of the paper used the
pattern (3, 2), whose maximum lies close to the boundary of Omega; extras/polynomial_route/fig_branches.py keeps that
pattern.)

ln p_S(theta) (absolute, with W_n from the exact herald statistics) with the boundary
    sigma_max(Lambda B Lambda) = 1 of Omega and trajectories of the Newton flow d theta/dt = Sigma^-1 (n - <n_hat>),
    the continuous-time limit of Newton's method, from random admissible starts.  Along a trajectory
    d<n_hat>/dt = n - <n_hat>, so the mean photon numbers move on straight lines to n and trajectories do not cross;
    all end at the maximum, where <n_hat> = n.  The number of Newton steps (with backtracking) from the same starts
    is printed.  The corner of the boundary is the point at which two normal modes are infinitely squeezed at once.
The log also gives the range of the smallest eigenvalue of Sigma = -Hessian on the grid (Sec. S2) and the distance in
theta from the maximum to the boundary of Omega.
"""
import os, sys
import numpy as np
from scipy.optimize import fsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8})
from heralding_damping.data_io import output_path
from heralding_damping import (eq2_matrix, damped_matrix, sigma_max, log_pS, maximize,
                               mean_photon_numbers, photon_covariance)

S1, S2, NU = 0.4, -0.3, 0.6
PATTERN = (1, 1)
LO, HI = -4.0, 0.5
B = eq2_matrix([S1, S2], {(0, 1): NU}).real
n = np.array(PATTERN, float)
theta_star, value, info = maximize(B, n)
print("theta* =", theta_star, " X* =", np.exp(theta_star), " <n> =", mean_photon_numbers(damped_matrix(B, theta_star)[0])[1:])
# corner of the boundary: det(I - BK) = det(I + BK) = 0, where A has the eigenvalues +1 and -1 (two normal modes at sigma = 1)
def _corner(t0):
    return fsolve(lambda t: [np.linalg.det(np.eye(3) - B @ np.diag([1.0, *np.exp(t)])), np.linalg.det(np.eye(3) + B @ np.diag([1.0, *np.exp(t)]))],
                  t0, xtol=1e-14, full_output=True)
corner = None
for t0 in [np.log([a, b]) for a in (0.1, 0.2, 0.4, 0.7, 0.9) for b in (0.1, 0.2, 0.4, 0.7, 0.9)]:
    sol, info_c, ier, msg = _corner(t0)
    if ier == 1 and np.allclose(np.linalg.svd(damped_matrix(B, sol)[0], compute_uv=False)[:2], 1.0, atol=1e-8):
        corner = sol
        break
if corner is not None:
    print("corner X =", np.exp(corner), " singular values there:", np.linalg.svd(damped_matrix(B, corner)[0], compute_uv=False))
else:
    print("no corner found")

N = 400
t1 = np.linspace(LO, HI, N)
T1, T2 = np.meshgrid(t1, t1)
Z = np.full_like(T1, np.nan); S = np.full_like(T1, np.nan); L = np.full_like(T1, np.nan)
for i in range(N):
    for j in range(N):
        th = np.array([T1[i, j], T2[i, j]])
        A = damped_matrix(B, th)[0]
        S[i, j] = sigma_max(A)
        if S[i, j] < 1:
            Z[i, j] = log_pS(B, n, th)
            L[i, j] = np.linalg.eigvalsh(photon_covariance(A)[1:, 1:]).min()

from heralding_damping.herald_statistics import pgf_array
lnW = float(np.log(pgf_array(B, theta_star, PATTERN)[PATTERN]) - n @ theta_star
            - 0.5 * np.log(np.linalg.det(np.eye(3) - damped_matrix(B, theta_star)[0] @ damped_matrix(B, theta_star)[0].conj().T).real))
Z = Z - log_pS(B, n, theta_star) + (lnW + n @ theta_star + 0.5 * np.log(np.linalg.det(np.eye(3) - damped_matrix(B, theta_star)[0] @ damped_matrix(B, theta_star)[0].conj().T).real))
print("ln p_S^max =", np.nanmax(Z), " p_S^max =", np.exp(np.nanmax(Z)))
rng = np.random.default_rng(3)
fig, ax = plt.subplots(figsize=(3.4, 2.85))
# color scale: what the window shows, from the maximum down to the lowest value of ln p_S away from the thin band at the
# boundary of Omega, where ln p_S drops to -infinity and takes the lowest color; levels every 0.25
zmax = np.nanmax(Z)
zlow = np.nanmin(np.where(S < 0.99, Z, np.nan))
DZ = 0.25
lv = zmax - DZ * np.arange(int(np.ceil((zmax - zlow) / DZ)) + 1)[::-1]
print(f"color scale: ln p_S from {lv[0]:.3f} to {zmax:.3f} in {len(lv) - 1} bands of {DZ} (lowest value in the window where sigma_max < 0.99: {zlow:.3f})")
cf = ax.contourf(T1, T2, Z, levels=lv, cmap='viridis', extend='min')
ax.contour(T1, T2, Z, levels=lv, colors='w', linewidths=0.3, alpha=0.45)
ax.contour(T1, T2, S, levels=[1.0], colors='crimson', linewidths=1.5)
from heralding_damping import newton
from scipy.integrate import solve_ivp


def flow(t, th):
    A = damped_matrix(B, th)[0]
    return np.linalg.solve(photon_covariance(A)[1:, 1:], n - mean_photon_numbers(A)[1:])


paths = 0
counts = []
# two starts between the maximum and the boundary of Omega: 3/4 of the way from theta* to sigma_max = 1
for d in (np.array([1.0, 0.3]), np.array([0.35, 1.0])):
    lo_s, hi_s = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo_s + hi_s)
        lo_s, hi_s = (mid, hi_s) if sigma_max(damped_matrix(B, theta_star + mid * d)[0]) < 1 else (lo_s, mid)
    th0 = theta_star + 0.75 * lo_s * d
    sol = solve_ivp(flow, (0.0, 14.0), th0, rtol=1e-10, atol=1e-12, max_step=0.01, dense_output=True)
    pts = sol.sol(np.concatenate((np.linspace(0.0, 2.0, 4000), np.linspace(2.0, 14.0, 1000)))).T
    thN, info = newton(B, n, theta0=th0)
    counts.append(info["iterations"])
    print(f"start between the maximum and the boundary: theta0 = {np.round(th0, 3)}, sigma_max = {sigma_max(damped_matrix(B, th0)[0]):.3f}")
    ax.plot(pts[:, 0], pts[:, 1], color='w', lw=0.9, alpha=0.95)
    ax.plot(pts[0, 0], pts[0, 1], 'o', ms=3.5, mfc='none', mec='w', mew=0.9)
while paths < 8:
    th0 = rng.uniform(LO + 0.2, HI - 0.2, size=2)
    if sigma_max(damped_matrix(B, th0)[0]) >= 0.98:
        continue
    sol = solve_ivp(flow, (0.0, 14.0), th0, rtol=1e-10, atol=1e-12, max_step=0.01, dense_output=True)
    pts = sol.sol(np.concatenate((np.linspace(0.0, 2.0, 4000), np.linspace(2.0, 14.0, 1000)))).T
    thN, info = newton(B, n, theta0=th0)
    counts.append(info["iterations"])
    ax.plot(pts[:, 0], pts[:, 1], color='w', lw=0.9, alpha=0.95)
    ax.plot(pts[0, 0], pts[0, 1], 'o', ms=3.5, mfc='none', mec='w', mew=0.9)
    paths += 1
print("Newton steps (with backtracking) from the same starts:", counts)
ax.plot(*theta_star, '*', ms=13, color='crimson', mec='w', mew=0.7)
if corner is not None and LO < corner[0] < HI and LO < corner[1] < HI:
    ax.plot(*corner, 's', ms=4, color='crimson', mec='w', mew=0.5)
ax.set_xlabel(r'$\theta_1=\ln X_1$'); ax.set_ylabel(r'$\theta_2=\ln X_2$')
cb = fig.colorbar(cf, ax=ax, label=r'$\ln p_S$')
cb.set_ticks(np.arange(np.ceil(lv[0]), np.floor(lv[-1]) + 1, 1))
ax.set_xlim(t1[0], t1[-1]); ax.set_ylim(t1[0], t1[-1])

fig.tight_layout()
fig.savefig(output_path('figures/landscape.pdf'))
print("sigma_max at theta* =", sigma_max(damped_matrix(B, theta_star)[0]), " lambda_min(Sigma) range on the grid:", np.nanmin(L), np.nanmax(L))


def distance_to_boundary(th, directions=720):
    """Smallest Euclidean distance in theta from th to the curve sigma_max = 1, by bisection along rays."""
    best = np.inf
    for ang in np.linspace(0.0, 2 * np.pi, directions, endpoint=False):
        d = np.array([np.cos(ang), np.sin(ang)])
        lo, hi = 0.0, 20.0
        if sigma_max(damped_matrix(B, th + hi * d)[0]) < 1:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if sigma_max(damped_matrix(B, th + mid * d)[0]) < 1:
                lo = mid
            else:
                hi = mid
        best = min(best, lo)
    return best


print("distance in theta from the maximum to the boundary of Omega: %.3f" % distance_to_boundary(theta_star))
