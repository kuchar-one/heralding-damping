"""Number of trials for the displaced source with one heralding mode (Sec. V A and Suppl. Sec. S1 of the paper;
output: trials_displaced.log).

B = [[0, 1], [1, 0]] (s_1 = 0) with the displacement b = (0, b_1) of the undamped source in the heralding mode,
theta = ln X, beta = Lam b.  The heralding mode is a displaced thermal state with the thermal photon number
n_th = X/(1 - X) and the coherent photon number n_coh = X b_1^2/(1 - X)^2:
    Phi(theta) = -ln(1 - X) + b_1^2 X/(1 - X),    Sigma = n_th (n_th + 1) + n_coh (2 n_th + 1),
    p_theta(k) = (1 - X) X^k exp[-b_1^2 X/(1 - X)] L_k(-b_1^2)    (L_k the Laguerre polynomial).
The optimum for the pattern n solves the mean matching n_th + n_coh = n, a quadratic equation for u = 1 - X,
(n + 1) u^2 + (b_1^2 - 1) u - b_1^2 = 0, so that 1 - X* ~ |b_1|/sqrt(n) for large n.  With 40 digits (mpmath) the script prints
p_S^max = p_theta*(n), the estimate (2 pi Sigma*)^(-1/2) of Eq. (22), Sec. V A, and the law |b_1|^(1/2)/(2 sqrt(pi) n^(3/4))
for b_1 = 1 and 2, then the Poissonian limit |b_1| >> sqrt(n), in which Sigma* -> n and p_S^max -> (2 pi n)^(-1/2).
The closed forms are first checked against the library (log_norm, mean_photon_numbers, photon_covariance) and
against the Fock amplitudes of heralding_damping.fock at n = 8."""
import os, sys
import numpy as np
import mpmath as mp
from heralding_damping import damped_matrix, log_norm, mean_photon_numbers, photon_covariance
from heralding_damping.fock import fock_amplitudes

mp.mp.dps = 40


def closed_forms(X, b):
    nth = X / (1 - X)
    ncoh = X * b * b / (1 - X) ** 2
    return nth, ncoh, nth * (nth + 1) + ncoh * (2 * nth + 1)


def p_theta(X, b, k):
    return (1 - X) * X ** k * mp.exp(-b * b * X / (1 - X)) * mp.laguerre(k, 0, -b * b)


def optimum(n, b):
    """X* from n_th + n_coh = n: the positive root u of (n + 1) u^2 + (b^2 - 1) u - b^2 = 0, X* = 1 - u."""
    n = mp.mpf(n)
    u = (1 - b * b + mp.sqrt((b * b - 1) ** 2 + 4 * (n + 1) * b * b)) / (2 * (n + 1))
    nth, ncoh, _ = closed_forms(1 - u, b)
    assert abs(nth + ncoh - n) < mp.mpf(10) ** -30 * n
    return 1 - u


print("== check of the closed forms against the library at n = 8")
B = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
for b in (1, 2):
    X = optimum(8, mp.mpf(b))
    th = float(mp.log(X))
    A, beta = damped_matrix(B, [th], np.array([0.0, float(b)]))
    nth, ncoh, Sig = closed_forms(X, mp.mpf(b))
    Phi = -mp.log(1 - X) + b * b * X / (1 - X)
    amp = fock_amplitudes(A, beta, (80, 79))
    P = np.sum(np.abs(amp) ** 2, axis=0) / np.exp(log_norm(A, beta))
    print(f"  b_1 = {b}: X* = {float(X):.10f}, |Phi - log_norm| = {abs(float(Phi) - log_norm(A, beta)):.1e}, "
          f"<n> = {mean_photon_numbers(A, beta)[1]:.10f}, |Sigma - photon_covariance| = "
          f"{abs(float(Sig) - photon_covariance(A, beta)[1, 1]):.1e}, |p(8) - Fock amplitudes| = "
          f"{abs(float(p_theta(X, mp.mpf(b), 8)) - P[8]):.1e}")

print("== optimum, estimate of Sec. V A and the n^(-3/4) law")
print("  b_1      n   (1-X*) sqrt(n)/b_1   n_th/(sqrt(n)/b_1)   n_coh/n   Sigma*/(2 n^1.5/b_1)   p_S^max      "
      "(2 pi Sigma*)^-1/2   ratio    b_1^1/2/(2 sqrt(pi) n^3/4)   ratio")
for b in (1, 2):
    bb = mp.mpf(b)
    for n in (8, 100, 1000, 10000):
        X = optimum(n, bb)
        nth, ncoh, Sig = closed_forms(X, bb)
        p = p_theta(X, bb, n)
        est = 1 / mp.sqrt(2 * mp.pi * Sig)
        law = mp.sqrt(bb) / (2 * mp.sqrt(mp.pi) * mp.mpf(n) ** mp.mpf(0.75))
        sn = mp.sqrt(n)
        print(f"  {b:3d} {n:6d}   {float((1 - X) * sn / bb):14.4f}   {float(nth / (sn / bb)):18.4f}   {float(ncoh / n):7.4f}   "
              f"{float(Sig / (2 * mp.mpf(n) ** 1.5 / bb)):20.4f}   {float(p):.4e}   {float(est):.4e}           {float(p / est):.3f}"
              f"    {float(law):.4e}                   {float(p / law):.3f}")

print("== Poissonian limit |b_1| >> sqrt(n)")
print("  b_1      n   n_th       Sigma*/n   p_S^max      (2 pi n)^-1/2   ratio")
for b in (100, 1000):
    bb = mp.mpf(b)
    for n in (8, 100):
        X = optimum(n, bb)
        nth, ncoh, Sig = closed_forms(X, bb)
        p = p_theta(X, bb, n)
        g = 1 / mp.sqrt(2 * mp.pi * n)
        print(f"  {b:4d} {n:5d}   {float(nth):.2e}   {float(Sig / n):.5f}    {float(p):.4e}   {float(g):.4e}      {float(p / g):.3f}")
