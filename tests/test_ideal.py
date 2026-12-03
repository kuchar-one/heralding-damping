"""Ideal detection (Secs. II-III and Appendices A-B of the paper): closed forms against a brute-force Fock-space
construction, gradient and Hessian against finite differences, concavity, uniqueness of the maximum, mean matching and
the closed forms for one heralding mode.  Smaller versions of the blocks of scripts/checks/verify.py, with assertions."""
import math

import numpy as np
import pytest

from heralding_damping import (admissible, damped_matrix, gradient, hessian, log_norm, log_pS, maximize,
                               mean_photon_numbers, newton, photon_covariance, sigma_max)
from heralding_damping.fock import fock_amplitudes

from conftest import feasible_theta, num_grad, num_hess, random_eq2, reference


def test_log_norm_against_fock_space(rng):
    for _ in range(3):
        A = reference(rng, 1, smax=0.45)
        beta = 0.4 * (rng.normal(size=2) + 1j * rng.normal(size=2))
        v = fock_amplitudes(A, beta, (30, 30))
        assert abs(np.log(np.sum(np.abs(v) ** 2)) - log_norm(A, beta)) < 1e-10


def test_moments_against_fock_space(rng):
    for trial in range(2):
        A = reference(rng, 2, smax=0.4)
        beta = 0.5 * (rng.normal(size=3) + 1j * rng.normal(size=3)) if trial else None
        cut = (32, 32, 32)
        P = np.abs(fock_amplitudes(A, beta, cut)) ** 2
        P /= P.sum()
        idx = np.indices(cut)
        mean = np.array([np.sum(idx[j] * P) for j in range(3)])
        cov = np.array([[np.sum(idx[j] * idx[k] * P) - mean[j] * mean[k] for k in range(3)] for j in range(3)])
        assert np.max(np.abs(mean - mean_photon_numbers(A, beta))) < 1e-9
        assert np.max(np.abs(cov - photon_covariance(A, beta))) < 1e-8


def test_heralded_state_independent_of_damping(rng):
    """The damping changes p_S but not the heralded state (Sec. II B)."""
    A0 = reference(rng, 2, smax=0.5)
    cut = (30, 26, 26)

    def heralded(th):
        a = fock_amplitudes(damped_matrix(A0, th)[0], None, cut)[:, 2, 1]
        return a / np.linalg.norm(a)

    s0 = heralded(np.zeros(2))
    for _ in range(3):
        assert abs(abs(np.vdot(s0, heralded(rng.normal(size=2) * 0.5))) - 1) < 1e-10


@pytest.mark.parametrize("displaced", [False, True])
def test_gradient_and_hessian_against_finite_differences(rng, displaced):
    """grad ln p_S = n - <n>, hess ln p_S = -Sigma, Eq. (12)."""
    for m in (1, 2, 3):
        A0 = reference(rng, m, smax=0.4)
        b = 0.6 * (rng.normal(size=m + 1) + 1j * rng.normal(size=m + 1)) if displaced else None
        n = rng.integers(1, 4, size=m).astype(float)
        th = rng.normal(size=m) * 0.3
        assert admissible(A0, th)
        f = lambda t: log_pS(A0, n, t, b)
        assert np.max(np.abs(gradient(A0, n, th, b) - num_grad(f, th))) < 1e-7
        H = hessian(A0, n, th, b)
        assert np.max(np.abs(num_hess(f, th) - H)) < 1e-4 * max(1.0, np.max(np.abs(H)))


def test_strict_concavity_and_convexity(rng):
    """Thm. 1: ln p_S is strictly concave on Omega (finite-difference Hessian), and Omega is convex."""
    for _ in range(40):
        m = int(rng.integers(1, 5))
        B = random_eq2(rng, m, real=rng.random() < 0.3)
        b = (rng.normal(size=m + 1) + 1j * rng.normal(size=m + 1)) * 0.8 if rng.random() < 0.5 else None
        n = rng.integers(0, 6, size=m).astype(float)
        t1 = feasible_theta(rng, B, rng.uniform(0.05, 0.95))
        t2 = feasible_theta(rng, B, rng.uniform(0.05, 0.999))
        u = rng.random()
        assert admissible(B, u * t1 + (1 - u) * t2)
        H = num_hess(lambda t: log_pS(B, n, t, b), t1)
        ev = np.linalg.eigvalsh((H + H.T) / 2)
        assert ev.max() < 1e-5 * max(1.0, abs(ev.min()))
        assert np.linalg.eigvalsh(hessian(B, n, t1, b)).max() < 0


def test_unique_maximum_and_mean_matching(rng):
    """Cor. 1: for a directly coupled source and n_j >= 1 the maximum exists, is unique and has <n_j> = n_j."""
    for _ in range(15):
        m = int(rng.integers(1, 6))
        B = random_eq2(rng, m, real=rng.random() < 0.3)
        n = rng.integers(1, 10, size=m).astype(float)
        th, val, info = maximize(B, n)
        assert info["converged"]
        assert np.max(np.abs(mean_photon_numbers(damped_matrix(B, th)[0])[1:] - n)) < 1e-8
        for _ in range(3):
            th0 = feasible_theta(rng, B, rng.uniform(0.05, 0.99))
            th2, val2, info2 = maximize(B, n, theta0=th0)
            assert info2["converged"]
            assert np.max(np.abs(th2 - th)) < 1e-7
            assert abs(val2 - val) < 1e-10


def test_closed_forms_one_heralding_mode():
    """One heralding mode (Suppl. Sec. S1): X* = n/(n+1), p_S^max = n^n/(n+1)^(n+1) for s_1 = 0, X* = n/(2n+1) for s_1 = 1."""
    for n in (1, 5, 20):
        B0 = np.array([[0, 1], [1, 0]], complex)
        th, val, info = maximize(B0, np.array([n], float))
        assert abs(np.exp(th[0]) - n / (n + 1)) < 1e-10
        # log_pS omits ln W_n; W_n = 1 for the two-mode squeezed vacuum
        assert abs(val - (n * math.log(n) - (n + 1) * math.log(n + 1))) < 1e-10
        B1 = np.array([[0, 1], [1, 1]], complex)
        th, val, info = maximize(B1, np.array([n], float))
        assert abs(np.exp(th[0]) - n / (2 * n + 1)) < 1e-10


def test_continuation_large_patterns(rng):
    """Newton's method with continuation in the pattern converges for patterns with 10^4 photons per mode."""
    for m in (2, 5):
        B = random_eq2(rng, m)
        n = rng.integers(1, 10, size=m).astype(float) * 1e4
        th, val, info = maximize(B, n, maxiter=1000)
        assert info["converged"]
        assert np.max(np.abs(mean_photon_numbers(damped_matrix(B, th)[0])[1:] - n)) < 1e-8 * n.max()
        assert sigma_max(damped_matrix(B, th)[0]) < 1


def test_newton_from_diagonal_start(rng):
    B = random_eq2(rng, 3)
    n = np.array([2.0, 5.0, 3.0])
    th, info = newton(B, n)
    assert info["converged"] and info["iterations"] < 30


def test_configurations_of_fiurasek_2026():
    """Newton's method reproduces the optimal damping parameters of the 24 two-mode configurations of
    Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), Table 1, to the printed four decimals (scripts/checks/qst_verify.py)."""
    from heralding_damping import eq2_matrix
    from heralding_damping.qst_configs import ROWS
    for (n1, n2, nu, s1, s2, X1, X2, pS) in ROWS:
        B = eq2_matrix([s1, s2], {(0, 1): nu})
        th, val, info = maximize(B, np.array([n1, n2], float))
        assert info["converged"]
        assert np.max(np.abs(np.exp(th) - [X1, X2])) <= 1.5e-4
