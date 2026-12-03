"""Bounded squeezing (Sec. IV, Appendix C and Suppl. Sec. S3): convexity of Omega_mu, the barrier method against a
general-purpose constrained optimizer, the KKT condition (21) at an active bound and the derivative of ln sigma_max."""
import numpy as np
from scipy.optimize import minimize

from heralding_damping import (admissible, damped_matrix, eq2_matrix, log_pS, maximize, maximize_capped,
                               mean_photon_numbers, sigma_max, takagi)
from heralding_damping.capped_tools import kkt_fit

from conftest import feasible_theta, num_grad, random_eq2


def test_omega_mu_is_convex(rng):
    """Prop. 2: ln sigma_max is convex in theta, so Omega_mu is convex, and Omega_mu(B) = Omega(B/mu)."""
    for _ in range(200):
        m = int(rng.integers(2, 5))
        B = random_eq2(rng, m, real=rng.random() < 0.5)
        mu = rng.uniform(0.3, 0.99)
        t1 = feasible_theta(rng, B, rng.uniform(0.05, 0.999))
        t2 = feasible_theta(rng, B, rng.uniform(0.05, 0.999))
        u = rng.random()
        s1, s2 = sigma_max(damped_matrix(B, t1)[0]), sigma_max(damped_matrix(B, t2)[0])
        su = sigma_max(damped_matrix(B, u * t1 + (1 - u) * t2)[0])
        assert np.log(su) <= u * np.log(s1) + (1 - u) * np.log(s2) + 1e-10
        assert admissible(B, t1, cap=mu) == admissible(B / mu, t1)


def test_derivative_of_ln_sigma_max(rng):
    """d ln sigma_max / d theta_j = |U_j1|^2 for a nondegenerate largest singular value (App. C)."""
    for _ in range(10):
        m = int(rng.integers(1, 5))
        B = random_eq2(rng, m)
        th = feasible_theta(rng, B, rng.uniform(0.2, 0.9))
        U, s = takagi(damped_matrix(B, th)[0])
        f = lambda t: np.log(sigma_max(damped_matrix(B, t)[0]))
        assert np.max(np.abs(num_grad(f, th, h=1e-6) - np.abs(U[1:, 0]) ** 2)) < 1e-7


def test_barrier_method_against_slsqp():
    """The instance of Fig. 3 with the pattern (3, 2) and sigma_max bounded by 90 % of its unbounded optimum."""
    B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6}).real
    n = np.array([3.0, 2.0])
    th, val, info = maximize(B, n)
    mu = 0.9 * sigma_max(damped_matrix(B, th)[0])
    thc, ic = maximize_capped(B, n, mu)
    assert abs(ic["sigma_max"] - mu) < 1e-6 * mu
    r = minimize(lambda t: -log_pS(B, n, t), th - 1.0, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": lambda t: np.log(mu) - np.log(sigma_max(damped_matrix(B, t)[0]))}],
                 options=dict(ftol=1e-15, maxiter=1000))
    assert np.max(np.abs(r.x - thc)) < 1e-5
    assert log_pS(B, n, thc) >= log_pS(B, n, r.x) - 1e-8
    # KKT, Eq. (21): n - <n> = xi |U_j1|^2 with xi >= 0
    k = kkt_fit(B, thc, n, mu)
    assert not k["degenerate"] and k["xi"] > 0 and k["rel_residual"] < 1e-5


def test_barrier_certificate(rng):
    """Prop. 6: the bounded optimum from the barrier method is admissible and at least as good as random points of Omega_mu."""
    for _ in range(5):
        m = int(rng.integers(2, 5))
        B = random_eq2(rng, m)
        n = rng.integers(1, 8, size=m).astype(float)
        mu = (10 ** 1.0 - 1) / (10 ** 1.0 + 1)          # 10 dB
        thc, ic = maximize_capped(B, n, mu)
        assert ic["sigma_max"] <= mu * (1 + 1e-12)
        best = log_pS(B, n, thc)
        for _ in range(50):
            t = feasible_theta(rng, B / mu, rng.uniform(0.01, 0.999))
            assert log_pS(B, n, t) <= best + 1e-8
        assert np.all(mean_photon_numbers(damped_matrix(B, thc)[0])[1:] <= n + 1e-6)
