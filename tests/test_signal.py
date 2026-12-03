"""Several signal modes (Suppl. Sec. S5, heralding_damping.multisignal): moments and herald statistics with lossy
detectors against Fock space, uniqueness of the optimum and mean matching, and the example of Suppl. Sec. S5 with
sigma_max(A) = sigma_max(B_ss) = 0.5 for X_1 <= 0.1.  Smaller versions of checks of scripts/signal/multisignal_checks.py."""
import math

import numpy as np

from heralding_damping.multisignal import admissible_start, damp, fock, lossy_p, moments, newton, rand_B


def herald_distribution(B, th, S, b, K):
    """Unnormalized distribution of the heralding photon numbers from Fock amplitudes truncated at K photons per mode."""
    A, lam = damp(B, th, S)
    beta = lam * (b if b is not None else np.zeros(B.shape[0]))
    P = {}
    for k, v in fock(A, beta, K).items():
        P[k[S:]] = P.get(k[S:], 0) + abs(v) ** 2
    return P


def test_moments_against_fock_space(rng):
    S, m = 2, 1
    for trial in range(2):
        B = rand_B(rng, S, m)
        B = 0.4 * B / np.linalg.svd(B, compute_uv=False).max()
        b = 0.3 * (rng.normal(size=S + m) + 1j * rng.normal(size=S + m)) if trial else None
        th = np.array([-0.5])
        P = herald_distribution(B, th, S, b, 24)
        Z = sum(P.values())
        ks = np.array(list(P), float)
        p = np.array(list(P.values())) / Z
        mean = p @ ks
        cov = (ks - mean).T @ ((ks - mean) * p[:, None])
        Phi, nb, Sig, _ = moments(B, th, S, b)
        assert abs(np.log(Z) - Phi) < 1e-8
        assert np.max(np.abs(mean - nb)) < 1e-8
        assert np.max(np.abs(cov - Sig)) < 1e-7


def test_lossy_statistics_against_fock_space(rng):
    """The generating function (S16) and the recursion (S17) with K = diag(1, 1, X_1, X_2) against Fock space."""
    S, m = 2, 2
    B = rand_B(rng, S, m)
    B = 0.3 * B / np.linalg.svd(B, compute_uv=False).max()
    th = np.array([-0.2, -0.6])
    P = herald_distribution(B, th, S, None, 12)
    Z = sum(P.values())
    for n in [(1, 1), (2, 1), (1, 3)]:
        assert abs(lossy_p(B, th, S, n, 1.0) - P[n] / Z) < 1e-12
        eta = 0.7
        p_loss = sum(Pk / Z * math.prod(math.comb(k[j], n[j]) * eta ** n[j] * (1 - eta) ** (k[j] - n[j]) for j in range(m))
                     for k, Pk in P.items() if all(k[j] >= n[j] for j in range(m)))
        assert abs(lossy_p(B, th, S, n, eta) - p_loss) < 1e-10


def test_unique_optimum_and_mean_matching(rng):
    for S, m in ((2, 2), (3, 2)):
        B = rand_B(rng, S, m)
        n = np.array([2.0, 3.0])
        ends = []
        for _ in range(5):
            th0 = admissible_start(B, S, m) + rng.uniform(-2, 0.5, size=m)
            while moments(B, th0, S) is None:
                th0 -= 0.5
            th, it, ok = newton(B, S, n, th0)
            assert ok
            ends.append(th)
        assert np.max(np.abs(np.array(ends) - ends[0])) < 1e-6
        assert np.max(np.abs(moments(B, ends[0], S)[1] - n)) < 1e-6


def test_signal_block_example():
    """Suppl. Sec. S5: B_ss with diagonal 0.3 and off-diagonal 0.2, B_{0_1,1} = 1, B_{0_2,1} = -1, B_11 = 0."""
    B = np.array([[0.3, 0.2, 1.0], [0.2, 0.3, -1.0], [1.0, -1.0, 0.0]])
    assert abs(np.linalg.svd(B[:2, :2], compute_uv=False).max() - 0.5) < 1e-15
    smax = lambda X1: np.linalg.svd(damp(B, [np.log(X1)], 2)[0], compute_uv=False).max()
    assert all(abs(smax(X1) - 0.5) < 1e-14 for X1 in np.linspace(0, 0.1, 101)[1:])
    assert smax(0.1 + 1e-6) > 0.5 + 1e-6
