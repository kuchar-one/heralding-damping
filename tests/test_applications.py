"""Applications to published schemes (scripts/applications/): the circuit helpers and exact amplitudes against the
brute-force Fock construction, the lossy heralded state against fidelity_tools, the iterated amplifier chain and its
re-tuned form with ideal and lossy detectors, and the reproduced probabilities and optima of the published schemes."""
import sys

import numpy as np

from heralding_damping import core, damped_matrix, eq2_matrix, mean_photon_numbers
from heralding_damping import applications as ap
from heralding_damping.data_io import repo_path
from heralding_damping.fidelity_tools import fidelity
from heralding_damping.fock import fock_amplitudes

sys.path.insert(0, repo_path("scripts", "applications"))
import erkilic_chain  # noqa: E402
import hanamura_generators  # noqa: E402
import squeezing_limited  # noqa: E402
import turek_opa  # noqa: E402


def test_circuits_give_the_expected_sources():
    r = 0.7
    A, beta = ap.source_from_circuit(ap.squeezer(r), 0, [])
    assert beta is None and abs(A[0, 0] + np.tanh(r)) < 1e-14                       # squeezed vacuum, x squeezed
    A, _ = ap.source_from_circuit(ap.two_mode_squeezer(r), 0, [1])
    assert np.allclose(A, [[0, np.tanh(r)], [np.tanh(r), 0]], atol=1e-14)            # two-mode squeezed vacuum
    S = ap.beam_splitter(0.4) @ ap.embed(ap.squeezer(0.5), [0], 2) @ ap.embed(ap.squeezer(-0.3), [1], 2)
    A, _ = ap.source_from_circuit(S, 1, [0])
    assert np.allclose(np.sort(np.linalg.svd(A, compute_uv=False)), np.sort(np.tanh([0.5, 0.3])))   # passive optics keeps the squeezing
    assert np.allclose(ap.squeezings_dB(A), [0.5 * ap.DB, 0.3 * ap.DB]) and np.isclose(ap.sigma_of_dB(ap.dB_of_sigma(0.37)), 0.37)


def test_amplitudes_against_fock_construction():
    rng = np.random.default_rng(5)
    for displaced in (False, True):
        M = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        A = 0.45 * (M + M.T) / np.linalg.norm(M + M.T, 2)
        beta = 0.3 * (rng.normal(size=3) + 1j * rng.normal(size=3)) if displaced else None
        dims = (7, 5, 6)
        assert np.allclose(ap.amplitudes(A, beta, dims), fock_amplitudes(A, beta, dims), atol=1e-12)
        n = (2, 3)
        p, psi = ap.heralded(A, beta, n)
        T = ap.amplitudes(A, beta, (90, 3, 4))[:, 2, 3]
        assert np.isclose(p, (np.abs(T) ** 2).sum() * np.exp(-core.log_norm(A, beta)), rtol=1e-9)
        theta = np.array([-0.4, 0.3])
        Ad, bd = damped_matrix(A, theta, beta)
        pd, psid = ap.heralded(Ad, bd, n)
        L = min(len(psi), len(psid))
        assert np.isclose(pd / p, ap.gain(A, n, theta, beta), rtol=1e-9) and abs(abs(np.vdot(psi[:L], psid[:L])) - 1) < 1e-9


def test_lossy_herald_against_fidelity_tools():
    B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6})
    theta0 = np.array([-1.6, -1.4])
    A = damped_matrix(B, theta0)[0]
    L = ap.LossyHerald(A, None, (2, 1), extra=50, K0=40)
    for theta, eta in ((np.zeros(2), 0.9), (np.array([0.3, -0.2]), 0.8), (np.array([-0.5, 0.1]), 1.0)):
        p, F = L.evaluate(theta, eta)
        F_ref, p_ref = fidelity(B, theta0 + theta, (2, 1), eta)
        assert np.isclose(p, p_ref, rtol=1e-8) and np.isclose(F, F_ref, rtol=1e-8)
    assert np.isclose(L.evaluate(np.zeros(2), 1.0)[1], 1.0) and np.isclose(L.evaluate(np.zeros(2), 1.0)[0], ap.heralded(A, None, (2, 1))[0])
    assert L.evaluate(np.array([40.0, 40.0]), 0.9)[0] == 0.0                         # outside the admissible set


def test_chain_closed_forms_and_retuning():
    k, r, xi = 3, 0.35, np.array([0.5, 0.4, 0.3])
    A = erkilic_chain.chain_matrix(k, r, xi)
    A00, a = erkilic_chain.couplings(k, r, xi)
    assert np.allclose(np.abs(A), np.abs(erkilic_chain.star(A00, a)), atol=1e-13)
    a2 = (a ** 2).sum()
    assert np.isclose(a2, 1 - 1 / np.prod(np.cosh(xi)) ** 2)
    r_back, xi_back = erkilic_chain.chain_parameters(A00, a)
    assert np.isclose(r_back, r) and np.allclose(xi_back, xi)
    for n, eta in (((1, 1, 1), 0.9), ((2, 1, 3), 0.8)):
        # a damped source is again a chain, and it heralds the same state
        theta = np.array([0.3, -0.2, 0.1])
        Ad = damped_matrix(A.astype(complex), theta)[0]
        r_new, xi_new = erkilic_chain.chain_parameters(Ad[0, 0].real, np.abs(Ad[0, 1:]))
        Ac = erkilic_chain.chain_matrix(k, r_new, xi_new)
        assert np.allclose(np.abs(Ac), np.abs(Ad), atol=1e-12)
        (p0, psi0), (p1, psi1) = ap.heralded(A, None, n), ap.heralded(Ac, None, n)
        L = min(len(psi0), len(psi1))
        assert abs(abs(np.vdot(psi0[:L], psi1[:L])) - 1) < 1e-9 and np.isclose(p1 / p0, ap.gain(A, n, theta))
        # p_S is proportional to prod_j a_j^(2 n_j) at fixed a^2, with ideal and with lossy detectors
        b = np.sqrt(a2 * np.array(n) / sum(n))                                   # the best couplings at the same a^2
        ratio = np.prod((b / a) ** (2 * np.array(n)))
        assert ratio >= 1 and np.isclose(ap.heralded(erkilic_chain.star(A00, b), None, n)[0] / p0, ratio)
        brute = ap.LossyHerald(erkilic_chain.star(A00, a), None, n, extra=16, K0=80).evaluate(np.zeros(k), eta)
        closed, closed_b = erkilic_chain.mixture(A00, a, n, eta, extra=48, K0=80), erkilic_chain.mixture(A00, b, n, eta, extra=48, K0=80)
        assert np.allclose(brute, closed, rtol=1e-8)
        assert np.isclose(closed_b[1], closed[1], rtol=1e-10) and np.isclose(closed_b[0] / closed[0], ratio, rtol=1e-10)   # same mixed state, same gain


def test_erkilic_numbers():
    for (k, r, p_paper), gain, gain12, free in zip(erkilic_chain.CASES, (1.1405, 1.2337), (3.323, 2.584), (5.032, 4.695)):
        n = [1] * k
        A = erkilic_chain.chain_matrix(k, r)
        A00, a = erkilic_chain.couplings(k, r)
        own = float(ap.squeezings_dB(A)[0])
        assert abs(ap.heralded(A, None, n)[0] / p_paper - 1) < 0.02
        theta = ap.optimum(A, n, bound_dB=own)
        Ad = damped_matrix(A.astype(complex), theta)[0]
        a2 = (a ** 2).sum()
        assert np.allclose(np.abs(Ad[0, 1:]), np.sqrt(a2 / k), rtol=1e-6)        # equal couplings at the squeezing of the design
        assert np.isclose(erkilic_chain.chain_parameters(Ad[0, 0].real, np.abs(Ad[0, 1:]))[0], r, rtol=1e-6)   # same seed
        assert abs(ap.gain(A, n, theta) - gain) < 1e-3 and np.isclose(ap.gain(A, n, theta), (a2 / k) ** k / np.prod(a ** 2), rtol=1e-6)
        assert abs(ap.gain(A, n, ap.optimum(A, n, bound_dB=12.0)) - gain12) < 2e-3
        theta = ap.optimum(A, n)
        assert abs(ap.gain(A, n, theta) - free) < 2e-3
        assert np.allclose(mean_photon_numbers(damped_matrix(A.astype(complex), theta)[0])[1:].real, 1.0, atol=1e-6)


def test_turek_table_and_optimum():
    A = turek_opa.source()
    assert np.allclose(ap.squeezings_dB(A), [14.743, 7.014, 0.957], atol=2e-3)
    for (m, n), (P_fock, P_sv) in turek_opa.TABLE_V.items():
        assert abs(ap.heralded(A, None, (n, m))[0] / (P_fock * P_sv) - 1) < 0.012          # three printed digits
    for (m, n), expected in (((1, 1), 6.919), ((2, 2), 45.75), ((4, 1), 1.579e4)):
        theta = ap.optimum(A, (n, m))
        Ad = damped_matrix(A.astype(complex), theta)[0]
        assert np.isclose(ap.gain(A, (n, m), theta), expected, rtol=1e-3)
        assert np.allclose(mean_photon_numbers(Ad)[1:], (n, m), atol=1e-8) and ap.squeezings_dB(Ad)[0] < ap.squeezings_dB(A)[0]


def test_turek_with_lossy_detectors():
    A = turek_opa.source()
    L = ap.LossyHerald(A, None, (1, 1), extra=30, K0=120)
    p0, F0 = L.evaluate((0.0, 0.0), 0.9)
    assert np.isclose(p0, 1.2871e-2, rtol=1e-3) and np.isclose(F0, 0.8161, atol=1e-4)
    p1, F1 = L.evaluate(ap.optimum(A, (1, 1)), 0.9)
    assert p1 / p0 > 6.4 and F1 > F0 + 0.06                                           # more probable and purer under loss


def test_squeezing_limited_sources():
    A = squeezing_limited.larsen()
    assert np.allclose(ap.squeezings_dB(A), [10, 10, 8, 8], atol=1e-9)
    n = (3, 3, 3)
    assert np.isclose(ap.heralded(A, None, n)[0], 8.547e-4, rtol=1e-3)
    gains = [ap.gain(A, n, ap.optimum(A, n, bound_dB=b)) for b in (None, 10.0, 12.0)]
    assert np.allclose(gains, [1.535, 1.000, 1.464], atol=2e-3)
    A = squeezing_limited.aurora_cell()
    assert np.isclose(ap.heralded(A, None, (2,))[0], 0.0735, atol=1e-4)
    assert np.isclose(ap.gain(A, (2,), ap.optimum(A, (2,), bound_dB=6.0)), 1.0, atol=1e-6)   # one heralding mode: no gain at fixed squeezing


def test_hanamura_generators():
    for name, n, (A, b), p_reduced, (A_final, b_final), p_final in hanamura_generators.CASES:
        p0 = ap.heralded(A, b, n)[0]
        assert abs(p0 / p_reduced - 1) < 0.08                                          # parameters printed with two decimals
        p_newton = p0 * ap.gain(A, n, ap.optimum(A, n, beta=b), b)
        assert abs(p_newton / p_final - 1) < 0.015
        assert abs(ap.gain(A_final, n, ap.optimum(A_final, n, beta=b_final), b_final) - 1) < 1e-3
