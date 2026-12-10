"""Iterated amplifier scheme of Erkilic et al., npj Quantum Inf. 12, 157 (2026), against a single round with a PNR
detector (applications to published schemes for the journal version; not in arXiv:2611.36011v1).

A squeezed vacuum (seed, squeezing parameter r) passes k optical parametric amplifiers with the same gain parameter xi
(their kappa = 2 xi = 0.7082), and the idler of each amplifier is heralded on one photon.  The source is directly
coupled without squeezing or coupling of the heralding modes,
    A_00 = -tanh(r) / cosh(xi)^(2k),   a_j = A_0j = tanh(xi) / cosh(xi)^(k-j),   A_jl = 0,
so the heralded state depends only on A_00 and on the number N of detected photons.  A single amplifier with
cosh(xi') = cosh(xi)^k on the same seed, heralded on N = k photons, has the same A_00, the coupling
a = (sum_j a_j^2)^(1/2) and the same singular values, and
    p_S(single) / p_S(chain) = a^(2N) prod_j n_j! / (N! prod_j a_j^(2 n_j)).
With detectors of the same efficiency eta the two sources herald the same mixed state and the ratio does not depend on
eta: the unnormalized heralded state is sum_K w_K |chi_K><chi_K| with |chi_K> = (a_0^dag)^K exp(A_00 a_0^dag^2 / 2)|0> and
    w_K(chain) = eta^N prod_j (a_j^(2 n_j) / n_j!) [(1 - eta) a^2]^(K-N) / (K-N)!,
    w_K(single) = eta^N (a^(2N) / N!) [(1 - eta) a^2]^(K-N) / (K-N)!.
The script checks the closed forms against the circuit and against sums over all arriving photon numbers."""
import numpy as np
from math import factorial
from scipy.special import gammaln
from heralding_damping import core
from heralding_damping import applications as ap

XI = 0.7082 / 2
CASES = [(6, 0.2680, 1.552e-4), (7, 0.3060, 5.520e-5)]     # rounds k, seed r, heralding probability stated in the paper


def chain_matrix(k, r, xi=XI):
    """A of the chain from its circuit: seed squeezer on mode 0, then amplifiers on the modes (0, j), j = 1, ..., k."""
    S = ap.embed(ap.squeezer(r), [0], k + 1)
    for j in range(1, k + 1):
        S = ap.embed(ap.two_mode_squeezer(xi), [0, j], k + 1) @ S
    return ap.source_from_circuit(S, 0, range(1, k + 1))[0]


def star(A00, a):
    A = np.zeros((len(a) + 1, len(a) + 1)); A[0, 0] = A00; A[0, 1:] = A[1:, 0] = a
    return A


def mixtures(A00, a, n, eta_chain, eta_single, extra=40, K0=200):
    """(p_S, F) of the chain with the pattern n and of the single round with the pattern N, from the closed-form
    weights; F is the fidelity with the state heralded by ideal detection."""
    a = np.asarray(a, dtype=float); n = np.asarray(n); N = int(n.sum()); a2 = float((a ** 2).sum())
    A1 = star(A00, [np.sqrt(a2)])
    T = ap.amplitudes(A1, None, (K0 + 1, N + extra + 1))            # T[:, K] = a^K chi_K / sqrt(K!)
    K = np.arange(N, N + extra + 1)
    norms = (np.abs(T[:, N:]) ** 2).sum(0)                          # a^(2K) <chi_K|chi_K> / K!
    overlaps = np.abs(T[:, N].conj() @ T[:, N:]) ** 2 / norms[0]
    Z = np.exp(-core.log_norm(A1.astype(complex)))
    out = []
    for eta, ln_prefactor in ((eta_chain, np.sum(2 * n * np.log(a) - gammaln(n + 1))), (eta_single, N * np.log(a2) - gammaln(N + 1))):
        # w_K |chi_K><chi_K| written with T: the factor K! / a^(2K) of |chi_K><chi_K| is included in ln_w
        ln_w = N * np.log(eta) + ln_prefactor + (K - N) * np.log((1 - eta) * a2) - gammaln(K - N + 1) + gammaln(K + 1) - K * np.log(a2) if eta < 1 \
            else np.where(K == N, ln_prefactor + gammaln(N + 1) - N * np.log(a2), -np.inf)
        w = np.exp(ln_w)
        out.append((float((w * norms).sum() * Z), float((w * overlaps).sum() / (w * norms).sum())))
    return out


if __name__ == "__main__":
    for k, r, p_paper in CASES:
        A = chain_matrix(k, r)
        c, t = np.cosh(XI), np.tanh(XI)
        A00, a = -np.tanh(r) / c ** (2 * k), np.array([t / c ** (k - j) for j in range(1, k + 1)])
        a1 = np.sqrt((a ** 2).sum())
        print(f"== k = {k} rounds, seed r = {r} ({ap.DB * r:.2f} dB), xi = {XI}")
        print(f"closed form of A against the circuit: largest deviation {np.abs(np.abs(A) - np.abs(star(A00, a))).max():.1e};"
              f" A_00 = {A00:.5f}, couplings a_j = {np.round(a, 4)}")
        A1 = star(A00, [a1])
        print(f"single round: a = {a1:.5f} = tanh(xi') with cosh(xi') = cosh(xi)^k (deviation {abs(a1 - np.sqrt(1 - c ** (-2 * k))):.1e}),"
              f" amplifier {ap.DB * np.arctanh(a1):.2f} dB; largest normal-mode squeezing: chain {ap.squeezings_dB(A)[0]:.2f} dB, single round {ap.squeezings_dB(A1)[0]:.2f} dB")
        p_chain, psi_chain = ap.heralded(A, None, [1] * k)
        p_single, psi_single = ap.heralded(A1, None, [k])
        L = min(len(psi_chain), len(psi_single))
        ratio = a1 ** (2 * k) / (factorial(k) * np.prod(a ** 2))
        print(f"ideal detection: p_S(chain) = {p_chain:.4e} (paper {p_paper:.3e}), p_S(single round, N = {k}) = {p_single:.4e},"
              f" ratio {p_single / p_chain:.2f} (closed form {ratio:.2f}), fidelity of the two heralded states {abs(np.vdot(psi_chain[:L], psi_single[:L])) ** 2:.10f}")
        p_equal, _ = ap.heralded(star(A00, np.full(k, a1 / np.sqrt(k))), None, [1] * k)
        print(f"chain with equal couplings a_j = a / sqrt(k) (the best damping of the k heralding modes at the same seed, since p_S is proportional"
              f" to prod_j a_j^2 at fixed sum_j a_j^2): p_S = {p_equal:.4e}, gain {p_equal / p_chain:.3f}; single round against it: {p_single / p_equal:.2f} = k^k / k! = {k ** k / factorial(k):.2f}")
        for eta in (0.98, 0.95, 0.90, 0.80):
            (pc, Fc), (ps, Fs) = mixtures(A00, a, [1] * k, eta, eta)
            print(f"  eta = {eta:.2f} in all detectors: chain p_S = {pc:.4e}, F = {Fc:.4f}; single round p_S = {ps:.4e}, F = {Fs:.4f}; ratio {ps / pc:.2f}")
        for eta_c, eta_s in ((0.95, 0.90), (0.95, 0.98), (0.90, 0.95)):
            (pc, Fc), (ps, Fs) = mixtures(A00, a, [1] * k, eta_c, eta_s)
            print(f"  eta = {eta_c:.2f} in the chain, {eta_s:.2f} in the single round: chain p_S = {pc:.4e}, F = {Fc:.4f}; single round p_S = {ps:.4e}, F = {Fs:.4f}; ratio {ps / pc:.2f}")
    # the closed-form weights against sums over all arriving photon numbers, for three rounds and unequal patterns
    print("== check of the closed-form mixtures against sums over the arriving photon numbers (k = 3, r = 0.35, xi = 0.5)")
    k, r, xi = 3, 0.35, 0.5
    c, t = np.cosh(xi), np.tanh(xi)
    A00, a = -np.tanh(r) / c ** (2 * k), np.array([t / c ** (k - j) for j in range(1, k + 1)])
    for n, eta in (((1, 1, 1), 0.9), ((2, 1, 3), 0.8)):
        N = sum(n)
        brute_chain = ap.LossyHerald(star(A00, a), None, n, extra=16, K0=80).evaluate(np.zeros(k), eta)
        brute_single = ap.LossyHerald(star(A00, [np.sqrt((a ** 2).sum())]), None, (N,), extra=48, K0=80).evaluate(np.zeros(1), eta)
        (pc, Fc), (ps, Fs) = mixtures(A00, a, n, eta, eta, extra=48, K0=80)
        ratio = (a ** 2).sum() ** N * np.prod([factorial(x) for x in n]) / (factorial(N) * np.prod(a ** (2 * np.array(n))))
        print(f"  pattern {n}, eta = {eta}: chain p_S = {pc:.6e} (sum {brute_chain[0]:.6e}), F = {Fc:.6f} (sum {brute_chain[1]:.6f});"
              f" single round p_S = {ps:.6e} (sum {brute_single[0]:.6e}), F = {Fs:.6f} (sum {brute_single[1]:.6f}); ratio {ps / pc:.4f} (closed form {ratio:.4f})")
