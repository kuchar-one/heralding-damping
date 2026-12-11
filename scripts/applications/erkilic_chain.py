"""Iterated amplifier scheme of Erkilic et al., npj Quantum Inf. 12, 157 (2026): the damping optimum within the scheme
(applications to published schemes for the journal version; not in arXiv:2611.36011v1).

A squeezed vacuum (seed, squeezing parameter r) passes k optical parametric amplifiers in turn, and the idler of each
amplifier is heralded on one photon.  In the reference all amplifiers have the same gain parameter xi (their
kappa = 2 xi = 0.7082).  With the gain parameters xi_1, ..., xi_k the source is directly coupled without squeezing or
coupling of the heralding modes,
    A_00 = -tanh(r) / prod_l cosh(xi_l)^2,   a_j = A_0j = tanh(xi_j) / prod_{l>j} cosh(xi_l),   A_jl = 0,
with a^2 = sum_j a_j^2 = 1 - 1 / prod_l cosh(xi_l)^2.  The heralded state depends only on A_00 and on the number N of
detected photons.  Damping multiplies a_j by exp(theta_j / 2) and leaves A_00 unchanged, and every normalizable damped
source (a^2 < 1 - |A_00|) is again a chain: its gains follow from tanh(xi_j) = a_j prod_{l>j} cosh(xi_l), from the last
amplifier to the first, and its seed from tanh(r) = |A_00| / (1 - a^2).  The damping optimum is therefore a re-tuning
of the amplifier gains and of the seed, with one photon per round as in the reference.

The singular values of A depend on the couplings only through a^2, and p_S is proportional to prod_j a_j^(2 n_j) at
fixed a^2.  At the squeezing of the design the best chain with one photon per round therefore has equal couplings
a_j^2 = a^2 / k, the same seed, and gains that decrease along the chain; the gain is (a^2 / k)^k / prod_j a_j^2.  More
squeezing allows a larger a^2, up to the unbounded optimum, where every idler delivers one photon on average.
With detectors of the same efficiency eta the unnormalized heralded state is sum_K w_K |chi_K><chi_K| with
|chi_K> = (a_0^dag)^K exp(A_00 a_0^dag^2 / 2)|0> and
    w_K = eta^N prod_j (a_j^(2 n_j) / n_j!) [(1 - eta) a^2]^(K-N) / (K-N)!,
so that chains with the same a^2 herald the same mixed state and the gain at fixed squeezing holds at every eta.

The script reproduces the two probabilities of the reference, gives the re-tuned chains at the squeezing of the
design, at a bound of 12 dB and without a bound, checks the closed forms against the circuit and against sums over
all arriving photon numbers, and stores the gain against the squeezing bound in data/applications_erkilic_chain.json
(drawn by fig_applications.py)."""
import numpy as np
from scipy.special import gammaln
from heralding_damping import core
from heralding_damping import applications as ap
from heralding_damping.data_io import write_json

XI = 0.7082 / 2
CASES = [(6, 0.2680, 1.552e-4), (7, 0.3060, 5.520e-5)]     # rounds k, seed r, heralding probability stated in the paper


def chain_matrix(k, r, xi=XI):
    """A of the chain from its circuit: seed squeezer on mode 0, then amplifiers on the modes (0, j), j = 1, ..., k,
    with the gain parameter xi (one number, or one per amplifier)."""
    xi = np.broadcast_to(np.asarray(xi, dtype=float), (k,))
    S = ap.embed(ap.squeezer(r), [0], k + 1)
    for j in range(1, k + 1):
        S = ap.embed(ap.two_mode_squeezer(xi[j - 1]), [0, j], k + 1) @ S
    return ap.source_from_circuit(S, 0, range(1, k + 1))[0]


def star(A00, a):
    A = np.zeros((len(a) + 1, len(a) + 1)); A[0, 0] = A00; A[0, 1:] = A[1:, 0] = a
    return A


def couplings(k, r, xi=XI):
    """(A_00, a) of the chain in closed form."""
    xi = np.broadcast_to(np.asarray(xi, dtype=float), (k,))
    c = np.cosh(xi)
    a = np.array([np.tanh(xi[j]) / np.prod(c[j + 1:]) for j in range(k)])
    return -np.tanh(r) / np.prod(c) ** 2, a


def chain_parameters(A00, a):
    """Seed r and gain parameters xi_j of the chain with the given A_00 and couplings a_j (a^2 < 1 - |A_00|)."""
    a = np.abs(np.asarray(a, dtype=float)); k = len(a)
    xi = np.zeros(k); prod = 1.0
    for j in range(k - 1, -1, -1):
        xi[j] = np.arctanh(a[j] * prod)
        prod *= np.cosh(xi[j])
    return float(np.arctanh(abs(A00) * prod ** 2)), xi


def mixture(A00, a, n, eta, extra=40, K0=200):
    """(p_S, F) of the chain with the pattern n and detectors of efficiency eta, from the closed-form weights; F is
    the fidelity with the state heralded by ideal detection."""
    a = np.asarray(a, dtype=float); n = np.asarray(n); N = int(n.sum()); a2 = float((a ** 2).sum())
    A1 = star(A00, [np.sqrt(a2)])
    T = ap.amplitudes(A1, None, (K0 + 1, N + extra + 1))            # T[:, K] = a^K chi_K / sqrt(K!)
    K = np.arange(N, N + extra + 1)
    norms = (np.abs(T[:, N:]) ** 2).sum(0)                          # a^(2K) <chi_K|chi_K> / K!
    overlaps = np.abs(T[:, N].conj() @ T[:, N:]) ** 2 / norms[0]
    Z = np.exp(-core.log_norm(A1.astype(complex)))
    ln_prefactor = np.sum(2 * n * np.log(a) - gammaln(n + 1))
    # w_K |chi_K><chi_K| written with T: the factor K! / a^(2K) of |chi_K><chi_K| is included in ln_w
    ln_w = N * np.log(eta) + ln_prefactor + (K - N) * np.log((1 - eta) * a2) - gammaln(K - N + 1) + gammaln(K + 1) - K * np.log(a2) if eta < 1 \
        else np.where(K == N, ln_prefactor + gammaln(N + 1) - N * np.log(a2), -np.inf)
    w = np.exp(ln_w)
    return float((w * norms).sum() * Z), float((w * overlaps).sum() / (w * norms).sum())


def curve(A, n, top_dB, step=0.1):
    """Gain of the bounded damping optimum over the design against the squeezing bound, at the squeezing of the
    design and then on multiples of step up to top_dB, and the bound from which the unbounded optimum is admissible."""
    A = A.astype(complex)
    own = float(ap.squeezings_dB(A)[0])
    free = float(ap.squeezings_dB(core.damped_matrix(A, ap.optimum(A, n))[0])[0])
    first = np.ceil(own / step - 1e-9) * step
    bounds = np.round(np.concatenate([[own], np.arange(first + (step if first - own < 1e-9 else 0), top_dB + 0.5 * step, step)]), 10)
    gains = [float(ap.gain(A, n, ap.optimum(A, n, bound_dB=b))) for b in bounds]
    return dict(n=list(n), design_dB=round(own, 10), unbounded_dB=free, bound_dB=bounds.tolist(), gain=gains)


if __name__ == "__main__":
    out = {}
    for k, r, p_paper in CASES:
        n = [1] * k
        A = chain_matrix(k, r)
        A00, a = couplings(k, r)
        a2 = float((a ** 2).sum())
        own = float(ap.squeezings_dB(A)[0])
        p0, psi0 = ap.heralded(A, None, n)
        print(f"== k = {k} rounds, seed r = {r} ({ap.DB * r:.2f} dB), xi = {XI}")
        print(f"closed form of A against the circuit: largest deviation {np.abs(np.abs(A) - np.abs(star(A00, a))).max():.1e};"
              f" A_00 = {A00:.5f}, couplings a_j = {np.round(a, 4)}, a^2 = {a2:.5f}")
        print(f"published chain: p_S = {p0:.4e} (paper {p_paper:.3e}), largest normal-mode squeezing {own:.2f} dB,"
              f" mean photon numbers of the idlers {np.round(core.mean_photon_numbers(A.astype(complex))[1:].real, 3)} (sum {core.mean_photon_numbers(A.astype(complex))[1:].real.sum():.3f})")
        for label, bound in (("squeezing of the design", own), ("bound of 12 dB", 12.0), ("no bound", None)):
            theta = ap.optimum(A, n, bound_dB=bound)
            Ad = core.damped_matrix(A.astype(complex), theta)[0]
            r_new, xi_new = chain_parameters(Ad[0, 0].real, np.abs(Ad[0, 1:]))
            Ac = chain_matrix(k, r_new, xi_new)                                 # the damped source rebuilt as a chain
            p, psi = ap.heralded(Ac, None, n)
            L = min(len(psi), len(psi0))
            assert np.abs(np.abs(Ac) - np.abs(Ad)).max() < 1e-10 and abs(abs(np.vdot(psi0[:L], psi[:L])) ** 2 - 1) < 1e-8
            assert np.isclose(p / p0, ap.gain(A, n, theta), rtol=1e-8)
            print(f"{label}: p_S = {p:.4e}, gain {p / p0:.3f}, {ap.squeezings_dB(Ac)[0]:.2f} dB, mean photon numbers sum {core.mean_photon_numbers(Ad)[1:].real.sum():.3f};"
                  f" chain with seed r = {r_new:.4f} ({ap.DB * r_new:.2f} dB) and xi_j = {np.round(xi_new, 4)}")
            if bound == own:                                                    # equal couplings at the same a^2 and the same seed
                closed = (a2 / k) ** k / np.prod(a ** 2)
                assert np.allclose(np.abs(Ad[0, 1:]), np.sqrt(a2 / k), rtol=1e-6) and np.isclose(p / p0, closed, rtol=1e-6) and np.isclose(r_new, r, rtol=1e-6)
                print(f"  = equal couplings a_j = a / sqrt(k) = {np.sqrt(a2 / k):.4f} at the same seed; closed form of the gain (a^2 / k)^k / prod_j a_j^2 = {closed:.4f}")
                a_eq = np.full(k, np.sqrt(a2 / k))
                for eta in (0.98, 0.95, 0.90, 0.80):
                    (pc, Fc), (pe, Fe) = mixture(A00, a, n, eta), mixture(A00, a_eq, n, eta)
                    assert np.isclose(Fc, Fe, rtol=1e-10)
                    print(f"  eta = {eta:.2f} in all detectors: published chain p_S = {pc:.4e}, F = {Fc:.4f}; re-tuned chain p_S = {pe:.4e}, F = {Fe:.4f}; gain {pe / pc:.4f}")
        out[str(k)] = curve(A, n, 18.0)
    for c in out.values():                                   # the gain grows with the bound and saturates at the unbounded optimum
        assert np.all(np.diff(c["gain"]) > -1e-9) and abs(c["gain"][-1] / max(c["gain"]) - 1) < 1e-9
    write_json(out, "data/applications_erkilic_chain.json", indent=1)
    # the closed-form weights against sums over all arriving photon numbers, for three rounds and unequal gains and patterns
    print("== check of the closed-form mixture against sums over the arriving photon numbers (k = 3, r = 0.35, xi = (0.5, 0.4, 0.3))")
    k, r, xi = 3, 0.35, (0.5, 0.4, 0.3)
    A00, a = couplings(k, r, xi)
    assert np.abs(np.abs(chain_matrix(k, r, xi)) - np.abs(star(A00, a))).max() < 1e-13
    for n, eta in (((1, 1, 1), 0.9), ((2, 1, 3), 0.8)):
        brute = ap.LossyHerald(star(A00, a), None, n, extra=16, K0=80).evaluate(np.zeros(k), eta)
        pc, Fc = mixture(A00, a, n, eta, extra=48, K0=80)
        print(f"  pattern {n}, eta = {eta}: p_S = {pc:.6e} (sum {brute[0]:.6e}), F = {Fc:.6f} (sum {brute[1]:.6f})")
