"""Checks of the statements of the paper that involve the coherent displacement.

Every state is built in a truncated Fock space from the Taylor series of the
exponential applied to the vacuum, independently of the closed forms of
`heralding_damping.py`, and the checks compare the closed forms with that
construction. The deviations of the checks 3 and 4 are limited by the Fock
cutoff, which the cutoff sequence of check 3 shows.

1. Appendix B: with a displacement, the normal-mode (Takagi) product form gains
   the term (U^dag beta)_i c_i^dag in the exponent of the ith factor.
2. Theorem 1: the pattern with one photon in heralding mode j has the
   amplitudes beta_j, with the signal in the vacuum, and A_0j + beta_0 beta_j,
   with one signal photon.
3. Appendix B: the single-mode squeezer that sets B_00 = 0 maps
   B_0j -> B_0j cosh r, B_jk -> B_jk + B_0j B_0k conj(B_00) cosh^2 r,
   b_0 -> b_0 cosh r and b_j -> b_j + B_0j conj(B_00) b_0 cosh^2 r,
   and leaves the herald statistics unchanged.
4. Equation (2): the norm of a displaced source.
5. Equation (11): the herald statistics of the damped displaced source are the
   exponential tilt of the weights W_k of the undamped source.
6. Appendix B: W_n > 0 for a displaced source.

Usage: python scripts/checks/displacement_checks.py   (2 s; output logs/displacement_checks.log)
"""
import numpy as np

rng = np.random.default_rng(20260924)


def adag(v, j, m1):
    """a_j^dag applied to a state tensor of m1 modes, truncated at its shape."""
    cutoff = v.shape[j]
    out = np.zeros_like(v)
    src = [slice(None)] * m1
    dst = [slice(None)] * m1
    src[j] = slice(0, cutoff - 1)
    dst[j] = slice(1, cutoff)
    shape = [1] * m1
    shape[j] = cutoff - 1
    out[tuple(dst)] = np.sqrt(np.arange(1, cutoff)).reshape(shape) * v[tuple(src)]
    return out


def ann(v, j, m1):
    """a_j applied to a state tensor of m1 modes."""
    cutoff = v.shape[j]
    out = np.zeros_like(v)
    src = [slice(None)] * m1
    dst = [slice(None)] * m1
    src[j] = slice(1, cutoff)
    dst[j] = slice(0, cutoff - 1)
    shape = [1] * m1
    shape[j] = cutoff - 1
    out[tuple(dst)] = np.sqrt(np.arange(1, cutoff)).reshape(shape) * v[tuple(src)]
    return out


def exp_on_vector(apply_gen, vec, tol=1e-18, maxterms=400):
    out, term = vec.copy(), vec.copy()
    for n in range(1, maxterms):
        term = apply_gen(term) / n
        out = out + term
        if np.linalg.norm(term) < tol * np.linalg.norm(out):
            break
    return out


def gaussian_state(A, beta, cutoff, U=None, sig=None):
    """exp(1/2 sum_jk a_j^dag A_jk a_k^dag + sum_j beta_j a_j^dag)|0>, truncated.

    With U and sig given, the normal-mode form of Appendix B is used instead,
    exp(sum_i [sigma_i c_i^dag2/2 + (U^dag beta)_i c_i^dag])|0> with
    c_i^dag = sum_j U_ji a_j^dag.
    """
    m1 = A.shape[0] if A is not None else U.shape[0]

    def gen(v):
        out = np.zeros_like(v)
        if U is None:
            for j in range(m1):
                for k in range(m1):
                    if A[j, k] != 0:
                        out += 0.5 * A[j, k] * adag(adag(v, k, m1), j, m1)
                if beta[j] != 0:
                    out += beta[j] * adag(v, j, m1)
        else:
            bt = U.conj().T @ beta
            for i in range(m1):
                ci = sum(U[j, i] * adag(v, j, m1) for j in range(m1))
                out += 0.5 * sig[i] * sum(U[j, i] * adag(ci, j, m1) for j in range(m1))
                out += bt[i] * ci
        return out

    vac = np.zeros([cutoff] * m1, dtype=complex)
    vac[(0,) * m1] = 1.0
    return exp_on_vector(gen, vac)


def squeeze_signal(xi, m1, vec):
    """S = exp[(conj(xi) a_0^2 - xi a_0^dag2)/2], so S a_0 S^dag = cosh r a_0 + e^{i phi} sinh r a_0^dag."""
    def gen(v):
        return 0.5 * (np.conj(xi) * ann(ann(v, 0, m1), 0, m1) - xi * adag(adag(v, 0, m1), 0, m1))
    return exp_on_vector(gen, vec)


def takagi(A):
    """A = U diag(sigma) U^T with U unitary and sigma >= 0."""
    d2, U = np.linalg.eigh(A @ A.conj().T)
    order = np.argsort(-d2)
    U, sig = U[:, order].astype(complex), np.sqrt(np.clip(d2[order], 0, None))
    for i in range(A.shape[0]):
        if sig[i] < 1e-12:
            continue
        j = int(np.argmax(np.abs(U[:, i])))
        U[:, i] *= np.sqrt((A @ U[:, i].conj())[j] / (sig[i] * U[j, i]))
    return U, sig


def log_norm(A, beta):
    """Equation (2)."""
    M = np.eye(A.shape[0]) - A @ A.conj().T
    return (np.real(beta.conj() @ np.linalg.solve(M, beta + A @ beta.conj()))
            - 0.5 * np.log(np.real(np.linalg.det(M))))


def amplitude(psi, pattern):
    return psi[tuple(pattern)]


def rel(x, y):
    return abs(x - y) / max(1.0, abs(y))


def report(name, worst, bound):
    print("%-58s %s %.0e" % (name, "below" if worst < bound else "ABOVE", bound))
    return worst < bound


def random_symmetric(m1, scale):
    X = rng.normal(size=(m1, m1)) + 1j * rng.normal(size=(m1, m1))
    A = 0.5 * (X + X.T)
    return A * (scale / np.linalg.norm(A, 2))


def random_B(m, signal_row=0.5, self_sq=0.15, coupling=0.15, loop=True):
    m1 = m + 1
    B = np.zeros((m1, m1), dtype=complex)
    for j in range(1, m1):
        B[0, j] = B[j, 0] = signal_row * (rng.normal() + 1j * rng.normal())
        if loop:
            B[j, j] = self_sq * (rng.normal() + 1j * rng.normal())
    for j in range(1, m1):
        for k in range(j + 1, m1):
            B[j, k] = B[k, j] = coupling * (rng.normal() + 1j * rng.normal())
    return B


ok = []

# 1. the normal-mode product form with displacement
worst = 0.0
for trial in range(20):
    m1 = 2 if trial % 2 == 0 else 3
    cutoff = 16 if m1 == 2 else 10
    A = random_symmetric(m1, 0.35)
    beta = 0.3 * (rng.normal(size=m1) + 1j * rng.normal(size=m1))
    U, sig = takagi(A)
    assert np.allclose(A @ U.conj(), U * sig, atol=1e-9)
    psi = gaussian_state(A, beta, cutoff)
    psi_nm = gaussian_state(A, beta, cutoff, U=U, sig=sig)
    worst = max(worst, np.linalg.norm(psi - psi_nm) / np.linalg.norm(psi))
ok.append(report("1 normal-mode product, 20 sources: deviation", worst, 1e-12))

# 2. the one-photon amplitudes of the proof of Theorem 1
worst = 0.0
for trial in range(20):
    m, cutoff = 2, 9
    m1 = m + 1
    B = random_B(m, signal_row=1.0, self_sq=0.3, coupling=0.3)
    Lam = np.diag(np.concatenate([[1.0], np.exp(rng.uniform(-3.5, -2.0, size=m) / 2)]))
    A, beta = Lam @ B @ Lam, Lam @ (0.3 * (rng.normal(size=m1) + 1j * rng.normal(size=m1)))
    if np.linalg.norm(A, 2) > 0.45:
        A = A * (0.45 / np.linalg.norm(A, 2))
    psi = gaussian_state(A, beta, cutoff)
    for j in range(1, m1):
        pat = [0] * m1
        pat[j] = 1
        worst = max(worst, rel(amplitude(psi, pat), beta[j]))
        pat[0] = 1
        worst = max(worst, rel(amplitude(psi, pat), A[0, j] + beta[0] * beta[j]))
ok.append(report("2 one-photon amplitudes, 20 sources: deviation", worst, 1e-12))

# 3. the squeezer that removes B_00, with displacement
def squeezed_reference(B, b):
    """The source B', b' of Appendix B."""
    m1 = B.shape[0]
    r, phi = np.arctanh(abs(B[0, 0])), np.angle(B[0, 0])
    ch = np.cosh(r)
    Bp, bp = np.array(B, complex), np.array(b, complex)
    Bp[0, 0] = 0.0
    for j in range(1, m1):
        Bp[0, j] = Bp[j, 0] = B[0, j] * ch
        bp[j] = b[j] + B[0, j] * np.conj(B[0, 0]) * b[0] * ch ** 2
    for j in range(1, m1):
        for k in range(1, m1):
            Bp[j, k] = B[j, k] + B[0, j] * B[0, k] * np.conj(B[0, 0]) * ch ** 2
    bp[0] = b[0] * ch
    return Bp, bp, r, phi


worst_state, worst_stat, used = 0.0, 0.0, 0
for trial in range(14):
    m = 2 if trial % 2 == 0 else 1
    m1 = m + 1
    cutoff = 14 if m == 2 else 30
    B = random_B(m, signal_row=0.8, self_sq=0.2, coupling=0.2)
    B[0, 0] = 0.25 * (rng.normal() + 1j * rng.normal())
    b = 0.3 * (rng.normal(size=m1) + 1j * rng.normal(size=m1))
    Lam = np.diag(np.concatenate([[1.0], np.exp(rng.uniform(-4.5, -3.0, size=m) / 2)]))
    scale = 0.35 / np.linalg.norm(Lam @ B @ Lam, 2)
    B, b = B * scale, b * scale
    if abs(B[0, 0]) >= 0.9:
        continue
    used += 1
    Bp, bp, r, phi = squeezed_reference(B, b)
    psi = gaussian_state(Lam @ B @ Lam, Lam @ b, cutoff)
    lhs = squeeze_signal(r * np.exp(1j * phi), m1, psi)
    rhs = gaussian_state(Lam @ Bp @ Lam, Lam @ bp, cutoff)
    lhs, rhs = lhs / np.linalg.norm(lhs), rhs / np.linalg.norm(rhs)
    ph = np.vdot(rhs.ravel(), lhs.ravel())
    worst_state = max(worst_state, np.linalg.norm(lhs - ph / abs(ph) * rhs))
    her = [(np.abs(v) ** 2).sum(axis=0) for v in (psi, rhs)]
    worst_stat = max(worst_stat, np.abs(her[0] / her[0].sum() - her[1] / her[1].sum()).max())
ok.append(used == 14)
ok.append(report("3 squeezer for B_00 = 0, 14 sources: state deviation", worst_state, 1e-3))
ok.append(report("  herald statistics of B and B', 14 sources: deviation", worst_stat, 1e-5))

rng3 = np.random.default_rng(7)
B = np.zeros((2, 2), complex)
B[0, 0] = 0.25 * (rng3.normal() + 1j * rng3.normal())
B[0, 1] = B[1, 0] = 0.8 * (rng3.normal() + 1j * rng3.normal())
B[1, 1] = 0.2 * (rng3.normal() + 1j * rng3.normal())
b = 0.3 * (rng3.normal(size=2) + 1j * rng3.normal(size=2))
Lam = np.diag([1.0, np.exp(-3.5 / 2)])
scale = 0.35 / np.linalg.norm(Lam @ B @ Lam, 2)
B, b = B * scale, b * scale
Bp, bp, r, phi = squeezed_reference(B, b)
for cutoff, bound in ((14, 1e-4), (20, 1e-6), (28, 1e-8), (40, 1e-12)):
    psi = gaussian_state(Lam @ B @ Lam, Lam @ b, cutoff)
    lhs = squeeze_signal(r * np.exp(1j * phi), 2, psi)
    rhs = gaussian_state(Lam @ Bp @ Lam, Lam @ bp, cutoff)
    lhs, rhs = lhs / np.linalg.norm(lhs), rhs / np.linalg.norm(rhs)
    ph = np.vdot(rhs.ravel(), lhs.ravel())
    dev = np.linalg.norm(lhs - ph / abs(ph) * rhs)
    ok.append(report("  one instance at the Fock cutoff %2d: deviation" % cutoff, dev, bound))

# 4. the displaced norm of Eq. (2)
worst = 0.0
for trial in range(16):
    m1 = 2 if trial % 2 == 0 else 3
    cutoff = 24 if m1 == 2 else 12
    A = random_symmetric(m1, 0.3)
    beta = 0.3 * (rng.normal(size=m1) + 1j * rng.normal(size=m1))
    psi = gaussian_state(A, beta, cutoff)
    worst = max(worst, rel(np.log(np.vdot(psi.ravel(), psi.ravel()).real), log_norm(A, beta)))
ok.append(report("4 displaced norm of Eq. (2), 16 sources: deviation", worst, 1e-5))

# 5 and 6. the exponential tilt and the weights of a displaced source
worst, smallest = 0.0, np.inf
for trial in range(10):
    m, cutoff = 2, 12
    m1 = m + 1
    B = random_B(m, signal_row=0.5, self_sq=0.15, coupling=0.15)
    B = B * (0.4 / np.linalg.norm(B, 2))
    b = 0.2 * (rng.normal(size=m1) + 1j * rng.normal(size=m1))
    W = (np.abs(gaussian_state(B, b, cutoff)) ** 2).sum(axis=0)
    smallest = min(smallest, W[1:5, 1:5].min())
    theta = rng.uniform(-1.5, -0.3, size=m)
    Lam = np.diag(np.concatenate([[1.0], np.exp(theta / 2)]))
    A, beta = Lam @ B @ Lam, Lam @ b
    psi = gaussian_state(A, beta, cutoff)
    P = (np.abs(psi) ** 2).sum(axis=0) / (np.abs(psi) ** 2).sum()
    kk = np.indices(P.shape)
    tilt = W * np.exp(sum(theta[j] * kk[j] for j in range(m)) - log_norm(A, beta))
    keep = P > 1e-9
    worst = max(worst, np.abs(P[keep] / tilt[keep] - 1).max())
ok.append(report("5 exponential tilt of Eq. (11), 10 sources: deviation", worst, 1e-8))
print("%-58s %s" % ("6 weights of a displaced source, patterns up to (4,4):",
                    "positive" if smallest > 0 else "NOT POSITIVE"))
ok.append(smallest > 0)

print()
print("all checks passed" if all(ok) else "SOME CHECKS FAILED")
raise SystemExit(0 if all(ok) else 1)
