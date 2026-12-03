"""
Maximization of the heralding probability over the damping parameters.

Reference implementation for V. Kuchar and J. Fiurasek, "Efficient maximization of the heralding probability
of non-Gaussian state preparation", arXiv:2611.36011 (2026).

Setting
-------
A pure Gaussian state of m + 1 modes (mode 0 is the signal, modes 1..m are the
heralding modes, detected by ideal photon-number-resolving detectors),

    |G~> = exp( 1/2 sum_jk a_j^dag A_jk a_k^dag + sum_j beta_j a_j^dag ) |0>,

is damped: the functions below take a complex symmetric matrix A0 (and a displacement b0) and use

    A = Lam A0 Lam,   beta = Lam b0,   Lam = diag(1, exp(theta_1/2), ..., exp(theta_m/2)),

so theta_j = ln X_j are logarithmic damping parameters.  In the paper A0 = B of Fiurasek,
Quantum Sci. Technol. 11, 035074 (2026) (B_00 = 0, B_0j = 1, B_jj = s_j, B_jk = nu_jk), which need
not be normalizable itself; then the X_j are the damping parameters of that paper.  Any other
choice of A0 of the form Lam_c B Lam_c only shifts theta.

The heralding probability of the pattern n = (n_1, ..., n_m) is, up to the factor W_n
independent of theta (the carrier of the exponential family),

    ln p_S(theta) = n . theta - ln <G~|G~>,

and on the admissible set Omega = {theta : sigma_max(A) < 1}

    grad ln p_S = n - <n_hat>,        hess ln p_S = -Sigma,

with <n_hat> and Sigma the mean photon numbers and the photon-number covariance
matrix of the heralding modes in the damped state.  ln p_S is strictly concave and
Omega is convex; for sources of the form of B above the maximum exists if and only if
every n_j >= 1, and it is the unique point with <n_hat_j> = n_j.
"""

from __future__ import annotations
import numpy as np

__all__ = ["eq2_matrix", "damped_matrix", "reference_generator", "sigma_max", "admissible",
           "takagi", "log_norm", "coherent_amplitude", "mean_photon_numbers", "photon_covariance",
           "log_pS", "gradient", "hessian", "diagonal_start", "newton", "maximize",
           "maximize_capped"]


# ------------------------------------------------------------------ matrices

def eq2_matrix(s, nu=None):
    """B of the form of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026):
    B_00 = 0, B_0j = 1, B_jj = s_j, B_jk = nu_jk (Eq. (7) of the paper).

    `nu` is an (m, m) array (only j != k entries are used) or a dict {(j, k): value}
    with 0-based heralding-mode indices.
    """
    s = np.asarray(s, dtype=complex)
    m = len(s)
    B = np.zeros((m + 1, m + 1), dtype=complex)
    B[0, 1:] = 1.0
    B[1:, 0] = 1.0
    B[np.arange(1, m + 1), np.arange(1, m + 1)] = s
    if nu is not None:
        if isinstance(nu, dict):
            for (j, k), v in nu.items():
                B[j + 1, k + 1] = v
                B[k + 1, j + 1] = v
        else:
            nu = np.asarray(nu, dtype=complex)
            for j in range(m):
                for k in range(j + 1, m):
                    B[j + 1, k + 1] = nu[j, k]
                    B[k + 1, j + 1] = nu[j, k]
    return B


def damped_matrix(A0, theta, b0=None):
    """A = Lam A0 Lam and beta = Lam b0 for the logarithmic damping theta."""
    theta = np.asarray(theta, dtype=float)
    lam = np.concatenate(([1.0], np.exp(theta / 2.0)))
    A = lam[:, None] * np.asarray(A0) * lam[None, :]
    beta = None if b0 is None else lam * np.asarray(b0)
    return A, beta


def reference_generator(B, target=0.5):
    """A0 = Lam_c B Lam_c with a common damping theta_j = c of all heralding modes chosen such
    that sigma_max(A0) = target; returns (A0, c).  theta = 0 relative to A0 is the diagonal start."""
    c = diagonal_start(B, target=target)[0] if B.shape[0] > 1 else 0.0
    A0, _ = damped_matrix(B, np.full(B.shape[0] - 1, c))
    return A0, c


def sigma_max(A):
    return float(np.linalg.svd(A, compute_uv=False)[0])


def takagi(A):
    """Takagi factorization A = U diag(s) U^T of a complex symmetric matrix (nondegenerate s)."""
    U, s, Vh = np.linalg.svd(A)
    Z = U.conj().T @ A @ U.conj()
    U = U * np.exp(0.5j * np.angle(np.diag(Z)))
    return U, s


def admissible(A0, theta, cap=1.0):
    """True if theta lies in Omega (cap = 1) or in the squeezing-bounded set (cap = mu)."""
    theta = np.asarray(theta, dtype=float)
    if not np.all(np.isfinite(theta)) or np.max(theta) > 700:
        return False
    A, _ = damped_matrix(A0, theta)
    if not np.all(np.isfinite(A)):
        return False
    try:
        return sigma_max(A) < cap
    except np.linalg.LinAlgError:
        return False


# --------------------------------------------------------- Gaussian formulas

def log_norm(A, beta=None):
    """ln <G~|G~>; +inf outside the physical region."""
    W = np.eye(A.shape[0]) - A @ A.conj().T                    # I - A A^dag
    ev = np.linalg.eigvalsh((W + W.conj().T) / 2)
    if ev.min() <= 0 or not np.all(np.isfinite(ev)):
        return np.inf
    val = -0.5 * float(np.sum(np.log(ev)))
    if beta is not None:
        val += float(np.real(beta.conj() @ np.linalg.solve(W, beta + A @ beta.conj())))
    return val


def _moments(A):
    """C_jk = <a_j^dag a_k>, M_jk = <a_j a_k> of the undisplaced state."""
    R = np.linalg.inv(np.eye(A.shape[0]) - A.conj() @ A)       # (I - A^dag A)^{-1}, A symmetric
    return R - np.eye(A.shape[0]), A @ R


def coherent_amplitude(A, beta):
    """alpha_j = <a_j> = [(I - A A^dag)^{-1} (beta + A beta^*)]_j."""
    W = np.eye(A.shape[0]) - A @ A.conj()
    return np.linalg.solve(W, beta + A @ beta.conj())


def mean_photon_numbers(A, beta=None):
    C, _ = _moments(A)
    means = np.real(np.diag(C))
    if beta is not None:
        means = means + np.abs(coherent_amplitude(A, beta)) ** 2
    return means


def photon_covariance(A, beta=None):
    """Cov(n_j, n_k), including the displaced case."""
    C, M = _moments(A)
    cov = np.abs(M) ** 2 + np.abs(C) ** 2 + np.diag(np.real(np.diag(C)))
    if beta is not None:
        al = coherent_amplitude(A, beta)
        cov = (cov + np.diag(np.abs(al) ** 2)
               + 2 * np.real(np.outer(al, al.conj()) * C + np.outer(al.conj(), al.conj()) * M))
    return cov


# ---------------------------------------------------------------- objective

def log_pS(A0, n, theta, b0=None):
    """ln p_S up to a theta-independent constant; -inf outside Omega."""
    A, beta = damped_matrix(A0, theta, b0)
    ln = log_norm(A, beta)
    if not np.isfinite(ln):
        return -np.inf
    return float(np.dot(n, theta)) - ln


def gradient(A0, n, theta, b0=None):
    A, beta = damped_matrix(A0, theta, b0)
    return np.asarray(n, float) - mean_photon_numbers(A, beta)[1:]


def hessian(A0, n, theta, b0=None):
    A, beta = damped_matrix(A0, theta, b0)
    return -photon_covariance(A, beta)[1:, 1:]


# ------------------------------------------------------------------- solvers

def diagonal_start(A0, target=0.5, cap=1.0, tol=1e-4):
    """The point theta = c (1, ..., 1) at which sigma_max(A) = target * cap, by bisection in c to the
    tolerance tol (about 20 singular-value decompositions; the start need not be accurate, only admissible)."""
    m = A0.shape[0] - 1
    lo, hi = -80.0, 80.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if admissible(A0, np.full(m, mid), cap=target * cap):
            lo = mid
        else:
            hi = mid
    return np.full(m, lo)


def newton(A0, n, b0=None, theta0=None, tol=1e-12, maxiter=500, armijo=1e-4,
           max_step=10.0, polish_steps=3, callback=None):
    """Damped Newton method for ln p_S on Omega.

    Step:      Delta = Sigma^{-1} (n - <n_hat>)            (Newton direction)
    Decrement: lambda^2 = (n - <n_hat>)^T Sigma^{-1} (n - <n_hat>); lambda^2 / 2 is the
               increase of ln p_S predicted by the quadratic model at theta.
    Line search: backtracking t = 1, 1/2, 1/4, ... on the step capped at max_step (max-norm);
               the trial point must lie in Omega and satisfy the Armijo condition
               ln p_S(theta + t Delta) >= ln p_S(theta) + armijo * t * lambda^2 - noise,
               where noise = 64 eps (|n.theta| + |ln p_S| + 1) is the rounding error of ln p_S.
    Stop:      lambda^2 / 2 < tol.  If the line search accepts no step length (the Armijo increase is below the
               rounding error), the run stops and counts as converged if lambda^2 / 2 < 1e-8.  Up to `polish_steps` further full Newton steps are then
               taken while they stay in Omega and reduce max_j |n_j - <n_hat_j>|; near the
               optimum ln p_S itself no longer resolves the increase in double precision,
               the mean photon numbers still do.

    Returns theta and a dict: iterations (Newton steps before the stopping test was met),
    converged, decrement2, residual = max_j |n_j - <n_hat_j>|, value = ln p_S (up to the
    theta-independent constant), polish (number of polishing steps taken).
    """
    n = np.asarray(n, dtype=float)
    theta = diagonal_start(A0) if theta0 is None else np.array(theta0, dtype=float)
    if not admissible(A0, theta):
        raise ValueError("starting point outside Omega")

    def residual(th):
        A, beta = damped_matrix(A0, th, b0)
        return float(np.max(np.abs(n - mean_photon_numbers(A, beta)[1:])))

    val = log_pS(A0, n, theta, b0)
    info = dict(iterations=0, converged=False, decrement2=np.inf, polish=0, stalled=False)
    for it in range(maxiter + 1):
        g = gradient(A0, n, theta, b0)
        S = -hessian(A0, n, theta, b0)
        try:
            step = np.linalg.solve(S, g)
        except np.linalg.LinAlgError:
            step = g
        dec2 = float(g @ step)
        info["decrement2"] = dec2
        info["iterations"] = it
        if dec2 / 2 < tol:
            info["converged"] = True
            break
        if it == maxiter:
            break
        smax_step = np.max(np.abs(step))
        t = min(1.0, max_step / smax_step) if smax_step > 0 else 1.0
        # ln p_S = n.theta - ln<G~|G~> is a difference of large numbers for large patterns;
        # increases below its rounding error are not resolved and count as zero
        noise = 64 * np.finfo(float).eps * (abs(float(np.dot(n, theta))) + abs(val) + 1.0)
        accepted = False
        for _ in range(100):
            trial = theta + t * step
            if admissible(A0, trial):
                v2 = log_pS(A0, n, trial, b0)
                if np.isfinite(v2) and v2 >= val + armijo * t * dec2 - noise:
                    theta, val, accepted = trial, v2, True
                    if callback is not None:
                        callback(theta)
                    break
            t *= 0.5
        if not accepted:
            # double precision cannot resolve the Armijo increase any more
            info["stalled"] = True
            info["converged"] = dec2 / 2 < 1e-8
            break
    # polishing: full Newton steps judged by the residual of the mean-matching condition
    res = residual(theta)
    for _ in range(polish_steps):
        g = gradient(A0, n, theta, b0)
        step = np.linalg.solve(-hessian(A0, n, theta, b0), g)
        trial = theta + step
        if not admissible(A0, trial):
            break
        r2 = residual(trial)
        if not r2 < res:
            break
        theta, res = trial, r2
        info["polish"] += 1
    info["residual"] = res
    info["value"] = log_pS(A0, n, theta, b0)
    return theta, info


def maximize(A0, n, b0=None, theta0=None, tol=1e-12, maxiter=500, continuation=True,
             n_cap=16.0, factor=4.0, **kw):
    """Newton's method with continuation in the size of the pattern.

    If max_j n_j > n_cap, the patterns n / factor^k, ..., n / factor, n are solved in turn, with k
    the smallest integer for which max_j n_j / factor^k <= n_cap, each stage started from the
    optimum of the previous one (the first from theta0 or the diagonal start).  Continuation keeps
    the iterates near the path of optima, whereas a single Newton run from a distant start can
    overshoot towards the boundary of Omega and then creep along it for large patterns.
    Returns theta*, ln p_S(theta*) (up to the theta-independent constant) and the info dict of the
    last stage with iterations_total (Newton steps summed over all stages) and stages.
    """
    n = np.asarray(n, dtype=float)
    k = 0
    if continuation and n.max() > n_cap:
        k = int(np.ceil(np.log(n.max() / n_cap) / np.log(factor) - 1e-12))
    theta = theta0
    total = 0
    for j in range(k, -1, -1):
        theta, info = newton(A0, n / factor ** j, b0=b0, theta0=theta, tol=tol, maxiter=maxiter, **kw)
        total += info["iterations"]
        if not info["converged"]:
            break
    info["iterations_total"] = total
    info["stages"] = k + 1
    return theta, info["value"], info


def maximize_capped(A0, n, mu, theta0=None, t0=1.0, factor=10.0, gap=1e-8, tol=1e-12,
                    maxiter=100, armijo=1e-4, t_max=1e9):
    """Maximize ln p_S subject to sigma_max(A) <= mu (0 < mu < 1), zero displacement.

    Barrier method.  sigma_max(Lam A0 Lam) <= mu is sigma_max(Lam (A0/mu) Lam) <= 1, the
    closure of Omega for the reference A0/mu, and

        ln det(mu^2 I - A A^dag) = const - 2 ln <G~|G~>_{A0/mu}(theta)

    is a concave barrier for it.  For t = t0, t0*factor, ... the function
    t ln p_S + ln det(mu^2 I - A A^dag) is maximized by damped Newton (gradient
    t (n - <n>_A) - 2 <n>_{A/mu}, Hessian -(t Sigma_A + 2 Sigma_{A/mu})), each stage started
    at the previous maximizer and stopped when half its squared Newton decrement is below
    tol * t, until (m + 1) / t < gap or t reaches t_max; (m + 1) / t bounds the suboptimality in
    ln p_S of the exact centers (the log-det barrier of (m + 1) singular values has parameter m + 1).
    Beyond t ~ 1e9 the slack mu^2 - sigma_1^2 reaches the rounding error and Newton stalls, hence t_max.
    """
    n = np.asarray(n, dtype=float)
    m = len(n)
    A0mu = np.asarray(A0) / mu
    theta = diagonal_start(A0, target=0.5, cap=mu) if theta0 is None else np.array(theta0, float)
    if not admissible(A0mu, theta):
        raise ValueError("starting point violates the squeezing bound")

    def phi(th, t):
        a = log_pS(A0, n, th)
        ln = log_norm(damped_matrix(A0mu, th)[0])
        if not (np.isfinite(a) and np.isfinite(ln)):
            return -np.inf
        return t * a - 2.0 * ln

    def grad_hess(th, t):
        A = damped_matrix(A0, th)[0]
        Am = damped_matrix(A0mu, th)[0]
        g = t * (n - mean_photon_numbers(A)[1:]) - 2.0 * mean_photon_numbers(Am)[1:]
        S = t * photon_covariance(A)[1:, 1:] + 2.0 * photon_covariance(Am)[1:, 1:]
        return g, S

    t = t0
    total = stages = 0
    while True:
        stages += 1
        val = phi(theta, t)
        for it in range(maxiter):
            g, S = grad_hess(theta, t)
            step = np.linalg.solve(S, g)
            dec2 = float(g @ step)
            if dec2 / 2 < tol * t:
                break
            s = 1.0
            accepted = False
            for _ in range(100):
                trial = theta + s * step
                if admissible(A0mu, trial):
                    v2 = phi(trial, t)
                    if np.isfinite(v2) and v2 >= val + armijo * s * dec2:
                        theta, val, accepted = trial, v2, True
                        break
                s *= 0.5
            total += 1
            if not accepted:
                break
        if (m + 1) / t < gap or t >= t_max:
            break
        t *= factor
    A = damped_matrix(A0, theta)[0]
    return theta, dict(newton_iterations=total, stages=stages, sigma_max=sigma_max(A),
                       means=mean_photon_numbers(A)[1:], t=t)


# ------------------------------------------------------------------ self-test

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("eq2_matrix sources, complex s_j and nu_jk: iterations and residual")
    for m in (1, 2, 3, 5, 10, 20):
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
        nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
        B = eq2_matrix(s, nu)
        n = rng.integers(1, 10, size=m)
        th, v, info = maximize(B, n)
        print(f"  m={m:2d}  iterations={info['iterations_total']:3d}  residual={info['residual']:.1e}")
    lam = 0.3
    print("m = 1 against (n+1)(1-s0^2) y^2 - (2n+1) y + n = 0")
    for (nn, s0) in [(1, 0.0), (5, 0.4), (8, 1.7), (20, 2.5)]:
        B = np.array([[0, lam], [lam, s0 * lam ** 2]], dtype=complex)
        a, bb, c = (nn + 1) * (1 - s0 ** 2), -(2 * nn + 1), nn
        roots = [-c / bb] if abs(a) < 1e-14 else [(-bb - np.sqrt(bb * bb - 4 * a * c)) / (2 * a),
                                                   (-bb + np.sqrt(bb * bb - 4 * a * c)) / (2 * a)]
        y = [r for r in roots if 0 < r < 1 / (1 + s0)][0]
        th, v, info = maximize(B, [nn])
        print(f"  n={nn:2d} s0={s0:3.1f}: y_closed={y:.12f}  y_newton={np.exp(th[0]) * lam ** 2:.12f}")
