"""Existence of the maximum and the supremum without direct coupling (Suppl. Sec. S6): the chain 0-1-2-3 without
displacement, with B_01 = 1, B_12 = 0.7 and B_23 = 1.3 the only nonzero entries of B.

1. The support of the herald statistics is {k : k_3 <= k_2 <= k_1 + k_3} (checked on the box 0 <= k_j <= 4), and the
   pattern k heralds the Fock state |k_1 - k_2 + k_3> (exact amplitudes, weights.py).
2. For the pattern (3, 2, 1) inside this cone, Newton's method converges to the unique maximum.
3. The pattern (3, 2, 2) lies on the face k_2 = k_3, exposed by ell = (0, 1, -1).  The maximum of p_S over the other
   two directions at fixed theta_3 - theta_2 = d increases towards the supremum
   n_1^n_1 c^c / [(n_1 + 1)^(n_1 + 1) (c + 1)^(c + 1)] = 1/64 (n_1 = 3, c = 2), the maximum for the limit source, a
   two-mode squeezed vacuum of modes 0 and 1 times one of modes 2 and 3, and is not attained.  Newton's method drifts
   along -ell.  Leaving modes 2 and 3 out raises the heralding probability of |3> to 3^3/4^4 = 27/256.
Output: chain_supremum.log."""
import math
import numpy as np

from heralding_damping import newton, gradient, hessian, log_pS, damped_matrix, sigma_max, admissible
from heralding_damping.weights import weight, log_weight

B = np.zeros((4, 4), complex)
B[0, 1] = B[1, 0] = 1.0
B[1, 2] = B[2, 1] = 0.7
B[2, 3] = B[3, 2] = 1.3

# 1. support and heralded states
bad = 0
for k in np.ndindex(5, 5, 5):
    w, probs = weight(B, None, k)
    inside = k[2] <= k[1] <= k[0] + k[2]
    nz = [k0 for k0, p in enumerate(probs) if p > 1e-12 * max(1.0, w)]
    ok = (w > 0) == inside and (not inside or nz == [k[0] - k[1] + k[2]])
    bad += not ok
print(f"support on the box 0..4: W_k > 0 exactly for k3 <= k2 <= k1 + k3, heralding |k1 - k2 + k3>: "
      f"{'yes' if bad == 0 else f'{bad} exceptions'}")

# 2. a pattern inside the cone
n = np.array([3.0, 2.0, 1.0])
th, info = newton(B, n)
lnp = log_weight(B, None, (3, 2, 1)) + info["value"]
ev = np.linalg.eigvalsh(-hessian(B, n, th))
print(f"pattern (3,2,1): converged = {info['converged']} after {info['iterations']} steps, theta* = {np.round(th, 6)}, "
      f"p_S^max = {math.exp(lnp):.6e}, residual {info['residual']:.1e}, smallest eigenvalue of Sigma {ev[0]:.3f}")

# 3. a pattern on the face k2 = k3
n = np.array([3.0, 2.0, 2.0])
lnW = log_weight(B, None, (3, 2, 2))
sup = 3 ** 3 * 2 ** 2 / (4 ** 4 * 3 ** 3)
print(f"pattern (3,2,2): supremum 1/64 = {sup:.6f}; leaving modes 2 and 3 out gives 27/256 = {27 / 256:.6f}")
J = np.array([[1.0, 0.0], [0.0, 0.5], [0.0, 0.5]])


def restricted_max(d):
    """Maximum of ln p_S over theta = (x0, (x1 - d)/2, (x1 + d)/2): Newton's method in x with backtracking."""
    def theta(x):
        return np.array([x[0], (x[1] - d) / 2, (x[1] + d) / 2])
    x = np.array([-4.0, -4.0])
    while not admissible(B, theta(x)):
        x -= 1.0
    val = log_pS(B, n, theta(x))
    for _ in range(200):
        g = J.T @ gradient(B, n, theta(x))
        H = J.T @ hessian(B, n, theta(x)) @ J
        step = np.linalg.solve(-H, g)
        dec2 = g @ step
        if dec2 / 2 < 1e-14:
            break
        t = 1.0
        while True:
            trial = x + t * step
            v2 = log_pS(B, n, theta(trial)) if admissible(B, theta(trial)) else -np.inf
            if v2 >= val + 1e-4 * t * dec2 or t < 1e-12:
                break
            t /= 2
        x, val = trial, v2
    return math.exp(lnW + val), theta(x)


for d in (0, 2, 4, 8, 16, 32):
    p, t = restricted_max(d)
    A = damped_matrix(B, t)[0]
    print(f"  theta_3 - theta_2 = {d:2d}: max p_S = {p:.10f}, gap to the supremum {sup - p:.2e}, "
          f"|A_12| = {abs(A[1, 2]):.2e}, |A_23| = {abs(A[2, 3]):.4f}")
th, info = newton(B, n, maxiter=100)
A = damped_matrix(B, th)[0]
# along -ell = (0, -1, 1) the objective is flat to round-off, so how far the iterates drift (theta_3 - theta_2 of about
# 63 after 100 steps) depends on round-off; printed are the components that settle, theta_1 and theta_2 + theta_3,
# the drift as a bound, and p_S
print(f"Newton's method from the diagonal start, 100 steps: converged = {info['converged']}, "
      f"theta_1 = {th[0]:.2f}, theta_2 + theta_3 = {th[1] + th[2]:.2f}, theta_3 - theta_2 > 50: {th[2] - th[1] > 50} "
      f"(drift along -ell), p_S = {math.exp(lnW + info['value']):.10f}, |A_12| = {abs(A[1, 2]):.1e}")
