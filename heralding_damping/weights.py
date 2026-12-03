"""Exact weights W_k = sum_{k_0} |<k_0, k|G~_{B,b}>|^2 of Eq. (8) from the Taylor coefficients of the exponent.

The Fock amplitudes of |G~_{B,b}> = exp(1/2 a^dag B a^dag + b . a^dag)|0> are <alpha|G~> = c_alpha sqrt(alpha!), where
c_alpha are the Taylor coefficients of exp(1/2 z^T B z + b . z).  They obey, for alpha_i > 0,

    alpha_i c_alpha = b_i c_{alpha - e_i} + sum_j B_ij c_{alpha - e_i - e_j},

which is evaluated on the box 0 <= alpha <= (k0max, n_1, ..., n_m).  Without signal squeezing and signal
displacement (B_00 = b_0 = 0) every signal photon is created together with a herald photon, so k0max = sum_j n_j is
exact; otherwise the sum over k_0 is truncated at k0max and the caller has to choose it large enough."""
import itertools
import math


def taylor_coefficients(B, b, kmax):
    """Dictionary alpha -> c_alpha for all alpha <= kmax (componentwise)."""
    d = len(kmax)
    zero = (0,) * d
    c = {zero: 1.0 + 0j}
    for alpha in sorted(itertools.product(*[range(k + 1) for k in kmax]), key=sum):
        if alpha == zero:
            continue
        i = next(j for j in range(d) if alpha[j] > 0)
        a = list(alpha)
        a[i] -= 1
        a = tuple(a)
        val = (b[i] if b is not None else 0) * c[a]
        for j in range(d):
            if a[j] > 0 and B[i][j] != 0:
                aj = list(a)
                aj[j] -= 1
                val += B[i][j] * c[tuple(aj)]
        c[alpha] = val / alpha[i]
    return c


def weight(B, b, n, k0max=None):
    """W_n for the herald pattern n, and the list of the signal probabilities |<k_0, n|G~>|^2 (unnormalized)."""
    n = tuple(int(x) for x in n)
    k0max = sum(n) if k0max is None else k0max
    c = taylor_coefficients(B, b, (k0max,) + n)
    fn = math.prod(math.factorial(x) for x in n)
    probs = [abs(c[(k0,) + n]) ** 2 * math.factorial(k0) * fn for k0 in range(k0max + 1)]
    return sum(probs), probs


def log_weight(B, b, n, k0max=None):
    return math.log(weight(B, b, n, k0max)[0])
