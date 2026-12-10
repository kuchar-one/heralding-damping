"""Numerically optimized generators of Hanamura et al., Phys. Rev. X 16, 021034 (2026), arXiv:2509.06255
(applications to published schemes for the journal version; not in arXiv:2611.36011v1).

Their algorithm first reduces the number of detected photons ("Reduced" generator) and then maximizes the success
probability over the damping numerically ("Final" generator, same heralded state).  Appendix M and Figs. 10 to 12 of
that paper list the circuit of every stage (squeezing in dB, reflectances, displacement) and its probability.  This
script rebuilds the Reduced and Final generators from the printed parameters, runs Newton's method on the Reduced
generators, which must reproduce the Final ones, and on the Final generators, which must return a gain of one.

Circuits.  Cat and cubic phase states (Figs. 10 and 11): two squeezed vacua (x variances e^{-2 r1}, e^{-2 r2}) on a
beam splitter with the reflectance R; the control mode is the output with the x variance R e^{-2 r2} + T e^{-2 r1} and
is displaced by alpha_2 for the cubic phase state.  GKP state (Fig. 12): squeezers r1, r2 on a beam splitter R1 give
the signal and a control mode, which a balanced three-port splitter mixes with two squeezed vacua r3 = r4.  The printed
parameters have two decimals, so the rebuilt probabilities agree with the printed ones within a few percent.
The run times are machine dependent."""
import time
import numpy as np
from heralding_damping import core
from heralding_damping import applications as ap


def pair(r1_dB, r2_dB, R, alpha_control=0.0):
    r1, r2, T = r1_dB / ap.DB, r2_dB / ap.DB, 1.0 - R
    M = np.array([[np.sqrt(R), np.sqrt(T)], [-np.sqrt(T), np.sqrt(R)]])
    cov = np.zeros((4, 4))
    cov[:2, :2] = M @ np.diag([np.exp(-2 * r1), np.exp(-2 * r2)]) @ M.T
    cov[2:, 2:] = M @ np.diag([np.exp(2 * r1), np.exp(2 * r2)]) @ M.T
    return ap.matrix_from_covariance(cov, np.array([0.0, 2.0 * alpha_control, 0.0, 0.0]))


def gkp(r_dB, R1):
    r1, r2, r3, r4 = -np.asarray(r_dB) / ap.DB        # Fig. 12 uses the opposite sign convention of r
    T1 = 1.0 - R1
    M = np.array([[np.sqrt(R1), np.sqrt(T1)], [-np.sqrt(T1), np.sqrt(R1)]])
    xx, pp = np.zeros((4, 4)), np.zeros((4, 4))
    xx[:2, :2] = M @ np.diag([np.exp(-2 * r1), np.exp(-2 * r2)]) @ M.T; pp[:2, :2] = M @ np.diag([np.exp(2 * r1), np.exp(2 * r2)]) @ M.T
    xx[2, 2], pp[2, 2], xx[3, 3], pp[3, 3] = np.exp(-2 * r3), np.exp(2 * r3), np.exp(-2 * r4), np.exp(2 * r4)
    O = np.eye(4)
    O[1:, 1:] = [[1 / np.sqrt(3), 1 / np.sqrt(2), 1 / np.sqrt(6)], [1 / np.sqrt(3), -1 / np.sqrt(2), 1 / np.sqrt(6)], [1 / np.sqrt(3), 0.0, -2 / np.sqrt(6)]]
    cov = np.zeros((8, 8)); cov[:4, :4] = O @ xx @ O.T; cov[4:, 4:] = O @ pp @ O.T
    return ap.matrix_from_covariance(cov)


# state, pattern, Reduced generator, its printed p, Final generator, its printed p
CASES = [("odd cat", (5,), pair(3.46, -4.22, 0.24), 3.55e-4, pair(14.33, -5.96, 0.22), 4.58e-2),
         ("even cat", (6,), pair(3.52, -4.34, 0.22), 1.21e-4, pair(15.00, -5.90, 0.21), 3.84e-2),
         ("cubic phase state", (7,), pair(5.80, -4.35, 0.60, 0.85), 2.49e-3, pair(9.82, -8.36, 0.59, 2.34), 7.43e-2),
         ("GKP", (6, 6, 6), gkp((5.29, -6.31, -4.17, -4.17), 0.58), 5.54e-9, gkp((8.09, -16.20, -14.00, -14.00), 0.60), 1.44e-4)]

if __name__ == "__main__":
    timing = []
    for name, n, (A, b), p_reduced, (A_final, b_final), p_final in CASES:
        p0 = ap.heralded(A, b, n)[0]
        theta = ap.optimum(A, n, beta=b)
        Ad = core.damped_matrix(A.astype(complex), theta, b)[0]
        g = ap.gain(A, n, theta, b)
        pf = ap.heralded(A_final, b_final, n)[0]
        gf = ap.gain(A_final, n, ap.optimum(A_final, n, beta=b_final), b_final)
        print(f"{name}, pattern {n}: Reduced p_S = {p0:.4e} (printed {p_reduced:.2e}), {ap.squeezings_dB(A)[0]:.2f} dB | Newton optimum p_S = {p0 * g:.4e} (gain {g:.4g}),"
              f" squeezings {np.round(ap.squeezings_dB(Ad), 2)} dB | Final p_S = {pf:.4e} (printed {p_final:.2e}), squeezings {np.round(ap.squeezings_dB(A_final), 2)} dB, gain of Newton's method on it {gf:.4f}")
        nf = np.asarray(n, dtype=float); Ac = A.astype(complex)
        core.maximize(Ac, nf, b0=b, theta0=np.zeros(len(n)))
        t0 = time.perf_counter()
        for _ in range(20):
            info = core.maximize(Ac, nf, b0=b, theta0=np.zeros(len(n)))[2]
        timing.append(f"{name}: {(time.perf_counter() - t0) / 20 * 1e3:.1f} ms, {info['iterations_total']} Newton steps")
    print("run time of one optimization (machine dependent): " + "; ".join(timing))
