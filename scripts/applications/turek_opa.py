"""Amplifier with a heralded Fock-state idler of Turek, Sun and Yao, arXiv:2605.23617, Table V, with ideal detection
(applications to published schemes for the journal version; not in arXiv:2611.36011v1).

The signal is a squeezed vacuum with r = 1, the idler is a Fock state |m>, and an optical parametric amplifier with the
gain g = cosh(rho) = 1.5 couples them; n photons detected in the idler herald the signal state.  The Fock state is
heralded by m photons in the partner mode of a two-mode squeezed vacuum with the gain g' = 1.0483.  The complete
source is a pure Gaussian state of the modes 0 (signal), 1 (idler) and 2 (partner) with the pattern (n, m).  Table V
lists P_Fock(m), P_sv(m, n) and P_trial = eta_det P_Fock P_sv with eta_det = 0.9; the heralding probability of the
source is P_Fock P_sv.

Damping the partner mode alone changes g' and raises P_Fock = (1 - 1/g'^2)^m / g'^2 to its maximum m^m / (m+1)^(m+1)
(column "pump only"); the damping optimum of both heralding modes is found by Newton's method."""
import numpy as np
from heralding_damping import core
from heralding_damping import applications as ap
from heralding_damping.data_io import write_json

R_SIGNAL, G, G_FOCK = 1.0, 1.5, 1.0483
TABLE_V = {(1, 1): (8.19e-2, 1.58e-1), (1, 2): (8.19e-2, 1.56e-1), (1, 3): (8.19e-2, 1.29e-1), (1, 4): (8.19e-2, 1.00e-1),
           (2, 2): (7.38e-3, 8.11e-2), (3, 1): (6.64e-4, 3.95e-2), (4, 1): (5.98e-5, 1.15e-2), (5, 1): (5.38e-6, 1.15e-2)}   # (m, n): (P_Fock, P_sv)


def source(r=R_SIGNAL, g=G, g_fock=G_FOCK):
    S = ap.embed(ap.squeezer(r), [0], 3)
    S = ap.embed(ap.two_mode_squeezer(np.arccosh(g_fock)), [1, 2], 3) @ S
    S = ap.embed(ap.two_mode_squeezer(np.arccosh(g)), [0, 1], 3) @ S
    return ap.source_from_circuit(S, 0, [1, 2])[0]


if __name__ == "__main__":
    A = source()
    print("A (modes signal, idler, partner):"); print(np.round(A.real, 5) + 0.0)
    print("largest imaginary part of A:", f"{np.abs(A.imag).max():.1e}", " normal-mode squeezings (dB):", np.round(ap.squeezings_dB(A), 2),
          " mean photon numbers:", np.round(core.mean_photon_numbers(A.astype(complex)), 3))
    print("(m,n) | P_Fock P_sv, Table V | p_S reproduced | optimum p_S | gain | pump only | further factor | squeezing at the optimum (dB) | theta* (idler, partner) | mean photon numbers at the optimum")
    out = {}
    for (m, n), (P_fock, P_sv) in TABLE_V.items():
        p0, psi0 = ap.heralded(A, None, (n, m))
        theta = ap.optimum(A, (n, m))
        Ad = core.damped_matrix(A.astype(complex), theta)[0]
        p1, psi1 = ap.heralded(Ad, None, (n, m))
        gain = ap.gain(A, (n, m), theta)
        assert abs(p1 / p0 / gain - 1) < 1e-8 and abs(abs(np.vdot(psi0, psi1[:len(psi0)])) ** 2 - 1) < 1e-9     # same state, p_S as predicted
        pump = (m ** m / (m + 1.0) ** (m + 1)) / ((1 - G_FOCK ** -2) ** m / G_FOCK ** 2)
        sq = ap.squeezings_dB(Ad)
        print(f"({m},{n}) | {P_fock * P_sv:.3e} | {p0:.4e} | {p1:.4e} | {gain:.4g} | {pump:.4g} | {gain / pump:.3f} | {sq[0]:.2f} | ({theta[0]:.3f}, {theta[1]:.3f}) |"
              f" {np.round(core.mean_photon_numbers(Ad)[1:], 6)}")
        out[f"{m},{n}"] = dict(p_table=P_fock * P_sv, p0=p0, p_opt=p1, gain=gain, pump_only=pump, squeezing_dB=sq.tolist(), theta=theta.tolist())
    write_json(out, "data/applications_turek_opa.json", indent=1)
