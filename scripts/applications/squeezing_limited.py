"""Sources that are limited by the available squeezing: the four-mode GKP source of Larsen et al., Nature 642, 587 (2025),
and the two-mode cell of Aghaee Rad et al., Nature 638, 912 (2025), in the lossless model with ideal detectors
(applications to published schemes for the journal version; not in arXiv:2611.36011v1).

Larsen et al. (Supplementary Information, Sec. IV A and Fig. S17): squeezers with 10, 10, 8 and 8 dB (r = 1.15, 1.15,
0.92, 0.92), the first one out of phase by pi/2 with respect to the others, beam splitters with the angles 0.58,
arctan(sqrt 2) and pi/4 on the modes (1,2), (2,3) and (3,4) (transmission cos^2), mode 1 the output, PNR detectors on
the modes 2 to 4, target pattern (3,3,3).  Only the measured probability, 2.9e-4, is published; with the transmissions
of the simulation in the Supplementary Information the single-mode model below gives 3.2e-4.
Aghaee Rad et al. (Supplementary Information, Sec. VII A): two squeezers with 6 dB in opposite quadratures, a beam
splitter with the transmission 75 %, n = 2; the stated lossless probability is 7.35 %.

For each source the script gives the damping optimum without a bound, with the bound equal to the squeezing of the
design, and with a bound of 12 dB.  It also stores the gain against the squeezing bound, from the squeezing of the
design upwards in steps of 0.1 dB, in data/applications_squeezing_limited.json (drawn by fig_applications.py)."""
import numpy as np
from heralding_damping import core
from heralding_damping import applications as ap
from heralding_damping.data_io import write_json


def larsen():
    r = np.array([10.0, 10.0, 8.0, 8.0]) / ap.DB
    S = ap.embed(ap.squeezer(r[0]), [0], 4)
    for k in (1, 2, 3):
        S = ap.embed(ap.squeezer(-r[k]), [k], 4) @ S
    for k, angle in enumerate((0.58, np.arctan(np.sqrt(2.0)), np.pi / 4)):
        S = ap.embed(ap.beam_splitter(angle), [k, k + 1], 4) @ S
    return ap.source_from_circuit(S, 0, [1, 2, 3])[0]


def aurora_cell():
    r = 6.0 / ap.DB
    S = ap.beam_splitter(np.arccos(np.sqrt(0.75))) @ ap.embed(ap.squeezer(-r), [1], 2) @ ap.embed(ap.squeezer(r), [0], 2)
    return ap.source_from_circuit(S, 0, [1])[0]


def report(name, A, n):
    p0, psi0 = ap.heralded(A, None, n)
    own = ap.squeezings_dB(A)[0]
    line = f"{name}, pattern {tuple(n)}: design {own:.2f} dB, p_S = {p0:.4e}, mean photon numbers {np.round(core.mean_photon_numbers(A.astype(complex))[1:], 3)}"
    for label, bound in (("unbounded", None), ("bound of the design", own), ("12 dB", 12.0)):
        theta = ap.optimum(A, n, bound_dB=bound)
        Ad = core.damped_matrix(A.astype(complex), theta)[0]
        psi = ap.heralded(Ad, None, n)[1]
        L = min(len(psi), len(psi0))
        assert abs(abs(np.vdot(psi0[:L], psi[:L])) ** 2 - 1) < 1e-8          # the damped source heralds the same state
        line += f" | {label}: gain {ap.gain(A, n, theta):.3f} at {ap.squeezings_dB(Ad)[0]:.2f} dB"
    print(line)


def curve(A, n, top_dB, step=0.1):
    """Gain of the bounded damping optimum over the design against the squeezing bound, from the squeezing of the
    design to top_dB, and the bound from which the unbounded optimum is admissible."""
    A = A.astype(complex)
    own = float(ap.squeezings_dB(A)[0])
    free = float(ap.squeezings_dB(core.damped_matrix(A, ap.optimum(A, n))[0])[0])
    bounds = np.round(np.arange(own, top_dB + 0.5 * step, step), 10)
    gains = [float(ap.gain(A, n, ap.optimum(A, n, bound_dB=b))) for b in bounds]
    return dict(n=list(n), design_dB=round(own, 10), unbounded_dB=free, bound_dB=bounds.tolist(), gain=gains)


if __name__ == "__main__":
    out = {}
    A = larsen()
    p_loss = ap.LossyHerald(A, None, (3, 3, 3), extra=24, K0=120).evaluate(np.zeros(3), (0.806, 0.798, 0.788))[0]
    print(f"Larsen et al.: normal-mode squeezings {np.round(ap.squeezings_dB(A), 2)} dB; pattern (3,3,3) with the transmissions 80.6, 79.8 and 78.8 %"
          f" of the heralding modes: p_S = {p_loss:.3e} (measured 2.9e-4)")
    for n in ((3, 3, 3), (4, 4, 4), (3, 3, 5)):
        report("Larsen et al.", A, n)
        out["larsen " + ",".join(map(str, n))] = curve(A, n, 16.0)
    A = aurora_cell()
    print(f"Aghaee Rad et al.: normal-mode squeezings {np.round(ap.squeezings_dB(A), 2)} dB (stated lossless p_S for n = 2: 7.35 %)")
    report("Aghaee Rad et al.", A, (2,))
    out["aghaee rad 2"] = curve(A, (2,), 12.0)
    for c in out.values():                                   # the gain grows with the bound and saturates at the unbounded optimum
        assert np.all(np.diff(c["gain"]) > -1e-9) and abs(c["gain"][-1] / max(c["gain"]) - 1) < 1e-9
    write_json(out, "data/applications_squeezing_limited.json", indent=1)
