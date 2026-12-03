"""The landscape of ln p_S under detector loss for one symmetric source (Fig. 6, Sec. VI D, Suppl. Sec. S4).
Source s_1 = s_2 = -0.5, nu_12 = 5 (form of Fiurasek, QST 11, 035074 (2026)), pattern (4,4), squeezing bound 16 dB,
detectors of efficiency eta.  All local maxima lie on the boundary of Omega_mu at these efficiencies, so the figure shows
ln p_S along that boundary against u = theta_1 - theta_2, relative to its largest value.  For every efficiency of the
figure the script finds all local maxima with the search of maxfind2 (detection_common.analyze) and the mean photon
numbers of the heralding modes there, locates the corners of Omega_mu (sigma_2 = mu on the boundary), and finds by
bisection the efficiencies at which the maxima leave the corners, a third maximum appears on the symmetry axis, the three
maxima are equally high, and the maxima away from the axis disappear (eta_c).
Output: detection_profiles.json (profiles, maxima, corners, transitions), console log detection_profiles.log."""
import os, sys, json
import numpy as np
from heralding_damping import lossy_nb as L
from heralding_damping import maxfind2 as MF
from heralding_damping.detection_common import analyze, mu_from_dB, singular_values
from heralding_damping import eq2_matrix, damped_matrix, mean_photon_numbers
from heralding_damping.data_io import write_json
from heralding_damping.fidelity_tools import fidelity

S, NU, N, DB = -0.5, 5.0, 4, 16
ETAS = [0.22, 0.34, 0.365, 0.38]
B = eq2_matrix([S, S], {(0, 1): NU}).real
mu = mu_from_dB(DB)
Bc = np.ascontiguousarray(B, dtype=complex)
U = np.linspace(-3.5, 3.5, 1401)
sb = MF.boundary_s(Bc, U, mu)
TH = np.ascontiguousarray(np.stack([sb + U / 2, sb - U / 2], -1))

def by_u(r):
    """The maxima of an analyze() result in the order of theta_1 - theta_2.  analyze() lists them by height, and the
    equally high maxima of this symmetric source would otherwise appear in an order that depends on round-off."""
    r["maxima"].sort(key=lambda q: q["theta"][0] - q["theta"][1])
    return r


# corners: points of the boundary where the second singular value also reaches the bound
def sigma2(u):
    s = MF.boundary_s_scalar(Bc, float(u), mu)
    return singular_values(B, np.array([s + u / 2, s - u / 2]))[1]
corners = []
for sign in (-1, 1):
    lo, hi = (0.5, 3.5)
    xs = np.linspace(lo, hi, 601)
    v = np.array([sigma2(sign * x) for x in xs])
    x0 = xs[np.argmax(v)]
    # golden-section refinement of the maximum of sigma_2 along the boundary
    a, b = x0 - 0.01, x0 + 0.01
    g = (np.sqrt(5) - 1) / 2
    for _ in range(80):
        c1, c2 = b - g * (b - a), a + g * (b - a)
        if sigma2(sign * c1) > sigma2(sign * c2):
            b = c2
        else:
            a = c1
    corners.append(sign * 0.5 * (a + b))
corners = sorted(corners)
print(f"source s = {S}, nu12 = {NU}, pattern ({N},{N}), bound {DB} dB (mu = {mu:.6f})")
print(f"corners of Omega_mu at theta_1 - theta_2 = {corners[0]:.4f}, {corners[1]:.4f}; "
      f"sigma_2/mu there {sigma2(corners[1]) / mu:.8f}")

# mean photon number of the heralding modes along the boundary (independent of eta)
ntot = np.array([mean_photon_numbers(damped_matrix(Bc, th)[0])[1:].real.sum() for th in TH])
i_max = int(np.argmax(ntot))
print(f"heralding photons on average along the boundary: largest ({ntot[i_max]:.2f}) at theta_1 - theta_2 = "
      f"{U[i_max]:+.3f} (grid step {U[1] - U[0]:.3f}), {ntot[np.argmin(abs(U))]:.2f} on the axis")
out = dict(s=S, nu=NU, n=[N, N], dB=DB, mu=mu, u=U.tolist(), corners=corners, panels=[])
for eta in ETAS:
    f = L.grid_lnp(B, TH, (N, N), eta, 0.0, cap=mu * (1 + 1e-10))
    r = by_u(analyze(B, (N, N), eta, 0.0, DB, symmetric=True))
    top = max(q["lnp"] for q in r["maxima"])
    maxima = [dict(u=q["theta"][0] - q["theta"][1], rel=q["lnp"] - top, kind=q["kind"], corner=q["corner"])
              for q in r["maxima"]]
    maxima.sort(key=lambda q: q["u"])
    gain = np.exp(top - r["axis_max"]) - 1
    out["panels"].append(dict(eta=eta, rel=(f - top).tolist(), maxima=maxima, axis_rel=r["axis_max"] - top,
                              lnp_top=top))
    desc = ", ".join(f"u = {(round(q['u'], 3) or 0.0):+.3f} ({'corner' if q['corner'] else q['kind']}, "
                     f"{(round(q['rel'], 5) or 0.0):+.5f})" for q in maxima)
    word = "local maximum" if len(maxima) == 1 else "local maxima"
    print(f"eta = {eta}: {len(maxima)} {word}: {desc}; best maximum above the best point on the axis by "
          f"{100 * gain:.2f} %; p_S at the best maximum {np.exp(top):.3e}")
    # mean photon numbers of the heralding modes at the maxima and at the best point on the axis
    ths = [np.array(q["theta"]) for q in r["maxima"]]
    t_ax = MF.boundary_s_scalar(Bc, 0.0, mu) - r["axis_depth"]
    tot = lambda th: float(mean_photon_numbers(damped_matrix(Bc, th)[0])[1:].real.sum())
    print(f"    heralding photons on average: at the maxima {', '.join(f'{tot(th):.1f}' for th in ths)}; at the best "
          f"point on the axis {tot(np.array([t_ax, t_ax])):.1f} (depth below the boundary {r['axis_depth']:.3g})")
    # fidelity of the registered heralded state with the state heralded by ideal detection, truncation checked
    pts = ths + [np.array([t_ax, t_ax])]
    F60 = [fidelity(B, th, (N, N), eta, K=60)[0] for th in pts]
    F90 = [fidelity(B, th, (N, N), eta, K=90)[0] for th in pts]
    print(f"    fidelity: at the maxima {', '.join(f'{F:.3f}' for F in F60[:-1])}; at the best point on the axis "
          f"{F60[-1]:.3f} (90 instead of 60 photons per heralding mode change F by at most "
          f"{max(abs(a - b) for a, b in zip(F60, F90)):.0e})")

# the efficiencies that separate the four regimes, by bisection
def bisect(test, lo, hi, steps=10):
    assert test(lo) and not test(hi)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if test(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), hi - lo

def res(eta):
    return analyze(B, (N, N), eta, 0.0, DB, symmetric=True)

eta_1, d1 = bisect(lambda e: all(q["corner"] for q in res(e)["maxima"]), 0.25, 0.28)
eta_2, d2 = bisect(lambda e: res(e)["n_max"] == 2, 0.35, 0.36)
eta_c, dc = bisect(lambda e: res(e)["n_max"] >= 2, 0.36, 0.38)

def off_axis_highest(e):
    best = max(res(e)["maxima"], key=lambda q: q["lnp"])
    return abs(best["theta"][0] - best["theta"][1]) > 1e-3
eta_x, dx = bisect(off_axis_highest, 0.36, 0.3665)
out.update(eta_1=eta_1, eta_2=eta_2, eta_c=eta_c, eta_x=eta_x)
eta_0, d0 = bisect(lambda e: res(e)["n_max"] == 3, 0.18, 0.2)
out.update(eta_0=eta_0)
print(f"the maxima leave the corners at eta = {eta_1:.4f} and move along the boundary towards the axis; a third maximum "
      f"appears on the axis at eta = {eta_2:.4f}; the maxima away from the axis disappear at eta_c = {eta_c:.4f} "
      f"(bisection to {max(d0, d1, d2, dc, dx):.1e})")
print(f"below eta = {eta_0:.4f}, besides the maxima at the corners, a lower local maximum lies inside Omega_mu on the axis")
print(f"the three maxima are equally high at eta = {eta_x:.4f}; below, the two off the axis are the highest, above, the "
      f"one on the axis")
print(f"largest efficiency with several maxima: eta_c = {eta_c:.4f}")

# the same source without a bound
r0 = by_u(analyze(B, (N, N), 0.22, 0.0, None, symmetric=True))
top0 = max(q["lnp"] for q in r0["maxima"])
u0 = ", ".join(f"{q['theta'][0] - q['theta'][1]:+.3f}" for q in r0["maxima"])
print(f"without a bound, eta = 0.22: {r0['n_max']} local maxima ({', '.join(q['kind'] for q in r0['maxima'])}) at "
      f"theta_1 - theta_2 = {u0}; best "
      f"maximum above the best point on the axis by {100 * (np.exp(top0 - r0['axis_max']) - 1):.2f} %")
eta_c0, dc0 = bisect(lambda e: analyze(B, (N, N), e, 0.0, None, symmetric=True)["n_max"] >= 2, 0.3, 0.34)
out.update(eta_c_nobound=eta_c0)
print(f"without a bound, largest efficiency with several maxima: eta_c = {eta_c0:.4f} (bisection to {dc0:.1e})")
r1 = analyze(B, (N, N), 1.0, 0.0, DB, symmetric=True)
print(f"ideal detection (eta = 1): {r1['n_max']} local maximum, on the symmetry axis: "
      f"{abs(r1['maxima'][0]['theta'][0] - r1['maxima'][0]['theta'][1]) < 1e-6}")
write_json(out, "data/detection_profiles.json")
print("written detection_profiles.json")
