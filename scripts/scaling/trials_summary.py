"""Growth rates of ln(1/p_S^max) per detected photon under a squeezing bound (trials_bounded.jsonl).

Two fits per family and bound: the slope of a straight line over the largest third of the patterns ("rate", the
finite-window slope), and the slope b of ln(1/p_S^max) = a + b N + c ln N over the largest half ("rate_logfit"), which
removes the polynomial prefactor.  For one heralding mode and for n_j = 1, m = N, the second fit reproduces the exact
asymptotic rates of analytic_numbers.py (2 ln(1/mu), -ln[2 mu^2/(1+mu)], 1 + 2 ln(1/mu)) with c = 0, 1/2, -1/2."""
import json, os
import numpy as np
from heralding_damping.data_io import read_jsonl, write_json, DATA
S = DATA
L = read_jsonl(os.path.join(S, "trials_bounded.jsonl"))

def mu(dB):
    g = 10 ** (dB / 10); return (g - 1) / (g + 1)

def slope(N, lp, frac=0.34):
    N = np.asarray(N, float); lp = np.asarray(lp, float)
    k = max(3, int(len(N) * frac))
    A = np.vstack([N[-k:], np.ones(k)]).T
    return -np.linalg.lstsq(A, lp[-k:], rcond=None)[0][0], N[-k], N[-1]

def logfit(N, lp, frac=0.5):
    N = np.asarray(N, float); lp = np.asarray(lp, float)
    k = max(4, int(len(N) * frac))
    A = np.vstack([N[-k:], np.log(N[-k:]), np.ones(k)]).T
    c = np.linalg.lstsq(A, lp[-k:], rcond=None)[0]
    return -c[0], -c[1], N[-k], N[-1]

out = {}
for dB in (None, 6, 8, 10, 12, 15, 20):
    row = {}
    for fam in L:
        r = next(x for x in fam["rows"] if x["dB"] == dB)
        s, n0, n1 = slope(r["N"], r["lnp"])
        b, c, m0, m1 = logfit(r["N"], r["lnp"])
        row[fam["family"]] = dict(rate=s, N_from=n0, N_to=n1, lnp_last=r["lnp"][-1], N_last=r["N"][-1],
                                  rate_logfit=b, c_logfit=c, logfit_N_from=m0, logfit_N_to=m1)
    fams = {"m2": [v for k, v in row.items() if k.startswith("m2_")], "m3": [v for k, v in row.items() if k.startswith("m3_")]}
    ref = None if dB is None else np.log(1 / mu(dB))
    d = dict(rows=row, ln_inv_mu=ref)
    for f, vs in fams.items():
        for key in ("rate", "rate_logfit"):
            v = [x[key] for x in vs]
            suffix = "" if key == "rate" else "_logfit"
            d[f"{f}_median{suffix}"] = float(np.median(v)); d[f"{f}_min{suffix}"] = float(min(v)); d[f"{f}_max{suffix}"] = float(max(v))
    out[str(dB)] = d
    print(f"dB={dB}: ln(1/mu)={'' if ref is None else f'{ref:.4f}'}  thermal {row['m1_s0.0']['rate_logfit']:.4f}  squeezed {row['m1_s1.0']['rate_logfit']:.4f}  "
          f"m2 {d['m2_min_logfit']:.3f}-{d['m2_max_logfit']:.3f} (linear {d['m2_min']:.3f}-{d['m2_max']:.3f})  "
          f"m3 {d['m3_min_logfit']:.3f}-{d['m3_max_logfit']:.3f} (linear {d['m3_min']:.3f}-{d['m3_max']:.3f})  mN {row['mN_nj1_s0']['rate_logfit']:.4f}")
write_json(out, "data/trials_summary.json", indent=1)
rat = [v["rate_logfit"] / out[d]["ln_inv_mu"] for d in ("6", "8", "10", "12") for k, v in out[d]["rows"].items() if k.startswith(("m2_", "m3_"))]
rat_lin = [v["rate"] / out[d]["ln_inv_mu"] for d in ("6", "8", "10", "12") for k, v in out[d]["rows"].items() if k.startswith(("m2_", "m3_"))]
print(f"random m = 2, 3 at 6-12 dB, rate / ln(1/mu): {min(rat):.3f} to {max(rat):.3f} (straight-line slopes {min(rat_lin):.3f} to {max(rat_lin):.3f})")
