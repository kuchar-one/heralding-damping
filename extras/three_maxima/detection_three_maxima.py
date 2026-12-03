"""Heights of the local maxima where the symmetric sources of Fig. S3 have three of them (not quoted in the arXiv version).

Reads the efficiency grid of detection_etac.jsonl, reruns detection_common.analyze for every source, pattern, bound and
grid efficiency of at least 0.7 at which three local maxima were found (two mirror images and one on the symmetry
axis), and stores ln p_S at every maximum.  Printed: the largest grid efficiency with three maxima and, for
efficiencies of at least 0.8, the largest relative deficit 1 - p_S(lowest maximum)/p_S(highest maximum).
Output: detection_three_maxima.json."""
import sys, os, math
from heralding_damping.data_io import read_jsonl, write_json, limit, DATA
from heralding_damping.detection_common import analyze
from heralding_damping import eq2_matrix

S = DATA
R = read_jsonl(os.path.join(S, "detection_etac.jsonl"))
counts = {}
for r in R:
    for g in r["grid"]:
        if g["n_max"] >= 3:
            counts[g["eta"]] = counts.get(g["eta"], 0) + 1
cases = sorted({(r["s"], r["nu"], r["n"], r["dB"], g["eta"]) for r in R for g in r["grid"] if g["n_max"] >= 3 and g["eta"] >= 0.7},
               key=lambda c: (-c[4], c[0], c[1], c[2], c[3]))
rows = []
for s, nu, n, dB, eta in limit(cases):
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    rec = analyze(B, (n, n), eta, 0.0, dB, symmetric=True)
    lnps = sorted((m["lnp"] for m in rec["maxima"]), reverse=True)
    axis_best = abs(rec["axis_max"] - lnps[0]) < 1e-9
    rows.append(dict(s=s, nu=nu, n=n, dB=dB, eta=eta, n_max=rec["n_max"], lnp=lnps, axis_best=axis_best,
                     lowest_over_highest=math.exp(lnps[-1] - lnps[0])))
    print(f"s={s} nu={nu} n={n} dB={dB} eta={eta}: {rec['n_max']} maxima, lowest/highest = {rows[-1]['lowest_over_highest']:.4f}, "
          f"{'axis' if axis_best else 'mirror pair'} highest", flush=True)
hi = [x for x in rows if x["eta"] >= 0.8]
out = dict(grid_counts_three_maxima=dict(sorted((str(k), v) for k, v in counts.items())),
           largest_grid_eta_three=max(counts) if counts else None,
           largest_deficit_eta_ge_0p8=max(1 - x["lowest_over_highest"] for x in hi) if hi else None,
           rows=rows)
write_json(out, "extras/three_maxima/detection_three_maxima.json", indent=1)
print(f"grid efficiencies with three maxima: {out['grid_counts_three_maxima']}")
print(f"largest grid efficiency with three maxima: {out['largest_grid_eta_three']}")
print(f"largest relative deficit of the lowest maximum at efficiencies >= 0.8: {out['largest_deficit_eta_ge_0p8']:.4f}")
