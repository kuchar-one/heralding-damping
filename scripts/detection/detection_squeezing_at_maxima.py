"""Largest squeezing at the local maxima found in the searches (Supplemental Material, Sec. S4).

1. The maxima stored in the scan outputs (detection_symmetric, detection_targeted, detection_random, detection_qst,
   detection_m3, and detection_etac at the stored efficiencies).
2. The sources and patterns of Fig. S3 without a bound at every efficiency of the grid of detection_etac.py, where the
   maxima are not stored (bounded maxima have at most 30 dB).
Output: detection_squeezing_at_maxima.jsonl (part 2, one record per case) and a printed summary."""
import sys, os, glob, itertools
from heralding_damping.data_io import read_jsonl, glob_jsonl, output_path, DATA
from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping import eq2_matrix
S = DATA

grid = [0.02] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.98]
rows = [(-0.8, 3.0), (-0.8, 8.0), (-0.8, 16.0), (-0.5, 16.0), (-0.5, 32.0), (-0.3, 32.0)]
items = [(f"{s}|{nu}|{nn}|{eta}", (s, nu, nn, eta)) for (s, nu), nn, eta in itertools.product(rows, [2, 8, 16, 24], grid)]
def fn(s, nu, nn, eta):
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    a = analyze(B, (nn, nn), eta, 0.0, None, symmetric=True)
    return dict(s=s, nu=nu, n=nn, eta=eta, n_max=a["n_max"], dB=[m["dB"] for m in a["maxima"]])
out = output_path("data/detection_squeezing_at_maxima.jsonl")
run_jsonl(out, items, fn)

def stored_max(recs):
    best = (0.0, None)
    def visit(x, key):
        nonlocal best
        if isinstance(x, dict):
            if "maxima" in x and isinstance(x["maxima"], list):
                for m in x["maxima"]:
                    if isinstance(m, dict) and m.get("dB") is not None and m["dB"] > best[0]:
                        best = (m["dB"], key)
            for v in x.values():
                visit(v, key)
        elif isinstance(x, list):
            for v in x:
                visit(v, key)
    for r in recs:
        visit(r, r.get("key"))
    return best
print("largest squeezing at a stored maximum:")
for pattern in ("detection_symmetric_p*of2.jsonl", "detection_targeted.jsonl", "detection_random_*_m2_s*.jsonl", "detection_qst_*.jsonl",
                "detection_m3_*.jsonl", "detection_etac.jsonl"):
    for f in glob_jsonl(os.path.join(S, pattern)):
        v, key = stored_max(read_jsonl(f))
        print(f"  {os.path.basename(f)}: {v:.2f} dB ({key})")
R = read_jsonl(out)
v = max((max(r["dB"]), r["key"]) for r in R if r["dB"])
print(f"Fig. S3 sources without a bound, all {len(grid)} grid efficiencies ({len(R)} cases): largest squeezing at a maximum {v[0]:.2f} dB ({v[1]})")
