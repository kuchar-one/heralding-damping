"""eta_c(dB) for the symmetric sources of the eta_c table (s1 = s2 = s, nu12 = nu, pattern (n, n)), every bound 1..30 dB
and unbounded.  Criterion for several maxima: the grid search finds two or more local maxima, or the best point on the
symmetry axis is a transverse saddle (exact test).  Efficiency grid 0.02, 0.05, ..., 0.95, 0.98, then bisection at the
upper end of the multi-maximum set.  Details (all maxima, squeezing, pass value) are stored at eta = 0.3 and at the
largest grid efficiency of the set."""
import sys, os, json, itertools, time
import numpy as np
from heralding_damping.detection_common import analyze
from heralding_damping import eq2_matrix
from heralding_damping.data_io import output_path, limit
out_path = output_path("data/detection_etac.jsonl")
grid = [0.02] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.98]
rows = [(-0.8, 3.0), (-0.8, 8.0), (-0.8, 16.0), (-0.5, 16.0), (-0.5, 32.0), (-0.3, 32.0)]
dBs = [None] + list(range(1, 31))
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        done.add(json.loads(line)["key"])
def slim(rec):
    return dict(n_max=rec["n_max"], maxima=rec["maxima"], axis_max=rec.get("axis_max"), axis_depth=rec.get("axis_depth"),
                axis_saddle=rec.get("axis_saddle"), gap=rec.get("gap_best_second"))
with open(out_path, "a") as fh:
    for (s, nu), nn, dB in limit(itertools.product(rows, [2, 8, 16, 24], dBs)):
        key = f"{s}|{nu}|{nn}|{dB}"
        if key in done:
            continue
        t0 = time.time()
        B = eq2_matrix([s, s], {(0, 1): nu}).real
        recs = {e: analyze(B, (nn, nn), e, 0.0, dB, symmetric=True) for e in grid}
        flag = {e: (recs[e]["n_max"] >= 2 or recs[e]["axis_saddle"]["saddle"]) for e in grid}
        pos = [e for e in grid if flag[e]]
        cell = dict(key=key, s=s, nu=nu, n=nn, dB=dB, multi_etas=pos,
                    grid=[dict(eta=e, n_max=recs[e]["n_max"], saddle=recs[e]["axis_saddle"]["saddle"]) for e in grid],
                    at_0p3=slim(recs[0.3]))
        if pos:
            top = max(pos); i = grid.index(top)
            cell["at_top"] = dict(eta=top, **slim(recs[top]))
            if i + 1 < len(grid):
                lo, hi = top, grid[i + 1]
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    r = analyze(B, (nn, nn), mid, 0.0, dB, symmetric=True)
                    if r["n_max"] >= 2 or r["axis_saddle"]["saddle"]: lo = mid
                    else: hi = mid
                cell["eta_c"] = lo
            else:
                cell["eta_c"] = ">=0.98"
            idx = [grid.index(e) for e in pos]
            cell["interval"] = (max(idx) - min(idx) + 1 == len(idx))
        else:
            cell["eta_c"] = None
        cell["time"] = time.time() - t0
        fh.write(json.dumps(cell) + "\n"); fh.flush()
        print(key, cell["eta_c"], round(cell["time"], 1), flush=True)
print("done")
