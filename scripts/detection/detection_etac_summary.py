"""Summary of eta_c(dB) for the symmetric sources (detection_etac.jsonl): onset bound, peak, values at selected bounds,
squeezing at the maxima at the largest grid efficiency with several maxima, and gain of the maxima over the axis point."""
import json, os, collections
import numpy as np
from heralding_damping.data_io import read_jsonl, write_json, DATA
S = DATA
R = read_jsonl(os.path.join(S, "detection_etac.jsonl"))
cells = collections.defaultdict(dict)
for r in R:
    cells[(r["s"], r["nu"], r["n"])][r["dB"]] = r
out = []
print("s nu n | inf (dB at maxima) | onset | 6 8 10 12 15 20 25 30 | peak@dB | interval all")
for key in sorted(cells, key=lambda k: (k[0], k[1], k[2])):
    c = cells[key]
    def ec(d):
        e = c[d]["eta_c"]
        return None if e is None else (0.98 if isinstance(e, str) else e)
    inf = ec(None)
    sq_inf = None
    if c[None].get("at_top"):
        sq_inf = min(m["dB"] for m in c[None]["at_top"]["maxima"])
    bounded = [(d, ec(d)) for d in range(1, 31)]
    onset = next((d for d, e in bounded if e is not None), None)
    peak = max(bounded, key=lambda t: -1 if t[1] is None else t[1])
    intervals = all(c[d].get("interval", True) for d in c)
    # gain of best maximum over the axis point at eta = 0.3, 10 dB (if several maxima)
    row = dict(s=key[0], nu=key[1], n=key[2], eta_c_inf=inf, dB_at_maxima_inf=sq_inf, onset_dB=onset,
               eta_c={d: e for d, e in bounded}, peak_eta_c=peak[1], peak_dB=peak[0], all_intervals=intervals)
    out.append(row)
    sel = [6, 8, 10, 12, 15, 20, 25, 30]
    f = lambda e: " -- " if e is None else f"{e:.2f}"
    print(f"{key[0]:5} {key[1]:4} {key[2]:3} | {f(inf)} ({'' if sq_inf is None else f'{sq_inf:.1f}'}) | {onset} | " + " ".join(f(ec(d)) for d in sel) + f" | {f(peak[1])}@{peak[0]} | {intervals}")
# peak over all
best = max(out, key=lambda r: r["peak_eta_c"] or 0)
print("overall peak", best["s"], best["nu"], best["n"], best["peak_eta_c"], "at", best["peak_dB"])
# bounds where eta_c within 0.01 of peak for best
e = best["eta_c"]; top = best["peak_eta_c"]
print("bounds within 0.005 of peak:", [d for d in range(1, 31) if e[d] is not None and e[d] >= top - 0.005])
print("onset range:", min(r["onset_dB"] for r in out), max(r["onset_dB"] for r in out))
print("peak dB range:", sorted(set(r["peak_dB"] for r in out)))
# bounded eta_c exceeds unbounded?
exceed = [(r["s"], r["nu"], r["n"]) for r in out if r["peak_eta_c"] and (r["eta_c_inf"] is None or r["peak_eta_c"] > r["eta_c_inf"] + 0.005)]
print("peak exceeds unbounded in", len(exceed), "of", len(out))
# squeezing at unbounded multi maxima: minimum over all cells and grid etas
mins = []
for r in R:
    if r["dB"] is None and r.get("at_top"):
        mins.append(min(m["dB"] for m in r["at_top"]["maxima"]))
print("unbounded: min squeezing at maxima (at the top grid efficiency):", min(mins) if mins else None)
write_json(out, "data/detection_etac_summary.json", indent=1)
