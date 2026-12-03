"""Summaries of the ideal-detection dB sweeps (bounded_{kind}_m{m}.jsonl) and of the configurations of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026)."""
import json, os, sys
import numpy as np
from heralding_damping.data_io import read_jsonl, glob_jsonl, write_json, DATA
S = DATA
out = {}
for f in glob_jsonl(os.path.join(S, "bounded_*_m*.jsonl")):
    recs = read_jsonl(f)
    if not recs: continue
    kind, m = recs[0]["kind"], recs[0]["m"]
    rows = []
    for dB in range(1, 31):
        bs = [next(b for b in r["bounds"] if b["dB"] == dB) for r in recs]
        act = [b for b in bs if b["active"]]
        deg = [b for b in act if b.get("degenerate")]
        ratios = np.array([b["lnp_ratio"] for b in bs])
        means = np.array([b["mean_ratio_median"] for b in bs])
        m_over = [b for b in act if (not b.get("degenerate") and m >= 2) or (b.get("degenerate") and m > b.get("kkt_rank", 3))]
        rows.append(dict(dB=dB, N=len(bs), active=len(act), degenerate=len(deg),
                         ratio_median=float(np.exp(np.median(ratios))), ratio_q1=float(np.exp(np.percentile(ratios, 25))), ratio_q3=float(np.exp(np.percentile(ratios, 75))),
                         mean_ratio_median=float(np.median(means)),
                         steps_median=float(np.median([b["newton"] for b in act])) if act else None,
                         steps_max=int(max([b["newton"] for b in act])) if act else None,
                         kkt_res_max_overdetermined=float(max([b["kkt_res"] for b in m_over], default=0.0)),
                         kkt_res_max_all=float(max([b["kkt_res"] for b in act], default=0.0)),
                         xi_eig_min_deg=float(min([min(b["xi_eigs"]) for b in deg if b.get("xi_eigs")], default=np.nan)),
                         theta_shift_max=float(max([b.get("theta_shift", 0.0) for b in act], default=0.0)),
                         gap_deg_max=float(max([b["s_gap"] for b in deg], default=np.nan)),
                         gap_nondeg_min=float(min([b["s_gap"] for b in act if not b.get("degenerate")], default=np.nan)),
                         time_median_ms=1e3 * float(np.median([b["time_s"] for b in act])) if act else None))
    unb = np.array([r["unbounded"]["dB"] for r in recs])
    out[f"{kind}_m{m}"] = dict(kind=kind, m=m, N=len(recs), unbounded_dB_median=float(np.median(unb)), unbounded_dB_min=float(unb.min()), rows=rows)
    print(f"== {kind} m={m} N={len(recs)} unbounded squeezing median {np.median(unb):.1f} dB (min {unb.min():.1f})")
    for r in rows:
        if r["dB"] in (3, 6, 8, 10, 12, 15, 20, 25, 30):
            print(f"  {r['dB']:2d} dB active {r['active']:3d} degen {r['degenerate']:3d} ratio {r['ratio_median']:.3g} [{r['ratio_q1']:.2g},{r['ratio_q3']:.2g}] means {r['mean_ratio_median']:.3f} steps {r['steps_median']}/{r['steps_max']} kkt(over) {r['kkt_res_max_overdetermined']:.1e} kkt(all) {r['kkt_res_max_all']:.1e} shift {r['theta_shift_max']:.1e} gaps deg<{r['gap_deg_max']:.1e} nondeg>{r['gap_nondeg_min']:.1e}")
write_json(out, "data/bounded_summary.json", indent=1)
