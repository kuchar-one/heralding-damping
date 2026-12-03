"""Summaries of the imperfect-detection scans quoted in the paper (Sec. VI, Suppl. Sec. S4 and Table S2):
random two-mode sources (loss, dark counts), perturbed symmetric sources, the configurations of Fiurasek, QST 11,
035074 (2026) (loss, dark counts), the symmetric broad scan, three heralding modes, the mean-matching heuristic and the
fidelity check.  Writes detection_summary.json."""
import json, os, collections
import numpy as np
from heralding_damping.data_io import read_jsonl, write_json, DATA
S = DATA

def load(name):
    return read_jsonl(os.path.join(S, name))

out = {}
# random two-mode sources
for mode, name in (("loss", "detection_random_loss_m2_s11.jsonl"), ("dark", "detection_random_dark_m2_s12.jsonl")):
    R = load(name)
    if not R:
        continue
    multi = [r for r in R if r["n_max"] >= 2]
    none = [r for r in R if r["n_max"] == 0]
    d = dict(cases=len(R), instances=len({r["inst"] for r in R}), multi_cases=len(multi),
             multi_instances=sorted({r["inst"] for r in multi}), multi_kinds=dict(collections.Counter(r["kind"] for r in multi)),
             multi_etas=sorted({r["eta"] for r in multi}), multi_deltas=sorted({r["delta"] for r in multi}),
             multi_unbounded=sum(r["dB"] is None for r in multi),
             multi_bounds=[min([r["dB"] for r in multi if r["dB"] is not None], default=None), max([r["dB"] for r in multi if r["dB"] is not None], default=None)],
             no_maximum_cases=len(none), no_maximum_bounds=sorted({r["dB"] for r in none}, key=lambda x: -1 if x is None else x),
             no_maximum_deltas=sorted({r["delta"] for r in none}), grid_edge=sum(r["grid_edge"] for r in R),
             three_or_more=sum(r["n_max"] >= 3 for r in R))
    out[f"random_{mode}"] = d
# perturbed symmetric sources
T = load("detection_targeted.jsonl")
if T:
    multi = [r for r in T if r["n_max"] >= 2]
    fam = lambda v: v.rstrip("0123456789.-")
    gaps = np.array([r["gap_best_second"] for r in multi])
    out["targeted"] = dict(cases=len(T), multi=len(multi), three=sum(r["n_max"] >= 3 for r in T),
                           max_eta_bounded=max(r["eta"] for r in multi if r["dB"] is not None),
                           bounds_at_max_eta=sorted({r["dB"] for r in multi if r["dB"] is not None and r["eta"] == max(q["eta"] for q in multi if q["dB"] is not None)}),
                           max_eta_unbounded=max(r["eta"] for r in multi if r["dB"] is None),
                           min_dB_at_maxima_unbounded=min(min(m["dB"] for m in r["maxima"]) for r in multi if r["dB"] is None),
                           complex_corner_maxima=sum(m["corner"] for r in multi if r["variant"].startswith("phase") for m in r["maxima"]),
                           gap_median=float(np.median(gaps)), frac_gap_above_1=float(np.mean(gaps > 1)), gap_max=float(gaps.max()))
    # the variants s2 = s1 + eps and asymmetric patterns break the exchange symmetry of the heralding modes; the variant
    # with a common complex phase of s_1 = s_2 keeps it (its several maxima are mostly mirror images of equal height)
    def group_stats(sel):
        m = [r for r in multi if sel(r["variant"])]
        g = np.array([r["gap_best_second"] for r in m])
        mb = [r for r in m if r["dB"] is not None]; mu_ = [r for r in m if r["dB"] is None]
        top = max(r["eta"] for r in mb)
        return dict(cases=sum(sel(r["variant"]) for r in T), multi=len(m), max_eta_bounded=top,
                    bounds_at_max_eta=sorted({r["dB"] for r in mb if r["eta"] == top}), max_eta_unbounded=max(r["eta"] for r in mu_),
                    min_dB_at_maxima_unbounded=min(min(q["dB"] for q in r["maxima"]) for r in mu_),
                    corner_maxima=sum(q["corner"] for r in m for q in r["maxima"]), mirror_ties=int(np.sum(g < 1e-9)),
                    gap_median=float(np.median(g)), frac_gap_above_1=float(np.mean(g > 1)))
    out["targeted"]["symmetry_broken"] = group_stats(lambda v: v.startswith(("eps", "pat")))
    out["targeted"]["common_phase"] = group_stats(lambda v: v.startswith("phase"))
# configurations of the QST paper
for mode in ("loss", "dark"):
    Q = load(f"detection_qst_{mode}.jsonl")
    if Q:
        out[f"qst_{mode}"] = dict(cases=len(Q), multi=sum(r["n_max"] >= 2 for r in Q), no_maximum=sum(r["n_max"] == 0 for r in Q),
                                  no_maximum_bounds=sorted({r["dB"] for r in Q if r["n_max"] == 0}, key=lambda x: -1 if x is None else x),
                                  no_maximum_deltas=sorted({r["delta"] for r in Q if r["n_max"] == 0}))
Q = load("detection_qst_loss.jsonl")
if Q:
    sq = collections.defaultdict(list)
    for r in Q:
        if r["dB"] is None:
            sq[r["eta"]].append(r["maxima"][0]["dB"])
    out["qst_loss"]["unbounded_squeezing_median_by_eta"] = {str(k): float(np.median(v)) for k, v in sorted(sq.items())}
# symmetric broad scan
Y = load("detection_symmetric_p0of2.jsonl") + load("detection_symmetric_p1of2.jsonl")
if Y:
    multi = [r for r in Y if r["n_max"] >= 2 or (r.get("axis_saddle") or {}).get("saddle")]
    unb = [r for r in multi if r["dB"] is None and r["maxima"]]
    out["symmetric"] = dict(cases=len(Y), multi=len(multi),
                            sources_with_multi=len({r["key"].rsplit("|", 2)[0] for r in multi}),
                            lowest_bound_with_multi=min([r["dB"] for r in multi if r["dB"] is not None], default=None),
                            max_eta_by_bound={str(d): max([r["eta"] for r in multi if r["dB"] == d], default=None) for d in [None] + list(range(1, 31))},
                            unbounded_min_dB_at_maxima=min([min(m["dB"] for m in r["maxima"]) for r in unb], default=None))
    low = [r for r in multi if r["dB"] is not None and r["dB"] <= 4]
    out["symmetric"].update(
        multi_unbounded=len(unb), max_eta_unbounded=max([r["eta"] for r in unb], default=None),
        max_eta_bounded=max([r["eta"] for r in multi if r["dB"] is not None], default=None),
        multi_low_bounds=len(low), low_bound_sources=sorted({tuple(r["key"].split("|")[:3]) for r in low}),
        low_bound_max_eta=max([r["eta"] for r in low], default=None),
        n_max_counts={str(k): v for k, v in sorted(collections.Counter(r["n_max"] for r in Y).items())},
        saddle_without_second_found=sum(1 for r in multi if r["n_max"] < 2),
        three_or_more=sum(1 for r in Y if r["n_max"] >= 3))
# three heralding modes
for mode in ("qst", "random"):
    M = load(f"detection_m3_{mode}.jsonl")
    if M:
        out[f"m3_{mode}"] = dict(cases=len(M), multi=sum(r["n_max"] >= 2 for r in M), no_maximum=sum(r["n_max"] == 0 for r in M),
                                 grid_edge=sum(r["grid_edge"] for r in M))
# heuristic
H = load("detection_heuristic_m2_s31.jsonl")
if H:
    rows = [x for r in H for x in r["rows"]]
    def st(sel, key):
        v = np.array([x[key] for x in sel if x[key] is not None])
        return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()), min=float(v.min()))
    out["heuristic"] = dict(instances=len(H), multi=sum(x["n_max"] >= 2 for x in rows),
                            unbounded=dict(ideal=st([x for x in rows if x["dB"] is None], "loss_ideal"), detected=st([x for x in rows if x["dB"] is None], "loss_detected")),
                            bounded=dict(ideal=st([x for x in rows if x["dB"] is not None], "loss_ideal"), detected=st([x for x in rows if x["dB"] is not None], "loss_detected")),
                            all_detected=st(rows, "loss_detected"))
# fidelity
F = load("detection_fidelity_qst.jsonl")
if F:
    gain = np.array([r["p_lossy"] / r["p_ideal"] for r in F]); dF = np.array([r["F_lossy"] - r["F_ideal"] for r in F])
    out["fidelity"] = dict(cases=len(F), p_gain_max=float(gain.max()), p_gain_min=float(gain.min()), dF_min=float(dF.min()), dF_max=float(dF.max()),
                           F_range_eta099=[float(min(r["F_ideal"] for r in F if r["eta"] == 0.99)), float(max(r["F_ideal"] for r in F if r["eta"] == 0.99))],
                           truncation=float(max(abs(r["F_ideal_K90"] - r["F_ideal"]) for r in F)), multi=sum(r["n_max"] >= 2 for r in F))
write_json(out, "data/detection_summary.json", indent=1)
print(json.dumps(out, indent=1))
