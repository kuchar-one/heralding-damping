"""Brute-force check of maxfind3 for the unbounded three-mode test source: exact ln p_S on a dense 3-D grid and all discrete
local maxima (26-neighborhood) inside Omega."""
import sys, time
import numpy as np

from heralding_damping import lossy_nb as L
from heralding_damping import eq2_matrix
from scipy.ndimage import maximum_filter
for eps, s3, n3 in ((0.05, 0.0, 1), (0.2, 0.0, 1)):
    B = eq2_matrix([-0.8, -0.8, s3], {(0, 1): 3.0, (0, 2): eps, (1, 2): eps}).real
    g = np.arange(-3.0, -0.6, 0.015)
    T1, T2, T3 = np.meshgrid(g, g, g, indexing="ij")
    TH = np.stack([T1.ravel(), T2.ravel(), T3.ravel()], axis=1)
    t0 = time.time()
    F = L.grid_lnp(B, TH, (4, 4, n3), 0.3, 0.0, cap=1.0).reshape(T1.shape)
    Fw = np.where(np.isfinite(F), F, -np.inf)
    mf = maximum_filter(Fw, size=3, mode="constant", cval=-np.inf)
    idx = np.argwhere((Fw == mf) & np.isfinite(Fw))
    inner = [tuple(i) for i in idx if all(0 < i[k] < len(g) - 1 for k in range(3))]
    print(eps, s3, n3, "grid", F.shape, "time %.1f" % (time.time() - t0), "discrete interior maxima:",
          [(np.round([g[i[0]], g[i[1]], g[i[2]]], 3).tolist(), round(float(Fw[i]), 6)) for i in inner][:6],
          "count", len(inner), "edge maxima", len(idx) - len(inner))

# refine every discrete maximum with the exact-derivative interior refinement of maxfind3
from heralding_damping import maxfind3 as M3
for eps, s3, n3 in ((0.05, 0.0, 1), (0.2, 0.0, 1)):
    B = eq2_matrix([-0.8, -0.8, s3], {(0, 1): 3.0, (0, 2): eps, (1, 2): eps}).real
    g = np.arange(-3.0, -0.6, 0.015)
    T1, T2, T3 = np.meshgrid(g, g, g, indexing="ij")
    TH = np.stack([T1.ravel(), T2.ravel(), T3.ravel()], axis=1)
    F = L.grid_lnp(B, TH, (4, 4, n3), 0.3, 0.0, cap=1.0).reshape(T1.shape)
    Fw = np.where(np.isfinite(F), F, -np.inf)
    mf = maximum_filter(Fw, size=3, mode="constant", cval=-np.inf)
    idx = np.argwhere((Fw == mf) & np.isfinite(Fw))
    P = M3.Problem3(B, (4, 4, n3), 0.3, 0.0, 1.0)
    ends = []
    for i in idx:
        th0 = np.array([g[i[0]], g[i[1]], g[i[2]]])
        r = M3.refine_interior3(P, th0)
        ends.append((np.round(r["theta"], 4).tolist(), round(float(r["f"]), 7), bool(r["is_max"])))
    uniq = []
    for e in ends:
        if not any(np.max(np.abs(np.array(e[0]) - np.array(u[0]))) < 1e-3 for u in uniq):
            uniq.append(e)
    print(eps, "refined endpoints:", uniq)
