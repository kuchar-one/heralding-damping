"""Brute-force check of the bounded three-mode test case: ln p_S on a dense grid of the boundary surface of Omega_mu and
on shells just inside it; discrete maxima on the boundary surface are compared with maxfind3."""
import sys, time
import numpy as np

from heralding_damping import lossy_nb as L, maxfind3 as M3
from heralding_damping.detection_common import mu_from_dB
from heralding_damping import eq2_matrix
from scipy.ndimage import maximum_filter
for eps in (0.05, 0.2):
    B = eq2_matrix([-0.8, -0.8, 0.0], {(0, 1): 3.0, (0, 2): eps, (1, 2): eps}).real
    mu = mu_from_dB(10)
    us = np.arange(-3.0, 3.0 + 1e-9, 0.01)
    t0 = time.time()
    SB = M3.bgrid3(B, us, us, mu)
    U1, U2 = np.meshgrid(us, us, indexing="ij")
    for depth in (0.0, 1e-3):
        TH = ((SB - depth)[..., None] * M3.ONE + U1[..., None] * M3.E1 + U2[..., None] * M3.E2).reshape(-1, 3)
        F = L.grid_lnp(B, TH, (4, 4, 1), 0.3, 0.0, cap=mu * (1 + 1e-9)).reshape(SB.shape)
        Fw = np.where(np.isfinite(F), F, -np.inf)
        mf = maximum_filter(Fw, size=3, mode="constant", cval=-np.inf)
        idx = [tuple(i) for i in np.argwhere((Fw == mf) & np.isfinite(Fw)) if 0 < i[0] < len(us) - 1 and 0 < i[1] < len(us) - 1]
        print(eps, "depth", depth, "time %.1f" % (time.time() - t0), "discrete maxima on surface:",
              [(np.round(TH.reshape(SB.shape + (3,))[i], 3).tolist(), round(float(Fw[i]), 5)) for i in idx])
