"""Validation of maxfind3 on three-mode sources built to have two maxima: the symmetric two-mode source s = -0.8,
nu12 = 3 with pattern (4,4), eta = 0.3, extended by a third heralding mode with weak couplings eps."""
import sys, json, time
import numpy as np

from heralding_damping import maxfind3 as M3, maxfind2 as MF
from heralding_damping.detection_common import mu_from_dB, analyze
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix
out = []
for dB in (None, 10):
    for eps, s3, n3 in ((0.05, 0.0, 1), (0.2, 0.0, 1), (0.2, 0.5, 2)):
        B = eq2_matrix([-0.8, -0.8, s3], {(0, 1): 3.0, (0, 2): eps, (1, 2): eps}).real
        t0 = time.time()
        P = M3.Problem3(B, (4, 4, n3), 0.3, 0.0, mu_from_dB(dB))
        res = M3.find_maxima3(P)
        # in the order of theta_1 - theta_2: find_maxima3 lists the maxima by height, and the equally high mirror-image
        # maxima would otherwise appear in an order that depends on round-off
        mx = [(np.round(q["theta"], 3).tolist(), round(float(q["f"]), 5), q["kind"])
              for q in sorted(res["maxima"], key=lambda q: q["theta"][0] - q["theta"][1])]
        rec = dict(dB=dB, eps=eps, s3=s3, n3=n3, n_max=len(mx), maxima=mx, time=round(time.time() - t0, 1))
        out.append(rec); print(rec, flush=True)
json.dump(out, open(output_path("data/detection_m3_validate.json"), "w"), indent=1)
