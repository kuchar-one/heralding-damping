"""Three heralding modes under loss with a squeezing bound: the configurations of Sec. 5 of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), with patterns
(n,n,n), and random instances; all local maxima by maxfind3."""
import sys, os, json, itertools, time
import numpy as np

from heralding_damping import maxfind3 as M3
from heralding_damping.detection_common import mu_from_dB, dB_from_sigma, singular_values
from heralding_damping import eq2_matrix
from heralding_damping.data_io import output_path, limit
mode = sys.argv[1]
out = output_path(f"data/detection_m3_{mode}.jsonl")
done = set()
if os.path.exists(out):
    for line in open(out):
        done.add(json.loads(line)["key"])
items = []
if mode == "qst":
    three = {"a": ((6/7, -5/11, 2/3), (1j, 1j, 1j)), "b": ((6/7, -5/11, 2/3), (1, 1, 1)), "c": ((1, 1, 1), (2, 2, 2))}
    for name, (nu, s) in three.items():
        B = eq2_matrix(list(s), {(0, 1): nu[0], (0, 2): nu[1], (1, 2): nu[2]})
        if np.max(np.abs(B.imag)) == 0: B = B.real
        for nn in (1, 2, 3):
            for eta in (0.1, 0.3, 0.5, 0.7, 0.9):
                for dB in (None, 6, 8, 10, 12, 15, 20):
                    items.append((f"{name}|{nn}|{eta}|{dB}", (B, (nn, nn, nn), eta, 0.0, dB)))
else:
    N = int(sys.argv[2]); seed = int(sys.argv[3])
    rng = np.random.default_rng(seed)
    for inst in range(N):
        kind = "real" if rng.random() < 0.5 else "complex"
        sc = rng.choice([0.3, 1.0, 2.0])
        if kind == "real":
            s = rng.normal(size=3) * sc; nu = rng.normal(size=(3, 3)) * sc
        else:
            s = sc * (rng.normal(size=3) + 1j * rng.normal(size=3)) / np.sqrt(2); nu = sc * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) / np.sqrt(2)
        B = eq2_matrix(s, nu)
        if kind == "real": B = B.real
        n = tuple(int(v) for v in rng.integers(1, 4, size=3))
        for eta in (0.3, 0.6, 0.9):
            for dB in (None, 8, 12, 16):
                items.append((f"{inst}|{eta}|{dB}", (B, n, eta, 0.0, dB)))
with open(out, "a") as fh:
    for key, (B, n, eta, delta, dB) in limit(items):
        if key in done:
            continue
        t0 = time.time()
        P = M3.Problem3(B, n, eta, delta, mu_from_dB(dB))
        res = M3.find_maxima3(P)
        maxima = []
        for q in res["maxima"]:
            sv = singular_values(np.asarray(B), q["theta"])
            maxima.append(dict(theta=[float(x) for x in q["theta"]], lnp=float(q["f"]), kind=q["kind"], smax=float(sv[0]), s2=float(sv[1]),
                               dB=dB_from_sigma(min(sv[0], 1 - 1e-16)), corner=bool(dB is not None and sv[1] > P.mu * (1 - 1e-6))))
        rec = dict(key=key, n=list(n), eta=eta, dB=dB, n_max=len(maxima), maxima=maxima, n_candidates=len(res["candidates"]),
                   grid_edge=any(c["grid_edge"] for c in res["candidates"]), time=time.time() - t0)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
print("done")
