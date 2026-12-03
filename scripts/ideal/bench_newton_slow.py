import os, sys, numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_newton.py")).read().split("mode = sys.argv")[0])
from heralding_damping import gradient, hessian, log_pS
for m, idx in ((20, 820), (30, 114), (50, 43), (50, 119)):
    insts = instances(m, idx + 1); B, n = insts[idx]
    rng = np.random.default_rng(0)
    th0 = start(B, "diagonal", rng)
    pts = [th0.copy()]
    th, info = newton(B, n.astype(float), theta0=th0, maxiter=1000, callback=lambda t: pts.append(np.array(t)))
    print(f"m={m} #{idx}: iterations {info['iterations']}, n = {n.tolist()}")
    for k, t in enumerate(pts):
        A = damped_matrix(B, t)[0]
        g = gradient(B, n.astype(float), t); S = -hessian(B, n.astype(float), t)
        step = np.linalg.solve(S, g); dec2 = g @ step
        s = sigma_max(A)
        if k + 1 < len(pts):
            realstep = np.max(np.abs(pts[k + 1] - t)); ratio = realstep / np.max(np.abs(step))
        else:
            realstep = ratio = 0
        print(f"   it {k:2d}: 1-sigma_max={1 - s:.2e}  lambda^2/2={dec2 / 2:.2e}  |full step|={np.max(np.abs(step)):.2e}  accepted fraction t={ratio:.3g}")
