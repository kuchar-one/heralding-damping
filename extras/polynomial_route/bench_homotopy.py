"""
Cost of the algebraic route: all complex roots of the extremal equations by homotopy continuation.

For sources of the form eq2_matrix (B_00 = 0, B_0j = 1) with random complex control parameters (s_j, nu_jk standard complex normal)
and random patterns n_j in {1, ..., 9}, the extremal equations

    Q_j(X) = 2 n_j F(X) + X_j dF/dX_j = 0,   F(X) = det(I - B K B^dag K),   K = diag(1, X),

are solved with PHCpack (phc -b, blackbox solver, double precision) for m = 2, ..., m_max.
Recorded per instance: the root counts reported by PHCpack (total degree, linear-product
Bezout number, mixed volume), the number of paths tracked, the numbers of finite regular,
singular and real solutions, solutions at infinity and failures, the wall-clock time, and the
physical roots (X real and positive, sigma_max(Lambda B Lambda) < 1), which are compared with
the optimum found by Newton's method.

Requires the executable `phc` (PHCpack, https://github.com/janverschelde/PHCpack; on Debian and
Ubuntu `apt install phcpack`).  Writes bench_homotopy.json.
    python extras/polynomial_route/bench_homotopy.py [m_max] [instances_per_m] [threads] [output.json]
"""
from __future__ import annotations
import itertools, json, math, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max, mean_photon_numbers


def F_coefficients(B):
    """Coefficient tensor C[i_1, ..., i_m] of F(X) = det(I - B K B^dag K), i_j in {0, 1, 2}.

    F has degree at most two in each X_j, so its values on {-1, 0, 1}^m determine it."""
    m = B.shape[0] - 1
    vals = np.empty((3,) * m)
    for idx in itertools.product(range(3), repeat=m):
        K = np.diag(np.concatenate(([1.0], np.array(idx, float) - 1.0)))
        M = np.eye(m + 1) - B @ K @ B.conj().T @ K
        vals[idx] = np.real(np.linalg.det(M))
    # values at (-1, 0, 1) -> coefficients of (1, x, x^2), applied along every axis
    T = np.array([[0.0, 1.0, 0.0], [-0.5, 0.0, 0.5], [0.5, -1.0, 0.5]])
    C = vals
    for ax in range(m):
        C = np.moveaxis(np.tensordot(T, np.moveaxis(C, ax, 0), axes=(1, 0)), 0, ax)
    return C


def F_eval(C, X):
    m = C.ndim
    val = 0.0
    for idx in itertools.product(range(3), repeat=m):
        if C[idx] != 0.0:
            val += C[idx] * np.prod([X[j] ** idx[j] for j in range(m)])
    return val


def W_matrix(B, X):
    K = np.diag(np.concatenate(([1.0], X)))
    return np.eye(len(X) + 1) - B @ K @ B.conj().T @ K


def Q_and_jacobian(C, n, X):
    """Q_j(X) = sum_i (2 n_j + i_j) C[i] X^i and its Jacobian, vectorised over the monomials."""
    m = C.ndim
    exps = np.array(list(itertools.product(range(3), repeat=m)))            # T x m
    coef = C.reshape(-1)
    powers = np.stack([np.ones(m, complex), X, X ** 2], axis=1)            # m x 3, X_l^e
    mono_parts = powers[np.arange(m)[None, :], exps]                        # T x m
    mono = np.prod(mono_parts, axis=1)
    weights = 2 * np.asarray(n, float)[:, None] + exps.T                    # m x T
    val = (weights * coef[None, :]) @ mono
    J = np.zeros((m, m), complex)
    for k in range(m):
        d = exps[:, k] > 0
        parts = mono_parts[d].copy()
        parts[:, k] = exps[d, k] * powers[k, exps[d, k] - 1]
        J[:, k] = (weights[:, d] * coef[None, d]) @ np.prod(parts, axis=1)
    return val, J


def refine_root(C, n, X, maxit=30):
    """Newton's method on Q(X) = 0 from a path end point; ok if it converges to a regular root."""
    Y = np.array(X, dtype=complex)
    for _ in range(maxit):
        v, J = Q_and_jacobian(C, n, Y)
        try:
            step = np.linalg.solve(J, -v)
        except np.linalg.LinAlgError:
            return Y, False
        Y = Y + step
        if not np.all(np.isfinite(Y)):
            return Y, False
        if np.max(np.abs(step)) < 1e-13 * max(1.0, np.max(np.abs(Y))):
            v, J = Q_and_jacobian(C, n, Y)
            return Y, np.linalg.cond(J) < 1e10
    return Y, False


def phc_system(C, n):
    """PHCpack input for Q_j = (2 n_j + i_j) C[i] X^i."""
    m = C.ndim
    lines = [str(m)]
    for j in range(m):
        terms = []
        for idx in itertools.product(range(3), repeat=m):
            c = (2 * n[j] + idx[j]) * C[idx]
            if abs(c) < 1e-14 * np.abs(C).max():
                continue
            mono = "".join(f"*x{k + 1}^{idx[k]}" for k in range(m) if idx[k] > 0)
            terms.append(f"{c:+.17E}{mono}")
        lines.append(" " + "\n ".join(terms) + ";")
    return "\n".join(lines) + "\n"


def parse_phc(text, m, listing="tracked"):
    """Root counts, PHCpack's own summary of the first refined solution list, and the end points of the paths.

    PHCpack lists every solution at t = 1 twice: after path tracking and again after root refinement.  With
    listing="tracked" (the default) only the first list is read, so there is exactly one end point per path;
    listing="all" reads every 'the solution for t :' entry at t = 1."""
    out = {}
    for key, pat in [("total_degree", r"total degree\s*:\s*(\d+)"),
                     ("linear_product_bezout", r"general linear-product Bezout number\s*:\s*(\d+)"),
                     ("mixed_volume", r"\bmixed volume\s*:\s*(\d+)"),
                     ("start_solutions", r"START SOLUTIONS :\s*\n\s*(\d+)\s+\d+")]:
        mm = re.search(pat, text)
        if mm:
            out[key] = int(mm.group(1))
    summary = re.search(r"A list of (\d+) solutions has been refined :(.*?)={20}", text, re.S)
    if summary:
        out["phc_listed"] = int(summary.group(1))
        for key, pat in [("phc_regular", r"regular solutions\s*:\s*(\d+)"),
                         ("phc_singular", r"singular solutions\s*:\s*(\d+)"),
                         ("phc_at_infinity", r"solutions at infinity\s*:\s*(\d+)"),
                         ("phc_failures", r"failures\s*:\s*(\d+)")]:
            mm = re.search(pat, summary.group(2))
            if mm:
                out[key] = int(mm.group(1))
    sols = []
    lines = text.splitlines()
    lo, hi = 0, len(lines)
    if listing == "tracked":
        heads = [i for i, line in enumerate(lines) if line.startswith("THE SOLUTIONS")]
        if heads:
            lo = heads[0]
            hi = heads[1] if len(heads) > 1 else len(lines)
    for i, line in enumerate(lines):
        if i < lo or i >= hi or not line.strip().startswith("the solution for t"):
            continue
        tline = next((lines[k] for k in range(i - 1, max(i - 4, -1), -1) if lines[k].startswith("t :")), None)
        if tline is None or abs(float(tline.split()[2]) - 1.0) > 1e-12:
            continue
        X = np.zeros(m, dtype=complex)
        for k in range(i + 1, i + 1 + m):
            name, vals = lines[k].split(":")
            re_, im_ = vals.split()[:2]
            X[int(name.strip()[1:]) - 1] = float(re_) + 1j * float(im_)
        sols.append(X)
    out["solutions"] = sols
    return out


def run_instance(m, rng, threads, keep_dir=None, reuse_output=None):
    s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
    nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
    n = rng.integers(1, 10, size=m)
    B = eq2_matrix(s, nu)
    C = F_coefficients(B)
    work = tempfile.mkdtemp(prefix="phc_")
    fin, fout = os.path.join(work, "sys.in"), os.path.join(work, "sys.out")
    open(fin, "w").write(phc_system(C, n))
    if reuse_output is None:
        cmd = ["phc", "-b"] + ([f"-t{threads}"] if threads > 1 else []) + [fin, fout]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        shutil.copy(reuse_output, fout)
    text = open(fout).read()
    wall = float(re.findall(r"The total elapsed wall clock time is\s+(\S+)\s+seconds", text)[-1])
    res = parse_phc(text, m)
    # classify the end points: refined isolated roots with F != 0, points of the corank-2 locus
    # of I - B K B^dag K (singular points of det J = 0, which solve Q_j = 0 for every pattern),
    # and paths that did not converge
    roots, on_locus, other = [], [], []
    def new_point(Y, pts):
        return not any(np.max(np.abs(Y - R)) < 1e-6 * max(1.0, np.max(np.abs(Y))) for R in pts)
    endpoints = res.pop("solutions")
    distinct = []
    for X in endpoints:
        if np.all(np.isfinite(X)) and new_point(X, distinct):
            distinct.append(X)
    for X in distinct:
        if not np.all(np.isfinite(X)):
            continue
        sv = np.linalg.svd(W_matrix(B, X), compute_uv=False)
        if sv[-2] < 1e-5 * sv[0]:
            if new_point(X, on_locus):
                on_locus.append(X)
            continue
        Y, ok = refine_root(C, n, X)
        if not ok:
            if new_point(X, other):
                other.append(X)
            continue
        if new_point(Y, roots):
            roots.append(Y)
    res.update(endpoints_parsed=len(endpoints), distinct_endpoints=len(distinct), isolated_roots=len(roots),
               distinct_endpoints_on_corank2_locus=len(on_locus), distinct_unresolved_endpoints=len(other))
    phys = []
    for Y in roots:
        if np.max(np.abs(Y.imag)) > 1e-9 * max(1.0, np.max(np.abs(Y))) or np.any(Y.real <= 0):
            continue
        if sigma_max(damped_matrix(B, np.log(Y.real))[0]) < 1.0:
            phys.append(Y.real)
    th, val, info = maximize(B, n)
    Xn = np.exp(th)
    dist = [float(np.max(np.abs(p - Xn) / Xn)) for p in phys]
    if keep_dir:
        shutil.copy(fout, os.path.join(keep_dir, f"phc_m{m}.out"))
    shutil.rmtree(work)
    return dict(m=m, n=n.tolist(), wall_seconds=wall, physical_roots=len(phys),
                physical_root_rel_distance_to_newton=dist, newton_iterations=info["iterations_total"],
                **res)


if __name__ == "__main__":
    m_max = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    per_m = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if shutil.which("phc") is None:
        sys.exit("phc (PHCpack) not found")
    rng = np.random.default_rng(20260916 + m_max)
    out_name = sys.argv[4] if len(sys.argv) > 4 else "bench_homotopy.json"
    rows = []
    m_min = int(os.environ.get("M_MIN", "2"))
    reuse = os.environ.get("REUSE")          # analyse an existing PHCpack output (one instance)
    for m in range(m_min, m_max + 1):
        for k in range(per_m):
            r = run_instance(m, rng, threads, reuse_output=reuse)
            rows.append(r)
            print(f"m={m} n={r['n']} start={r.get('start_solutions')} TD={r.get('total_degree')} "
                  f"MV={r.get('mixed_volume')} phc: listed={r.get('phc_listed')} regular={r.get('phc_regular')} "
                  f"singular={r.get('phc_singular')} fail={r.get('phc_failures')} | parsed={r['endpoints_parsed']} "
                  f"isolated roots={r['isolated_roots']} on corank-2 locus={r['distinct_endpoints_on_corank2_locus']} "
                  f"unresolved={r['distinct_unresolved_endpoints']} physical={r['physical_roots']} "
                  f"dist={r['physical_root_rel_distance_to_newton']} time={r['wall_seconds']:.1f}s", flush=True)
            json.dump(dict(description=__doc__,
                           multihomogeneous_bezout={m: 2 ** m * math.factorial(m) for m in range(1, m_max + 1)},
                           rows=rows), open(out_name, "w"), indent=1)
