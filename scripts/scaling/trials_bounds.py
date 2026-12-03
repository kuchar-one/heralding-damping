"""Proposition 3 (Appendix D): bounds on the heralding probability under a squeezing bound, checked against the exact
bounded optima of trials_bounded.py.

For a pure Gaussian source of m+1 modes without displacement and with sigma_max(A) <= mu, the total photon number is
N_tot = sum_i 2 K_i over the normal modes, with K_i ~ NegBin(1/2, sigma_i^2) independent.  NegBin is stochastically
increasing in its probability parameter, so N_tot is stochastically dominated by 2K with K ~ NegBin((m+1)/2, mu^2).
  (i)   p_S <= P(K >= ceil(N/2)) = I_{mu^2}(ceil(N/2), (m+1)/2)                    (regularized incomplete beta)
  (ii)  p_S P_psi(k0 >= K0) <= P(K >= ceil((N+K0)/2)) for every K0, with P_psi the photon-number distribution of the
        heralded signal state, which does not depend on the damping; the script minimizes over K0.
  (iii) p_S <= [e (1-mu^2) (1 + N/(m+1))]^((m+1)/2) mu^N if N/(N+m+1) >= mu^2 (Chernoff bound on (i)).
Output: trials_bounds.json; console output quoted in Appendix D, Sec. V B and Suppl. Sec. S1."""
import sys, os, math, itertools
import numpy as np
from scipy.special import betainc, gammaln
from heralding_damping.data_io import read_jsonl, output_path, write_json, limit, DATA
from heralding_damping.capped_tools import random_instance

CLD = np.clongdouble


def mu_of(dB):
    g = 10 ** (dB / 10)
    return (g - 1) / (g + 1)


def dB_of(mu):
    return 10 * math.log10((1 + mu) / (1 - mu))


def ln_tail(k, m, mu):
    """ln P(K >= k) for K ~ NegBin((m+1)/2, mu^2)."""
    if k <= 0:
        return 0.0
    v = betainc(k, (m + 1) / 2, mu * mu)
    return math.log(v) if v > 0 else -math.inf


def ln_chernoff(N, m, mu):
    """ln of bound (iii), or 0 (the trivial bound) where the Chernoff parameter z would be below one."""
    if N / (N + m + 1) < mu * mu:
        return 0.0
    return min(0.0, 0.5 * (m + 1) * (1 + math.log(1 - mu * mu) + math.log(1 + N / (m + 1))) + N * math.log(mu))


def E_tensor(Bh, n):
    """Taylor coefficients of exp(z^T Bh z / 2) on the box 0..n (complex long double)."""
    m = len(n)
    shape = tuple(int(v) + 1 for v in n)
    E = np.zeros(shape, dtype=CLD)
    if m == 1:
        E[0] = 1
        for a in range(2, shape[0]):
            E[a] = CLD(Bh[0, 0]) * E[a - 2] / a
        return E
    E[0] = E_tensor(Bh[1:, 1:], n[1:])
    for a in range(shape[0] - 1):
        acc = np.zeros(shape[1:], dtype=CLD)
        if a >= 1:
            acc += CLD(Bh[0, 0]) * E[a - 1]
        for j in range(1, m):
            src = [slice(None)] * (m - 1); dst = [slice(None)] * (m - 1)
            src[j - 1] = slice(0, shape[j] - 1); dst[j - 1] = slice(1, shape[j])
            shifted = np.zeros(shape[1:], dtype=CLD)
            shifted[tuple(dst)] = E[a][tuple(src)]
            acc += CLD(Bh[0, j]) * shifted
        E[a + 1] = acc / (a + 1)
    return E


def signal_distribution(B, n):
    """Photon-number distribution of the heralded signal state for B with B_00 = 0.

    The amplitude of k signal photons is proportional to sqrt(k!) n! [z^n] (b.z)^k / k! exp(z^T B_hh z / 2)."""
    n = [int(v) for v in n]
    m, N = len(n), sum(n)
    b, Bh = B[0, 1:], B[1:, 1:]
    Erev = E_tensor(Bh, n)[(slice(None, None, -1),) * m]           # E[n - a] indexed by a
    T = Erev.copy()
    for j in range(m):
        a = np.arange(n[j] + 1)
        f = np.exp(-gammaln(a + 1).astype(np.longdouble)) * CLD(b[j]) ** a.astype(np.longdouble)
        shape = [1] * m; shape[j] = n[j] + 1
        T = T * f.reshape(shape)
    deg = sum(np.meshgrid(*[np.arange(v + 1) for v in n], indexing="ij"))
    d = np.zeros(N + 1, dtype=CLD)
    np.add.at(d, deg.ravel(), T.ravel())
    k = np.arange(N + 1)
    absd = np.abs(d)
    with np.errstate(divide="ignore"):
        w = gammaln(k + 1).astype(np.longdouble) + 2 * np.log(absd)
    w = np.where(absd > 0, w, -np.inf)
    w -= w.max()
    p = np.exp(w)
    return np.asarray(p / p.sum(), dtype=float)


def ln_target_bound(p, N, m, mu):
    """min over K0 of ln P(K >= ceil((N+K0)/2)) - ln P_psi(k0 >= K0), and the minimizing K0."""
    tail = np.cumsum(p[::-1])[::-1]
    best, arg = 0.0, 0
    for K0 in range(len(p)):
        if tail[K0] <= 1e-300:
            break
        v = ln_tail(math.ceil((N + K0) / 2), m, mu) - math.log(tail[K0])
        if v < best:
            best, arg = v, K0
    return best, arg


def logfit(N, lp, frac=0.5):
    """Slope a1 of ln(1/p) = a0 + a1 N + a2 ln N over the largest half of N, as in trials_summary.py."""
    N = np.asarray(N, float); lp = np.asarray(lp, float)
    k = max(4, int(len(N) * frac))
    A = np.vstack([N[-k:], np.log(N[-k:]), np.ones(k)]).T
    return -np.linalg.lstsq(A, lp[-k:], rcond=None)[0][0]


fams = {r["family"]: r for r in read_jsonl(os.path.join(DATA, "trials_bounded.jsonl"))}
configs = {"m1_s0.0": (np.array([[0, 1], [1, 0.0]], complex), np.array([1.0])),
           "m1_s1.0": (np.array([[0, 1], [1, 1.0]], complex), np.array([1.0]))}
for m, ninst in ((2, 12), (3, 8)):
    rng = np.random.default_rng(20260930 + m)                     # the seed of trials_bounded.py
    for inst in range(ninst):
        B, n0 = random_instance(rng, m, "complex")
        assert fams[f"m{m}_inst{inst}"]["n0"] == n0.tolist()
        configs[f"m{m}_inst{inst}"] = (B, n0)

names = limit([k for k in fams])
res, checked, viol, margin = {}, 0, [0, 0, 0], [math.inf, math.inf, math.inf]
for name in names:
    rec = fams[name]
    dist = {}
    res[name] = {}
    for row in rec["rows"]:
        if row["dB"] is None:
            continue
        mu = mu_of(row["dB"])
        out = dict(N=[], lnp=[], tail=[], target=[], K0=[], chernoff=[])
        for idx, (N, lnp) in enumerate(zip(row["N"], row["lnp"])):
            N = int(round(N))
            if name == "mN_nj1_s0":
                m = N; p = np.zeros(N + 1); p[N] = 1.0          # the signal carries N photons
            else:
                B, n0 = configs[name]
                m = len(n0)
                pat = (np.array([N]) if m == 1 else (idx + 1) * n0).astype(int)
                key = tuple(pat)
                if key not in dist:
                    dist[key] = signal_distribution(B, pat)
                p = dist[key]
            bi, bii, kii, biii = ln_tail(math.ceil(N / 2), m, mu), *ln_target_bound(p, N, m, mu), ln_chernoff(N, m, mu)
            for j, b in enumerate((bi, bii, biii)):
                viol[j] += b < lnp - 1e-9
                margin[j] = min(margin[j], b - lnp)
            checked += 1
            for key, v in zip(("N", "lnp", "tail", "target", "K0", "chernoff"), (N, lnp, bi, bii, kii, biii)):
                out[key].append(v)
        res[name][str(row["dB"])] = out

print(f"checked {checked} exact bounded optima; violations of (i), (ii), (iii): {viol}; "
      f"smallest margins ln(bound) - ln p_S^max: {margin[0]:.3f}, {margin[1]:.3f}, {margin[2]:.3f}")
summary = dict(checked=checked, violations=viol, margins=margin)
if "m1_s0.0" in res:
    r = res["m1_s0.0"]["10"]
    print(f"Fock state at 10 dB, n = {r['N'][-1]}: target bound / exact = {math.exp(r['target'][-1] - r['lnp'][-1]):.4f}, "
          f"1/(1-mu^2) = {1 / (1 - mu_of(10) ** 2):.4f}")
rates = {}
for dB in (6, 8, 10, 12):
    L = math.log(1 / mu_of(dB))
    for fam in ("m1_s0.0", "m1_s1.0", "m2", "m3"):
        keys = [k for k in res if (k == fam or k.startswith(fam + "_inst"))]
        if not keys:
            continue
        ex = [logfit(res[k][str(dB)]["N"], -np.array(res[k][str(dB)]["lnp"]) * -1) / L for k in keys]
        tb = [logfit(res[k][str(dB)]["N"], -np.array(res[k][str(dB)]["target"]) * -1) / L for k in keys]
        rates[f"{fam}@{dB}"] = dict(exact=[min(ex), max(ex)], target=[min(tb), max(tb)])
for dB in (6, 8, 10, 12):
    line = ", ".join(f"{fam} exact {v['exact'][0]:.2f}-{v['exact'][1]:.2f} target {v['target'][0]:.2f}-{v['target'][1]:.2f}"
                     for k, v in rates.items() for fam in [k.split('@')[0]] if k.endswith(f"@{dB}"))
    print(f"rates / ln(1/mu) at {dB} dB (fits a0 + a1 N + a2 ln N): {line}")
ex_all = [x for k, v in rates.items() if k.startswith(("m2@", "m3@")) for x in v["exact"]]
tb_all = [x for k, v in rates.items() if k.startswith(("m2@", "m3@")) for x in v["target"]]
if ex_all:
    print(f"random m = 2, 3 at 6-12 dB: exact rates {min(ex_all):.2f} to {max(ex_all):.2f}, target-aware bound {min(tb_all):.2f} to {max(tb_all):.2f} (in units of ln(1/mu))")
summary["rates"] = rates
diffs = []
for k in res:
    if k.startswith(("m2_", "m3_")):
        for dB in (6, 8, 10, 12):
            L = math.log(1 / mu_of(dB)); r = res[k][str(dB)]
            diffs.append(abs(logfit(r["N"], r["lnp"]) - logfit(r["N"], r["target"])) / L)
if diffs:
    # the median, a difference of two fitted rates of about 0.006, is printed with the three decimals of the maximum:
    # its fourth decimal depends on round-off in the fits and differs between machines (the paper quotes only the maximum)
    print(f"random m = 2, 3 at 6-12 dB, per configuration and bound: |rate of the target-aware bound - rate of the exact optima| "
          f"at most {max(diffs):.3f}, median {float(np.median(diffs)):.3f} (units of ln(1/mu))")
    summary["rate_difference_max_median"] = [max(diffs), float(np.median(diffs))]
# n_j = 1, m = N: bound (i) tends to one for mu^2 > 1/2, bound (ii) with K0 = N for mu^2 > 2/3; (iii) for 2e(1-mu^2)mu^2 > 1
mu_i, mu_ii = math.sqrt(0.5), math.sqrt(2 / 3)
mu_iii = math.sqrt((1 - math.sqrt(1 - 2 / math.e)) / 2)
print(f"n_j = 1, m = N: bound (i) informative up to {dB_of(mu_i):.2f} dB, bound (ii) up to {dB_of(mu_ii):.2f} dB, bound (iii) up to {dB_of(mu_iii):.2f} dB")
for dB in (7.0, 8.5, 9.5, 10.5):
    mu = mu_of(dB); N = 2000
    print(f"  {dB} dB, N = m = {N}: ln (i) = {ln_tail(N // 2, N, mu):.1f}, ln (ii) = {ln_tail(N, N, mu):.1f}")
print(f"  10 dB, N = m = 10 and 50: bound (i) = {math.exp(ln_tail(5, 10, mu_of(10))):.3f} and "
      f"{math.exp(ln_tail(25, 50, mu_of(10))):.3f}; mean photon number of m + 1 modes at the bound = "
      f"{mu_of(10) ** 2 / (1 - mu_of(10) ** 2):.3f} (m + 1)")
cross = {}
for dB, ms in ((10, (1, 2, 3, 8, 12)), (15, (2,))):
    mu = mu_of(dB)
    cross[str(dB)] = {m: 1 + max(N for N in range(1, 5000) if ln_chernoff(N, m, mu) >= -1e-12) for m in ms}
print("bound (iii) below one from N =", cross)
summary["mN_thresholds_dB"] = [dB_of(mu_i), dB_of(mu_ii), dB_of(mu_iii)]
summary["chernoff_crossovers"] = cross
write_json(dict(summary=summary, families=res), "data/trials_bounds.json")
