"""Polynomial route (Sec. S5 of an earlier version, not in the arXiv version): dimension of the set where J(X) = I - B K B^dag K, K = diag(1, X_1, ..., X_m), has corank
at least two, for configurations of the form of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026) (B_00 = 0, B_0j = 1), with random control
parameters whose real and imaginary parts are drawn uniformly from {-2, -1.9, ..., 2} (imaginary parts zero for real B),
computed exactly in Singular (Groebner basis of the m x m minors over Q(i)).
Every point of this set solves the extremal equations Q_j = 0 for every pattern.

Requires the executable `Singular` (e.g. `apt install singular`).  Prints dim and vdim of the ideal:
dim -1 = empty, dim 0 with vdim = number of points, dim d > 0 = d-dimensional set.
    python extras/polynomial_route/algebra_corank2.py            # m = 2, 3, 4, complex and real B, seeds 1, 2, 3 (about 10 s)
    python extras/polynomial_route/algebra_corank2.py m seed [real]
"""
import sys, random, subprocess, time
from fractions import Fraction as Fr
def run(m, seed, real):
    rng = random.Random(seed)
    def rnd():
        re_ = Fr(rng.randint(-20, 20), 10); im_ = Fr(0) if real else Fr(rng.randint(-20, 20), 10)
        return re_, im_
    B = [[(Fr(0), Fr(0))] * (m + 1) for _ in range(m + 1)]
    for j in range(1, m + 1):
        B[0][j] = B[j][0] = (Fr(1), Fr(0))
        B[j][j] = rnd()
        for k in range(j + 1, m + 1):
            B[j][k] = B[k][j] = rnd()
    def s(z, conj=False):
        re_, im_ = z
        if conj: im_ = -im_
        return f"({re_.numerator}/{re_.denominator}+({im_.numerator}/{im_.denominator})*i)"
    xs = [f"x{j+1}" for j in range(m)]
    Bs = ",".join(s(B[a][b]) for a in range(m + 1) for b in range(m + 1))
    BHs = ",".join(s(B[b][a], conj=True) for a in range(m + 1) for b in range(m + 1))
    Kd = ",".join(["1"] + xs)
    script = f"""LIB "matrix.lib";
    ring r = (0,i), ({','.join(xs)}), dp;
    minpoly = i^2+1;
    matrix B[{m+1}][{m+1}] = {Bs};
    matrix BH[{m+1}][{m+1}] = {BHs};
    matrix K[{m+1}][{m+1}];
    K[1,1] = 1;
    """ + "".join(f"K[{j+2},{j+2}] = x{j+1};\n" for j in range(m)) + f"""matrix W = unitmat({m+1}) - B*K*BH*K;
    ideal I2 = minor(W, {m});
    ideal G = std(I2);
    print("corank>=2 locus: dim " + string(dim(G)) + ", vdim " + string(vdim(G)));
    quit;
    """
    t0 = time.time()
    out = subprocess.run(["Singular", "-q"], input=script, capture_output=True, text=True)
    print(f"m={m} seed={seed} {'real' if real else 'complex'} B:", out.stdout.strip(), out.stderr.strip()[:300], f"({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        run(int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "real")
    else:
        for real in (False, True):
            for m in (2, 3, 4):
                for seed in (1, 2, 3):
                    run(m, seed, real)
