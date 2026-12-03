"""branches.pdf (not in the arXiv version; Fig. S4 of an earlier version): the control parameters of Fig. 3 with the pattern n = (3, 2), in the plane of the
damping parameters X_j = e^{theta_j}, continued to negative X_j (Fig. 3 itself uses the pattern (1, 1)).

(a) Real B (s_1 = 2/5, s_2 = -3/10, nu_12 = 3/5): det J = det(I - BK) det(I + BK), K = diag(1, X_1, X_2).  The two
    factors vanish on two hyperbolae, which cross at two points.  There BK has the eigenvalues +1 and -1, J has a
    two-dimensional kernel, and every Q_j = (X_j d/dX_j + 2 n_j) det J vanishes, whatever the pattern.  One crossing is
    the corner of Omega of Fig. 3.
(b) The same with s_j replaced by i s_j: det J does not factor, and det J = d det J/dX_1 = d det J/dX_2 = 0 has no
    solution (its Groebner basis is {1}), so the curve det J = 0 has no singular point.
In both panels: the admissible set Omega (X_j > 0, sigma_max(A) < 1), level lines of p_S in Omega, the physical root of
Q_1 = Q_2 = 0 (the maximum of p_S) and the other real roots.  The roots are computed exactly: lexicographic Groebner
basis over Q or Q(i) with SymPy, numerical roots of the eliminant, back substitution.  The physical root is compared
with the optimum of Newton's method.  Results are written to branches.json and printed."""
import json, os, sys
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix, maximize, sigma_max, damped_matrix
plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'axes.titlesize': 9})

X1, X2 = sp.symbols('X1 X2', real=True)
N_PAT = (3, 2)
S1, S2, NU = sp.Rational(2, 5), sp.Rational(-3, 10), sp.Rational(3, 5)


def analyse(s1, s2, nu):
    B = sp.Matrix([[0, 1, 1], [1, s1, nu], [1, nu, s2]])
    is_real = all(sp.im(e) == 0 for e in B)
    K = sp.diag(1, X1, X2)
    detJ = sp.expand((sp.eye(3) - B * K * B.H * K).det())
    Q = [sp.expand(X * sp.diff(detJ, X) + 2 * nj * detJ) for X, nj in zip((X1, X2), N_PAT)]
    dom = 'QQ' if is_real else 'QQ<I>'
    G = sp.groebner(Q, X1, X2, order='lex', domain=dom)
    elim = [g for g in G.exprs if g.free_symbols <= {X2}][-1]
    roots = []
    for r2 in sp.Poly(elim, X2).nroots(n=30, maxsteps=500):
        cands = [sp.Poly(g.subs(X2, r2), X1) for g in G.exprs if X1 in g.free_symbols]
        cands = [c for c in cands if c.degree() > 0]
        g1 = min(cands, key=lambda c: c.degree())
        for r1 in g1.nroots(n=30, maxsteps=500):
            if all(abs(complex(q.subs({X1: r1, X2: r2}))) < 1e-15 * (1 + abs(complex(r1))) ** 4 * (1 + abs(complex(r2))) ** 4 * 1e6
                   for q in Q):
                roots.append((complex(r1), complex(r2)))
    Bn = np.array(B.evalf(), dtype=complex)
    out = dict(B=[[str(e) for e in row] for row in B.tolist()], detJ=str(detJ), Q=[str(q) for q in Q],
               eliminant_degree=int(sp.Poly(elim, X2).degree()), roots=[])
    for r1, r2 in roots:
        real = abs(r1.imag) < 1e-9 and abs(r2.imag) < 1e-9
        pos = real and r1.real > 0 and r2.real > 0
        sm = sigma_max(damped_matrix(Bn, np.log([r1.real, r2.real]))[0]) if pos else None
        out['roots'].append(dict(X=[r1.real, r2.real], imag=[r1.imag, r2.imag], real=bool(real), positive=bool(pos),
                                 smax=sm, physical=bool(pos and sm < 1 - 1e-12)))
    if is_real:
        Em = sp.expand((sp.eye(3) - B * K).det()); Ep = sp.expand((sp.eye(3) + B * K).det())
        assert sp.expand(Em * Ep - detJ) == 0
        out['det_I_minus_BK'], out['det_I_plus_BK'] = str(Em), str(Ep)
        out['crossings'] = []
        for sol in sp.solve([Em, Ep], [X1, X2], dict=True):
            x = [float(sol[X1]), float(sol[X2])]
            ev = np.sort(np.linalg.eigvals(Bn @ np.diag([1.0, *x])).real)
            out['crossings'].append(dict(X=x, eig_BK=list(ev)))
    else:
        Gs = sp.groebner([detJ, sp.diff(detJ, X1), sp.diff(detJ, X2)], X1, X2, order='lex', domain=dom)
        out['singular_points_groebner'] = [str(g) for g in Gs.exprs]
        out['factors'] = str(sp.factor_list(detJ, extension=sp.I))
    theta, val, info = maximize(Bn, np.array(N_PAT, float), tol=1e-14)
    out['newton_X'] = list(np.exp(theta)); out['newton_residual'] = info['residual']
    return out, Bn


def fields(Bn, XX1, XX2):
    """det J, det(I -+ BK), sigma_max and ln p_S (up to a constant) on a grid of real X_1, X_2."""
    K = np.zeros(XX1.shape + (3, 3), dtype=complex)
    K[..., 0, 0] = 1; K[..., 1, 1] = XX1; K[..., 2, 2] = XX2
    I = np.eye(3); M = Bn @ K
    dJ = np.linalg.det(I - M @ Bn.conj().T @ K).real
    Em = np.linalg.det(I - M).real; Ep = np.linalg.det(I + M).real
    Lam = np.sqrt(np.abs(K))
    smax = np.linalg.svd(Lam @ Bn @ Lam, compute_uv=False)[..., 0]
    phys = (XX1 > 0) & (XX2 > 0) & (smax < 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        lnp = np.where(phys, N_PAT[0] * np.log(np.abs(XX1)) + N_PAT[1] * np.log(np.abs(XX2)) + 0.5 * np.log(np.abs(dJ)), np.nan)
    return dJ, Em, Ep, smax, phys, lnp


LEVELS = [-4, -2, -1, -0.5, -0.2, -0.05]
OMEGA = '#d9e2f2'


def draw_common(ax, Bn, XX1, XX2, res, lnp_max=None):
    dJ, Em, Ep, smax, phys, lnp = fields(Bn, XX1, XX2)
    ax.contourf(XX1, XX2, phys.astype(float), levels=[0.5, 1.5], colors=[OMEGA], zorder=1)
    lm = np.nanmax(lnp) if lnp_max is None else lnp_max
    ax.contour(XX1, XX2, lnp - lm, levels=LEVELS, colors='C3', linewidths=0.6, alpha=0.9, zorder=2)
    ax.axhline(0, color='0.6', lw=0.5, zorder=0); ax.axvline(0, color='0.6', lw=0.5, zorder=0)
    return dJ, Em, Ep, lm


def draw_roots(ax, res, skip=(), star=12, other=4.5):
    for r in res['roots']:
        if not r['real'] or any(np.allclose(r['X'], c, atol=1e-6) for c in skip):
            continue
        if r['physical']:
            ax.plot(*r['X'], marker='*', color='C3', ms=star, mfc='white', mew=1.4, zorder=6)
        else:
            ax.plot(*r['X'], marker='D', color='k', ms=other, mfc='white', mew=1.0, zorder=6)


res_r, Br = analyse(S1, S2, NU)
res_c, Bc = analyse(sp.I * S1, sp.I * S2, NU)
for res in (res_r, res_c):
    phys = [r for r in res['roots'] if r['physical']]
    assert len(phys) == 1 and np.allclose(phys[0]['X'], res['newton_X'], rtol=1e-8)
assert res_c['singular_points_groebner'] == ['1']
json.dump(dict(pattern=N_PAT, real=res_r, complex=res_c), open(output_path('extras/polynomial_route/branches.json'), 'w'), indent=1)

lim1, lim2 = (-1.5, 4.5), (-3.0, 2.0)
XX1, XX2 = np.meshgrid(np.linspace(*lim1, 800), np.linspace(*lim2, 700))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.55))


def omega_label(ax):
    ax.annotate(r"$\Omega$", xy=(0.12, 0.1), xytext=(-0.55, -0.75), fontsize=9, color='#3b4f80',
                arrowprops=dict(arrowstyle='-', color='#3b4f80', lw=0.6))


# (a) real B
dJ, Em, Ep, lm = draw_common(ax1, Br, XX1, XX2, res_r)
ax1.contour(XX1, XX2, Em, levels=[0], colors='C0', linewidths=1.3, zorder=3)
ax1.contour(XX1, XX2, Ep, levels=[0], colors='C2', linewidths=1.3, linestyles='dashed', zorder=3)
cross = [c['X'] for c in res_r['crossings']]
for c in cross:
    ax1.plot(*c, 'o', ms=9, mfc='none', mec='k', mew=1.3, zorder=7)
draw_roots(ax1, res_r, skip=cross)
omega_label(ax1)
axin = ax1.inset_axes([0.60, 0.035, 0.38, 0.40])
zx, zy = (0.02, 0.42), (0.20, 0.95)
Z1, Z2 = np.meshgrid(np.linspace(*zx, 300), np.linspace(*zy, 300))
dJz, Emz, Epz, _ = draw_common(axin, Br, Z1, Z2, res_r, lnp_max=lm)
axin.contour(Z1, Z2, Emz, levels=[0], colors='C0', linewidths=1.1, zorder=3)
axin.contour(Z1, Z2, Epz, levels=[0], colors='C2', linewidths=1.1, linestyles='dashed', zorder=3)
for c in cross:
    axin.plot(*c, 'o', ms=8, mfc='none', mec='k', mew=1.2, zorder=7)
draw_roots(axin, res_r, skip=cross, star=10)
axin.set_xlim(*zx); axin.set_ylim(*zy)
axin.set_xticks([0.1, 0.2, 0.3, 0.4]); axin.set_yticks([0.4, 0.6, 0.8])
axin.tick_params(labelsize=6, length=2, pad=1)
axin.text(0.31, 0.86, r"$\sigma_{\max}>1$", fontsize=6.5, color='0.3', ha='center')
axin.text(0.045, 0.33, r"$\Omega$", fontsize=8, color="#3b4f80")
ax1.indicate_inset_zoom(axin, edgecolor='0.45', lw=0.7)
ax1.set_xlim(*lim1); ax1.set_ylim(*lim2)
ax1.set_xlabel(r"$X_1$", labelpad=1); ax1.set_ylabel(r"$X_2$", labelpad=1)
ax1.set_title(r"(a)  real $B$: $\det J=\det(I-BK)\det(I+BK)$")

# (b) complex B
dJ, Em, Ep, lm = draw_common(ax2, Bc, XX1, XX2, res_c)
ax2.contour(XX1, XX2, dJ, levels=[0], colors='C1', linewidths=1.3, zorder=3)
draw_roots(ax2, res_c)
omega_label(ax2)
ax2.set_xlim(*lim1); ax2.set_ylim(*lim2)
ax2.set_xlabel(r"$X_1$", labelpad=1); ax2.set_ylabel(r"$X_2$", labelpad=1)
ax2.set_title(r"(b)  $s_j\to is_j$: $\det J$ does not factor")

h = [plt.Line2D([], [], color='C0', lw=1.3), plt.Line2D([], [], color='C2', lw=1.3, ls='--'),
     plt.Line2D([], [], color='C1', lw=1.3), plt.Line2D([], [], color='C3', lw=0.6),
     plt.Line2D([], [], ls='', marker='o', ms=7, mfc='none', mec='k', mew=1.2),
     plt.Line2D([], [], ls='', marker='*', ms=9, color='C3', mfc='white', mew=1.2),
     plt.Line2D([], [], ls='', marker='D', ms=4, color='k', mfc='white', mew=1.0)]
lab = [r"$\det(I-BK)=0$", r"$\det(I+BK)=0$", r"$\det J=0$", r"level lines of $p_S$ in $\Omega$",
       r"$\det(I\mp BK)=0$: $J$ has a two-dimensional kernel", r"physical root, the maximum of $p_S$", r"other real roots"]
fig.legend(h, lab, loc='lower center', ncol=4, fontsize=7, frameon=False, columnspacing=1.4, handlelength=2.0,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
fig.savefig(output_path('extras/polynomial_route/branches.pdf'))

for name, res in (('real B', res_r), ('complex B', res_c)):
    real = [r for r in res['roots'] if r['real']]
    print(f"{name}: {len(res['roots'])} roots, {len(real)} real, eliminant degree {res['eliminant_degree']}")
    for r in sorted(real, key=lambda r: r['X']):
        tag = 'physical' if r['physical'] else ('X > 0, sigma_max = %.4f' % r['smax'] if r['positive'] else '')
        print(f"   X = ({r['X'][0]: .6f}, {r['X'][1]: .6f})  {tag}")
    print("   Newton optimum X* =", np.round(res['newton_X'], 10), " residual", res['newton_residual'])
print("crossings (real B):", [(np.round(c['X'], 6).tolist(), np.round(c['eig_BK'], 6).tolist()) for c in res_r['crossings']])
print("complex B: Groebner basis of det J and its gradient:", res_c['singular_points_groebner'])
print("complex B: factorization of det J over Q(i):", res_c['factors'])
