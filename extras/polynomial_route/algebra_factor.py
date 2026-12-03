"""Factorization of det J for s_1 = s_2 = i, nu_12 = 6/7, exact (sympy).  This two-mode source is a reduction of the
three-mode example s_j = i, nu_12 = 6/7, nu_13 = -5/11, nu_23 = 2/3 of Sec. 5 of Fiurasek, Quantum Sci. Technol. 11,
035074 (2026) to its first two heralding modes; it is not one of the 24 two-mode configurations of that paper."""
import sympy as sp
X1, X2 = sp.symbols('X1 X2')
I = sp.I
B = sp.Matrix([[0, 1, 1], [1, I, sp.Rational(6, 7)], [1, sp.Rational(6, 7), I]])
K = sp.diag(1, X1, X2)
J = sp.eye(3) - B * K * B.H * K
d = sp.expand(sp.simplify(J.det()))
print("det J =", d)
print("factored:", sp.factor(d))
# generic complex example for contrast
B2 = sp.Matrix([[0, 1, 1], [1, sp.Rational(2, 5) + I / 3, sp.Rational(3, 5)], [1, sp.Rational(3, 5), -sp.Rational(3, 10) + I / 7]])
d2 = sp.expand(sp.simplify((sp.eye(3) - B2 * K * B2.H * K).det()))
print("generic complex example factored:", sp.factor(d2))
