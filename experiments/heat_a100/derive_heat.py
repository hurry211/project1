"""Derive the frozen manufactured problem and the lifted Crank–Nicolson loads."""

import sympy as sp


def main():
    x, y, t = sp.symbols("x y t", real=True)
    k = 1 + x / 2
    lift = x * y * t / 10
    u = sp.exp(-t) * sp.sin(sp.pi*x) * sp.sin(sp.pi*y) + lift

    def divergence(coefficient, field):
        return sum(sp.diff(coefficient * sp.diff(field, q), q) for q in (x, y))

    source = sp.simplify(sp.diff(u, t) - divergence(k, u))
    print("u =", u)
    print("kappa =", k)
    print("f =", sp.expand(source))
    print("initial =", u.subs(t, 0))
    for q in (x, y):
        for value in (0, 1):
            print(f"Dirichlet {q}={value}:", sp.simplify(u.subs(q, value)))
    for tag, coefficient in (("variable", k), ("wrong-constant", sp.Integer(1))):
        lifted = sp.expand(source - sp.diff(lift, t) + divergence(coefficient, lift))
        print(f"{tag} lifted RHS =", lifted)


if __name__ == "__main__":
    main()
