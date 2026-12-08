"""Symbolic manufactured data and independent Q1 integration on a rectangle."""

import ast
import math
import operator

import numpy as np
import sympy as sp

X, Y = sp.symbols("x y", real=True)
NAMES = {"x": X, "y": Y, "pi": sp.pi, "e": sp.E}
FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "sqrt": sp.sqrt, "log": sp.log}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Pow: operator.pow}


def parse_expression(text):
    """Translate only the documented arithmetic nodes to SymPy."""
    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if math.isfinite(node.value):
                return sp.Rational(str(node.value))
        elif isinstance(node, ast.Name) and node.id in NAMES:
            return NAMES[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](convert(node.left), convert(node.right))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            return FUNCTIONS[node.func.id](convert(node.args[0]))
        raise ValueError("Use finite constants, x, y, pi, e, arithmetic, sin, cos, exp, sqrt or log")

    try:
        return convert(ast.parse(text, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("Invalid exact_solution expression") from exc


def _cpp(expr):
    substitutions = {sp.pi: sp.Float(math.pi), sp.E: sp.Float(math.e),
                     X: sp.Symbol("p[0]"), Y: sp.Symbol("p[1]")}
    return sp.ccode(expr.xreplace(substitutions), standard="c99")


def evaluate(function, x, y):
    result = np.asarray(function(x, y))
    if np.iscomplexobj(result) or not np.all(np.isfinite(result)):
        raise ValueError("Manufactured data must be finite and real on the rectangle")
    return result


def gauss(order):
    points, weights = np.polynomial.legendre.leggauss(order)
    return (points+1)*0.5, weights*0.5


def expression(value):
    return parse_expression(value) if isinstance(value, str) else sp.Rational(str(value))


class DiffusionData:
    def __init__(self, spec):
        self.domain = spec["domain"]
        self.diffusion = spec["diffusion"]
        self.variable_diffusion = isinstance(self.diffusion, str)
        coefficient = self.coefficient_expression = expression(self.diffusion)
        self.coefficient = sp.lambdify((X, Y), coefficient, "numpy")
        self.coefficient_cpp = _cpp(coefficient) if self.variable_diffusion else None
        exact = self.exact_expression = expression(spec["exact_solution"]) if "exact_solution" in spec else None
        self.exact = sp.lambdify((X, Y), exact, "numpy") if exact is not None else None
        self.exact_cpp = _cpp(exact) if exact is not None else None
        edges = spec.get("dirichlet")
        if exact is None:
            source = expression(spec["source"])
        else:
            source = -sp.diff(coefficient*sp.diff(exact, X), X) - sp.diff(coefficient*sp.diff(exact, Y), Y)
            left, right, bottom, top = map(expression, self.domain)
            edge_coordinates = {"bottom": (Y, bottom), "right": (X, right),
                                "top": (Y, top), "left": (X, left)}
            edges = {side: str(exact.subs(axis, coord)) for side, (axis, coord) in edge_coordinates.items()}
        self.source = sp.lambdify((X, Y), source, "numpy")
        self.source_cpp = _cpp(source)
        self.data = {"diffusion": str(coefficient), "source": str(source), "dirichlet": edges,
                     "solver_load_rule": "MFEM square rule of order 15",
                     "validation_load_rule": "independent 10x10 Gauss per element"}
        if self.variable_diffusion:
            self.data.update(solver_diffusion_rule="MFEM square rule of order 15",
                             validation_diffusion_rule="independent 10x10 Gauss per element")
        if exact is not None:
            self.data.update(exact_solution=str(exact),
                             true_l2_rule="8x8 Gauss per cell on the doubled integration grid")

    def load_vector(self, n, *, absolute=False):
        """Assemble the reference load independently from the prescribed source."""
        xmin, xmax, ymin, ymax = self.domain
        dx, dy = (xmax-xmin)/n, (ymax-ymin)/n
        xs, ys = np.arange(n)[None, :], np.arange(n)[:, None]
        points, weights = gauss(10)
        result = np.zeros((n+1, n+1))
        for q, wq in zip(points, weights):
            for p, wp in zip(points, weights):
                f = evaluate(self.source, xmin+(xs+p)*dx, ymin+(ys+q)*dy)
                if absolute:
                    f = abs(f)
                v = (dx*dy*wq*wp)*f
                result[:-1, :-1] += (1-p)*(1-q)*v
                result[:-1, 1:] += p*(1-q)*v
                result[1:, :-1] += (1-p)*q*v
                result[1:, 1:] += p*q*v
        return result

    def check(self, data, n, spec):
        xmin, xmax, ymin, ymax = self.domain
        xs = np.linspace(xmin, xmax, n+1)
        ys = np.linspace(ymin, ymax, n+1)
        u = np.asarray(data).reshape(n+1, n+1)
        fixed = np.zeros_like(u)
        if self.exact is not None:
            fixed[0, :] = evaluate(self.exact, xs, ymin)
            fixed[-1, :] = evaluate(self.exact, xs, ymax)
            fixed[:, 0] = evaluate(self.exact, xmin, ys)
            fixed[:, -1] = evaluate(self.exact, xmax, ys)
        else:
            edges = spec["dirichlet"]
            fixed[0, 1:-1], fixed[1:-1, -1] = edges["bottom"], edges["right"]
            fixed[-1, 1:-1], fixed[1:-1, 0] = edges["top"], edges["left"]
            for row, col, a, b in ((0, 0, "bottom", "left"), (0, -1, "bottom", "right"),
                                   (-1, -1, "top", "right"), (-1, 0, "top", "left")):
                fixed[row, col] = 0.5*edges[a] + 0.5*edges[b]
        delta = abs(u-fixed)
        sides = dict(zip(("bottom", "right", "top", "left"),
                         (delta[0, :].max(), delta[:, -1].max(), delta[-1, :].max(), delta[:, 0].max())))
        sides = {side: float(value) for side, value in sides.items()}
        load = self.load_vector(n)[1:-1, 1:-1]
        if self.variable_diffusion:
            matrix, coefficient_range = self.element_stiffness(n)
            actual = self.apply_elements(matrix, u)
            fixed_contribution = self.apply_elements(matrix, fixed)
        else:
            rx = self.diffusion*(ymax-ymin)/(xmax-xmin)
            ry = self.diffusion*(xmax-xmin)/(ymax-ymin)

            def constant_stencil(v):
                return (4*(rx+ry)/3*v[1:-1, 1:-1]
                        + (ry-2*rx)/3*(v[1:-1, :-2]+v[1:-1, 2:])
                        + (rx-2*ry)/3*(v[:-2, 1:-1]+v[2:, 1:-1])
                        - (rx+ry)/6*(v[:-2, :-2]+v[:-2, 2:]+v[2:, :-2]+v[2:, 2:]))

            actual, fixed_contribution = constant_stencil(u), constant_stencil(fixed)
            coefficient_range = [self.diffusion, self.diffusion]
        absolute = float(np.linalg.norm(actual-load))
        scale = float(np.linalg.norm(load-fixed_contribution))
        residual = absolute/scale if scale else absolute
        return {"boundary_max_abs_by_side": sides,
                "boundary_pass": max(sides.values()) <= spec["boundary_abs_tol"],
                "discrete_relative_residual": residual,
                "residual_norm": absolute, "constrained_rhs_norm": scale,
                "coefficient_quadrature_range": coefficient_range,
                "residual_pass": residual <= spec["discrete_residual_rel_tol"]}

    def element_stiffness(self, n):
        """Integrate a grad(phi_i).grad(phi_j) over each physical element."""
        xmin, xmax, ymin, ymax = self.domain
        dx, dy = (xmax-xmin)/n, (ymax-ymin)/n
        xs, ys = np.arange(n)[None, :], np.arange(n)[:, None]
        points, weights = gauss(10)
        local = np.zeros((4, 4, n, n))
        low, high = math.inf, -math.inf
        for q, wq in zip(points, weights):
            for p, wp in zip(points, weights):
                coefficient = evaluate(self.coefficient, xmin+(xs+p)*dx, ymin+(ys+q)*dy)
                low, high = min(low, float(np.min(coefficient))), max(high, float(np.max(coefficient)))
                if low <= 0:
                    raise ValueError("Diffusion must be positive at the independent quadrature points")
                gx = np.array((-(1-q), 1-q, -q, q))/dx
                gy = np.array((-(1-p), -p, 1-p, p))/dy
                grad_product = np.outer(gx, gx)+np.outer(gy, gy)
                local += (dx*dy*wq*wp)*grad_product[:, :, None, None]*coefficient
        return local, [low, high]

    @staticmethod
    def apply_elements(matrix, u, *, interior_only=True):
        node_values = np.stack((u[:-1, :-1], u[:-1, 1:], u[1:, :-1], u[1:, 1:]))
        contributions = np.einsum("ijyx,jyx->iyx", matrix, node_values)
        result = np.zeros_like(u)
        result[:-1, :-1] += contributions[0]
        result[:-1, 1:] += contributions[1]
        result[1:, :-1] += contributions[2]
        result[1:, 1:] += contributions[3]
        return result[1:-1, 1:-1] if interior_only else result

    def true_l2(self, fine, *, reference_mean=0.0):
        """Integrate the error against the analytic field on the integration grid."""
        n = fine.shape[0]-1
        xmin, xmax, ymin, ymax = self.domain
        dx, dy = (xmax-xmin)/n, (ymax-ymin)/n
        xs, ys = np.arange(n)[None, :], np.arange(n)[:, None]
        a, b, c, d = fine[:-1, :-1], fine[:-1, 1:], fine[1:, :-1], fine[1:, 1:]
        points, weights = gauss(8)
        norm_sq = 0.0
        for q, wq in zip(points, weights):
            for p, wp in zip(points, weights):
                uh = (1-q)*((1-p)*a+p*b) + q*((1-p)*c+p*d)
                reference = evaluate(self.exact, xmin+(xs+p)*dx, ymin+(ys+q)*dy) - reference_mean
                error = uh-reference
                norm_sq += wq*wp*float(np.sum(error*error))
        return math.sqrt(dx*dy*norm_sq)
