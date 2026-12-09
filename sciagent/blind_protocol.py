"""Zero-leakage split-role blind challenge protocol for MFEM validation."""

from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
import math
import re
import secrets
from pathlib import Path
import sys
from typing import Any

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MFEM_EX1_DIR = REPO_ROOT / "experiments" / "mfem_ex1_local"
if str(MFEM_EX1_DIR) not in sys.path:
    sys.path.insert(0, str(MFEM_EX1_DIR))

from boundary_study import BoundaryData  # noqa: E402
from cfac.checker import _geometry  # noqa: E402
from cfac.mixed_checker import (  # noqa: E402
    MixedProblem,
    integrate_poly_2d_triangle,
    normalize_polynomial_1d,
    normalize_polynomial_2d,
    verify_mixed_q1_l2,
)
from cfac.prototype import uniform_mesh  # noqa: E402
from manufactured import X, Y, expression, parse_expression  # noqa: E402
from run import SIDES, digest  # noqa: E402
from select_mesh import LEVELS, field_values, interpolate_fine, mesh_error, read_problem  # noqa: E402


PROTOCOL_VERSION = "sciagent-blind-v1"
SIDE_CN = {"bottom": "下边", "right": "右边", "top": "上边", "left": "左边"}
NORMALS = {"bottom": (Y, -1), "right": (X, 1), "top": (Y, 1), "left": (X, -1)}


def _canonical_expr_text(expr: sp.Expr) -> str:
    """Format a SymPy expression into syntax accepted by manufactured.parse_expression."""
    simplified = sp.simplify(expr)
    # Replace bare Euler's number symbol `E` if any appears outside exp()
    text = str(simplified).replace("exp(", "__EXP__(")
    text = re.sub(r"\bE\b", "e", text).replace("__EXP__(", "exp(")
    # Round-trip check guarantees the solver parser will accept it cleanly.
    parse_expression(text)
    return text


def _write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def seal_challenge(
    private_spec_path: Path,
    public_problem_out: Path,
    commitment_out: Path,
    secret_key_out: Path,
    *,
    fmt: str = "chinese",
) -> dict[str, Any]:
    """Role 1 (Examiner): Strip exact_solution, derive PDE/BCs, and publish salted SHA-256 commitment."""
    spec = _read_json(private_spec_path)
    required = {"domain", "diffusion", "exact_solution", "boundary_types", "target_l2", "target_boundary_l2"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"Private spec missing fields: {sorted(missing)}")

    domain = [float(v) for v in spec["domain"]]
    if len(domain) != 4 or domain[1] <= domain[0] or domain[3] <= domain[2]:
        raise ValueError("domain must be [xmin, xmax, ymin, ymax] with positive extents")

    kappa = expression(spec["diffusion"])
    exact_expr = parse_expression(spec["exact_solution"])
    canonical_exact = _canonical_expr_text(exact_expr)

    source_expr = -sp.diff(kappa * sp.diff(exact_expr, X), X) - sp.diff(kappa * sp.diff(exact_expr, Y), Y)
    source_text = _canonical_expr_text(source_expr)
    diffusion_text = _canonical_expr_text(kappa)

    xmin, xmax, ymin, ymax = domain
    edge_fixed = {
        "bottom": (Y, sp.Rational(str(ymin))),
        "right": (X, sp.Rational(str(xmax))),
        "top": (Y, sp.Rational(str(ymax))),
        "left": (X, sp.Rational(str(xmin))),
    }

    boundary_spec: dict[str, dict[str, str]] = {}
    btypes = spec["boundary_types"]
    if set(btypes) != set(SIDES):
        raise ValueError(f"boundary_types must define all of {SIDES}")

    for side in SIDES:
        info = btypes[side]
        kind = info["type"].lower()
        if kind not in ("dirichlet", "neumann", "robin"):
            raise ValueError(f"{side}: unsupported boundary type {kind}")
        axis, coord = edge_fixed[side]
        direction, sign = NORMALS[side]
        beta_expr = parse_expression(str(info["beta"])) if kind == "robin" else sp.S.Zero
        if kind == "dirichlet":
            val_expr = exact_expr.subs(axis, coord)
        elif kind == "neumann":
            val_expr = (sign * kappa * sp.diff(exact_expr, direction)).subs(axis, coord)
        else:
            val_expr = (sign * kappa * sp.diff(exact_expr, direction) + beta_expr * exact_expr).subs(axis, coord)
        entry: dict[str, str] = {"type": kind, "value": _canonical_expr_text(val_expr)}
        if kind == "robin":
            entry["beta"] = _canonical_expr_text(beta_expr.subs(axis, coord))
        boundary_spec[side] = entry

    if fmt == "chinese":
        lines = [
            "二维矩形扩散",
            f"区域: {', '.join(str(v) for v in domain)}",
            f"扩散系数: {diffusion_text}",
            f"源项: {source_text}",
        ]
        for side in SIDES:
            entry = boundary_spec[side]
            kind_title = entry["type"].capitalize()
            if entry["type"] == "robin":
                lines.append(f"{SIDE_CN[side]}: {kind_title} {entry['value']}, beta={entry['beta']}")
            else:
                lines.append(f"{SIDE_CN[side]}: {kind_title} {entry['value']}")
        lines.append(f"场误差目标: {float(spec['target_l2']):.12g}")
        lines.append(f"自然边误差目标: {float(spec['target_boundary_l2']):.12g}")
        public_text = "\n".join(lines) + "\n"
    elif fmt == "json":
        public_obj = {
            "domain": domain,
            "diffusion": diffusion_text,
            "source": source_text,
            "boundary": boundary_spec,
            "target_l2": float(spec["target_l2"]),
            "target_boundary_l2": float(spec["target_boundary_l2"]),
        }
        public_text = "# Blind Challenge Public Specification\n\n```json\n" + json.dumps(public_obj, indent=2) + "\n```\n"
    else:
        raise ValueError("fmt must be 'chinese' or 'json'")

    public_problem_out.parent.mkdir(parents=True, exist_ok=True)
    public_problem_out.write_text(public_text, encoding="utf-8", newline="\n")
    public_problem_sha256 = digest(public_problem_out)

    # Validate that the public problem parses cleanly and contains zero exact_solution.
    parsed_public = read_problem(public_problem_out)
    if "exact_solution" in parsed_public:
        raise AssertionError("Public problem must never contain exact_solution")

    salt = secrets.token_hex(16)
    salted_secret_sha256 = hashlib.sha256(f"{salt}:{canonical_exact}".encode("utf-8")).hexdigest()

    commitment = {
        "protocol": PROTOCOL_VERSION,
        "challenge_id": spec.get("challenge_id", private_spec_path.stem),
        "format": fmt,
        "public_problem_sha256": public_problem_sha256,
        "salted_secret_sha256": salted_secret_sha256,
        "target_l2": float(spec["target_l2"]),
        "target_boundary_l2": float(spec["target_boundary_l2"]),
    }
    _write_json_lf(commitment_out, commitment)

    secret_key = {
        "protocol": PROTOCOL_VERSION,
        "challenge_id": commitment["challenge_id"],
        "salt": salt,
        "exact_solution": canonical_exact,
        "public_problem_sha256": public_problem_sha256,
        "salted_secret_sha256": salted_secret_sha256,
    }
    _write_json_lf(secret_key_out, secret_key)
    return commitment


def _estimate_pre_unseal_bound(
    results: dict[str, Any],
    safety_factor: float,
    *,
    cfac_l2_upper: float | None = None,
) -> dict[str, Any]:
    """Estimate conservative upper bound from adjacent-grid differences without any secret solution.

    Adjacent-grid Richardson estimates are strictly heuristic and may only guide grid
    selection. Formal DELIVER requires an independent rigorous CFAC L2 upper bound
    satisfying certified_l2_upper <= target_l2.
    """
    selected = results.get("selected")
    estimates = results.get("estimates", [])
    target_l2 = float(results["target_l2"])

    if not estimates:
        return {
            "observed_order": None,
            "richardson_estimate": None,
            "heuristic_upper_est": None,
            "certified_l2_upper": cfac_l2_upper,
            "certified_upper_est": cfac_l2_upper,
            "safety_factor": safety_factor,
            "delivery_decision": "ABSTAIN_UNDER_BUDGET",
            "reason": "no_adjacent_estimates",
        }

    if selected is not None:
        upto = [e for e in estimates if int(e["n"]) <= int(selected["n"])]
    else:
        upto = list(estimates)

    diffs = [float(e["estimated_l2"]) for e in upto if float(e["estimated_l2"]) > 0]
    p_obs = 2.0
    if len(diffs) >= 2 and diffs[-1] > 0:
        raw_p = math.log2(diffs[-2] / diffs[-1])
        p_obs = min(3.0, max(0.5, raw_p))

    last_diff = float(upto[-1]["estimated_l2"]) if upto else float(estimates[-1]["estimated_l2"])
    richardson = last_diff / (2.0**p_obs - 1.0)
    adj_ref = float(selected["estimated_l2"]) if selected is not None else last_diff
    heuristic_upper = max(safety_factor * richardson, 1.25 * adj_ref)

    if selected is None:
        decision = "ABSTAIN_UNDER_BUDGET"
        reason = "no_level_met_target_l2"
    elif cfac_l2_upper is None:
        decision = "ABSTAIN_NO_CERTIFIED_UPPER"
        reason = "adjacent_grid_heuristic_only_no_rigorous_cfac_l2_upper_bound"
    elif float(cfac_l2_upper) <= target_l2:
        decision = "DELIVER"
        reason = "certified_cfac_l2_upper_within_target_l2"
    else:
        decision = "ABSTAIN_UNDER_BUDGET"
        reason = "certified_cfac_l2_upper_exceeds_target_l2"

    return {
        "observed_order": p_obs,
        "richardson_estimate": richardson,
        "heuristic_upper_est": heuristic_upper,
        "certified_l2_upper": cfac_l2_upper,
        "certified_upper_est": cfac_l2_upper if cfac_l2_upper is not None else heuristic_upper,
        "safety_factor": safety_factor,
        "delivery_decision": decision,
        "reason": reason,
    }


def _float_upper(q: Q) -> float:
    f = float(q)
    return math.nextafter(f, math.inf) if Q(f) < q else f


def _sympy_to_rational(expr: sp.Expr) -> Q:
    simp = sp.nsimplify(sp.simplify(expr), rational=True)
    if not isinstance(simp, sp.Rational):
        raise ValueError(f"Expected exact rational expression, got {expr}")
    return Q(int(simp.p), int(simp.q))


def _build_mixed_problem_from_public_spec(spec: dict[str, Any], n: int) -> MixedProblem:
    """Construct a cfac.mixed_checker.MixedProblem strictly from public problem.md data."""
    if [float(v) for v in spec["domain"]] != [0.0, 1.0, 0.0, 1.0]:
        raise ValueError("CFAC mixed_checker requires unit-square domain [0, 1, 0, 1]")
    kappa_expr = expression(spec["diffusion"])
    if kappa_expr.free_symbols:
        raise ValueError("CFAC mixed_checker requires constant diffusion")
    diffusion_q = _sympy_to_rational(kappa_expr)

    source_expr = sp.expand(expression(spec["source"]))
    poly2d = sp.Poly(source_expr, X, Y)
    terms = [(int(ix), int(iy), _sympy_to_rational(c)) for (ix, iy), c in poly2d.terms()]
    source_poly = normalize_polynomial_2d(terms)

    btypes: dict[str, str] = {}
    neumann_data: dict[str, tuple[Q, ...]] = {}
    for side in SIDES:
        edge = spec["boundary"][side]
        kind = edge["type"].lower()
        if kind not in ("dirichlet", "neumann"):
            raise ValueError(f"CFAC mixed_checker does not support {kind} boundary on {side}")
        btypes[side] = kind
        val_expr = sp.expand(parse_expression(edge["value"]))
        if kind == "dirichlet":
            if sp.simplify(val_expr) != 0:
                raise ValueError(f"CFAC mixed_checker requires homogeneous Dirichlet on {side}")
        else:
            var = X if side in ("bottom", "top") else Y
            poly1d = sp.Poly(val_expr, var)
            deg = poly1d.degree() if val_expr != 0 else 0
            coefs = [Q(0)] * (deg + 1)
            for (k,), c in poly1d.terms():
                coefs[int(k)] = _sympy_to_rational(c)
            neumann_data[side] = normalize_polynomial_1d(coefs)

    mesh = uniform_mesh(n)
    cells, _, _ = _geometry(mesh)
    loads = tuple(
        integrate_poly_2d_triangle(source_poly, c.points) / (c.twice_area / 2)
        for c in cells
    )
    tol_q = Q(str(float(spec["target_l2"])))
    return MixedProblem(mesh, loads, diffusion_q, tol_q, btypes, neumann_data, source_poly=source_poly)


def _verify_cfac_certificate(
    run_dir: Path,
    spec: dict[str, Any],
    selected: dict[str, Any] | None,
    cert_path: Path | None,
) -> dict[str, Any]:
    """Independently verify a CFAC certificate artifact against frozen problem.md & grid-{n}/sol.gf."""
    out: dict[str, Any] = {
        "cfac_verified": False,
        "cfac_status": "not_checked",
        "cfac_problem_digest": None,
        "p1_upper": None,
        "q1_conversion_upper": None,
        "q1_total_upper": None,
        "q1_total_upper_q": None,
        "failure_category": None,
    }
    if selected is None or "n" not in selected:
        out["cfac_status"] = "no_selected_grid"
        out["failure_category"] = "under_budget"
        return out

    sel_n = int(selected["n"])
    grid_dir = run_dir / f"grid-{sel_n}"
    mesh_path = grid_dir / "used.mesh"
    sol_path = grid_dir / "sol.gf"
    if not mesh_path.exists() or not sol_path.exists():
        out["cfac_status"] = "missing_grid_mesh_or_sol_gf"
        out["failure_category"] = "missing_deliverable"
        return out

    if issue := mesh_error(mesh_path, sel_n, spec["domain"]):
        out["cfac_status"] = f"cfac_mesh_invalid:{issue}"
        out["failure_category"] = "mesh_invalid"
        return out

    if cert_path is None:
        default_cert = run_dir / "cfac_certificate.json"
        if not default_cert.exists():
            out["cfac_status"] = "no_cfac_certificate_artifact"
            out["failure_category"] = "no_certified_upper"
            return out
        cert_path = default_cert
    elif not cert_path.exists():
        out["cfac_status"] = "missing_cfac_certificate_artifact"
        out["failure_category"] = "missing_deliverable"
        return out

    cert_data = _read_json(cert_path)
    cert_n = int(cert_data["n"])
    if cert_n != sel_n:
        out["cfac_status"] = f"cfac_grid_mismatch:{cert_n}!={sel_n}"
        out["failure_category"] = "certificate_field_mismatch"
        return out

    try:
        prob = _build_mixed_problem_from_public_spec(spec, cert_n)
    except Exception as exc:
        out["cfac_status"] = f"cfac_problem_unsupported:{exc}"
        out["failure_category"] = "no_certified_upper"
        return out

    out["cfac_problem_digest"] = prob.digest()
    if cert_data.get("problem_digest") != prob.digest():
        out["cfac_status"] = "cfac_problem_digest_mismatch"
        out["failure_category"] = "certificate_field_mismatch"
        return out

    primal_raw = cert_data.get("primal")
    flux_raw = cert_data.get("flux")
    if not isinstance(primal_raw, list) or not isinstance(flux_raw, list):
        out["cfac_status"] = "cfac_certificate_missing_primal_or_flux"
        out["failure_category"] = "certificate_field_mismatch"
        return out

    primal = tuple(Q(str(v)) if isinstance(v, (int, str)) else Q(float(v)) for v in primal_raw)
    flux = tuple(Q(str(v)) if isinstance(v, (int, str)) else Q(float(v)) for v in flux_raw)

    sol_vals = field_values(sol_path, cert_n)
    if len(primal) != len(sol_vals):
        out["cfac_status"] = "cfac_primal_length_mismatch_with_sol_gf"
        out["failure_category"] = "certificate_field_mismatch"
        return out
    max_diff = max(abs(float(p) - s) for p, s in zip(primal, sol_vals))
    if max_diff > 1e-11:
        out["cfac_status"] = f"cfac_primal_mismatch_with_sol_gf:{max_diff:.3e}"
        out["failure_category"] = "certificate_field_mismatch"
        return out

    tol_q = Q(str(spec["target_l2"]))
    q1_cert = verify_mixed_q1_l2(prob, prob.digest(), primal, flux, tol_q, cert_n)
    if q1_cert.p1_cert.energy.status != "CERTIFIED" or q1_cert.q1_total_upper is None:
        out["cfac_status"] = f"cfac_energy_not_certified:{q1_cert.p1_cert.energy.reason}"
        out["failure_category"] = "no_certified_upper"
        return out

    out["cfac_verified"] = True
    out["cfac_status"] = f"cfac_q1_verified:{q1_cert.status}"
    out["p1_upper"] = _float_upper(q1_cert.p1_upper)
    out["q1_conversion_upper"] = _float_upper(q1_cert.q1_conversion_upper)
    out["q1_total_upper"] = _float_upper(q1_cert.q1_total_upper)
    out["q1_total_upper_q"] = q1_cert.q1_total_upper
    return out


def generate_cfac_certificate_for_run(run_dir: Path, spec: dict[str, Any], n: int) -> Path | None:
    """Generate cfac_certificate.json from frozen problem.md and grid-{n}/sol.gf if supported."""
    from research.cfac.mixed_study import reconstruct_equilibrated_rt0

    try:
        prob = _build_mixed_problem_from_public_spec(spec, n)
    except Exception:
        return None
    sol_path = run_dir / f"grid-{n}" / "sol.gf"
    if not sol_path.exists():
        return None
    sol_vals = field_values(sol_path, n)
    primal = tuple(Q(float(v)) for v in sol_vals)
    flux = reconstruct_equilibrated_rt0(prob, primal)
    q1_cert = verify_mixed_q1_l2(prob, prob.digest(), primal, flux, Q(str(spec["target_l2"])), n)
    cert_out = run_dir / "cfac_certificate.json"
    _write_json_lf(
        cert_out,
        {
            "n": n,
            "problem_digest": prob.digest(),
            "primal": [str(v) for v in primal],
            "flux": [str(v) for v in flux],
            "p1_l2_upper": _float_upper(q1_cert.p1_upper) if q1_cert.p1_upper is not None else None,
            "q1_conversion_l2_upper": _float_upper(q1_cert.q1_conversion_upper) if q1_cert.q1_conversion_upper is not None else None,
            "q1_total_l2_upper": _float_upper(q1_cert.q1_total_upper) if q1_cert.q1_total_upper is not None else None,
        },
    )
    return cert_out


def certify_before_unseal(
    run_dir: Path,
    commitment_path: Path,
    receipt_out: Path,
    *,
    safety_factor: float = 3.0,
    cfac_l2_upper: float | None = None,
    cfac_cert_path: Path | None = None,
) -> dict[str, Any]:
    """Role 2 (Solver/Verifier): Freeze solver artifacts & commit delivery decision before unsealing."""
    # Enforce zero-leakage inside run_dir
    for p in run_dir.rglob("*secret*"):
        if p.is_file():
            raise ValueError(f"Zero-leakage violation: secret file found inside run_dir: {p.name}")

    commitment = _read_json(commitment_path)
    problem_path = run_dir / "problem.md"
    results_path = run_dir / "results.json"
    spec = read_problem(problem_path)
    results = _read_json(results_path)

    if "exact_solution" in spec or "geometry" in spec or "boundary" not in spec:
        raise ValueError("Run must be an explicit-data rectangular boundary study with no exact_solution")
    if digest(problem_path) != commitment["public_problem_sha256"]:
        raise ValueError("problem.md SHA-256 does not match blind commitment")
    if results.get("error_measure") != "adjacent_grid_l2_estimate":
        raise ValueError("Solver must use adjacent_grid_l2_estimate without analytic reference")
    if "exact_solution" in problem_path.read_text(encoding="utf-8") or "exact_solution" in results_path.read_text(encoding="utf-8"):
        raise ValueError("Zero-leakage violation: exact_solution string leaked into run artifacts")

    files = ["problem.md", "results.json"]
    if (run_dir / "candidate.cpp").exists():
        files.append("candidate.cpp")
    for lvl in LEVELS:
        grid_dir = run_dir / f"grid-{lvl}"
        if grid_dir.exists():
            for fname in ("used.mesh", "sol.gf", "verdict.json"):
                if (grid_dir / fname).exists():
                    files.append(f"grid-{lvl}/{fname}")

    cert_file = cfac_cert_path if cfac_cert_path is not None else (run_dir / "cfac_certificate.json")
    if cert_file.exists() and cert_file.resolve().parent == run_dir.resolve():
        files.append(cert_file.name)

    frozen_target_l2 = float(spec["target_l2"])
    frozen_target_bdr = float(spec["target_boundary_l2"])
    res_target_l2 = results.get("target_l2")
    res_target_bdr = results.get("target_boundary_l2")
    tol_mismatch = (
        res_target_l2 is None
        or not math.isclose(float(res_target_l2), frozen_target_l2, rel_tol=1e-12, abs_tol=0.0)
        or (res_target_bdr is not None and not math.isclose(float(res_target_bdr), frozen_target_bdr, rel_tol=1e-12, abs_tol=0.0))
    )

    selected = results.get("selected")
    cfac_info = _verify_cfac_certificate(run_dir, spec, selected, cfac_cert_path)

    # Pre-unseal independent boundary & boundary-tolerance check from frozen problem.md
    pre_unseal_boundary_checks: dict[str, Any] | None = None
    pre_unseal_boundary_pass = False
    if selected is not None and "n" in selected:
        sel_n = int(selected["n"])
        sol_path = run_dir / f"grid-{sel_n}" / "sol.gf"
        mesh_path = run_dir / f"grid-{sel_n}" / "used.mesh"
        if sol_path.exists() and mesh_path.exists() and mesh_error(mesh_path, sel_n, spec["domain"]) is None:
            b_model = BoundaryData(spec)
            sol_vals = field_values(sol_path, sel_n)
            pre_unseal_boundary_checks = b_model.check_boundary(sol_vals, sel_n, spec)
            pre_unseal_boundary_pass = bool(
                pre_unseal_boundary_checks["dirichlet_pass"]
                and pre_unseal_boundary_checks["natural_weak_pass"]
                and pre_unseal_boundary_checks["strong_boundary_target_met"]
                and pre_unseal_boundary_checks["residual_pass"]
                and pre_unseal_boundary_checks.get("mean_pass", True)
            )

    # Use frozen spec target_l2 as single source of truth for heuristic summary too
    frozen_results_view = {**results, "target_l2": frozen_target_l2}
    effective_upper = cfac_info["q1_total_upper"] if cfac_info["cfac_verified"] else None
    cert = _estimate_pre_unseal_bound(frozen_results_view, safety_factor, cfac_l2_upper=effective_upper)

    if tol_mismatch:
        cert["delivery_decision"] = "ABSTAIN_FROZEN_TOLERANCE_MISMATCH"
        cert["reason"] = "results_json_tolerance_differs_from_frozen_problem_md"
    elif selected is None or "n" not in selected:
        cert["delivery_decision"] = "ABSTAIN_UNDER_BUDGET"
        cert["reason"] = "no_level_met_target_l2"
    elif cfac_info["failure_category"] == "missing_deliverable":
        cert["delivery_decision"] = "ABSTAIN_MISSING_DELIVERABLE"
        cert["reason"] = cfac_info["cfac_status"]
    elif cfac_info["failure_category"] == "certificate_field_mismatch":
        cert["delivery_decision"] = "ABSTAIN_CERTIFICATE_FIELD_MISMATCH"
        cert["reason"] = cfac_info["cfac_status"]
    elif not cfac_info["cfac_verified"]:
        cert["delivery_decision"] = "ABSTAIN_NO_CERTIFIED_UPPER"
        cert["reason"] = cfac_info["cfac_status"]
    elif not pre_unseal_boundary_pass:
        cert["delivery_decision"] = "ABSTAIN_BOUNDARY_CHECK_FAILED"
        cert["reason"] = "pre_unseal_boundary_or_tolerance_check_failed"
    elif cfac_info["q1_total_upper_q"] > Q(str(spec["target_l2"])):
        cert["delivery_decision"] = "ABSTAIN_UNDER_BUDGET"
        cert["reason"] = "certified_q1_total_l2_upper_exceeds_frozen_target_l2"
    else:
        cert["delivery_decision"] = "DELIVER"
        cert["reason"] = "certified_q1_total_l2_upper_and_boundary_within_frozen_targets"

    receipt = {
        "protocol": PROTOCOL_VERSION,
        "challenge_id": commitment["challenge_id"],
        "commitment_sha256": digest(commitment_path),
        "public_problem_sha256": commitment["public_problem_sha256"],
        "salted_secret_sha256": commitment["salted_secret_sha256"],
        "selected": selected,
        "target_l2": frozen_target_l2,
        "target_boundary_l2": frozen_target_bdr,
        "cfac_verified": cfac_info["cfac_verified"],
        "cfac_status": cfac_info["cfac_status"],
        "cfac_problem_digest": cfac_info["cfac_problem_digest"],
        "p1_l2_upper": cfac_info["p1_upper"],
        "q1_conversion_l2_upper": cfac_info["q1_conversion_upper"],
        "q1_total_l2_upper": cfac_info["q1_total_upper"],
        "pre_unseal_boundary_pass": pre_unseal_boundary_pass,
        "pre_unseal_boundary_checks": pre_unseal_boundary_checks,
        **cert,
        "artifact_sha256": {name: digest(run_dir / name) for name in files},
    }
    _write_json_lf(receipt_out, receipt)
    return receipt


def unseal_and_audit(
    run_dir: Path,
    receipt_path: Path,
    commitment_path: Path,
    secret_key_path: Path,
    audit_out: Path,
) -> dict[str, Any]:
    """Role 3 (Auditor): Verify frozen hashes + commitment, unseal exact_solution, audit delivery."""
    receipt = _read_json(receipt_path)
    commitment = _read_json(commitment_path)
    secret_key = _read_json(secret_key_path)

    if digest(commitment_path) != receipt["commitment_sha256"]:
        raise ValueError("Commitment file changed after pre-unseal freeze")
    if commitment["salted_secret_sha256"] != receipt["salted_secret_sha256"]:
        raise ValueError("Salted secret commitment mismatch")

    salted_check = hashlib.sha256(
        f"{secret_key['salt']}:{secret_key['exact_solution']}".encode("utf-8")
    ).hexdigest()
    if salted_check != receipt["salted_secret_sha256"]:
        raise ValueError("Secret key does not match the original salted SHA-256 commitment")

    for rel_path, expected_hash in receipt["artifact_sha256"].items():
        target = run_dir / rel_path
        if not target.exists():
            raise ValueError(f"Post-freeze tampering detected: missing {rel_path}")
        if digest(target) != expected_hash:
            raise ValueError(f"Post-freeze tampering detected in {rel_path}")

    spec = read_problem(run_dir / "problem.md")
    candidate = BoundaryData(spec)
    reference_spec = {k: v for k, v in spec.items() if k != "source"}
    reference_spec["exact_solution"] = secret_key["exact_solution"]
    reference_spec["boundary"] = {
        side: {k: v for k, v in edge.items() if k != "value"}
        for side, edge in spec["boundary"].items()
    }
    analytic = BoundaryData(reference_spec)

    if sp.simplify(expression(candidate.data["source"]) - expression(analytic.data["source"])) != 0:
        raise ValueError("Unsealed exact_solution does not satisfy frozen PDE source")
    for side in SIDES:
        if sp.simplify(candidate.rhs_expressions[side] - analytic.rhs_expressions[side]) != 0:
            raise ValueError(f"Unsealed exact_solution does not satisfy frozen {side} boundary condition")

    selected = receipt["selected"]
    audit_n = int(selected["n"]) if selected is not None else max(
        lvl for lvl in LEVELS if (run_dir / f"grid-{lvl}/sol.gf").exists()
    )
    grid_dir = run_dir / f"grid-{audit_n}"
    if issue := mesh_error(grid_dir / "used.mesh", audit_n, spec["domain"]):
        raise ValueError(f"Frozen candidate mesh failed inspection: {issue}")

    values = field_values(grid_dir / "sol.gf", audit_n)
    true_l2 = float(analytic.true_l2(interpolate_fine(values, audit_n), reference_mean=analytic.reference_mean))
    checks = candidate.check_boundary(values, audit_n, spec)
    thresholds_met = (
        true_l2 <= float(spec["target_l2"])
        and checks["strong_boundary_target_met"]
        and checks["dirichlet_pass"]
        and checks["natural_weak_pass"]
        and checks["residual_pass"]
        and checks.get("mean_pass", True)
    )

    decision = receipt["delivery_decision"]
    false_acceptance = (decision == "DELIVER") and (not thresholds_met)
    if decision == "DELIVER" and thresholds_met:
        verdict = "VERIFIED_DELIVERY"
    elif decision != "DELIVER" and not thresholds_met:
        verdict = "VERIFIED_ABSTENTION"
    elif decision != "DELIVER" and thresholds_met:
        verdict = "CONSERVATIVE_ABSTENTION"
    else:
        verdict = "FALSE_ACCEPTANCE_FAILURE"

    audit = {
        "protocol": PROTOCOL_VERSION,
        "challenge_id": receipt["challenge_id"],
        "delivery_decision": decision,
        "audit_verdict": verdict,
        "false_acceptance": false_acceptance,
        "audited_grid_n": audit_n,
        "audited_dofs": (audit_n + 1) ** 2,
        "target_l2": float(spec["target_l2"]),
        "target_boundary_l2": float(spec["target_boundary_l2"]),
        "certified_upper_est": receipt["certified_upper_est"],
        "true_l2": true_l2,
        "thresholds_met": thresholds_met,
        "checks": checks,
    }
    _write_json_lf(audit_out, audit)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_seal = sub.add_parser("seal", help="Examiner seals a private challenge into public + commitment + secret")
    p_seal.add_argument("--spec", type=Path, required=True)
    p_seal.add_argument("--public-out", type=Path, required=True)
    p_seal.add_argument("--commitment-out", type=Path, required=True)
    p_seal.add_argument("--secret-out", type=Path, required=True)
    p_seal.add_argument("--format", choices=("chinese", "json"), default="chinese")

    p_cert = sub.add_parser("certify", help="Solver freezes run artifacts and commits delivery decision before unseal")
    p_cert.add_argument("--run-dir", type=Path, required=True)
    p_cert.add_argument("--commitment", type=Path, required=True)
    p_cert.add_argument("--receipt-out", type=Path, required=True)
    p_cert.add_argument("--safety-factor", type=float, default=3.0)
    p_cert.add_argument("--cfac-l2-upper", type=float, default=None)
    p_cert.add_argument("--cfac-cert", type=Path, default=None)

    p_audit = sub.add_parser("unseal", help="Auditor verifies frozen hashes + secret key and evaluates true L2")
    p_audit.add_argument("--run-dir", type=Path, required=True)
    p_audit.add_argument("--receipt", type=Path, required=True)
    p_audit.add_argument("--commitment", type=Path, required=True)
    p_audit.add_argument("--secret", type=Path, required=True)
    p_audit.add_argument("--audit-out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "seal":
        seal_challenge(args.spec, args.public_out, args.commitment_out, args.secret_out, fmt=args.format)
    elif args.cmd == "certify":
        certify_before_unseal(
            args.run_dir,
            args.commitment,
            args.receipt_out,
            safety_factor=args.safety_factor,
            cfac_l2_upper=args.cfac_l2_upper,
            cfac_cert_path=args.cfac_cert,
        )
    else:
        res = unseal_and_audit(args.run_dir, args.receipt, args.commitment, args.secret, args.audit_out)
        if res["false_acceptance"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
