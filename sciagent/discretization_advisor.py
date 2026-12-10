"""Three-layer decoupled Discretization, Solver, and Preconditioner advisor & compatibility verifier.

Separates MFEM computational strategy selection into three mathematically distinct layers
with explicit cross-layer compatibility invariants:
  1. DiscretizationPlan: de Rham space / mixed inf-sup pair, order p, assembly mode (FULL/PARTIAL/MATRIX_FREE), time scheme.
  2. SolverPlan: nonlinear outer solver, linear Krylov subspace solver, and multi-RHS reuse policy.
  3. PreconditionerPlan: subspace/algebraic preconditioner, LOR/auxiliary-space bridge, and MPI halo mode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class OperatorStructure:
    """Mathematical and execution properties extracted from a frozen ProblemSpec."""

    pde_family: str  # poisson, diffusion, heat, elasticity, stokes, maxwell, grad_div, darcy, dg, coupled_reaction_diffusion
    dimension: int = 2
    polynomial_order: int = 2
    symmetric: bool = True
    positive_definite: bool = True
    nonlinear: bool = False
    transient: bool = False
    coupled_fields: int = 1
    saddle_point: bool = False
    discontinuous_solution: bool = False
    high_contrast_coeff: bool = False
    estimated_dofs: int = 100_000
    multi_rhs_horizon: int = 1
    backend: str = "cuda"
    mpi_ranks: int = 1
    gpu_aware_mpi: bool = False


@dataclass(frozen=True)
class DiscretizationPlan:
    """Layer 1: Function space, polynomial order, operator assembly mode, and time stepping."""

    fe_space: str
    de_rham_family: str  # H1 | H(curl) | H(div) | L2_DG | Mixed_Saddle | Block_H1
    polynomial_order: int
    assembly_mode: str  # FULL | PARTIAL | MATRIX_FREE
    assembly_detail: str
    time_scheme: str  # STEADY | IMPLICIT_CRANK_NICOLSON | IMPLICIT_SDIRK2 | EXPLICIT_RK4
    rationale: str


@dataclass(frozen=True)
class SolverPlan:
    """Layer 2: Outer nonlinear iteration, inner Krylov subspace solver, and multi-RHS reuse."""

    nonlinear_solver: str  # NONE | PICARD | NEWTON_KRYLOV
    linear_solver: str  # PCG | MINRES | GMRES(50) | FGMRES(50)
    requires_spd_preconditioner: bool
    multi_rhs_policy: str  # SINGLE_SOLVE | REUSE_PRECONDITIONER | REUSE_FACTORIZATION
    rationale: str


@dataclass(frozen=True)
class PreconditionerPlan:
    """Layer 3: Subspace/algebraic preconditioner, matrix-free bridge, and MPI halo mode."""

    preconditioner: str
    category: str  # JACOBI_CHEBYSHEV | BOOMER_AMG | P_MULTIGRID | LOR_AMG | AUX_SPACE_AMS_ADS | BLOCK_SCHUR_DIAG | BLOCK_SCHUR_TRI
    requires_explicit_csr: bool
    is_spd: bool
    is_variable_across_iters: bool
    mpi_halo_strategy: str  # SINGLE_RANK | HOST_STAGED_HALO | GPU_AWARE_DIRECT
    rationale: str


@dataclass(frozen=True)
class CompatibilityIssue:
    """Single cross-layer mathematical or execution incompatibility."""

    severity: str  # ERROR | WARNING
    code: str
    layers: str
    message: str
    remediation: str


@dataclass(frozen=True)
class CompatibilityReport:
    """Cross-layer compatibility verification result."""

    compatible: bool
    issues: tuple[CompatibilityIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "issues": [asdict(i) for i in self.issues],
        }


@dataclass(frozen=True)
class SolverRecommendation:
    """Backward-compatible full recommendation embedding decoupled 3-layer plans."""

    fe_space: str
    assembly_mode: str
    nonlinear_solver: str
    linear_solver: str
    preconditioner: str
    rationale: str
    applicable_conditions: tuple[str, ...]
    alternatives: tuple[str, ...]
    fallback_strategy: str
    empirical_evidence_ref: str
    discretization_plan: DiscretizationPlan | None = None
    solver_plan: SolverPlan | None = None
    preconditioner_plan: PreconditionerPlan | None = None
    compatibility: CompatibilityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_pipeline_compatibility(
    op: OperatorStructure,
    disc: DiscretizationPlan,
    solver: SolverPlan,
    prec: PreconditionerPlan,
) -> CompatibilityReport:
    """Verify mathematical and MFEM execution compatibility across the 3 decoupled layers."""
    issues: list[CompatibilityIssue] = []

    asm_upper = disc.assembly_mode.upper()
    ks = solver.linear_solver.upper()
    p_cat = prec.category.upper()

    # Rule 1: Partial / Matrix-Free assembly cannot feed algebraic CSR preconditioners without LOR bridge
    if ("PARTIAL" in asm_upper or "MATRIX_FREE" in asm_upper) and prec.requires_explicit_csr and "LOR" not in p_cat:
        issues.append(
            CompatibilityIssue(
                severity="ERROR",
                code="PA_CSR_MISMATCH",
                layers="Discretization <-> Preconditioner",
                message=(
                    f"Assembly mode '{disc.assembly_mode}' does not form an explicit CSR matrix, "
                    f"but preconditioner '{prec.preconditioner}' requires assembled CSR entries."
                ),
                remediation="Switch preconditioner to LOR-AMG / p-multigrid / Jacobi-Chebyshev, or switch assembly to FULL.",
            )
        )

    # Rule 2: Krylov solver vs operator symmetry & definiteness
    if ks == "PCG":
        if not op.symmetric or not op.positive_definite or op.saddle_point or op.nonlinear:
            issues.append(
                CompatibilityIssue(
                    severity="ERROR",
                    code="PCG_NON_SPD_OPERATOR",
                    layers="Operator <-> Solver",
                    message="PCG requires a symmetric positive-definite (SPD) linear operator.",
                    remediation="Use MINRES for symmetric indefinite saddle-point systems, or GMRES(50) for non-symmetric / Newton tangent systems.",
                )
            )
    elif ks == "MINRES":
        if not op.symmetric or op.nonlinear:
            issues.append(
                CompatibilityIssue(
                    severity="ERROR",
                    code="MINRES_NONSYMMETRIC_OPERATOR",
                    layers="Operator <-> Solver",
                    message="MINRES requires a symmetric (possibly indefinite) linear operator.",
                    remediation="Switch linear solver to GMRES(50) or FGMRES(50).",
                )
            )

    # Rule 3: PCG / MINRES strictly require an SPD preconditioner
    if ks in ("PCG", "MINRES") and not prec.is_spd:
        issues.append(
            CompatibilityIssue(
                severity="ERROR",
                code="KRYLOV_NON_SPD_PRECONDITIONER",
                layers="Solver <-> Preconditioner",
                message=f"{ks} breaks down or loses orthogonality when paired with non-SPD preconditioner '{prec.preconditioner}'.",
                remediation="Use an SPD preconditioner (e.g., BlockDiagonal Schur / AMG / Jacobi) or switch solver to GMRES(50).",
            )
        )

    # Rule 4: Variable/inner-Krylov preconditioner requires Flexible GMRES (FGMRES)
    if prec.is_variable_across_iters and not ks.startswith("FGMRES"):
        issues.append(
            CompatibilityIssue(
                severity="ERROR",
                code="VARIABLE_PREC_REQUIRES_FGMRES",
                layers="Solver <-> Preconditioner",
                message=f"Variable preconditioner '{prec.preconditioner}' invalidates standard Krylov subspace invariance in {ks}.",
                remediation="Switch linear solver to FGMRES(50).",
            )
        )

    # Rule 5: H(curl) and H(div) nullspaces cannot use scalar BoomerAMG
    if disc.de_rham_family in ("H(curl)", "H(div)") and p_cat == "BOOMER_AMG":
        issues.append(
            CompatibilityIssue(
                severity="ERROR",
                code="DE_RHAM_NULLSPACE_AMG_MISMATCH",
                layers="Discretization <-> Preconditioner",
                message=(
                    f"Scalar BoomerAMG fails to damp the large gradient/curl kernel of {disc.de_rham_family} space '{disc.fe_space}'."
                ),
                remediation="Use HypreAMS for H(curl) Nedelec or HypreADS / hybridization for H(div) Raviart-Thomas.",
            )
        )

    # Rule 6: Saddle-point LBB inf-sup check
    if op.saddle_point and disc.de_rham_family == "H1":
        issues.append(
            CompatibilityIssue(
                severity="ERROR",
                code="SADDLE_POINT_INF_SUP_VIOLATION",
                layers="Operator <-> Discretization",
                message="Equal-order single H1 space on a saddle-point system violates the LBB inf-sup stability condition.",
                remediation="Use an inf-sup stable mixed pair such as Taylor-Hood Q_{p}/Q_{p-1} or H(div)-L2 (RT/DG).",
            )
        )

    # Warning: Multi-GPU LOR-AMG without GPU-Aware MPI
    if op.backend == "cuda" and op.mpi_ranks >= 2 and "AMG" in p_cat and not op.gpu_aware_mpi:
        issues.append(
            CompatibilityIssue(
                severity="WARNING",
                code="MULTI_GPU_AMG_HOST_STAGING",
                layers="Preconditioner <-> Parallel Hardware",
                message="Multi-GPU AMG with GPU_AWARE_MPI=OFF incurs host-staged halo latency (0.53x-0.68x scaling in benchmarks).",
                remediation="Enable HYPRE_WITH_GPU_AWARE_MPI=ON (1.21x-2.22x speedup) or use Partial-Assembly Jacobi if well-conditioned.",
            )
        )

    has_error = any(i.severity == "ERROR" for i in issues)
    return CompatibilityReport(compatible=not has_error, issues=tuple(issues))


def _select_discretization(op: OperatorStructure) -> DiscretizationPlan:
    family = op.pde_family.lower()
    t_scheme = "IMPLICIT_CRANK_NICOLSON" if (op.transient or family == "heat") else "STEADY"

    if op.coupled_fields >= 2 or "coupled" in family or family == "stokes" or op.saddle_point:
        if op.saddle_point:
            p_u = max(2, op.polynomial_order)
            return DiscretizationPlan(
                fe_space=f"Taylor-Hood H1^d(order={p_u}) x H1(order={p_u - 1}) [or RT_{p_u - 1} x L2_{p_u - 1}]",
                de_rham_family="Mixed_Saddle",
                polynomial_order=p_u,
                assembly_mode="FULL",
                assembly_detail="FULL (HypreParMatrix blocks inside BlockOperator)",
                time_scheme=t_scheme,
                rationale="Inf-sup stable mixed velocity-pressure / flux-potential pairing prevents spurious pressure modes.",
            )
        return DiscretizationPlan(
            fe_space=f"Block H1_FECollection(order={op.polynomial_order}, fields={op.coupled_fields})",
            de_rham_family="Block_H1",
            polynomial_order=op.polynomial_order,
            assembly_mode="FULL",
            assembly_detail="FULL (HypreParMatrix blocks inside BlockOperator)",
            time_scheme=t_scheme,
            rationale="Per-field H1 conforming spaces coupled via block operators preserve inter-field conservation.",
        )

    if family in ("maxwell", "hcurl", "electromagnetics"):
        return DiscretizationPlan(
            fe_space=f"ND_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            de_rham_family="H(curl)",
            polynomial_order=op.polynomial_order,
            assembly_mode="FULL",
            assembly_detail="FULL (HypreParMatrix for HypreAMS)",
            time_scheme=t_scheme,
            rationale="Tangentially continuous Nedelec edge elements preserve the de Rham curl operator and eliminate spurious modes.",
        )

    if family in ("grad_div", "hdiv", "darcy"):
        rt_ord = max(0, op.polynomial_order - 1)
        return DiscretizationPlan(
            fe_space=f"RT_FECollection(order={rt_ord}, dim={op.dimension})",
            de_rham_family="H(div)",
            polynomial_order=op.polynomial_order,
            assembly_mode="FULL",
            assembly_detail="FULL (HypreParMatrix for HypreADS)",
            time_scheme=t_scheme,
            rationale="Normally continuous Raviart-Thomas face elements enforce exact local mass/flux conservation.",
        )

    if op.discontinuous_solution or family == "dg":
        return DiscretizationPlan(
            fe_space=f"DG_FECollection(order={op.polynomial_order}, dim={op.dimension}, GaussLobatto)",
            de_rham_family="L2_DG",
            polynomial_order=op.polynomial_order,
            assembly_mode="FULL",
            assembly_detail="FULL (interior + boundary face SIPG assembly)",
            time_scheme=t_scheme,
            rationale="Broken L2 space with SIPG face penalties captures discontinuities and sharp internal layers without Gibbs oscillation.",
        )

    if op.nonlinear:
        return DiscretizationPlan(
            fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            de_rham_family="H1",
            polynomial_order=op.polynomial_order,
            assembly_mode="FULL",
            assembly_detail="FULL (exact tangent Jacobian assembly per Newton step)",
            time_scheme=t_scheme,
            rationale="Full tangent CSR assembly supports exact Newton Jacobian updates with robust algebraic multigrid.",
        )

    use_pa = op.backend == "cuda"
    asm = "PARTIAL" if use_pa else "FULL"
    if use_pa and op.mpi_ranks >= 2 and op.gpu_aware_mpi:
        detail = "PARTIAL (keep host-staged Jacobi halos on SYS PCIe; use HYPRE GPU_AWARE_MPI=ON when AMG is required)"
    elif use_pa and op.polynomial_order >= 8 and op.multi_rhs_horizon >= 10:
        detail = "PARTIAL (with legacy LOR assembly for Q8)"
    else:
        detail = asm
    return DiscretizationPlan(
        fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
        de_rham_family="H1",
        polynomial_order=op.polynomial_order,
        assembly_mode=asm,
        assembly_detail=detail,
        time_scheme=t_scheme,
        rationale=(
            "Tensor-product Partial Assembly reduces high-order storage from O(p^(2d)) to O(p^d) and operator action to O(p^(d+1)) on GPU."
            if use_pa
            else "Standard H1 Lagrange space with full sparse CSR matrix assembly on CPU."
        ),
    )


def _select_solver(op: OperatorStructure, disc: DiscretizationPlan) -> SolverPlan:
    nl = "NEWTON_KRYLOV" if op.nonlinear else "NONE"
    rhs_policy = "REUSE_PRECONDITIONER" if op.multi_rhs_horizon >= 2 else "SINGLE_SOLVE"

    if op.nonlinear:
        return SolverPlan(
            nonlinear_solver="Newton-Krylov (exact Jacobian, rel_tol=1e-12)",
            linear_solver="GMRES(50)",
            requires_spd_preconditioner=False,
            multi_rhs_policy=rhs_policy,
            rationale="Nonlinear tangent Jacobians are generally non-symmetric; inexact Newton + GMRES(50) ensures quadratic local convergence.",
        )

    if op.saddle_point and op.symmetric:
        return SolverPlan(
            nonlinear_solver="None (linear)",
            linear_solver="MINRES",
            requires_spd_preconditioner=True,
            multi_rhs_policy=rhs_policy,
            rationale="Symmetric indefinite saddle-point operator is optimally solved by short-recurrence MINRES without GMRES restart stagnation.",
        )

    if op.coupled_fields >= 2 or not op.symmetric or not op.positive_definite:
        return SolverPlan(
            nonlinear_solver="None (linear)",
            linear_solver="GMRES(50)",
            requires_spd_preconditioner=False,
            multi_rhs_policy=rhs_policy,
            rationale="Non-symmetric or non-coercive coupling breaks CG orthogonality; restarted GMRES(50) guarantees residual minimization.",
        )

    return SolverPlan(
        nonlinear_solver="None (linear)",
        linear_solver="PCG",
        requires_spd_preconditioner=True,
        multi_rhs_policy=rhs_policy,
        rationale="Coercive symmetric positive-definite operator enables optimal 3-term recurrence Preconditioned Conjugate Gradient (PCG).",
    )


def _select_preconditioner(
    op: OperatorStructure,
    disc: DiscretizationPlan,
    solver: SolverPlan,
) -> PreconditionerPlan:
    halo = (
        "SINGLE_RANK"
        if op.mpi_ranks == 1
        else ("GPU_AWARE_DIRECT" if op.gpu_aware_mpi else "HOST_STAGED_HALO")
    )

    if disc.de_rham_family == "Mixed_Saddle":
        if solver.linear_solver == "MINRES":
            return PreconditionerPlan(
                preconditioner="BlockDiagonalPreconditioner (Schur / AMG diagonal blocks)",
                category="BLOCK_SCHUR_DIAG",
                requires_explicit_csr=True,
                is_spd=True,
                is_variable_across_iters=False,
                mpi_halo_strategy=halo,
                rationale="SPD block-diagonal velocity-AMG + Cahouet-Chabard pressure Schur approximation preserves MINRES symmetry.",
            )
        return PreconditionerPlan(
            preconditioner="BlockTriangularPreconditioner (Schur lower/upper triangular)",
            category="BLOCK_SCHUR_TRI",
            requires_explicit_csr=True,
            is_spd=False,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Block-triangular Schur factorization clusters eigenvalues to {1} under GMRES.",
        )

    if disc.de_rham_family == "Block_H1":
        return PreconditionerPlan(
            preconditioner="BlockDiagonalPreconditioner (HypreBoomerAMG on diagonal blocks)",
            category="BLOCK_SCHUR_DIAG",
            requires_explicit_csr=True,
            is_spd=op.symmetric and op.positive_definite,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Field-split diagonal BoomerAMG removes mesh-size stiffness on each diagonal block.",
        )

    if disc.de_rham_family == "H(curl)":
        return PreconditionerPlan(
            preconditioner="HypreAMS (Auxiliary-space Maxwell Solver)",
            category="AUX_SPACE_AMS_ADS",
            requires_explicit_csr=True,
            is_spd=True,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Discrete gradient lifting into H1 auxiliary space resolves the curl nullspace with mesh-independent iterations.",
        )

    if disc.de_rham_family == "H(div)":
        return PreconditionerPlan(
            preconditioner="HypreADS (Auxiliary-space Divergence Solver)",
            category="AUX_SPACE_AMS_ADS",
            requires_explicit_csr=True,
            is_spd=True,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Auxiliary curl/gradient subspace correction resolves divergence-free kernel modes in H(div).",
        )

    if disc.de_rham_family == "L2_DG":
        is_sym = op.symmetric and op.positive_definite
        return PreconditionerPlan(
            preconditioner="HypreBoomerAMG" if is_sym else "BlockJacobi / HypreILU",
            category="BOOMER_AMG" if is_sym else "JACOBI_CHEBYSHEV",
            requires_explicit_csr=True,
            is_spd=is_sym,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Assembled SIPG CSR matrix is SPD for symmetric diffusion and amenable to algebraic multigrid.",
        )

    if op.nonlinear:
        return PreconditionerPlan(
            preconditioner="HypreBoomerAMG",
            category="BOOMER_AMG",
            requires_explicit_csr=True,
            is_spd=False,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Algebraic multigrid on the updated Newton tangent CSR matrix bounds linear inner iterations across mesh refinements.",
        )

    # Linear H1 SPD rules grounded in GPU benchmarks
    if op.backend == "cuda" and op.mpi_ranks >= 2:
        if op.gpu_aware_mpi:
            if op.high_contrast_coeff or op.multi_rhs_horizon >= 10:
                return PreconditionerPlan(
                    preconditioner="LOR-AMG with GPU_AWARE_MPI=ON",
                    category="LOR_AMG",
                    requires_explicit_csr=False,
                    is_spd=True,
                    is_variable_across_iters=False,
                    mpi_halo_strategy="GPU_AWARE_DIRECT",
                    rationale="Low-Order Refined AMG with GPU-Aware MPI accelerates multi-GPU ill-conditioned/multi-RHS solves by 1.21x-2.22x.",
                )
            return PreconditionerPlan(
                preconditioner="OperatorJacobiSmoother (well-conditioned) / LOR-AMG with GPU_AWARE_MPI=ON (ill-conditioned multi-GPU)",
                category="JACOBI_CHEBYSHEV",
                requires_explicit_csr=False,
                is_spd=True,
                is_variable_across_iters=False,
                mpi_halo_strategy="HOST_STAGED_HALO",
                rationale="Across PCIe interconnects without NVLink, Partial-Assembly Jacobi avoids AMG coarse-level communication overhead (0.22s vs 2.39s at 2.15M DOFs); escalate to GPU_AWARE_MPI=ON LOR-AMG for jump coefficients.",
            )
        return PreconditionerPlan(
            preconditioner="OperatorJacobiSmoother (or p-multigrid with low-level AMG)",
            category="JACOBI_CHEBYSHEV",
            requires_explicit_csr=False,
            is_spd=True,
            is_variable_across_iters=False,
            mpi_halo_strategy="HOST_STAGED_HALO",
            rationale="When GPU_AWARE_MPI=OFF, matrix-free Jacobi achieves 1.9x-2.0x 2-GPU end-to-end scaling without host-staged AMG setup bottlenecks.",
        )

    if op.backend == "cuda" and op.polynomial_order >= 8:
        if op.multi_rhs_horizon >= 10:
            return PreconditionerPlan(
                preconditioner="LOR-AMG (reused across RHS horizon)",
                category="LOR_AMG",
                requires_explicit_csr=False,
                is_spd=True,
                is_variable_across_iters=False,
                mpi_halo_strategy=halo,
                rationale="Paired Q8 measurements show LOR-AMG amortizes its ~10.5s setup and overtakes p-multigrid at >= 10 right-hand sides.",
            )
        return PreconditionerPlan(
            preconditioner="p-multigrid (Chebyshev + Q1 CUDA BoomerAMG)",
            category="P_MULTIGRID",
            requires_explicit_csr=False,
            is_spd=True,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="For Q8 with < 10 right-hand sides, p-multigrid (~0.6s setup) minimizes total wall time while remaining Partial-Assembly compatible.",
        )

    if op.backend == "cuda":
        if op.polynomial_order <= 4 and op.multi_rhs_horizon == 1 and not op.high_contrast_coeff:
            return PreconditionerPlan(
                preconditioner="OperatorJacobiSmoother",
                category="JACOBI_CHEBYSHEV",
                requires_explicit_csr=False,
                is_spd=True,
                is_variable_across_iters=False,
                mpi_halo_strategy=halo,
                rationale="Zero-setup diagonal smoother on Partial Assembly minimizes single-solve total wall time for Q1-Q4.",
            )
        return PreconditionerPlan(
            preconditioner="LOR-AMG (Low-Order Refined HypreBoomerAMG)",
            category="LOR_AMG",
            requires_explicit_csr=False,
            is_spd=True,
            is_variable_across_iters=False,
            mpi_halo_strategy=halo,
            rationale="Spectrally equivalent low-order refined mesh enables algebraic multigrid while keeping the high-order operator in Partial Assembly.",
        )

    return PreconditionerPlan(
        preconditioner="HypreBoomerAMG",
        category="BOOMER_AMG",
        requires_explicit_csr=True,
        is_spd=op.symmetric and op.positive_definite,
        is_variable_across_iters=False,
        mpi_halo_strategy=halo,
        rationale="Classical algebraic multigrid on assembled CSR matrix provides O(N) mesh-independent convergence.",
    )


def recommend_strategy(op: OperatorStructure) -> SolverRecommendation:
    """Select decoupled 3-layer Discretization, Solver, and Preconditioner plans and verify compatibility."""
    if op.dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if op.polynomial_order < 1:
        raise ValueError("polynomial_order must be >= 1")
    if op.coupled_fields < 1 or op.mpi_ranks < 1 or op.multi_rhs_horizon < 1:
        raise ValueError("coupled_fields, mpi_ranks and multi_rhs_horizon must be >= 1")

    disc = _select_discretization(op)
    solver = _select_solver(op, disc)
    prec = _select_preconditioner(op, disc, solver)
    compat = validate_pipeline_compatibility(op, disc, solver, prec)

    family = op.pde_family.lower()
    if disc.de_rham_family == "Mixed_Saddle":
        ref = "docs/THERMAL_FLUID_DISSIPATION_2026-12-09.md"
        alts = ("GMRES(50) + BlockTriangularPreconditioner", "Direct MUMPS/SuperLU for < 200k DOFs")
        fb = "Switch to GMRES(50) with block-triangular Schur preconditioning."
        conds = ("symmetric block operator", "inf-sup stable mixed pair")
    elif disc.de_rham_family == "Block_H1":
        ref = "docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m5"
        alts = ("FGMRES(50) + BlockTriangularPreconditioner", "Monolithic AMG")
        fb = "Increase GMRES restart dimension to 100 or use block lower-triangular Gauss-Seidel."
        conds = ("coupled multi-field PDE", "invertible diagonal blocks")
    elif disc.de_rham_family == "H(curl)":
        ref = "docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m1"
        alts = ("LOR-AMS for high order p >= 3", "Direct solver for small 2D/3D cases")
        fb = "Switch to GMRES(50)+HypreAMS if indefinite shift is present."
        conds = ("H(curl)-conforming Nedelec elements", "positive mass/shift term")
    elif disc.de_rham_family == "H(div)":
        ref = "docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m2"
        alts = ("Hybridization + H1 AMG", "2D H(div) via rotated curl space")
        fb = "Use hybridized static condensation to an SPD trace system if memory is tight."
        conds = ("H(div)-conforming Raviart-Thomas elements", "positive vector mass term")
    elif disc.de_rham_family == "L2_DG":
        ref = "docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m3"
        alts = ("BR2 DG stabilization", "Matrix-free explicit RK-DG for hyperbolic transport")
        fb = "Increase SIPG penalty kappa by 2x and switch linear solver to GMRES(50)."
        conds = ("sufficient interior penalty kappa for coercivity", "broken L2 space")
    elif op.nonlinear:
        ref = "docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m4"
        alts = ("Armijo line-search Newton", "Picard warm-start + Newton")
        fb = "Run 3 Picard warm-start steps before switching to exact-Jacobian Newton."
        conds = ("smooth nonlinear constitutive law", "positive tangent diffusivity")
    elif op.backend == "cuda" and op.mpi_ranks >= 2:
        ref = (
            "docs/FRONTIERS_CAD_GPUAWARE_UQ_HITL_2026-12-09.md#frontier-2"
            if op.gpu_aware_mpi
            else "docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#2-e2"
        )
        alts = ("LOR-AMG with GPU_AWARE_MPI=ON", "Single-GPU LOR-AMG when VRAM suffices")
        fb = "Fall back to single-GPU execution if DOF count < 1M and halo latency dominates."
        conds = ("multi-GPU CUDA execution", "SPD elliptic/parabolic operator")
    elif op.backend == "cuda" and op.polynomial_order >= 8:
        ref = "docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#1-e1"
        alts = ("LOR-AMG (>= 10 RHS)" if op.multi_rhs_horizon < 10 else "p-multigrid (< 10 RHS)",)
        fb = "Fall back to OperatorJacobiSmoother if multigrid hierarchy setup exceeds memory budget."
        conds = ("high-order Q8 CUDA Partial Assembly", f"multi_rhs_horizon={op.multi_rhs_horizon}")
    else:
        ref = "docs/A100_POISSON_AMR_2026-12-06.md"
        alts = ("p-multigrid", "LOR-AMG", "Full-Assembly HypreBoomerAMG")
        fb = "Escalate from Jacobi to LOR-AMG / BoomerAMG if PCG iterations exceed 500."
        conds = (f"{family} H1 SPD operator",)

    combined_rationale = (
        f"[Discretization] {disc.rationale} "
        f"[Solver] {solver.rationale} "
        f"[Preconditioner] {prec.rationale}"
    )
    return SolverRecommendation(
        fe_space=disc.fe_space,
        assembly_mode=disc.assembly_detail,
        nonlinear_solver=solver.nonlinear_solver,
        linear_solver=solver.linear_solver,
        preconditioner=prec.preconditioner,
        rationale=combined_rationale,
        applicable_conditions=conds,
        alternatives=alts,
        fallback_strategy=fb,
        empirical_evidence_ref=ref,
        discretization_plan=disc,
        solver_plan=solver,
        preconditioner_plan=prec,
        compatibility=compat,
    )
