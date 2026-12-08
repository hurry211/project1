"""Rule-based discretization, solver and preconditioner advisor grounded in MFEM & A100 evidence."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OperatorStructure:
    """Mathematical and execution properties extracted from a frozen ProblemSpec."""

    pde_family: str  # poisson, diffusion, heat, elasticity, maxwell, grad_div, darcy, coupled_reaction_diffusion
    dimension: int = 2
    polynomial_order: int = 2
    symmetric: bool = True
    positive_definite: bool = True
    nonlinear: bool = False
    coupled_fields: int = 1
    saddle_point: bool = False
    discontinuous_solution: bool = False
    estimated_dofs: int = 100_000
    multi_rhs_horizon: int = 1
    backend: str = "cuda"
    mpi_ranks: int = 1
    gpu_aware_mpi: bool = False


@dataclass(frozen=True)
class SolverRecommendation:
    """Structured recommendation with rationale, applicability, alternatives and fallback."""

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


def recommend_strategy(op: OperatorStructure) -> SolverRecommendation:
    """Select FE space, assembly mode, linear/nonlinear solver and preconditioner from structure."""
    if op.dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if op.polynomial_order < 1:
        raise ValueError("polynomial_order must be >= 1")
    if op.coupled_fields < 1 or op.mpi_ranks < 1 or op.multi_rhs_horizon < 1:
        raise ValueError("coupled_fields, mpi_ranks and multi_rhs_horizon must be >= 1")

    family = op.pde_family.lower()

    # 1. Coupled multi-field block systems
    if op.coupled_fields >= 2 or "coupled" in family:
        if op.saddle_point and op.symmetric:
            return SolverRecommendation(
                fe_space="Mixed Block Space (e.g., H1/L2 or RT/L2)",
                assembly_mode="FULL (HypreParMatrix blocks inside BlockOperator)",
                nonlinear_solver="Newton-Krylov" if op.nonlinear else "None (linear)",
                linear_solver="MINRES",
                preconditioner="BlockDiagonalPreconditioner (Schur / AMG diagonal blocks)",
                rationale="Symmetric indefinite saddle-point block system requires MINRES with SPD block preconditioner.",
                applicable_conditions=("symmetric block operator", "inf-sup stable mixed pair"),
                alternatives=("GMRES + BlockTriangularPreconditioner", "Direct MUMPS/SuperLU for < 200k DOFs"),
                fallback_strategy="Switch to GMRES(50) with block-triangular Schur preconditioning.",
                empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m5",
            )
        return SolverRecommendation(
            fe_space="Block H1_FECollection (per-field ParFiniteElementSpace)",
            assembly_mode="FULL (HypreParMatrix blocks inside BlockOperator)",
            nonlinear_solver="Newton-Krylov" if op.nonlinear else "None (linear)",
            linear_solver="GMRES(50)",
            preconditioner="BlockDiagonalPreconditioner (HypreBoomerAMG on diagonal blocks)",
            rationale="Non-symmetric multi-field coupling breaks CG symmetry; GMRES with AMG block diagonal preserves mesh-independent convergence.",
            applicable_conditions=("strongly coupled multi-field PDE", "SPD or diagonally dominant diagonal blocks"),
            alternatives=("FGMRES + BlockTriangularPreconditioner", "Monolithic AMG / field-split"),
            fallback_strategy="Increase GMRES restart kdim to 100 or switch to block lower-triangular Gauss-Seidel preconditioner.",
            empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m5",
        )

    # 2. H(curl) Maxwell / electromagnetics
    if family in ("maxwell", "hcurl", "electromagnetics"):
        return SolverRecommendation(
            fe_space=f"ND_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            assembly_mode="FULL (HypreParMatrix for HypreAMS)",
            nonlinear_solver="Newton-Krylov" if op.nonlinear else "None (linear)",
            linear_solver="PCG" if (op.symmetric and op.positive_definite) else "GMRES(50)",
            preconditioner="HypreAMS (Auxiliary-space Maxwell Solver)",
            rationale="Curl-curl nullspace degrades scalar AMG; HypreAMS uses discrete gradient auxiliary space for optimal H(curl) scaling.",
            applicable_conditions=("H(curl)-conforming Nedelec elements", "positive mass/shift term or gauge-fixed curl-curl"),
            alternatives=("LOR-AMS for high order p >= 3", "Direct solver for small 2D/3D cases"),
            fallback_strategy="Switch to GMRES(50)+HypreAMS if indefinite/complex shift is present.",
            empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m1",
        )

    # 3. H(div) grad-div / Darcy flux
    if family in ("grad_div", "hdiv", "darcy"):
        return SolverRecommendation(
            fe_space=f"RT_FECollection(order={op.polynomial_order - 1}, dim={op.dimension})",
            assembly_mode="FULL (HypreParMatrix for HypreADS)",
            nonlinear_solver="Newton-Krylov" if op.nonlinear else "None (linear)",
            linear_solver="PCG" if (op.symmetric and op.positive_definite) else "GMRES(50)",
            preconditioner="HypreADS (Auxiliary-space Divergence Solver)",
            rationale="H(div) grad-div operator has large curl nullspace; HypreADS resolves divergence-free modes via auxiliary H(curl)/H1 spaces.",
            applicable_conditions=("3D H(div)-conforming Raviart-Thomas elements", "positive vector mass term"),
            alternatives=("Hybridization + H1 AMG", "2D H(div) via HypreAMS on rotated curl space"),
            fallback_strategy="Use hybridized static condensation to an SPD trace system if ADS setup memory exceeds budget.",
            empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m2",
        )

    # 4. Discontinuous Galerkin (L2 space)
    if op.discontinuous_solution or family == "dg":
        return SolverRecommendation(
            fe_space=f"DG_FECollection(order={op.polynomial_order}, dim={op.dimension}, GaussLobatto)",
            assembly_mode="FULL (interior + boundary face SIPG assembly)",
            nonlinear_solver="Newton-Krylov" if op.nonlinear else "None (linear)",
            linear_solver="PCG" if (op.symmetric and op.positive_definite) else "GMRES(50)",
            preconditioner="HypreBoomerAMG" if op.symmetric else "BlockJacobi / HypreILU",
            rationale="SIPG (sigma=-1, kappa >= 2(p+1)^2) yields an SPD discrete operator for diffusion while handling discontinuous fields and shocks.",
            applicable_conditions=("sufficient interior penalty kappa for coercivity", "L2 broken polynomial space"),
            alternatives=("BR2 DG stabilization", "Partial-assembly matrix-free DG for explicit hyperbolic steps"),
            fallback_strategy="Increase SIPG penalty kappa by 2x and switch linear solver to GMRES(50) if coercivity margin is tight.",
            empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m3",
        )

    # 5. Nonlinear H1 PDEs
    if op.nonlinear:
        return SolverRecommendation(
            fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            assembly_mode="FULL (exact tangent Jacobian assembly per Newton step)",
            nonlinear_solver="Newton-Krylov (exact Jacobian, rel_tol=1e-12)",
            linear_solver="GMRES(50)",
            preconditioner="HypreBoomerAMG",
            rationale="Exact tangent Jacobian with nonlinear convection/diffusion derivative terms achieves quadratic Newton convergence; GMRES handles Jacobian asymmetry.",
            applicable_conditions=("smooth nonlinear constitutive law", "bounded positive diffusivity along Newton trajectory"),
            alternatives=("Damped line-search Newton", "Picard fixed-point iteration for warm-start"),
            fallback_strategy="Run 3 Picard warm-start steps or Armijo backtracking line search if initial residual increases.",
            empirical_evidence_ref="docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m4",
        )

    # 6. Linear H1 SPD systems (grounded in E1, E2 & Frontier-2 A100 empirical measurements)
    if op.backend == "cuda" and op.mpi_ranks >= 2:
        if op.gpu_aware_mpi:
            return SolverRecommendation(
                fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
                assembly_mode="PARTIAL (keep host-staged Jacobi halos on SYS PCIe; use HYPRE GPU_AWARE_MPI=ON when AMG is required)",
                nonlinear_solver="None (linear)",
                linear_solver="PCG",
                preconditioner="OperatorJacobiSmoother (well-conditioned) / LOR-AMG with GPU_AWARE_MPI=ON (ill-conditioned multi-GPU)",
                rationale=(
                    "Frontier-2 dual-A100 measurements show HYPRE_WITH_GPU_AWARE_MPI=ON accelerates 2-GPU LOR-AMG solve by "
                    "1.21x-2.22x over OFF (2.15M Q2: 5.295s -> 2.388s), and raw device MPI hits 26.19 GiB/s over intra-GPU "
                    "CUDA-IPC. However, across non-NVLink SYS PCIe (5.26 ms direct vs 3.38 ms host-staged for 8 MiB), "
                    "partial-assembly Jacobi with host-staged halos remains faster for moderate condition numbers (0.22s vs 2.39s, 1.93x E2E)."
                ),
                applicable_conditions=("multi-GPU CUDA with OpenMPI CUDA + HYPRE_WITH_GPU_AWARE_MPI=ON", "SPD elliptic/parabolic operator"),
                alternatives=("Use GPU_AWARE_MPI=ON + LOR-AMG when jump coefficients prevent Jacobi convergence", "Single-GPU LOR-AMG if VRAM fits"),
                fallback_strategy="Unset MFEM_GPU_AWARE_MPI for matrix-free Jacobi on PCIe SYS nodes without NVLink; fall back to 1-GPU AMG if iterations > 500.",
                empirical_evidence_ref="docs/FRONTIERS_CAD_GPUAWARE_UQ_HITL_2026-12-09.md#frontier-2",
            )
        return SolverRecommendation(
            fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            assembly_mode="PARTIAL",
            nonlinear_solver="None (linear)",
            linear_solver="PCG",
            preconditioner="OperatorJacobiSmoother (or p-multigrid with low-level AMG)",
            rationale="With HYPRE GPU_AWARE_MPI=OFF, 2-GPU LOR-AMG solve suffers host-staging latency (0.53x-0.68x in E2), whereas partial-assembly Jacobi achieves 1.36x-1.64x solve speedup and ~2.0x end-to-end scaling at 2.15M DOFs.",
            applicable_conditions=("multi-GPU CUDA with GPU_AWARE_MPI=OFF", "SPD elliptic/parabolic operator"),
            alternatives=("Rebuild HYPRE with GPU_AWARE_MPI=ON (1.21x-2.22x faster multi-GPU LOR-AMG solve)", "Single-GPU LOR-AMG if VRAM fits"),
            fallback_strategy="Fall back to single-GPU execution if DOF count < 1M and communication dominates.",
            empirical_evidence_ref="docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#2-e2",
        )

    if op.backend == "cuda" and op.polynomial_order >= 8:
        if op.multi_rhs_horizon >= 10:
            return SolverRecommendation(
                fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
                assembly_mode="PARTIAL (with legacy LOR assembly for Q8)",
                nonlinear_solver="None (linear)",
                linear_solver="PCG",
                preconditioner="LOR-AMG (reused across RHS horizon)",
                rationale="Dedicated-A100 paired E1 measurements show LOR-AMG overtakes p-multigrid at median RHS 10 for both sine and localized loads, amortizing its ~10.5s setup.",
                applicable_conditions=("single-A100 Q8 high-order SPD", "expected repeated solves >= 10 on fixed operator"),
                alternatives=("p-multigrid if RHS count < 10 or memory budget < 16 GiB",),
                fallback_strategy="Switch to p-multigrid if LOR assembly fails or setup budget is exceeded.",
                empirical_evidence_ref="docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#1-e1",
            )
        return SolverRecommendation(
            fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
            assembly_mode="PARTIAL",
            nonlinear_solver="None (linear)",
            linear_solver="PCG",
            preconditioner="p-multigrid (Chebyshev + Q1 CUDA BoomerAMG)",
            rationale="For Q8 with < 10 repeated solves, p-multigrid has ~0.6s setup vs ~10.5s for LOR-AMG and minimizes total wall time.",
            applicable_conditions=("single-A100 Q8 high-order SPD", "few repeated solves (< 10)"),
            alternatives=("LOR-AMG for >= 10 repeated solves",),
            fallback_strategy="Use OperatorJacobiSmoother if multigrid hierarchy setup fails.",
            empirical_evidence_ref="docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#1-e1",
        )

    return SolverRecommendation(
        fe_space=f"H1_FECollection(order={op.polynomial_order}, dim={op.dimension})",
        assembly_mode="PARTIAL" if op.backend == "cuda" else "FULL",
        nonlinear_solver="None (linear)",
        linear_solver="PCG" if (op.symmetric and op.positive_definite) else "GMRES(50)",
        preconditioner="OperatorJacobiSmoother" if (op.backend == "cuda" and op.polynomial_order <= 4 and op.multi_rhs_horizon == 1) else "HypreBoomerAMG",
        rationale="Single-solve Q2/Q4 partial assembly on A100 minimizes total time with Jacobi; multi-RHS or high-condition-number cases use BoomerAMG.",
        applicable_conditions=("H1-conforming SPD elliptic or implicit parabolic step",),
        alternatives=("p-multigrid", "LOR-AMG"),
        fallback_strategy="Escalate from Jacobi to HypreBoomerAMG if PCG iterations exceed 500.",
        empirical_evidence_ref="docs/A100_POISSON_AMR_2026-12-06.md",
    )
