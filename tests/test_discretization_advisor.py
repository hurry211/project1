"""Unit tests for the decoupled 3-layer MFEM Discretization, Solver & Preconditioner advisor & compatibility verifier."""

import pytest

from sciagent.discretization_advisor import (
    DiscretizationPlan,
    OperatorStructure,
    PreconditionerPlan,
    SolverPlan,
    recommend_strategy,
    validate_pipeline_compatibility,
)


def test_hcurl_hdiv_dg_nonlinear_and_coupled_rules():
    rec_curl = recommend_strategy(OperatorStructure(pde_family="maxwell", dimension=3, polynomial_order=2))
    assert "ND_FECollection" in rec_curl.fe_space and "HypreAMS" in rec_curl.preconditioner and rec_curl.linear_solver == "PCG"
    assert rec_curl.discretization_plan is not None and rec_curl.discretization_plan.de_rham_family == "H(curl)"
    assert rec_curl.compatibility is not None and rec_curl.compatibility.compatible is True

    rec_div = recommend_strategy(OperatorStructure(pde_family="grad_div", dimension=3, polynomial_order=1))
    assert "RT_FECollection" in rec_div.fe_space and "HypreADS" in rec_div.preconditioner
    assert rec_div.discretization_plan.de_rham_family == "H(div)"
    assert rec_div.compatibility.compatible is True

    rec_dg = recommend_strategy(OperatorStructure(pde_family="diffusion", discontinuous_solution=True, polynomial_order=2))
    assert "DG_FECollection" in rec_dg.fe_space and "BoomerAMG" in rec_dg.preconditioner
    assert rec_dg.compatibility.compatible is True

    rec_nl = recommend_strategy(OperatorStructure(pde_family="diffusion", nonlinear=True, symmetric=False))
    assert "Newton-Krylov" in rec_nl.nonlinear_solver and "GMRES" in rec_nl.linear_solver
    assert rec_nl.compatibility.compatible is True

    rec_coupled = recommend_strategy(
        OperatorStructure(pde_family="coupled_reaction_diffusion", coupled_fields=2, symmetric=False)
    )
    assert "BlockOperator" in rec_coupled.assembly_mode and "GMRES" in rec_coupled.linear_solver
    assert "BlockDiagonalPreconditioner" in rec_coupled.preconditioner
    assert rec_coupled.compatibility.compatible is True

    rec_saddle = recommend_strategy(
        OperatorStructure(pde_family="stokes", coupled_fields=2, symmetric=True, saddle_point=True)
    )
    assert rec_saddle.linear_solver == "MINRES"
    assert rec_saddle.discretization_plan.de_rham_family == "Mixed_Saddle"
    assert rec_saddle.compatibility.compatible is True


def test_a100_empirical_e1_q8_crossover_and_e2_multi_gpu_rules():
    q8_short = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=8, multi_rhs_horizon=6, backend="cuda")
    )
    assert "p-multigrid" in q8_short.preconditioner
    assert q8_short.compatibility.compatible is True

    q8_long = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=8, multi_rhs_horizon=12, backend="cuda")
    )
    assert "LOR-AMG" in q8_long.preconditioner
    assert q8_long.solver_plan.multi_rhs_policy == "REUSE_PRECONDITIONER"
    assert q8_long.compatibility.compatible is True

    multi_gpu = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=4, backend="cuda", mpi_ranks=2, gpu_aware_mpi=False)
    )
    assert multi_gpu.assembly_mode == "PARTIAL" and "Jacobi" in multi_gpu.preconditioner

    multi_gpu_on = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=4, backend="cuda", mpi_ranks=2, gpu_aware_mpi=True)
    )
    assert "GPU_AWARE_MPI=ON" in multi_gpu_on.preconditioner
    assert "frontier-2" in multi_gpu_on.empirical_evidence_ref


def test_cross_layer_compatibility_verifier_catches_all_illegal_combinations():
    op_spd = OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=4, backend="cuda")
    disc_pa = DiscretizationPlan("H1(p=4)", "H1", 4, "PARTIAL", "PARTIAL", "STEADY", "")
    solver_pcg = SolverPlan("NONE", "PCG", True, "SINGLE_SOLVE", "")
    prec_csr_amg = PreconditionerPlan("HypreBoomerAMG", "BOOMER_AMG", True, True, False, "SINGLE_RANK", "")

    # 1. Partial Assembly + explicit-CSR BoomerAMG without LOR bridge -> PA_CSR_MISMATCH
    r1 = validate_pipeline_compatibility(op_spd, disc_pa, solver_pcg, prec_csr_amg)
    assert not r1.compatible and any(i.code == "PA_CSR_MISMATCH" for i in r1.issues)

    # 2. Saddle-point Stokes + PCG or single equal-order H1 or MINRES + non-SPD BlockTriangular
    op_stokes = OperatorStructure(pde_family="stokes", coupled_fields=2, symmetric=True, positive_definite=False, saddle_point=True)
    disc_bad_h1 = DiscretizationPlan("H1(p=2)", "H1", 2, "FULL", "FULL", "STEADY", "")
    solver_minres = SolverPlan("NONE", "MINRES", True, "SINGLE_SOLVE", "")
    prec_tri = PreconditionerPlan("BlockTriangularSchur", "BLOCK_SCHUR_TRI", True, False, False, "SINGLE_RANK", "")
    r2 = validate_pipeline_compatibility(op_stokes, disc_bad_h1, solver_minres, prec_tri)
    codes2 = {i.code for i in r2.issues}
    assert not r2.compatible
    assert "SADDLE_POINT_INF_SUP_VIOLATION" in codes2
    assert "KRYLOV_NON_SPD_PRECONDITIONER" in codes2

    r2_pcg = validate_pipeline_compatibility(op_stokes, recommend_strategy(op_stokes).discretization_plan, solver_pcg, recommend_strategy(op_stokes).preconditioner_plan)
    assert not r2_pcg.compatible and any(i.code == "PCG_NON_SPD_OPERATOR" for i in r2_pcg.issues)

    # 3. H(curl) Nedelec + scalar BoomerAMG -> DE_RHAM_NULLSPACE_AMG_MISMATCH
    op_curl = OperatorStructure(pde_family="maxwell", dimension=3, polynomial_order=2)
    disc_curl = recommend_strategy(op_curl).discretization_plan
    r3 = validate_pipeline_compatibility(op_curl, disc_curl, solver_pcg, prec_csr_amg)
    assert not r3.compatible and any(i.code == "DE_RHAM_NULLSPACE_AMG_MISMATCH" for i in r3.issues)

    # 4. Variable inner-Krylov preconditioner without FGMRES -> VARIABLE_PREC_REQUIRES_FGMRES
    solver_gmres = SolverPlan("NONE", "GMRES(50)", False, "SINGLE_SOLVE", "")
    prec_var = PreconditionerPlan("InnerKrylov", "BLOCK_SCHUR_TRI", True, False, True, "SINGLE_RANK", "")
    r4 = validate_pipeline_compatibility(op_spd, DiscretizationPlan("H1", "H1", 2, "FULL", "FULL", "STEADY", ""), solver_gmres, prec_var)
    assert not r4.compatible and any(i.code == "VARIABLE_PREC_REQUIRES_FGMRES" for i in r4.issues)


def test_advisor_rejects_invalid_operator_structure():
    with pytest.raises(ValueError):
        recommend_strategy(OperatorStructure(pde_family="poisson", dimension=4))
    with pytest.raises(ValueError):
        recommend_strategy(OperatorStructure(pde_family="poisson", polynomial_order=0))
