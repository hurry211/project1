"""Unit tests for the structured MFEM discretization & solver rule engine."""

import pytest

from sciagent.discretization_advisor import OperatorStructure, recommend_strategy


def test_hcurl_hdiv_dg_nonlinear_and_coupled_rules():
    rec_curl = recommend_strategy(OperatorStructure(pde_family="maxwell", dimension=3, polynomial_order=2))
    assert "ND_FECollection" in rec_curl.fe_space and "HypreAMS" in rec_curl.preconditioner and rec_curl.linear_solver == "PCG"

    rec_div = recommend_strategy(OperatorStructure(pde_family="grad_div", dimension=3, polynomial_order=1))
    assert "RT_FECollection" in rec_div.fe_space and "HypreADS" in rec_div.preconditioner

    rec_dg = recommend_strategy(OperatorStructure(pde_family="diffusion", discontinuous_solution=True, polynomial_order=2))
    assert "DG_FECollection" in rec_dg.fe_space and "BoomerAMG" in rec_dg.preconditioner

    rec_nl = recommend_strategy(OperatorStructure(pde_family="diffusion", nonlinear=True, symmetric=False))
    assert "Newton-Krylov" in rec_nl.nonlinear_solver and "GMRES" in rec_nl.linear_solver

    rec_coupled = recommend_strategy(
        OperatorStructure(pde_family="coupled_reaction_diffusion", coupled_fields=2, symmetric=False)
    )
    assert "BlockOperator" in rec_coupled.assembly_mode and "GMRES" in rec_coupled.linear_solver
    assert "BlockDiagonalPreconditioner" in rec_coupled.preconditioner

    rec_saddle = recommend_strategy(
        OperatorStructure(pde_family="stokes", coupled_fields=2, symmetric=True, saddle_point=True)
    )
    assert rec_saddle.linear_solver == "MINRES"


def test_a100_empirical_e1_q8_crossover_and_e2_multi_gpu_rules():
    q8_short = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=8, multi_rhs_horizon=6, backend="cuda")
    )
    assert "p-multigrid" in q8_short.preconditioner

    q8_long = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=8, multi_rhs_horizon=12, backend="cuda")
    )
    assert "LOR-AMG" in q8_long.preconditioner

    multi_gpu = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=4, backend="cuda", mpi_ranks=2, gpu_aware_mpi=False)
    )
    assert multi_gpu.assembly_mode == "PARTIAL" and "Jacobi" in multi_gpu.preconditioner

    multi_gpu_on = recommend_strategy(
        OperatorStructure(pde_family="poisson", dimension=3, polynomial_order=4, backend="cuda", mpi_ranks=2, gpu_aware_mpi=True)
    )
    assert "GPU_AWARE_MPI=ON" in multi_gpu_on.preconditioner
    assert "frontier-2" in multi_gpu_on.empirical_evidence_ref


def test_advisor_rejects_invalid_operator_structure():
    with pytest.raises(ValueError):
        recommend_strategy(OperatorStructure(pde_family="poisson", dimension=4))
    with pytest.raises(ValueError):
        recommend_strategy(OperatorStructure(pde_family="poisson", polynomial_order=0))
