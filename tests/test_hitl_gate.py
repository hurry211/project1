"""Unit tests for the Human-in-the-Loop (HITL) risk policy & tamper-evident gate."""

import pytest

from sciagent.hitl_gate import (
    ActionProposal,
    ApprovalTamperError,
    evaluate_hitl_policy,
    issue_approval_receipt,
    verify_execution_authorization,
)


def test_auto_approved_within_budget_and_uq_certified() -> None:
    p = ActionProposal(
        proposal_id="auto-01",
        action_kind="solve_delivery",
        physics_modified=False,
        frozen_target_l2=1e-3,
        proposed_target_l2=1e-3,
        estimated_dofs=500_000,
        mpi_ranks=2,
        uq_verdict="CERTIFIED_ROBUST",
    )
    policy = evaluate_hitl_policy(p)
    assert not policy.requires_human_approval
    ok, msg = verify_execution_authorization(p, None)
    assert ok and msg == "AUTO_APPROVED"


def test_hitl_escalates_on_uq_tolerance_physics_and_rejects_tampering() -> None:
    p = ActionProposal(
        proposal_id="uq-escalate-01",
        action_kind="solve_delivery",
        physics_modified=True,
        frozen_target_l2=1e-4,
        proposed_target_l2=5e-4,
        estimated_dofs=200_000,
        mpi_ranks=2,
        uq_verdict="ESCALATE_HITL",
    )
    policy = evaluate_hitl_policy(p)
    assert policy.requires_human_approval
    assert set(policy.triggered_rules) == {
        "PHYSICS_OR_BC_MODIFIED",
        "TOLERANCE_RELAXATION_PROPOSED",
        "LEVEL5_UQ_EXCEEDS_SAFETY_CEILING",
    }

    ok_missing, msg_missing = verify_execution_authorization(p, None)
    assert not ok_missing
    assert msg_missing.startswith("BLOCKED_MISSING_HITL_APPROVAL")

    receipt = issue_approval_receipt(
        p,
        reviewer="Prof. Li (Examiner)",
        decision="APPROVE",
        rationale="Reviewed Level-5 tail exceedance and approved physical tolerance adjustment.",
    )
    ok_signed, msg_signed = verify_execution_authorization(p, receipt)
    assert ok_signed and msg_signed == "APPROVED_BY_REVIEWER:Prof. Li (Examiner)"

    # Mutate proposal post-signature -> must raise ApprovalTamperError
    tampered = ActionProposal(**{**p.__dict__, "proposed_target_l2": 1e-2})
    with pytest.raises(ApprovalTamperError):
        verify_execution_authorization(tampered, receipt)


def test_hitl_console_handlers_and_html_render() -> None:
    from sciagent.hitl_console import (
        api_advise,
        api_hitl_sign,
        collect_dashboard_payload,
        render_dashboard_html,
    )

    adv = api_advise(
        {
            "pde_family": "maxwell",
            "dimension": 3,
            "polynomial_order": 2,
            "mpi_ranks": 1,
            "gpu_aware_mpi": False,
        }
    )
    assert "HypreAMS" in adv["preconditioner"]

    signed = api_hitl_sign(
        {
            "proposal": {
                "proposal_id": "console-01",
                "action_kind": "solve_delivery",
                "uq_verdict": "ESCALATE_HITL",
            },
            "reviewer": "Examiner",
            "decision": "APPROVE",
            "rationale": "Checked tail bound",
            "simulate_tamper": True,
        }
    )
    assert signed["policy"]["requires_human_approval"] is True
    assert signed["post_sign_tamper_simulation"]["tamper_blocked"] is True

    html = render_dashboard_html(collect_dashboard_payload(), live_backend=False)
    assert "MFEM 可信科学计算智能体" in html
    assert "ESCALATE_HITL" in html

