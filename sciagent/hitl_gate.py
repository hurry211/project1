"""Human-in-the-Loop (HITL) risk policy engine and tamper-evident cryptographic approval gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


class ApprovalTamperError(ValueError):
    """Raised when an action proposal no longer matches its signed approval receipt."""


@dataclass(frozen=True)
class ActionProposal:
    """Candidate action submitted for HITL risk assessment before execution or delivery."""

    proposal_id: str
    action_kind: str  # solve_delivery | physics_edit | tolerance_change | cluster_allocation
    physics_modified: bool = False
    frozen_target_l2: float = 1e-3
    proposed_target_l2: float = 1e-3
    estimated_dofs: int = 100_000
    mpi_ranks: int = 1
    uq_verdict: str = "CERTIFIED_ROBUST"  # CERTIFIED_ROBUST | ESCALATE_HITL | NOT_RUN
    bc_summary: str = "Dirichlet/Neumann/Robin unchanged"
    max_auto_dofs: int = 2_500_000
    max_auto_ranks: int = 2

    def canonical_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PolicyCheckResult:
    """Deterministic risk classification for an ActionProposal."""

    requires_human_approval: bool
    status: str  # AUTO_APPROVED | REQUIRES_HUMAN_APPROVAL
    triggered_rules: tuple[str, ...]
    proposal_sha256: str


@dataclass(frozen=True)
class ApprovalReceipt:
    """Cryptographically bound human reviewer decision."""

    proposal_id: str
    proposal_sha256: str
    reviewer: str
    decision: str  # APPROVE | REJECT
    rationale: str
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_hitl_policy(proposal: ActionProposal) -> PolicyCheckResult:
    """Classify whether an action can proceed automatically or requires human sign-off."""
    rules: list[str] = []
    if proposal.physics_modified:
        rules.append("PHYSICS_OR_BC_MODIFIED")
    if proposal.proposed_target_l2 > proposal.frozen_target_l2 * (1.0 + 1e-12):
        rules.append("TOLERANCE_RELAXATION_PROPOSED")
    if proposal.estimated_dofs > proposal.max_auto_dofs or proposal.mpi_ranks > proposal.max_auto_ranks:
        rules.append("COMPUTE_ALLOCATION_OVER_AUTO_BUDGET")
    if proposal.uq_verdict == "ESCALATE_HITL":
        rules.append("LEVEL5_UQ_EXCEEDS_SAFETY_CEILING")

    requires = len(rules) > 0
    return PolicyCheckResult(
        requires_human_approval=requires,
        status="REQUIRES_HUMAN_APPROVAL" if requires else "AUTO_APPROVED",
        triggered_rules=tuple(rules),
        proposal_sha256=proposal.canonical_sha256(),
    )


def issue_approval_receipt(
    proposal: ActionProposal,
    *,
    reviewer: str,
    decision: str,
    rationale: str,
) -> ApprovalReceipt:
    """Bind a human reviewer's APPROVE/REJECT decision to the exact proposal SHA-256."""
    norm_decision = decision.strip().upper()
    if norm_decision not in ("APPROVE", "REJECT"):
        raise ValueError("decision must be APPROVE or REJECT")
    if not reviewer.strip() or not rationale.strip():
        raise ValueError("reviewer and rationale must be non-empty")
    p_hash = proposal.canonical_sha256()
    raw = json.dumps(
        {
            "proposal_id": proposal.proposal_id,
            "proposal_sha256": p_hash,
            "reviewer": reviewer.strip(),
            "decision": norm_decision,
            "rationale": rationale.strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    r_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return ApprovalReceipt(
        proposal_id=proposal.proposal_id,
        proposal_sha256=p_hash,
        reviewer=reviewer.strip(),
        decision=norm_decision,
        rationale=rationale.strip(),
        receipt_sha256=r_hash,
    )


def verify_execution_authorization(
    proposal: ActionProposal,
    receipt: ApprovalReceipt | None,
) -> tuple[bool, str]:
    """Enforce policy + cryptographic integrity before allowing execution or delivery."""
    policy = evaluate_hitl_policy(proposal)
    if not policy.requires_human_approval:
        return True, "AUTO_APPROVED"
    if receipt is None:
        return False, f"BLOCKED_MISSING_HITL_APPROVAL:{','.join(policy.triggered_rules)}"
    if receipt.proposal_id != proposal.proposal_id or receipt.proposal_sha256 != proposal.canonical_sha256():
        raise ApprovalTamperError("Proposal parameters were modified after human approval receipt was signed")

    expected = issue_approval_receipt(
        proposal,
        reviewer=receipt.reviewer,
        decision=receipt.decision,
        rationale=receipt.rationale,
    )
    if expected.receipt_sha256 != receipt.receipt_sha256:
        raise ApprovalTamperError("ApprovalReceipt integrity hash mismatch")

    if receipt.decision != "APPROVE":
        return False, f"REJECTED_BY_REVIEWER:{receipt.reviewer}"
    return True, f"APPROVED_BY_REVIEWER:{receipt.reviewer}"
