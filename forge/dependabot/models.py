"""Contracts for the dependabot bumper: candidates, audit findings, evidence, results.

Pydantic (like the sibling ensembles' models) so the loop can serialize evidence straight into
the JSONL decision log and Literal fields validate on construction.

The ``RedundancyReport`` model carries the LLM's redundancy analysis back to the markdown
renderer for the read-only ``--redundancy-report`` sub-mode.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DeltaClass = Literal["patch", "minor", "major", "unknown"]


class BumpCandidate(BaseModel):
    name: str
    current: str
    latest: str
    delta: DeltaClass
    direct: bool = True


class AuditFinding(BaseModel):
    package: str
    vuln_id: str
    fix_versions: list[str] = Field(default_factory=list)
    description: str = ""
    aliases: list[str] = Field(default_factory=list)


class EvidenceBundle(BaseModel):
    """What the risk policy and the sign-off lens judge. ``complete`` is True ONLY when every
    evidence fetch succeeded — missing evidence must read as risk, never as absence of risk."""

    candidate: BumpCandidate
    findings_current: list[AuditFinding] = Field(default_factory=list)  # fixed by this bump
    findings_target: list[AuditFinding] = Field(default_factory=list)  # still present after it
    target_yanked: bool | None = None
    package_age_days: int | None = None
    changelog_url: str | None = None
    typosquat_suspect: str | None = None  # the popular name this is one edit away from
    # v2 provenance signals — best-effort: None means "could not determine" and deliberately
    # does NOT mark the evidence incomplete (they block only when provably True).
    maintainer_changed: bool | None = None  # identity differs between current and target release
    new_install_scripts: bool | None = None  # target sdist adds setup.py / changes build backend
    # v2: OpenSSF Scorecard (best-effort provenance from source repo)
    scorecard_score: float | None = None  # aggregate score from OpenSSF Scorecard
    scorecard_repo: str | None = None  # repo name echoed from the Scorecard payload
    # v2: PEP 740 attestation presence on PyPI — True if any release file has a provenance
    # attestation, False if the lookups succeeded and none do, None on any fetch failure.
    target_attested: bool | None = None
    # Reachability: demote-only signal — is the package actually imported by this repo?
    # True = imported, False = provably not imported (demote priority), None = unknown.
    reachable: bool | None = None
    lockfile_changes: list[str] = Field(default_factory=list)
    complete: bool = False
    # Release-age floor in days, set by adapters whose integrity evidence is weaker than a
    # publisher attestation (Go: the checksum database proves immutability, not authorship).
    # 0 = no floor. An undeterminable age under a floor is ineligible.
    min_age_days: int = 0
    # How this ecosystem words the two registry signals in policy reasons and the evidence
    # block, so a Go advisory does not talk about PyPI.
    yanked_label: str = "yanked on PyPI"
    attestation_label: str = "PEP 740 attestations on PyPI"
    # Set by adapters that KNOW why their evidence is incomplete (e.g. an ecosystem with no
    # provenance source wired) — becomes the advisory task's headline instead of the generic
    # "evidence incomplete" text. None means the incompleteness is a runtime fetch failure.
    incomplete_reason: str | None = None


BumpStatus = Literal["merged", "branched", "advisory", "no-candidates", "planned", "error"]


class BumpResult(BaseModel):
    status: BumpStatus
    reason: str = ""
    candidate: BumpCandidate | None = None
    branch: str | None = None
    change_id: str | None = None
    merged_to_main: bool = False
    evidence: EvidenceBundle | None = None
    tests_passed: bool | None = None


class RedundancyCluster(BaseModel):
    """One cluster of overlapping-purpose dependencies identified by the LLM."""

    purpose: str
    packages: list[str]
    keep: str
    migration_note: str


class RedundancyReport(BaseModel):
    """The LLM's redundancy analysis — clusters of overlapping-purpose dependencies."""

    clusters: list[RedundancyCluster] = Field(default_factory=list)
