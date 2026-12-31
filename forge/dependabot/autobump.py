"""The dependabot bumper's scan → bump → gate → act loop (mirrors testing's autotest.py).

    scan → pick → apply bump → [manifest-only] → [green suite] → [supply-chain sign-off]
         → push branch (→ [forge CI green on the pushed commit] → advance main, --auto-merge)
      │ policy-ineligible or any gate miss → push advisory branch → Forge task → stop

Fail-closed is inherited from the testing loop: the loop can END at advisory (branch pushed,
task filed, nothing merged) but a gate miss can never fall THROUGH to a merge. One bump per
branch, one candidate per run — the v1 policy from the approved framing. The manifest-only
classifier, VCS actions, and decision log live in ``forge.shared.automerge``; the full-quorum
sign-off in ``forge.shared.signoff``, seated from pr_review's cross-family roster.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from forge.dependabot.branches import list_bump_branches, supersede_older_branches
from forge.dependabot.config import settings
from forge.dependabot.ecosystems import EcosystemError, resolve_ecosystem
from forge.dependabot.emit import emit_advisory, reconcile_tasks
from forge.dependabot.models import (
    BumpCandidate,
    BumpResult,
    EvidenceBundle,
)
from forge.dependabot.policy import auto_eligible
from forge.dependabot.prompts import SUPPLY_CHAIN_SIGNOFF, render_evidence
from forge.shared.automerge import (
    advance_main,
    classify_manifest_only,
    commit_sha,
    log_decision,
    push_branch,
    repark_working_copy,
    slugify,
    working_copy_base,
    working_diff,
)
from forge.shared.forge_ci import (
    CIVerdict,
    has_ci_workflows,
    origin_url,
    parse_soft_serve_remote,
    wait_for_status,
)
from forge.shared.signoff import SignoffResult, SignoffSeat, full_quorum_signoff
from forge.task_worker.tester import run_tests
from forge.task_worker.vcs import VCSError, detect_vcs, get_changed_files, revert_changes


def _signoff(diff_text: str, *, pr_ref: str, context: str) -> SignoffResult:
    """Seat the shared full-quorum gate from the routine-lane roster (all-local by default;
    DEPENDABOT_SIGNOFF_LANE=frontier restores the sonnet-anchored seats)."""
    from forge.pr_review_ensemble.providers import roster_for_lane

    seats = [
        SignoffSeat(provider=s.provider, executor=s.pool)  # whole Pool = per-seat failover
        for s in roster_for_lane(settings.signoff_lane)
        if s.active
    ]
    return full_quorum_signoff(
        diff_text,
        seats=seats,
        system=SUPPLY_CHAIN_SIGNOFF,
        ref=pr_ref,
        context=context,
        max_tokens=settings.signoff_max_tokens,
        timeout=settings.signoff_timeout,
    )


def _branch_for(candidate: BumpCandidate) -> str:
    return f"{settings.branch_prefix}/{slugify(candidate.name)}-{slugify(candidate.latest)}"


def _supersede(repo_path: Path, candidate: BumpCandidate, branch: str, log) -> list[str]:
    """After *branch* is pushed, drop the older ``deps/`` branches for the same package.
    Best-effort by contract: a cleanup failure never changes the run's outcome."""
    try:
        return supersede_older_branches(
            repo_path,
            prefix=settings.branch_prefix,
            package=candidate.name,
            target=candidate.latest,
            keep=branch,
            log=log,
        )
    except Exception as e:  # noqa: BLE001
        log(f"warning: superseding older {settings.branch_prefix}/ branches failed: {e}")
        return []


def ci_is_suite_of_record(repo_path: Path) -> bool:
    """True when the forge's CI run can stand in for the local suite: the gate is on, the repo
    has workflows, and origin is a forge whose commit status can be read.

    The forge runs the same suite on the pushed commit (plus jobs a local run cannot, such as
    service containers) and its verdict already gates the merge, so running it locally first
    is a second copy of the same check that needs its own sandbox. Any doubt returns False and
    the local suite runs as before."""
    if settings.ci_gate.strip().lower() == "off" or not has_ci_workflows(repo_path):
        return False
    try:
        return parse_soft_serve_remote(origin_url(repo_path)) is not None
    except Exception:  # noqa: BLE001
        return False


def ci_gate(
    repo_path: Path, change_id: str, log: Callable[[str], None], *, require: bool = False
) -> tuple[bool, str]:
    """The forge-CI gate, run after the bump branch is pushed and before main advances.

    Returns (may_merge, reason). ``reason`` is '' when the forge reported success, a note when
    the gate did not apply (and the local gates stand alone), or the failure text. *require*
    makes anything short of a success verdict a miss — set when the local suite was skipped in
    favour of this gate, so there is nothing else to fall back on."""
    mode = settings.ci_gate.strip().lower()
    if mode == "off" and not require:
        return True, "forge CI gate off"
    required = require or mode == "required"
    if not has_ci_workflows(repo_path):
        if required:
            return False, "forge CI gate: the repo has no .github/workflows to produce a verdict"
        return True, "no CI workflows in the repo — local gates only"
    try:
        sha = commit_sha(repo_path, change_id)
    except VCSError as e:
        return False, f"forge CI gate: {e}"
    log(f"waiting for forge CI on {sha[:12]} (up to {int(settings.ci_timeout)}s)")
    verdict: CIVerdict = wait_for_status(repo_path, sha, timeout=settings.ci_timeout)
    if verdict.ok:
        return True, ""
    if verdict.state == "unsupported" and not required:
        return True, f"{verdict.detail} — local gates only"
    return False, f"forge CI gate: {verdict.state} on {sha[:12]} — {verdict.detail}"


def _attempt_order(repo_path: Path, candidates: list[BumpCandidate]) -> list[BumpCandidate]:
    """Candidates never attempted first (scan order kept), then those that already have a bump
    branch for this exact target, least recently attempted first.

    One candidate per run with a fixed pick starves the queue: a bump that keeps ending in
    advisory (a release still inside its cooldown, a red suite) would be re-picked every run
    and nothing behind it would ever be tried. Attempted bumps are still retried — round-robin,
    once nothing new is waiting — so a release that has since cooled down gets merged."""
    try:
        attempted = {
            (b.package.lower(), b.target): b.committed
            for b in list_bump_branches(repo_path, settings.branch_prefix)
        }
    except Exception:  # noqa: BLE001 — ordering is an optimisation; scan order is the fallback
        return candidates

    def key(c: BumpCandidate) -> tuple[str, str]:
        return (c.name.lower(), c.latest)

    fresh = [c for c in candidates if key(c) not in attempted]
    retry = sorted((c for c in candidates if key(c) in attempted), key=lambda c: attempted[key(c)])
    return fresh + retry


def _pick(candidates: list[BumpCandidate]) -> tuple[BumpCandidate, bool]:
    """(candidate, pre_eligible): the first patch/minor candidate rides the auto track; when
    none qualifies even pre-evidence, the top candidate goes straight to advisory."""
    for c in candidates:
        if c.delta in ("patch", "minor"):
            return c, True
    return candidates[0], False


def auto_bump(
    repo_path: Path,
    *,
    project: str | None = None,
    auto_merge: bool = False,
    dry_run: bool = False,
    ecosystem: str | None = None,
    log: Callable[[str], None] = print,
) -> BumpResult:
    """Run the scan → bump → gate → act loop once (one candidate, one branch).

    Default action pushes a ``deps/<name>-<version>`` branch; ``auto_merge`` also advances
    main WHEN every gate approves. Policy-ineligible candidates and gate misses end in the
    advisory action: the bump is pushed as a branch, a Forge task is filed (when ``project``
    is set), and nothing merges. ``dry_run`` stops after candidate selection. ``ecosystem``
    forces a backend ("uv"/"go"); the default detects one from the repo's manifests.
    """
    vcs = detect_vcs(repo_path)
    if vcs not in ("jj", "git"):
        return BumpResult(status="error", reason=f"no jj/git repo at {repo_path}")

    try:
        eco = resolve_ecosystem(repo_path, override=ecosystem or settings.ecosystem or None)
    except EcosystemError as e:
        return BumpResult(status="error", reason=str(e))

    # Clean-WC guard BEFORE any tool runs (moved 2026-07-12): push_branch commits the WHOLE
    # working copy, so uncommitted work would ride the bump branch — and the guard must see
    # the repo before scan/audit tooling has any chance to touch it. Dry runs are read-only
    # and exempt.
    if not dry_run:
        dirty = [f for f in get_changed_files(repo_path) if f.strip()]
        if dirty:
            return BumpResult(
                status="error",
                reason=(
                    f"working copy not clean ({len(dirty)} changed file(s): "
                    f"{', '.join(dirty[:5])}) — the bumper owns the whole working copy; "
                    "commit or revert first"
                ),
            )

    candidates = eco.scan_outdated(repo_path)
    if not candidates:
        log("no outdated direct dependencies — nothing to bump")
        return BumpResult(status="no-candidates")
    findings = eco.run_audit(repo_path)
    log(
        f"{len(candidates)} outdated candidate(s) via {eco.name}; "
        f"{len(findings)} audit finding(s) repo-wide"
    )

    # Candidates the adapter says to leave for a later run (a release still inside its
    # cooldown) are skipped BEFORE anything is applied: no branch, no task, and the run moves
    # on to the next candidate instead of spending itself on a bump that cannot merge yet.
    ordered = _attempt_order(repo_path, candidates)
    defer_reason = getattr(eco, "defer_reason", None)
    if defer_reason is not None:
        kept: list[BumpCandidate] = []
        for c in ordered:
            why = defer_reason(repo_path, c)
            if why:
                log(f"deferred: {c.name} {c.current} -> {c.latest} — {why}")
            else:
                kept.append(c)
        if not kept:
            return BumpResult(
                status="no-candidates",
                reason=f"all {len(ordered)} outdated candidate(s) deferred to a later run",
            )
        ordered = kept

    candidate, pre_eligible = _pick(ordered)
    branch = _branch_for(candidate)

    if dry_run:
        track = "auto" if pre_eligible else "advisory (delta not patch/minor)"
        log(
            f"[dry-run] would bump {candidate.name} {candidate.current} -> "
            f"{candidate.latest} ({candidate.delta}) on {branch}; track: {track}"
        )
        return BumpResult(status="planned", candidate=candidate, branch=branch)

    # Where the working copy sits NOW — after any branch push that doesn't advance main, the
    # loop reparks here so the bump branch stays a side head, never the mainline's parent.
    base = working_copy_base(repo_path)

    # 1. Apply the bump (manifest+lockfile-only by construction of the adapter's command).
    changed = eco.apply_bump(repo_path, candidate)
    if not changed:
        log(f"{candidate.name}: constraints already pin it — nothing to bump")
        return BumpResult(
            status="no-candidates",
            reason=f"{candidate.name} is constraint-pinned; lock unchanged",
            candidate=candidate,
        )

    # 2. Evidence + policy — the deterministic dial runs before any LLM. repo_root wires the
    # reachability signal; without it `reachable` is None on every run and demotion never fires.
    evidence = eco.collect_evidence(
        candidate, findings, eco.lockfile_delta(repo_path), repo_root=repo_path
    )

    def _file_advisory(reason: str, pushed, *, passed: bool | None = None, so=None) -> BumpResult:
        """The branch is on origin and the working copy is reparked: supersede older branches,
        file the task, log, and report advisory."""
        superseded = _supersede(repo_path, candidate, branch, log)
        emitted = emit_advisory(
            candidate, evidence, reason, project=project, branch=branch, log=log
        )
        if emitted is not None:
            log(f"advisory task: {emitted.line()}")
        _log(
            repo_path,
            "advisory",
            reason,
            candidate,
            evidence,
            passed=passed,
            so=so,
            branch_updated=pushed.updated,
            superseded=superseded,
        )
        return BumpResult(
            status="advisory",
            reason=reason,
            candidate=candidate,
            branch=branch,
            evidence=evidence,
            tests_passed=passed,
        )

    def _advisory(reason: str, *, passed: bool | None = None, so=None) -> BumpResult:
        log(f"advisory: {reason}")
        try:
            # replace_existing: `branch` is in the bumper's own namespace, so a same-name
            # branch from an earlier run is updated in place instead of failing the push.
            pushed = push_branch(
                repo_path, branch, _commit_message(candidate, evidence), replace_existing=True
            )
            repark_working_copy(repo_path, base)
        except VCSError as e:
            # Same cleanup contract as the post-gate action: revert whatever is uncommitted,
            # then best-effort repark — push_branch may have already committed the bump, and
            # without the repark that commit becomes the mainline's parent (live finding).
            try:
                revert_changes(repo_path)
                repark_working_copy(repo_path, base)
            except VCSError as cleanup_err:
                log(f"warning: cleanup after failed advisory push also failed: {cleanup_err}")
            _log(repo_path, "error", f"{reason}; push failed: {e}", candidate, evidence, so=so)
            return BumpResult(
                status="error", reason=f"{reason}; push failed: {e}", candidate=candidate
            )
        return _file_advisory(reason, pushed, passed=passed, so=so)

    eligible, why_not = auto_eligible(evidence, require_attestation=settings.require_attestation)
    if not eligible:
        return _advisory(why_not)

    # 3. Gate — manifest-only diff.
    verdict = classify_manifest_only(repo_path)
    if not verdict.ok:
        return _advisory(f"manifest-only gate: {verdict.reason}")

    # 4. Gate — green suite (uv run pytest re-syncs the env to the bumped lock). When this run
    # will merge only on the forge's CI verdict for the pushed commit, that run IS the suite:
    # the local copy is skipped and the CI gate below becomes mandatory.
    suite_on_forge = auto_merge and ci_is_suite_of_record(repo_path)
    passed: bool | None = None
    if suite_on_forge:
        log("suite: delegated to forge CI on the pushed commit (local run skipped)")
    else:
        passed, output = run_tests(repo_path)
        if not passed:
            return _advisory(f"green-suite gate failed:\n{output[-800:]}", passed=False)

    # 5. Gate — full-quorum supply-chain sign-off over the diff + evidence.
    so = _signoff(working_diff(repo_path), pr_ref=branch, context=render_evidence(evidence))
    if not so.approved:
        detail = so.reason + (f"; blockers: {'; '.join(so.blockers[:3])}" if so.blockers else "")
        return _advisory(f"sign-off gate: {detail}", passed=passed, so=so)

    # 6. Action — push the branch; advance main only under the explicit flag. A merge leaves
    # the working copy on the bump commit (that IS main now); a plain branch reparks so the
    # bump stays a side head. A VCS failure here is still fail-closed: revert, best-effort
    # repark, log, error status — never a traceback and never a half-acted merge.
    try:
        push = push_branch(
            repo_path, branch, _commit_message(candidate, evidence), replace_existing=True
        )
        status, merged = "branched", False
        ci_note = ""
        if auto_merge:
            # 7. Gate — the forge's own CI verdict on the pushed commit. A miss ends in
            # advisory with the branch already on origin; it never falls through to a merge.
            may_merge, ci_note = ci_gate(repo_path, push.change_id, log, require=suite_on_forge)
            if not may_merge:
                log(f"advisory: {ci_note}")
                repark_working_copy(repo_path, base)
                return _file_advisory(ci_note, push, passed=passed, so=so)
            passed = True  # locally green, or green on the forge
            if ci_note:
                log(ci_note)
            advance_main(repo_path, push.change_id)
            status, merged = "merged", True
        else:
            repark_working_copy(repo_path, base)
    except VCSError as e:
        log(f"error: VCS action failed after all gates passed: {e}")
        try:
            revert_changes(repo_path)
            repark_working_copy(repo_path, base)
        except VCSError as cleanup_err:
            log(f"warning: cleanup after failed VCS action also failed: {cleanup_err}")
        _log(repo_path, "error", f"VCS action failed: {e}", candidate, evidence, so=so)
        return BumpResult(
            status="error",
            reason=f"VCS action failed after all gates passed: {e}",
            candidate=candidate,
            evidence=evidence,
            tests_passed=passed,
        )

    superseded = _supersede(repo_path, candidate, branch, log)
    reconcile_tasks(candidate, project=project, mode="merged" if merged else "branched", log=log)
    _log(
        repo_path,
        status,
        ci_note,
        candidate,
        evidence,
        passed=passed,
        so=so,
        change_id=push.change_id,
        branch_updated=push.updated,
        superseded=superseded,
    )
    log(f"{status}: {branch} @ {push.change_id}" + (" (merged to main)" if merged else ""))
    return BumpResult(
        status=status,  # type: ignore[arg-type]
        candidate=candidate,
        branch=branch,
        change_id=push.change_id,
        merged_to_main=merged,
        evidence=evidence,
        tests_passed=passed,
    )


def _commit_message(candidate: BumpCandidate, evidence: EvidenceBundle) -> str:
    fixed = ", ".join(f.vuln_id for f in evidence.findings_current)
    fix_line = f"Fixes {fixed}.\n" if fixed else ""
    return (
        f"deps: bump {candidate.name} {candidate.current} -> {candidate.latest}\n\n"
        f"Auto-generated by `meta deps` ({candidate.delta} bump; evidence "
        f"{'complete' if evidence.complete else 'INCOMPLETE'}).\n{fix_line}\n"
        "Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
    )


def _log(
    repo_path: Path,
    status: str,
    reason: str,
    candidate: BumpCandidate,
    evidence: EvidenceBundle | None,
    *,
    passed: bool | None = None,
    so: SignoffResult | None = None,
    change_id: str | None = None,
    branch_updated: bool | None = None,
    superseded: list[str] | None = None,
) -> None:
    try:
        log_decision(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "agent": "dependabot-bumper",
                "repo": str(repo_path),
                "status": status,
                "reason": reason,
                "candidate": candidate.model_dump(),
                "evidence_complete": None if evidence is None else evidence.complete,
                "change_id": change_id,
                # True = an existing deps/ branch was re-pushed in place (a re-run), False =
                # created; None when no push happened. Re-pushes are visible, not errors.
                "branch_updated": branch_updated,
                "superseded_branches": superseded or [],
                "tests_passed": passed,
                "signoff": None
                if so is None
                else {
                    "approved": so.approved,
                    "approvals": so.approvals,
                    "attempted": so.attempted,
                    "providers": so.providers,
                    "seats": [
                        {"provider": s.provider, "approve": s.approve, "reason": s.reason}
                        for s in so.seats
                    ],
                },
            },
            settings.auto_log_path,
        )
    except OSError:
        pass  # a logging failure must never block or crash the loop


def render_bump(result: BumpResult) -> str:
    """One-screen human summary of a bumper run. A merged security fix appends the human-gated
    release proposal (rendered commands only — the bumper never cuts releases)."""
    from forge.dependabot.release import render_release_proposal, should_propose_release

    lines = [f"# meta deps — {result.status}"]
    if result.reason:
        lines.append(f"\n{result.reason}")
    if result.candidate is not None:
        c = result.candidate
        lines.append(f"\n- Bump: {c.name} {c.current} -> {c.latest} ({c.delta})")
    if result.evidence is not None:
        lines.append(f"- Evidence complete: {'yes' if result.evidence.complete else 'NO'}")
        fixed = ", ".join(f.vuln_id for f in result.evidence.findings_current)
        if fixed:
            lines.append(f"- Fixes: {fixed}")
    if result.tests_passed is not None:
        lines.append(f"- Suite: {'green' if result.tests_passed else 'red'}")
    if result.branch:
        merged = " → merged to main" if result.merged_to_main else ""
        lines.append(f"- Branch: {result.branch}{merged}")
    if (
        result.merged_to_main
        and result.evidence is not None
        and result.change_id
        and should_propose_release(result.evidence)
    ):
        lines += [
            "",
            render_release_proposal(
                result.evidence,
                merged_change_id=result.change_id,
                on=datetime.now(UTC).date(),
            ),
        ]
    return "\n".join(lines)
