"""Loop tests — every collaborator mocked; assert gate ordering and fail-closed endings."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from forge.dependabot import autobump as ab
from forge.dependabot.models import AuditFinding, BumpCandidate, EvidenceBundle
from forge.shared.automerge import ManifestOnlyVerdict, PushResult
from forge.shared.signoff import SignoffResult

_REAL_CI_GATE = ab.ci_gate  # captured before the `loop` fixture patches it
_REAL_SUITE_OF_RECORD = ab.ci_is_suite_of_record


def _candidate(delta: str = "minor") -> BumpCandidate:
    return BumpCandidate(name="idna", current="3.11", latest="3.15", delta=delta)


def _evidence(candidate: BumpCandidate, **over) -> EvidenceBundle:
    base = dict(
        candidate=candidate,
        target_yanked=False,
        package_age_days=30,
        changelog_url="https://example.com/CHANGES",
        lockfile_changes=["idna 3.11->3.15"],
        complete=True,
        target_attested=True,
    )
    base.update(over)
    return EvidenceBundle(**base)


def _push(branch: str = "deps/idna-3-15") -> PushResult:
    return PushResult(vcs="jj", branch=branch, change_id="abc123", pushed=True)


def _approved(n: int = 2) -> SignoffResult:
    return SignoffResult(approved=True, attempted=n, approvals=n, providers=["a", "l"])


def _blocked() -> SignoffResult:
    return SignoffResult(
        approved=False,
        attempted=2,
        approvals=1,
        providers=["a", "l"],
        reason="quorum 2/2, approvals 1/2",
        blockers=["suspicious lockfile churn"],
    )


class _StubEcosystem:
    """Adapter stand-in routing each call to a per-method mock, so tests keep their
    ``loop["scan_outdated"]``-style handles across the ecosystem port."""

    name = "uv"

    def __init__(self, mocks: dict[str, MagicMock]) -> None:
        self._mocks = mocks

    def scan_outdated(self, repo):
        return self._mocks["scan_outdated"](repo)

    def apply_bump(self, repo, candidate):
        return self._mocks["apply_bump"](repo, candidate)

    def lockfile_delta(self, repo):
        return self._mocks["lockfile_delta"](repo)

    def run_audit(self, repo):
        return self._mocks["run_audit"](repo)

    def collect_evidence(self, candidate, findings, lock_delta, **kw):
        return self._mocks["collect_evidence"](candidate, findings, lock_delta, **kw)


@pytest.fixture
def loop(monkeypatch, tmp_path):
    """Patch every collaborator to a happy-path default; tests override per-case."""
    eco_mocks = {
        "scan_outdated": MagicMock(return_value=[_candidate()]),
        "run_audit": MagicMock(return_value=[]),
        "apply_bump": MagicMock(return_value=["uv.lock"]),
        "lockfile_delta": MagicMock(return_value=["idna 3.11->3.15"]),
        "collect_evidence": MagicMock(side_effect=lambda c, f, d, **kw: _evidence(c)),
    }
    mocks = {
        "detect_vcs": patch.object(ab, "detect_vcs", return_value="jj"),
        "resolve_ecosystem": patch.object(
            ab, "resolve_ecosystem", return_value=_StubEcosystem(eco_mocks)
        ),
        "classify_manifest_only": patch.object(
            ab,
            "classify_manifest_only",
            return_value=ManifestOnlyVerdict(ok=True, changed=["uv.lock"]),
        ),
        "run_tests": patch.object(ab, "run_tests", return_value=(True, "ok")),
        "working_diff": patch.object(ab, "working_diff", return_value="DIFF"),
        "_signoff": patch.object(ab, "_signoff", return_value=_approved()),
        "push_branch": patch.object(ab, "push_branch", return_value=_push()),
        "advance_main": patch.object(ab, "advance_main", return_value=_push()),
        "emit_advisory": patch.object(ab, "emit_advisory", return_value=None),
        "supersede_older_branches": patch.object(ab, "supersede_older_branches", return_value=[]),
        "reconcile_tasks": patch.object(ab, "reconcile_tasks", return_value=False),
        "ci_gate": patch.object(ab, "ci_gate", return_value=(True, "")),
        "list_bump_branches": patch.object(ab, "list_bump_branches", return_value=[]),
        "ci_is_suite_of_record": patch.object(ab, "ci_is_suite_of_record", return_value=False),
        "revert_changes": patch.object(ab, "revert_changes"),
        "get_changed_files": patch.object(ab, "get_changed_files", return_value=[]),
        "working_copy_base": patch.object(ab, "working_copy_base", return_value="base123"),
        "repark_working_copy": patch.object(ab, "repark_working_copy"),
    }
    monkeypatch.setattr(ab.settings, "auto_log_path", tmp_path / "auto.jsonl")
    started = {name: p.start() for name, p in mocks.items()}
    started.update(eco_mocks)
    yield started
    for p in mocks.values():
        p.stop()


def test_clean_bump_with_auto_merge_advances_main(loop, tmp_path):
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    assert result.status == "merged"
    assert result.merged_to_main
    loop["advance_main"].assert_called_once()
    assert (tmp_path / "auto.jsonl").exists()  # decision logged


def test_default_pushes_branch_only(loop, tmp_path):
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "branched"
    assert not result.merged_to_main
    loop["push_branch"].assert_called_once()
    loop["advance_main"].assert_not_called()
    # The bump branch stays a side head — the working copy returns to where it started.
    loop["repark_working_copy"].assert_called_once_with(tmp_path, "base123")


def test_merged_run_does_not_repark(loop, tmp_path):
    # After advance_main the bump commit IS main; continuing from it is correct.
    ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    loop["repark_working_copy"].assert_not_called()


def test_advisory_reparks_too(loop, tmp_path):
    loop["collect_evidence"].side_effect = lambda c, f, d, **kw: _evidence(c, complete=False)
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "advisory"
    loop["repark_working_copy"].assert_called_once_with(tmp_path, "base123")


def test_policy_ineligible_goes_advisory_without_expensive_gates(loop, tmp_path):
    loop["scan_outdated"].return_value = [_candidate(delta="major")]
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "advisory"
    assert "major" in result.reason
    loop["run_tests"].assert_not_called()
    loop["_signoff"].assert_not_called()
    loop["advance_main"].assert_not_called()
    loop["push_branch"].assert_called_once()  # the bump still ships as a reviewable branch
    loop["emit_advisory"].assert_called_once()


def test_incomplete_evidence_goes_advisory(loop, tmp_path):
    loop["collect_evidence"].side_effect = lambda c, f, d, **kw: _evidence(c, complete=False)
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "advisory"
    assert "incomplete" in result.reason
    loop["advance_main"].assert_not_called()


def test_manifest_gate_miss_goes_advisory(loop, tmp_path):
    loop["classify_manifest_only"].return_value = ManifestOnlyVerdict(
        ok=False, changed=["uv.lock", "app.py"], non_manifest=["app.py"], reason="app.py changed"
    )
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    assert result.status == "advisory"
    assert "manifest-only gate" in result.reason
    loop["advance_main"].assert_not_called()


def test_red_suite_goes_advisory(loop, tmp_path):
    loop["run_tests"].return_value = (False, "1 failed")
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    assert result.status == "advisory"
    assert result.tests_passed is False
    loop["_signoff"].assert_not_called()  # no LLM spend on a red suite
    loop["advance_main"].assert_not_called()


def test_signoff_block_goes_advisory_with_detail(loop, tmp_path):
    loop["_signoff"].return_value = _blocked()
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    assert result.status == "advisory"
    assert "quorum 2/2, approvals 1/2" in result.reason
    assert "suspicious lockfile churn" in result.reason
    loop["advance_main"].assert_not_called()


def test_fixed_cve_bump_rides_auto_track(loop, tmp_path):
    fixed = AuditFinding(package="idna", vuln_id="PYSEC-2026-215", fix_versions=["3.15"])
    loop["collect_evidence"].side_effect = lambda c, f, d, **kw: _evidence(
        c, findings_current=[fixed]
    )
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "branched"
    assert result.evidence is not None
    assert result.evidence.findings_current[0].vuln_id == "PYSEC-2026-215"


def test_no_candidates(loop, tmp_path):
    loop["scan_outdated"].return_value = []
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "no-candidates"
    loop["run_audit"].assert_not_called()


def test_constraint_pinned_bump_is_a_skip(loop, tmp_path):
    loop["apply_bump"].return_value = []
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "no-candidates"
    assert "constraint-pinned" in result.reason
    loop["push_branch"].assert_not_called()


def test_dry_run_stops_after_selection(loop, tmp_path):
    result = ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None)
    assert result.status == "planned"
    assert result.branch == "deps/idna-3-15"
    loop["apply_bump"].assert_not_called()
    loop["_signoff"].assert_not_called()


def test_dirty_working_copy_refuses_to_run(loop, tmp_path):
    """push_branch commits the WHOLE working copy — running over uncommitted work would scoop
    it into the bump branch (the incident that added this guard)."""
    loop["get_changed_files"].return_value = ["forge/dependabot/main.py"]
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "error"
    assert "not clean" in result.reason
    assert "forge/dependabot/main.py" in result.reason
    loop["apply_bump"].assert_not_called()
    loop["push_branch"].assert_not_called()


def test_dirty_working_copy_still_allows_dry_run(loop, tmp_path):
    loop["get_changed_files"].return_value = ["some/file.py"]
    result = ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None)
    assert result.status == "planned"  # read-only path is exempt


def test_no_vcs_is_an_error(loop, tmp_path):
    loop["detect_vcs"].return_value = ""
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "error"
    loop["scan_outdated"].assert_not_called()


def test_advisory_push_failure_also_reparks(loop, tmp_path):
    """The advisory path's push can fail after its commit landed (live finding: sandboxed ssh)
    — the cleanup must repark so the bump commit doesn't become the mainline's parent."""
    from forge.task_worker.vcs import VCSError

    loop["collect_evidence"].side_effect = lambda c, f, d, **kw: _evidence(c, complete=False)
    loop["push_branch"].side_effect = VCSError("ssh exploded")
    result = ab.auto_bump(tmp_path, log=lambda m: None)
    assert result.status == "error"
    loop["revert_changes"].assert_called_once()
    loop["repark_working_copy"].assert_called_once_with(tmp_path, "base123")


def test_vcs_failure_after_gates_is_fail_closed_error(loop, tmp_path):
    """The post-gate VCS action can still fail (live finding: stale sideways bookmark).
    That must be a logged error result with cleanup — never a traceback, never a half-merge."""
    from forge.task_worker.vcs import VCSError

    loop["push_branch"].side_effect = VCSError("refusing to move bookmark sideways")
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    assert result.status == "error"
    assert "after all gates passed" in result.reason
    assert result.tests_passed is True  # the gates DID pass; only the action failed
    loop["advance_main"].assert_not_called()
    loop["revert_changes"].assert_called_once()
    loop["repark_working_copy"].assert_called_once_with(tmp_path, "base123")
    assert (tmp_path / "auto.jsonl").exists()  # the failure is in the decision log


def test_render_bump_shows_the_story(loop, tmp_path):
    result = ab.auto_bump(tmp_path, auto_merge=True, log=lambda m: None)
    out = ab.render_bump(result)
    assert "meta deps — merged" in out
    assert "idna 3.11 -> 3.15 (minor)" in out
    assert "merged to main" in out


def test_require_attestation_setting_reaches_auto_eligible(loop, tmp_path):
    """Assert that settings.require_attestation is actually wired into the auto_eligible call.
    When set to False and target is unattested, the bump should still proceed (pass-through)."""
    original = ab.settings.require_attestation
    try:
        ab.settings.require_attestation = False
        # Flip target_attested to False — with require_attestation=False this should pass.
        loop["collect_evidence"].side_effect = lambda c, f, d, **kw: _evidence(
            c, target_attested=False
        )
        result = ab.auto_bump(tmp_path, log=lambda m: None)
        assert result.status == "branched"
        assert result.evidence is not None
        assert result.evidence.target_attested is False
    finally:
        ab.settings.require_attestation = original


def test_reachability_repo_root_reaches_collect_evidence(loop, tmp_path):
    """Regression (epic-gate finding, deps-v2): the loop must pass repo_root through to
    collect_evidence — without it `reachable` is None on every real run and the demote-only
    reachability signal never fires."""
    ab.auto_bump(tmp_path, log=lambda m: None)
    assert loop["collect_evidence"].call_args.kwargs.get("repo_root") == tmp_path


def test_signoff_seats_come_from_the_routine_lane(monkeypatch):
    """Lane split (2026-08-18): the bump sign-off quorum seats the all-local roster by default
    (signoff_lane="local"), not the sonnet-anchored frontier roster."""
    from forge.dependabot.config import settings as dep_settings

    captured: dict[str, list[str]] = {}

    def fake_quorum(diff_text, *, seats, **kwargs):
        captured["providers"] = [s.provider for s in seats]
        return _approved()

    monkeypatch.setattr(ab, "full_quorum_signoff", fake_quorum)
    assert dep_settings.signoff_lane == "local"
    ab._signoff("diff", pr_ref="x", context="c")
    assert captured["providers"] == ["ling3", "gemma", "flashnext"]

    monkeypatch.setattr(dep_settings, "signoff_lane", "frontier")
    ab._signoff("diff", pr_ref="x", context="c")
    assert captured["providers"][0] == "sonnet-5"


# --- branch + task lifecycle wiring -----------------------------------------


def _logged(tmp_path) -> dict:
    import json

    return json.loads((tmp_path / "auto.jsonl").read_text().splitlines()[-1])


def test_bump_branch_is_pushed_in_place_and_older_ones_superseded(loop, tmp_path):
    loop["supersede_older_branches"].return_value = ["deps/idna-3-12"]
    loop["push_branch"].return_value = PushResult(
        vcs="jj", branch="deps/idna-3-15", change_id="abc123", pushed=True, updated=True
    )
    result = ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    assert result.status == "branched"
    assert loop["push_branch"].call_args.kwargs["replace_existing"] is True
    kwargs = loop["supersede_older_branches"].call_args.kwargs
    assert kwargs["package"] == "idna" and kwargs["target"] == "3.15"
    assert kwargs["keep"] == "deps/idna-3-15" and kwargs["prefix"] == "deps"
    record = _logged(tmp_path)
    assert record["branch_updated"] is True
    assert record["superseded_branches"] == ["deps/idna-3-12"]


def test_merged_run_reconciles_tasks_as_merged(loop, tmp_path):
    ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    assert loop["reconcile_tasks"].call_args.kwargs == {
        "project": "Meta",
        "mode": "merged",
        "log": loop["reconcile_tasks"].call_args.kwargs["log"],
    }


def test_branched_run_reconciles_tasks_as_branched(loop, tmp_path):
    ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    assert loop["reconcile_tasks"].call_args.kwargs["mode"] == "branched"


def test_advisory_run_pushes_in_place_supersedes_and_logs(loop, tmp_path):
    loop["run_tests"].return_value = (False, "boom")
    result = ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    assert result.status == "advisory"
    assert loop["push_branch"].call_args.kwargs["replace_existing"] is True
    loop["supersede_older_branches"].assert_called_once()
    # The advisory path reconciles inside emit_advisory (it needs the new task's ref).
    loop["reconcile_tasks"].assert_not_called()
    assert _logged(tmp_path)["branch_updated"] is False


def test_supersede_failure_never_changes_the_outcome(loop, tmp_path):
    loop["supersede_older_branches"].side_effect = RuntimeError("remote hung up")
    logged: list[str] = []
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=logged.append)
    assert result.status == "merged"
    assert any("remote hung up" in line for line in logged)


# --- forge CI gate -----------------------------------------------------------


def test_auto_merge_waits_for_forge_ci_before_advancing_main(loop, tmp_path):
    order: list[str] = []
    loop["push_branch"].side_effect = lambda *a, **k: (order.append("push"), _push())[1]
    loop["ci_gate"].side_effect = lambda *a, **k: (order.append("ci"), (True, ""))[1]
    loop["advance_main"].side_effect = lambda *a, **k: (order.append("merge"), _push())[1]
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    assert result.status == "merged"
    assert order == ["push", "ci", "merge"]


def test_red_forge_ci_ends_in_advisory_and_never_merges(loop, tmp_path):
    loop["ci_gate"].return_value = (False, "forge CI gate: failure on abc123 — test_postgres")
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    assert result.status == "advisory"
    assert "forge CI gate: failure" in result.reason
    loop["advance_main"].assert_not_called()
    loop["push_branch"].assert_called_once()  # the branch is already on origin — no re-push
    loop["repark_working_copy"].assert_called_once_with(tmp_path, "base123")
    loop["emit_advisory"].assert_called_once()
    assert _logged(tmp_path)["status"] == "advisory"


def test_branch_only_run_does_not_wait_for_ci(loop, tmp_path):
    ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    loop["ci_gate"].assert_not_called()


def test_skipped_ci_gate_is_recorded_on_the_merge(loop, tmp_path):
    loop["ci_gate"].return_value = (True, "no CI workflows in the repo — local gates only")
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    assert result.status == "merged"
    assert "local gates only" in _logged(tmp_path)["reason"]


class TestCiGate:
    """ci_gate itself — the fixture's patch is stopped so the real function runs."""

    @pytest.fixture
    def gate(self, loop, monkeypatch, tmp_path):
        monkeypatch.setattr(ab.settings, "ci_gate", "auto")
        monkeypatch.setattr(ab, "commit_sha", lambda repo, rev: "f" * 40)
        (tmp_path / ".github" / "workflows").mkdir(parents=True)
        (tmp_path / ".github" / "workflows" / "ci.yml").write_text("on: push\n")
        return _REAL_CI_GATE

    def _verdict(self, monkeypatch, state: str, detail: str = "d"):
        from forge.shared.forge_ci import CIVerdict

        monkeypatch.setattr(ab, "wait_for_status", lambda *a, **k: CIVerdict(state, detail))

    def test_success_merges(self, gate, monkeypatch, tmp_path):
        self._verdict(monkeypatch, "success")
        assert gate(tmp_path, "abc", lambda m: None) == (True, "")

    @pytest.mark.parametrize("state", ["failure", "pending", "none", "error"])
    def test_anything_but_success_blocks(self, gate, monkeypatch, tmp_path, state):
        self._verdict(monkeypatch, state)
        ok, reason = gate(tmp_path, "abc", lambda m: None)
        assert ok is False and state in reason

    def test_unsupported_remote_falls_back_to_local_gates_in_auto(
        self, gate, monkeypatch, tmp_path
    ):
        self._verdict(monkeypatch, "unsupported", "remote 'origin' is not a Soft Serve remote")
        ok, reason = gate(tmp_path, "abc", lambda m: None)
        assert ok is True and "local gates only" in reason

    def test_unsupported_remote_blocks_when_required(self, gate, monkeypatch, tmp_path):
        monkeypatch.setattr(ab.settings, "ci_gate", "required")
        self._verdict(monkeypatch, "unsupported")
        assert gate(tmp_path, "abc", lambda m: None)[0] is False

    def test_repo_without_workflows_skips_in_auto_and_blocks_when_required(
        self, gate, monkeypatch, tmp_path
    ):
        (tmp_path / ".github" / "workflows" / "ci.yml").unlink()
        self._verdict(monkeypatch, "failure")  # must not even be consulted
        assert gate(tmp_path, "abc", lambda m: None)[0] is True
        monkeypatch.setattr(ab.settings, "ci_gate", "required")
        assert gate(tmp_path, "abc", lambda m: None)[0] is False

    def test_off_never_waits(self, gate, monkeypatch, tmp_path):
        monkeypatch.setattr(ab.settings, "ci_gate", "off")
        self._verdict(monkeypatch, "failure")
        assert gate(tmp_path, "abc", lambda m: None)[0] is True


# --- attempt order -----------------------------------------------------------


def _c(name: str, latest: str = "1.1", delta: str = "patch") -> BumpCandidate:
    return BumpCandidate(name=name, current="1.0", latest=latest, delta=delta)


def _attempted(name: str, target: str, committed: int):
    from forge.dependabot.branches import BumpBranch

    return BumpBranch(
        name=f"deps/{name}", package=name, target=target, commit_id="c", committed=committed
    )


def test_unattempted_candidates_go_before_ones_with_a_branch(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("cooling"), _c("fresh", delta="minor"), _c("other")]
    loop["list_bump_branches"].return_value = [_attempted("cooling", "1.1", 100)]
    result = ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None)
    assert result.candidate.name == "fresh"


def test_a_branch_for_an_older_target_does_not_count_as_attempted(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("pkg", latest="1.2"), _c("fresh")]
    loop["list_bump_branches"].return_value = [_attempted("pkg", "1.1", 100)]
    assert ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None).candidate.name == "pkg"


def test_attempted_candidates_are_retried_least_recent_first(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("a"), _c("b"), _c("c")]
    loop["list_bump_branches"].return_value = [
        _attempted("a", "1.1", 300),
        _attempted("b", "1.1", 100),
        _attempted("c", "1.1", 200),
    ]
    assert ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None).candidate.name == "b"


def test_branch_listing_failure_falls_back_to_scan_order(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("a"), _c("b")]
    loop["list_bump_branches"].side_effect = RuntimeError("jj exploded")
    assert ab.auto_bump(tmp_path, dry_run=True, log=lambda m: None).candidate.name == "a"


# --- deferral ----------------------------------------------------------------


class _DeferringEcosystem(_StubEcosystem):
    def __init__(self, mocks, deferred: set[str]) -> None:
        super().__init__(mocks)
        self.deferred = deferred

    def defer_reason(self, repo, candidate):
        return "inside the cooldown" if candidate.name in self.deferred else None


def _deferring(loop, deferred: set[str]):
    mocks = {k: loop[k] for k in ("scan_outdated", "run_audit", "apply_bump", "lockfile_delta")}
    mocks["collect_evidence"] = loop["collect_evidence"]
    loop["resolve_ecosystem"].return_value = _DeferringEcosystem(mocks, deferred)


def test_deferred_candidates_are_skipped_without_branch_or_task(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("young"), _c("ready")]
    _deferring(loop, {"young"})
    logged: list[str] = []
    result = ab.auto_bump(tmp_path, project="Meta", log=logged.append)
    assert result.candidate.name == "ready" and result.status == "branched"
    loop["push_branch"].assert_called_once()
    assert any(line.startswith("deferred: young") for line in logged)


def test_all_deferred_is_a_quiet_no_candidates_run(loop, tmp_path):
    loop["scan_outdated"].return_value = [_c("young"), _c("younger")]
    _deferring(loop, {"young", "younger"})
    result = ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    assert result.status == "no-candidates" and "deferred" in result.reason
    loop["apply_bump"].assert_not_called()
    loop["push_branch"].assert_not_called()
    loop["emit_advisory"].assert_not_called()


# --- forge CI as the suite of record ----------------------------------------


def test_auto_merge_with_readable_ci_skips_the_local_suite(loop, tmp_path):
    loop["ci_is_suite_of_record"].return_value = True
    logged: list[str] = []
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=logged.append)
    assert result.status == "merged" and result.tests_passed is True
    loop["run_tests"].assert_not_called()
    loop["_signoff"].assert_called_once()  # the sign-off still runs before the push
    assert loop["ci_gate"].call_args.kwargs == {"require": True}
    assert any("delegated to forge CI" in line for line in logged)


def test_delegated_suite_with_red_ci_never_merges(loop, tmp_path):
    loop["ci_is_suite_of_record"].return_value = True
    loop["ci_gate"].return_value = (False, "forge CI gate: failure on abc — test")
    result = ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    assert result.status == "advisory" and result.tests_passed is None
    loop["advance_main"].assert_not_called()
    loop["run_tests"].assert_not_called()


def test_branch_only_run_keeps_the_local_suite(loop, tmp_path):
    loop["ci_is_suite_of_record"].return_value = True  # readable CI, but nothing waits for it
    ab.auto_bump(tmp_path, project="Meta", log=lambda m: None)
    loop["run_tests"].assert_called_once()
    loop["ci_gate"].assert_not_called()


def test_without_readable_ci_the_local_suite_runs_and_the_gate_is_not_mandatory(loop, tmp_path):
    ab.auto_bump(tmp_path, project="Meta", auto_merge=True, log=lambda m: None)
    loop["run_tests"].assert_called_once()
    assert loop["ci_gate"].call_args.kwargs == {"require": False}


class TestSuiteOfRecord:
    def _repo(self, tmp_path, monkeypatch, url: str, *, workflows: bool = True):
        if workflows:
            (tmp_path / ".github" / "workflows").mkdir(parents=True)
            (tmp_path / ".github" / "workflows" / "ci.yml").write_text("on: push\n")
        monkeypatch.setattr(ab, "origin_url", lambda repo: url)
        monkeypatch.setattr(ab.settings, "ci_gate", "auto")
        return tmp_path

    def test_soft_serve_origin_with_workflows(self, tmp_path, monkeypatch):
        repo = self._repo(tmp_path, monkeypatch, "ssh://code.example:23232/ssws/soft")
        assert _REAL_SUITE_OF_RECORD(repo) is True

    def test_github_origin_keeps_the_local_suite(self, tmp_path, monkeypatch):
        repo = self._repo(tmp_path, monkeypatch, "https://github.com/erewhon/forge.git")
        assert _REAL_SUITE_OF_RECORD(repo) is False

    def test_no_workflows_keeps_the_local_suite(self, tmp_path, monkeypatch):
        repo = self._repo(tmp_path, monkeypatch, "ssh://code.example/x/y", workflows=False)
        assert _REAL_SUITE_OF_RECORD(repo) is False

    def test_gate_off_keeps_the_local_suite(self, tmp_path, monkeypatch):
        repo = self._repo(tmp_path, monkeypatch, "ssh://code.example/x/y")
        monkeypatch.setattr(ab.settings, "ci_gate", "off")
        assert _REAL_SUITE_OF_RECORD(repo) is False

    def test_origin_lookup_failure_keeps_the_local_suite(self, tmp_path, monkeypatch):
        repo = self._repo(tmp_path, monkeypatch, "")

        def boom(_repo):
            raise OSError("no git")

        monkeypatch.setattr(ab, "origin_url", boom)
        assert _REAL_SUITE_OF_RECORD(repo) is False


def test_required_gate_treats_an_unreadable_forge_as_a_miss(monkeypatch, tmp_path):
    from forge.shared.forge_ci import CIVerdict

    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("on: push\n")
    monkeypatch.setattr(ab.settings, "ci_gate", "auto")
    monkeypatch.setattr(ab, "commit_sha", lambda repo, rev: "f" * 40)
    monkeypatch.setattr(ab, "wait_for_status", lambda *a, **k: CIVerdict("unsupported", "x"))
    assert _REAL_CI_GATE(tmp_path, "abc", lambda m: None)[0] is True
    assert _REAL_CI_GATE(tmp_path, "abc", lambda m: None, require=True)[0] is False
