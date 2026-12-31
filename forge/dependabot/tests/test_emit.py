"""Advisory Forge emission — spec shape and the project=None no-op."""

from __future__ import annotations

from unittest.mock import patch

from forge.dependabot.emit import (
    _title,
    emit_advisory,
    external_ref,
    parse_ref,
    reconcile_tasks,
)
from forge.dependabot.models import BumpCandidate, EvidenceBundle


def _candidate() -> BumpCandidate:
    return BumpCandidate(name="idna", current="3.11", latest="3.15", delta="minor")


def test_external_ref_is_stable_per_package_and_target():
    assert external_ref(_candidate()) == "deps:idna:3.15"


def test_external_ref_is_scoped_to_the_project():
    # Emission dedups on external_ref store-wide: without the scope, one repo's filed bump
    # swallowed the same bump in every other repo.
    assert external_ref(_candidate(), "Meta") == "deps:meta:idna:3.15"
    assert external_ref(_candidate(), "soft-serve-with-sprinkles") != external_ref(
        _candidate(), "Meta"
    )


def test_parse_ref_reads_scoped_and_legacy_forms():
    assert parse_ref("deps:meta:idna:3.15") == ("meta", "idna", "3.15")
    assert parse_ref("deps:idna:3.15") == (None, "idna", "3.15")
    assert parse_ref("deps:@radix-ui/react-checkbox:1.3.11") == (
        None,
        "@radix-ui/react-checkbox",
        "1.3.11",
    )
    assert parse_ref("deps:charm.land/bubbles/v2:v2.1.1") == (
        None,
        "charm.land/bubbles/v2",
        "v2.1.1",
    )
    assert parse_ref("audit:something") is None
    assert parse_ref("deps:lonely") is None


def test_title_is_comma_free():
    assert "," not in _title(_candidate())


def test_project_none_is_a_noop():
    with patch("forge.dependabot.emit.get_task_store") as mock_store:
        assert emit_advisory(_candidate(), None, "reason", project=None, branch=None) is None
        mock_store.return_value.emit.assert_not_called()


def test_spec_carries_reason_branch_and_evidence():
    evidence = EvidenceBundle(
        candidate=_candidate(), lockfile_changes=["idna 3.11->3.15"], complete=True
    )
    with patch("forge.dependabot.emit.get_task_store") as mock_store:
        emit_advisory(
            _candidate(),
            evidence,
            "version delta is major",
            project="Meta",
            branch="deps/idna-3-15",
            log=lambda m: None,
        )
    (specs,), kwargs = mock_store.return_value.emit.call_args
    assert kwargs["project"] == "Meta"
    assert kwargs["status"] == "Ready"
    spec = specs[0]
    assert spec.external_ref == "deps:meta:idna:3.15"
    assert "version delta is major" in spec.content
    assert "deps/idna-3-15" in spec.content
    assert "evidence complete: yes" in spec.content


# --- reconcile_tasks ---------------------------------------------------------


class _Store:
    """Just enough task store: canned rows per project, recorded closes."""

    def __init__(self, rows: dict[str, list[dict[str, str]]]) -> None:
        self.rows = rows
        self.closed: list[tuple[str, str, str]] = []

    def rows_by_ref_prefix(self, project: str, ref_prefix: str) -> list[dict[str, str]]:
        return [r for r in self.rows.get(project, []) if r["external_ref"].startswith(ref_prefix)]

    def update_status(self, task: str, status: str, notes: str = "", **_kw) -> None:
        self.closed.append((task, status, notes))


def _row(task: str, ref: str, status: str = "Ready") -> dict[str, str]:
    return {"task": task, "status": status, "external_ref": ref}


def _reconcile(store: _Store, candidate: BumpCandidate, project: str, mode: str) -> bool:
    with patch("forge.dependabot.emit.get_task_store", return_value=store):
        return reconcile_tasks(candidate, project=project, mode=mode, log=lambda m: None)


def _anthropic(current: str, latest: str) -> BumpCandidate:
    return BumpCandidate(name="anthropic", current=current, latest=latest, delta="minor")


def test_newer_advisory_supersedes_older_ready_targets_in_pep440_order():
    store = _Store(
        {
            "Meta": [
                _row("old a", "deps:anthropic:0.117.0"),
                _row("old b", "deps:meta:anthropic:0.117.1"),
                _row("old c", "deps:anthropic:0.79.0"),  # string compare would call this newer
                _row("other pkg", "deps:typer:0.27.1"),
            ]
        }
    )
    assert _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "advisory") is False
    assert [c[0] for c in store.closed] == ["old a", "old b", "old c"]
    assert all(status == "Done" for _, status, _ in store.closed)
    assert "Superseded by deps:meta:anthropic:0.120.0" in store.closed[0][2]
    # 0.79.0 is behind the lockfile itself, so it is reported as already satisfied.
    assert "lockfile already at 0.116.0 >= 0.79.0" in store.closed[2][2]


def test_only_ready_rows_are_closed():
    store = _Store(
        {
            "Meta": [
                _row("in flight", "deps:anthropic:0.117.0", "In Progress"),
                _row("finished", "deps:anthropic:0.117.1", "Done"),
                _row("declined", "deps:anthropic:0.118.0", "Will Not Do"),
            ]
        }
    )
    _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "advisory")
    assert store.closed == []


def test_other_projects_are_never_touched():
    # meta at openai 2.21.0 and forge at 2.45.0 are independent lock states.
    store = _Store(
        {
            "Meta": [_row("meta openai", "deps:meta:openai:2.30.0")],
            "Forge": [_row("forge openai", "deps:forge:openai:2.30.0")],
        }
    )
    candidate = BumpCandidate(name="openai", current="2.45.0", latest="2.46.0", delta="minor")
    _reconcile(store, candidate, "Forge", "advisory")
    assert [c[0] for c in store.closed] == ["forge openai"]


def test_scoped_ref_of_another_project_in_the_same_rows_is_ignored():
    store = _Store({"Meta": [_row("stray", "deps:forge:anthropic:0.117.0")]})
    _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "advisory")
    assert store.closed == []


def test_exact_legacy_target_counts_as_already_filed_and_is_kept():
    store = _Store({"Meta": [_row("same", "deps:anthropic:0.120.0")]})
    assert _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "advisory") is True
    assert store.closed == []


def test_legacy_exact_match_suppresses_the_emit():
    store = _Store({"Meta": [_row("same", "deps:idna:3.15")]})
    with patch("forge.dependabot.emit.get_task_store", return_value=store):
        out = emit_advisory(
            _candidate(), None, "reason", project="Meta", branch=None, log=lambda m: None
        )
    assert out is None


def test_branched_closes_only_satisfied_rows():
    store = _Store(
        {
            "Meta": [
                _row("landed elsewhere", "deps:anthropic:0.116.0"),
                _row("still pending", "deps:anthropic:0.118.0"),
            ]
        }
    )
    _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "branched")
    assert [c[0] for c in store.closed] == ["landed elsewhere"]


def test_merged_closes_everything_up_to_the_merged_version():
    store = _Store(
        {
            "Meta": [
                _row("older", "deps:anthropic:0.118.0"),
                _row("this one", "deps:meta:anthropic:0.120.0"),
                _row("future", "deps:anthropic:0.121.0"),
            ]
        }
    )
    _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "merged")
    assert [c[0] for c in store.closed] == ["older", "this one"]
    assert "merged to main" in store.closed[1][2]


def test_unparseable_target_is_left_alone():
    store = _Store({"Meta": [_row("pseudo", "deps:anthropic:v0.0.0-20240101-abcdef")]})
    _reconcile(store, _anthropic("0.116.0", "0.120.0"), "Meta", "advisory")
    assert store.closed == []


def test_store_without_row_query_is_a_noop():
    class _Bare:
        pass

    with patch("forge.dependabot.emit.get_task_store", return_value=_Bare()):
        assert (
            reconcile_tasks(_candidate(), project="Meta", mode="advisory", log=lambda m: None)
            is False
        )


def test_store_error_is_logged_not_raised():
    class _Broken:
        def rows_by_ref_prefix(self, project, ref_prefix):
            raise RuntimeError("daemon down")

    logged: list[str] = []
    with patch("forge.dependabot.emit.get_task_store", return_value=_Broken()):
        assert reconcile_tasks(_candidate(), project="Meta", mode="merged", log=logged.append) is (
            False
        )
    assert "daemon down" in logged[0]
