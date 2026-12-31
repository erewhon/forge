"""Branch lifecycle against REAL temp repos with a bare origin — jj and git.

The stale-remote-bookmark and existing-branch states are produced by the real tools (a first
run that pushes, then the local ref dropped), not hand-built refs: the push path's failures
were all about what jj and git do with a branch they have seen before.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from forge.dependabot.branches import (
    is_older,
    list_bump_branches,
    parse_version,
    supersede_older_branches,
)
from forge.shared.automerge import push_branch, repark_working_copy, working_copy_base


def _sh(cwd: Path, *args: str) -> str:
    res = subprocess.run(list(args), cwd=cwd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {res.stderr}")
    return res.stdout.strip()


def _remote_branches(remote: Path) -> set[str]:
    out = _sh(remote, "git", "for-each-ref", "--format=%(refname:short)", "refs/heads")
    return set(out.split())


def _msg(pkg: str, cur: str, new: str) -> str:
    return f"deps: bump {pkg} {cur} -> {new}\n\nAuto-generated."


def _bump(repo: Path, branch: str, pkg: str, cur: str, new: str, content: str):
    """One bumper-shaped run: edit the lock, push the branch in place, repark on main."""
    base = working_copy_base(repo)
    (repo / "uv.lock").write_text(content)
    result = push_branch(repo, branch, _msg(pkg, cur, new), replace_existing=True)
    repark_working_copy(repo, base)
    return result


# --- version ordering --------------------------------------------------------


def test_version_ordering_is_pep440_not_string():
    assert is_older("0.117.0", "0.117.1")
    assert is_older("0.79.0", "0.116.0")
    assert not is_older("0.120.0", "0.120.0")
    assert is_older("v2.1.0", "v2.1.1")  # Go
    assert is_older("1.3.7", "1.3.11")  # npm


def test_unorderable_versions_never_compare_older():
    assert parse_version("v0.0.0-20240101120000-abcdef123456") is None
    assert not is_older("v0.0.0-20240101120000-abcdef123456", "v1.0.0")
    assert not is_older("1.0.0", "not-a-version")


# --- jj ----------------------------------------------------------------------


@pytest.fixture
def jj_repo(tmp_path: Path) -> tuple[Path, Path]:
    if shutil.which("jj") is None:
        pytest.skip("jj not installed")
    remote = tmp_path / "origin.git"
    _sh(tmp_path, "git", "init", "-q", "--bare", "-b", "main", str(remote))
    repo = tmp_path / "repo"
    _sh(tmp_path, "jj", "git", "init", str(repo))
    _sh(repo, "jj", "config", "set", "--repo", "user.name", "Test")
    _sh(repo, "jj", "config", "set", "--repo", "user.email", "t@example.com")
    _sh(repo, "jj", "git", "remote", "add", "origin", str(remote))
    (repo / "uv.lock").write_text("v0\n")
    _sh(repo, "jj", "describe", "-m", "init")
    _sh(repo, "jj", "bookmark", "set", "main", "-r", "@")
    _sh(repo, "jj", "git", "push", "--bookmark", "main")
    _sh(repo, "jj", "new", "main")
    return repo, remote


def _jj_heads(repo: Path) -> list[str]:
    out = _sh(
        repo,
        "jj",
        "log",
        "--no-graph",
        "-r",
        "heads(all()) ~ @",
        "-T",
        'bookmarks ++ "|" ++ description.first_line() ++ "\n"',
    )
    return [ln for ln in out.splitlines() if ln.strip()]


def test_jj_rerun_over_a_stale_remote_bookmark_updates_in_place(jj_repo):
    repo, remote = jj_repo
    first = _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1\n")
    assert first.pushed and not first.updated
    # The state a later run finds: the branch is on origin but no local bookmark tracks it.
    _sh(repo, "jj", "bookmark", "forget", "deps/foo-1-1")
    _sh(repo, "jj", "git", "fetch")

    second = _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1 again\n")

    assert second.pushed and second.updated
    assert _remote_branches(remote) == {"main", "deps/foo-1-1"}
    assert _sh(remote, "git", "show", "deps/foo-1-1:uv.lock") == "v1 again"
    # One branch, one commit, no orphan head left behind by the replaced run.
    assert _jj_heads(repo) == ["deps/foo-1-1|deps: bump foo 1.0 -> 1.1"]


def test_jj_rerun_with_local_bookmark_leaves_no_duplicate_commit(jj_repo):
    repo, remote = jj_repo
    _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1\n")
    second = _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1\n")
    assert second.updated
    assert _jj_heads(repo) == ["deps/foo-1-1|deps: bump foo 1.0 -> 1.1"]
    assert _remote_branches(remote) == {"main", "deps/foo-1-1"}


def test_jj_newer_bump_removes_older_branches_locally_and_on_origin(jj_repo):
    repo, remote = jj_repo
    _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1.1\n")
    _bump(repo, "deps/foo-1-2", "foo", "1.0", "1.2", "v1.2\n")
    _bump(repo, "deps/bar-2-0", "bar", "1.0", "2.0", "bar\n")
    # 1.1 is known only from origin, as after a fresh clone.
    _sh(repo, "jj", "bookmark", "forget", "deps/foo-1-1")
    _sh(repo, "jj", "git", "fetch")
    _bump(repo, "deps/foo-1-10", "foo", "1.0", "1.10", "v1.10\n")

    listed = {b.name: b for b in list_bump_branches(repo, "deps")}
    assert listed["deps/foo-1-1"].remote and not listed["deps/foo-1-1"].local
    assert all(b.committed > 1_600_000_000 for b in listed.values())

    logged: list[str] = []
    removed = supersede_older_branches(
        repo, prefix="deps", package="foo", target="1.10", keep="deps/foo-1-10", log=logged.append
    )

    assert sorted(removed) == ["deps/foo-1-1", "deps/foo-1-2"]
    assert _remote_branches(remote) == {"main", "deps/foo-1-10", "deps/bar-2-0"}
    assert sorted(_jj_heads(repo)) == [
        "deps/bar-2-0|deps: bump bar 1.0 -> 2.0",
        "deps/foo-1-10|deps: bump foo 1.0 -> 1.10",
    ]
    assert len(logged) == 2


def test_jj_supersede_ignores_newer_and_non_bump_branches(jj_repo):
    repo, remote = jj_repo
    _bump(repo, "deps/foo-2-0", "foo", "1.0", "2.0", "v2\n")
    # A human branch that happens to live under deps/ — its tip is not a bumper commit.
    base = working_copy_base(repo)
    (repo / "notes.txt").write_text("hand work\n")
    push_branch(repo, "deps/foo-0-1", "wip: by hand")
    repark_working_copy(repo, base)

    removed = supersede_older_branches(
        repo, prefix="deps", package="foo", target="1.5", keep="deps/foo-1-5", log=lambda m: None
    )

    assert removed == []
    assert _remote_branches(remote) == {"main", "deps/foo-2-0", "deps/foo-0-1"}


# --- git ---------------------------------------------------------------------


@pytest.fixture
def git_clone(tmp_path: Path) -> tuple[Path, Path]:
    remote = tmp_path / "origin.git"
    _sh(tmp_path, "git", "init", "-q", "--bare", "-b", "main", str(remote))
    seed = tmp_path / "seed"
    _sh(tmp_path, "git", "init", "-q", "-b", "main", str(seed))
    for repo in (seed,):
        _sh(repo, "git", "config", "user.email", "t@example.com")
        _sh(repo, "git", "config", "user.name", "Test")
    (seed / "uv.lock").write_text("v0\n")
    _sh(seed, "git", "add", "-A")
    _sh(seed, "git", "commit", "-q", "-m", "init")
    _sh(seed, "git", "remote", "add", "origin", str(remote))
    _sh(seed, "git", "push", "-q", "-u", "origin", "main")
    return seed, remote


def _fresh_clone(tmp_path: Path, remote: Path, name: str) -> Path:
    clone = tmp_path / name
    _sh(tmp_path, "git", "clone", "-q", str(remote), str(clone))
    _sh(clone, "git", "config", "user.email", "t@example.com")
    _sh(clone, "git", "config", "user.name", "Test")
    return clone


def test_git_rerun_over_an_existing_branch_updates_in_place(git_clone, tmp_path):
    repo, remote = git_clone
    first = _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1\n")
    assert first.pushed and not first.updated

    # Same checkout, next day: the local branch exists — `checkout -b` used to die here.
    second = _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1 again\n")
    assert second.pushed and second.updated
    assert _sh(remote, "git", "show", "deps/foo-1-1:uv.lock") == "v1 again"

    # The sweep's case: a fresh clone that only knows the branch from origin.
    clone = _fresh_clone(tmp_path, remote, "clone")
    third = _bump(clone, "deps/foo-1-1", "foo", "1.0", "1.1", "v1 third\n")
    assert third.pushed and third.updated
    assert _sh(remote, "git", "show", "deps/foo-1-1:uv.lock") == "v1 third"
    assert _remote_branches(remote) == {"main", "deps/foo-1-1"}
    # Each run is one commit on top of main, never stacked on the previous run.
    assert _sh(remote, "git", "rev-list", "--count", "main..deps/foo-1-1") == "1"


def test_git_without_replace_existing_still_refuses_an_existing_branch(git_clone):
    repo, _remote = git_clone
    _sh(repo, "git", "branch", "feature/mine")
    (repo / "uv.lock").write_text("changed\n")
    from forge.task_worker.vcs import VCSError

    with pytest.raises(VCSError):
        push_branch(repo, "feature/mine", "msg", push=False)


def test_git_newer_bump_removes_older_branches_locally_and_on_origin(git_clone, tmp_path):
    repo, remote = git_clone
    _bump(repo, "deps/foo-1-1", "foo", "1.0", "1.1", "v1.1\n")
    _bump(repo, "deps/bar-2-0", "bar", "1.0", "2.0", "bar\n")
    clone = _fresh_clone(tmp_path, remote, "clone")  # knows 1.1 only as origin/deps/foo-1-1
    _bump(clone, "deps/foo-1-2", "foo", "1.0", "1.2", "v1.2\n")
    _bump(clone, "deps/foo-1-10", "foo", "1.0", "1.10", "v1.10\n")

    listed = list_bump_branches(clone, "deps")
    assert all(b.committed > 1_600_000_000 for b in listed)  # real commit times, both forms
    names = {b.name for b in listed}
    assert names == {"deps/foo-1-1", "deps/foo-1-2", "deps/foo-1-10", "deps/bar-2-0"}

    removed = supersede_older_branches(
        clone, prefix="deps", package="foo", target="1.10", keep="deps/foo-1-10", log=lambda m: None
    )

    assert sorted(removed) == ["deps/foo-1-1", "deps/foo-1-2"]
    assert _remote_branches(remote) == {"main", "deps/foo-1-10", "deps/bar-2-0"}
    local = set(
        _sh(clone, "git", "for-each-ref", "--format=%(refname:short)", "refs/heads").split()
    )
    assert local == {"main", "deps/foo-1-10"}
