"""Lifecycle of the bumper's own ``deps/<package>-<version>`` branches.

A package has at most one live bump branch: when the bumper pushes a branch for a newer
target, the older branches for the same package are superseded — deleted locally and on
origin. Branches are identified by the bump commit's subject (``deps: bump NAME CUR -> NEW``),
never by parsing the slugged branch name, which cannot tell ``foo`` at ``2-1`` from ``foo-2``
at ``1``. Everything here is best-effort: a failed delete is logged and never fails the run.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

from forge.shared.automerge import jj_abandon_if_unreferenced
from forge.task_worker.vcs import detect_vcs

_TIMEOUT = 30
_SUBJECT_RE = re.compile(r"^deps: bump (?P<name>\S+) (?P<current>\S+) -> (?P<target>\S+)$")
_JJ_TEMPLATE = (
    'name ++ "\\t" ++ if(remote, remote, "") ++ "\\t" ++ if(normal_target, '
    'normal_target.commit_id() ++ "\\t" ++ normal_target.committer().timestamp().utc().format("%s")'
    ' ++ "\\t" ++ normal_target.description().first_line(), "\\t\\t") ++ "\\n"'
)


def parse_version(text: str) -> Version | None:
    """PEP 440 ordering, which also reads semver and Go's ``v1.2.3``. None when the text is
    not an orderable release (Go pseudo-versions, commit hashes) — callers then leave it be."""
    try:
        return Version(text.strip())
    except InvalidVersion:
        return None


def is_older(version: str, than: str) -> bool:
    """True only when both parse and *version* sorts strictly before *than*."""
    a, b = parse_version(version), parse_version(than)
    return a is not None and b is not None and a < b


@dataclass
class BumpBranch:
    """One ``deps/`` branch, with where it exists and what bump its tip commit records."""

    name: str
    package: str
    target: str
    commit_id: str
    committed: int = 0  # unix time of the tip commit — when this bump was last attempted
    local: bool = False
    remote: bool = False


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT, cwd=cwd)


def _collect(rows: list[tuple[str, bool, str, str, str]]) -> list[BumpBranch]:
    """(name, is_remote, commit, unix time, subject) rows → one BumpBranch per name. The local
    ref wins for the package/target reading; a ref whose tip is not a bump commit is ignored."""
    found: dict[str, BumpBranch] = {}
    for name, is_remote, commit_id, stamp, subject in sorted(rows, key=lambda r: r[1]):
        m = _SUBJECT_RE.match(subject.strip())
        if m is None:
            continue
        b = found.setdefault(
            name,
            BumpBranch(
                name=name,
                package=m["name"],
                target=m["target"],
                commit_id=commit_id,
                committed=int(stamp) if stamp.isdigit() else 0,
            ),
        )
        if is_remote:
            b.remote = True
        else:
            b.local = True
    return list(found.values())


def list_bump_branches(repo: Path, prefix: str) -> list[BumpBranch]:
    """Every ``<prefix>/*`` branch, local or on origin, whose tip is a bumper commit."""
    vcs = detect_vcs(repo)
    rows: list[tuple[str, bool, str, str, str]] = []
    if vcs == "jj":
        res = _run(["jj", "bookmark", "list", "--all-remotes", "-T", _JJ_TEMPLATE], repo)
        if res.returncode != 0:
            return []
        for line in res.stdout.splitlines():
            parts = line.split("\t", 4)
            if len(parts) != 5 or not parts[0].startswith(f"{prefix}/") or not parts[2]:
                continue
            name, remote, commit_id, stamp, subject = parts
            if remote not in ("", "origin"):  # "git" is the colocated mirror, not a remote
                continue
            rows.append((name, remote == "origin", commit_id, stamp, subject))
    elif vcs == "git":
        res = _run(
            [
                "git",
                "for-each-ref",
                "--format=%(refname)%09%(objectname)%09%(committerdate:unix)%09%(subject)",
                f"refs/heads/{prefix}/",
                f"refs/remotes/origin/{prefix}/",
            ],
            repo,
        )
        if res.returncode != 0:
            return []
        for line in res.stdout.splitlines():
            parts = line.split("\t", 3)
            if len(parts) != 4:
                continue
            ref, commit_id, stamp, subject = parts
            if ref.startswith("refs/heads/"):
                rows.append((ref.removeprefix("refs/heads/"), False, commit_id, stamp, subject))
            else:
                name = ref.removeprefix("refs/remotes/origin/")
                rows.append((name, True, commit_id, stamp, subject))
    return _collect(rows)


def _delete(repo: Path, vcs: str, branch: BumpBranch, *, push: bool) -> str:
    """Delete one branch locally and (with *push*) on origin. Returns '' or the failure text."""
    if vcs == "jj":
        if branch.remote:
            # Deleting a tracked bookmark and pushing it is how jj deletes a remote branch.
            _run(["jj", "bookmark", "track", branch.name, "--remote=origin"], repo)
        res = _run(["jj", "bookmark", "delete", branch.name], repo)
        if res.returncode != 0:
            return res.stderr.strip()
        if branch.remote and push:
            res = _run(["jj", "git", "push", "--bookmark", branch.name], repo)
            if res.returncode != 0:
                return res.stderr.strip()
        jj_abandon_if_unreferenced(repo, branch.commit_id)
        return ""
    if branch.local:
        res = _run(["git", "branch", "-D", branch.name], repo)
        if res.returncode != 0:
            return res.stderr.strip()
    if branch.remote and push:
        res = _run(["git", "push", "origin", "--delete", branch.name], repo)
        if res.returncode != 0:
            return res.stderr.strip()
    return ""


def supersede_older_branches(
    repo: Path,
    *,
    prefix: str,
    package: str,
    target: str,
    keep: str,
    push: bool = True,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Delete every ``<prefix>/`` branch that bumps *package* to a version older than
    *target*. *keep* (the branch just pushed) is never touched, and neither is a branch whose
    version does not parse. Returns the names removed."""
    vcs = detect_vcs(repo)
    if vcs not in ("jj", "git"):
        return []
    removed: list[str] = []
    for branch in list_bump_branches(repo, prefix):
        if branch.name == keep or branch.package.lower() != package.lower():
            continue
        if not is_older(branch.target, target):
            continue
        err = _delete(repo, vcs, branch, push=push)
        if err:
            log(f"warning: could not remove superseded branch {branch.name}: {err}")
            continue
        log(f"superseded branch {branch.name} ({package} {branch.target} < {target}): removed")
        removed.append(branch.name)
    return removed
