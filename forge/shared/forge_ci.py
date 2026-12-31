"""Read a pushed commit's CI verdict from the forge it was pushed to.

The "green CI to merge" gate for automation: push a branch, wait for the forge's own CI run
on that commit, and advance main only on ``success``. Reading the status the forge computed —
rather than re-running the suite locally and trusting that — means an automated change passes
exactly the check a human change must pass, including jobs a local run cannot do (service
containers) and the branch-protection hook that will judge the push to main anyway.

Supported forge: Soft Serve with sprinkles, over its SSH CLI
(``ssh -p <port> <host> repo status <repo> <sha> [--follow]``). Everything is fail-closed:
only a first line reading ``<sha> success`` is a pass; a missing run, a timeout, an SSH error
or an unreadable answer is not.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

CIState = Literal["success", "failure", "pending", "none", "unsupported", "error"]

# Hosts whose ssh:// remotes are certainly not Soft Serve (no ``repo status`` command).
_NOT_SOFT_SERVE = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class CIVerdict:
    state: CIState
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.state == "success"


@dataclass(frozen=True)
class SoftServeRemote:
    host: str  # as given to ssh, including any ``user@``
    port: int | None
    repo: str

    def ssh(self, *args: str) -> list[str]:
        cmd = ["ssh", "-o", "BatchMode=yes"]
        if self.port:
            cmd += ["-p", str(self.port)]
        return [*cmd, self.host, *args]


def parse_soft_serve_remote(url: str) -> SoftServeRemote | None:
    """``ssh://[user@]host[:port]/path[.git]`` → the SSH CLI coordinates; None for anything
    else (https remotes, scp-style ``git@host:path``, and the well-known hosted forges)."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "ssh" or not parsed.hostname:
        return None
    if parsed.hostname.lower() in _NOT_SOFT_SERVE:
        return None
    repo = parsed.path.strip("/").removesuffix(".git")
    if not repo:
        return None
    host = f"{parsed.username}@{parsed.hostname}" if parsed.username else parsed.hostname
    return SoftServeRemote(host=host, port=parsed.port, repo=repo)


def origin_url(repo_path: Path, *, remote: str = "origin", run: Runner = subprocess.run) -> str:
    """URL of *remote*, or '' when it cannot be read. Works for git and jj checkouts."""
    if (repo_path / ".jj").is_dir():
        res = run(
            ["jj", "git", "remote", "list"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            return ""
        for line in res.stdout.splitlines():
            name, _, url = line.strip().partition(" ")
            if name == remote:
                return url.strip()
        return ""
    res = run(
        ["git", "remote", "get-url", remote],
        cwd=repo_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def has_ci_workflows(repo_path: Path) -> bool:
    """True when the repo carries a workflow the forge's runner would execute."""
    wf = repo_path / ".github" / "workflows"
    return wf.is_dir() and any(p.suffix in (".yml", ".yaml") for p in wf.iterdir())


def _parse_overall(stdout: str, sha: str) -> CIVerdict:
    """``repo status`` prints ``<sha> <overall>`` first, then one line per check."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return CIVerdict("none", "the forge returned no status for this commit")
    head = lines[0].split()
    if len(head) < 2 or not sha.startswith(head[0]) and not head[0].startswith(sha):
        return CIVerdict("error", f"unreadable status line: {lines[0][:200]}")
    overall = head[1].lower()
    checks = "; ".join(ln.replace("\t", " ")[:160] for ln in lines[1:4])
    if overall == "success":
        return CIVerdict("success", checks)
    if overall in ("failure", "error"):
        return CIVerdict("failure", checks or overall)
    if overall == "pending":
        return CIVerdict("pending", checks or "run still in progress")
    return CIVerdict("none", f"overall={overall}; {checks}".strip("; "))


def wait_for_status(
    repo_path: Path,
    sha: str,
    *,
    timeout: float,
    remote: str = "origin",
    run: Runner = subprocess.run,
) -> CIVerdict:
    """Block until the forge's CI run on *sha* ends (or *timeout* seconds), then return its
    verdict. *sha* must already be pushed to *remote*."""
    target = parse_soft_serve_remote(origin_url(repo_path, remote=remote, run=run))
    if target is None:
        return CIVerdict("unsupported", f"remote {remote!r} is not a Soft Serve ssh:// remote")
    try:
        # --follow returns when the run has a result; a push queued behind another run is
        # waited for by the forge itself. Its output is the log — the verdict is read below.
        run(
            target.ssh("repo", "status", target.repo, sha, "--follow"),
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return CIVerdict("pending", f"CI run did not finish within {int(timeout)}s")
    except OSError as e:
        return CIVerdict("error", f"could not run ssh: {e}")
    try:
        res = run(
            target.ssh("repo", "status", target.repo, sha),
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        return CIVerdict("error", f"could not read the status: {e}")
    if res.returncode != 0:
        return CIVerdict("error", f"repo status failed: {(res.stderr or res.stdout).strip()[:300]}")
    return _parse_overall(res.stdout, sha)
