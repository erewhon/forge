"""Forge CI verdict reader — remote parsing, the SSH argv, and fail-closed verdicts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from forge.shared.forge_ci import (
    has_ci_workflows,
    parse_soft_serve_remote,
    wait_for_status,
)

SHA = "0414c27fd1eaa96f0fdcb562188d27e8b9abe091"
# Captured from `ssh -p 23232 <forge> repo status ssws/soft main` (grant query elided).
REAL_SUCCESS = (
    f"{SHA} success\n"
    "success\tsprinkle-runner\tact: workflows passed\t"
    "https://ci.example/runs/ssws__soft/20261227-234259-0414c27f-0043\n"
)


def test_parse_soft_serve_remote():
    r = parse_soft_serve_remote("ssh://code.bcc.sh:23232/ssws/soft")
    assert (r.host, r.port, r.repo) == ("code.bcc.sh", 23232, "ssws/soft")
    assert r.ssh("repo", "status") == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-p",
        "23232",
        "code.bcc.sh",
        "repo",
        "status",
    ]
    r = parse_soft_serve_remote("ssh://git@forge.example/team/app.git")
    assert (r.host, r.port, r.repo) == ("git@forge.example", None, "team/app")


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/erewhon/forge.git",
        "git@github.com:erewhon/forge.git",
        "ssh://git@github.com/erewhon/forge.git",
        "ssh://host/",
        "",
    ],
)
def test_other_remotes_are_not_soft_serve(url):
    assert parse_soft_serve_remote(url) is None


def test_has_ci_workflows(tmp_path: Path):
    assert not has_ci_workflows(tmp_path)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    assert not has_ci_workflows(tmp_path)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("on: push\n")
    assert has_ci_workflows(tmp_path)


class _Runner:
    """Scripted subprocess.run: the origin lookup, the --follow wait, then the status read."""

    def __init__(
        self,
        status_stdout: str = "",
        *,
        url="ssh://code.example:23232/ssws/soft",
        status_rc: int = 0,
        follow_raises: Exception | None = None,
    ) -> None:
        self.url, self.status_stdout, self.status_rc = url, status_stdout, status_rc
        self.follow_raises = follow_raises
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if cmd[:3] == ["git", "remote", "get-url"]:
            return subprocess.CompletedProcess(cmd, 0, self.url + "\n", "")
        if cmd[-1] == "--follow":
            if self.follow_raises:
                raise self.follow_raises
            return subprocess.CompletedProcess(cmd, 0, "...log...", "")
        return subprocess.CompletedProcess(cmd, self.status_rc, self.status_stdout, "boom")


def _wait(runner: _Runner, tmp_path: Path):
    return wait_for_status(tmp_path, SHA, timeout=5, run=runner)


def test_success_is_read_from_the_real_output_shape(tmp_path):
    runner = _Runner(REAL_SUCCESS)
    verdict = _wait(runner, tmp_path)
    assert verdict.ok and "sprinkle-runner" in verdict.detail
    follow, status = runner.calls[1], runner.calls[2]
    assert follow[-5:] == ["repo", "status", "ssws/soft", SHA, "--follow"]
    assert status[-4:] == ["repo", "status", "ssws/soft", SHA]
    assert follow[:5] == ["ssh", "-o", "BatchMode=yes", "-p", "23232"]


@pytest.mark.parametrize(
    ("stdout", "state"),
    [
        (f"{SHA} failure\nfailure\tsprinkle-runner\tact: workflows failed\tu\n", "failure"),
        (f"{SHA} pending\npending\tsprinkle-runner\trunning\tu\n", "pending"),
        ("", "none"),
        (f"{SHA} unknown\n", "none"),
        ("no run log for this commit\n", "error"),
        (f"{'a' * 40} success\n", "error"),  # a verdict for some OTHER commit is not a pass
    ],
)
def test_everything_else_is_not_a_pass(tmp_path, stdout, state):
    verdict = _wait(_Runner(stdout), tmp_path)
    assert verdict.state == state and not verdict.ok


def test_timeout_is_pending_not_a_pass(tmp_path):
    runner = _Runner(REAL_SUCCESS, follow_raises=subprocess.TimeoutExpired("ssh", 5))
    verdict = _wait(runner, tmp_path)
    assert verdict.state == "pending" and len(runner.calls) == 2  # status never read


def test_ssh_missing_or_status_failing_is_an_error(tmp_path):
    assert _wait(_Runner(follow_raises=FileNotFoundError("ssh")), tmp_path).state == "error"
    assert _wait(_Runner(REAL_SUCCESS, status_rc=1), tmp_path).state == "error"


def test_non_soft_serve_origin_is_unsupported_and_never_calls_ssh(tmp_path):
    runner = _Runner(url="https://github.com/erewhon/forge.git")
    assert _wait(runner, tmp_path).state == "unsupported"
    assert len(runner.calls) == 1
