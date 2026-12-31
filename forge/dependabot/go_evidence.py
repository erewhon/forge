"""Supply-chain evidence for Go module bumps — what makes a Go bump auto-eligible.

Go has no publisher attestations, so the evidence is built from what the ecosystem does
guarantee, and the bar is set accordingly:

- **Retraction** (the yanked analogue) and **release time** from
  ``go list -m -json -retracted <module>@<version>``.
- **Checksum-database agreement** (the attestation analogue): every ``go.sum`` line the bump
  wrote for the target must appear in ``sum.golang.org``'s record for that version. The log
  proves the bytes are the ones everyone else got and can never change — it does NOT prove the
  author is who they should be. That gap is why Go bumps also carry a **release-age floor**
  (``DEPENDABOT_GO_MIN_RELEASE_AGE_DAYS``): a compromised release is usually found and
  retracted within days, so a fresh version waits on the advisory track.
- **OpenSSF Scorecard** for the origin repository, best-effort as on PyPI.

Pure helpers are separate from the two fetchers, and the fetchers are injectable. Missing
evidence reads as risk: a failed metadata or checksum lookup leaves the bundle incomplete.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from forge.dependabot.config import settings
from forge.dependabot.models import AuditFinding, BumpCandidate, EvidenceBundle
from forge.dependabot.supply_chain import fetch_scorecard, scorecard_fields, split_findings

_SUMDB_LOOKUP_URL = "https://sum.golang.org/lookup/{module}@{version}"
YANKED_LABEL = "retracted by its module author"
ATTESTATION_LABEL = "a matching record in the Go checksum database (sum.golang.org)"


def _v(version: str) -> str:
    """Candidates carry versions without Go's ``v`` prefix; the toolchain wants it back."""
    return version if version.startswith("v") else f"v{version}"


# --- fetchers -------------------------------------------------------------------------------


def fetch_module_info(
    repo: Path, module: str, version: str, *, timeout: float | None = None
) -> dict | None:
    """``go list -m -json -retracted module@version`` as a dict. None on ANY failure."""
    env = os.environ.copy()
    if not (repo / "go.work").exists():
        env["GOWORK"] = "off"
    env["GOFLAGS"] = "-mod=mod"
    try:
        proc = subprocess.run(
            ["go", "list", "-m", "-json", "-retracted", f"{module}@{_v(version)}"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout if timeout is not None else settings.scan_timeout,
        )
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def fetch_gosumdb(repo: Path) -> str | None:
    """The effective ``GOSUMDB`` for *repo* ('off' disables verification). None on failure."""
    try:
        proc = subprocess.run(
            ["go", "env", "GOSUMDB"], cwd=str(repo), capture_output=True, text=True, timeout=30
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def fetch_sumdb_record(module: str, version: str, *, timeout: float | None = None) -> str | None:
    """The checksum database's record for module@version: the response text, '' when the
    database provably has no such version (404/410), None on any other failure."""
    try:
        resp = httpx.get(
            _SUMDB_LOOKUP_URL.format(module=escape_module_path(module), version=_v(version)),
            timeout=timeout if timeout is not None else settings.metadata_timeout,
            follow_redirects=True,
        )
        if resp.status_code == 200:
            return resp.text
        if resp.status_code in (404, 410):
            return ""
        return None
    except Exception:
        return None


# --- pure signal helpers --------------------------------------------------------------------


def escape_module_path(module: str) -> str:
    """Go's case-encoding for proxy and checksum-database paths: ``A`` → ``!a``."""
    return "".join(f"!{ch.lower()}" if ch.isupper() else ch for ch in module)


def gosum_lines(go_sum: str, module: str, version: str) -> set[str]:
    """The ``go.sum`` lines for module@version (the zip hash and/or the go.mod hash)."""
    v = _v(version)
    wanted = (f"{module} {v} ", f"{module} {v}/go.mod ")
    return {ln.strip() for ln in go_sum.splitlines() if ln.startswith(wanted)}


def checksum_attested(go_sum: str, record: str | None, module: str, version: str) -> bool | None:
    """True iff the bump's go.sum lines for the target all appear in the database record and
    include the module zip hash. False when the database has no record, a line differs, or
    go.sum holds no zip hash for the target. None when the record could not be fetched."""
    if record is None:
        return None
    ours = gosum_lines(go_sum, module, version)
    zip_prefix = f"{module} {_v(version)} h1:"
    if not ours or not any(ln.startswith(zip_prefix) for ln in ours):
        return False
    theirs = {ln.strip() for ln in record.splitlines()}
    return ours <= theirs


def is_retracted(info: dict | None) -> bool | None:
    """``Retracted`` is a list of rationales when the version is retracted, absent otherwise."""
    if info is None:
        return None
    return bool(info.get("Retracted"))


def release_age_days(info: dict | None, *, now: datetime | None = None) -> int | None:
    raw = (info or {}).get("Time")
    if not raw:
        return None
    try:
        released = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    now = now if now is not None else datetime.now(UTC)
    return max(0, (now - released).days)


def origin_repo_url(module: str, info: dict | None) -> str | None:
    """The source repository: the proxy's recorded origin (which resolves vanity import paths),
    else the module path itself when it is a github.com / gitlab.com path."""
    url = ((info or {}).get("Origin") or {}).get("URL")
    if url:
        return str(url).removesuffix(".git")
    parts = module.split("/")
    if len(parts) >= 3 and parts[0] in ("github.com", "gitlab.com"):
        return "https://" + "/".join(parts[:3])
    return None


# --- assembly -------------------------------------------------------------------------------


def collect_go_evidence(
    candidate: BumpCandidate,
    findings: list[AuditFinding],
    lock_delta: list[str],
    *,
    repo_root: Path,
    fetch_info: Callable[[Path, str, str], dict | None] = fetch_module_info,
    fetch_record: Callable[[str, str], str | None] = fetch_sumdb_record,
    fetch_sumdb_setting: Callable[[Path], str | None] = fetch_gosumdb,
    fetch_scorecard: Callable[[str], dict | None] = fetch_scorecard,
    now: datetime | None = None,
) -> EvidenceBundle:
    """Assemble the bundle for a Go bump already applied to the working copy.

    ``complete`` is True iff the module metadata AND the checksum record were both fetched and
    the go.mod delta is non-empty. A disabled checksum database (``GOSUMDB=off``) reads as not
    attested: the toolchain verified nothing when it wrote go.sum."""
    info = fetch_info(repo_root, candidate.name, candidate.latest)
    findings_current, findings_target = split_findings(findings, candidate)

    sumdb = fetch_sumdb_setting(repo_root)
    record = fetch_record(candidate.name, candidate.latest)
    try:
        go_sum = (repo_root / "go.sum").read_text(encoding="utf-8")
    except OSError:
        go_sum = ""
    attested = checksum_attested(go_sum, record, candidate.name, candidate.latest)
    if sumdb is None or sumdb.strip().lower() == "off":
        attested = None if sumdb is None else False

    repo_url = origin_repo_url(candidate.name, info)
    sc_score, sc_repo = scorecard_fields(fetch_scorecard(repo_url) if repo_url else None)

    return EvidenceBundle(
        candidate=candidate,
        findings_current=findings_current,
        findings_target=findings_target,
        target_yanked=is_retracted(info),
        package_age_days=release_age_days(info, now=now),
        changelog_url=f"{repo_url}/releases" if repo_url and "github.com" in repo_url else None,
        scorecard_score=sc_score,
        scorecard_repo=sc_repo,
        target_attested=attested,
        lockfile_changes=lock_delta,
        complete=info is not None and record is not None and bool(lock_delta),
        min_age_days=settings.go_min_release_age_days,
        yanked_label=YANKED_LABEL,
        attestation_label=ATTESTATION_LABEL,
    )
