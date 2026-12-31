"""Go bump evidence — pure helpers on captured shapes, and the assembled bundle against the
policy. The module info and checksum record are the real responses for bubbletea v2.4.2
(``go list -m -json -retracted`` and ``sum.golang.org/lookup``), captured 2026-12-30."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from forge.dependabot import go_evidence as ge
from forge.dependabot.models import AuditFinding, BumpCandidate
from forge.dependabot.policy import auto_eligible

MODULE = "charm.land/bubbletea/v2"
INFO = {
    "Path": MODULE,
    "Version": "v2.4.2",
    "Time": "2026-12-29T03:58:39Z",
    "GoVersion": "1.26.0",
    "Origin": {
        "VCS": "git",
        "URL": "https://github.com/charmbracelet/bubbletea",
        "Hash": "902f612a461ddde7f79e47c3dc5f3141b71ce743",
        "Ref": "refs/tags/v2.4.2",
    },
}
ZIP_LINE = f"{MODULE} v2.4.2 h1:8gy/kFCFrVEalaWATT7x8rSxza2wxnc1j7gxiM1i2OM="
MOD_LINE = f"{MODULE} v2.4.2/go.mod h1:qVjikwd5HDmxFMgqFuHDjLk9Q9drsqUPYb/JlyCu7R0="
RECORD = f"75205006\n{ZIP_LINE}\n{MOD_LINE}\n\ngo.sum database tree\n123\nabc=\n"
GO_SUM = (
    f"{MODULE} v2.4.1 h1:olderolderolderolderolderolderolderolderolde=\n"
    f"{ZIP_LINE}\n{MOD_LINE}\n"
    "github.com/other/mod v1.0.0 h1:otherotherotherotherotherotherotherotherothe=\n"
)
NOW = datetime(2027, 1, 20, tzinfo=UTC)


def _candidate() -> BumpCandidate:
    return BumpCandidate(name=MODULE, current="2.4.1", latest="2.4.2", delta="patch")


# --- pure helpers ------------------------------------------------------------


def test_escape_module_path_case_encodes():
    assert ge.escape_module_path("github.com/BurntSushi/toml") == "github.com/!burnt!sushi/toml"
    assert ge.escape_module_path(MODULE) == MODULE


def test_gosum_lines_selects_only_the_target_version():
    assert ge.gosum_lines(GO_SUM, MODULE, "2.4.2") == {ZIP_LINE, MOD_LINE}
    assert ge.gosum_lines(GO_SUM, MODULE, "v2.4.2") == {ZIP_LINE, MOD_LINE}
    assert ge.gosum_lines(GO_SUM, "charm.land/bubbletea", "2.4.2") == set()


def test_checksum_attested_when_gosum_matches_the_record():
    assert ge.checksum_attested(GO_SUM, RECORD, MODULE, "2.4.2") is True


def test_checksum_mismatch_is_not_attested():
    tampered = GO_SUM.replace("8gy/kFCF", "XXXXXXXX")
    assert ge.checksum_attested(tampered, RECORD, MODULE, "2.4.2") is False


def test_no_record_or_no_zip_hash_is_not_attested():
    assert ge.checksum_attested(GO_SUM, "", MODULE, "2.4.2") is False  # database has no version
    assert ge.checksum_attested(MOD_LINE + "\n", RECORD, MODULE, "2.4.2") is False
    assert ge.checksum_attested("", RECORD, MODULE, "2.4.2") is False


def test_unfetchable_record_is_unknown():
    assert ge.checksum_attested(GO_SUM, None, MODULE, "2.4.2") is None


def test_retraction_and_age():
    assert ge.is_retracted(INFO) is False
    assert ge.is_retracted({**INFO, "Retracted": ["published by mistake"]}) is True
    assert ge.is_retracted(None) is None
    assert ge.release_age_days(INFO, now=NOW) == 21
    assert ge.release_age_days({"Time": "garbage"}, now=NOW) is None
    assert ge.release_age_days(None, now=NOW) is None


def test_origin_repo_url_resolves_vanity_paths_through_the_origin():
    assert ge.origin_repo_url(MODULE, INFO) == "https://github.com/charmbracelet/bubbletea"
    assert ge.origin_repo_url("github.com/git-bug/git-bug/v2", None) == (
        "https://github.com/git-bug/git-bug"
    )
    assert ge.origin_repo_url("charm.land/x", None) is None


# --- assembled bundle vs. policy --------------------------------------------


def _bundle(tmp_path: Path, *, go_sum: str = GO_SUM, now: datetime = NOW, **over):
    (tmp_path / "go.sum").write_text(go_sum)
    kwargs = dict(
        fetch_info=lambda repo, module, version: INFO,
        fetch_record=lambda module, version: RECORD,
        fetch_sumdb_setting=lambda repo: "sum.golang.org",
        fetch_scorecard=lambda url: {"scorecard": {"score": 7.9, "repo": {"name": url}}},
        now=now,
    )
    kwargs.update(over)
    return ge.collect_go_evidence(
        _candidate(), [], [f"{MODULE} 2.4.1->2.4.2"], repo_root=tmp_path, **kwargs
    )


def test_clean_go_patch_past_the_cooldown_is_auto_eligible(tmp_path):
    bundle = _bundle(tmp_path)
    assert bundle.complete and bundle.target_attested is True and bundle.target_yanked is False
    assert bundle.package_age_days == 21 and bundle.min_age_days == 7
    assert bundle.scorecard_score == 7.9
    assert bundle.changelog_url == "https://github.com/charmbracelet/bubbletea/releases"
    assert auto_eligible(bundle) == (True, "")


def test_fresh_release_waits_out_the_cooldown(tmp_path):
    # The real situation on capture day: v2.4.2 was one day old.
    bundle = _bundle(tmp_path, now=datetime(2026, 12, 30, 12, tzinfo=UTC))
    eligible, reason = auto_eligible(bundle)
    assert eligible is False
    assert "released 1 day(s) ago" in reason and "7-day cooldown" in reason


def test_retracted_target_is_ineligible_in_go_words(tmp_path):
    info = {**INFO, "Retracted": ["security: do not use"]}
    eligible, reason = auto_eligible(_bundle(tmp_path, fetch_info=lambda r, m, v: info))
    assert eligible is False and "retracted by its module author" in reason
    assert "PyPI" not in reason


def test_checksum_mismatch_is_ineligible_in_go_words(tmp_path):
    bundle = _bundle(tmp_path, go_sum=GO_SUM.replace("8gy/kFCF", "XXXXXXXX"))
    eligible, reason = auto_eligible(bundle)
    assert eligible is False and "Go checksum database" in reason and "PyPI" not in reason


def test_disabled_checksum_database_is_not_attested(tmp_path):
    bundle = _bundle(tmp_path, fetch_sumdb_setting=lambda repo: "off")
    assert bundle.target_attested is False
    assert auto_eligible(bundle)[0] is False


@pytest.mark.parametrize(
    "over",
    [
        {"fetch_info": lambda r, m, v: None},
        {"fetch_record": lambda m, v: None},
    ],
)
def test_a_failed_fetch_leaves_the_evidence_incomplete(tmp_path, over):
    bundle = _bundle(tmp_path, **over)
    assert bundle.complete is False
    assert auto_eligible(bundle)[0] is False


def test_unknown_sumdb_setting_is_undeterminable_attestation(tmp_path):
    bundle = _bundle(tmp_path, fetch_sumdb_setting=lambda repo: None)
    assert bundle.target_attested is None
    eligible, reason = auto_eligible(bundle)
    assert eligible is False and "undeterminable" in reason


def test_residual_vulnerability_at_target_still_blocks(tmp_path):
    (tmp_path / "go.sum").write_text(GO_SUM)
    bundle = ge.collect_go_evidence(
        _candidate(),
        [AuditFinding(package=MODULE, vuln_id="GO-2027-0001", fix_versions=["2.5.0"])],
        [f"{MODULE} 2.4.1->2.4.2"],
        repo_root=tmp_path,
        fetch_info=lambda r, m, v: INFO,
        fetch_record=lambda m, v: RECORD,
        fetch_sumdb_setting=lambda repo: "sum.golang.org",
        fetch_scorecard=lambda url: None,
        now=NOW,
    )
    eligible, reason = auto_eligible(bundle)
    assert eligible is False and "GO-2027-0001" in reason


def test_missing_scorecard_does_not_block(tmp_path):
    assert auto_eligible(_bundle(tmp_path, fetch_scorecard=lambda url: None)) == (True, "")


def test_pypi_bundles_have_no_cooldown_by_default():
    from forge.dependabot.models import EvidenceBundle

    assert EvidenceBundle(candidate=_candidate()).min_age_days == 0
