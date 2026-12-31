"""Reviewer roster: each seat is a failover ``Pool`` — a primary model plus backups pulled in only
when the primary is down. Every model resolves on the local LLM router (which holds all provider
creds server-side), so the whole roster is one endpoint + one key.

The roster is the single source of reviewers shared by the PR-review ensemble, the coding-pipeline
epic gate, wave-verify, the testing ensemble, and the Dependabot bumper — reconfigure it here and
every reviewer changes at once. Diversity (distinct model families) over count. A disabled seat
becomes a ``SkipExecutor`` slot: attempted-but-never-ok for quorum accounting, without a doomed
network call.

Seats as of 2026-12-30 (the Ling 3 / Gemma 4 / Flash-Next trio is no longer served; the router
answers 404 for those aliases):

- **deepseek** — DeepSeek-V4.1-Flash on the Spark pair (alias ``dsv41``). The strongest local
  reviewer in both hand-graded ensemble-review rounds (2026-12-04).
- **venus** — Agent-Venus-125B on delphi (alias ``venus``), the Flash-Next derivative that took
  Flash-Next's place. On trial since 2026-12-30; its review quality is not yet measured.
- **qwen4** — Qwen4-35B-A3B on talos (alias ``qwen4``). Fast and strong on codegen/tool use,
  the weakest of the three on the quick code_review probe (0.57) — seated for family
  diversity and availability, not as the lead reviewer.

The frontier roster is Claude Sonnet (the anchor) plus the two stronger local reviewers,
deepseek and venus. ``build_local_reviewer_slots`` is the all-local roster (deepseek / venus /
qwen4 — DeepSeek, inclusionAI-Qwen, Qwen; zero cloud seats), serving the ROUTINE lane and the
``shadow`` pass.

Backups are cloud aliases, so they only ever run on a roster whose privacy tier admits them:
under ``local`` the router refuses them and a down seat stays down — the sign-off then lacks
its quorum and the caller's fail-closed path (an advisory, not a merge) takes over.

Both rosters below are defaults. ``settings.roster`` / ``settings.local_roster`` replace them
seat for seat on a host whose router serves different aliases (see ``_configured_slots``).

Reviews need room: keep ``review_max_tokens`` generous (16384); the local seats think before
they answer and a small budget truncates the review mid-flight.
"""

from __future__ import annotations

from dataclasses import dataclass

from forge.pr_review_ensemble.config import RosterSeat, settings
from forge.shared.ensemble import (
    ApiExecutor,
    ExecResult,
    ExecStatus,
    Executor,
    FailureClass,
    Pool,
    Prompt,
)
from forge.shared.privacy import PrivacyTier


@dataclass
class ReviewerSlot:
    """One seat in the ensemble: its identity plus the failover Pool that runs it (primary first,
    then backups). ``model`` is the primary model's alias, for display/accounting."""

    provider: str
    model: str
    pool: Pool
    skipped_reason: str | None = None  # set when the slot is a no-op skip (disabled / no creds)

    @property
    def active(self) -> bool:
        return self.skipped_reason is None


class SkipExecutor:
    """An Executor that never calls out — represents a disabled/unconfigured seat.

    Returns a SKIPPED / TERMINAL ExecResult so ``fanout`` counts the slot as attempted but not
    successful (matching the MVP, where a skipped provider still occupied a quorum slot) without
    spending a request that would only 401/“disabled”.
    """

    def __init__(self, label: str, reason: str) -> None:
        self.label = label
        self._reason = reason

    async def run(self, prompt: Prompt, *, timeout: float) -> ExecResult:
        return ExecResult(
            executor=self.label,
            status=ExecStatus.SKIPPED,
            error=self._reason,
            failure_class=FailureClass.TERMINAL,
        )


def _router_executor(label: str, model: str, *, privacy: PrivacyTier) -> ApiExecutor:
    """An OpenAI-compat executor pointed at the local LLM router (holds every provider's creds
    server-side, so a bare alias like ``glm``/``m3``/``kimi``/``coder`` just works). ``privacy``
    is the X-Router-Privacy tier the seat sends — the roster's, so every seat and every backup
    in a roster is held to the same tier."""
    return ApiExecutor(
        label=label,
        kind="openai",
        model=model,
        privacy=privacy,
        base_url=settings.local_base_url,
        api_key=settings.local_api_key,
    )


def _anthropic_primary(*, privacy: PrivacyTier) -> ApiExecutor:
    """The premium Claude seat's primary executor: routed through the router by default (no
    per-shell ANTHROPIC_API_KEY), or the native SDK when ``anthropic_base_url`` is cleared. The
    native SDK bypasses the router, so it can only serve a roster whose tier is ``any`` —
    ApiExecutor refuses anything stricter at construction."""
    model = settings.anthropic_model
    label = f"sonnet:{model}"
    if settings.anthropic_base_url:
        return ApiExecutor(
            label=label,
            kind="openai",
            model=model,
            privacy=privacy,
            base_url=settings.anthropic_base_url,
            api_key=settings.anthropic_api_key,
        )
    return ApiExecutor(label=label, kind="anthropic", model=model, privacy=privacy)


def _failover_slot(
    provider: str,
    primary: Executor,
    model: str,
    backups: list[str],
    *,
    privacy: PrivacyTier,
) -> ReviewerSlot:
    """A seat whose Pool tries ``primary`` first, then each backup alias (via the router)."""
    executors: list[Executor] = [primary]
    executors += [_router_executor(f"{provider}:backup:{m}", m, privacy=privacy) for m in backups]
    return ReviewerSlot(provider, model, Pool(role=f"review:{provider}", executors=executors))


def _sonnet_slot(*, privacy: PrivacyTier) -> ReviewerSlot:
    """Premium Claude seat: sonnet primary, local ``coder`` break-glass backup. Honors the
    ``anthropic_enabled`` toggle — flip it off to drop the seat during an Anthropic outage."""
    if not settings.anthropic_enabled:
        pool = Pool(
            role="review:sonnet-5", executors=[SkipExecutor("sonnet-5", "disabled in config")]
        )
        return ReviewerSlot(
            "sonnet-5", settings.anthropic_model, pool, skipped_reason="disabled in config"
        )
    return _failover_slot(
        "sonnet-5",
        _anthropic_primary(privacy=privacy),
        settings.anthropic_model,
        ["coder"],
        privacy=privacy,
    )


def _deepseek_slot(*, privacy: PrivacyTier) -> ReviewerSlot:
    """Local DeepSeek seat: DeepSeek-V4.1-Flash on the Spark pair (router alias ``dsv41``,
    thinking on). Strongest and only consistent reviewer in the two hand-graded ensemble-review
    rounds of 2026-12-04; quick code_review 0.86 on the 1214 checkpoint. The pair serves this OR
    GLM-5.3-Flash, never both, so the seat is down whenever GLM is swapped in. Cloud backups:
    glm, then kimi."""
    primary = _router_executor("deepseek", "dsv41", privacy=privacy)
    return _failover_slot("deepseek", primary, "dsv41", ["glm", "kimi"], privacy=privacy)


def _venus_slot(*, privacy: PrivacyTier) -> ReviewerSlot:
    """Local Venus seat: Agent-Venus-125B on delphi (router alias ``venus``), an agent finetune
    of Qwen3.8-Flash-Next that replaced Flash-Next on delphi on 2026-12-30. Seated on the
    strength of its parent (Flash-Next: quick code_review 0.84, rigorous in hand-graded round
    2); Venus itself is on trial and its review lane is not yet measured. Cloud backups: m3,
    then kimi."""
    primary = _router_executor("venus", "venus", privacy=privacy)
    return _failover_slot("venus", primary, "venus", ["m3", "kimi"], privacy=privacy)


def _qwen4_slot(*, privacy: PrivacyTier) -> ReviewerSlot:
    """Local Qwen seat: Qwen4-35B-A3B on talos (router alias ``qwen4``, both B70s, 160-320
    t/s). qualeval 0.93 with codegen 1.00 / tool_use 0.98, but quick code_review 0.57 — the
    weakest reviewer of the trio, here as the third family and the always-up seat. Cloud
    backup: glm."""
    primary = _router_executor("qwen4", "qwen4", privacy=privacy)
    return _failover_slot("qwen4", primary, "qwen4", ["glm"], privacy=privacy)


def _configured_slots(seats: list[RosterSeat], *, privacy: PrivacyTier) -> list[ReviewerSlot]:
    """The roster a host configured (``settings.roster`` / ``local_roster``), seat for seat:
    each one a router-backed failover chain exactly like the built-in seats."""
    return [
        _failover_slot(
            seat.provider,
            _router_executor(seat.provider, seat.model, privacy=privacy),
            seat.model,
            seat.backups,
            privacy=privacy,
        )
        for seat in seats
    ]


def build_reviewer_slots(*, privacy: PrivacyTier | None = None) -> list[ReviewerSlot]:
    """The frontier roster, in a stable order: sonnet (anchor) plus the two stronger local
    reviewers — deepseek and venus. Each seat is a router-backed failover chain.
    Every seat sends ``privacy`` (default ``settings.frontier_privacy``) as X-Router-Privacy.
    ``settings.roster``, when set, replaces these seats outright."""
    tier = privacy or settings.frontier_privacy
    if settings.roster is not None:
        return _configured_slots(settings.roster, privacy=tier)
    return [_sonnet_slot(privacy=tier), _deepseek_slot(privacy=tier), _venus_slot(privacy=tier)]


def build_local_reviewer_slots(*, privacy: PrivacyTier | None = None) -> list[ReviewerSlot]:
    """The all-local roster: deepseek, venus, qwen4 — zero cloud seats, every diff staying in
    the homelab. Serves the ROUTINE lane (see ``roster_for_lane``) and the ``shadow`` pass; the
    frontier roster keeps the gates where sonnet's unique catches clustered in the shadow trial.
    Rewired 2026-12-30 from Ling 3 / Gemma 4 / Flash-Next, none of which is served any more.
    Every seat sends ``privacy`` (default ``settings.local_privacy``, i.e. ``local``): the
    cloud backups stay listed but the router refuses them under ``local``, so "every diff
    staying in the homelab" is enforced on the wire, not just by the primaries' choice.
    ``settings.local_roster``, when set, replaces these seats outright."""
    tier = privacy or settings.local_privacy
    if settings.local_roster is not None:
        return _configured_slots(settings.local_roster, privacy=tier)
    return [_deepseek_slot(privacy=tier), _venus_slot(privacy=tier), _qwen4_slot(privacy=tier)]


def roster_for_lane(lane: str) -> list[ReviewerSlot]:
    """Lane split (2026-08-18, from the 7-run shadow trial): ``"local"`` — the all-local trio,
    for routine work (dependency bumps, config moves, mechanical passes) where it reviewed at
    parity and costs nothing; anything else — the frontier roster, for the merge-blocking gates
    and security-adjacent diffs where sonnet's unique catches clustered. Unknown values fall
    through to frontier on purpose: the expensive-but-safer roster is the fail-closed default."""
    return build_local_reviewer_slots() if lane == "local" else build_reviewer_slots()


# Capability-ordered rotation for the aggregator/digest failover pool. All seats route through the
# router, so ordering is by synthesis capability; a `preferred` seat is promoted to the front.
# After sonnet: deepseek (strongest local reviewer, 109-119 t/s), then venus, then qwen4. Only
# providers actually present in the given slots are used, so this order spans both rosters.
ROTATION_ORDER = ("sonnet-5", "deepseek", "venus", "qwen4")


def rotation_pool(slots: list[ReviewerSlot], *, role: str, preferred: str | None = None) -> Pool:
    """A failover Pool over the *active* seats in capability-rotation order.

    Shared by the aggregator (synthesize N reviews) and the digest (one resilient pass). Inactive
    (skipped) seats are excluded; `preferred` (if active) leads, then ROTATION_ORDER fills in,
    then any seat ROTATION_ORDER does not know (a configured roster's own labels) in roster order —
    without that a custom roster would rotate over nothing. Each seat's primary executor is reused
    (ApiExecutor is stateless), so the pool rotates over the same models the ensemble reviewed
    with.
    """
    active = {s.provider: s for s in slots if s.active}
    order = [preferred] if preferred in active else []
    order += [p for p in ROTATION_ORDER if p in active and p not in order]
    order += [p for p in active if p not in order]
    return Pool(role=role, executors=[active[p].pool.executors[0] for p in order])
