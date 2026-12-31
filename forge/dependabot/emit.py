"""Advisory fallback: one Forge task per bump the loop refused to merge.

The task carries the policy/gate reason, the full rendered evidence, and the pushed branch so
a human (or the task worker) picks up exactly where the loop stopped. ``external_ref`` is keyed
on the durable (project, package, target-version) triple: re-running the bumper against the
same outdated dep skips instead of duplicating, and the same bump in two repos (two projects)
files two tasks. Rows filed before the project was part of the key (``deps:{package}:{target}``)
are still recognised within their own project.

:func:`reconcile_tasks` keeps the queue honest: a package has at most one Ready bump task per
project, and a task whose target the lockfile already reached is closed rather than left as a
no-op review.

Reachability demotion: when ``reachable`` is provably ``False`` the advisory task gets a
numerically higher priority (lowered priority) and a spec note — this signal can ONLY demote,
never promote or affect the auto-merge gate.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from forge.dependabot.branches import is_older, parse_version
from forge.dependabot.models import BumpCandidate, EvidenceBundle
from forge.dependabot.prompts import render_evidence
from forge.shared.automerge import slugify
from forge.shared.forge_emit import EmitSpec, EmitSummary
from forge.shared.task_store import get_task_store

# Demotion constants — "lower priority by 2" means numerically higher (6 → 8).
# Clamp to 1–9 (1 = highest priority, 9 = lowest in the batch sort).
_DEMOTE_DELTA = 2
_DEMOTE_MIN = 1
_DEMOTE_MAX = 9
_IMPORT_GRAPH_NOTE = (
    "⚠ vulnerable package not imported by this repo's code (import-graph heuristic) — deprioritized"
)


def _demote(priority: int, reachable: bool | None) -> tuple[int, str | None]:
    """Return (adjusted_priority, note_or_None) for demotion wiring.

    Only when *reachable* is provably ``False``: raise priority by 2, clamped.
    ``True`` or ``None`` leaves priority unchanged and returns no note.
    """
    if reachable is False:
        new_pri = min(_DEMOTE_MAX, max(_DEMOTE_MIN, priority + _DEMOTE_DELTA))
        if new_pri != priority:
            return new_pri, _IMPORT_GRAPH_NOTE
    return priority, None


_REF_PREFIX = "deps:"


def external_ref(candidate: BumpCandidate, project: str | None = None) -> str:
    """``deps:{project}:{package}:{target}``. The project scopes the key to one repo — emission
    dedups on external_ref across the WHOLE task store, so an unscoped key let one repo's
    filed bump silently swallow the same bump in every other repo."""
    scope = f"{slugify(project)}:" if project else ""
    return f"{_REF_PREFIX}{scope}{candidate.name.lower()}:{candidate.latest}"


def parse_ref(ref: str) -> tuple[str | None, str, str] | None:
    """(scope, package, target) from a ``deps:`` external_ref; scope is None for the legacy
    unscoped form. None when *ref* is not a bump ref."""
    if not ref.startswith(_REF_PREFIX):
        return None
    head, sep, target = ref[len(_REF_PREFIX) :].rpartition(":")
    if not sep or not head or not target:
        return None
    scope, sep, package = head.partition(":")
    if not sep:
        return None, head, target
    return scope, package, target


ReconcileMode = Literal["advisory", "branched", "merged"]


def reconcile_tasks(
    candidate: BumpCandidate,
    *,
    project: str | None,
    mode: ReconcileMode,
    log: Callable[[str], None] = print,
) -> bool:
    """Close this project's stale Ready bump tasks for the candidate's package.

    Only Ready rows are ever closed — In Progress and finished rows are left alone. A row is
    closed when its target is already satisfied by the lockfile (``<= candidate.current``, or
    ``<= candidate.latest`` once the bump has *merged*), or — when a newer advisory task is
    about to be filed — when its target is older than the new one. ``branched`` (gates passed,
    branch pushed, no task filed) closes only satisfied rows, so a pending review is never
    dropped without a replacement.

    Returns True when a task for this exact target already exists under the legacy unscoped
    ref, so the caller skips filing a duplicate. Best-effort: a store without the row query, or
    any store error, logs and returns False.
    """
    if not project:
        return False
    try:
        store = get_task_store()
        query = getattr(store, "rows_by_ref_prefix", None)
        if query is None:
            return False
        rows = query(project, _REF_PREFIX)
    except Exception as e:  # noqa: BLE001 — reconciliation must never fail the bump run
        log(f"warning: could not reconcile stale bump tasks in {project}: {e}")
        return False

    package = candidate.name.lower()
    scope = slugify(project)
    new_ref = external_ref(candidate, project)
    already_filed = False
    for row in rows:
        parsed = parse_ref(row["external_ref"])
        if parsed is None:
            continue
        row_scope, row_package, target = parsed
        if row_package != package or row_scope not in (None, scope):
            continue
        same_target = target == candidate.latest
        if same_target and mode != "merged":
            already_filed = already_filed or row_scope is None
            continue
        if row["status"] != "Ready" or parse_version(target) is None:
            continue
        if not is_older(candidate.current, target):
            note = f"Superseded: lockfile already at {candidate.current} >= {target}"
        elif mode == "merged" and not is_older(candidate.latest, target):
            note = f"Superseded: {candidate.name} {candidate.latest} merged to main by the bumper"
        elif mode == "advisory" and is_older(target, candidate.latest):
            note = f"Superseded by {new_ref} (triage: newer bump filed)"
        else:
            continue
        try:
            store.update_status(row["task"], "Done", notes=note)
        except Exception as e:  # noqa: BLE001
            log(f"warning: could not close stale bump task {row['task']!r}: {e}")
            continue
        log(f"closed stale bump task {row['task']!r}: {note}")
    return already_filed


def _title(candidate: BumpCandidate) -> str:
    # Comma-free (Forge Depends On cells split on commas).
    return f"Review dependency bump {candidate.name} {candidate.current} to {candidate.latest}"


def _content(
    candidate: BumpCandidate,
    evidence: EvidenceBundle | None,
    reason: str,
    branch: str | None,
    reachability_note: str | None = None,
) -> str:
    lines = [
        f"The dependabot bumper declined to auto-merge `{candidate.name} "
        f"{candidate.current} -> {candidate.latest}`.",
        "",
        f"**Reason:** {reason}",
    ]
    if reachability_note:
        lines += ["", f"**Note:** {reachability_note}"]
    if branch:
        lines += [
            "",
            f"**Branch:** `{branch}` (the bump is applied there — review and merge or discard)",
        ]
    if evidence is not None:
        lines += ["", render_evidence(evidence)]
    lines += ["", "---", "_Auto-proposed by `meta deps`. Review before merging._"]
    return "\n".join(lines)


def emit_advisory(
    candidate: BumpCandidate,
    evidence: EvidenceBundle | None,
    reason: str,
    *,
    project: str | None,
    branch: str | None,
    log: Callable[[str], None] = print,
    base_priority: int = 6,
) -> EmitSummary | None:
    """Emit the advisory task; silently a no-op when *project* is None (log-only runs).

    When *evidence* has ``reachable=False`` the task priority is lowered (numerically
    raised) by 2 and a reachability note is prepended — demote-only, never touches the
    auto-merge gate.
    """
    if not project:
        return None

    # One Ready bump task per package per project; an exact legacy-ref match is not re-filed.
    if reconcile_tasks(candidate, project=project, mode="advisory", log=log):
        log(f"skip (exists under legacy ref): {_title(candidate)}")
        return None

    # Apply reachability demotion.
    reachability_note: str | None = None
    pri = base_priority
    if evidence is not None and evidence.reachable is not None:
        pri, reachability_note = _demote(base_priority, evidence.reachable)

    spec = EmitSpec(
        title=_title(candidate),
        content=_content(candidate, evidence, reason, branch, reachability_note),
        external_ref=external_ref(candidate, project),
        priority=pri,
    )
    return get_task_store().emit([spec], project=project, status="Ready", log=log)
