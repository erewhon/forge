"""The task-store port — the pipeline's single seam onto its task backend.

The coding pipeline and the task worker read, emit, and update tasks through one
``TaskStore`` Protocol, so the backend is swappable without touching any orchestration
logic. ``ForgeTaskStore`` (the default) delegates to the existing Nous-backed functions
unchanged; a ``GitHubTaskStore`` (issues) is the planned second adapter for running the
harness at work. ``get_task_store()`` selects one by config (env ``TASK_STORE_BACKEND``).

The surface is small and closed — eight operations cover every Forge touch the harness
makes:

    write:  emit, update_status
    read:   find_task, next_ready, get_spec, worker_gate, list_rows, in_progress_titles,
            queue

Layering note: this module lives in ``forge.shared`` because both the pipeline and the
worker depend on it, but ``ForgeTaskStore`` is *definitionally* the Nous adapter, so it
does function-local imports of the concrete Forge implementation
(``task_worker.nous_client``, ``shared.forge_emit``, ``nous_mcp``, and the tested
``waves`` row normalizer). That lazy-import style is the house pattern those same modules
already use to keep heavy/cross deps off the import path — and here it also guarantees
there is no import cycle with the packages that consume the port. ``TaskInfo``, ``LeafRow``,
``EmitSpec``, and ``EmitSummary`` appear only in type hints (resolved lazily under
``from __future__ import annotations``).

The Nous stack itself is an optional extra (``forge[nous]``): ``get_task_store()`` fails
fast with an install hint when the forge backend is selected without it, so a GitHub-backed
deployment never needs ``nous_mcp`` on the import path.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from forge.coding_pipeline.models import LeafRow
    from forge.queue.models import QueueRow
    from forge.shared.forge_emit import EmitSpec, EmitSummary
    from forge.task_worker.models import TaskInfo


class TaskStoreSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TASK_STORE_")

    # "forge" (Nous, the default) or "github" (issues — the work-deployable adapter).
    backend: str = "forge"


settings = TaskStoreSettings()


@runtime_checkable
class TaskStore(Protocol):
    """One task backend. Adapters (Forge today, GitHub issues next) implement this."""

    # --- write ---------------------------------------------------------------

    def emit(
        self,
        specs: list[EmitSpec],
        *,
        project: str,
        status: str = "Spec Needed",
        execution_mode: str = "Manual",
        phase: str = "Polish",
        priority: int = 6,
        dry_run: bool = False,
        max_per_run: int | None = None,
        log: Callable[[str], None] | None = None,
    ) -> EmitSummary:
        """Create a batch of tasks, deduped idempotently by each spec's external_ref."""
        ...

    def update_status(
        self, task: str, status: str, notes: str = "", execution_mode: str | None = None
    ) -> None:
        """Set a task's status (and optionally its autonomy mode), appending notes."""
        ...

    # --- read: point ---------------------------------------------------------

    def find_task(self, name: str) -> TaskInfo | None:
        """Resolve a named task (any status) to a ``TaskInfo``, or None if absent."""
        ...

    def next_ready(self, projects: list[str]) -> TaskInfo | None:
        """The highest-priority worker-ready task within ``projects`` (empty = all)."""
        ...

    def get_spec(self, name: str) -> str:
        """The task's full spec as markdown (metadata header + page body)."""
        ...

    def worker_gate(self, name: str) -> str:
        """'' if the task may be worked (Ready AND Auto AND unblocked), else the reason."""
        ...

    # --- read: bulk ----------------------------------------------------------

    def list_rows(
        self, project: str, *, feature: str | None = None, include_done: bool = True
    ) -> list[LeafRow]:
        """All task rows for a project as ``LeafRow``s, blocked-state resolved."""
        ...

    def in_progress_titles(self, ref_prefix: str) -> list[str]:
        """Titles of In Progress tasks whose external_ref starts with ``ref_prefix``."""
        ...

    def queue(self, *, project: str | None = None) -> list[QueueRow]:
        """Every non-done task (``project`` narrows; None = all projects the store holds),
        with autonomy mode and blocked state resolved. Single-project backends (GitHub,
        git-bug) hold exactly one project and return [] when asked about another."""
        ...


class ForgeTaskStore:
    """The default backend: delegates to the Nous-backed implementation unchanged.

    Every method forwards to the existing free function (``task_worker.nous_client`` /
    ``shared.forge_emit`` / the ``waves`` normalizer), so behavior is identical to the
    pre-port pipeline and tests that patch those source functions keep working.
    """

    def emit(
        self,
        specs: list[EmitSpec],
        *,
        project: str,
        status: str = "Spec Needed",
        execution_mode: str = "Manual",
        phase: str = "Polish",
        priority: int = 6,
        dry_run: bool = False,
        max_per_run: int | None = None,
        log: Callable[[str], None] | None = None,
    ) -> EmitSummary:
        from forge.shared.forge_emit import emit_tasks

        return emit_tasks(
            specs,
            project=project,
            status=status,
            execution_mode=execution_mode,
            phase=phase,
            priority=priority,
            dry_run=dry_run,
            max_per_run=max_per_run,
            log=log,
        )

    def update_status(
        self, task: str, status: str, notes: str = "", execution_mode: str | None = None
    ) -> None:
        from forge.task_worker.nous_client import update_task_status

        update_task_status(task, status, notes=notes, execution_mode=execution_mode)

    def find_task(self, name: str) -> TaskInfo | None:
        from forge.task_worker.nous_client import find_task

        return find_task(name)

    def next_ready(self, projects: list[str]) -> TaskInfo | None:
        from forge.task_worker.nous_client import find_next_task

        return find_next_task(projects)

    def get_spec(self, name: str) -> str:
        from forge.task_worker.nous_client import get_task_spec

        return get_task_spec(name)

    def worker_gate(self, name: str) -> str:
        from forge.task_worker.nous_client import check_worker_gate

        return check_worker_gate(name)

    def list_rows(
        self, project: str, *, feature: str | None = None, include_done: bool = True
    ) -> list[LeafRow]:
        # Reuses the tested ``waves`` normalizer (null-as-manual, blocked resolution) so
        # there is exactly one row-building path across the pipeline.
        from forge.coding_pipeline.waves import _rows_from_raw
        from forge.task_worker.nous_client import _read_db_content, require_nous

        require_nous()
        from nous_mcp.workflow import _query_tasks

        db_content = _read_db_content()
        raw_rows = _query_tasks(
            db_content, project=project, feature=feature, include_done=include_done, limit=None
        )
        return _rows_from_raw(raw_rows, db_content)

    def in_progress_titles(self, ref_prefix: str) -> list[str]:
        from forge.task_worker.nous_client import _read_db_content, require_nous

        require_nous()
        from nous_mcp.workflow import _query_tasks

        rows = _query_tasks(_read_db_content(), status="In Progress", limit=None)
        return [
            str(r.get("task", ""))
            for r in rows
            if str(r.get("task", "")).strip()
            and str(r.get("external_ref", "") or "").startswith(ref_prefix)
        ]

    def rows_by_ref_prefix(self, project: str, ref_prefix: str) -> list[dict[str, str]]:
        """Rows of *project* (any status) whose external_ref starts with *ref_prefix*, as
        ``{"task", "status", "external_ref"}``. Not part of the ``TaskStore`` protocol: it
        exists for reconcilers (the dependency bumper superseding its own stale tasks), which
        probe for it and skip on backends that lack it."""
        from forge.task_worker.nous_client import _read_db_content, require_nous

        require_nous()
        from nous_mcp.workflow import _query_tasks

        rows = _query_tasks(_read_db_content(), project=project, include_done=True, limit=None)
        return [
            {
                "task": str(r.get("task", "")).strip(),
                "status": str(r.get("status", "") or ""),
                "external_ref": ref,
            }
            for r in rows
            if str(r.get("task", "")).strip()
            and (ref := str(r.get("external_ref", "") or "").strip()).startswith(ref_prefix)
        ]

    def queue(self, *, project: str | None = None) -> list[QueueRow]:
        # One cross-project query; blocked resolution matches list_rows exactly. Row
        # normalization mirrors waves._row_from_raw (null-as-manual, bad priority → 99)
        # but keeps project/feature/model_tier, which LeafRow deliberately drops.
        from forge.queue.models import QueueRow
        from forge.task_worker.nous_client import _read_db_content, require_nous

        require_nous()
        from nous_mcp.workflow import _is_task_blocked, _query_tasks

        db_content = _read_db_content()
        raw_rows = _query_tasks(db_content, project=project, include_done=False, limit=None)
        rows: list[QueueRow] = []
        for raw in raw_rows:
            task = str(raw.get("task", "")).strip()
            if not task:
                continue
            blocked, blocking = _is_task_blocked(raw, db_content)
            try:
                priority = int(raw.get("priority", 99))
            except (TypeError, ValueError):
                priority = 99
            rows.append(
                QueueRow(
                    project=str(raw.get("project", "") or ""),
                    task=task,
                    status=str(raw.get("status", "") or ""),
                    execution_mode=str(raw.get("execution_mode") or "Manual"),
                    priority=priority,
                    blocked=blocked,
                    blocked_by=list(blocking),
                    feature=str(raw.get("feature", "") or ""),
                    model_tier=str(raw.get("model_tier", "") or ""),
                )
            )
        return rows


def get_task_store() -> TaskStore:
    """The configured task backend. ``forge`` (default) today; ``github`` is the planned
    work-deployable adapter. Unknown values fail loudly rather than silently defaulting."""
    backend = settings.backend.strip().lower()
    if backend == "forge":
        # ForgeTaskStore is definitionally the Nous adapter, and nous_mcp ships in the
        # optional ``forge[nous]`` extra — fail at selection time with the install hint
        # rather than deep inside the first store call.
        from forge.task_worker.nous_client import require_nous

        require_nous()
        return ForgeTaskStore()
    if backend == "github":
        from forge.shared.github_task_store import GitHubTaskStore

        return GitHubTaskStore()
    if backend == "git-bug":
        from forge.shared.git_bug_task_store import GitBugTaskStore

        return GitBugTaskStore()
    raise ValueError(
        f"unknown TASK_STORE_BACKEND {settings.backend!r} (known: 'forge', 'github', 'git-bug')"
    )
