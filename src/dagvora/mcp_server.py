import argparse
import asyncio
import importlib
import json
import logging
import os
import secrets
import shlex
import shutil
import signal
import sqlite3
import sys
import threading
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, BinaryIO, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from .claude_cli import (
    ClaudeCLIExecutor,
    ClaudeCLIPlannerBackend,
    scan_repo_context,
)
from .cli import (
    _DEFAULT_CODEX_MODEL,
    _MAX_AGENT_TURNS,
    _AnthropicExecutor,
    _check_event_log,
    _describe_version,
    _find_repo,
    _git,
    _prepare_event_log,
)
from .exceptions import DagvoraError
from .graph import TaskGraph
from .mcp_http import (
    DEFAULT_HOST,
    DEFAULT_PATH,
    DEFAULT_PORT,
    Calls,
    StreamableHTTPServer,
    check_auth_token,
    endpoint_url,
    is_loopback,
    normalize_host,
    normalize_path,
)
from .mcp_protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LEGACY_PROTOCOL_VERSIONS,
    METHOD_NOT_FOUND,
    MODERN_PROTOCOL_VERSION,
    PARSE_ERROR,
    PROTOCOL_VERSION_KEY,
    PROTOCOL_VERSIONS,
    SERVER_INFO_KEY,
    SERVER_NAME,
    SERVER_VERSION,
    encode,
    error_response,
    unsupported_version,
)
from .models import TaskSpec
from .observability import RunTelemetry, render_run_tree
from .persistence import (
    ProposalOutcomeEvent,
    RunEvent,
    RunFinishedEvent,
    SQLiteEventStore,
    TaskDispatchedEvent,
    _advance,
    replay_events,
)
from .planner import (
    NO_USAGE,
    AnthropicPlannerBackend,
    DAGPlanner,
    PlannerBackend,
    PlanResult,
)
from .proposals import AddTaskProposal
from .scheduler import Executor, Scheduler, SchedulerConfig
from .state import ExecutionState, TaskState
from .worker import AgentUsage, AnthropicAgentBackend
from .worktree import (
    MergeConflictError,
    TaskWorktree,
    WorktreeError,
    WorktreeManager,
)

_logger = logging.getLogger(__name__)

# offered to a client whose initialize asks for anything else. never the modern
# version, which such a client cannot speak, and not the newest legacy one, which a
# client from between the two may refuse
_FALLBACK_PROTOCOL_VERSION = "2025-03-26"

# results that must say how long they stay fresh. they are the same for everyone and
# change only when dagvora is updated
_CACHEABLE_METHODS = frozenset({"server/discover", "tools/list"})
_CACHE_TTL_MS = 300_000

_INSTRUCTIONS = """\
Dagvora splits a coding goal into a DAG of tasks and has coding agents carry them \
out in parallel, each in its own git worktree. Call dagvora_plan to see and check \
the plan, then dagvora_resume with its run_id and db_path to carry it out. Call \
dagvora_run to do both at once. Every run is stored in an event log, so one that \
stopped, failed, or was cancelled continues with dagvora_resume; dagvora_inspect \
finds its run_id."""

# a run can take hours, while codex gives up on a tool after a minute and claude
# code after half an hour without an answer
_TOOL_TIMEOUT_S = 7200
# where the printed configuration has clients look for the bearer token
_TOKEN_VARIABLE = "DAGVORA_MCP_TOKEN"


class MCPServerError(DagvoraError):
    pass


class _RPCError(Exception):
    # answered as a json-rpc error, unlike a tool that ran and failed
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


# tool arguments: these validate a call and also produce its input schema


class _Arguments(BaseModel):
    # an unknown name is refused, so a misspelled option is not silently ignored
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class _BackendArguments(_Arguments):
    repo: str = Field(
        min_length=1,
        description="Absolute path of the git repository, or of a directory in it. "
        "It needs at least one commit.",
    )
    backend: Literal["claude-cli", "codex-cli", "anthropic"] = Field(
        "claude-cli",
        description="Who plans and codes: the claude command, the codex command, or "
        "the Anthropic API, which needs ANTHROPIC_API_KEY.",
    )
    model: str | None = Field(
        None,
        description="Model name for the backend. Default: sonnet, "
        f"{_DEFAULT_CODEX_MODEL} with codex-cli, or claude-sonnet-5-6 with anthropic.",
    )
    effort: str | None = Field(
        None,
        description="Reasoning effort, such as low, medium, or high. Not for the "
        "anthropic backend.",
    )

    @property
    def model_for_planning(self) -> str | None:
        return self.model


class _WorkerArguments(_BackendArguments):
    permission_mode: Literal[
        "acceptEdits", "auto", "bypassPermissions", "dontAsk"
    ] = Field(
        "acceptEdits",
        description="What workers may do without asking; claude-cli only.",
    )
    sandbox: Literal["read-only", "workspace-write", "danger-full-access"] = Field(
        "workspace-write", description="Sandbox for workers; codex-cli only."
    )
    verify_command: str | list[str] | None = Field(
        None,
        description="Check that must succeed in a task's worktree before its work is "
        "committed, such as 'pytest -q'. Run without a shell, for at most 120 "
        "seconds.",
    )
    concurrency: int = Field(4, ge=1, description="Tasks running at once.")
    retries: int = Field(
        1, ge=0, description="Extra attempts for a task that fails."
    )
    timeout_s: float = Field(
        600.0,
        gt=0,
        description="Seconds for one attempt at a task, and for each planner reply.",
    )
    max_budget_usd: float | None = Field(
        None,
        gt=0,
        description="Start no more tasks once workers have cost more than this in "
        "this call. Planning is not counted.",
    )
    merge_branch: str | None = Field(
        None,
        min_length=1,
        description="Existing branch to merge the work into, only if every task "
        "completes. Omit to leave the work on one branch per task.",
    )
    keep_worktrees: bool = Field(
        False, description="Keep each task's worktree, also after a failure."
    )

    @field_validator("verify_command")
    @classmethod
    def _split_command(cls, value: str | list[str] | None) -> list[str] | None:
        if value is None:
            return None
        command = shlex.split(value) if isinstance(value, str) else value
        if not command:
            raise ValueError("the command is empty")
        return command


_GOAL = Field(
    pattern=r"\S",
    description="What to do, in plain words. Give the context and constraints that "
    "the planner and the workers need, since they cannot ask.",
)
_NEW_DB_PATH = Field(
    None,
    min_length=1,
    description="Absolute path of the event log. Default: .dagvora/runs.db in the "
    "repository.",
)
_MAX_REPAIRS = Field(
    3, ge=0, description="Times the planner may correct a rejected plan."
)
_DB_PATH = Field(
    min_length=1,
    description="Absolute path of the event log, as returned in db_path.",
)
_RUN_ID = Field(min_length=1, description="The run, as returned in run_id.")


class PlanArguments(_BackendArguments):
    goal: str = _GOAL
    max_repairs: int = _MAX_REPAIRS
    db_path: str | None = _NEW_DB_PATH
    timeout_s: float = Field(
        300.0, gt=0, description="Seconds for each planner reply."
    )


class RunArguments(_WorkerArguments):
    goal: str = _GOAL
    planner_model: str | None = Field(
        None, description="Model for planning only. Default: the same as model."
    )
    max_repairs: int = _MAX_REPAIRS
    db_path: str | None = _NEW_DB_PATH

    @property
    def model_for_planning(self) -> str | None:
        return self.planner_model or self.model


class ResumeArguments(_WorkerArguments):
    db_path: str = _DB_PATH
    run_id: str = _RUN_ID


class InspectArguments(_Arguments):
    db_path: str = _DB_PATH
    run_id: str | None = Field(
        None, min_length=1, description="Omit to list the runs in the log."
    )


class RollbackArguments(_Arguments):
    db_path: str = _DB_PATH
    run_id: str = _RUN_ID
    target_version: int = Field(
        ge=0,
        description="Graph version to return to, from graph_versions in "
        "dagvora_inspect. Version 0 is the graph before any change, so it has no "
        "tasks when the run was planned by dagvora.",
    )


def _input_schema(arguments: type[_Arguments]) -> dict[str, Any]:
    # pydantic's titles repeat the names, and a null default says no more than
    # leaving the option out of required does
    schema = arguments.model_json_schema()
    properties: dict[str, Any] = {}
    for name, field in schema["properties"].items():
        field = {key: value for key, value in field.items() if key != "title"}
        if "default" in field and field["default"] is None:
            del field["default"]
            options = [
                option for option in field.pop("anyOf") if option != {"type": "null"}
            ]
            field = {
                **(options[0] if len(options) == 1 else {"anyOf": options}),
                **field,
            }
        properties[name] = field
    return {
        "type": "object",
        "properties": properties,
        "required": schema["required"],
        "additionalProperties": False,
    }


# backends


class WorkerExecutor(Executor, Protocol):
    # what CodingAgentExecutor offers, plus a total over every attempt
    @property
    def branches(self) -> dict[str, str]:
        ...

    async def sync_completed_branches(self, completed_task_ids: Iterable[str]) -> Any:
        ...

    def total_usage(self) -> AgentUsage:
        ...


class BackendFactory(Protocol):
    # both are called before anything is stored or spent, so a backend that cannot
    # work should raise here
    def create_planner(
        self, arguments: PlanArguments | RunArguments, repo: Path
    ) -> PlannerBackend:
        ...

    def create_executor(
        self,
        arguments: RunArguments | ResumeArguments,
        worktrees: WorktreeManager,
        graph: TaskGraph,
        base_ref: str,
    ) -> WorkerExecutor:
        ...


class DefaultBackendFactory:
    def create_planner(
        self, arguments: PlanArguments | RunArguments, repo: Path
    ) -> PlannerBackend:
        model = arguments.model_for_planning
        if arguments.backend == "anthropic":
            _check_anthropic(arguments)
            chosen = {"model": model} if model else {}
            return AnthropicPlannerBackend(timeout_s=arguments.timeout_s, **chosen)
        options: dict[str, Any] = {
            "effort": arguments.effort,
            "timeout_s": arguments.timeout_s,
            "cwd": repo,
        }
        if arguments.backend == "codex-cli":
            return _load_codex().CodexCLIPlannerBackend(
                model=model or _DEFAULT_CODEX_MODEL, **options
            )
        return ClaudeCLIPlannerBackend(model=model or "sonnet", **options)

    def create_executor(
        self,
        arguments: RunArguments | ResumeArguments,
        worktrees: WorktreeManager,
        graph: TaskGraph,
        base_ref: str,
    ) -> WorkerExecutor:
        options: dict[str, Any] = {
            "base_ref": base_ref,
            "verify_command": arguments.verify_command,
            "keep_worktrees": arguments.keep_worktrees,
        }
        if arguments.backend == "anthropic":
            _check_anthropic(arguments)
            chosen = {"model": arguments.model} if arguments.model else {}
            backend = AnthropicAgentBackend(timeout_s=arguments.timeout_s, **chosen)
            return _AnthropicExecutor(
                worktrees, backend, graph, max_turns=_MAX_AGENT_TURNS, **options
            )
        options["effort"] = arguments.effort
        options["task_timeout_s"] = arguments.timeout_s
        if arguments.backend == "codex-cli":
            return _load_codex().CodexCLIExecutor(
                worktrees,
                graph,
                model=arguments.model or _DEFAULT_CODEX_MODEL,
                sandbox=arguments.sandbox,
                **options,
            )
        return ClaudeCLIExecutor(
            worktrees,
            graph,
            model=arguments.model or "sonnet",
            permission_mode=arguments.permission_mode,
            **options,
        )


def _check_anthropic(arguments: _BackendArguments) -> None:
    if arguments.effort is not None:
        raise MCPServerError("effort does not work with the anthropic backend")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise MCPServerError(
            "the anthropic backend needs ANTHROPIC_API_KEY in the server's environment"
        )


def _load_codex() -> ModuleType:
    # imported only when asked for, so the server works without it
    name = f"{__package__}.codex_cli"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise MCPServerError(
            "the codex-cli backend is not installed: this version of dagvora has no "
            f"{name}"
        ) from None


# tool results


class _NoExecutor:
    # for a scheduler that only plans or rolls back
    async def execute(self, spec: TaskSpec) -> None:
        raise MCPServerError(f"task {spec.id} was started without an executor")


def _describe_error(error: Exception) -> dict[str, Any]:
    described: dict[str, Any] = {"type": type(error).__name__, "message": str(error)}
    if isinstance(error, MergeConflictError):
        described["task_id"] = error.task_id
        described["conflicted_files"] = list(error.conflicted_files)
    return described


def _describe_graph(graph: TaskGraph) -> dict[str, Any]:
    prerequisites = {
        task_id: sorted(graph.dependencies[task_id]) for task_id in graph.tasks
    }
    return {
        "tasks": [
            {
                "id": spec.id,
                "title": spec.title,
                "description": spec.description,
                "prerequisites": prerequisites[spec.id],
            }
            for spec in graph.tasks.values()
        ],
        # each edge is [prerequisite id, dependent id]
        "edges": [
            [prerequisite_id, task_id]
            for task_id, prerequisite_ids in prerequisites.items()
            for prerequisite_id in prerequisite_ids
        ],
    }


def _describe_proposals(events: Iterable[RunEvent]) -> list[dict[str, Any]]:
    described = []
    for event in events:
        if not isinstance(event, ProposalOutcomeEvent):
            continue
        proposal = event.proposal
        if isinstance(proposal, AddTaskProposal):
            change = f"add task {proposal.task.id}"
            if proposal.prerequisites:
                change += f" after {', '.join(proposal.prerequisites)}"
        else:
            change = f"add edge {proposal.prerequisite_id} -> {proposal.dependent_id}"
        described.append(
            {
                "proposed_by": proposal.proposed_by,
                "change": change,
                "applied": event.applied,
                "reason": event.reason,
            }
        )
    return described


def _usage(*usages: Any) -> dict[str, Any]:
    return {
        "input_tokens": sum(usage.input_tokens for usage in usages),
        "output_tokens": sum(usage.output_tokens for usage in usages),
        "cost_usd": sum(usage.cost_usd for usage in usages),
    }


def _render(
    graph: TaskGraph,
    state: ExecutionState,
    events: Iterable[RunEvent],
    usage: Mapping[str, Any] | None = None,
) -> str:
    telemetry = RunTelemetry.from_events(events)
    if usage is not None:
        telemetry.attach_usage(**usage)
    return render_run_tree(graph, state, telemetry)


def _ids_in(state: ExecutionState, *states: TaskState) -> list[str]:
    return sorted(task_id for each in states for task_id in state.ids_in(each))


def _all_completed(state: ExecutionState) -> bool:
    return all(
        task_state is TaskState.COMPLETED for task_state in state.snapshot().values()
    )


def _run_status(
    events: Sequence[RunEvent], state: ExecutionState, *, active: bool
) -> str:
    if active:
        return "running"
    if isinstance(events[-1], RunFinishedEvent):
        return "completed" if _all_completed(state) else "partial"
    if any(isinstance(event, TaskDispatchedEvent) for event in events):
        # crashed, cancelled, or still going in another process: the log looks the
        # same
        return "unfinished"
    return "planned"


def _path(text: str) -> Path:
    return Path(text).expanduser()


def _open_repo(path: str, merge_branch: str | None = None) -> Path:
    return _find_repo(argparse.Namespace(repo=_path(path), merge=merge_branch))


def _new_event_log(path: str | None, repo: Path) -> Path:
    return _prepare_event_log(_path(path) if path else None, repo).resolve()


def _existing_event_log(path: str) -> Path:
    _check_event_log(_path(path))
    return _path(path).resolve()


def _load_run(store: SQLiteEventStore, db_path: Path, run_id: str) -> list[RunEvent]:
    events = store.load(run_id)
    if not events:
        raise MCPServerError(f"no run {run_id} in {db_path}")
    return events


def _repo_warnings(arguments: _BackendArguments, repo: Path) -> list[str]:
    warnings = []
    if arguments.backend == "claude-cli" and os.environ.get("ANTHROPIC_API_KEY"):
        warnings.append(
            "ANTHROPIC_API_KEY is set, so claude may bill it instead of your Claude "
            "subscription"
        )
    if _git(repo, "status", "--porcelain"):
        warnings.append(
            "uncommitted changes are not visible to workers, which start from HEAD"
        )
    return warnings


def _plan_error(plan: PlanResult) -> dict[str, Any]:
    reasons = "; ".join(plan.history[-1].errors)
    return {
        "type": "PlannerError",
        "message": f"planning failed after {plan.attempts} attempt(s): {reasons}",
    }


class _Job:
    # one call of dagvora_run or dagvora_resume
    def __init__(
        self,
        arguments: RunArguments | ResumeArguments,
        factory: BackendFactory,
        repo: Path,
        run_id: str,
    ) -> None:
        self.arguments = arguments
        self.repo = repo
        self.run_id = run_id
        self.graph = TaskGraph()
        # fixed now, so a commit made during the run does not give later tasks a
        # different starting point
        self.base_sha = _git(repo, "rev-parse", "--verify", "HEAD^{commit}")
        self.worktrees = WorktreeManager(repo, run_id=run_id)
        self.executor = factory.create_executor(
            arguments, self.worktrees, self.graph, self.base_sha
        )
        self.warnings = _repo_warnings(arguments, repo)
        self.planner_usage = NO_USAGE
        self.merged: list[dict[str, str]] = []

    @property
    def config(self) -> SchedulerConfig:
        arguments = self.arguments
        limit = arguments.max_budget_usd
        return SchedulerConfig(
            max_concurrency=arguments.concurrency,
            task_timeout_s=arguments.timeout_s,
            max_retries=arguments.retries,
            max_cost_usd=limit,
            cost_provider=(
                None
                if limit is None
                else lambda: self.executor.total_usage().cost_usd
            ),
        )

    async def finish(
        self, scheduler: Scheduler, store: SQLiteEventStore, db_path: Path
    ) -> dict[str, Any]:
        summary = await scheduler.run()
        clean = not (summary.failed or summary.blocked or summary.budget_exhausted)
        error: Exception | None = None
        if clean:
            error = await self.merge(scheduler.state)
        else:
            if summary.budget_exhausted:
                self.warnings.append(
                    "the budget ran out; dagvora_resume starts with a new one"
                )
            if self.arguments.merge_branch is not None:
                self.warnings.append(
                    f"nothing was merged into {self.arguments.merge_branch}, because "
                    "not every task completed; dagvora_resume tries the rest again"
                )
        return await self.report(
            scheduler,
            store,
            db_path,
            status="completed" if clean else "partial",
            budget_exhausted=summary.budget_exhausted,
            duration_s=summary.duration_s,
            error=error and _describe_error(error),
        )

    async def merge(self, state: ExecutionState) -> WorktreeError | None:
        target = self.arguments.merge_branch
        if target is None:
            return None
        # also finds the work of an earlier process
        await self.executor.sync_completed_branches(_ids_in(state, TaskState.COMPLETED))
        branches = self.executor.branches
        head = _git(self.repo, "rev-parse", f"refs/heads/{target}")
        for task_id in self.graph.topological_sort():
            if task_id not in branches:
                self.warnings.append(f"{task_id} has no branch to merge")
                continue
            # merging needs only the branch, not the worktree it came from
            source = TaskWorktree(task_id, self.repo, branches[task_id], self.base_sha)
            try:
                merged = await self.worktrees.merge_to_branch(source, target)
            except WorktreeError as error:
                self.warnings.append(
                    f"merging stopped at {task_id}; resolve that, then dagvora_resume "
                    "with merge_branch merges the rest without running a task again"
                )
                return error
            if merged != head:
                self.merged.append({"task_id": task_id, "commit": merged})
            head = merged
        return None

    async def report(
        self,
        scheduler: Scheduler,
        store: SQLiteEventStore,
        db_path: Path,
        *,
        status: str,
        budget_exhausted: bool = False,
        duration_s: float = 0.0,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state, events = scheduler.state, store.load(self.run_id)
        completed = _ids_in(state, TaskState.COMPLETED)
        await self.executor.sync_completed_branches(completed)
        branches = self.executor.branches
        tasks = RunTelemetry.from_events(events).tasks
        usage = _usage(self.planner_usage, self.executor.total_usage())
        payload: dict[str, Any] = {
            # a failed plan is not stored, so there is no run to refer to
            "run_id": self.run_id if events else None,
            "db_path": str(db_path),
            "repo": str(self.repo),
            "status": status,
            "completed": completed,
            "failed": _ids_in(state, TaskState.FAILED),
            "blocked": _ids_in(state, TaskState.PENDING, TaskState.READY),
            "timed_out": sorted(
                task_id for task_id, task in tasks.items() if task.timed_out
            ),
            "task_errors": {
                task_id: tasks[task_id].error
                for task_id in _ids_in(state, TaskState.FAILED)
            },
            "budget_exhausted": budget_exhausted,
            "graph_version": scheduler.graph_version,
            "proposals": _describe_proposals(events),
            "branches": {
                task_id: branches[task_id]
                for task_id in completed
                if task_id in branches
            },
            "merged_commits": self.merged,
            "duration_s": duration_s,
            "usage": usage,
            "tree": _render(scheduler.graph, state, events, usage),
            "warnings": self.warnings,
        }
        if error is not None:
            payload["error"] = error
        return payload


_Handler = Callable[[Any], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class _Tool:
    name: str
    description: str
    arguments: type[_Arguments]
    handler: _Handler
    read_only: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": _input_schema(self.arguments),
            "annotations": {"readOnlyHint": self.read_only},
        }


class DagvoraMCPServer:
    def __init__(self, *, backend_factory: BackendFactory | None = None) -> None:
        self._factory = backend_factory or DefaultBackendFactory()
        # stdio has one client
        self._calls = Calls()
        # two schedulers must not work on one run
        self._active_runs: set[tuple[Path, str]] = set()
        tools = (
            _Tool(
                "dagvora_plan",
                "Break a coding goal into a DAG of tasks and store it as a run, "
                "without changing any code. Use this first when the goal is large, "
                "costly, or unclear, or when someone should check the tasks before "
                "agents start: read the returned tasks and edges, then call "
                "dagvora_resume with the returned db_path and run_id to carry them "
                "out. If the plan is wrong, call this again with a clearer goal. For "
                "a goal that needs no check, call dagvora_run instead. Takes a "
                "minute or so and costs one or a few model calls.",
                PlanArguments,
                self._plan,
            ),
            _Tool(
                "dagvora_run",
                "Plan a coding goal and carry it out in one call: coding agents do "
                "the tasks in parallel, each in its own git worktree, starting from "
                "HEAD. Use this when nobody needs to check the plan first; otherwise "
                "use dagvora_plan. It returns when all work has settled, which can "
                "take from minutes to hours, and it costs model usage for every "
                "task. Work ends up on one branch per task, or in merge_branch if "
                "you set it and every task completes. When status is partial, read "
                "task_errors and call dagvora_resume; do not run the goal again. If "
                "the call is cancelled or times out, find the run_id with "
                "dagvora_inspect and resume it.",
                RunArguments,
                self._run,
            ),
            _Tool(
                "dagvora_resume",
                "Carry out or continue a stored run: one that was only planned by "
                "dagvora_plan, was interrupted, or ended with failed tasks, which "
                "get new attempts. Completed tasks are never run again. Also merges "
                "a finished run that was not merged yet, when merge_branch is set. "
                "Options are not remembered from the earlier call, so pass "
                "verify_command and the others again. Returns the same result as "
                "dagvora_run, with usage and duration for this call only.",
                ResumeArguments,
                self._resume,
            ),
            _Tool(
                "dagvora_inspect",
                "Look at an event log without changing anything. Without run_id, "
                "list its runs, oldest first. With run_id, show that run's tasks, "
                "their states and errors, its graph versions, and its rejected "
                "proposals. Costs nothing and works while a run is in progress. The "
                "log is .dagvora/runs.db in the repository unless another db_path "
                "was chosen.",
                InspectArguments,
                self._inspect,
                read_only=True,
            ),
            _Tool(
                "dagvora_rollback",
                "Return the task graph of a stored run that is not in progress to an "
                "earlier version, for example to drop tasks that a worker added. "
                "Only the graph changes, never code. It is refused, with nothing "
                "changed, if a task that would be removed or altered has already "
                "started. The rollback is itself a new version, so it can be undone. "
                "Call dagvora_resume afterwards to continue the run.",
                RollbackArguments,
                self._rollback,
            ),
        )
        self._tools = {tool.name: tool for tool in tools}

    # json-rpc

    async def serve_http(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        path: str = DEFAULT_PATH,
        *,
        allowed_origins: Iterable[str] = (),
        allowed_hosts: Iterable[str] = (),
        auth_token: str | None = None,
        on_start: Callable[[StreamableHTTPServer], None] | None = None,
    ) -> None:
        # runs until cancelled, which cancels the calls, whose runs can then be resumed
        async with StreamableHTTPServer(
            self,
            host,
            port,
            path,
            allowed_origins=allowed_origins,
            allowed_hosts=allowed_hosts,
            auth_token=auth_token,
        ) as http:
            if on_start is not None:
                on_start(http)
            await asyncio.Event().wait()

    async def serve_stdio(self, stdin: BinaryIO, stdout: BinaryIO) -> None:
        # returns at the end of stdin, once every call has been answered;
        # cancelling it cancels the calls, whose runs can then be resumed
        loop = asyncio.get_running_loop()
        lines: asyncio.Queue[bytes | None] = asyncio.Queue()

        def read() -> None:
            line: bytes | None
            try:
                for line in stdin:
                    loop.call_soon_threadsafe(lines.put_nowait, line)
                loop.call_soon_threadsafe(lines.put_nowait, None)
            except RuntimeError:
                # the loop is closed, so nobody is left to read for
                pass

        # a daemon, because a blocked read cannot be cancelled and would keep the
        # process alive after it was told to stop
        threading.Thread(target=read, name="dagvora-mcp-stdin", daemon=True).start()
        try:
            # calls overlap, so a ping or a cancellation is heard during a long run
            async with asyncio.TaskGroup() as calls:
                while (line := await lines.get()) is not None:
                    if line.strip():
                        calls.create_task(self._answer(line, stdout))
        except* BrokenPipeError:
            _logger.warning("the client is gone, so its calls were cancelled")

    serve = serve_stdio

    async def _answer(self, line: bytes, stdout: BinaryIO) -> None:
        response = await self.handle_line(line)
        if response is None:
            return
        stdout.write(encode(response) + b"\n")
        stdout.flush()

    async def handle_line(self, line: bytes | str) -> Any:
        try:
            message = json.loads(line)
        except (ValueError, RecursionError) as error:
            return error_response(None, PARSE_ERROR, f"parse error: {error}")
        return await self.handle_message(message)

    async def handle_message(self, message: Any, calls: Calls | None = None) -> Any:
        # the decoded response, or none when nothing should be sent. request ids are
        # unique only for one client, so each of several needs its own calls
        calls = self._calls if calls is None else calls
        if not isinstance(message, list):
            return await self._handle_one(message, calls)
        if not message:
            return error_response(None, INVALID_REQUEST, "the batch is empty")
        responses = await asyncio.gather(
            *(self._handle_one(each, calls) for each in message)
        )
        return [response for response in responses if response is not None] or None

    async def _handle_one(self, message: Any, calls: Calls) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return error_response(None, INVALID_REQUEST, "not a request object")
        request_id, method = message.get("id"), message.get("method")
        if method is None and message.keys() & {"result", "error"}:
            # a response, although this server never asks the client anything
            return None
        # bool is a subclass of int
        valid_id = isinstance(request_id, str | int) and not isinstance(
            request_id, bool
        )
        if "id" in message and not valid_id:
            return error_response(
                None, INVALID_REQUEST, "id must be a string or an integer"
            )
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return error_response(
                request_id, INVALID_REQUEST, "not a json-rpc 2.0 request"
            )
        params = message.get("params")
        if params is None:
            params = {}
        if "id" not in message:
            if method == "notifications/cancelled" and isinstance(params, dict):
                _cancel(calls, params.get("requestId"))
            return None
        try:
            if not isinstance(params, dict):
                raise _RPCError(INVALID_PARAMS, "params must be an object")
            version = _requested_version(params)
            result = await self._dispatch(request_id, method, params, calls)
            # initialize is always legacy, and server/discover always modern
            if method == "server/discover" or (
                version == MODERN_PROTOCOL_VERSION and method != "initialize"
            ):
                result = _modern_result(method, result)
        except _RPCError as error:
            return error_response(request_id, error.code, str(error), error.data)
        except asyncio.CancelledError:
            if request_id not in calls.cancelled:
                raise
            # by the client, which does not expect an answer any more
            calls.cancelled.discard(request_id)
            return None
        except Exception as error:
            _logger.exception("cannot answer %s", method)
            return error_response(
                request_id, INTERNAL_ERROR, f"{type(error).__name__}: {error}"
            )
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _dispatch(
        self, request_id: str | int, method: str, params: dict[str, Any], calls: Calls
    ) -> dict[str, Any]:
        match method:
            case "initialize":
                asked = params.get("protocolVersion")
                return {
                    "protocolVersion": (
                        asked
                        if asked in LEGACY_PROTOCOL_VERSIONS
                        else _FALLBACK_PROTOCOL_VERSION
                    ),
                    "capabilities": {"tools": {}},
                    "serverInfo": _server_info(),
                    "instructions": _INSTRUCTIONS,
                }
            case "server/discover":
                return {
                    "supportedVersions": list(PROTOCOL_VERSIONS),
                    "capabilities": {"tools": {}},
                    "instructions": _INSTRUCTIONS,
                }
            case "ping":
                # 2026-07-28 dropped it, but answering a client that still asks is
                # harmless
                return {}
            case "tools/list":
                return {"tools": [tool.describe() for tool in self._tools.values()]}
            case "tools/call":
                return await self._call_tool(request_id, params, calls)
            case _:
                raise _RPCError(METHOD_NOT_FOUND, f"method not found: {method}")

    async def _call_tool(
        self, request_id: str | int, params: dict[str, Any], calls: Calls
    ) -> dict[str, Any]:
        name, given = params.get("name"), params.get("arguments")
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise _RPCError(
                INVALID_PARAMS,
                f"unknown tool: {name}; the tools are {', '.join(self._tools)}",
            )
        try:
            arguments = tool.arguments.model_validate({} if given is None else given)
        except ValidationError as error:
            raise _RPCError(
                INVALID_PARAMS, f"invalid arguments for {name}: {_explain(error)}"
            ) from None
        call = asyncio.current_task()
        assert call is not None
        calls.running[request_id] = call
        try:
            payload = await tool.handler(arguments)
        except Exception as error:
            # the client's model can act on this, so it is a result
            if not isinstance(error, DagvoraError | sqlite3.Error | OSError):
                _logger.exception("%s failed", name)
            payload = {"error": _describe_error(error)}
        finally:
            calls.running.pop(request_id, None)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, indent=2, ensure_ascii=False),
                }
            ],
            "structuredContent": payload,
            "isError": "error" in payload,
        }

    # tools

    @contextmanager
    def _claim(self, db_path: Path, run_id: str) -> Iterator[None]:
        # a client that gave up on a call may ask for the same run again while the
        # first call is still working on it
        key = (db_path, run_id)
        if key in self._active_runs:
            raise MCPServerError(
                f"run {run_id} is still in progress in another call; follow it with "
                "dagvora_inspect"
            )
        self._active_runs.add(key)
        try:
            yield
        finally:
            self._active_runs.discard(key)

    async def _plan(self, arguments: PlanArguments) -> dict[str, Any]:
        repo = _open_repo(arguments.repo)
        planner = DAGPlanner(
            self._factory.create_planner(arguments, repo),
            max_repairs=arguments.max_repairs,
        )
        warnings = _repo_warnings(arguments, repo)
        db_path, run_id = _new_event_log(arguments.db_path, repo), _new_run_id()
        with self._claim(db_path, run_id), SQLiteEventStore(db_path) as store:
            scheduler = Scheduler(
                TaskGraph(), _NoExecutor(), event_store=store, run_id=run_id
            )
            plan = await planner.plan_into(
                arguments.goal, scheduler, context=scan_repo_context(repo)
            )
            events = store.load(run_id)
        usage = _usage(plan.usage)
        payload = {
            # a failed plan is not stored, so there is no run to refer to
            "run_id": run_id if plan.applied else None,
            "db_path": str(db_path),
            "repo": str(repo),
            "applied": plan.applied,
            "attempts": plan.attempts,
            "repairs": plan.repairs,
            **_describe_graph(scheduler.graph),
            "usage": usage,
            "tree": _render(scheduler.graph, scheduler.state, events, usage),
            "warnings": warnings,
            "errors": list(plan.history[-1].errors),
        }
        if not plan.applied:
            payload["error"] = _plan_error(plan)
        return payload

    async def _run(self, arguments: RunArguments) -> dict[str, Any]:
        repo = _open_repo(arguments.repo, arguments.merge_branch)
        planner = DAGPlanner(
            self._factory.create_planner(arguments, repo),
            max_repairs=arguments.max_repairs,
        )
        job = _Job(arguments, self._factory, repo, _new_run_id())
        db_path = _new_event_log(arguments.db_path, repo)
        with self._claim(db_path, job.run_id), SQLiteEventStore(db_path) as store:
            scheduler = Scheduler(
                job.graph,
                job.executor,
                config=job.config,
                event_store=store,
                run_id=job.run_id,
            )
            plan = await planner.plan_into(
                arguments.goal, scheduler, context=scan_repo_context(repo)
            )
            job.planner_usage = plan.usage
            if not plan.applied:
                return await job.report(
                    scheduler,
                    store,
                    db_path,
                    status="plan_failed",
                    error=_plan_error(plan),
                )
            return await job.finish(scheduler, store, db_path)

    async def _resume(self, arguments: ResumeArguments) -> dict[str, Any]:
        db_path, run_id = _existing_event_log(arguments.db_path), arguments.run_id
        repo = _open_repo(arguments.repo, arguments.merge_branch)
        with self._claim(db_path, run_id), SQLiteEventStore(db_path) as store:
            events = _load_run(store, db_path, run_id)
            job = _Job(arguments, self._factory, repo, run_id)
            scheduler = Scheduler.resume(
                run_id, store, job.executor, config=job.config, graph=job.graph
            )
            state = scheduler.state
            completed = _ids_in(state, TaskState.COMPLETED)
            await job.executor.sync_completed_branches(completed)
            if missing := [
                task_id
                for task_id in completed
                if task_id not in job.executor.branches
            ]:
                # the wrong repo looks like this too
                job.warnings.append(
                    f"{repo} has no branch for completed tasks: {', '.join(missing)}; "
                    "HEAD must already contain their work"
                )
            if isinstance(events[-1], RunFinishedEvent) and _all_completed(state):
                # nothing left to run, but perhaps something to merge
                error = await job.merge(state)
                return await job.report(
                    scheduler,
                    store,
                    db_path,
                    status="completed",
                    error=error and _describe_error(error),
                )
            scheduler.retry_failed()
            return await job.finish(scheduler, store, db_path)

    async def _inspect(self, arguments: InspectArguments) -> dict[str, Any]:
        db_path = _existing_event_log(arguments.db_path)
        with SQLiteEventStore(db_path) as store:
            if arguments.run_id is not None:
                events = _load_run(store, db_path, arguments.run_id)
                return self._describe_run(db_path, events)
            return {
                "db_path": str(db_path),
                "runs": [
                    self._summarize_run(db_path, store.load(run_id))
                    for run_id in store.list_runs()
                ],
            }

    def _summarize_run(
        self, db_path: Path, events: Sequence[RunEvent]
    ) -> dict[str, Any]:
        run = replay_events(events)
        active = (db_path, run.run_id) in self._active_runs
        return {
            "run_id": run.run_id,
            "status": _run_status(events, run.state, active=active),
            "graph_version": run.graph_version,
            "started_at": events[0].timestamp,
            "tasks": len(run.graph.tasks),
            "completed": len(run.state.ids_in(TaskState.COMPLETED)),
            "failed": len(run.state.ids_in(TaskState.FAILED)),
        }

    def _describe_run(
        self, db_path: Path, events: Sequence[RunEvent]
    ) -> dict[str, Any]:
        run = replay_events(events)
        active = (db_path, run.run_id) in self._active_runs
        interrupted = run.interrupted_tasks
        if active:
            # a replay takes unsettled tasks for interrupted ones
            for task_id in interrupted:
                _advance(run.state, task_id, TaskState.RUNNING)
            interrupted = ()
        telemetry = RunTelemetry.from_events(events)
        return {
            "run_id": run.run_id,
            "db_path": str(db_path),
            "status": _run_status(events, run.state, active=active),
            "graph_version": run.graph_version,
            **_describe_graph(run.graph),
            "states": {
                task_id: task_state.value
                for task_id, task_state in run.state.snapshot().items()
            },
            "task_errors": {
                task_id: telemetry.tasks[task_id].error
                for task_id in _ids_in(run.state, TaskState.FAILED)
            },
            "interrupted_tasks": list(interrupted),
            "event_counts": dict(Counter(event.event_type for event in events)),
            "graph_versions": [
                {"version": event.graph_version, "change": change}
                for event in events
                if (change := _describe_version(event))
            ],
            "rejected_proposals": [
                proposal
                for proposal in _describe_proposals(events)
                if not proposal["applied"]
            ],
            "tree": render_run_tree(run.graph, run.state, telemetry),
        }

    async def _rollback(self, arguments: RollbackArguments) -> dict[str, Any]:
        db_path, run_id = _existing_event_log(arguments.db_path), arguments.run_id
        with self._claim(db_path, run_id), SQLiteEventStore(db_path) as store:
            _load_run(store, db_path, run_id)
            scheduler = Scheduler.resume(run_id, store, _NoExecutor())
            try:
                scheduler.rollback_graph(arguments.target_version)
            except DagvoraError:
                raise
            except ValueError as error:
                raise MCPServerError(str(error)) from None
            events = store.load(run_id)
        return {
            "run_id": run_id,
            "db_path": str(db_path),
            "target_version": arguments.target_version,
            "graph_version": scheduler.graph_version,
            **_describe_graph(scheduler.graph),
            "tree": _render(scheduler.graph, scheduler.state, events),
        }


def _cancel(calls: Calls, request_id: Any) -> None:
    # a call that was answered in the meantime is no longer here
    if isinstance(request_id, str | int) and request_id in calls.running:
        calls.cancelled.add(request_id)
        calls.running[request_id].cancel()


def _new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def _server_info() -> dict[str, Any]:
    return {"name": SERVER_NAME, "version": SERVER_VERSION}


def _requested_version(params: dict[str, Any]) -> str | None:
    # what a modern request says about itself; none for a legacy one
    meta = params.get("_meta")
    if not isinstance(meta, dict) or PROTOCOL_VERSION_KEY not in meta:
        return None
    version = meta[PROTOCOL_VERSION_KEY]
    if not isinstance(version, str):
        raise _RPCError(
            INVALID_PARAMS, f"_meta.{PROTOCOL_VERSION_KEY} must be a string"
        )
    if version not in PROTOCOL_VERSIONS:
        raise _RPCError(*unsupported_version(version))
    return version


def _modern_result(method: str, result: dict[str, Any]) -> dict[str, Any]:
    modern = {
        "resultType": "complete",
        **result,
        "_meta": {SERVER_INFO_KEY: _server_info()},
    }
    if method in _CACHEABLE_METHODS:
        modern |= {"ttlMs": _CACHE_TTL_MS, "cacheScope": "public"}
    return modern


def _explain(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, detail['loc'])) or 'arguments'}: {detail['msg']}"
        for detail in error.errors(include_url=False)
    )


# command line


def _server_command() -> list[str]:
    # absolute, because a client may start the server with another PATH
    script = shutil.which("dagvora-mcp")
    if script is not None:
        return [os.path.abspath(script)]
    return [sys.executable, "-m", "dagvora.mcp_server"]


def _http_registration(options: argparse.Namespace) -> str:
    url = options.public_url or endpoint_url(options.host, options.port, options.path)
    # claude code ignores a url without a type
    server: dict[str, Any] = {"type": "http", "url": url}
    token_setup = codex_token = blob_token = ""
    add_header: list[str] = []
    if (variable := _token_variable(options)) is not None:
        # only ever the name of the variable: this never reads the token
        bearer = f"Bearer ${{{variable}}}"
        server["headers"] = {"Authorization": bearer}
        add_header = ["--header", f"Authorization: {bearer}"]
        codex_token = f"bearer_token_env_var = {json.dumps(variable)}\n"
        value = "'<your-token>'"
        if options.auth_token_file is not None:
            value = f'"$(cat {shlex.quote(_absolute(options.auth_token_file))})"'
        token_setup = f"""
# Every client sends the header Authorization: Bearer <your-token>. Claude Code and
# Codex read the token from this variable, which must be set where they start
export {variable}={value}
"""
    if options.public_url is not None:
        blob_token = f"""
# or, for sessions anywhere: add this URL as an MCP server on the Customize page, with
# the header Authorization: Bearer <your-token>
# {url}
"""
    server["timeout"] = _TOOL_TIMEOUT_S * 1000
    # as json, because claude mcp add has no flag for the timeout
    add = shlex.join(
        [
            *("claude", "mcp", "add-json", "--scope", "user", SERVER_NAME),
            json.dumps(server),
        ]
    )
    short_add = shlex.join(
        [
            *("claude", "mcp", "add", "--transport", "http", "--scope", "user"),
            *(SERVER_NAME, url, *add_header),
        ]
    )
    mcp_json = json.dumps({"mcpServers": {SERVER_NAME: server}}, indent=2)
    return f"""\
# Start the server first and keep it running; every client below shares it
{shlex.join(_serve_command(options))}
{token_setup}
# Claude Code: run this once
{add}
# or this, if no run will stay silent for long: it leaves the tool timeout as it is
{short_add}

# Codex: add this to ~/.codex/config.toml
[mcp_servers.{SERVER_NAME}]
url = {json.dumps(url)}
{codex_token}tool_timeout_sec = {_TOOL_TIMEOUT_S}

# Blob: have it run the command at the top as a service on this computer, and make a
# plugin on the Customize page with these two files, for sessions on this computer
# .claude-plugin/plugin.json
{_plugin_manifest()}
# .mcp.json
{mcp_json}
{blob_token}
# Without a server to keep running: each client can start its own over stdio.
# For that setup, add --stdio to this command: dagvora-mcp --stdio --print-config
"""


def _stdio_registration() -> str:
    command, *args = [*_server_command(), "--stdio"]
    server = {"command": command, "args": args, "timeout": _TOOL_TIMEOUT_S * 1000}
    mcp_json = json.dumps({"mcpServers": {SERVER_NAME: server}}, indent=2)
    add = shlex.join(
        [
            *("claude", "mcp", "add-json", "--scope", "user", SERVER_NAME),
            json.dumps({"type": "stdio", **server}),
        ]
    )
    # a json string or list of strings is also valid toml
    return f"""\
# Claude Code: run this once
{add}

# or, for one project, put this in its .mcp.json
{mcp_json}

# Codex: add this to ~/.codex/config.toml
[mcp_servers.{SERVER_NAME}]
command = {json.dumps(command)}
args = {json.dumps(args)}
tool_timeout_sec = {_TOOL_TIMEOUT_S}

# Blob: make a plugin on the Customize page with these two files. The server runs
# on this computer, so use it in sessions here.
# .claude-plugin/plugin.json
{_plugin_manifest()}
# .mcp.json
{mcp_json}
"""


def _plugin_manifest() -> str:
    return json.dumps(
        {
            "name": SERVER_NAME,
            "version": SERVER_VERSION,
            "description": "Plan and run coding goals as a DAG of parallel agents",
        },
        indent=2,
    )


async def _until_stopped(serving_until_cancelled: Awaitable[None]) -> None:
    serving = asyncio.current_task()
    assert serving is not None
    stopping = False

    def stop() -> None:
        # once: a client may send one signal shortly after the other, and the
        # second must not interrupt the workers' cleanup
        nonlocal stopping
        if not stopping:
            stopping = True
            serving.cancel()

    # by default a signal would end this process but leave its workers running
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop)
    try:
        await serving_until_cancelled
    except asyncio.CancelledError:
        if not stopping:
            raise
        _logger.warning("stopped by a signal")


def _port(text: str) -> int:
    port = int(text)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"not a port: {port}")
    return port


def _url_path(text: str) -> str:
    try:
        return normalize_path(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _host_name(text: str) -> str:
    try:
        return normalize_host(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _public_url(text: str) -> str:
    try:
        url = urlsplit(text)
        normalize_host(url.netloc)
    except ValueError:
        url = None
    if url is None or url.scheme not in ("http", "https") or url.query or url.fragment:
        raise argparse.ArgumentTypeError(f"not the url of a server: {text}")
    return text


def _parse_command_line(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dagvora-mcp",
        description="Serve dagvora to MCP clients, over Streamable HTTP unless told "
        "otherwise.",
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="serve one client over stdin and stdout, for a client that starts the "
        "server itself",
    )
    # none by default, so that a flag given along with --stdio can be noticed
    http = parser.add_argument_group("Streamable HTTP")
    http.add_argument("--host", help=f"address to listen on (default: {DEFAULT_HOST})")
    http.add_argument(
        "--port",
        type=_port,
        help=f"port to listen on, or 0 for any (default: {DEFAULT_PORT})",
    )
    http.add_argument(
        "--path",
        type=_url_path,
        help=f"path of the MCP endpoint (default: {DEFAULT_PATH})",
    )
    http.add_argument(
        "--allow-origin",
        action="append",
        metavar="ORIGIN",
        help="also accept requests with this Origin header, such as "
        "https://example.com; those from localhost always are (repeatable)",
    )
    http.add_argument(
        "--allow-host",
        action="append",
        type=_host_name,
        metavar="HOST",
        help="also accept requests for this host name, such as the one of a tunnel or "
        "reverse proxy; the port does not matter (repeatable)",
    )
    # never the token itself, which every user of this computer could see in ps
    token = http.add_mutually_exclusive_group()
    token.add_argument(
        "--auth-token-file",
        metavar="PATH",
        help="require the bearer token in this file from every client",
    )
    token.add_argument(
        "--auth-token-env",
        metavar="NAME",
        help="require the bearer token in this environment variable from every client",
    )
    http.add_argument(
        "--public-url",
        type=_public_url,
        metavar="URL",
        help="with --print-config: where clients reach the server through a tunnel or "
        "reverse proxy, such as https://example.ts.net/mcp",
    )
    parser.add_argument(
        "--generate-token",
        action="store_true",
        help="print a new random token for --auth-token-file and exit",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="show how to register the server in Claude Code, Codex, and Blob",
    )
    options = parser.parse_args(argv)
    for flag in (
        *("host", "port", "path", "allow_origin", "allow_host"),
        *("auth_token_file", "auth_token_env", "public_url"),
    ):
        if options.stdio and getattr(options, flag) is not None:
            parser.error(f"--{flag.replace('_', '-')} cannot be used with --stdio")
    if options.public_url is not None and not options.print_config:
        parser.error("--public-url can only be used with --print-config")
    if options.host is None:
        options.host = DEFAULT_HOST
    if options.port is None:
        options.port = DEFAULT_PORT
    options.path = options.path or DEFAULT_PATH
    if options.public_url is not None:
        if urlsplit(options.public_url).path in ("", "/"):
            options.public_url = options.public_url.rstrip("/") + options.path
        # the command that is printed must start a server that this url can reach
        public_host = normalize_host(urlsplit(options.public_url).netloc)
        allowed = options.allow_host or []
        if not is_loopback(public_host) and public_host not in allowed:
            options.allow_host = [*allowed, public_host]
        if _token_variable(options) is None:
            options.auth_token_env = _TOKEN_VARIABLE
    return options


def _token_variable(options: argparse.Namespace) -> str | None:
    # where clients find the token, if the server asks for one
    if options.auth_token_file is not None:
        return _TOKEN_VARIABLE
    name: str | None = options.auth_token_env
    return name


def _absolute(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _read_token(options: argparse.Namespace) -> str | None:
    if options.auth_token_file is not None:
        source = options.auth_token_file
        try:
            token = Path(source).expanduser().read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise MCPServerError(f"{source} is not a text file") from None
        except (OSError, RuntimeError) as error:
            reason = getattr(error, "strerror", None) or error
            raise MCPServerError(
                f"cannot read the bearer token from {source}: {reason}"
            ) from None
    elif options.auth_token_env is not None:
        source = f"the environment variable {options.auth_token_env}"
        # removed, so that the workers, which run commands of their own, do not get it
        token = os.environ.pop(options.auth_token_env, None)
        if token is None:
            raise MCPServerError(f"{source} is not set")
    else:
        return None
    try:
        return check_auth_token(token.strip())
    except ValueError as error:
        raise MCPServerError(f"{source}: {error}") from None


def _serve_command(options: argparse.Namespace) -> list[str]:
    # the flags that make a server like the one asked about
    command = _server_command()
    for flag, value, default in (
        ("--host", options.host, DEFAULT_HOST),
        ("--port", options.port, DEFAULT_PORT),
        ("--path", options.path, DEFAULT_PATH),
    ):
        if value != default:
            command += [flag, str(value)]
    for origin in options.allow_origin or ():
        command += ["--allow-origin", origin]
    for host in options.allow_host or ():
        command += ["--allow-host", host]
    if options.auth_token_file is not None:
        command += ["--auth-token-file", _absolute(options.auth_token_file)]
    if options.auth_token_env is not None:
        command += ["--auth-token-env", options.auth_token_env]
    return command


def _announce(http: StreamableHTTPServer) -> None:
    print(
        f"dagvora-mcp: serving MCP at {http.url}; a client that starts the server "
        "itself needs --stdio, and --print-config shows how to register either",
        file=sys.stderr,
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    options = _parse_command_line(argv)
    if options.generate_token:
        print(secrets.token_urlsafe(32))
        return 0
    if options.print_config:
        if options.stdio:
            print(_stdio_registration(), end="")
        else:
            print(_http_registration(options), end="")
        return 0

    logging.basicConfig(
        stream=sys.stderr, format="dagvora-mcp: %(levelname)s: %(message)s"
    )
    if options.stdio:
        _main_stdio()
        return 0
    try:
        auth_token = _read_token(options)
    except MCPServerError as error:
        print(f"dagvora-mcp: {error}", file=sys.stderr)
        return 1
    exposed = list(options.allow_host or ())
    if not is_loopback(options.host):
        exposed.append(options.host or "this computer")
    if exposed and auth_token is None:
        _logger.warning(
            "anyone who can reach %s can run coding agents on this computer: there is "
            "no authentication without --auth-token-file or --auth-token-env",
            " or ".join(exposed),
        )
    serving = DagvoraMCPServer().serve_http(
        options.host,
        options.port,
        options.path,
        allowed_origins=options.allow_origin or (),
        allowed_hosts=options.allow_host or (),
        auth_token=auth_token,
        on_start=_announce,
    )
    try:
        asyncio.run(_until_stopped(serving))
    except OSError as error:
        print(
            f"dagvora-mcp: cannot listen on {options.host}:{options.port}: {error}",
            file=sys.stderr,
        )
        return 1
    return 0


def _main_stdio() -> None:
    if sys.stdin.isatty():
        print(
            "dagvora-mcp: waiting for an MCP client on stdin; --print-config shows "
            "how to register one",
            file=sys.stderr,
        )
    # not sys.stdin.buffer: python would close that at exit, and wait forever or
    # crash if the reader thread is still in it
    stdin = open(sys.stdin.fileno(), "rb", closefd=False)  # noqa: SIM115
    stdout = sys.stdout.buffer
    # a stray print anywhere would corrupt the protocol
    with redirect_stdout(sys.stderr):
        asyncio.run(_until_stopped(DagvoraMCPServer().serve_stdio(stdin, stdout)))


if __name__ == "__main__":
    raise SystemExit(main())
