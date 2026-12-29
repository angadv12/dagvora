import argparse
import asyncio
import importlib.util
import io
import logging
import math
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Coroutine, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import ValidationError

from .claude_cli import (
    ClaudeCLIExecutor,
    ClaudeCLIPlannerBackend,
    scan_repo_context,
)
from .codex_cli import SANDBOX_MODES, CodexCLIExecutor, CodexCLIPlannerBackend
from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .observability import (
    RunTelemetry,
    combine_observers,
    printable,
    render_run_tree,
)
from .persistence import (
    DependencyAddedEvent,
    GraphRolledBackEvent,
    ProposalOutcome,
    RunEvent,
    RunStartedEvent,
    SQLiteEventStore,
    TaskAddedEvent,
    replay_events,
)
from .planner import (
    AnthropicPlannerBackend,
    DAGPlanner,
    PlannerBackend,
    PlanResult,
    TokenUsage,
)
from .proposals import AddTaskProposal, current_proposals
from .scheduler import RunSummary, Scheduler, SchedulerConfig
from .state import TaskState
from .tui import LiveTerminalUI
from .worker import AgentUsage, AnthropicAgentBackend, CodingAgentExecutor
from .worktree import _STRIPPED_ENV, TaskWorktree, WorktreeError, WorktreeManager

_RUNNING_PHASE = "Running DAG..."
# the real durations are over before anyone could watch them
_LIVE_DEMO_SLOWDOWN = 50
# the executor's own default suits small tasks; here time and budget also bound
# a worker
_MAX_AGENT_TURNS = 50
# always passed, because codex runs without the user's config, and then its own
# default is a model that costs four times as much
_DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
_DEFAULT_PERMISSION_MODE = "acceptEdits"
_DEFAULT_SANDBOX = "workspace-write"
_INTERRUPTED = 130


class CLIError(DagvoraError):
    pass


class _DemoExecutor:
    # stands in for coding agents: each task only sleeps, but the discovery, the
    # rejected proposal, and the retry all go through the real scheduler
    _DURATIONS_S = {
        "schema": 0.02,
        "migration": 0.015,
        "api": 0.03,
        "docs": 0.01,
        "ui": 0.02,
        "release": 0.01,
    }

    def __init__(self, slowdown: float = 1) -> None:
        self._slowdown = slowdown
        self._ui_attempts = 0

    async def execute(self, spec: TaskSpec) -> None:
        await asyncio.sleep(self._DURATIONS_S[spec.id] * self._slowdown)
        if spec.id == "schema":
            proposals = current_proposals()
            proposals.propose_task(
                TaskSpec(id="migration", title="Migrate existing rows"),
                prerequisites=["schema"],
            )
            proposals.propose_dependency("migration", "api")
            # api already leads to release, so this one must be refused
            proposals.propose_dependency("release", "api")
        elif spec.id == "ui":
            self._ui_attempts += 1
            if self._ui_attempts == 1:
                raise ConnectionError("simulated transient failure")


def _demo_graph() -> TaskGraph:
    graph = TaskGraph()
    for task_id, title in (
        ("schema", "Design the schema"),
        ("api", "Build the API"),
        ("docs", "Write the docs"),
        ("ui", "Build the UI"),
        ("release", "Cut the release"),
    ):
        graph.add_task(TaskSpec(id=task_id, title=title))
    for prerequisite_id, dependent_id in (
        ("schema", "api"),
        ("schema", "docs"),
        ("api", "ui"),
        ("ui", "release"),
        ("docs", "release"),
    ):
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _demo(db_path: Path | None, *, live: bool, no_tui: bool) -> int:
    ui = _terminal_ui(no_tui) if live else None
    if db_path is not None:
        return _run_demo(db_path, ui, keep=True)
    with tempfile.TemporaryDirectory(prefix="dagvora-demo-") as directory:
        return _run_demo(Path(directory) / "demo.db", ui, keep=False)


def _run_demo(db_path: Path, ui: LiveTerminalUI | None, *, keep: bool) -> int:
    graph = _demo_graph()
    telemetry = RunTelemetry()
    watched = ui is not None and ui.interactive

    async def run(scheduler: Scheduler) -> RunSummary:
        if ui is None:
            return await scheduler.run()
        async with ui:
            ui.set_phase(_RUNNING_PHASE)
            summary = await scheduler.run()
            ui.set_phase("Done")
            return summary

    print(f"Running {len(graph.tasks)} planned tasks. While schema runs, it finds that")
    print("api needs a migration that nobody planned.\n")
    with SQLiteEventStore(db_path) as store:
        scheduler = Scheduler(
            graph,
            _DemoExecutor(_LIVE_DEMO_SLOWDOWN if watched else 1),
            config=SchedulerConfig(max_retries=1),
            event_store=store,
            observer=(
                telemetry.on_event
                if ui is None
                else combine_observers(telemetry.on_event, ui.on_event)
            ),
        )
        summary = asyncio.run(run(scheduler))
        events = store.load(summary.run_id)

    if ui is None:
        print("Proposals:")
        for outcome in summary.proposals:
            print(f"  {_describe_outcome(outcome)}")
        print()
        print(render_run_tree(graph, summary, telemetry))

    replayed = replay_events(events)
    matches = (
        replayed.state.snapshot() == summary.states
        and replayed.graph.tasks == graph.tasks
        and replayed.graph.dependencies == graph.dependencies
    )
    result = "gives the same graph and states" if matches else "DOES NOT MATCH the run"
    print(f"\nReplaying the {len(events)} logged events {result}.")
    if keep:
        print(f"Inspect it: python -m dagvora inspect {db_path} {summary.run_id}")
    else:
        print("The log was temporary; pass --db PATH to keep it.")
    return 0 if matches and not summary.failed and not summary.blocked else 1


def _describe_outcome(outcome: ProposalOutcome) -> str:
    proposal = outcome.proposal
    change = (
        f"task {proposal.task.id}"
        if isinstance(proposal, AddTaskProposal)
        else f"edge {proposal.prerequisite_id} -> {proposal.dependent_id}"
    )
    verdict = "applied" if outcome.applied else f"rejected: {outcome.reason}"
    return printable(f"{proposal.proposed_by} proposed {change}: {verdict}")


def _inspect(db_path: Path, run_id: str | None) -> int:
    _check_event_log(db_path)
    with SQLiteEventStore(db_path) as store:
        if run_id is None:
            _print_runs(store)
            return 0
        events = store.load(run_id)
        if not events:
            raise CLIError(f"no run {run_id} in {db_path}")
    _print_run(events)
    return 0


def _check_event_log(db_path: Path) -> None:
    # opening an event store creates a missing database and adds its table to an
    # unrelated one, which a command that only reads must not do
    if not db_path.is_file():
        raise CLIError(f"no such file: {db_path}")
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        found = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'run_events'"
        ).fetchone()
    finally:
        connection.close()
    if found is None:
        raise CLIError(f"not a dagvora event log: {db_path}")


def _print_runs(store: SQLiteEventStore) -> None:
    run_ids = store.list_runs()
    if not run_ids:
        print("No runs.")
        return
    for run_id in run_ids:
        events = store.load(run_id)
        telemetry = RunTelemetry.from_events(events)
        status = "finished" if telemetry.finished else "not finished"
        print(
            f"{printable(run_id)}  {status}, graph v{telemetry.graph_version}, "
            f"{len(telemetry.completed)}/{len(telemetry.tasks)} tasks completed, "
            f"{len(telemetry.failed)} failed, {len(events)} events"
        )


def _print_run(events: Sequence[RunEvent]) -> None:
    replayed = replay_events(events)
    print(
        render_run_tree(
            replayed.graph, replayed.state, RunTelemetry.from_events(events)
        )
    )
    if replayed.finished:
        print("Status: finished")
    else:
        # the log looks the same whether the run crashed or is still going
        interrupted = printable(", ".join(replayed.interrupted_tasks)) or "none"
        print(f"Status: not finished | Started but not settled: {interrupted}")

    counts = Counter(event.event_type for event in events)
    print(f"\nEvents: {len(events)}")
    for event_type, count in counts.items():
        print(f"  {count:>4}  {event_type}")
    print("\nGraph versions:")
    for event in events:
        if change := _describe_version(event):
            print(printable(f"  v{event.graph_version}  {change}"))
    rejected = [outcome for outcome in replayed.outcomes if not outcome.applied]
    if rejected:
        print("\nRejected proposals:")
        for outcome in rejected:
            print(f"  {_describe_outcome(outcome)}")


def _describe_version(event: RunEvent) -> str | None:
    match event:
        case RunStartedEvent():
            return f"{len(event.tasks)} tasks, {len(event.edges)} edges"
        case TaskAddedEvent():
            change = f"added task {event.task.id}"
            if event.prerequisites:
                change += f" after {', '.join(event.prerequisites)}"
        case DependencyAddedEvent():
            change = f"added edge {event.prerequisite_id} -> {event.dependent_id}"
        case GraphRolledBackEvent():
            return f"rolled back from v{event.from_version} to v{event.to_version}"
        case _:
            return None
    return f"{change} ({event.proposed_by})" if event.proposed_by else change


# run and resume


class _AnthropicExecutor(CodingAgentExecutor):
    # counts every attempt, while records keep only the last one of each task
    _total_usage = AgentUsage()

    async def execute(self, spec: TaskSpec) -> None:
        try:
            await super().execute(spec)
        finally:
            self._total_usage += self.records[spec.id].usage

    def total_usage(self) -> AgentUsage:
        return self._total_usage

    def total_cost_usd(self) -> float:
        return self._total_usage.cost_usd


_CLIExecutor = ClaudeCLIExecutor | CodexCLIExecutor | _AnthropicExecutor


def _build_planner(options: argparse.Namespace, repo: Path) -> PlannerBackend:
    model = options.planner_model or options.model
    if options.backend == "anthropic":
        chosen = {"model": model} if model else {}
        return AnthropicPlannerBackend(timeout_s=options.timeout, **chosen)
    if options.backend == "codex-cli":
        return CodexCLIPlannerBackend(
            model=model or _DEFAULT_CODEX_MODEL,
            effort=options.effort,
            timeout_s=options.timeout,
            cwd=repo,
        )
    return ClaudeCLIPlannerBackend(
        model=model or "sonnet",
        effort=options.effort,
        timeout_s=options.timeout,
        cwd=repo,
    )


def _build_executor(
    options: argparse.Namespace,
    worktrees: WorktreeManager,
    graph: TaskGraph,
    base_ref: str,
) -> _CLIExecutor:
    if options.backend == "anthropic":
        chosen = {"model": options.model} if options.model else {}
        return _AnthropicExecutor(
            worktrees,
            AnthropicAgentBackend(timeout_s=options.timeout, **chosen),
            graph,
            base_ref=base_ref,
            verify_command=options.verify,
            max_turns=_MAX_AGENT_TURNS,
            keep_worktrees=options.keep_worktrees,
        )
    if options.backend == "codex-cli":
        return CodexCLIExecutor(
            worktrees,
            graph,
            model=options.model or _DEFAULT_CODEX_MODEL,
            effort=options.effort,
            sandbox=options.sandbox or _DEFAULT_SANDBOX,
            approve_for_me=options.approve_for_me,
            bypass_approvals_and_sandbox=options.bypass_sandbox,
            base_ref=base_ref,
            verify_command=options.verify,
            task_timeout_s=options.timeout,
            keep_worktrees=options.keep_worktrees,
        )
    return ClaudeCLIExecutor(
        worktrees,
        graph,
        model=options.model or "sonnet",
        effort=options.effort,
        permission_mode=options.permission_mode,
        base_ref=base_ref,
        verify_command=options.verify,
        task_timeout_s=options.timeout,
        keep_worktrees=options.keep_worktrees,
    )


def _terminal_ui(no_tui: bool) -> LiveTerminalUI:
    return LiveTerminalUI(interactive=False if no_tui else None)


class _Session:
    # one invocation of run or resume, and what it needs to report at the end
    def __init__(
        self,
        options: argparse.Namespace,
        repo: Path,
        db_path: Path,
        store: SQLiteEventStore,
        run_id: str,
    ) -> None:
        self.options = options
        self.repo = repo
        self.db_path = db_path.resolve()
        self.store = store
        self.run_id = run_id
        self.graph = TaskGraph()
        # fixed now, so a commit made during the run does not give later tasks a
        # different starting point
        self.base_sha = _git(repo, "rev-parse", "--verify", "HEAD^{commit}")
        self.worktrees = WorktreeManager(repo, run_id=run_id)
        self.executor = _build_executor(
            options, self.worktrees, self.graph, self.base_sha
        )
        self.ui = _terminal_ui(options.no_tui)
        self.planner_usage = TokenUsage()
        self.merge_error: str | None = None

    @property
    def config(self) -> SchedulerConfig:
        options = self.options
        limit = options.max_budget_usd
        return SchedulerConfig(
            max_concurrency=options.concurrency,
            task_timeout_s=options.timeout,
            max_retries=options.retries,
            max_cost_usd=limit,
            cost_provider=None if limit is None else self.executor.total_cost_usd,
        )

    def on_event(self, event: RunEvent) -> None:
        # first, so the event is drawn together with what it cost
        self.show_usage()
        self.ui.on_event(event)

    def show_usage(self) -> None:
        planner, workers = self.planner_usage, self.executor.total_usage()
        self.ui.set_usage(
            input_tokens=planner.input_tokens + workers.input_tokens,
            output_tokens=planner.output_tokens + workers.output_tokens,
            cost_usd=planner.cost_usd + workers.cost_usd,
        )

    def warn(self) -> None:
        if self.options.backend == "claude-cli" and os.environ.get("ANTHROPIC_API_KEY"):
            self.ui.log(
                "warning: ANTHROPIC_API_KEY is set, so claude may bill it instead of "
                "your Claude subscription"
            )
        if _git(self.repo, "status", "--porcelain"):
            self.ui.log(
                "warning: uncommitted changes are not visible to workers, which "
                "start from HEAD"
            )

    async def finish(self, scheduler: Scheduler) -> RunSummary:
        self.ui.set_phase(_RUNNING_PHASE)
        summary = await scheduler.run()
        self.show_usage()
        if not _is_clean(summary):
            self.ui.set_phase("Incomplete")
        elif self.options.merge is None:
            self.ui.set_phase("Done")
        else:
            await self.merge(summary.completed)
        return summary

    async def merge(self, completed: Sequence[str]) -> None:
        target = self.options.merge
        self.ui.set_phase(f"Merging into {target}...")
        # also finds the work of an earlier process
        await self.executor.sync_completed_branches(completed)
        branches = self.executor.branches
        head = _git(self.repo, "rev-parse", f"refs/heads/{target}")
        for task_id in self.graph.topological_sort():
            if task_id not in branches:
                self.ui.log(f"{task_id} has no branch to merge")
                continue
            # merging needs only the branch, not the worktree it came from
            source = TaskWorktree(task_id, self.repo, branches[task_id], self.base_sha)
            try:
                merged = await self.worktrees.merge_to_branch(source, target)
            except WorktreeError as error:
                self.merge_error = str(error)
                self.ui.log(f"cannot merge {task_id}: {error}")
                self.ui.set_phase("Merge failed")
                return
            if merged == head:
                self.ui.log(f"{task_id} has nothing new to merge")
            else:
                self.ui.log(f"merged {task_id} into {target} ({merged[:8]})")
            head = merged
        self.ui.set_phase("Done")

    def resume_command(self) -> str:
        argv = ["dagvora", "resume", str(self.db_path), self.run_id]
        argv += ["--repo", str(self.repo)]
        # without its other flags a resumed run would, for example, skip --verify
        for name, default in vars(_runtime_options().parse_args([])).items():
            value = getattr(self.options, name)
            if name == "repo" or value == default:
                continue
            argv.append(f"--{name.replace('_', '-')}")
            if value is not True:
                argv.append(shlex.join(value) if name == "verify" else str(value))
        return shlex.join(argv)

    def print_log_location(self) -> None:
        print(f"\nEvent log: {self.db_path}")
        print(f"Run ID: {self.run_id}")

    def print_interrupted(self) -> None:
        started = False
        # the log itself may be what broke
        with suppress(sqlite3.Error):
            started = bool(self.store.load(self.run_id))
        if started:
            self.print_log_location()
            print(f"Resume it: {self.resume_command()}")
        else:
            print("\nStopped before there was a plan, so there is nothing to resume.")

    def report(self, summary: RunSummary | None) -> int:
        # no summary when a finished run was only merged
        if summary is not None and summary.failed:
            print("\nFailed tasks:")
            for task_id in summary.failed:
                error = self.ui.telemetry.tasks[task_id].error or "unknown error"
                print(f"  {printable(task_id)}:")
                for line in error.splitlines():
                    print(f"    {printable(line)}")
        self.print_log_location()
        if summary is not None and not _is_clean(summary):
            if summary.budget_exhausted:
                print("The budget ran out; resuming starts with a new one.")
            print(f"Resume it: {self.resume_command()}")
            return 1
        if self.merge_error is not None:
            print(f"Merging stopped: {printable(self.merge_error)}")
            print("Resolve that, then merge the rest without running any task again:")
            print(f"  {self.resume_command()}")
            return 1
        if self.options.merge is not None:
            print(f"Merged into {self.options.merge}.")
        else:
            print(f"The work is on branches dagvora/{self.worktrees.run_id}/*")
            print(f"Merge it: {self.resume_command()} --merge BRANCH")
        return 0


def _is_clean(summary: RunSummary) -> bool:
    return not (summary.failed or summary.blocked or summary.budget_exhausted)


class _UILogHandler(logging.Handler):
    def __init__(self, ui: LiveTerminalUI) -> None:
        super().__init__(logging.WARNING)
        self._ui = ui

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._ui.log(f"{record.levelname.lower()}: {record.getMessage()}")
        except Exception:
            self.handleError(record)


@contextmanager
def _logging_to(ui: LiveTerminalUI) -> Iterator[None]:
    # logging would otherwise write to stderr, across the live view
    logger, handler = logging.getLogger("dagvora"), _UILogHandler(ui)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)


def _supervise(session: _Session, work: Coroutine[Any, Any, int]) -> int:
    try:
        with _logging_to(session.ui):
            return asyncio.run(work)
    except KeyboardInterrupt:
        # the workers were cancelled and the log reads as a crash
        session.print_interrupted()
        return _INTERRUPTED
    except Exception:
        session.print_interrupted()
        raise


def _run(options: argparse.Namespace) -> int:
    _check_backend(options)
    repo = _find_repo(options)
    db_path = _prepare_event_log(options.db, repo)
    with SQLiteEventStore(db_path) as store:
        session = _Session(options, repo, db_path, store, uuid.uuid4().hex[:12])
        planner = DAGPlanner(
            _build_planner(options, repo), max_repairs=options.max_repairs
        )
        return _supervise(session, _plan_and_run(session, planner))


async def _plan_and_run(session: _Session, planner: DAGPlanner) -> int:
    ui, options = session.ui, session.options
    scheduler = Scheduler(
        session.graph,
        session.executor,
        config=session.config,
        event_store=session.store,
        observer=session.on_event,
        run_id=session.run_id,
    )
    summary: RunSummary | None = None
    async with ui:
        session.warn()
        ui.set_phase("Planning...")
        plan = await planner.plan_into(
            options.goal, scheduler, context=scan_repo_context(session.repo)
        )
        session.planner_usage = plan.usage
        session.show_usage()
        if not plan.applied:
            for attempt in plan.history:
                ui.log(f"plan attempt {attempt.attempt}: {'; '.join(attempt.errors)}")
            ui.set_phase("Plan failed")
        elif options.plan_only:
            ui.set_phase("Planned")
        else:
            summary = await session.finish(scheduler)

    if not plan.applied:
        errors = printable("; ".join(plan.history[-1].errors))
        print(
            f"dagvora: planning failed after {plan.attempts} attempt(s): {errors}",
            file=sys.stderr,
        )
        return 1
    if summary is None:
        _print_plan(session.graph, plan)
        session.print_log_location()
        print(f"Run it: {session.resume_command()}")
        return 0
    return session.report(summary)


def _print_plan(graph: TaskGraph, plan: PlanResult) -> None:
    print(f"\nTasks ({len(plan.tasks_added)}):")
    for task_id in plan.tasks_added:
        print(printable(f"  {task_id}: {graph.tasks[task_id].title}"))
    print(f"\nDependencies ({len(plan.edges_added)}):")
    for prerequisite_id, dependent_id in plan.edges_added:
        print(printable(f"  {prerequisite_id} -> {dependent_id}"))


def _resume(options: argparse.Namespace) -> int:
    _check_backend(options)
    db_path, run_id = options.db_path, options.run_id
    _check_event_log(db_path)
    with SQLiteEventStore(db_path) as store:
        events = store.load(run_id)
        if not events:
            raise CLIError(f"no run {run_id} in {db_path}")
        replayed = replay_events(events)
        # one that ended with failed or blocked tasks still has work to do
        done = replayed.finished and all(
            state is TaskState.COMPLETED for state in replayed.state.snapshot().values()
        )
        if done:
            count = len(replayed.graph.tasks)
            print(f"Run {printable(run_id)} already finished: {count} tasks completed.")
            if options.merge is None:
                return 0
        session = _Session(options, _find_repo(options), db_path, store, run_id)
        return _supervise(session, _continue(session, events, done=done))


async def _continue(
    session: _Session, events: Sequence[RunEvent], *, done: bool
) -> int:
    ui = session.ui
    summary: RunSummary | None = None
    async with ui:
        ui.load_events(events)
        session.warn()
        scheduler = Scheduler.resume(
            session.run_id,
            session.store,
            session.executor,
            config=session.config,
            observer=session.on_event,
            graph=session.graph,
        )
        completed = sorted(scheduler.state.ids_in(TaskState.COMPLETED))
        found = await session.worktrees.discover_branches(completed)
        if missing := [task_id for task_id in completed if task_id not in found]:
            # the wrong --repo looks like this too
            ui.log(
                f"warning: {session.repo} has no branch for completed tasks: "
                f"{', '.join(missing)}; HEAD must already contain their work"
            )
        if done:
            await session.merge(completed)
        else:
            if failed := scheduler.retry_failed():
                ui.log(f"trying failed tasks again: {', '.join(failed)}")
            summary = await session.finish(scheduler)
    return session.report(summary)


def _check_backend(options: argparse.Namespace) -> None:
    backend = options.backend
    if backend == "anthropic" and options.effort is not None:
        raise CLIError("--effort works only with --backend claude-cli or codex-cli")
    if backend != "claude-cli" and options.permission_mode != _DEFAULT_PERMISSION_MODE:
        raise CLIError("--permission-mode works only with --backend claude-cli")
    if backend == "codex-cli":
        _check_sandbox(options)
    else:
        for flag, given in (
            ("--sandbox", options.sandbox is not None),
            ("--approve-for-me", options.approve_for_me),
            ("--bypass-sandbox", options.bypass_sandbox),
        ):
            if given:
                raise CLIError(f"{flag} works only with --backend codex-cli")
    if backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise CLIError("--backend anthropic needs ANTHROPIC_API_KEY to be set")


def _check_sandbox(options: argparse.Namespace) -> None:
    # the combinations that CodexCLIExecutor refuses, in terms of the flags
    if options.approve_for_me and options.bypass_sandbox:
        raise CLIError("--approve-for-me and --bypass-sandbox exclude each other")
    if options.approve_for_me and options.sandbox not in (None, _DEFAULT_SANDBOX):
        raise CLIError(
            f"--approve-for-me always uses {_DEFAULT_SANDBOX}, so it does not work "
            f"with --sandbox {options.sandbox}"
        )
    if options.bypass_sandbox and options.sandbox == "read-only":
        raise CLIError("--bypass-sandbox would undo --sandbox read-only")


def _find_repo(options: argparse.Namespace) -> Path:
    path = options.repo
    if not path.is_dir():
        raise CLIError(f"no such directory: {path}")
    repo = Path(_git(path, "rev-parse", "--show-toplevel"))
    # before any money is spent
    if _try_git(repo, "rev-parse", "--verify", "HEAD^{commit}").returncode != 0:
        raise CLIError(f"{repo} has no commits yet, and workers start from HEAD")
    if options.merge is not None:
        branch = f"refs/heads/{options.merge}"
        if _try_git(repo, "show-ref", "--verify", branch).returncode != 0:
            raise CLIError(f"no branch {options.merge} in {repo} to merge into")
    return repo


def _try_git(path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        name: value for name, value in os.environ.items() if name not in _STRIPPED_ENV
    }
    return subprocess.run(
        ("git", "-c", "core.fsmonitor=false", *args),
        cwd=path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
    )


def _git(path: Path, *args: str) -> str:
    result = _try_git(path, *args)
    if result.returncode != 0:
        raise CLIError(f"git {args[0]} failed in {path}: {result.stderr.strip()}")
    return result.stdout.rstrip("\n")


def _prepare_event_log(db_path: Path | None, repo: Path) -> Path:
    if db_path is None:
        directory = repo / ".dagvora"
        directory.mkdir(exist_ok=True)
        ignore = directory / ".gitignore"
        if not ignore.exists():
            # as WorktreeManager does, but a run that only plans never gets there
            ignore.write_text("*\n")
        db_path = directory / "runs.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        _check_event_log(db_path)
    return db_path


def _load_benchmarks() -> ModuleType:
    # the suite lives in the repository and is not part of the installed package
    candidates = (
        Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py",
        Path.cwd() / "benchmarks" / "run_benchmarks.py",
    )
    path = next((path for path in candidates if path.is_file()), None)
    if path is None:
        raise CLIError(
            "benchmarks/run_benchmarks.py not found: run this from a checkout of "
            "the dagvora repository"
        )
    name = "dagvora_benchmarks"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks a class's module up here while the module is loading
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _bench(output_dir: Path, *, quick: bool) -> int:
    return _load_benchmarks().run_and_report(output_dir, quick=quick)


def _number(
    kind: type[int] | type[float], *, minimum: float | None = None
) -> Callable[[str], float]:
    # without a minimum, any number above zero
    def parse(text: str) -> float:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text}") from None
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"not a finite number: {text}")
        if minimum is None and value <= 0:
            raise argparse.ArgumentTypeError(f"must be more than 0: {text}")
        if minimum is not None and value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}: {text}")
        return value

    return parse


def _command(text: str) -> tuple[str, ...]:
    try:
        command = tuple(shlex.split(text))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{error}: {text}") from None
    if not command:
        raise argparse.ArgumentTypeError("the command is empty")
    return command


def _goal(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("the goal is empty")
    return text


def _runtime_options() -> argparse.ArgumentParser:
    # what run and resume share, and what a printed resume command repeats
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "--repo", type=Path, default=Path("."), help="the git repository (default: .)"
    )
    options.add_argument(
        "--backend",
        choices=("claude-cli", "codex-cli", "anthropic"),
        default="claude-cli",
        help="the claude command, the codex command, or the Anthropic API with "
        "ANTHROPIC_API_KEY (default: claude-cli)",
    )
    options.add_argument(
        "--model",
        help=f"default: sonnet, {_DEFAULT_CODEX_MODEL} with codex-cli, or "
        "claude-sonnet-5-6 with anthropic",
    )
    options.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="reasoning effort; claude-cli and codex-cli only",
    )
    options.add_argument(
        "--permission-mode",
        choices=("acceptEdits", "auto", "bypassPermissions", "dontAsk"),
        default=_DEFAULT_PERMISSION_MODE,
        help="what claude may do without asking; claude-cli only "
        f"(default: {_DEFAULT_PERMISSION_MODE})",
    )
    options.add_argument(
        "--sandbox",
        choices=SANDBOX_MODES,
        # no default here, so one that was given with another backend is noticed
        help="what the commands of codex workers may touch; codex-cli only "
        f"(default: {_DEFAULT_SANDBOX})",
    )
    options.add_argument(
        "--approve-for-me",
        action="store_true",
        help="let a reviewer model approve commands that need to leave the "
        f"{_DEFAULT_SANDBOX} sandbox, instead of refusing them; codex-cli only",
    )
    options.add_argument(
        "--bypass-sandbox",
        action="store_true",
        help="DANGEROUS: run codex workers without any sandbox or approvals; "
        "codex-cli only",
    )
    options.add_argument(
        "--verify",
        type=_command,
        metavar="CMD",
        help="must succeed in a task's worktree before its work is committed; run "
        "without a shell, for at most 120 seconds",
    )
    options.add_argument(
        "--concurrency",
        type=_number(int, minimum=1),
        default=4,
        metavar="N",
        help="tasks running at once (default: 4)",
    )
    options.add_argument(
        "--retries",
        type=_number(int, minimum=0),
        default=1,
        metavar="N",
        help="extra attempts for a task that fails (default: 1)",
    )
    options.add_argument(
        "--timeout",
        type=_number(float),
        default=600.0,
        metavar="SECONDS",
        help="for one attempt at a task, and for each reply while planning "
        "(default: 600)",
    )
    options.add_argument(
        "--max-budget-usd",
        type=_number(float),
        metavar="USD",
        help="start no more tasks once the workers have cost more than this; "
        "planning is not counted, and a resumed run starts from zero",
    )
    options.add_argument(
        "--merge",
        metavar="BRANCH",
        help="merge the work into this existing branch if every task completes",
    )
    options.add_argument(
        "--keep-worktrees",
        action="store_true",
        help="keep each task's worktree, also after a failure",
    )
    options.add_argument(
        "--no-tui", action="store_true", help="print plain lines, not a live view"
    )
    return options


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dagvora", description="Run and inspect task DAGs that change mid-run."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser(
        "run",
        parents=[_runtime_options()],
        help="plan a goal and carry it out in a git repository",
    )
    run.add_argument("goal", type=_goal, help="what to do, in plain words")
    run.add_argument(
        "--planner-model", metavar="MODEL", help="default: the same as --model"
    )
    run.add_argument(
        "--max-repairs",
        type=_number(int, minimum=0),
        default=3,
        metavar="N",
        help="times the planner may correct a rejected plan (default: 3)",
    )
    run.add_argument(
        "--db",
        type=Path,
        metavar="PATH",
        help="the event log (default: .dagvora/runs.db in the repository)",
    )
    run.add_argument(
        "--plan-only", action="store_true", help="print the plan, and run nothing"
    )

    resume = commands.add_parser(
        "resume",
        parents=[_runtime_options()],
        help="continue a run that stopped, failed, or only planned",
    )
    resume.add_argument("db_path", type=Path)
    resume.add_argument("run_id")

    demo = commands.add_parser("demo", help="run a small DAG that changes mid-run")
    demo.add_argument(
        "--db", type=Path, help="keep the event log here (default: temporary)"
    )
    demo.add_argument(
        "--live", action="store_true", help="watch it, slowed down, in the live view"
    )
    demo.add_argument(
        "--no-tui", action="store_true", help="with --live, print plain lines"
    )

    inspect = commands.add_parser("inspect", help="show the runs in an event log")
    inspect.add_argument("db_path", type=Path)
    inspect.add_argument("run_id", nargs="?", help="omit to list the runs")

    bench = commands.add_parser("bench", help="run the benchmark suite")
    bench.add_argument("--output-dir", type=Path, default=Path("benchmarks"))
    bench.add_argument(
        "--quick", action="store_true", help="a small subset, to check that it works"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # the tree's symbols do not exist in every terminal's encoding
        sys.stdout.reconfigure(errors="replace")
    try:
        match arguments.command:
            case "run":
                return _run(arguments)
            case "resume":
                return _resume(arguments)
            case "demo":
                return _demo(
                    arguments.db, live=arguments.live, no_tui=arguments.no_tui
                )
            case "inspect":
                return _inspect(arguments.db_path, arguments.run_id)
            case _:
                return _bench(arguments.output_dir, quick=arguments.quick)
    except (DagvoraError, sqlite3.Error, OSError, ValidationError) as error:
        # a stored event from another version may not validate
        print(f"dagvora: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return _INTERRUPTED
