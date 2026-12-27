import argparse
import asyncio
import importlib.util
import io
import sqlite3
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from pydantic import ValidationError

from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .observability import RunTelemetry, printable, render_run_tree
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
from .proposals import AddTaskProposal, current_proposals
from .scheduler import Scheduler, SchedulerConfig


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

    def __init__(self) -> None:
        self._ui_attempts = 0

    async def execute(self, spec: TaskSpec) -> None:
        await asyncio.sleep(self._DURATIONS_S[spec.id])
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


def _demo(db_path: Path | None) -> int:
    if db_path is not None:
        return _run_demo(db_path, keep=True)
    with tempfile.TemporaryDirectory(prefix="dagvora-demo-") as directory:
        return _run_demo(Path(directory) / "demo.db", keep=False)


def _run_demo(db_path: Path, *, keep: bool) -> int:
    graph = _demo_graph()
    telemetry = RunTelemetry()
    print(f"Running {len(graph.tasks)} planned tasks. While schema runs, it finds that")
    print("api needs a migration that nobody planned.\n")
    with SQLiteEventStore(db_path) as store:
        scheduler = Scheduler(
            graph,
            _DemoExecutor(),
            config=SchedulerConfig(max_retries=1),
            event_store=store,
            observer=telemetry.on_event,
        )
        summary = asyncio.run(scheduler.run())
        events = store.load(summary.run_id)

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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dagvora", description="Run and inspect task DAGs that change mid-run."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run a small DAG that changes mid-run")
    demo.add_argument(
        "--db", type=Path, help="keep the event log here (default: temporary)"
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
            case "demo":
                return _demo(arguments.db)
            case "inspect":
                return _inspect(arguments.db_path, arguments.run_id)
            case _:
                return _bench(arguments.output_dir, quick=arguments.quick)
    except (DagvoraError, sqlite3.Error, OSError, ValidationError) as error:
        # a stored event from another version may not validate
        print(f"dagvora: {error}", file=sys.stderr)
        return 1
