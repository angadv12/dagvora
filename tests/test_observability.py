import asyncio
import importlib.util
import json
import sqlite3
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from dagvora import cli
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.observability import (
    InMemoryTracer,
    OTelObserver,
    RunTelemetry,
    combine_observers,
    render_run_tree,
)
from dagvora.persistence import (
    InMemoryEventStore,
    RunEvent,
    SQLiteEventStore,
    TaskCompletedEvent,
    TaskDispatchedEvent,
)
from dagvora.planner import PlanResult, TokenUsage
from dagvora.proposals import current_proposals
from dagvora.scheduler import RunSummary, Scheduler, SchedulerConfig
from dagvora.state import ExecutionState, TaskState
from dagvora.worker import AgentUsage, CodingAgentExecutor
from dagvora.worktree import WorktreeManager

Behavior = Callable[[int], Awaitable[None]]


def _spec(task_id: str) -> TaskSpec:
    return TaskSpec(id=task_id, title=f"title {task_id}")


def _graph(*task_ids: str, edges: tuple[tuple[str, str], ...] = ()) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(_spec(task_id))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


class _Executor:
    # a task without a behavior succeeds at once; a behavior gets the attempt
    def __init__(self, behaviors: Mapping[str, Behavior] | None = None) -> None:
        self._behaviors = behaviors or {}
        self._attempts: dict[str, int] = {}

    async def execute(self, spec: TaskSpec) -> None:
        self._attempts[spec.id] = self._attempts.get(spec.id, 0) + 1
        if spec.id in self._behaviors:
            await self._behaviors[spec.id](self._attempts[spec.id])


async def _always_fail(attempt: int) -> None:
    raise RuntimeError("boom")


async def _fail_once(attempt: int) -> None:
    if attempt == 1:
        raise RuntimeError("flaky")


async def _hang(attempt: int) -> None:
    await asyncio.Event().wait()


async def _discover(attempt: int) -> None:
    # one task and one edge that are accepted, and one edge that is a cycle
    proposals = current_proposals()
    proposals.propose_task(_spec("extra"), prerequisites=["a"])
    proposals.propose_dependency("extra", "b")
    proposals.propose_dependency("b", "extra")


def _run(
    graph: TaskGraph,
    behaviors: Mapping[str, Behavior] | None = None,
    **options: Any,
) -> tuple[RunSummary, RunTelemetry]:
    telemetry = RunTelemetry()
    scheduler = Scheduler(
        graph, _Executor(behaviors), observer=telemetry.on_event, run_id="r", **options
    )
    return asyncio.run(scheduler.run()), telemetry


# telemetry


def test_telemetry_before_any_event_is_empty() -> None:
    telemetry = RunTelemetry()

    assert telemetry.duration_s == 0.0
    assert telemetry.to_dict()["tasks"] == []


def test_telemetry_tracks_completed_failed_and_blocked_tasks() -> None:
    graph = _graph("a", "b", "c", "d", edges=(("a", "b"), ("b", "c")))
    summary, telemetry = _run(graph, {"b": _always_fail})

    assert telemetry.completed == summary.completed == ("a", "d")
    assert telemetry.failed == summary.failed == ("b",)
    assert telemetry.blocked == summary.blocked == ("c",)
    assert telemetry.tasks["b"].error == "RuntimeError: boom"
    assert telemetry.tasks["c"].attempts == 0


def test_telemetry_does_not_call_a_task_blocked_during_the_run() -> None:
    telemetry = RunTelemetry()
    seen: list[tuple[str, ...]] = []
    scheduler = Scheduler(
        _graph("a", "b", edges=(("a", "b"),)),
        _Executor({"a": _always_fail}),
        observer=combine_observers(
            telemetry.on_event, lambda event: seen.append(telemetry.blocked)
        ),
    )
    asyncio.run(scheduler.run())

    assert set(seen[:-1]) == {()}
    assert seen[-1] == ("b",)


def test_telemetry_counts_retries_and_keeps_the_last_error() -> None:
    summary, telemetry = _run(
        _graph("a", "b"),
        {"a": _fail_once, "b": _always_fail},
        config=SchedulerConfig(max_retries=2),
    )
    a, b = telemetry.tasks["a"], telemetry.tasks["b"]

    assert (a.state, a.attempts, a.retries) == (TaskState.COMPLETED, 2, 1)
    assert a.error == "RuntimeError: flaky"
    assert (b.state, b.attempts, b.retries) == (TaskState.FAILED, 3, 2)
    assert telemetry.retries == 3
    assert summary.attempts == {"a": 2, "b": 3}


def test_telemetry_records_timeouts() -> None:
    summary, telemetry = _run(
        _graph("a", "b"),
        {"a": _hang},
        config=SchedulerConfig(task_timeout_s=0.01),
    )

    assert telemetry.tasks["a"].timed_out
    assert telemetry.tasks["a"].duration_s > 0
    assert not telemetry.tasks["b"].timed_out
    assert summary.timed_out == ("a",)


def test_telemetry_tracks_dynamic_tasks_and_mutations() -> None:
    summary, telemetry = _run(_graph("a", "b", edges=(("a", "b"),)), {"a": _discover})

    assert telemetry.tasks["extra"].dynamically_created
    assert telemetry.tasks["extra"].proposed_by == "a"
    assert not telemetry.tasks["a"].dynamically_created
    assert telemetry.mutations_applied == 2
    assert telemetry.mutations_rejected == 1
    assert telemetry.graph_version == summary.graph_version == 2


def test_tasks_added_before_the_first_dispatch_are_not_dynamic() -> None:
    # how a planner fills the graph
    telemetry = RunTelemetry()
    scheduler = Scheduler(TaskGraph(), _Executor(), observer=telemetry.on_event)
    scheduler.add_task(_spec("a"))
    asyncio.run(scheduler.run())

    assert telemetry.completed == ("a",)
    assert not telemetry.tasks["a"].dynamically_created
    assert telemetry.mutations_applied == 1


@pytest.mark.parametrize(("limit", "expected"), [(None, 3), (2, 2), (1, 1)])
def test_telemetry_measures_peak_concurrency(limit: int | None, expected: int) -> None:
    async def yield_once(attempt: int) -> None:
        await asyncio.sleep(0)

    _, telemetry = _run(
        _graph("a", "b", "c", "d", edges=(("a", "d"), ("b", "d"), ("c", "d"))),
        dict.fromkeys("abcd", yield_once),
        config=SchedulerConfig(max_concurrency=limit),
    )

    assert telemetry.peak_concurrency == expected


def test_telemetry_follows_rollbacks_in_both_directions() -> None:
    telemetry = RunTelemetry()
    scheduler = Scheduler(_graph("a"), _Executor(), observer=telemetry.on_event)
    scheduler.add_task(_spec("b"))
    scheduler.rollback_graph(0)
    assert set(telemetry.tasks) == {"a"}

    scheduler.rollback_graph(1)
    assert set(telemetry.tasks) == {"a", "b"}
    assert telemetry.rollbacks == 2


def test_telemetry_from_a_stored_log_equals_the_live_telemetry() -> None:
    store = InMemoryEventStore()
    _, live = _run(
        _graph("a", "b", "c", edges=(("a", "b"),)),
        {"a": _discover, "c": _fail_once},
        config=SchedulerConfig(max_retries=1),
        event_store=store,
    )

    assert RunTelemetry.from_events(store.load("r")).to_dict() == live.to_dict()


def test_telemetry_continues_across_a_crash() -> None:
    store = InMemoryEventStore()

    async def crash() -> None:
        started = asyncio.Event()

        async def start_and_hang(attempt: int) -> None:
            started.set()
            await asyncio.Event().wait()

        scheduler = Scheduler(
            _graph("a", "b", edges=(("a", "b"),)),
            _Executor({"b": start_and_hang}),
            event_store=store,
            run_id="r",
        )
        run = asyncio.create_task(scheduler.run())
        await started.wait()
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)

    asyncio.run(crash())
    telemetry = RunTelemetry.from_events(store.load("r"))
    assert telemetry.tasks["b"].state is TaskState.PENDING
    assert not telemetry.finished

    resumed = Scheduler.resume("r", store, _Executor(), observer=telemetry.on_event)
    asyncio.run(resumed.run())
    b = telemetry.tasks["b"]
    assert telemetry.completed == ("a", "b")
    # the crash cost an attempt, but nothing failed
    assert (b.attempts, b.retries) == (2, 0)
    assert telemetry.peak_concurrency == 1


def test_telemetry_attached_only_on_resume_still_works() -> None:
    store = InMemoryEventStore()
    _run(_graph("a"), event_store=store)
    telemetry = RunTelemetry()
    scheduler = Scheduler.resume("r", store, _Executor(), observer=telemetry.on_event)
    scheduler.add_task(_spec("b"), prerequisites=["a"])
    scheduler.rollback_graph(0)
    scheduler.rollback_graph(1)
    asyncio.run(scheduler.run())

    assert telemetry.completed == ("b",)


def test_telemetry_exports_json() -> None:
    _, telemetry = _run(_graph("a", "b", edges=(("a", "b"),)), {"a": _discover})
    exported = json.loads(json.dumps(telemetry.to_dict()))

    assert exported["run_id"] == "r"
    assert exported["finished"] is True
    assert exported["mutations"] == {"applied": 2, "rejected": 1, "rollbacks": 0}
    assert exported["usage"] is None
    assert [task["task_id"] for task in exported["tasks"]] == ["a", "b", "extra"]
    assert exported["tasks"][2]["state"] == "COMPLETED"
    assert exported["tasks"][2]["proposed_by"] == "a"


def test_telemetry_adds_up_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    executor = CodingAgentExecutor(
        WorktreeManager(tmp_path), SimpleNamespace(), TaskGraph()
    )
    record = SimpleNamespace(usage=AgentUsage(100, 20, 0.25))
    monkeypatch.setattr(executor, "_records", {"a": record, "b": record})
    usage = TokenUsage(input_tokens=10, output_tokens=5, cost_usd=0.5)
    telemetry = RunTelemetry()
    telemetry.attach_usage(1, 2, 1.0)
    telemetry.attach_usage_from(PlanResult(True, 1, 0, (), (), (), usage, ()))
    telemetry.attach_usage_from(executor)

    assert telemetry.to_dict()["usage"] == {
        "input_tokens": 211,
        "output_tokens": 47,
        "cost_usd": 2.0,
    }
    tree = render_run_tree(TaskGraph(), ExecutionState(), telemetry)
    assert tree.endswith("Tokens: 211 in, 47 out | Cost: $2.0000")


def test_combined_observers_survive_a_broken_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(event: RunEvent) -> None:
        raise RuntimeError("telemetry is down")

    telemetry = RunTelemetry()
    scheduler = Scheduler(
        _graph("a"),
        _Executor(),
        observer=combine_observers(broken, telemetry.on_event),
    )
    asyncio.run(scheduler.run())

    assert telemetry.completed == ("a",)
    assert "observer failed on event 0" in caplog.text


# tree


def _settled(graph: TaskGraph, **finals: TaskState) -> ExecutionState:
    state = ExecutionState(graph.tasks)
    for task_id, final in finals.items():
        for step in (TaskState.READY, TaskState.RUNNING, final):
            state.transition(task_id, step)
    return state


def _tree(graph: TaskGraph) -> list[str]:
    done = _settled(graph, **dict.fromkeys(graph.tasks, TaskState.COMPLETED))
    header, *tree, _ = render_run_tree(graph, done).splitlines()
    assert header == "Run"
    return tree


def test_tree_of_an_empty_graph() -> None:
    assert render_run_tree(TaskGraph(), ExecutionState()).splitlines() == [
        "Run",
        "  (no tasks)",
        "Tasks: 0 completed, 0 failed, 0 blocked",
    ]


def test_tree_of_a_pipeline() -> None:
    graph = _graph("a", "b", "c", edges=(("a", "b"), ("b", "c")))

    assert _tree(graph) == ["  a ✓", "  └── b ✓", "      └── c ✓"]


def test_tree_of_a_fan_out_is_sorted() -> None:
    graph = _graph("z", "d", "b", "a", edges=(("a", "d"), ("a", "b"), ("b", "z")))

    assert _tree(graph) == ["  a ✓", "  ├── b ✓", "  │   └── z ✓", "  └── d ✓"]


def test_tree_expands_a_shared_task_once() -> None:
    edges = (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"))

    assert _tree(_graph("a", "b", "c", "d", "e", edges=edges)) == [
        "  a ✓",
        "  ├── b ✓",
        "  │   └── d ✓",
        "  │       └── e ✓",
        "  └── c ✓",
        "      └── d ✓ (*)",
    ]


def test_tree_of_stacked_diamonds_has_one_line_per_root_and_edge() -> None:
    # 2 ** 40 paths, and deeper than the recursion limit once chained
    edges: list[tuple[str, str]] = []
    for level in range(40):
        for side in ("l", "r"):
            middle = f"{side}{level}"
            edges += [(f"j{level}", middle), (middle, f"j{level + 1}")]
    edges += [(f"j{step}", f"j{step + 1}") for step in range(40, 2000)]
    graph = _graph(*dict.fromkeys(name for edge in edges for name in edge))
    for edge in edges:
        graph.add_dependency(*edge)

    assert len(_tree(graph)) == 1 + len(edges)


def test_tree_shows_failures_and_blocked_tasks_in_a_summary() -> None:
    graph = _graph("a", "b", "c", edges=(("a", "b"), ("b", "c")))
    summary, _ = _run(graph, {"b": _always_fail})
    lines = render_run_tree(graph, summary).splitlines()

    assert lines[:-1] == [
        "Run r (graph v0)",
        "  a ✓",
        "  └── b ✗ [failed]",
        "      └── c ○ [blocked]",
        "Tasks: 1 completed, 1 failed, 1 blocked",
    ]
    assert lines[-1].startswith("Mutations: 0 applied, 0 rejected | Retries: 0 | Time:")


def test_tree_of_unfinished_work_says_pending_and_running() -> None:
    graph = _graph("a", "b", edges=(("a", "b"),))
    state = ExecutionState(graph.tasks)
    state.transition("a", TaskState.READY)
    state.transition("a", TaskState.RUNNING)

    assert render_run_tree(graph, state).splitlines() == [
        "Run",
        "  a ▶ [running]",
        "  └── b ○ [pending]",
        "Tasks: 0 completed, 0 failed, 0 blocked, 1 running, 1 pending",
    ]


@pytest.mark.parametrize("with_telemetry", [True, False])
def test_tree_marks_dynamic_tasks(with_telemetry: bool) -> None:
    graph = _graph("a", "b", edges=(("a", "b"),))
    summary, telemetry = _run(graph, {"a": _discover})
    text = render_run_tree(graph, summary, telemetry if with_telemetry else None)

    assert "extra ✓ [dynamic]" in text
    assert text.count("[dynamic]") == 1
    assert "Mutations: 2 applied, 1 rejected" in text


def test_tree_with_telemetry_matches_the_documented_layout() -> None:
    graph = _graph("A", "B", "C", "D", edges=(("A", "B"), ("A", "C"), ("C", "D")))
    summary, telemetry = _run(graph, {"D": _always_fail})
    for task_id, duration_s in (("A", 0.012), ("B", 0.0004), ("C", 1.5)):
        telemetry.tasks[task_id].duration_s = duration_s
    lines = render_run_tree(graph, summary, telemetry).splitlines()

    assert lines[:-1] == [
        "Run r (graph v0)",
        "  A ✓ (12ms)",
        "  ├── B ✓ (<1ms)",
        "  └── C ✓ (1.50s)",
        "      └── D ✗ [failed]",
        "Tasks: 3 completed, 1 failed, 0 blocked | Peak concurrency: 2",
    ]


def test_tree_escapes_control_characters_in_ids() -> None:
    assert _tree(_graph("a\n\x1b[31mb")) == ["  a\\n\\x1b[31mb ✓"]


# spans


def _trace(
    graph: TaskGraph,
    behaviors: Mapping[str, Behavior] | None = None,
    **options: Any,
) -> InMemoryTracer:
    tracer = InMemoryTracer()
    observer = OTelObserver(tracer)
    scheduler = Scheduler(
        graph, _Executor(behaviors), observer=observer.on_event, run_id="r", **options
    )
    asyncio.run(scheduler.run())
    return tracer


def test_spans_nest_tasks_under_the_run() -> None:
    tracer = _trace(_graph("a", "b", edges=(("a", "b"),)))
    (run,) = tracer.named("dagvora.run")
    tasks = tracer.children_of(run)

    assert run.parent is None
    assert run.attributes["dagvora.run_id"] == "r"
    assert run.attributes["dagvora.completed"] == 2
    assert run.status == "UNSET"
    assert [span.name for span in tasks] == ["dagvora.task.a", "dagvora.task.b"]
    assert tasks[0].attributes == {
        "dagvora.task_id": "a",
        "dagvora.attempt": 1,
        "dagvora.graph_version": 0,
    }
    for span in tasks:
        assert span.end_time is not None and run.end_time is not None
        assert run.start_time <= span.start_time <= span.end_time <= run.end_time


def test_each_attempt_has_its_own_span() -> None:
    tracer = _trace(
        _graph("a"), {"a": _fail_once}, config=SchedulerConfig(max_retries=1)
    )
    first, second = tracer.named("dagvora.task.a")

    assert (first.status, first.status_description) == ("ERROR", "RuntimeError: flaky")
    assert first.attributes["dagvora.will_retry"] is True
    assert (second.status, second.attributes["dagvora.attempt"]) == ("UNSET", 2)


def test_a_failed_run_has_an_error_status() -> None:
    tracer = _trace(_graph("a", "b", edges=(("a", "b"),)), {"a": _always_fail})
    (run,) = tracer.named("dagvora.run")

    assert (run.status, run.status_description) == ("ERROR", "1 failed, 1 blocked")


def test_proposal_spans_belong_to_the_proposing_task() -> None:
    tracer = _trace(_graph("a", "b", edges=(("a", "b"),)), {"a": _discover})
    (proposer,) = tracer.named("dagvora.task.a")
    task, edge, cycle = tracer.named("dagvora.proposal")

    assert tracer.children_of(proposer) == [task, edge, cycle]
    assert task.attributes == {
        "dagvora.proposed_by": "a",
        "dagvora.applied": True,
        "dagvora.graph_version": 1,
        "dagvora.proposal_type": "add_task",
        "dagvora.task_id": "extra",
        "dagvora.prerequisites": ("a",),
    }
    assert edge.attributes["dagvora.graph_version"] == 2
    assert cycle.attributes["dagvora.applied"] is False
    assert cycle.attributes["dagvora.reason"].startswith("CycleError")
    assert cycle.status == "UNSET"


def test_rollback_span() -> None:
    tracer = InMemoryTracer()
    scheduler = Scheduler(
        _graph("a"), _Executor(), observer=OTelObserver(tracer).on_event
    )
    scheduler.add_task(_spec("b"))
    scheduler.rollback_graph(0)
    (rollback,) = tracer.named("dagvora.rollback")

    assert rollback.parent is tracer.named("dagvora.run")[0]
    assert rollback.attributes == {
        "dagvora.from_version": 1,
        "dagvora.to_version": 0,
        "dagvora.graph_version": 2,
    }
    assert rollback.end_time is not None


def test_close_ends_the_spans_of_an_interrupted_run() -> None:
    store = InMemoryEventStore()
    _run(_graph("a"), event_store=store)
    tracer = InMemoryTracer()
    observer = OTelObserver(tracer)
    # start and dispatch, as if the process died there
    for event in store.load("r")[:2]:
        observer.on_event(event)
    observer.close()
    observer.close()

    assert [(span.name, span.status_description) for span in tracer.spans] == [
        ("dagvora.run", "interrupted"),
        ("dagvora.task.a", "interrupted"),
    ]
    assert all(span.end_time is not None for span in tracer.spans)


def test_other_tracers_need_the_opentelemetry_package() -> None:
    if importlib.util.find_spec("opentelemetry") is not None:
        pytest.skip("opentelemetry is installed")
    with pytest.raises(ImportError, match="opentelemetry-api"):
        OTelObserver(SimpleNamespace())


def test_spans_reach_a_real_opentelemetry_sdk() -> None:
    # runs with: uv run --with opentelemetry-sdk pytest
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    memory = pytest.importorskip(
        "opentelemetry.sdk.trace.export.in_memory_span_exporter"
    )
    exporter = memory.InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(export.SimpleSpanProcessor(exporter))
    scheduler = Scheduler(
        _graph("a"),
        _Executor({"a": _always_fail}),
        observer=OTelObserver(provider.get_tracer("dagvora")).on_event,
    )
    asyncio.run(scheduler.run())
    task, run = exporter.get_finished_spans()

    assert (task.name, run.name) == ("dagvora.task.a", "dagvora.run")
    assert task.parent.span_id == run.context.span_id
    assert task.status.status_code.name == run.status.status_code.name == "ERROR"


# command line


def test_demo_prints_the_tree(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo"]) == 0
    output = capsys.readouterr().out

    assert "schema proposed task migration: applied" in output
    assert "rejected: CycleError" in output
    assert "migration ✓ [dynamic]" in output
    assert "Tasks: 6 completed, 0 failed, 0 blocked" in output
    assert "Mutations: 2 applied, 1 rejected | Retries: 1" in output
    assert "gives the same graph and states" in output


def test_inspect_lists_runs_and_replays_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "runs.db"
    assert cli.main(["demo", "--db", str(db_path)]) == 0
    demo_tree = capsys.readouterr().out.split("\n\n")[2]

    assert cli.main(["inspect", str(db_path)]) == 0
    listing = capsys.readouterr().out
    assert "finished, graph v2, 6/6 tasks completed, 0 failed" in listing

    run_id = listing.split()[0]
    assert cli.main(["inspect", str(db_path), run_id]) == 0
    output = capsys.readouterr().out
    # the tree is the same, but the total time now comes from the log
    assert output.startswith(demo_tree.rpartition("|")[0])
    assert "Status: finished" in output
    assert "v1  added task migration after schema (schema)" in output
    assert "v2  added edge migration -> api (schema)" in output
    assert "Rejected proposals:" in output


def test_inspect_shows_an_interrupted_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = InMemoryEventStore()
    _run(_graph("a", "b", edges=(("a", "b"),)), event_store=source)
    events = source.load("r")
    dispatch = max(
        index
        for index, event in enumerate(events)
        if isinstance(event, TaskDispatchedEvent)
    )
    db_path = tmp_path / "runs.db"
    with SQLiteEventStore(db_path) as store:
        for event in events[: dispatch + 1]:
            store.append(event)

    assert cli.main(["inspect", str(db_path), "r"]) == 0
    output = capsys.readouterr().out
    assert "b ○ [pending]" in output
    assert "Status: not finished | Started but not settled: b" in output


def test_inspect_reports_bad_input_without_touching_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing, other, text = (tmp_path / name for name in ("no.db", "other.db", "a.txt"))
    text.write_text("not a database, and long enough to have a header" * 3)
    connection = sqlite3.connect(other)
    connection.execute("CREATE TABLE mine (id INTEGER)")
    connection.close()
    before = other.read_bytes()

    for path, message in (
        (missing, "no such file"),
        (other, "not a dagvora event log"),
        (text, "file is not a database"),
    ):
        assert cli.main(["inspect", str(path)]) == 1
        assert message in capsys.readouterr().err
    assert not missing.exists()
    assert other.read_bytes() == before


def test_inspect_reports_an_unknown_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "runs.db"
    SQLiteEventStore(db_path).close()

    assert cli.main(["inspect", str(db_path)]) == 0
    assert capsys.readouterr().out == "No runs.\n"
    assert cli.main(["inspect", str(db_path), "nope"]) == 1
    assert "no run nope" in capsys.readouterr().err


# benchmarks


@pytest.fixture(scope="module")
def benchmarks() -> ModuleType:
    return cli._load_benchmarks()


def test_bench_command_writes_measured_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["bench", "--quick", "--output-dir", str(tmp_path)]) == 0
    results = json.loads((tmp_path / "results.json").read_text())
    suites = results["suites"]
    strategies = suites["scheduling"]["strategies"]

    assert results["broken_invariants"] == []
    assert [row["resolution_rate_pct"] for row in strategies.values()] == [
        100.0,
        80.0,
        100.0,
    ]
    assert all(row["wall_s"] > 0 for row in strategies.values())
    assert suites["planner"]["scenario_count"] == 20
    assert suites["planner"]["invariant_violations"] == 0
    assert suites["worktrees"]["probe_collisions"] == 0
    assert suites["recovery"]["sizes"]["50"]["duplicate_executions"] == 0
    assert suites["recovery"]["sizes"]["50"]["median_ms"] > 0
    report = (tmp_path / "BENCHMARKS.md").read_text()
    assert "uv run python benchmarks/run_benchmarks.py" in report
    assert "`--quick` run" in report
    assert "4. Crash recovery" in capsys.readouterr().out


def test_benchmark_has_24_distinct_scenarios(benchmarks: ModuleType) -> None:
    scenarios = benchmarks._scheduling_scenarios()

    assert len({scenario.name for scenario in scenarios}) == len(scenarios) == 24
    for scenario in scenarios:
        assert all(
            10 <= duration_ms <= 40 for duration_ms in scenario.durations_ms.values()
        )


def test_benchmark_reports_a_broken_invariant(benchmarks: ModuleType) -> None:
    planner = {"invariant_violations": 1}
    worktrees = {
        "probe_collisions": 0,
        "foreign_files": 0,
        "tasks_run": 5,
        "tasks_verified": 4,
        "probe_reads": 5,
        "integrations": 1,
        "integrations_passed": 1,
    }
    size = {"duplicate_executions": 2, "trials": 1, "runs_finished": 1}
    broken = benchmarks.broken_invariants(
        {
            "planner": planner,
            "worktrees": worktrees,
            "recovery": {"sizes": {"50": size}},
        }
    )

    assert broken == [
        "a rejected plan changed the live graph (1)",
        "a worktree task was not verified (1)",
        "a completed task ran again after a crash (2)",
    ]


def test_isolation_probe_detects_a_shared_directory(benchmarks: ModuleType) -> None:
    probe = benchmarks.IsolationProbe()
    probe.reads = {"a": "b", "b": "b"}

    assert probe.collisions == 1


def test_completed_events_carry_the_duration_telemetry_uses() -> None:
    store = InMemoryEventStore()
    _, telemetry = _run(_graph("a"), event_store=store)
    (completed,) = (
        event for event in store.load("r") if isinstance(event, TaskCompletedEvent)
    )

    assert telemetry.tasks["a"].duration_s == completed.duration_s
