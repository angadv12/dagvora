import asyncio
import math
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from dagvora.exceptions import TaskStartedError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.persistence import (
    InMemoryEventStore,
    PersistenceError,
    RunEvent,
    SQLiteEventStore,
    replay_events,
)
from dagvora.proposals import current_proposals
from dagvora.scheduler import RunSummary, Scheduler, SchedulerConfig
from dagvora.state import TaskState

# long enough that a test which waits for it is clearly broken
_TINY_TIMEOUT_S = 0.01


def _spec(task_id: str) -> TaskSpec:
    return TaskSpec(id=task_id, title=task_id)


def _graph(*task_ids: str, edges: tuple[tuple[str, str], ...] = ()) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(_spec(task_id))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _topology(graph: TaskGraph) -> tuple[dict[str, Any], ...]:
    return (
        dict(graph.tasks),
        {task_id: set(ids) for task_id, ids in graph.dependencies.items()},
        {task_id: set(ids) for task_id, ids in graph.dependents.items()},
    )


class _Executor:
    # a script receives the number of times its task has started, from 1
    def __init__(self, **scripts: Callable[[int], Awaitable[None]]) -> None:
        self.scripts = scripts
        self.starts: list[str] = []
        self.cancelled: list[str] = []
        self.running = 0
        self.peak = 0

    async def execute(self, spec: TaskSpec) -> None:
        self.starts.append(spec.id)
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            # yields once, so siblings overlap whenever the scheduler lets them
            await asyncio.sleep(0)
            if spec.id in self.scripts:
                await self.scripts[spec.id](self.starts.count(spec.id))
        except asyncio.CancelledError:
            self.cancelled.append(spec.id)
            raise
        finally:
            self.running -= 1


async def _hang(_: int) -> None:
    await asyncio.Event().wait()


async def _fail(start: int) -> None:
    raise RuntimeError(f"boom {start}")


def _fail_until(success: int) -> Callable[[int], Awaitable[None]]:
    async def script(start: int) -> None:
        if start < success:
            raise RuntimeError(f"boom {start}")

    return script


def _run(
    graph: TaskGraph, executor: _Executor, **config: Any
) -> tuple[RunSummary, list[RunEvent]]:
    events: list[RunEvent] = []
    scheduler = Scheduler(
        graph, executor, config=SchedulerConfig(**config), observer=events.append
    )
    return asyncio.run(scheduler.run()), events


def _kinds(events: list[RunEvent]) -> list[str]:
    return [event.event_type for event in events]


# config


@pytest.mark.parametrize(
    "fields",
    [
        {"max_concurrency": 0},
        {"task_timeout_s": 0},
        {"task_timeout_s": math.nan},
        {"max_retries": -1},
        {"retry_backoff_s": -0.1},
        {"max_cost_usd": -1.0, "cost_provider": lambda: 0.0},
        {"max_cost_usd": 1.0},
    ],
    ids=str,
)
def test_config_rejects_invalid_limits(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(**fields)


def test_backoff_doubles_after_each_failure() -> None:
    config = SchedulerConfig(retry_backoff_s=0.5)

    assert [config.retry_delay_s(n) for n in (1, 2, 3)] == [0.5, 1.0, 2.0]
    # no overflow, however many retries there are
    assert SchedulerConfig().retry_delay_s(5000) == 0.0


def test_defaults_keep_the_original_behavior() -> None:
    graph = _graph("A", "B", "C", edges=(("A", "B"),))
    executor = _Executor(A=_fail)
    summary = asyncio.run(Scheduler(graph, executor).run())

    assert executor.starts == ["A", "C"]
    assert (summary.completed, summary.failed, summary.blocked) == (
        ("C",),
        ("A",),
        ("B",),
    )
    assert summary.attempts == {"A": 1, "C": 1}
    assert summary.timed_out == ()
    assert summary.budget_exhausted is False


# concurrency


@pytest.mark.parametrize(("limit", "peak"), [(1, 1), (2, 2), (None, 6)])
def test_max_concurrency_bounds_running_tasks(limit: int | None, peak: int) -> None:
    executor = _Executor()
    summary, _ = _run(_graph(*"ABCDEF"), executor, max_concurrency=limit)

    assert executor.peak == peak
    assert summary.completed == tuple("ABCDEF")


def test_a_freed_slot_is_refilled_while_other_work_runs() -> None:
    async def scenario() -> None:
        last_started = asyncio.Event()

        async def wait_for_last(_: int) -> None:
            await last_started.wait()

        async def signal_last(_: int) -> None:
            last_started.set()

        # A holds one slot throughout, so the rest must take turns in the other
        executor = _Executor(A=wait_for_last, F=signal_last)
        scheduler = Scheduler(
            _graph(*"ABCDEF"), executor, config=SchedulerConfig(max_concurrency=2)
        )
        summary = await asyncio.wait_for(scheduler.run(), 5)

        assert summary.completed == tuple("ABCDEF")
        assert executor.peak == 2

    asyncio.run(scenario())


# timeouts


def test_a_timed_out_task_fails_and_independent_work_completes() -> None:
    executor = _Executor(A=_hang)
    summary, events = _run(
        _graph("A", "B", "C", "D", edges=(("A", "B"), ("C", "D"))),
        executor,
        task_timeout_s=_TINY_TIMEOUT_S,
    )

    assert executor.cancelled == ["A"]
    assert summary.failed == ("A",)
    assert summary.timed_out == ("A",)
    assert summary.completed == ("C", "D")
    assert summary.blocked == ("B",)
    failed = next(event for event in events if event.event_type == "task_failed")
    assert failed.timed_out is True
    assert failed.error == "TimeoutError: attempt 1 exceeded 0.01s"


def test_a_timed_out_attempt_is_retried() -> None:
    async def hang_once(start: int) -> None:
        if start == 1:
            await _hang(start)

    summary, _ = _run(
        _graph("A"),
        _Executor(A=hang_once),
        task_timeout_s=_TINY_TIMEOUT_S,
        max_retries=1,
    )

    assert summary.completed == ("A",)
    assert summary.attempts == {"A": 2}
    assert summary.timed_out == ("A",)


def test_a_workers_own_timeout_error_is_not_a_task_timeout() -> None:
    async def raise_timeout(_: int) -> None:
        raise TimeoutError("socket")

    summary, events = _run(_graph("A"), _Executor(A=raise_timeout), task_timeout_s=60)

    assert summary.failed == ("A",)
    assert summary.timed_out == ()
    assert events[-2].error == "TimeoutError: socket"


def test_a_worker_error_during_a_timeouts_cleanup_still_counts_as_timed_out() -> None:
    async def fail_cleanup(start: int) -> None:
        try:
            await _hang(start)
        finally:
            raise RuntimeError("cleanup")

    summary, _ = _run(
        _graph("A"), _Executor(A=fail_cleanup), task_timeout_s=_TINY_TIMEOUT_S
    )

    assert summary.failed == ("A",)
    assert summary.timed_out == ("A",)


# retries


def test_a_flaky_task_succeeds_on_its_third_attempt() -> None:
    graph = _graph("A", "B", edges=(("A", "B"),))
    executor = _Executor(A=_fail_until(3))
    summary, events = _run(graph, executor, max_retries=2)

    assert executor.starts == ["A", "A", "A", "B"]
    assert summary.completed == ("A", "B")
    assert summary.attempts == {"A": 3, "B": 1}
    assert [
        (event.attempt, event.error, event.will_retry)
        for event in events
        if event.event_type == "task_attempt_failed"
    ] == [(1, "RuntimeError: boom 1", True), (2, "RuntimeError: boom 2", True)]


def test_a_permanent_failure_exhausts_its_retries() -> None:
    graph = _graph("A", "B", edges=(("A", "B"),))
    summary, events = _run(graph, _Executor(A=_fail), max_retries=2)

    assert summary.failed == ("A",)
    assert summary.blocked == ("B",)
    assert summary.attempts == {"A": 3}
    assert _kinds(events)[-3:] == ["task_attempt_failed", "task_failed", "run_finished"]
    assert events[-3].will_retry is False
    assert events[-2].attempts == 3


def test_backoff_delays_the_retry_without_holding_up_other_work() -> None:
    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        times: dict[str, float] = {}

        async def flaky(start: int) -> None:
            times[f"A{start}"] = loop.time()
            if start == 1:
                raise RuntimeError("boom")

        async def note_b(_: int) -> None:
            times["B"] = loop.time()

        # with one slot, B can only go first if A gives its slot up
        scheduler = Scheduler(
            _graph("A", "B"),
            _Executor(A=flaky, B=note_b),
            config=SchedulerConfig(
                max_concurrency=1, max_retries=1, retry_backoff_s=0.02
            ),
        )
        summary = await scheduler.run()

        assert summary.completed == ("A", "B")
        assert times["A1"] < times["B"] < times["A2"]
        assert times["A2"] - times["A1"] >= 0.019

    asyncio.run(scenario())


def test_a_worker_that_cancels_itself_fails_only_its_own_task() -> None:
    async def cancel_self(_: int) -> None:
        raise asyncio.CancelledError

    summary, events = _run(_graph("A", "B"), _Executor(A=cancel_self))

    assert summary.failed == ("A",)
    assert summary.completed == ("B",)


def test_an_error_that_is_not_valid_unicode_is_still_recorded(tmp_path: Path) -> None:
    async def bad_name(_: int) -> None:
        raise OSError("bad file \udcff")

    with SQLiteEventStore(tmp_path / "runs.db") as store:
        scheduler = Scheduler(_graph("A"), _Executor(A=bad_name), event_store=store)
        summary = asyncio.run(scheduler.run())

        assert summary.failed == ("A",)
        assert store.load(scheduler.run_id)[-2].error == "OSError: bad file \\udcff"


def test_a_task_waiting_for_a_retry_still_counts_as_started() -> None:
    async def scenario() -> None:
        errors: list[str] = []

        def observe(event: RunEvent) -> None:
            if event.event_type == "task_attempt_failed":
                assert scheduler.state.state_of("A") is TaskState.PENDING
                for change in (
                    lambda: scheduler.add_dependency("B", "A"),
                    lambda: scheduler.rollback_graph(0),
                ):
                    try:
                        change()
                    except TaskStartedError as error:
                        errors.append(str(error))

        scheduler = Scheduler(
            _graph("B"),
            _Executor(A=_fail_until(2)),
            config=SchedulerConfig(max_retries=1),
            observer=observe,
        )
        scheduler.add_task(_spec("A"))
        summary = await scheduler.run()

        assert errors == [
            "dependent already started: A is PENDING after attempt 1",
            "cannot roll back to graph version 0: A already started",
        ]
        assert summary.completed == ("A", "B")

    asyncio.run(scenario())


# budget


def test_no_work_is_dispatched_once_the_budget_is_exceeded() -> None:
    executor = _Executor()
    summary, events = _run(
        _graph("A", "B", "C", "D", edges=(("A", "B"), ("B", "C"))),
        executor,
        max_concurrency=1,
        max_cost_usd=1.5,
        cost_provider=lambda: float(len(executor.starts)),
    )

    assert executor.starts == ["A", "B"]
    assert summary.completed == ("A", "B")
    assert summary.blocked == ("C", "D")
    assert summary.budget_exhausted is True
    assert events[-1].budget_exhausted is True
    assert events[-1].blocked == ("C", "D")


def test_in_flight_work_settles_after_the_budget_runs_out() -> None:
    async def scenario() -> None:
        cost = 0.0
        checked = asyncio.Event()

        def cost_provider() -> float:
            if cost > 1:
                checked.set()
            return cost

        async def spend(_: int) -> None:
            nonlocal cost
            cost = 2.0

        async def outlast_the_check(_: int) -> None:
            await checked.wait()

        scheduler = Scheduler(
            _graph("A", "B", "C", edges=(("A", "C"),)),
            _Executor(A=spend, B=outlast_the_check),
            config=SchedulerConfig(max_cost_usd=1.0, cost_provider=cost_provider),
        )
        summary = await asyncio.wait_for(scheduler.run(), 5)

        assert summary.completed == ("A", "B")
        assert summary.blocked == ("C",)
        assert summary.budget_exhausted is True

    asyncio.run(scenario())


def test_the_budget_also_stops_retries() -> None:
    executor = _Executor(A=_fail)
    summary, _ = _run(
        _graph("A"),
        executor,
        max_retries=5,
        max_cost_usd=1.0,
        cost_provider=lambda: float(len(executor.starts)),
    )

    # a cost equal to the limit has not exceeded it
    assert executor.starts == ["A", "A"]
    assert summary.blocked == ("A",)
    assert summary.failed == ()


def test_overspending_on_the_last_task_is_not_an_exhausted_budget() -> None:
    executor = _Executor()
    summary, _ = _run(
        _graph("A"),
        executor,
        max_cost_usd=0.5,
        cost_provider=lambda: float(len(executor.starts)),
    )

    assert summary.completed == ("A",)
    assert summary.budget_exhausted is False


# events


def test_observer_and_store_receive_the_same_ordered_events() -> None:
    async def propose(_: int) -> None:
        handle = current_proposals()
        handle.propose_task(_spec("X"), prerequisites=("A",))
        handle.propose_dependency("X", "A")

    store = InMemoryEventStore()
    seen: list[RunEvent] = []
    scheduler = Scheduler(
        _graph("A"),
        _Executor(A=propose),
        event_store=store,
        observer=seen.append,
        run_id="mine",
    )
    summary = asyncio.run(scheduler.run())

    assert store.load("mine") == seen
    assert [event.seq for event in seen] == list(range(len(seen)))
    assert {event.run_id for event in seen} == {"mine"}
    # the proposals are stored before their proposer completes
    assert _kinds(seen) == [
        "run_started",
        "task_dispatched",
        "task_added",
        "proposal_outcome",
        "proposal_outcome",
        "task_completed",
        "task_dispatched",
        "task_completed",
        "run_finished",
    ]
    assert seen[2].proposed_by == "A"
    assert [seen[3].applied, seen[4].applied] == [True, False]
    assert (summary.run_id, summary.graph_version) == ("mine", 1)
    assert summary.duration_s > 0


def test_observer_sees_each_change_already_applied() -> None:
    states: list[tuple[str, TaskState]] = []

    def observe(event: RunEvent) -> None:
        if event.event_type in ("task_dispatched", "task_completed"):
            state = scheduler.state.state_of(event.task_id)
            states.append((event.event_type, state))
        if event.event_type == "task_added":
            states.append((event.event_type, scheduler.state.state_of("B")))

    scheduler = Scheduler(_graph(), _Executor(), observer=observe)
    scheduler.add_task(_spec("B"))
    asyncio.run(scheduler.run())

    assert states == [
        ("task_added", TaskState.PENDING),
        ("task_dispatched", TaskState.RUNNING),
        ("task_completed", TaskState.COMPLETED),
    ]


def test_a_failing_observer_does_not_affect_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(event: RunEvent) -> None:
        raise RuntimeError("telemetry down")

    scheduler = Scheduler(_graph("A"), _Executor(), observer=broken)
    summary = asyncio.run(scheduler.run())

    assert summary.completed == ("A",)
    assert "observer failed on event 0" in caplog.text


def test_run_ids_are_unique_by_default() -> None:
    first, second = (Scheduler(_graph(), _Executor()) for _ in range(2))

    assert first.run_id and second.run_id
    assert first.run_id != second.run_id


class _FailingStore(InMemoryEventStore):
    def __init__(self, fail_on: str) -> None:
        super().__init__()
        self.fail_on: str | None = fail_on

    def append(self, event: RunEvent) -> None:
        if event.event_type == self.fail_on:
            raise PersistenceError("disk full")
        super().append(event)


def test_a_mutation_that_cannot_be_stored_is_not_applied() -> None:
    graph = _graph("A", "B")
    for fail_on, mutate in (
        ("task_added", lambda s: s.add_task(_spec("X"), prerequisites=("A",))),
        ("dependency_added", lambda s: s.add_dependency("A", "B")),
    ):
        scheduler = Scheduler(graph, _Executor(), event_store=_FailingStore(fail_on))
        topology, states = _topology(graph), scheduler.state.snapshot()

        with pytest.raises(PersistenceError):
            mutate(scheduler)

        assert _topology(graph) == topology
        assert scheduler.state.snapshot() == states
        assert scheduler.graph_version == 0


def test_a_store_failure_stops_the_run_and_its_workers() -> None:
    # raised while applying a proposal, where a rejection would be swallowed
    async def propose(_: int) -> None:
        current_proposals().propose_task(_spec("X"))

    store = _FailingStore("task_added")
    executor = _Executor(A=propose, B=_hang)
    scheduler = Scheduler(_graph("A", "B"), executor, event_store=store)

    with pytest.raises(PersistenceError, match="disk full"):
        asyncio.run(scheduler.run())

    assert executor.cancelled == ["B"]
    assert executor.running == 0
    # the same scheduler can carry on once the store works again
    store.fail_on = None
    del executor.scripts["B"]
    summary = asyncio.run(scheduler.run())
    assert summary.completed == ("A", "B", "X")
    assert [event.seq for event in store.load(scheduler.run_id)] == list(
        range(len(store.load(scheduler.run_id)))
    )


# crash and resume


def _crash_dag() -> TaskGraph:
    return _graph("A", "B", "C", "D", edges=(("A", "B"), ("B", "C"), ("A", "D")))


def test_resume_reruns_only_unfinished_work_after_a_crash(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"

    async def crash() -> _Executor:
        both_started = asyncio.Event()

        async def hang(_: int) -> None:
            if {"B", "D"} <= set(executor.starts):
                both_started.set()
            await _hang(1)

        executor = _Executor(B=hang, D=hang)
        with SQLiteEventStore(db_path) as store:
            run = asyncio.create_task(
                Scheduler(
                    _crash_dag(), executor, event_store=store, run_id="crashed"
                ).run()
            )
            await both_started.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        return executor

    first = asyncio.run(crash())
    assert first.starts == ["A", "B", "D"]
    # the abandoned workers do not outlive the run
    assert sorted(first.cancelled) == ["B", "D"]

    executor = _Executor()
    with SQLiteEventStore(db_path) as store:
        before = store.load("crashed")
        assert replay_events(before).interrupted_tasks == ("B", "D")
        resumed = Scheduler.resume("crashed", store, executor)
        assert resumed.state.state_of("A") is TaskState.COMPLETED
        assert resumed.state.state_of("B") is TaskState.PENDING
        summary = asyncio.run(resumed.run())
        events = store.load("crashed")

    assert Counter(executor.starts) == {"B": 1, "C": 1, "D": 1}
    assert executor.starts.index("B") < executor.starts.index("C")
    assert summary.completed == ("A", "B", "C", "D")
    assert summary.run_id == "crashed"
    assert summary.attempts == {"A": 1, "B": 2, "C": 1, "D": 2}
    assert events[: len(before)] == before
    assert [event.seq for event in events] == list(range(len(events)))
    assert replay_events(events).finished is True


def _full_run() -> list[RunEvent]:
    async def propose(_: int) -> None:
        current_proposals().propose_task(_spec("X"), prerequisites=("A",))
        current_proposals().propose_dependency("X", "C")

    store = InMemoryEventStore()
    scheduler = Scheduler(
        _crash_dag(),
        _Executor(A=propose, B=_fail_until(2)),
        config=SchedulerConfig(max_retries=1),
        event_store=store,
        run_id="run",
    )
    asyncio.run(scheduler.run())
    return store.load("run")


_FULL_RUN = _full_run()


@pytest.mark.parametrize("length", range(1, len(_FULL_RUN) + 1))
def test_resume_finishes_the_run_from_a_crash_after_any_event(length: int) -> None:
    prefix = _FULL_RUN[:length]
    completed = {
        event.task_id for event in prefix if event.event_type == "task_completed"
    }
    store = InMemoryEventStore()
    for event in prefix:
        store.append(event)

    async def propose(_: int) -> None:
        current_proposals().propose_task(_spec("X"), prerequisites=("A",))
        current_proposals().propose_dependency("X", "C")

    executor = _Executor(A=propose)
    resumed = Scheduler.resume("run", store, executor)
    summary = asyncio.run(resumed.run())

    assert summary.completed == ("A", "B", "C", "D", "X")
    assert completed.isdisjoint(executor.starts)
    assert resumed.graph.dependencies["C"] == {"B", "X"}
    # the finished log replays to exactly what the scheduler holds
    replayed = replay_events(store.load("run"))
    assert _topology(replayed.graph) == _topology(resumed.graph)
    assert replayed.state.snapshot() == summary.states
    assert replayed.attempts == summary.attempts
    assert tuple(replayed.outcomes) == summary.proposals
    assert replayed.graph_version == resumed.graph_version


def test_a_crashed_attempt_does_not_use_up_a_retry() -> None:
    store = InMemoryEventStore()
    config = SchedulerConfig(max_retries=1)

    async def crash() -> None:
        started = asyncio.Event()

        async def hang(_: int) -> None:
            started.set()
            await _hang(1)

        scheduler = Scheduler(
            _graph("A"), _Executor(A=hang), event_store=store, run_id="r"
        )
        run = asyncio.create_task(scheduler.run())
        await started.wait()
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    asyncio.run(crash())
    executor = _Executor(A=_fail)
    summary = asyncio.run(Scheduler.resume("r", store, executor, config=config).run())

    assert executor.starts == ["A", "A"]
    assert summary.attempts == {"A": 3}


def test_failures_before_a_crash_still_count_against_the_retries() -> None:
    store = InMemoryEventStore()
    scheduler = Scheduler(
        _graph("A"),
        _Executor(A=_fail),
        config=SchedulerConfig(max_retries=5),
        event_store=store,
        run_id="r",
    )
    asyncio.run(scheduler.run())
    crashed = InMemoryEventStore()
    # started, then two failed attempts that would each be retried
    for event in store.load("r")[:5]:
        crashed.append(event)

    executor = _Executor(A=_fail)
    resumed = Scheduler.resume(
        "r", crashed, executor, config=SchedulerConfig(max_retries=2)
    )
    summary = asyncio.run(resumed.run())

    assert executor.starts == ["A"]
    assert summary.failed == ("A",)
    assert summary.attempts == {"A": 3}


def test_a_budget_stopped_run_can_be_resumed_with_more_budget() -> None:
    store = InMemoryEventStore()
    config = SchedulerConfig(max_cost_usd=0.0, cost_provider=lambda: 1.0)
    first = Scheduler(
        _graph("A"), _Executor(), config=config, event_store=store, run_id="r"
    )
    assert asyncio.run(first.run()).blocked == ("A",)

    summary = asyncio.run(Scheduler.resume("r", store, _Executor()).run())

    assert summary.completed == ("A",)
    assert summary.budget_exhausted is False


def test_resume_can_fill_in_a_graph_the_executor_already_holds() -> None:
    store = InMemoryEventStore()
    for event in _FULL_RUN[:3]:
        store.append(event)
    graph = TaskGraph()

    resumed = Scheduler.resume("run", store, _Executor(), graph=graph)

    assert resumed.graph is graph
    assert set(graph.tasks) >= {"A", "B", "C", "D"}
    with pytest.raises(ValueError, match="empty graph"):
        Scheduler.resume("run", store, _Executor(), graph=graph)


def test_resume_rejects_an_unknown_run() -> None:
    with pytest.raises(PersistenceError, match="no events stored for run nope"):
        Scheduler.resume("nope", InMemoryEventStore(), _Executor())


def test_two_schedulers_cannot_both_continue_one_run() -> None:
    store = InMemoryEventStore()
    for event in _FULL_RUN[:2]:
        store.append(event)
    first = Scheduler.resume("run", store, _Executor())
    executor = _Executor()
    second = Scheduler.resume("run", store, executor)
    asyncio.run(first.run())

    with pytest.raises(PersistenceError, match="already has event"):
        asyncio.run(second.run())

    assert executor.starts == []


# graph versions and rollback


def test_only_changes_to_the_graph_create_versions() -> None:
    scheduler = Scheduler(_graph("A", "B"), _Executor())
    assert scheduler.graph_version == 0

    scheduler.add_task(_spec("X"), prerequisites=("A", "B"))
    assert scheduler.graph_version == 1
    scheduler.add_dependency("A", "B")
    assert scheduler.graph_version == 2
    scheduler.add_dependency("A", "B")
    assert scheduler.graph_version == 2


def test_rollback_removes_an_unstarted_mutation_mid_run() -> None:
    async def scenario() -> None:
        store = InMemoryEventStore()
        a_started, release = asyncio.Event(), asyncio.Event()

        async def hold(_: int) -> None:
            a_started.set()
            await release.wait()

        graph = _graph("A", "B", edges=(("A", "B"),))
        executor = _Executor(A=hold)
        scheduler = Scheduler(graph, executor, event_store=store)
        original = _topology(graph)
        run = asyncio.create_task(scheduler.run())
        await a_started.wait()
        scheduler.add_task(_spec("X"), prerequisites=("A",))
        scheduler.add_dependency("X", "B")

        scheduler.rollback_graph(1)
        assert set(graph.tasks) == {"A", "B", "X"}
        assert graph.dependencies["B"] == {"A"}

        scheduler.rollback_graph(0)
        # in place, so everything holding the graph sees the rollback
        assert scheduler.graph is graph
        assert _topology(graph) == original
        assert "X" not in scheduler.state.snapshot()
        assert scheduler.graph_version == 4

        release.set()
        summary = await run

        assert executor.starts == ["A", "B"]
        assert summary.completed == ("A", "B")
        assert [
            (event.from_version, event.to_version)
            for event in store.load(scheduler.run_id)
            if event.event_type == "graph_rolled_back"
        ] == [(2, 1), (3, 0)]
        replayed = replay_events(store.load(scheduler.run_id))
        assert _topology(replayed.graph) == original

    asyncio.run(scenario())


def test_a_rollback_can_be_rolled_back() -> None:
    scheduler = Scheduler(_graph("A"), _Executor())
    scheduler.add_task(_spec("X"), prerequisites=("A",))
    added = _topology(scheduler.graph)
    scheduler.rollback_graph(0)
    scheduler.rollback_graph(1)

    assert _topology(scheduler.graph) == added
    assert scheduler.graph_version == 3
    assert asyncio.run(scheduler.run()).completed == ("A", "X")


@pytest.mark.parametrize("outcome", ["RUNNING", "COMPLETED", "FAILED"])
def test_rollback_refuses_to_remove_a_started_task(outcome: str) -> None:
    async def scenario() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def script(start: int) -> None:
            started.set()
            if outcome == "RUNNING":
                await release.wait()
            elif outcome == "FAILED":
                raise RuntimeError("boom")

        events: list[RunEvent] = []
        scheduler = Scheduler(
            _graph("A"), _Executor(X=script), observer=events.append
        )
        scheduler.add_task(_spec("X"))
        scheduler.add_task(_spec("Y"), prerequisites=("X",))
        run = asyncio.create_task(scheduler.run())
        await started.wait()
        if outcome != "RUNNING":
            await run
        assert scheduler.state.state_of("X").value == outcome
        topology = _topology(scheduler.graph)
        states = scheduler.state.snapshot()
        seen = len(events)

        with pytest.raises(TaskStartedError):
            scheduler.rollback_graph(0)

        assert _topology(scheduler.graph) == topology
        assert scheduler.state.snapshot() == states
        assert scheduler.graph_version == 2
        assert len(events) == seen
        release.set()
        await run

    asyncio.run(scenario())


def test_rollback_refuses_to_change_a_started_tasks_prerequisites() -> None:
    scheduler = Scheduler(_graph("A", "B"), _Executor())
    scheduler.add_dependency("A", "B")
    asyncio.run(scheduler.run())

    with pytest.raises(TaskStartedError, match="B already started"):
        scheduler.rollback_graph(0)

    assert scheduler.graph.dependencies["B"] == {"A"}


@pytest.mark.parametrize("version", [-1, 2])
def test_rollback_rejects_a_version_out_of_range(version: int) -> None:
    scheduler = Scheduler(_graph("A"), _Executor())
    scheduler.add_task(_spec("X"))

    with pytest.raises(ValueError, match="out of range"):
        scheduler.rollback_graph(version)

    assert scheduler.graph_version == 1


def test_rollback_to_the_current_version_changes_nothing() -> None:
    events: list[RunEvent] = []
    scheduler = Scheduler(_graph("A"), _Executor(), observer=events.append)
    scheduler.add_task(_spec("X"))
    scheduler.rollback_graph(1)

    assert scheduler.graph_version == 1
    assert _kinds(events) == ["run_started", "task_added"]


def test_a_resumed_run_can_roll_back_to_a_version_from_before_the_crash() -> None:
    store = InMemoryEventStore()
    scheduler = Scheduler(_graph("A"), _Executor(), event_store=store, run_id="r")
    scheduler.add_task(_spec("X"))

    resumed = Scheduler.resume("r", store, _Executor())
    resumed.rollback_graph(0)

    assert asyncio.run(resumed.run()).completed == ("A",)
    assert replay_events(store.load("r"), until_graph_version=1).graph.tasks.keys() == {
        "A",
        "X",
    }


def test_failed_tasks_can_be_tried_again_on_a_resumed_run() -> None:
    store = InMemoryEventStore()
    graph = _graph("a", "b", "c", edges=(("a", "b"),))
    first = Scheduler(graph, _Executor(a=_fail), event_store=store, run_id="r")
    asyncio.run(first.run())

    # a fresh set of attempts, so the retry limit starts over
    executor = _Executor(a=_fail_until(2))
    config = SchedulerConfig(max_retries=1)
    resumed = Scheduler.resume("r", store, executor, config=config)
    assert resumed.retry_failed() == ("a",)
    summary = asyncio.run(resumed.run())

    assert executor.starts == ["a", "a", "b"]
    assert summary.completed == ("a", "b", "c")
    assert summary.attempts == {"a": 3, "b": 1, "c": 1}
    replayed = replay_events(store.load("r"))
    assert replayed.state.snapshot() == summary.states
    assert replayed.failures == {"a": 1}


def test_a_failure_stays_final_without_retry_failed() -> None:
    store = InMemoryEventStore()
    first = Scheduler(_graph("a"), _Executor(a=_fail), event_store=store, run_id="r")
    asyncio.run(first.run())

    executor = _Executor()
    assert asyncio.run(Scheduler.resume("r", store, executor).run()).failed == ("a",)
    assert executor.starts == []
