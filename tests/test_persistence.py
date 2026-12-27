import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dagvora.exceptions import InvalidTransitionError, MissingTaskError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.persistence import (
    BaseRunEvent,
    DependencyAddedEvent,
    EventStore,
    GraphRolledBackEvent,
    InMemoryEventStore,
    PersistenceError,
    ProposalOutcome,
    ProposalOutcomeEvent,
    RunEvent,
    RunEventAdapter,
    RunFinishedEvent,
    RunStartedEvent,
    SQLiteEventStore,
    TaskAddedEvent,
    TaskAttemptFailedEvent,
    TaskCompletedEvent,
    TaskDispatchedEvent,
    TaskFailedEvent,
    replay_events,
)
from dagvora.proposals import AddDependencyProposal, AddTaskProposal
from dagvora.state import ExecutionState, TaskState


def _spec(task_id: str) -> TaskSpec:
    return TaskSpec(id=task_id, title=f"title {task_id}")


class _Log:
    # builds a contiguous log, tracking seq and graph version
    def __init__(self, run_id: str = "run") -> None:
        self.run_id = run_id
        self.version = 0
        self.events: list[RunEvent] = []

    def add(self, event_type: type[BaseRunEvent], **fields: Any) -> "_Log":
        self.version += event_type in (
            TaskAddedEvent,
            DependencyAddedEvent,
            GraphRolledBackEvent,
        )
        self.events.append(
            event_type(
                seq=len(self.events),
                run_id=self.run_id,
                timestamp=100.0 + len(self.events),
                graph_version=self.version,
                **fields,
            )
        )
        return self

    def start(self, *task_ids: str, edges: tuple[tuple[str, str], ...] = ()) -> "_Log":
        return self.add(
            RunStartedEvent, tasks=tuple(map(_spec, task_ids)), edges=edges
        )

    def dispatch(self, task_id: str, attempt: int = 1) -> "_Log":
        return self.add(TaskDispatchedEvent, task_id=task_id, attempt=attempt)

    def complete(self, task_id: str, attempt: int = 1) -> "_Log":
        return self.add(
            TaskCompletedEvent, task_id=task_id, attempt=attempt, duration_s=0.5
        )

    def fail(
        self, task_id: str, attempt: int, *, retry: bool, timed_out: bool = False
    ) -> "_Log":
        return self.add(
            TaskAttemptFailedEvent,
            task_id=task_id,
            attempt=attempt,
            error="RuntimeError: boom",
            will_retry=retry,
            timed_out=timed_out,
        )


def _edges(graph: TaskGraph) -> set[tuple[str, str]]:
    edges = {
        (prerequisite_id, dependent_id)
        for dependent_id, prerequisite_ids in graph.dependencies.items()
        for prerequisite_id in prerequisite_ids
    }
    mirrored = {
        (prerequisite_id, dependent_id)
        for prerequisite_id, dependent_ids in graph.dependents.items()
        for dependent_id in dependent_ids
    }
    assert edges == mirrored
    return edges


def _one_of_each() -> list[RunEvent]:
    log = _Log().add(
        RunStartedEvent,
        tasks=(TaskSpec(id="A", title="ünïcode ✓", description="line\nbreak"),),
        edges=(("A", "B"),),
        initial_states=(("A", TaskState.COMPLETED),),
    )
    log.add(TaskAddedEvent, task=_spec("X"), prerequisites=("A",), proposed_by="A")
    log.add(DependencyAddedEvent, prerequisite_id="X", dependent_id="B")
    log.add(
        ProposalOutcomeEvent,
        proposal=AddTaskProposal(
            proposed_by="A", task=_spec("X"), prerequisites=("A",)
        ),
        applied=True,
    )
    log.add(
        ProposalOutcomeEvent,
        proposal=AddDependencyProposal(
            proposed_by="A", prerequisite_id="B", dependent_id="A"
        ),
        applied=False,
        reason="CycleError: no",
    )
    log.dispatch("X").fail("X", 1, retry=False, timed_out=True).complete("A")
    log.add(TaskFailedEvent, task_id="X", attempts=1, error="late", timed_out=True)
    log.add(GraphRolledBackEvent, from_version=2, to_version=1)
    log.add(
        RunFinishedEvent,
        completed=("A",),
        failed=("X",),
        blocked=("B",),
        budget_exhausted=True,
    )
    return log.events


_EVENTS = _one_of_each()


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[EventStore]:
    if request.param == "memory":
        yield InMemoryEventStore()
    else:
        with SQLiteEventStore(tmp_path / "runs.db") as sqlite_store:
            yield sqlite_store


# events


def test_the_samples_cover_every_event_type() -> None:
    schema = RunEventAdapter.json_schema()

    assert {event.event_type for event in _EVENTS} == set(
        schema["discriminator"]["mapping"]
    )


@pytest.mark.parametrize(
    "event", _EVENTS, ids=[f"{event.seq}-{event.event_type}" for event in _EVENTS]
)
def test_every_event_round_trips_through_json(event: RunEvent) -> None:
    loaded = RunEventAdapter.validate_json(RunEventAdapter.dump_json(event))

    assert loaded == event
    assert type(loaded) is type(event)


def test_events_are_frozen() -> None:
    with pytest.raises(ValidationError):
        _EVENTS[0].seq = 7


def test_an_unknown_event_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RunEventAdapter.validate_json(
            '{"event_type":"nope","seq":0,"run_id":"r","timestamp":0,'
            '"graph_version":0}'
        )


# stores


def test_store_returns_events_in_seq_order(store: EventStore) -> None:
    for event in _EVENTS:
        store.append(event)

    assert store.load("run") == _EVENTS


def test_store_keeps_runs_apart_and_lists_them_oldest_first(
    store: EventStore,
) -> None:
    zeta, alpha = _Log("zeta").start("A"), _Log("alpha").start("B")
    store.append(zeta.events[0])
    store.append(alpha.events[0])
    store.append(zeta.dispatch("A").events[1])

    assert store.list_runs() == ["zeta", "alpha"]
    assert store.load("zeta") == zeta.events
    assert store.load("alpha") == alpha.events


def test_store_loads_nothing_for_an_unknown_run(store: EventStore) -> None:
    assert store.load("missing") == []
    assert store.list_runs() == []


def test_store_rejects_a_seq_it_already_has(store: EventStore) -> None:
    first = _Log().start("A").events[0]
    store.append(first)

    with pytest.raises(PersistenceError, match="already has event 0"):
        store.append(_Log().start("B").events[0])

    assert store.load("run") == [first]


def test_a_loaded_list_is_a_copy(store: EventStore) -> None:
    store.append(_Log().start("A").events[0])
    store.load("run").clear()

    assert len(store.load("run")) == 1


def test_sqlite_events_survive_reopening_the_file(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    with SQLiteEventStore(db_path) as writer:
        for event in _EVENTS:
            writer.append(event)

    with SQLiteEventStore(str(db_path)) as reader:
        assert reader.load("run") == _EVENTS
        assert reader.list_runs() == ["run"]


def test_sqlite_uses_wal_and_the_documented_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    with SQLiteEventStore(db_path) as store:
        store.append(_EVENTS[0])
        # a second connection reads while the writer is still open
        connection = sqlite3.connect(db_path)
        try:
            mode = connection.execute("PRAGMA journal_mode").fetchone()
            columns = connection.execute("PRAGMA table_info(run_events)").fetchall()
            row = connection.execute(
                "SELECT run_id, seq, event_type, timestamp FROM run_events"
            ).fetchone()
        finally:
            connection.close()

    assert mode == ("wal",)
    assert [(column[1], column[2]) for column in columns] == [
        ("run_id", "TEXT"),
        ("seq", "INTEGER"),
        ("event_type", "TEXT"),
        ("payload", "TEXT"),
        ("timestamp", "REAL"),
    ]
    assert row == ("run", 0, "run_started", 100.0)


def test_sqlite_is_closed_by_its_context_manager(tmp_path: Path) -> None:
    with SQLiteEventStore(tmp_path / "runs.db") as store:
        pass

    with pytest.raises(sqlite3.ProgrammingError):
        store.load("run")


# state helpers


def test_reset_to_pending_undoes_a_running_task() -> None:
    state = ExecutionState(("A",))
    state.transition("A", TaskState.READY)
    state.transition("A", TaskState.RUNNING)

    state.reset_to_pending("A")

    assert state.state_of("A") is TaskState.PENDING


@pytest.mark.parametrize("terminal", [TaskState.COMPLETED, TaskState.FAILED])
def test_a_terminal_task_cannot_be_reset_or_forgotten(terminal: TaskState) -> None:
    state = ExecutionState(("A",))
    for next_state in (TaskState.READY, TaskState.RUNNING, terminal):
        state.transition("A", next_state)

    with pytest.raises(InvalidTransitionError):
        state.reset_to_pending("A")
    with pytest.raises(InvalidTransitionError):
        state.forget("A")

    assert state.state_of("A") is terminal


def test_forget_drops_an_unstarted_task() -> None:
    state = ExecutionState(("A", "B"))
    state.forget("A")

    assert state.snapshot() == {"B": TaskState.PENDING}
    with pytest.raises(MissingTaskError):
        state.forget("A")


# replay


def test_replay_rebuilds_graph_state_and_counters() -> None:
    log = _Log().start("A", "B", "C", edges=(("A", "B"),))
    log.dispatch("A").dispatch("C")
    proposal = AddTaskProposal(proposed_by="A", task=_spec("X"), prerequisites=("A",))
    log.add(TaskAddedEvent, task=proposal.task, prerequisites=("A",), proposed_by="A")
    log.add(ProposalOutcomeEvent, proposal=proposal, applied=True)
    log.add(DependencyAddedEvent, prerequisite_id="X", dependent_id="B")
    log.complete("A").fail("C", 1, retry=True, timed_out=True)
    log.dispatch("C", 2).fail("C", 2, retry=False)
    log.add(TaskFailedEvent, task_id="C", attempts=2, error="RuntimeError: boom")

    replayed = replay_events(log.events)

    assert list(replayed.graph.tasks) == ["A", "B", "C", "X"]
    assert _edges(replayed.graph) == {("A", "B"), ("A", "X"), ("X", "B")}
    assert replayed.state.snapshot() == {
        "A": TaskState.COMPLETED,
        "B": TaskState.PENDING,
        "C": TaskState.FAILED,
        "X": TaskState.PENDING,
    }
    assert replayed.run_id == "run"
    assert replayed.graph_version == 2
    assert replayed.next_seq == len(log.events)
    assert replayed.outcomes == [ProposalOutcome(proposal, applied=True)]
    assert replayed.attempts == {"A": 1, "C": 2}
    assert replayed.failures == {"C": 2}
    assert replayed.timed_out == ("C",)
    assert replayed.interrupted_tasks == ()
    assert replayed.finished is False


def test_replay_resets_tasks_that_were_running_at_the_crash() -> None:
    log = _Log().start("A", "B", "C").dispatch("B").dispatch("A").dispatch("C")
    replayed = replay_events(log.complete("C").events)

    assert replayed.interrupted_tasks == ("A", "B")
    assert replayed.state.ids_in(TaskState.PENDING) == {"A", "B"}
    assert replayed.state.state_of("C") is TaskState.COMPLETED
    assert replayed.failures == {}


def test_replay_accepts_a_redispatch_after_an_earlier_crash() -> None:
    log = _Log().start("A").dispatch("A", 1).dispatch("A", 2).complete("A", 2)
    replayed = replay_events(log.events)

    assert replayed.interrupted_tasks == ()
    assert replayed.attempts == {"A": 2}
    assert replayed.state.state_of("A") is TaskState.COMPLETED


def test_replay_treats_a_final_attempt_failure_as_failed_without_its_event() -> None:
    log = _Log().start("A").dispatch("A").fail("A", 1, retry=False)
    replayed = replay_events(log.events)

    assert replayed.state.state_of("A") is TaskState.FAILED
    assert replayed.interrupted_tasks == ()


def test_replay_restores_initial_states() -> None:
    log = _Log().add(
        RunStartedEvent,
        tasks=(_spec("A"), _spec("B"), _spec("C")),
        initial_states=(("A", TaskState.COMPLETED), ("B", TaskState.READY)),
    )
    log.add(DependencyAddedEvent, prerequisite_id="C", dependent_id="B")
    ready_until_edge = replay_events(log.events, until_graph_version=0)

    assert ready_until_edge.state.snapshot() == {
        "A": TaskState.COMPLETED,
        "B": TaskState.READY,
        "C": TaskState.PENDING,
    }
    assert replay_events(log.events).state.state_of("B") is TaskState.PENDING


def _versioned_log() -> _Log:
    log = _Log().start("A", "B")
    log.add(TaskAddedEvent, task=_spec("X"), prerequisites=("A",))
    log.add(DependencyAddedEvent, prerequisite_id="X", dependent_id="B")
    log.dispatch("A")
    log.add(GraphRolledBackEvent, from_version=2, to_version=0)
    log.add(TaskAddedEvent, task=_spec("Y"))
    log.add(GraphRolledBackEvent, from_version=4, to_version=2)
    log.add(GraphRolledBackEvent, from_version=5, to_version=4)
    return log


@pytest.mark.parametrize(
    ("version", "tasks", "edges"),
    [
        (0, {"A", "B"}, set()),
        (1, {"A", "B", "X"}, {("A", "X")}),
        (2, {"A", "B", "X"}, {("A", "X"), ("X", "B")}),
        (3, {"A", "B"}, set()),
        (4, {"A", "B", "Y"}, set()),
        # rolling back past a rollback brings the removed work back
        (5, {"A", "B", "X"}, {("A", "X"), ("X", "B")}),
        (6, {"A", "B", "Y"}, set()),
    ],
)
def test_replay_rebuilds_the_graph_at_any_version(
    version: int, tasks: set[str], edges: set[tuple[str, str]]
) -> None:
    replayed = replay_events(_versioned_log().events, until_graph_version=version)

    assert replayed.graph_version == version
    assert set(replayed.graph.tasks) == tasks
    assert _edges(replayed.graph) == edges
    assert set(replayed.state.snapshot()) == tasks


def test_replay_at_a_version_includes_what_ran_during_it() -> None:
    events = _versioned_log().events

    assert replay_events(events, until_graph_version=1).interrupted_tasks == ()
    assert replay_events(events, until_graph_version=2).interrupted_tasks == ("A",)


@pytest.mark.parametrize("version", [-1, 7])
def test_replay_rejects_a_version_out_of_range(version: int) -> None:
    with pytest.raises(ValueError, match="out of range"):
        replay_events(_versioned_log().events, until_graph_version=version)


def test_replay_reports_whether_the_log_ends_finished() -> None:
    log = _Log().start("A").add(RunFinishedEvent, blocked=("A",))
    assert replay_events(log.events).finished is True

    log.dispatch("A")
    assert replay_events(log.events).finished is False


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (lambda events: [], "empty"),
        (lambda events: events[1:], "must begin with run_started"),
        (lambda events: [events[0], events[2]], "not contiguous"),
        (
            lambda events: [
                events[0],
                events[1].model_copy(update={"run_id": "other"}),
            ],
            "mixes runs",
        ),
        (
            lambda events: [events[0], events[0].model_copy(update={"seq": 1})],
            "started twice",
        ),
        (
            lambda events: [
                events[0],
                events[1].model_copy(update={"graph_version": 3}),
            ],
            "expected 0",
        ),
    ],
    ids=["empty", "headless", "gap", "mixed-runs", "two-starts", "bad-version"],
)
def test_replay_rejects_a_damaged_log(
    spoil: Callable[[list[RunEvent]], list[RunEvent]], message: str
) -> None:
    events = _Log().start("A").dispatch("A").complete("A").events

    with pytest.raises(PersistenceError, match=message):
        replay_events(spoil(events))
