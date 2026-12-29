import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .proposals import MutationProposal
from .state import ExecutionState, TaskState


class PersistenceError(DagvoraError, RuntimeError):
    pass


@dataclass(frozen=True)
class ProposalOutcome:
    proposal: MutationProposal
    applied: bool
    # none when applied; the error class name and message when rejected
    reason: str | None = None


class BaseRunEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    # position in the run's log: starts at 0 and has no gaps
    seq: int = Field(ge=0)
    run_id: str = Field(min_length=1)
    timestamp: float
    # the version in force once this event has been applied
    graph_version: int = Field(ge=0)


class RunStartedEvent(BaseRunEvent):
    event_type: Literal["run_started"] = "run_started"
    tasks: tuple[TaskSpec, ...] = ()
    # each edge is (prerequisite id, dependent id)
    edges: tuple[tuple[str, str], ...] = ()
    # only the tasks that did not start out pending
    initial_states: tuple[tuple[str, TaskState], ...] = ()


class TaskAddedEvent(BaseRunEvent):
    event_type: Literal["task_added"] = "task_added"
    task: TaskSpec
    prerequisites: tuple[str, ...] = ()
    # none when the change was made directly instead of by a worker's proposal
    proposed_by: str | None = None


class DependencyAddedEvent(BaseRunEvent):
    event_type: Literal["dependency_added"] = "dependency_added"
    prerequisite_id: str
    dependent_id: str
    proposed_by: str | None = None


class ProposalOutcomeEvent(BaseRunEvent):
    event_type: Literal["proposal_outcome"] = "proposal_outcome"
    proposal: MutationProposal
    applied: bool
    reason: str | None = None


class TaskDispatchedEvent(BaseRunEvent):
    event_type: Literal["task_dispatched"] = "task_dispatched"
    task_id: str
    attempt: int = Field(ge=1)


class TaskAttemptFailedEvent(BaseRunEvent):
    event_type: Literal["task_attempt_failed"] = "task_attempt_failed"
    task_id: str
    attempt: int = Field(ge=1)
    error: str
    will_retry: bool
    timed_out: bool = False


class TaskCompletedEvent(BaseRunEvent):
    event_type: Literal["task_completed"] = "task_completed"
    task_id: str
    attempt: int = Field(ge=1)
    duration_s: float


class TaskFailedEvent(BaseRunEvent):
    # always follows the attempt failure that will not be retried
    event_type: Literal["task_failed"] = "task_failed"
    task_id: str
    attempts: int = Field(ge=1)
    error: str
    timed_out: bool = False


class GraphRolledBackEvent(BaseRunEvent):
    # a rollback is a new version whose topology equals to_version's, so
    # versions only ever increase
    event_type: Literal["graph_rolled_back"] = "graph_rolled_back"
    from_version: int = Field(ge=0)
    to_version: int = Field(ge=0)


class RunFinishedEvent(BaseRunEvent):
    event_type: Literal["run_finished"] = "run_finished"
    completed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    budget_exhausted: bool = False


RunEvent = Annotated[
    RunStartedEvent
    | TaskAddedEvent
    | DependencyAddedEvent
    | ProposalOutcomeEvent
    | TaskDispatchedEvent
    | TaskAttemptFailedEvent
    | TaskCompletedEvent
    | TaskFailedEvent
    | GraphRolledBackEvent
    | RunFinishedEvent,
    Field(discriminator="event_type"),
]

RunEventAdapter: TypeAdapter[RunEvent] = TypeAdapter(RunEvent)

# each of these produces exactly one new graph version
GraphMutationEvent = TaskAddedEvent | DependencyAddedEvent | GraphRolledBackEvent


class EventStore(Protocol):
    def append(self, event: RunEvent) -> None:
        # must reject a seq that the run already has, so two schedulers cannot
        # both write one run
        ...

    def load(self, run_id: str) -> list[RunEvent]:
        # in seq order; empty for an unknown run
        ...

    def list_runs(self) -> list[str]:
        # oldest first
        ...


def _conflict(event: RunEvent) -> PersistenceError:
    return PersistenceError(f"run {event.run_id} already has event {event.seq}")


class InMemoryEventStore:
    def __init__(self) -> None:
        self._runs: dict[str, dict[int, RunEvent]] = {}

    def append(self, event: RunEvent) -> None:
        events = self._runs.setdefault(event.run_id, {})
        if event.seq in events:
            raise _conflict(event)
        events[event.seq] = event

    def load(self, run_id: str) -> list[RunEvent]:
        events = self._runs.get(run_id, {})
        return [events[seq] for seq in sorted(events)]

    def list_runs(self) -> list[str]:
        return list(self._runs)


class SQLiteEventStore:
    def __init__(self, db_path: Path | str) -> None:
        # autocommit makes every append its own transaction
        self._connection = sqlite3.connect(db_path, isolation_level=None)
        try:
            # a wal commit survives a process crash without an fsync; a power
            # loss can drop the newest events but cannot corrupt the log
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS run_events (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    PRIMARY KEY (run_id, seq)
                )
                """
            )
        except BaseException:
            self._connection.close()
            raise

    def append(self, event: RunEvent) -> None:
        try:
            self._connection.execute(
                "INSERT INTO run_events (run_id, seq, event_type, payload, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    event.run_id,
                    event.seq,
                    event.event_type,
                    event.model_dump_json(),
                    event.timestamp,
                ),
            )
        except sqlite3.IntegrityError as error:
            raise _conflict(event) from error

    def load(self, run_id: str) -> list[RunEvent]:
        rows = self._connection.execute(
            "SELECT payload FROM run_events WHERE run_id = ? ORDER BY seq", (run_id,)
        )
        return [RunEventAdapter.validate_json(payload) for (payload,) in rows]

    def list_runs(self) -> list[str]:
        rows = self._connection.execute(
            "SELECT run_id FROM run_events GROUP BY run_id ORDER BY MIN(rowid)"
        )
        return [run_id for (run_id,) in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class ReplayedRun:
    run_id: str
    graph: TaskGraph
    state: ExecutionState
    graph_version: int
    next_seq: int
    outcomes: list[ProposalOutcome]
    # dispatches per task, counting any that a crash interrupted
    attempts: dict[str, int]
    # running when the log ended; now pending
    interrupted_tasks: tuple[str, ...]
    # the log ends with a finished run
    finished: bool
    # failed attempts per task since it was last reopened; an interrupted attempt
    # is not a failure, so it does not use up a retry
    failures: dict[str, int] = field(default_factory=dict)
    # tasks with at least one attempt that timed out
    timed_out: tuple[str, ...] = ()


def graph_at(events: Iterable[RunEvent], version: int) -> TaskGraph:
    # events may be a whole log or only its start and mutation events
    started: RunStartedEvent | None = None
    mutations: list[GraphMutationEvent] = []
    for event in events:
        if isinstance(event, RunStartedEvent):
            started = event
        elif isinstance(event, GraphMutationEvent):
            mutations.append(event)
    if started is None:
        raise PersistenceError("event log has no run_started event")
    if not 0 <= version <= len(mutations):
        raise ValueError(
            f"graph version {version} is out of range: 0 to {len(mutations)}"
        )

    # walk back to version 0; a rollback jumps straight to its target, which
    # skips the mutations it undid
    changes: list[TaskAddedEvent | DependencyAddedEvent] = []
    while version > 0:
        mutation = mutations[version - 1]
        if isinstance(mutation, GraphRolledBackEvent):
            version = mutation.to_version
        else:
            changes.append(mutation)
            version -= 1

    graph = TaskGraph()
    for task in started.tasks:
        graph.add_task(task)
    for prerequisite_id, dependent_id in started.edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    for change in reversed(changes):
        if isinstance(change, TaskAddedEvent):
            graph.add_task(change.task)
            for prerequisite_id in change.prerequisites:
                graph.add_dependency(prerequisite_id, change.task.id)
        else:
            graph.add_dependency(change.prerequisite_id, change.dependent_id)
    return graph


_PATHS_FROM_PENDING = {
    TaskState.PENDING: (),
    TaskState.READY: (TaskState.READY,),
    TaskState.RUNNING: (TaskState.READY, TaskState.RUNNING),
    TaskState.COMPLETED: (TaskState.READY, TaskState.RUNNING, TaskState.COMPLETED),
    TaskState.FAILED: (TaskState.READY, TaskState.RUNNING, TaskState.FAILED),
}


def _advance(state: ExecutionState, task_id: str, target: TaskState) -> None:
    for next_state in _PATHS_FROM_PENDING[target]:
        state.transition(task_id, next_state)


def hold_for_prerequisite(
    state: ExecutionState, prerequisite_id: str, dependent_id: str
) -> None:
    # a ready task that gains an unfinished prerequisite must wait again
    if (
        state.state_of(dependent_id) is TaskState.READY
        and state.state_of(prerequisite_id) is not TaskState.COMPLETED
    ):
        state.transition(dependent_id, TaskState.PENDING)


def sync_state(state: ExecutionState, old: TaskGraph, new: TaskGraph) -> None:
    # brings the tracked ids and readiness in line with a rolled back graph
    for task_id in old.tasks.keys() - new.tasks.keys():
        state.forget(task_id)
    for task_id in new.tasks.keys() - old.tasks.keys():
        state.register(task_id)
    for dependent_id, prerequisite_ids in new.dependencies.items():
        for prerequisite_id in prerequisite_ids:
            hold_for_prerequisite(state, prerequisite_id, dependent_id)


def _check_log(events: Sequence[RunEvent]) -> None:
    if not events:
        raise PersistenceError("cannot replay an empty event log")
    if not isinstance(events[0], RunStartedEvent):
        raise PersistenceError(
            f"event log must begin with run_started, not {events[0].event_type}"
        )
    version = 0
    for position, event in enumerate(events):
        if event.run_id != events[0].run_id:
            raise PersistenceError(
                f"event log mixes runs {events[0].run_id} and {event.run_id}"
            )
        if event.seq != events[0].seq + position:
            raise PersistenceError(
                f"event log for run {event.run_id} is not contiguous at "
                f"seq {event.seq}"
            )
        if position > 0 and isinstance(event, RunStartedEvent):
            raise PersistenceError(f"run {event.run_id} started twice")
        version += isinstance(event, GraphMutationEvent)
        if event.graph_version != version:
            raise PersistenceError(
                f"event {event.seq} of run {event.run_id} has graph version "
                f"{event.graph_version}, expected {version}"
            )


def replay_events(
    events: Sequence[RunEvent], *, until_graph_version: int | None = None
) -> ReplayedRun:
    # with until_graph_version, replays up to the last event of that version,
    # so the result is the run as it stood just before the next mutation
    _check_log(events)
    if until_graph_version is not None:
        latest = events[-1].graph_version
        if not 0 <= until_graph_version <= latest:
            raise ValueError(
                f"graph version {until_graph_version} is out of range: 0 to {latest}"
            )
        events = [
            event for event in events if event.graph_version <= until_graph_version
        ]

    graph = TaskGraph()
    state = ExecutionState()
    graph_events: list[RunEvent] = []
    outcomes: list[ProposalOutcome] = []
    attempts: dict[str, int] = {}
    failures: dict[str, int] = {}
    timed_out: set[str] = set()

    for event in events:
        match event:
            case RunStartedEvent():
                graph_events.append(event)
                graph = graph_at(graph_events, 0)
                for task_id in graph.tasks:
                    state.register(task_id)
                for task_id, initial_state in event.initial_states:
                    _advance(state, task_id, initial_state)
            case TaskAddedEvent():
                graph_events.append(event)
                graph.add_task(event.task)
                for prerequisite_id in event.prerequisites:
                    graph.add_dependency(prerequisite_id, event.task.id)
                state.register(event.task.id)
            case DependencyAddedEvent():
                graph_events.append(event)
                graph.add_dependency(event.prerequisite_id, event.dependent_id)
                hold_for_prerequisite(
                    state, event.prerequisite_id, event.dependent_id
                )
            case GraphRolledBackEvent():
                graph_events.append(event)
                target = graph_at(graph_events, event.graph_version)
                sync_state(state, graph, target)
                graph = target
            case ProposalOutcomeEvent():
                outcomes.append(
                    ProposalOutcome(event.proposal, event.applied, event.reason)
                )
            case TaskDispatchedEvent():
                if state.state_of(event.task_id) is TaskState.FAILED:
                    # Scheduler.retry_failed asked for it again
                    state.reopen_failed(event.task_id)
                    failures.pop(event.task_id, None)
                # still running here when a crash cut off its last attempt
                state.reset_to_pending(event.task_id)
                _advance(state, event.task_id, TaskState.RUNNING)
                attempts[event.task_id] = event.attempt
            case TaskAttemptFailedEvent():
                failures[event.task_id] = failures.get(event.task_id, 0) + 1
                if event.timed_out:
                    timed_out.add(event.task_id)
                if event.will_retry:
                    state.reset_to_pending(event.task_id)
                else:
                    # settled here, so a crash before task_failed is written
                    # cannot buy the task another attempt
                    state.transition(event.task_id, TaskState.FAILED)
            case TaskCompletedEvent():
                state.transition(event.task_id, TaskState.COMPLETED)
            case TaskFailedEvent() | RunFinishedEvent():
                pass

    interrupted = tuple(sorted(state.ids_in(TaskState.RUNNING)))
    for task_id in interrupted:
        state.reset_to_pending(task_id)
    return ReplayedRun(
        run_id=events[0].run_id,
        graph=graph,
        state=state,
        graph_version=events[-1].graph_version,
        next_seq=events[-1].seq + 1,
        outcomes=outcomes,
        attempts=attempts,
        interrupted_tasks=interrupted,
        finished=isinstance(events[-1], RunFinishedEvent),
        failures=failures,
        timed_out=tuple(sorted(timed_out)),
    )
