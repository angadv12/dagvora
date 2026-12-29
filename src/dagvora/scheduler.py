import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, Self, TypeVar

from .exceptions import (
    CycleError,
    DagvoraError,
    DuplicateTaskError,
    MissingTaskError,
    TaskStartedError,
)
from .graph import TaskGraph
from .models import TaskSpec
from .persistence import (
    BaseRunEvent,
    DependencyAddedEvent,
    EventStore,
    GraphMutationEvent,
    GraphRolledBackEvent,
    PersistenceError,
    ProposalOutcome,
    ProposalOutcomeEvent,
    RunEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TaskAddedEvent,
    TaskAttemptFailedEvent,
    TaskCompletedEvent,
    TaskDispatchedEvent,
    TaskFailedEvent,
    graph_at,
    hold_for_prerequisite,
    replay_events,
    sync_state,
)
from .proposals import (
    AddTaskProposal,
    ProposalHandle,
    ProposalQueue,
    bind_proposals,
)
from .state import ExecutionState, TaskState

_logger = logging.getLogger(__name__)

_Event = TypeVar("_Event", bound=BaseRunEvent)


class Executor(Protocol):
    async def execute(self, spec: TaskSpec) -> None:
        ...


@dataclass(frozen=True)
class SchedulerConfig:
    # none means unlimited
    max_concurrency: int | None = None
    # applies to each attempt, not to the task as a whole
    task_timeout_s: float | None = None
    # extra attempts after the first failure
    max_retries: int = 0
    # doubles after every failure of the same task
    retry_backoff_s: float = 0.0
    # work stops being dispatched once cost_provider reports more than this
    max_cost_usd: float | None = None
    cost_provider: Callable[[], float] | None = None

    def __post_init__(self) -> None:
        # written as "not valid" so that nan is rejected too
        if self.max_concurrency is not None and not self.max_concurrency >= 1:
            raise ValueError("max_concurrency must be at least 1")
        if self.task_timeout_s is not None and not self.task_timeout_s > 0:
            raise ValueError("task_timeout_s must be positive")
        if not self.max_retries >= 0:
            raise ValueError("max_retries cannot be negative")
        if not self.retry_backoff_s >= 0:
            raise ValueError("retry_backoff_s cannot be negative")
        if self.max_cost_usd is not None:
            if not self.max_cost_usd >= 0:
                raise ValueError("max_cost_usd cannot be negative")
            if self.cost_provider is None:
                # without a cost to compare, the limit would silently do nothing
                raise ValueError("max_cost_usd needs a cost_provider")

    def retry_delay_s(self, failures: int) -> float:
        if self.retry_backoff_s == 0:
            return 0.0
        return self.retry_backoff_s * 2 ** (failures - 1)


@dataclass(frozen=True)
class RunSummary:
    completed: tuple[str, ...]
    failed: tuple[str, ...]
    blocked: tuple[str, ...]
    states: Mapping[str, TaskState]
    # one outcome per proposal drained during this run, applied or rejected,
    # in submission order
    proposals: tuple[ProposalOutcome, ...] = ()
    run_id: str = ""
    graph_version: int = 0
    # dispatches per task, over the whole run including before a resume
    attempts: Mapping[str, int] = field(default_factory=dict)
    # tasks with at least one timed out attempt, even if a retry succeeded
    timed_out: tuple[str, ...] = ()
    # true when ready work was held back because of the budget
    budget_exhausted: bool = False
    # this call to run only
    duration_s: float = 0.0


@dataclass
class _Attempt:
    # _execute fills in the outcome fields; the run loop reads them on settling
    task_id: str
    number: int
    started_at: float
    finished_at: float = 0.0
    timed_out: bool = False


def _describe(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}"
    # a lone surrogate, such as one from an undecodable file name, cannot be
    # stored as json
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _replace_topology(graph: TaskGraph, source: TaskGraph) -> None:
    # in place, because executors and planners hold a reference to the graph
    for current, new in (
        (graph.tasks, source.tasks),
        (graph.dependencies, source.dependencies),
        (graph.dependents, source.dependents),
    ):
        current.clear()
        current.update(new)


class Scheduler:
    def __init__(
        self,
        graph: TaskGraph,
        executor: Executor,
        state: ExecutionState | None = None,
        *,
        config: SchedulerConfig | None = None,
        event_store: EventStore | None = None,
        observer: Callable[[RunEvent], None] | None = None,
        run_id: str | None = None,
    ) -> None:
        self._graph = graph
        self._executor = executor
        self._state = (
            state if state is not None else ExecutionState(graph.tasks.keys())
        )
        self._config = config if config is not None else SchedulerConfig()
        self._event_store = event_store
        # told about each event after it is stored and applied
        self._observer = observer
        self._run_id = run_id or uuid.uuid4().hex
        self._next_seq = 0
        self._graph_version = 0
        # the start and mutation events, from which any version can be rebuilt
        self._graph_events: list[RunEvent] = []
        self._attempts: dict[str, int] = {}
        self._failures: dict[str, int] = {}
        self._timed_out: set[str] = set()
        # outcomes from before a crash, reported by the next run to finish
        self._carried_outcomes: list[ProposalOutcome] = []
        # loop time before which a failed task must not be retried
        self._retry_at: dict[str, float] = {}
        # set only while run is parked waiting for work to finish
        self._wakeup: asyncio.Future[None] | None = None
        # workers only enqueue here; run drains and applies the proposals
        self._proposals = ProposalQueue(on_submit=self._wake)

    @classmethod
    def resume(
        cls,
        run_id: str,
        store: EventStore,
        executor: Executor,
        *,
        config: SchedulerConfig | None = None,
        observer: Callable[[RunEvent], None] | None = None,
        graph: TaskGraph | None = None,
    ) -> Self:
        # pass an empty graph to have it filled in, for an executor that needs
        # a reference to the live graph before the scheduler exists
        if graph is not None and graph.tasks:
            raise ValueError("resume needs an empty graph to fill in")
        events = store.load(run_id)
        if not events:
            raise PersistenceError(f"no events stored for run {run_id}")
        replayed = replay_events(events)
        if graph is None:
            graph = replayed.graph
        else:
            _replace_topology(graph, replayed.graph)
        scheduler = cls(
            graph,
            executor,
            replayed.state,
            config=config,
            event_store=store,
            observer=observer,
            run_id=run_id,
        )
        scheduler._next_seq = replayed.next_seq
        scheduler._graph_version = replayed.graph_version
        scheduler._graph_events = [
            event
            for event in events
            if isinstance(event, RunStartedEvent | GraphMutationEvent)
        ]
        scheduler._attempts = replayed.attempts
        scheduler._failures = replayed.failures
        scheduler._timed_out = set(replayed.timed_out)
        scheduler._carried_outcomes = replayed.outcomes
        return scheduler

    @property
    def graph(self) -> TaskGraph:
        return self._graph

    @property
    def state(self) -> ExecutionState:
        return self._state

    @property
    def graph_version(self) -> int:
        return self._graph_version

    @property
    def run_id(self) -> str:
        return self._run_id

    def _persist(self, event_type: type[_Event], **fields: Any) -> _Event:
        # called before the change it describes is applied, so memory is never
        # ahead of the log; an error here means nothing changed
        event = event_type(
            seq=self._next_seq,
            run_id=self._run_id,
            timestamp=time.time(),
            **{"graph_version": self._graph_version, **fields},
        )
        if self._event_store is not None:
            self._event_store.append(event)
        self._next_seq += 1
        return event

    def _notify(self, event: BaseRunEvent) -> None:
        # called after the change is applied, so an observer can read the graph
        # and state the event describes
        if self._observer is None:
            return
        try:
            self._observer(event)
        except Exception:
            # the event is already stored and applied; broken telemetry must
            # not fail the run
            _logger.exception("observer failed on event %d", event.seq)

    def _ensure_started(self) -> None:
        # runs before the first mutation or dispatch, so version 0 is the graph
        # as the caller built it
        if self._graph_events:
            return
        event = self._persist(
            RunStartedEvent,
            tasks=tuple(self._graph.tasks.values()),
            edges=tuple(
                (prerequisite_id, dependent_id)
                for dependent_id, prerequisite_ids in self._graph.dependencies.items()
                for prerequisite_id in sorted(prerequisite_ids)
            ),
            initial_states=tuple(
                (task_id, task_state)
                for task_id, task_state in self._state.snapshot().items()
                if task_state is not TaskState.PENDING and task_id in self._graph.tasks
            ),
        )
        self._graph_events.append(event)
        self._notify(event)

    def _commit_mutation(self, event: GraphMutationEvent) -> None:
        self._graph_events.append(event)
        self._graph_version = event.graph_version
        self._wake()
        self._notify(event)

    def _has_started(self, task_id: str) -> bool:
        # a task waiting for a retry is pending again, but its earlier attempt
        # may have had effects, so it still counts as started
        return task_id in self._attempts or self._state.state_of(task_id) not in (
            TaskState.PENDING,
            TaskState.READY,
        )

    def add_task(
        self, spec: TaskSpec, *, prerequisites: Iterable[str] = ()
    ) -> None:
        self._add_task(spec, prerequisites)

    def _add_task(
        self,
        spec: TaskSpec,
        prerequisites: Iterable[str],
        proposed_by: str | None = None,
    ) -> None:
        prerequisite_ids = tuple(prerequisites)
        # validate every id before any write so a rejection leaves both stores
        # unchanged; no await here, so the task is never seen without its edges
        if spec.id in self._graph.tasks:
            raise DuplicateTaskError(f"task id already exists: {spec.id}")
        for prerequisite_id in prerequisite_ids:
            if prerequisite_id == spec.id:
                raise CycleError(
                    f"self dependency would create a cycle: {prerequisite_id}"
                )
            if prerequisite_id not in self._graph.tasks:
                raise MissingTaskError(f"missing task: {prerequisite_id}")
            self._state.state_of(prerequisite_id)
        if spec.id in self._state.snapshot():
            raise DuplicateTaskError(f"task id already tracked: {spec.id}")
        self._ensure_started()
        event = self._persist(
            TaskAddedEvent,
            graph_version=self._graph_version + 1,
            task=spec,
            prerequisites=prerequisite_ids,
            proposed_by=proposed_by,
        )
        self._state.register(spec.id)
        self._graph.add_task(spec)
        # cannot fail: the new task has no dependents and stays pending
        for prerequisite_id in prerequisite_ids:
            self._graph.add_dependency(prerequisite_id, spec.id)
        self._commit_mutation(event)

    def add_dependency(self, prerequisite_id: str, dependent_id: str) -> None:
        self._add_dependency(prerequisite_id, dependent_id)

    def _add_dependency(
        self,
        prerequisite_id: str,
        dependent_id: str,
        proposed_by: str | None = None,
    ) -> None:
        # validate against state before the graph mutates; the graph rejects
        # missing ids and cycles atomically
        dependent_state = self._state.state_of(dependent_id)
        self._state.state_of(prerequisite_id)
        if self._has_started(dependent_id):
            message = (
                f"dependent already started: {dependent_id} is "
                f"{dependent_state.value}"
            )
            if dependent_state in (TaskState.PENDING, TaskState.READY):
                message += f" after attempt {self._attempts[dependent_id]}"
            raise TaskStartedError(message)
        if prerequisite_id in self._graph.dependencies.get(dependent_id, ()):
            # the graph would not change, so there is no new version
            return
        self._ensure_started()
        self._graph.add_dependency(prerequisite_id, dependent_id)
        try:
            event = self._persist(
                DependencyAddedEvent,
                graph_version=self._graph_version + 1,
                prerequisite_id=prerequisite_id,
                dependent_id=dependent_id,
                proposed_by=proposed_by,
            )
        except BaseException:
            # only the graph can check for cycles, so here it changes before the
            # log does and has to be put back
            self._graph.dependencies[dependent_id].discard(prerequisite_id)
            self._graph.dependents[prerequisite_id].discard(dependent_id)
            raise
        hold_for_prerequisite(self._state, prerequisite_id, dependent_id)
        self._commit_mutation(event)

    def retry_failed(self) -> tuple[str, ...]:
        # gives every failed task a fresh set of attempts, normally on a resumed
        # run; without this a failure is final, even across a resume. nothing is
        # logged until a task is dispatched again, so a crash before that leaves
        # it failed
        task_ids = tuple(sorted(self._state.ids_in(TaskState.FAILED)))
        for task_id in task_ids:
            self._state.reopen_failed(task_id)
            self._failures.pop(task_id, None)
        if task_ids:
            self._wake()
        return task_ids

    def rollback_graph(self, target_version: int) -> None:
        # the result is a new version with the target's topology, so a rollback
        # can itself be rolled back
        if not 0 <= target_version <= self._graph_version:
            raise ValueError(
                f"graph version {target_version} is out of range: "
                f"0 to {self._graph_version}"
            )
        if target_version == self._graph_version:
            return
        target = graph_at(self._graph_events, target_version)
        for task_id, spec in sorted(self._graph.tasks.items()):
            unchanged = (
                target.tasks.get(task_id) == spec
                and target.dependencies[task_id] == self._graph.dependencies[task_id]
            )
            if not unchanged and self._has_started(task_id):
                raise TaskStartedError(
                    f"cannot roll back to graph version {target_version}: "
                    f"{task_id} already started"
                )
        event = self._persist(
            GraphRolledBackEvent,
            graph_version=self._graph_version + 1,
            from_version=self._graph_version,
            to_version=target_version,
        )
        sync_state(self._state, self._graph, target)
        _replace_topology(self._graph, target)
        self._commit_mutation(event)

    def _wake(self) -> None:
        if self._wakeup is not None and not self._wakeup.done():
            self._wakeup.set_result(None)

    async def _execute(self, spec: TaskSpec, attempt: _Attempt) -> None:
        # runs inside the worker's own asyncio task, so the binding lives in
        # that task's context copy and never reaches siblings or run
        handle = ProposalHandle(spec.id, self._proposals)
        bind_proposals(handle)
        # what asyncio.wait_for uses, but it also tells this deadline apart from
        # a TimeoutError that the worker raised itself
        deadline = asyncio.timeout(self._config.task_timeout_s)
        try:
            async with deadline:
                await self._executor.execute(spec)
        finally:
            attempt.finished_at = time.perf_counter()
            attempt.timed_out = deadline.expired()
            # a settled worker cannot propose, so a task it left running cannot
            # queue work after run ends
            handle.close()

    def _apply_proposals(self, outcomes: list[ProposalOutcome]) -> None:
        for proposal in self._proposals.drain():
            reason: str | None = None
            try:
                if isinstance(proposal, AddTaskProposal):
                    # one atomic call, so the task never exists without its edges
                    self._add_task(
                        proposal.task, proposal.prerequisites, proposal.proposed_by
                    )
                else:
                    self._add_dependency(
                        proposal.prerequisite_id,
                        proposal.dependent_id,
                        proposal.proposed_by,
                    )
            except PersistenceError:
                # the log is broken, which is not the proposal's fault
                raise
            except DagvoraError as error:
                # a rejection changes nothing and never reaches the proposer
                reason = _describe(error)
            outcome = ProposalOutcome(
                proposal, applied=reason is None, reason=reason
            )
            event = self._persist(
                ProposalOutcomeEvent,
                proposal=proposal,
                applied=outcome.applied,
                reason=reason,
            )
            outcomes.append(outcome)
            self._notify(event)

    def _promote_ready(self) -> None:
        now = asyncio.get_running_loop().time()
        for task_id in sorted(self._state.ids_in(TaskState.PENDING)):
            if self._retry_at.get(task_id, now) > now:
                continue
            if all(
                self._state.state_of(prerequisite_id) == TaskState.COMPLETED
                for prerequisite_id in self._graph.dependencies[task_id]
            ):
                self._retry_at.pop(task_id, None)
                self._state.transition(task_id, TaskState.READY)

    def _over_budget(self) -> bool:
        limit, cost = self._config.max_cost_usd, self._config.cost_provider
        return limit is not None and cost is not None and cost() > limit

    def _dispatch(
        self, task_ids: Iterable[str], running: dict[asyncio.Task[None], _Attempt]
    ) -> None:
        for task_id in task_ids:
            number = self._attempts.get(task_id, 0) + 1
            event = self._persist(
                TaskDispatchedEvent, task_id=task_id, attempt=number
            )
            self._state.transition(task_id, TaskState.RUNNING)
            self._attempts[task_id] = number
            attempt = _Attempt(task_id, number, started_at=time.perf_counter())
            task = asyncio.create_task(
                self._execute(self._graph.tasks[task_id], attempt)
            )
            running[task] = attempt
            self._notify(event)

    def _settle(
        self,
        task: asyncio.Task[None],
        running: dict[asyncio.Task[None], _Attempt],
    ) -> None:
        attempt = running[task]
        task_id = attempt.task_id
        if task.cancelled():
            # the worker cancelled itself; run never cancels one and stays here
            error: str | None = "CancelledError: worker was cancelled"
        elif (raised := task.exception()) is None:
            error = None
        elif attempt.timed_out:
            error = (
                f"TimeoutError: attempt {attempt.number} exceeded "
                f"{self._config.task_timeout_s}s"
            )
        else:
            error = _describe(raised)

        if error is None:
            completed = self._persist(
                TaskCompletedEvent,
                task_id=task_id,
                attempt=attempt.number,
                duration_s=attempt.finished_at - attempt.started_at,
            )
            self._state.transition(task_id, TaskState.COMPLETED)
            del running[task]
            self._notify(completed)
            return

        # an attempt cut off by a crash is not a failure and costs no retry
        failures = self._failures.get(task_id, 0) + 1
        will_retry = failures <= self._config.max_retries
        failed = self._persist(
            TaskAttemptFailedEvent,
            task_id=task_id,
            attempt=attempt.number,
            error=error,
            will_retry=will_retry,
            timed_out=attempt.timed_out,
        )
        self._failures[task_id] = failures
        if attempt.timed_out:
            self._timed_out.add(task_id)
        if will_retry:
            self._state.reset_to_pending(task_id)
            delay = self._config.retry_delay_s(failures)
            if delay > 0:
                now = asyncio.get_running_loop().time()
                self._retry_at[task_id] = now + delay
        else:
            self._state.transition(task_id, TaskState.FAILED)
        del running[task]
        self._notify(failed)
        if not will_retry:
            self._notify(
                self._persist(
                    TaskFailedEvent,
                    task_id=task_id,
                    attempts=attempt.number,
                    error=error,
                    timed_out=attempt.timed_out,
                )
            )

    async def _drive(
        self,
        running: dict[asyncio.Task[None], _Attempt],
        outcomes: list[ProposalOutcome],
    ) -> bool:
        # returns whether the budget held back ready work
        loop = asyncio.get_running_loop()
        budget_exhausted = False
        while True:
            self._promote_ready()

            ready = sorted(self._state.ids_in(TaskState.READY))
            if self._config.max_concurrency is not None:
                ready = ready[: self._config.max_concurrency - len(running)]
            if ready and not budget_exhausted:
                budget_exhausted = self._over_budget()
            if not budget_exhausted:
                self._dispatch(ready, running)

            # no await since the last drain, so no worker could submit and the
            # queue is empty whenever the run ends
            if not running and (budget_exhausted or not self._retry_at):
                return budget_exhausted

            timeout: float | None = None
            if self._retry_at and not budget_exhausted:
                timeout = max(0.0, min(self._retry_at.values()) - loop.time())
            # a mutation or a submitted proposal resolves the wakeup so new
            # work starts without waiting for a running task to finish
            self._wakeup = loop.create_future()
            done, _ = await asyncio.wait(
                [*running, self._wakeup],
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            self._wakeup = None

            # before settling, so a crash cannot leave a worker recorded as
            # completed with its proposals lost; the readiness check comes after
            # both, so the proposals land before dependents are promoted
            self._apply_proposals(outcomes)
            settled = [task for task in done if task in running]
            for task in sorted(settled, key=lambda task: running[task].task_id):
                self._settle(task, running)

    async def _abandon(
        self, running: Mapping[asyncio.Task[None], _Attempt]
    ) -> None:
        # nothing is logged, so the log reads as a crash and resume agrees with
        # the state left here: unsettled work is pending and will run again
        self._wakeup = None
        for task, attempt in running.items():
            self._state.reset_to_pending(attempt.task_id)
            task.cancel()
        try:
            await asyncio.gather(*running, return_exceptions=True)
        finally:
            # the interrupted workers will propose these again
            self._proposals.drain()

    async def run(self) -> RunSummary:
        started_at = time.perf_counter()
        running: dict[asyncio.Task[None], _Attempt] = {}
        outcomes, self._carried_outcomes = self._carried_outcomes, []
        try:
            self._ensure_started()
            budget_exhausted = await self._drive(running, outcomes)
            completed = tuple(sorted(self._state.ids_in(TaskState.COMPLETED)))
            failed = tuple(sorted(self._state.ids_in(TaskState.FAILED)))
            # ready tasks remain only when the budget ran out
            blocked = tuple(
                sorted(
                    self._state.ids_in(TaskState.PENDING)
                    | self._state.ids_in(TaskState.READY)
                )
            )
            self._notify(
                self._persist(
                    RunFinishedEvent,
                    completed=completed,
                    failed=failed,
                    blocked=blocked,
                    budget_exhausted=budget_exhausted,
                )
            )
        except BaseException:
            self._carried_outcomes = outcomes
            await self._abandon(running)
            raise
        return RunSummary(
            completed=completed,
            failed=failed,
            blocked=blocked,
            states=self._state.snapshot(),
            proposals=tuple(outcomes),
            run_id=self._run_id,
            graph_version=self._graph_version,
            attempts=self._attempts.copy(),
            timed_out=tuple(sorted(self._timed_out)),
            budget_exhausted=budget_exhausted,
            duration_s=time.perf_counter() - started_at,
        )
