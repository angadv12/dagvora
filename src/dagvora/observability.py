import importlib
import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, Self

from .graph import TaskGraph
from .persistence import (
    DependencyAddedEvent,
    GraphMutationEvent,
    GraphRolledBackEvent,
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
)
from .planner import PlanResult
from .proposals import AddTaskProposal
from .scheduler import RunSummary
from .state import ExecutionState, TaskState
from .worker import CodingAgentExecutor

_logger = logging.getLogger(__name__)

Observer = Callable[[RunEvent], None]


def combine_observers(*observers: Observer) -> Observer:
    # the scheduler takes one observer; each of these gets every event even when
    # another one raises
    def notify(event: RunEvent) -> None:
        for observer in observers:
            try:
                observer(event)
            except Exception:
                _logger.exception("observer failed on event %d", event.seq)

    return notify


@dataclass
class TaskMetrics:
    task_id: str
    # events do not record readiness, so a ready task still counts as pending
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    # attempts that followed a failure; one that follows a crash is not a retry
    retries: int = 0
    # time spent executing, summed over every attempt that settled
    duration_s: float = 0.0
    # added while the run was under way, not part of the initial plan
    dynamically_created: bool = False
    proposed_by: str | None = None
    # true for any timed out attempt, even if a retry succeeded
    timed_out: bool = False
    # from the last failed attempt, kept when a retry succeeds
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "state": self.state.value}


@dataclass
class UsageTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RunTelemetry:
    # built only from events, so a stored log gives the same numbers as the live
    # run that wrote it
    def __init__(self) -> None:
        self.run_id: str | None = None
        self.graph_version = 0
        self.tasks: dict[str, TaskMetrics] = {}
        self.peak_concurrency = 0
        # accepted changes to the graph, proposed by a worker or made directly
        self.mutations_applied = 0
        self.mutations_rejected = 0
        self.rollbacks = 0
        self.finished = False
        self.budget_exhausted = False
        # none until something is attached
        self.usage: UsageTotals | None = None
        self._first_at: float | None = None
        self._last_at = 0.0
        self._dispatched = False
        # dispatch time of each attempt that has not settled
        self._running: dict[str, float] = {}
        self._failed_last_attempt: set[str] = set()
        # a rollback names only versions, so the topology has to be rebuilt
        self._graph_events: list[RunEvent] = []
        # rolled back tasks, which a rollback of the rollback brings back
        self._removed: dict[str, TaskMetrics] = {}

    @classmethod
    def from_events(cls, events: Iterable[RunEvent]) -> Self:
        # to keep one set of numbers across a crash, build this from the stored
        # log and pass its on_event to Scheduler.resume
        telemetry = cls()
        for event in events:
            telemetry.on_event(event)
        telemetry._interrupt()
        return telemetry

    @property
    def duration_s(self) -> float:
        # first event to last, so a resumed run includes the time it was down
        if self._first_at is None:
            return 0.0
        return max(0.0, self._last_at - self._first_at)

    @property
    def retries(self) -> int:
        return sum(task.retries for task in self.tasks.values())

    @property
    def completed(self) -> tuple[str, ...]:
        return self._ids_in(TaskState.COMPLETED)

    @property
    def failed(self) -> tuple[str, ...]:
        return self._ids_in(TaskState.FAILED)

    @property
    def blocked(self) -> tuple[str, ...]:
        # a pending task is only known to be stuck once the run is over
        return self._ids_in(TaskState.PENDING) if self.finished else ()

    def _ids_in(self, state: TaskState) -> tuple[str, ...]:
        return tuple(
            sorted(task.task_id for task in self.tasks.values() if task.state is state)
        )

    def attach_usage(
        self, input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0.0
    ) -> None:
        # adds to what is already attached
        usage = self.usage or UsageTotals()
        self.usage = UsageTotals(
            usage.input_tokens + input_tokens,
            usage.output_tokens + output_tokens,
            usage.cost_usd + cost_usd,
        )

    def attach_usage_from(self, source: CodingAgentExecutor | PlanResult) -> None:
        # call once per source, after it is done; an executor keeps a record of
        # each task's last attempt only, so earlier attempts are not counted
        usages = (
            [source.usage]
            if isinstance(source, PlanResult)
            else [record.usage for record in source.records.values()]
        )
        for usage in usages:
            self.attach_usage(usage.input_tokens, usage.output_tokens, usage.cost_usd)

    def on_event(self, event: RunEvent) -> None:
        self.run_id = event.run_id
        self.graph_version = event.graph_version
        if self._first_at is None:
            self._first_at = event.timestamp
        self._last_at = event.timestamp
        # anything after a finish means that run was called again
        self.finished = isinstance(event, RunFinishedEvent)
        if isinstance(event, RunStartedEvent | GraphMutationEvent):
            self._graph_events.append(event)

        match event:
            case RunStartedEvent():
                initial_states = dict(event.initial_states)
                for spec in event.tasks:
                    self._task(spec.id).state = initial_states.get(
                        spec.id, TaskState.PENDING
                    )
            case TaskAddedEvent():
                self.mutations_applied += 1
                self.tasks[event.task.id] = TaskMetrics(
                    event.task.id,
                    # a planner fills the graph before anything is dispatched
                    dynamically_created=(
                        self._dispatched or event.proposed_by is not None
                    ),
                    proposed_by=event.proposed_by,
                )
            case DependencyAddedEvent():
                self.mutations_applied += 1
            case GraphRolledBackEvent():
                self.rollbacks += 1
                self._sync_tasks()
            case ProposalOutcomeEvent():
                # an applied one was counted by the mutation event before it
                self.mutations_rejected += not event.applied
            case TaskDispatchedEvent():
                self._dispatch(event)
            case TaskCompletedEvent():
                task = self._task(event.task_id)
                task.state = TaskState.COMPLETED
                task.duration_s += event.duration_s
                self._running.pop(event.task_id, None)
            case TaskAttemptFailedEvent():
                task = self._task(event.task_id)
                task.state = (
                    TaskState.PENDING if event.will_retry else TaskState.FAILED
                )
                task.error = event.error
                task.timed_out |= event.timed_out
                # this event has no duration of its own
                started_at = self._running.pop(event.task_id, event.timestamp)
                task.duration_s += max(0.0, event.timestamp - started_at)
                self._failed_last_attempt.add(event.task_id)
            case TaskFailedEvent():
                # repeats the attempt failure just before it
                pass
            case RunFinishedEvent():
                self.budget_exhausted = event.budget_exhausted

    def _task(self, task_id: str) -> TaskMetrics:
        # created on demand, because an observer attached on resume never saw
        # the events that introduced the task
        return self.tasks.setdefault(task_id, TaskMetrics(task_id))

    def _dispatch(self, event: TaskDispatchedEvent) -> None:
        if event.task_id in self._running:
            # dispatched twice without settling, so a crash ended every attempt
            # that was still running
            self._interrupt()
        self._dispatched = True
        task = self._task(event.task_id)
        task.state = TaskState.RUNNING
        task.attempts = event.attempt
        if event.task_id in self._failed_last_attempt:
            self._failed_last_attempt.discard(event.task_id)
            task.retries += 1
        self._running[event.task_id] = event.timestamp
        self.peak_concurrency = max(self.peak_concurrency, len(self._running))

    def _interrupt(self) -> None:
        for task_id in self._running:
            self.tasks[task_id].state = TaskState.PENDING
        self._running.clear()

    def _sync_tasks(self) -> None:
        if not isinstance(self._graph_events[0], RunStartedEvent):
            # attached on resume, so the target topology is unknown
            return
        current = graph_at(self._graph_events, self.graph_version).tasks.keys()
        for task_id in self.tasks.keys() - current:
            self._removed[task_id] = self.tasks.pop(task_id)
        for task_id in current - self.tasks.keys():
            self.tasks[task_id] = self._removed.pop(task_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "graph_version": self.graph_version,
            "finished": self.finished,
            "budget_exhausted": self.budget_exhausted,
            "duration_s": self.duration_s,
            "peak_concurrency": self.peak_concurrency,
            "retries": self.retries,
            "mutations": {
                "applied": self.mutations_applied,
                "rejected": self.mutations_rejected,
                "rollbacks": self.rollbacks,
            },
            "completed": list(self.completed),
            "failed": list(self.failed),
            "blocked": list(self.blocked),
            "usage": asdict(self.usage) if self.usage is not None else None,
            "tasks": [self.tasks[task_id].to_dict() for task_id in sorted(self.tasks)],
        }


_SYMBOLS = {
    TaskState.PENDING: "○",
    TaskState.READY: "○",
    TaskState.RUNNING: "▶",
    TaskState.COMPLETED: "✓",
    TaskState.FAILED: "✗",
}


def render_run_tree(
    graph: TaskGraph,
    summary_or_state: RunSummary | ExecutionState,
    telemetry: RunTelemetry | None = None,
) -> str:
    # a summary supplies what it can when there is no telemetry; anything neither
    # one knows is left out rather than shown as zero
    summary = summary_or_state if isinstance(summary_or_state, RunSummary) else None
    known_states = (
        summary_or_state.states
        if isinstance(summary_or_state, RunSummary)
        else summary_or_state.snapshot()
    )
    states = {
        task_id: known_states.get(task_id, TaskState.PENDING) for task_id in graph.tasks
    }
    # what has not run by the end of a run never will
    over = summary is not None or (telemetry is not None and telemetry.finished)
    waiting = "blocked" if over else "pending"
    dynamic_ids = _dynamic_ids(summary, telemetry)

    def label(task_id: str) -> str:
        state = states[task_id]
        parts = [printable(task_id), _SYMBOLS[state]]
        if state in (TaskState.PENDING, TaskState.READY):
            parts.append(f"[{waiting}]")
        elif state is not TaskState.COMPLETED:
            parts.append(f"[{state.value.lower()}]")
        if task_id in dynamic_ids:
            parts.append("[dynamic]")
        metrics = telemetry.tasks.get(task_id) if telemetry is not None else None
        if state is TaskState.COMPLETED and metrics is not None and metrics.attempts:
            parts.append(f"({_format_duration(metrics.duration_s)})")
        return " ".join(parts)

    lines = [_header(summary, telemetry)]
    lines += _tree_lines(graph, label) or ["  (no tasks)"]
    lines += _footer(states, waiting, summary, telemetry)
    return "\n".join(lines)


def _tree_lines(graph: TaskGraph, label: Callable[[str], str]) -> list[str]:
    # each task is expanded where it is first reached and marked (*) after that,
    # so the output has one line per root and per edge; a stack rather than
    # recursion, because a pipeline can be deeper than the recursion limit
    lines: list[str] = []
    expanded: set[str] = set()
    roots = sorted(
        task_id for task_id in graph.tasks if not graph.dependencies[task_id]
    )
    # task id, text before its label, indent of its dependents
    stack = [(task_id, "  ", "  ") for task_id in reversed(roots)]
    while stack:
        task_id, lead, indent = stack.pop()
        if task_id in expanded:
            lines.append(f"{lead}{label(task_id)} (*)")
            continue
        expanded.add(task_id)
        lines.append(f"{lead}{label(task_id)}")
        # pushed last to first, so they come off the stack in order
        connector, extension = "└── ", "    "
        for dependent_id in sorted(graph.dependents[task_id], reverse=True):
            stack.append((dependent_id, indent + connector, indent + extension))
            connector, extension = "├── ", "│   "
    return lines


def _dynamic_ids(
    summary: RunSummary | None, telemetry: RunTelemetry | None
) -> set[str]:
    if telemetry is not None:
        return {
            task.task_id
            for task in telemetry.tasks.values()
            if task.dynamically_created
        }
    if summary is not None:
        return {
            outcome.proposal.task.id
            for outcome in summary.proposals
            if outcome.applied and isinstance(outcome.proposal, AddTaskProposal)
        }
    return set()


def _header(summary: RunSummary | None, telemetry: RunTelemetry | None) -> str:
    source = summary if summary is not None else telemetry
    if source is None or not source.run_id:
        return "Run"
    return f"Run {printable(source.run_id)} (graph v{source.graph_version})"


def _footer(
    states: Mapping[str, TaskState],
    waiting: str,
    summary: RunSummary | None,
    telemetry: RunTelemetry | None,
) -> list[str]:
    counts = {"completed": 0, "failed": 0, "blocked": 0}
    for state in states.values():
        name = (
            waiting
            if state in (TaskState.PENDING, TaskState.READY)
            else state.value.lower()
        )
        counts[name] = counts.get(name, 0) + 1
    tasks = "Tasks: " + ", ".join(f"{count} {name}" for name, count in counts.items())

    if telemetry is not None:
        tasks += f" | Peak concurrency: {telemetry.peak_concurrency}"
        applied, rejected = telemetry.mutations_applied, telemetry.mutations_rejected
        retries = telemetry.retries
        duration_s = telemetry.duration_s
    elif summary is not None:
        applied = sum(outcome.applied for outcome in summary.proposals)
        rejected = len(summary.proposals) - applied
        retries = sum(attempts - 1 for attempts in summary.attempts.values())
        duration_s = summary.duration_s
    else:
        return [tasks]
    lines = [
        tasks,
        f"Mutations: {applied} applied, {rejected} rejected | "
        f"Retries: {retries} | Time: {duration_s:.2f}s",
    ]
    if telemetry is not None and telemetry.usage is not None:
        usage = telemetry.usage
        lines.append(
            f"Tokens: {usage.input_tokens} in, {usage.output_tokens} out | "
            f"Cost: ${usage.cost_usd:.4f}"
        )
    return lines


def _format_duration(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f}s"
    return f"{seconds * 1000:.0f}ms" if seconds >= 0.001 else "<1ms"


def printable(text: str) -> str:
    # a model chooses task ids, so one could hold a newline or terminal escape
    return "".join(
        character if character.isprintable() else repr(character)[1:-1]
        for character in text
    )


class Span(Protocol):
    # the part of opentelemetry.trace.Span that OTelObserver uses
    def set_attribute(self, key: str, value: Any) -> None:
        ...

    def set_status(self, status: Any, description: str | None = None) -> None:
        ...

    def end(self, end_time: int | None = None) -> None:
        ...


class Tracer(Protocol):
    # the part of opentelemetry.trace.Tracer that OTelObserver uses; times are
    # nanoseconds since the epoch
    def start_span(
        self,
        name: str,
        context: Any = None,
        *,
        attributes: Any = None,
        start_time: int | None = None,
    ) -> Any:
        ...


@dataclass
class InMemorySpan:
    name: str
    parent: "InMemorySpan | None"
    attributes: dict[str, Any]
    start_time: int
    end_time: int | None = None
    # "UNSET" or "ERROR"
    status: str = "UNSET"
    status_description: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, status: str, description: str | None = None) -> None:
        self.status = status
        self.status_description = description

    def end(self, end_time: int | None = None) -> None:
        # like a real span, only the first end counts
        if self.end_time is None:
            self.end_time = end_time if end_time is not None else time.time_ns()


@dataclass
class InMemoryTracer:
    # in the order the spans were started
    spans: list[InMemorySpan] = field(default_factory=list)

    def start_span(
        self,
        name: str,
        context: InMemorySpan | None = None,
        *,
        attributes: Mapping[str, Any] | None = None,
        start_time: int | None = None,
    ) -> InMemorySpan:
        # there is no ambient context here: the context is the parent span
        span = InMemorySpan(
            name,
            parent=context,
            attributes=dict(attributes or {}),
            start_time=start_time if start_time is not None else time.time_ns(),
        )
        self.spans.append(span)
        return span

    def named(self, name: str) -> list[InMemorySpan]:
        return [span for span in self.spans if span.name == name]

    def children_of(self, parent: InMemorySpan) -> list[InMemorySpan]:
        return [span for span in self.spans if span.parent is parent]


class OTelObserver:
    # one span per run, and inside it one per task attempt; span times come from
    # the events, so a stored log can be exported after the fact
    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer
        self._context_for: Callable[[Any], Any]
        self._error_status: Any
        if isinstance(tracer, InMemoryTracer):
            self._context_for = lambda span: span
            self._error_status = "ERROR"
        else:
            # only these two need the package itself, not just the tracer
            try:
                trace = importlib.import_module("opentelemetry.trace")
            except ImportError as error:
                raise ImportError(
                    "OTelObserver needs the opentelemetry-api package for any "
                    "tracer other than InMemoryTracer"
                ) from error
            self._context_for = trace.set_span_in_context
            self._error_status = trace.StatusCode.ERROR
        self._run_span: Span | None = None
        self._task_spans: dict[str, Span] = {}
        self._last_ns = 0

    def on_event(self, event: RunEvent) -> None:
        self._last_ns = int(event.timestamp * 1e9)
        if self._run_span is None:
            # not only on run_started: a resumed run begins with another event
            self._run_span = self._tracer.start_span(
                "dagvora.run",
                attributes={"dagvora.run_id": event.run_id},
                start_time=self._last_ns,
            )

        match event:
            case RunStartedEvent():
                self._run_span.set_attribute("dagvora.task_count", len(event.tasks))
            case TaskDispatchedEvent():
                # still open only if a crash cut off its last attempt
                self._end_task(event.task_id, error="interrupted")
                self._task_spans[event.task_id] = self._start(
                    f"dagvora.task.{event.task_id}",
                    self._run_span,
                    {
                        "dagvora.task_id": event.task_id,
                        "dagvora.attempt": event.attempt,
                        "dagvora.graph_version": event.graph_version,
                    },
                )
            case TaskCompletedEvent():
                self._end_task(event.task_id)
            case TaskAttemptFailedEvent():
                if span := self._task_spans.get(event.task_id):
                    span.set_attribute("dagvora.will_retry", event.will_retry)
                    span.set_attribute("dagvora.timed_out", event.timed_out)
                self._end_task(event.task_id, error=event.error)
            case ProposalOutcomeEvent():
                self._record_proposal(event, self._run_span)
            case GraphRolledBackEvent():
                self._start(
                    "dagvora.rollback",
                    self._run_span,
                    {
                        "dagvora.from_version": event.from_version,
                        "dagvora.to_version": event.to_version,
                        "dagvora.graph_version": event.graph_version,
                    },
                ).end(self._last_ns)
            case RunFinishedEvent():
                self._finish_run(event, self._run_span)
            case TaskAddedEvent() | DependencyAddedEvent() | TaskFailedEvent():
                # covered by the proposal span and the attempt's own span
                pass

    def close(self) -> None:
        # for a run that was cancelled or crashed: a span that never ends is
        # never exported
        for task_id in list(self._task_spans):
            self._end_task(task_id, error="interrupted")
        if self._run_span is not None:
            self._run_span.set_status(self._error_status, "interrupted")
            self._run_span.end(self._last_ns)
            self._run_span = None

    def _start(self, name: str, parent: Span, attributes: dict[str, Any]) -> Span:
        return self._tracer.start_span(
            name,
            context=self._context_for(parent),
            attributes=attributes,
            start_time=self._last_ns,
        )

    def _end_task(self, task_id: str, error: str | None = None) -> None:
        span = self._task_spans.pop(task_id, None)
        if span is None:
            return
        if error is not None:
            span.set_status(self._error_status, error)
        span.end(self._last_ns)

    def _record_proposal(self, event: ProposalOutcomeEvent, run_span: Span) -> None:
        proposal = event.proposal
        attributes: dict[str, Any] = {
            "dagvora.proposed_by": proposal.proposed_by,
            "dagvora.applied": event.applied,
            "dagvora.graph_version": event.graph_version,
        }
        if isinstance(proposal, AddTaskProposal):
            attributes["dagvora.proposal_type"] = "add_task"
            attributes["dagvora.task_id"] = proposal.task.id
            attributes["dagvora.prerequisites"] = proposal.prerequisites
        else:
            attributes["dagvora.proposal_type"] = "add_dependency"
            attributes["dagvora.task_id"] = proposal.dependent_id
            attributes["dagvora.prerequisites"] = (proposal.prerequisite_id,)
        if event.reason is not None:
            # a rejection is a normal answer, so the span is not an error
            attributes["dagvora.reason"] = event.reason
        parent = self._task_spans.get(proposal.proposed_by, run_span)
        self._start("dagvora.proposal", parent, attributes).end(self._last_ns)

    def _finish_run(self, event: RunFinishedEvent, run_span: Span) -> None:
        for name, value in (
            ("graph_version", event.graph_version),
            ("completed", len(event.completed)),
            ("failed", len(event.failed)),
            ("blocked", len(event.blocked)),
            ("budget_exhausted", event.budget_exhausted),
        ):
            run_span.set_attribute(f"dagvora.{name}", value)
        if event.failed or event.blocked:
            run_span.set_status(
                self._error_status,
                f"{len(event.failed)} failed, {len(event.blocked)} blocked",
            )
        run_span.end(self._last_ns)
        self._run_span = None
