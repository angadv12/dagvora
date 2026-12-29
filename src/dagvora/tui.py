import asyncio
import logging
import os
import re
import shutil
import sys
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Iterable
from types import TracebackType
from typing import Self, TextIO

from .graph import TaskGraph
from .models import TaskSpec
from .observability import RunTelemetry, UsageTotals, printable, render_run_tree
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
from .proposals import AddTaskProposal
from .state import ExecutionState, TaskState

_logger = logging.getLogger(__name__)

_HIDE_CURSOR = "\x1b[?25l"
_SHOW_CURSOR = "\x1b[?25h"
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

_BOLD, _DIM, _RED, _GREEN, _YELLOW, _CYAN = "1", "2", "31", "32", "33", "36"
_COLOR_CODES = re.compile(r"\x1b\[\d+m")

# symbol and color; a running task gets a spinner frame for its symbol
_ICONS = {
    TaskState.PENDING: ("○", _DIM),
    TaskState.READY: ("●", _CYAN),
    TaskState.RUNNING: ("", _YELLOW),
    TaskState.COMPLETED: ("✓", _GREEN),
    TaskState.FAILED: ("✗", _RED),
}

# text and its color code, which is empty for the default color
_Segment = tuple[str, str]


class LiveTerminalUI:
    # everything shown comes from the events, so a resumed run looks the same as
    # a fresh one once load_events has been given the stored log
    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        title: str = "Dagvora",
        interactive: bool | None = None,
        color: bool | None = None,
        max_log_lines: int = 6,
        refresh_interval_s: float = 0.1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not max_log_lines >= 0:
            raise ValueError("max_log_lines cannot be negative")
        if not refresh_interval_s > 0:
            raise ValueError("refresh_interval_s must be positive")
        self._stream = stream if stream is not None else sys.stdout
        self._title = title
        self._interactive = (
            interactive if interactive is not None else self._stream.isatty()
        )
        self._color = (
            color
            if color is not None
            else self._interactive and not os.environ.get("NO_COLOR")
        )
        self._refresh_interval_s = refresh_interval_s
        self._clock = clock if clock is not None else time.monotonic

        self._telemetry = RunTelemetry()
        self._graph = TaskGraph()
        # a rollback names only versions, so the topology has to be rebuilt
        self._graph_events: list[RunEvent] = []
        # when each task's latest attempt was dispatched, by this clock
        self._dispatched_at: dict[str, float] = {}
        self._phase = ""
        self._log: deque[tuple[float, str, str]] = deque(maxlen=max_log_lines)

        self._started_at = self._clock()
        self._stopped_at: float | None = None
        self._active = False
        self._ticker: asyncio.Task[None] | None = None
        # the width of each line on screen that the next frame replaces
        self._drawn_widths: list[int] = []

    @property
    def interactive(self) -> bool:
        return self._interactive

    @property
    def telemetry(self) -> RunTelemetry:
        return self._telemetry

    @property
    def graph(self) -> TaskGraph:
        return self._graph

    @property
    def state(self) -> ExecutionState:
        # a snapshot; events do not record readiness, so it is worked out here
        states = {
            task_id: metrics.state for task_id, metrics in self._telemetry.tasks.items()
        }
        snapshot = ExecutionState(self._graph.tasks)
        for task_id, prerequisite_ids in self._graph.dependencies.items():
            target = states.get(task_id, TaskState.PENDING)
            if target is TaskState.PENDING and all(
                states.get(prerequisite_id) is TaskState.COMPLETED
                for prerequisite_id in prerequisite_ids
            ):
                target = TaskState.READY
            for next_state in (TaskState.READY, TaskState.RUNNING, target):
                if snapshot.state_of(task_id) is target:
                    break
                snapshot.transition(task_id, next_state)
        return snapshot

    # input

    def load_events(self, events: Iterable[RunEvent]) -> None:
        # takes a run's whole stored log, before Scheduler.resume continues it,
        # and replaces anything shown so far
        events = list(events)
        if not events:
            return
        telemetry = RunTelemetry.from_events(events)
        self._graph = graph_at(events, telemetry.graph_version)
        self._graph_events = [
            event
            for event in events
            if isinstance(event, RunStartedEvent | GraphMutationEvent)
        ]
        telemetry.usage = self._telemetry.usage
        self._telemetry = telemetry
        self._dispatched_at.clear()
        self.log(
            f"loaded {len(events)} earlier events: {len(telemetry.completed)}/"
            f"{len(telemetry.tasks)} tasks completed"
        )

    def on_event(self, event: RunEvent) -> None:
        self._telemetry.on_event(event)
        self._update_graph(event)
        if isinstance(event, TaskDispatchedEvent):
            self._dispatched_at[event.task_id] = self._clock()
        text, color = self._describe(event)
        if text:
            self._append_log(text, color)
        self._redraw()

    def set_phase(self, phase: str) -> None:
        if phase == self._phase:
            return
        self._phase = phase
        if self._interactive:
            self._redraw()
        else:
            self._append_log(f"phase: {phase}")

    def set_usage(
        self, *, input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0.0
    ) -> None:
        # the totals so far, not an amount to add
        self._telemetry.usage = UsageTotals(input_tokens, output_tokens, cost_usd)
        self._redraw()

    def log(self, message: str) -> None:
        self._append_log(message)
        self._redraw()

    def _append_log(self, text: str, color: str = "") -> None:
        text = printable(text)
        elapsed_s = self._elapsed_s()
        self._log.append((elapsed_s, text, color))
        if not self._interactive:
            self._write(f"[{_format_clock(elapsed_s)}] {text}\n")

    def _update_graph(self, event: RunEvent) -> None:
        if isinstance(event, RunStartedEvent | GraphMutationEvent):
            self._graph_events.append(event)
        match event:
            case RunStartedEvent():
                self._graph = graph_at([event], 0)
            case TaskAddedEvent():
                self._ensure_task(event.task.id)
                self._graph.tasks[event.task.id] = event.task
                for prerequisite_id in event.prerequisites:
                    self._ensure_task(prerequisite_id)
                    self._graph.add_dependency(prerequisite_id, event.task.id)
            case DependencyAddedEvent():
                self._ensure_task(event.prerequisite_id)
                self._ensure_task(event.dependent_id)
                self._graph.add_dependency(event.prerequisite_id, event.dependent_id)
            case GraphRolledBackEvent():
                # without the start of the log the target topology is unknown
                if isinstance(self._graph_events[0], RunStartedEvent):
                    self._graph = graph_at(self._graph_events, event.graph_version)
            case TaskDispatchedEvent():
                self._ensure_task(event.task_id)
            case _:
                pass

    def _ensure_task(self, task_id: str) -> None:
        # attached on resume without load_events, this never saw the events that
        # introduced the task, so its id has to stand in for its title
        if task_id not in self._graph.tasks:
            self._graph.add_task(TaskSpec(id=task_id, title=task_id))

    def _describe(self, event: RunEvent) -> _Segment:
        # empty text for an event that another line already covers
        match event:
            case RunStartedEvent():
                return f"run started: {len(event.tasks)} tasks", ""
            case TaskAddedEvent() | DependencyAddedEvent():
                change = (
                    f"+task {event.task.id}"
                    if isinstance(event, TaskAddedEvent)
                    else f"+edge {event.prerequisite_id} -> {event.dependent_id}"
                )
                if event.proposed_by is None:
                    return change, _CYAN
                # an accepted proposal is two events; the live view shows this
                # one, and the plain log shows the outcome
                if self._interactive:
                    return f"{change} (proposed by {event.proposed_by})", _CYAN
                return "", ""
            case ProposalOutcomeEvent():
                proposal = event.proposal
                change = f"{proposal.proposed_by} -> " + (
                    f"+task {proposal.task.id}"
                    if isinstance(proposal, AddTaskProposal)
                    else f"+edge {proposal.prerequisite_id} -> {proposal.dependent_id}"
                )
                if not event.applied:
                    return f"proposal rejected: {change} ({event.reason})", _YELLOW
                if self._interactive:
                    return "", ""
                return f"proposal applied: {change}", _CYAN
            case GraphRolledBackEvent():
                return f"graph rolled back to v{event.to_version}", _YELLOW
            case TaskDispatchedEvent():
                return f"dispatch {event.task_id} (attempt {event.attempt})", ""
            case TaskCompletedEvent():
                duration = _format_duration(event.duration_s)
                return f"completed {event.task_id} ({duration})", _GREEN
            case TaskAttemptFailedEvent():
                verdict = "timed out" if event.timed_out else "failed"
                follow_up = "retrying" if event.will_retry else "giving up"
                return (
                    f"✗ {event.task_id} attempt {event.attempt} {verdict} — "
                    f"{follow_up}: {event.error}"
                ), _RED
            case TaskFailedEvent():
                return "", ""
            case RunFinishedEvent():
                text = (
                    f"run finished: {len(event.completed)} completed, "
                    f"{len(event.failed)} failed, {len(event.blocked)} blocked"
                )
                if event.budget_exhausted:
                    text += " (budget exhausted)"
                return text, ""

    # lifecycle

    async def start(self) -> None:
        if self._active:
            return
        self._started_at = self._clock()
        self._stopped_at = None
        self._drawn_widths = []
        if self._interactive:
            # drawn first, so an error here cannot leave the cursor hidden
            self._draw()
            self._write(_HIDE_CURSOR)
            self._ticker = asyncio.create_task(self._tick())
        self._active = True

    async def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        self._stopped_at = self._clock()
        ticker, self._ticker = self._ticker, None
        if ticker is None:
            tree = render_run_tree(self._graph, self.state, self._telemetry)
            self._write(f"\n{tree}\n")
            return
        ticker.cancel()
        # before the only await, so a second cancellation cannot skip it
        try:
            self._draw(final=True)
        finally:
            self._write(_SHOW_CURSOR)
        # gather, because awaiting the ticker itself would confuse its
        # cancellation with one aimed at the caller
        (result,) = await asyncio.gather(ticker, return_exceptions=True)
        if isinstance(result, Exception):
            _logger.error("live view stopped refreshing", exc_info=result)

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            # assigned directly when live: a redraw that failed here would skip
            # the stop below
            phase = f"Stopped ({exc_type.__name__})"
            if self._interactive:
                self._phase = phase
            else:
                self.set_phase(phase)
        await self.stop()

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(self._refresh_interval_s)
            self._draw()

    def _redraw(self) -> None:
        if self._interactive and self._active:
            self._draw()

    def _draw(self, *, final: bool = False) -> None:
        columns, rows = _terminal_size()
        # the cursor cannot move above the top of the screen, so a taller frame
        # could not be replaced; the last frame never is, so it is shown whole
        frame = self.render_frame(max_lines=None if final else max(rows - 1, 1))
        # after the terminal narrows, one old line can fill several rows
        height = sum(max(1, -(-width // columns)) for width in self._drawn_widths)
        # the return covers a ^C that the terminal echoed after the frame
        rewind = f"\r\x1b[{height}A\x1b[J" if height else ""
        self._write(f"{rewind}{frame}\n")
        self._drawn_widths = [
            _width(_COLOR_CODES.sub("", line)) for line in frame.split("\n")
        ]

    def _write(self, text: str) -> None:
        # the symbols do not exist in every terminal's encoding
        encoding = getattr(self._stream, "encoding", None) or "utf-8"
        self._stream.write(text.encode(encoding, "replace").decode(encoding))
        self._stream.flush()

    def _now(self) -> float:
        return self._stopped_at if self._stopped_at is not None else self._clock()

    def _elapsed_s(self) -> float:
        return max(0.0, self._now() - self._started_at)

    # frame

    def render_frame(self, *, max_lines: int | None = None) -> str:
        # changes nothing; with max_lines, only part of a tall tree is shown
        columns = _terminal_size()[0]
        states = self.state.snapshot()
        above = [self._header(states, columns), []]
        below = [[], self._summary(states)]
        if self._log:
            below.append([])
            below += [
                [(f"[{_format_clock(elapsed_s)}] ", _DIM), (text, color)]
                for elapsed_s, text, color in self._log
            ]
        tree, focus = self._tree(states, columns)
        if max_lines is not None:
            tree = _window(tree, focus, max_lines - len(above) - len(below))
        lines = [*above, *tree, *below][:max_lines]
        return "\n".join(self._paint(_clip(line, columns)) for line in lines)

    def _paint(self, segments: list[_Segment]) -> str:
        return "".join(
            f"\x1b[{color}m{text}\x1b[0m" if self._color and color and text else text
            for text, color in segments
        )

    def _header(
        self, states: dict[str, TaskState], columns: int
    ) -> list[_Segment]:
        telemetry = self._telemetry
        running = f"running {_count(states, TaskState.RUNNING)}/{len(states)}"
        # each part's text and color, and when to leave it out of a narrow
        # terminal: lowest first, and never for none
        parts: list[tuple[str, str, int | None]] = [
            (printable(self._title), _BOLD, None)
        ]
        if self._phase:
            parts.append((printable(self._phase), _CYAN, None))
        if telemetry.run_id is not None:
            parts.append((f"run {printable(telemetry.run_id[:8])}", "", 1))
            parts.append((f"v{telemetry.graph_version}", "", 0))
        parts.append((f"elapsed {_format_clock(self._elapsed_s())}", "", None))
        # the summary line has the running count too
        parts.append((running, "", 2))
        if (usage := telemetry.usage) is not None:
            if tokens := usage.input_tokens + usage.output_tokens:
                parts.append((f"{_format_count(tokens)} tok", "", None))
            if usage.cost_usd:
                parts.append((f"${usage.cost_usd:.2f}", "", None))
        for rank in range(3):
            if _width(" · ".join(text for text, _, _ in parts)) <= columns:
                break
            parts = [part for part in parts if part[2] != rank]
        segments: list[_Segment] = [parts[0][:2]]
        for text, color, _ in parts[1:]:
            segments += [(" · ", _DIM), (text, color)]
        return segments

    def _summary(self, states: dict[str, TaskState]) -> list[_Segment]:
        telemetry = self._telemetry
        completed = _count(states, TaskState.COMPLETED)
        failed = _count(states, TaskState.FAILED)
        return [
            (f"Done {completed}/{len(states)}", _GREEN if completed else ""),
            (f" | Running {_count(states, TaskState.RUNNING)} | ", ""),
            (f"Failed {failed}", _RED if failed else ""),
            (
                f" | Blocked {len(telemetry.blocked)}"
                f" | Mutations +{telemetry.mutations_applied}"
                f"/-{telemetry.mutations_rejected}"
                f" | Retries {telemetry.retries}",
                "",
            ),
        ]

    def _tree(
        self, states: dict[str, TaskState], columns: int
    ) -> tuple[list[list[_Segment]], int]:
        # the lines, and the index of the first running task among them; walks
        # the graph as render_run_tree does, but has to lay out every line to fit
        lines: list[list[_Segment]] = []
        focus: int | None = None
        expanded: set[str] = set()
        roots = sorted(
            task_id
            for task_id, prerequisite_ids in self._graph.dependencies.items()
            if not prerequisite_ids
        )
        # task id, text before its icon, indent of its dependents
        stack = [(task_id, "  ", "  ") for task_id in reversed(roots)]
        while stack:
            task_id, lead, indent = stack.pop()
            repeated = task_id in expanded
            if focus is None and states[task_id] is TaskState.RUNNING:
                focus = len(lines)
            lines.append(
                self._task_line(task_id, states[task_id], lead, repeated, columns)
            )
            if repeated:
                continue
            expanded.add(task_id)
            connector, extension = "└── ", "    "
            for dependent_id in sorted(self._graph.dependents[task_id], reverse=True):
                stack.append((dependent_id, indent + connector, indent + extension))
                connector, extension = "├── ", "│   "
        return lines or [[("  (no tasks)", _DIM)]], focus or 0

    def _task_line(
        self, task_id: str, state: TaskState, lead: str, repeated: bool, columns: int
    ) -> list[_Segment]:
        # a deep pipeline would otherwise indent its tasks off the screen
        if len(lead) > columns // 2:
            lead = "..." + lead[-max(columns // 2 - 3, 4) :]
        over = self._telemetry.finished
        if over and state is TaskState.READY:
            state = TaskState.PENDING
        icon, color = _ICONS[state]
        if state is TaskState.RUNNING:
            frame = int(self._elapsed_s() / self._refresh_interval_s)
            icon = _SPINNER[frame % len(_SPINNER)]
        before = [(lead, _DIM), (icon, color), (f" {printable(task_id)}", "")]

        after: list[_Segment] = []
        metrics = self._telemetry.tasks.get(task_id)
        if over and state is TaskState.PENDING:
            after.append((" [blocked]", _YELLOW))
        if metrics is not None:
            if metrics.dynamically_created:
                after.append((" [dynamic]", _CYAN))
            if metrics.retries:
                after.append((f" [retry #{metrics.retries}]", _YELLOW))
            if metrics.timed_out and state is TaskState.FAILED:
                after.append((" [timed out]", _RED))
            # every attempt counts, so the time does not jump when one settles
            duration_s = metrics.duration_s
            if state is TaskState.RUNNING:
                now = self._now()
                duration_s += max(0.0, now - self._dispatched_at.get(task_id, now))
            settled = state in (TaskState.COMPLETED, TaskState.FAILED)
            if state is TaskState.RUNNING or (settled and metrics.attempts):
                after.append((f" ({_format_duration(duration_s)})", _DIM))
        if repeated:
            after.append((" (*)", _DIM))

        # only the title gives way, so the badges stay visible
        title = self._graph.tasks[task_id].title
        room = columns - 1 - sum(_width(text) for text, _ in before + after)
        if title == task_id or room < 4:
            return before + after
        return [*before, (" ", ""), *_clip([(printable(title), _DIM)], room), *after]


def _terminal_size() -> tuple[int, int]:
    return shutil.get_terminal_size((100, 30))


def _count(states: dict[str, TaskState], state: TaskState) -> int:
    return sum(task_state is state for task_state in states.values())


def _width(text: str) -> int:
    # terminal columns; where terminals disagree this errs on the wide side,
    # since a line that wraps would break the redraw
    if text.isascii():
        return len(text)
    return sum(_character_width(character) for character in text)


def _character_width(character: str) -> int:
    if unicodedata.combining(character):
        return 0
    return 2 if unicodedata.east_asian_width(character) in "WF" else 1


def _clip(segments: list[_Segment], columns: int) -> list[_Segment]:
    if sum(_width(text) for text, _ in segments) <= columns:
        return segments
    clipped: list[_Segment] = []
    room = columns - 3
    for text, color in segments:
        end = 0
        while end < len(text) and _character_width(text[end]) <= room:
            room -= _character_width(text[end])
            end += 1
        clipped.append((text[:end], color))
        if end < len(text):
            break
    return [*clipped, ("..."[: max(columns, 0)], "")]


def _window(
    lines: list[list[_Segment]], focus: int, room: int
) -> list[list[_Segment]]:
    # as many lines as fit around the focus, and a note for the rest
    if len(lines) <= room:
        return lines
    shown = max(room - 1, 0)
    start = max(0, min(focus - shown // 2, len(lines) - shown))
    hidden = f"  ... {len(lines) - shown} more lines"
    return [*lines[start : start + shown], [(hidden, _DIM)]]


def _format_clock(seconds: float) -> str:
    # rounded before it is split, so 59.97 never reads 00:60.0
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes:02d}:{tenths // 10:02d}.{tenths % 10}"


def _format_duration(seconds: float) -> str:
    if seconds < 0.001:
        return "<1ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, whole_seconds = divmod(int(seconds), 60)
    return f"{minutes}m{whole_seconds:02d}s"


def _format_count(count: int) -> str:
    if count < 1000:
        return str(count)
    # from here on, one decimal of thousands would round up to 1000.0k
    if count < 999_950:
        return f"{count / 1000:.1f}k"
    return f"{count / 1_000_000:.1f}M"
