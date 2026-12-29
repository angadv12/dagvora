import asyncio
import io
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import pytest

from dagvora import tui
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.persistence import (
    DependencyAddedEvent,
    GraphRolledBackEvent,
    InMemoryEventStore,
    PersistenceError,
    ProposalOutcomeEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TaskAddedEvent,
    TaskAttemptFailedEvent,
    TaskCompletedEvent,
    TaskDispatchedEvent,
    TaskFailedEvent,
)
from dagvora.proposals import AddTaskProposal, current_proposals
from dagvora.scheduler import Scheduler, SchedulerConfig
from dagvora.state import TaskState
from dagvora.tui import LiveTerminalUI

HIDE, SHOW = "\x1b[?25l", "\x1b[?25h"
REWIND = re.compile(r"\r\x1b\[(\d+)A\x1b\[J")
Edges = tuple[tuple[str, str], ...]


@pytest.fixture(autouse=True)
def _terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    _resize(monkeypatch, 100, 30)


def _resize(monkeypatch: pytest.MonkeyPatch, columns: int, lines: int) -> None:
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setenv("LINES", str(lines))


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class _Feed:
    # turns short calls into a well formed event log for one ui
    def __init__(self, ui: LiveTerminalUI) -> None:
        self._ui = ui
        self._seq = 0
        self._version = 0
        self.now = 1000.0

    def _send(self, event_type: Any, **fields: Any) -> None:
        self._version += event_type in (
            TaskAddedEvent,
            DependencyAddedEvent,
            GraphRolledBackEvent,
        )
        event = event_type(
            seq=self._seq,
            run_id="0123456789abcdef",
            timestamp=self.now,
            graph_version=self._version,
            **fields,
        )
        self._seq += 1
        self._ui.on_event(event)

    def start(self, *tasks: str | TaskSpec, edges: Edges = (), **fields: Any) -> None:
        specs = tuple(_spec(task) if isinstance(task, str) else task for task in tasks)
        self._send(RunStartedEvent, tasks=specs, edges=edges, **fields)

    def add(
        self, task_id: str, *prerequisites: str, proposed_by: str | None = None
    ) -> None:
        self._send(
            TaskAddedEvent,
            task=_spec(task_id),
            prerequisites=prerequisites,
            proposed_by=proposed_by,
        )

    def edge(self, prerequisite_id: str, dependent_id: str) -> None:
        self._send(
            DependencyAddedEvent,
            prerequisite_id=prerequisite_id,
            dependent_id=dependent_id,
        )

    def outcome(self, task_id: str, reason: str | None = None) -> None:
        proposal = AddTaskProposal(proposed_by="a", task=_spec(task_id))
        self._send(
            ProposalOutcomeEvent,
            proposal=proposal,
            applied=reason is None,
            reason=reason,
        )

    def roll_back(self, version: int) -> None:
        self._send(
            GraphRolledBackEvent, from_version=self._version, to_version=version
        )

    def dispatch(self, task_id: str, attempt: int = 1) -> None:
        self._send(TaskDispatchedEvent, task_id=task_id, attempt=attempt)

    def complete(self, task_id: str, attempt: int = 1, seconds: float = 0.02) -> None:
        self._send(
            TaskCompletedEvent, task_id=task_id, attempt=attempt, duration_s=seconds
        )

    def fail(
        self,
        task_id: str,
        attempt: int = 1,
        *,
        retry: bool = False,
        timed_out: bool = False,
        error: str = "RuntimeError: boom",
    ) -> None:
        self._send(
            TaskAttemptFailedEvent,
            task_id=task_id,
            attempt=attempt,
            error=error,
            will_retry=retry,
            timed_out=timed_out,
        )
        if not retry:
            self._send(TaskFailedEvent, task_id=task_id, attempts=attempt, error=error)

    def finish(self, **fields: Any) -> None:
        self._send(RunFinishedEvent, **fields)


def _spec(task_id: str) -> TaskSpec:
    return TaskSpec(id=task_id, title=f"title {task_id}")


def _live(**options: Any) -> tuple[LiveTerminalUI, _Feed, _Clock]:
    # interactive, but not started, so only render_frame shows anything
    clock = _Clock()
    options = {"color": False, "interactive": True, **options}
    ui = LiveTerminalUI(stream=io.StringIO(), clock=clock, **options)
    return ui, _Feed(ui), clock


def _sections(ui: LiveTerminalUI) -> list[list[str]]:
    # header, tree, summary, recent events
    return [section.split("\n") for section in ui.render_frame().split("\n\n")]


def _tree(ui: LiveTerminalUI) -> list[str]:
    return _sections(ui)[1]


def _screen(output: str) -> list[str]:
    # what is left on a terminal, checking that each frame replaces exactly the
    # one before it
    output = output.replace(HIDE, "").replace(SHOW, "")
    first, *rest = REWIND.split(output)
    frame = first
    for height, following in zip(rest[::2], rest[1::2], strict=True):
        assert int(height) == frame.count("\n")
        frame = following
    assert "\x1b" not in frame
    return frame.splitlines()


# frame


def test_frame_of_an_empty_graph() -> None:
    ui, _, _ = _live()

    assert ui.render_frame() == (
        "Dagvora · elapsed 00:00.0 · running 0/0\n"
        "\n"
        "  (no tasks)\n"
        "\n"
        "Done 0/0 | Running 0 | Failed 0 | Blocked 0 | Mutations +0/-0 | Retries 0"
    )


def test_frame_of_a_linear_chain_shows_every_state() -> None:
    ui, feed, clock = _live()
    ui.set_phase("Running DAG...")
    feed.start("a", "b", "c", "d", edges=(("a", "b"), ("b", "c"), ("a", "d")))
    feed.dispatch("a")
    feed.complete("a")
    feed.dispatch("b")
    clock.now += 61.24
    header, tree, summary, recent = _sections(ui)

    assert header == [
        "Dagvora · Running DAG... · run 01234567 · v0 · elapsed 01:01.2 · running 1/4"
    ]
    assert tree == [
        "  ✓ a title a (20ms)",
        "  ├── ⠹ b title b (1m01s)",
        "  │   └── ○ c title c",
        "  └── ● d title d",
    ]
    assert summary[0].startswith("Done 1/4 | Running 1 | Failed 0 | Blocked 0")
    assert recent[-1] == "[00:00.0] dispatch b (attempt 1)"


def test_frame_of_a_fan_out_is_sorted() -> None:
    ui, feed, _ = _live()
    feed.start("root", "c", "b", "a", edges=tuple(("root", task) for task in "cba"))

    assert _tree(ui) == [
        "  ● root title root",
        "  ├── ○ a title a",
        "  ├── ○ b title b",
        "  └── ○ c title c",
    ]


def test_frame_expands_a_diamond_once() -> None:
    ui, feed, _ = _live()
    edges = (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"))
    feed.start("a", "b", "c", "d", "e", edges=edges)

    assert _tree(ui) == [
        "  ● a title a",
        "  ├── ○ b title b",
        "  │   └── ○ d title d",
        "  │       └── ○ e title e",
        "  └── ○ c title c",
        "      └── ○ d title d (*)",
    ]


def test_frame_marks_tasks_added_mid_run() -> None:
    ui, feed, _ = _live()
    feed.start("a")
    feed.dispatch("a")
    feed.add("extra", "a", proposed_by="a")
    feed.outcome("extra")
    feed.outcome("a", reason="DuplicateTaskError: task id already exists: a")
    _, tree, summary, recent = _sections(ui)

    assert tree[1] == "  └── ○ extra title extra [dynamic]"
    assert "Mutations +1/-1" in summary[0]
    assert recent[-2:] == [
        "[00:00.0] +task extra (proposed by a)",
        "[00:00.0] proposal rejected: a -> +task a (DuplicateTaskError: task id "
        "already exists: a)",
    ]
    assert "v1" in ui.render_frame()


def test_frame_counts_retries() -> None:
    ui, feed, clock = _live()
    feed.start("a")
    for attempt in (1, 2):
        feed.dispatch("a", attempt)
        feed.now += 2
        feed.fail("a", attempt, retry=True)
    assert _tree(ui) == ["  ● a title a [retry #1]"]

    feed.dispatch("a", 3)
    clock.now += 0.5
    # the time covers all three attempts
    assert _tree(ui) == ["  ⠴ a title a [retry #2] (4.5s)"]
    assert ui.render_frame().count("✗ a attempt 2 failed — retrying") == 1
    assert "Retries 2" in ui.render_frame()


def test_frame_of_failed_timed_out_and_blocked_tasks() -> None:
    ui, feed, _ = _live()
    feed.start("a", "b", "c", edges=(("b", "c"),))
    feed.dispatch("a")
    feed.dispatch("b")
    feed.now += 1.5
    feed.fail("a")
    feed.fail("b", timed_out=True, error="TimeoutError: too slow")
    # until the run ends, c is not known to be stuck
    assert "Blocked 0" in ui.render_frame()

    feed.finish(failed=("a", "b"), blocked=("c",))
    _, tree, summary, recent = _sections(ui)
    assert tree == [
        "  ✗ a title a (1.5s)",
        "  ✗ b title b [timed out] (1.5s)",
        "  └── ○ c title c [blocked]",
    ]
    assert "Failed 2 | Blocked 1" in summary[0]
    assert recent[-3:] == [
        "[00:00.0] ✗ a attempt 1 failed — giving up: RuntimeError: boom",
        "[00:00.0] ✗ b attempt 1 timed out — giving up: TimeoutError: too slow",
        "[00:00.0] run finished: 0 completed, 2 failed, 1 blocked",
    ]


def test_work_held_back_by_the_budget_is_blocked() -> None:
    ui, feed, _ = _live()
    feed.start("a")
    feed.finish(blocked=("a",), budget_exhausted=True)

    assert _tree(ui) == ["  ○ a title a [blocked]"]
    assert "(budget exhausted)" in ui.render_frame()


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({}, "running 0/0"),
        ({"input_tokens": 950}, "running 0/0 · 950 tok"),
        (
            {"input_tokens": 12_000, "output_tokens": 400, "cost_usd": 0.08},
            "running 0/0 · 12.4k tok · $0.08",
        ),
        ({"output_tokens": 999_949}, "running 0/0 · 999.9k tok"),
        ({"output_tokens": 999_950}, "running 0/0 · 1.0M tok"),
        ({"cost_usd": 1.5}, "running 0/0 · $1.50"),
    ],
)
def test_header_shows_usage(usage: dict[str, Any], expected: str) -> None:
    ui, _, _ = _live()
    ui.set_usage(input_tokens=1, cost_usd=9.0)
    ui.set_usage(**usage)

    assert _sections(ui)[0][0].endswith(expected)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.04, "00:00.0"), (59.94, "00:59.9"), (59.97, "01:00.0"), (6001, "100:01.0")],
)
def test_elapsed_time_carries_when_it_rounds(seconds: float, expected: str) -> None:
    ui, _, clock = _live()
    clock.now += seconds

    assert f"elapsed {expected} " in ui.render_frame()


@pytest.mark.parametrize("title", ["long words " * 20, "漢字" * 60, "🚀" * 60])
def test_long_lines_are_cut_at_the_terminal_width(
    monkeypatch: pytest.MonkeyPatch, title: str
) -> None:
    _resize(monkeypatch, 60, 30)
    ui, feed, _ = _live()
    ui.set_phase("Repairing plan (attempt 2/4)...")
    ui.set_usage(input_tokens=12_400, cost_usd=0.08)
    feed.start(TaskSpec(id="a", title=title))
    feed.dispatch("a")
    feed.fail("a", retry=True, error="E" * 500)
    feed.dispatch("a", 2)
    header, (task,), _, recent = _sections(ui)

    lines = ui.render_frame().split("\n")
    assert max(tui._width(line) for line in lines) <= 60
    assert header[0].endswith("...")
    assert recent[-2].endswith("E...")
    # the title gives way, not what follows it
    assert task.endswith("... [retry #1] (<1ms)")


def test_a_deep_chain_stays_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    _resize(monkeypatch, 60, 30)
    ui, feed, _ = _live()
    ids = [f"t{number:02d}" for number in range(40)]
    feed.start(*ids, edges=tuple(zip(ids, ids[1:], strict=False)))
    tree = _tree(ui)

    assert len(tree) == 40
    assert tree[-1].startswith("...")
    assert tree[-1].endswith("└── ○ t39 title t39")
    assert max(map(len, tree)) <= 60


@pytest.mark.parametrize("columns", [1, 2, 3, 10])
def test_tiny_terminals_do_not_break_the_frame(
    monkeypatch: pytest.MonkeyPatch, columns: int
) -> None:
    _resize(monkeypatch, columns, 30)
    ui, feed, _ = _live()
    feed.start("a", "b", edges=(("a", "b"),))

    assert max(map(len, ui.render_frame().split("\n"))) <= columns


def test_a_tall_tree_is_cut_around_the_running_task() -> None:
    ui, feed, _ = _live(max_log_lines=0)
    feed.start(*(f"t{number:02d}" for number in range(40)))
    feed.dispatch("t20")
    lines = ui.render_frame(max_lines=12).split("\n")

    assert len(lines) == 12
    assert any("⠋ t20" in line for line in lines)
    assert "  ... 33 more lines" in lines
    assert lines[-1].startswith("Done 0/40")
    assert len(ui.render_frame().split("\n")) == 44


def test_rendering_changes_nothing() -> None:
    ui, feed, clock = _live()
    feed.start("a")
    feed.dispatch("a")
    first = ui.render_frame()
    clock.now += 0.1

    assert ui.render_frame() != first
    clock.now -= 0.1
    assert ui.render_frame() == first


def test_the_event_feed_keeps_the_latest_lines() -> None:
    ui, _, clock = _live(max_log_lines=2)
    for number in range(4):
        ui.log(f"message {number}")
        clock.now += 1

    assert _sections(ui)[-1] == ["[00:02.0] message 2", "[00:03.0] message 3"]


def test_control_characters_cannot_reach_the_terminal() -> None:
    evil = "x\x1b[2J\r\n\u202ey"
    for interactive in (True, False):
        stream = io.StringIO()
        ui = LiveTerminalUI(
            stream=stream, title=evil, interactive=interactive, color=False
        )
        feed = _Feed(ui)
        ui.set_phase(evil)
        ui.log(evil)
        feed.start(TaskSpec(id=evil, title=evil))
        feed.dispatch(evil)
        feed.fail(evil, error=evil)
        asyncio.run(_start_and_stop(ui))
        output = ui.render_frame() + stream.getvalue()
        output = REWIND.sub("", output).replace(HIDE, "").replace(SHOW, "")

        assert not set("\x1b\r\u202e") & set(output)
        assert "x\\x1b[2J\\r\\n\\u202ey" in output


async def _start_and_stop(ui: LiveTerminalUI) -> None:
    async with ui:
        pass


# rollbacks and resumed runs


def test_frame_follows_rollbacks_in_both_directions() -> None:
    ui, feed, _ = _live()
    feed.start("a", "b")
    feed.add("c", "a")
    feed.edge("c", "b")
    feed.roll_back(0)
    assert _tree(ui) == ["  ● a title a", "  ● b title b"]

    feed.roll_back(2)
    assert _tree(ui) == [
        "  ● a title a",
        "  └── ○ c title c",
        "      └── ○ b title b",
    ]


def test_attached_without_the_earlier_events_it_still_works() -> None:
    ui, feed, _ = _live()
    feed.dispatch("a")
    feed.add("b", "a", "unseen")
    feed.edge("unseen", "a")
    feed.roll_back(0)
    feed.complete("a")

    assert ui.state.state_of("a") is TaskState.COMPLETED
    assert "  ● unseen" in _tree(ui)


def test_tasks_settled_before_the_run_have_no_duration() -> None:
    ui, feed, _ = _live()
    states = (("a", TaskState.COMPLETED), ("b", TaskState.RUNNING))
    feed.start("a", "b", initial_states=states)

    assert _tree(ui) == ["  ✓ a title a", "  ⠋ b title b (<1ms)"]


def test_load_events_rejects_a_log_without_its_start() -> None:
    ui, feed, _ = _live()
    feed.start("a")
    before = ui.render_frame()
    ui.load_events([])
    event = TaskDispatchedEvent(
        seq=1, run_id="r", timestamp=0.0, graph_version=0, task_id="a", attempt=1
    )
    with pytest.raises(PersistenceError):
        ui.load_events([event])

    assert ui.render_frame() == before


# color


def test_color_marks_each_state() -> None:
    ui, feed, _ = _live(color=True)
    feed.start("a", "b", "c", "d", "e", edges=(("b", "e"),))
    feed.dispatch("a")
    feed.complete("a")
    feed.dispatch("b")
    feed.dispatch("c")
    feed.fail("c")
    frame = ui.render_frame()

    assert "\x1b[32m✓\x1b[0m a" in frame
    assert "\x1b[33m⠋\x1b[0m b" in frame
    assert "\x1b[31m✗\x1b[0m c" in frame
    assert "\x1b[36m●\x1b[0m d" in frame
    assert "\x1b[2m○\x1b[0m e" in frame


def test_color_does_not_change_the_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    _resize(monkeypatch, 40, 30)
    frames = []
    for color in (True, False):
        ui, feed, _ = _live(color=color)
        feed.start(TaskSpec(id="a", title="long words " * 20))
        frames.append(re.sub(r"\x1b\[\d+m", "", ui.render_frame()))

    assert frames[0] == frames[1]


@pytest.mark.parametrize(
    ("no_color", "options", "expected"),
    [
        ("", {}, True),
        ("1", {}, False),
        ("1", {"color": True}, True),
        ("", {"color": False}, False),
        ("", {"interactive": False}, False),
    ],
)
def test_color_defaults(
    monkeypatch: pytest.MonkeyPatch,
    no_color: str,
    options: dict[str, Any],
    expected: bool,
) -> None:
    monkeypatch.setenv("NO_COLOR", no_color)
    ui = LiveTerminalUI(stream=_Terminal(), **options)

    assert ("\x1b[" in ui.render_frame()) is expected


def test_interactivity_and_stream_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    assert LiveTerminalUI(stream=_Terminal()).interactive
    assert not LiveTerminalUI(stream=io.StringIO()).interactive
    assert not LiveTerminalUI(stream=_Terminal(), interactive=False).interactive

    LiveTerminalUI(interactive=False).log("hello")
    assert capsys.readouterr().out == "[00:00.0] hello\n"


@pytest.mark.parametrize("options", [{"max_log_lines": -1}, {"refresh_interval_s": 0}])
def test_bad_options_are_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LiveTerminalUI(stream=io.StringIO(), **options)


# interactive mode


def _terminal_ui(**options: Any) -> tuple[LiveTerminalUI, _Terminal]:
    # by default the ticker sleeps for longer than any test runs
    stream = _Terminal()
    options = {"color": False, "refresh_interval_s": 3600, "clock": _Clock(), **options}
    return LiveTerminalUI(stream=stream, **options), stream


def test_live_view_redraws_in_place_and_leaves_the_last_frame() -> None:
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        async with ui:
            assert stream.getvalue().endswith(HIDE)
            assert SHOW not in stream.getvalue()
            feed = _Feed(ui)
            drawn = len(REWIND.findall(stream.getvalue()))
            feed.start("a", "b", edges=(("a", "b"),))
            feed.dispatch("a")
            feed.complete("a")
            assert len(REWIND.findall(stream.getvalue())) == drawn + 3
            ui.set_phase("Done")

    asyncio.run(scenario())
    output = stream.getvalue()

    assert output.count(HIDE) == output.count(SHOW) == 1
    assert output.endswith(SHOW)
    assert "\x1b[?1049h" not in output
    assert _screen(output) == ui.render_frame().split("\n")
    assert "Done · run 01234567" in _screen(output)[0]


@pytest.mark.parametrize(
    "error", [RuntimeError, KeyboardInterrupt, asyncio.CancelledError]
)
def test_cursor_is_restored_after_an_error(error: type[BaseException]) -> None:
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        # caught here, since asyncio.run handles an interrupt in its own way
        with pytest.raises(error):
            async with ui:
                raise error("stop")
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())

    assert stream.getvalue().endswith(SHOW)
    assert f"Stopped ({error.__name__})" in _screen(stream.getvalue())[0]


def test_cursor_is_restored_when_the_caller_is_cancelled() -> None:
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        entered = asyncio.Event()

        async def hang() -> None:
            async with ui:
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(hang())
        await entered.wait()
        task.cancel()
        await asyncio.wait([task])
        assert task.cancelled()

    asyncio.run(scenario())

    assert stream.getvalue().endswith(SHOW)


def test_cursor_is_restored_when_the_last_frame_cannot_be_drawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ui, stream = _terminal_ui()

    def broken(**_: Any) -> str:
        raise RuntimeError("cannot draw")

    async def scenario() -> None:
        await ui.start()
        monkeypatch.setattr(ui, "render_frame", broken)
        with pytest.raises(RuntimeError, match="cannot draw"):
            await ui.stop()

    asyncio.run(scenario())

    assert stream.getvalue().endswith(SHOW)


def test_ticker_refreshes_without_events_and_ends_with_the_view() -> None:
    clock = _Clock()
    ui, stream = _terminal_ui(refresh_interval_s=1e-6, clock=clock)

    async def scenario() -> None:
        async with asyncio.timeout(5):
            await ui.start()
            clock.now += 7
            while "elapsed 00:07.0" not in stream.getvalue():
                await asyncio.sleep(0)
            await ui.stop()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    clock.now += 60

    assert "elapsed 00:07.0" in ui.render_frame()


def test_start_and_stop_can_be_repeated() -> None:
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        await ui.stop()
        assert stream.getvalue() == ""
        await ui.start()
        await ui.start()
        await ui.stop()
        await ui.stop()
        ui.log("not drawn")
        assert stream.getvalue().count(HIDE) == stream.getvalue().count(SHOW) == 1

        # a new view starts below the old one rather than over it
        before = len(stream.getvalue())
        await ui.start()
        assert not REWIND.search(stream.getvalue()[before:])
        await ui.stop()

    asyncio.run(scenario())


def test_live_frames_fit_the_screen_but_the_last_one_is_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _resize(monkeypatch, 80, 12)
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        async with ui:
            _Feed(ui).start(*(f"t{number:02d}" for number in range(30)))

    asyncio.run(scenario())
    output = stream.getvalue()

    assert max(int(height) for height in REWIND.findall(output)) <= 11
    assert sum(" ● t" in line for line in _screen(output)) == 30


def test_redraw_counts_the_rows_of_lines_that_a_resize_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ui, stream = _terminal_ui()

    async def scenario() -> None:
        async with ui:
            before = ui.render_frame().split("\n")
            _resize(monkeypatch, 40, 30)
            ui.set_phase("Planning...")
            rows = sum(max(1, -(-len(line) // 40)) for line in before)
            assert rows > len(before)
            assert REWIND.findall(stream.getvalue()) == [str(rows)]

    asyncio.run(scenario())


def test_symbols_missing_from_the_encoding_are_replaced() -> None:
    raw = io.BytesIO()
    ui = LiveTerminalUI(
        stream=io.TextIOWrapper(raw, encoding="ascii"), interactive=False
    )
    ui.log("✗ failed")

    assert raw.getvalue() == b"[00:00.0] ? failed\n"


# plain mode


def test_plain_mode_prints_lines_and_a_final_tree() -> None:
    clock = _Clock()
    stream = io.StringIO()
    ui = LiveTerminalUI(stream=stream, clock=clock)

    async def scenario() -> None:
        async with ui:
            feed = _Feed(ui)
            clock.now += 0.1
            ui.set_phase("Planning...")
            ui.set_phase("Planning...")
            clock.now += 0.3
            feed.start("schema")
            feed.dispatch("schema")
            clock.now += 0.2
            feed.add("migration", "schema", proposed_by="schema")
            proposal = AddTaskProposal(proposed_by="schema", task=_spec("migration"))
            feed._send(ProposalOutcomeEvent, proposal=proposal, applied=True)
            feed.complete("schema")
            ui.log("hello")

    asyncio.run(scenario())
    log, tree = stream.getvalue().split("\n\n")

    assert log.split("\n") == [
        "[00:00.1] phase: Planning...",
        "[00:00.4] run started: 1 tasks",
        "[00:00.4] dispatch schema (attempt 1)",
        "[00:00.6] proposal applied: schema -> +task migration",
        "[00:00.6] completed schema (20ms)",
        "[00:00.6] hello",
    ]
    assert tree.startswith("Run 0123456789abcdef (graph v1)\n  schema ✓ (20ms)\n")
    assert "migration ○ [pending] [dynamic]" in tree
    assert "\x1b" not in stream.getvalue()


def test_plain_mode_reports_an_error_and_does_not_cut_lines() -> None:
    stream = io.StringIO()
    ui = LiveTerminalUI(stream=stream, clock=_Clock())

    async def scenario() -> None:
        async with ui:
            ui.log("x" * 500)
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        asyncio.run(scenario())

    assert "x" * 500 in stream.getvalue()
    assert "[00:00.0] phase: Stopped (RuntimeError)\n" in stream.getvalue()


# with a real scheduler

Behavior = Callable[[int], Awaitable[None]]


class _Executor:
    # a task without a behavior succeeds at once; a behavior gets the attempt
    def __init__(self, behaviors: Mapping[str, Behavior] | None = None) -> None:
        self._behaviors = behaviors or {}
        self._attempts: dict[str, int] = {}

    async def execute(self, spec: TaskSpec) -> None:
        self._attempts[spec.id] = self._attempts.get(spec.id, 0) + 1
        if spec.id in self._behaviors:
            await self._behaviors[spec.id](self._attempts[spec.id])


async def _discover(attempt: int) -> None:
    proposals = current_proposals()
    proposals.propose_task(_spec("migration"), prerequisites=["schema"])
    proposals.propose_dependency("migration", "api")
    proposals.propose_dependency("ui", "api")


async def _fail_once(attempt: int) -> None:
    if attempt == 1:
        raise ConnectionError("flaky")


def _graph() -> TaskGraph:
    graph = TaskGraph()
    for task_id in ("schema", "api", "ui"):
        graph.add_task(_spec(task_id))
    graph.add_dependency("schema", "api")
    graph.add_dependency("api", "ui")
    return graph


@pytest.mark.parametrize("interactive", [True, False])
def test_live_view_of_a_run_that_changes_its_graph(interactive: bool) -> None:
    stream = io.StringIO()
    ui = LiveTerminalUI(
        stream=stream,
        interactive=interactive,
        color=False,
        max_log_lines=20,
        refresh_interval_s=3600,
    )
    graph = _graph()
    mismatches: list[str] = []

    def compare(event: Any) -> None:
        # readiness is the one thing the scheduler updates without an event
        ui.on_event(event)
        shown, actual = ui.state.snapshot(), scheduler.state.snapshot()
        waiting = {TaskState.READY: TaskState.PENDING}
        if {task: waiting.get(state, state) for task, state in shown.items()} != {
            task: waiting.get(state, state) for task, state in actual.items()
        } or ui.graph.dependencies != graph.dependencies:
            mismatches.append(event.event_type)

    scheduler = Scheduler(
        graph,
        _Executor({"schema": _discover, "ui": _fail_once}),
        config=SchedulerConfig(max_retries=1),
        observer=compare,
    )

    async def scenario() -> None:
        async with ui:
            await scheduler.run()

    asyncio.run(scenario())

    assert mismatches == []
    assert ui.state.snapshot() == scheduler.state.snapshot()
    durations = re.compile(r"\((<1ms|[\d.]+m?s)\)")
    assert [durations.sub("(T)", line) for line in _tree(ui)] == [
        "  ✓ schema title schema (T)",
        "  ├── ✓ api title api (T)",
        "  │   └── ✓ ui title ui [retry #1] (T)",
        "  └── ✓ migration title migration [dynamic] (T)",
        "      └── ✓ api title api (T) (*)",
    ]
    output = stream.getvalue()
    assert "Done 4/4" in ui.render_frame()
    assert "Mutations +2/-1 | Retries 1" in ui.render_frame()
    assert "proposal rejected: schema -> +edge ui -> api (CycleError:" in output
    assert "✗ ui attempt 1 failed — retrying: ConnectionError: flaky" in output
    if interactive:
        assert "+edge migration -> api (proposed by schema)" in output
        assert _screen(output) == ui.render_frame().split("\n")
    else:
        assert "proposal applied: schema -> +edge migration -> api" in output
        assert "\x1b" not in output


def test_loaded_events_carry_over_into_a_resumed_run() -> None:
    store = InMemoryEventStore()

    async def crash() -> None:
        started = asyncio.Event()

        async def start_and_hang(attempt: int) -> None:
            started.set()
            await asyncio.Event().wait()

        scheduler = Scheduler(
            _graph(),
            _Executor({"schema": _discover, "api": start_and_hang}),
            event_store=store,
            run_id="r",
        )
        run = asyncio.create_task(scheduler.run())
        await started.wait()
        run.cancel()
        await asyncio.wait([run])

    asyncio.run(crash())
    ui, _, _ = _live()
    ui.set_usage(input_tokens=5)
    ui.load_events(iter(store.load("r")))
    header, tree, summary, recent = _sections(ui)

    assert "run r · v2" in header[0]
    assert "5 tok" in header[0]
    # cut off by the crash, so it is ready to run again
    assert "● api title api" in tree[1]
    assert "migration title migration [dynamic]" in tree[3]
    assert summary[0].startswith("Done 2/4 | Running 0")
    assert recent == [
        f"[00:00.0] loaded {len(store.load('r'))} earlier events: "
        "2/4 tasks completed"
    ]

    resumed = Scheduler.resume("r", store, _Executor(), observer=ui.on_event)
    asyncio.run(resumed.run())
    assert ui.graph.dependencies == resumed.graph.dependencies
    assert ui.state.snapshot() == resumed.state.snapshot()
    assert "Done 4/4" in ui.render_frame()
    # an attempt that a crash cut off is not a retry
    assert "Retries 0" in ui.render_frame()


def test_a_narrow_header_keeps_the_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    ui, feed, _ = _live()
    ui.set_phase("Running DAG...")
    ui.set_usage(input_tokens=12_400, cost_usd=0.08)
    feed.start("a")
    ends = {}
    for columns in (100, 90, 80, 70):
        _resize(monkeypatch, columns, 30)
        ends[columns] = _sections(ui)[0][0].partition("DAG... · ")[2]

    usage = "12.4k tok · $0.08"
    assert ends == {
        100: f"run 01234567 · v0 · elapsed 00:00.0 · running 0/1 · {usage}",
        90: f"elapsed 00:00.0 · running 0/1 · {usage}",
        80: f"elapsed 00:00.0 · running 0/1 · {usage}",
        70: f"elapsed 00:00.0 · {usage}",
    }
