import asyncio
import json
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import dagvora
from dagvora import (
    AgentBackendError,
    AgentStepResponse,
    CallablePlannerBackend,
    CodingAgentExecutor,
    DAGPlanner,
    InMemoryEventStore,
    PersistenceError,
    RunEvent,
    Scheduler,
    SchedulerConfig,
    ScriptedAgentBackend,
    SQLiteEventStore,
    TaskAttemptFailedEvent,
    TaskCompletedEvent,
    TaskDispatchedEvent,
    TaskGraph,
    TaskSpec,
    TaskState,
    TaskWorktree,
    ToolCall,
    WorktreeError,
    WorktreeManager,
    current_proposals,
    replay_events,
)

_AUTHOR = ("-c", "user.name=Test", "-c", "user.email=test@local")


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=path, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "global.gitconfig"
    config.write_text("[user]\n\tuseConfigOnly = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "--quiet", "-b", "main")
    (path / "base.txt").write_text("base\n")
    _git(path, "add", "--all")
    _git(path, *_AUTHOR, "commit", "--quiet", "-m", "base")
    return path


def _graph(*task_ids: str, edges: Sequence[tuple[str, str]] = ()) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(TaskSpec(id=task_id, title=f"Do {task_id}"))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _call(name: str, **arguments: Any) -> AgentStepResponse:
    return AgentStepResponse(
        tool_calls=(ToolCall(f"call-{name}", name, arguments),),
        stop_reason="tool_use",
    )


def _write(path: str, content: str = "done\n") -> AgentStepResponse:
    return _call("write_file", path=path, content=content)


def _attempts(*attempts: Sequence[AgentStepResponse | Exception]) -> Any:
    # one list of turns per attempt; every attempt starts a new conversation
    started = -1

    def script(messages: list[dict[str, Any]]) -> AgentStepResponse:
        nonlocal started
        position = sum(message["role"] == "assistant" for message in messages)
        started += position == 0
        turns = attempts[started]
        turn = turns[position] if position < len(turns) else AgentStepResponse()
        if isinstance(turn, Exception):
            raise turn
        return turn

    return script


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _branches(repo: Path) -> list[str]:
    return _git(
        repo, "for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads/dagvora/"
    ).splitlines()


def _files(repo: Path, ref: str) -> set[str]:
    return set(_git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


def _worktree_count(repo: Path) -> int:
    # includes the main checkout
    return _git(repo, "worktree", "list", "--porcelain").count("worktree ")


def _dispatched(events: Sequence[RunEvent]) -> list[str]:
    return [e.task_id for e in events if isinstance(e, TaskDispatchedEvent)]


# full pipeline


def test_plan_with_repair_runs_in_worktrees_and_merges_to_main(
    repo: Path, tmp_path: Path
) -> None:
    def plan(schema_prerequisites: list[str]) -> str:
        tasks = [
            {"id": "schema", "title": "S", "prerequisites": schema_prerequisites},
            {"id": "config", "title": "C"},
            {"id": "api", "title": "A", "prerequisites": ["schema", "config"]},
        ]
        return json.dumps({"tasks": tasks})

    prompts: list[str] = []

    def reply(system_prompt: str, user_prompt: str) -> str:
        prompts.append(user_prompt)
        # the first plan makes schema and api wait for each other
        return plan(["api"] if len(prompts) == 1 else [])

    async def scenario() -> None:
        graph = TaskGraph()
        manager = WorktreeManager(repo, run_id="run")
        executor = CodingAgentExecutor(
            manager,
            ScriptedAgentBackend(
                {
                    "schema": [_write("schema.py", "VERSION = 1\n")],
                    "config": [_write("config.py", "PORT = 80\n")],
                    "api": [
                        # fails unless both parents are merged into the worktree
                        _call(
                            "run_command",
                            command=_python(
                                "import config, schema; open('api.py', 'w').write("
                                "f'API = {config.PORT + schema.VERSION}\\n')"
                            ),
                        )
                    ],
                }
            ),
            graph,
            verify_command=_python(
                "import pathlib; "
                "[compile(p.read_text(), p, 'exec') for p in "
                "pathlib.Path().glob('*.py')]"
            ),
        )
        with SQLiteEventStore(tmp_path / "events.db") as store:
            scheduler = Scheduler(graph, executor, event_store=store, run_id="run")
            planned = await DAGPlanner(CallablePlannerBackend(reply)).plan_into(
                "build the api", scheduler
            )
            assert (planned.applied, planned.repairs) == (True, 1)
            assert "cycle" in prompts[1]

            summary = await scheduler.run()
            assert summary.completed == ("api", "config", "schema")
            replayed = replay_events(store.load("run"))
            assert replayed.finished
            assert replayed.graph.dependencies["api"] == {"schema", "config"}

        # main moves only when a branch is merged into it
        assert _files(repo, "main") == {"base.txt"}
        verification = executor.records["api"].verification
        assert verification is not None and verification.exit_code == 0
        # the worktree is gone by now; merging needs only the branch
        finished = TaskWorktree(
            "api", manager.worktree_root / "api", executor.branches["api"], "HEAD"
        )
        assert not finished.path.exists()
        await manager.merge_to_branch(finished, "main")
        assert (repo / "api.py").read_text() == "API = 81\n"
        assert _files(repo, "main") == {"base.txt", "schema.py", "config.py", "api.py"}
        assert _git(repo, "status", "--porcelain") == ""

        await manager.cleanup_run(delete_branches=True)
        assert _branches(repo) == [] and _worktree_count(repo) == 1

    asyncio.run(scenario())


# retries


def test_retry_after_failed_verification_starts_clean(repo: Path) -> None:
    graph = _graph("A", "B", edges=[("A", "B")])
    executor = CodingAgentExecutor(
        WorktreeManager(repo, run_id="run"),
        ScriptedAgentBackend(
            {
                "A": _attempts(
                    [_write("value.py", "value = 1\n"), _write("junk.txt")],
                    [_write("value.py", "value = 2\n")],
                ),
                "B": [_write("b.txt")],
            }
        ),
        graph,
        verify_command=_python("import value; assert value.value == 2"),
    )
    store = InMemoryEventStore()
    config = SchedulerConfig(max_retries=1)
    summary = asyncio.run(
        Scheduler(
            graph, executor, config=config, event_store=store, run_id="run"
        ).run()
    )

    assert summary.completed == ("A", "B")
    assert summary.attempts == {"A": 2, "B": 1}
    [failure] = [
        e for e in store.load("run") if isinstance(e, TaskAttemptFailedEvent)
    ]
    assert failure.error.startswith("VerificationError")
    # B has the work of attempt 2 and nothing of attempt 1
    assert _git(repo, "show", "dagvora/run/B:value.py") == "value = 2"
    assert _files(repo, "dagvora/run/B") == {"base.txt", "value.py", "b.txt"}
    assert _worktree_count(repo) == 1


def test_retry_after_the_worker_raises(repo: Path) -> None:
    graph = _graph("A")
    executor = CodingAgentExecutor(
        WorktreeManager(repo, run_id="run"),
        ScriptedAgentBackend(
            {
                "A": _attempts(
                    [_write("half.txt"), AgentBackendError("overloaded")],
                    [_write("a.txt")],
                )
            }
        ),
        graph,
    )
    summary = asyncio.run(
        Scheduler(graph, executor, config=SchedulerConfig(max_retries=1)).run()
    )
    assert summary.completed == ("A",)
    assert _files(repo, "dagvora/run/A") == {"base.txt", "a.txt"}


def test_retry_after_a_timeout(repo: Path) -> None:
    turns = 0

    async def script(messages: list[dict[str, Any]]) -> AgentStepResponse:
        nonlocal turns
        turns += 1
        if turns == 1:
            return _write("half.txt")
        if turns == 2:
            await asyncio.Event().wait()
        return _write("a.txt") if len(messages) == 1 else AgentStepResponse()

    graph = _graph("A")
    executor = CodingAgentExecutor(
        WorktreeManager(repo, run_id="run"), ScriptedAgentBackend({"A": script}), graph
    )
    config = SchedulerConfig(max_retries=1, task_timeout_s=1.0)
    summary = asyncio.run(Scheduler(graph, executor, config=config).run())
    assert (summary.completed, summary.timed_out) == (("A",), ("A",))
    assert _files(repo, "dagvora/run/A") == {"base.txt", "a.txt"}
    assert _worktree_count(repo) == 1


def test_exhausted_retries_leave_nothing_behind(repo: Path) -> None:
    graph = _graph("A", "B", edges=[("A", "B")])
    manager = WorktreeManager(repo, run_id="run")
    executor = CodingAgentExecutor(
        manager,
        ScriptedAgentBackend({"A": [_write("a.txt")], "B": []}),
        graph,
        verify_command=_python("raise SystemExit(3)"),
    )
    summary = asyncio.run(
        Scheduler(graph, executor, config=SchedulerConfig(max_retries=2)).run()
    )
    assert (summary.failed, summary.blocked) == (("A",), ("B",))
    assert summary.attempts == {"A": 3}
    record = executor.records["A"]
    assert record.branch is None
    assert record.error is not None and record.error.startswith("VerificationError")
    assert _branches(repo) == [] and _worktree_count(repo) == 1
    assert list(manager.worktree_root.iterdir()) == []


def test_kept_worktree_of_a_failed_attempt_is_replaced(repo: Path) -> None:
    graph = _graph("A")
    manager = WorktreeManager(repo, run_id="run")
    executor = CodingAgentExecutor(
        manager,
        ScriptedAgentBackend(
            {"A": _attempts([_write("first.txt")], [_write("second.txt")])}
        ),
        graph,
        verify_command=_python("raise SystemExit(3)"),
        keep_worktrees=True,
    )
    summary = asyncio.run(
        Scheduler(graph, executor, config=SchedulerConfig(max_retries=1)).run()
    )
    # both attempts reached verification, and the last one can be inspected
    assert summary.attempts == {"A": 2}
    record = executor.records["A"]
    assert record.error is not None and record.error.startswith("VerificationError")
    assert record.branch == "dagvora/run/A"
    assert (manager.worktree_root / "A" / "second.txt").exists()
    assert not (manager.worktree_root / "A" / "first.txt").exists()


def test_failed_cleanup_does_not_hide_the_failure(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = WorktreeManager(repo, run_id="run")
    executor = CodingAgentExecutor(
        manager,
        ScriptedAgentBackend({"A": [AgentStepResponse(stop_reason="refusal")]}),
        _graph("A"),
    )

    async def fail(*args: Any, **options: Any) -> None:
        raise WorktreeError("disk is stuck")

    monkeypatch.setattr(manager, "cleanup_worktree", fail)
    with pytest.raises(WorktreeError, match="refusal") as caught:
        asyncio.run(executor.execute(TaskSpec(id="A", title="Do A")))
    assert caught.value.__notes__ == ["cleanup also failed: disk is stuck"]
    # what is left is still there to look at
    assert executor.records["A"].branch == "dagvora/run/A"


# crash and resume

# runs in a process of its own and dies without any cleanup, as a kill would
_CRASHING_RUN = """
import asyncio, os, sys
from pathlib import Path
from dagvora import (
    AgentStepResponse, CodingAgentExecutor, Scheduler, ScriptedAgentBackend,
    SQLiteEventStore, TaskGraph, TaskSpec, ToolCall, WorktreeManager,
)

repo, db_path, crash_in = Path(sys.argv[1]), sys.argv[2], sys.argv[3]

def write(path, **more):
    calls = [ToolCall("1", "write_file", {"path": path, "content": "first run\\n"})]
    if more:
        calls.append(ToolCall("2", "propose_task", more))
    return AgentStepResponse(tool_calls=tuple(calls), stop_reason="tool_use")

def crash(messages):
    os._exit(9)

def script(task_id):
    turns = [write(f"{task_id}.txt")]
    if task_id == "A":
        turns = [write("A.txt", id="extra", title="Extra", prerequisites=["A"])]
    if task_id == crash_in:
        turns += [write("dirty.txt"), crash]
    return turns

graph = TaskGraph()
for task_id in "ABC":
    graph.add_task(TaskSpec(id=task_id, title=f"Do {task_id}"))
graph.add_dependency("A", "B")
graph.add_dependency("B", "C")
executor = CodingAgentExecutor(
    WorktreeManager(repo, run_id="run"),
    ScriptedAgentBackend({t: script(t) for t in ("A", "B", "C", "extra")}),
    graph,
)
store = SQLiteEventStore(db_path)
asyncio.run(Scheduler(graph, executor, event_store=store, run_id="run").run())
"""


def _crash(repo: Path, db_path: Path, crash_in: str) -> None:
    result = subprocess.run(
        (sys.executable, "-c", textwrap.dedent(_CRASHING_RUN), repo, db_path, crash_in),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 9, result.stderr


def test_resume_after_a_hard_crash(repo: Path, tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    _crash(repo, db_path, "B")
    stale = repo / ".dagvora/worktrees/run/B"
    assert (stale / "dirty.txt").exists()
    assert "dagvora/run/B" in _branches(repo)
    a_sha = _git(repo, "rev-parse", "dagvora/run/A")

    graph = TaskGraph()
    seen_by_b: set[str] = set()

    def b(messages: list[dict[str, Any]]) -> AgentStepResponse:
        if len(messages) > 1:
            return AgentStepResponse()
        seen_by_b.update(path.name for path in stale.iterdir())
        return _write("B.txt", "second run\n")

    # no script for A, so running it again would fail
    executor = CodingAgentExecutor(
        WorktreeManager(repo, run_id="run"),
        ScriptedAgentBackend({"B": b, "C": [_write("C.txt")], "extra": []}),
        graph,
        verify_command=_python("open('A.txt')"),
    )
    with SQLiteEventStore(db_path) as store:
        before = len(store.load("run"))
        scheduler = Scheduler.resume("run", store, executor, graph=graph)
        assert scheduler.state.state_of("A") is TaskState.COMPLETED
        assert scheduler.state.state_of("B") is TaskState.PENDING
        summary = asyncio.run(scheduler.run())
        resumed = _dispatched(store.load("run")[before:])

    # the task A proposed before the crash is still in the graph
    assert summary.completed == ("A", "B", "C", "extra")
    assert "A" not in resumed and {"B", "C"} <= set(resumed)
    assert (summary.attempts["A"], summary.attempts["B"]) == (1, 2)
    assert _git(repo, "rev-parse", "dagvora/run/A") == a_sha
    # B started from A's branch, without the dirt of the interrupted attempt
    assert seen_by_b == {".git", "base.txt", "A.txt"}
    assert _files(repo, "dagvora/run/C") == {"base.txt", "A.txt", "B.txt", "C.txt"}
    assert _git(repo, "show", "dagvora/run/C:B.txt") == "second run"
    assert _worktree_count(repo) == 1
    assert _git(repo, "status", "--porcelain") == ""


def test_resume_twice_after_two_crashes(repo: Path, tmp_path: Path) -> None:
    # the last task sees branches written by two earlier processes
    db_path = tmp_path / "events.db"
    _crash(repo, db_path, "B")

    def resume(scripts: dict[str, Any]) -> tuple[Scheduler, CodingAgentExecutor]:
        graph = TaskGraph()
        executor = CodingAgentExecutor(
            WorktreeManager(repo, run_id="run"), ScriptedAgentBackend(scripts), graph
        )
        return Scheduler.resume("run", store, executor, graph=graph), executor

    async def interrupt_c() -> None:
        reached_c = asyncio.Event()

        async def hang(messages: list[dict[str, Any]]) -> AgentStepResponse:
            reached_c.set()
            await asyncio.Event().wait()
            raise AssertionError

        scheduler, _ = resume({"B": [_write("B.txt")], "C": hang, "extra": []})
        run = asyncio.create_task(scheduler.run())
        await asyncio.wait_for(reached_c.wait(), 30)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    with SQLiteEventStore(db_path) as store:
        asyncio.run(interrupt_c())
        # a cancelled worker removes its own unfinished branch
        assert "dagvora/run/C" not in _branches(repo)
        scheduler, executor = resume({"C": [_write("C.txt")], "extra": []})
        summary = asyncio.run(scheduler.run())
    assert summary.completed == ("A", "B", "C", "extra")
    assert _files(repo, "dagvora/run/C") == {"base.txt", "A.txt", "B.txt", "C.txt"}

    # branches are only looked up as needed, so ask for the rest to use them all
    asyncio.run(executor.sync_completed_branches(summary.completed))
    assert set(executor.branches) == {"A", "B", "C", "extra"}


class _LosesCompletionOf(InMemoryEventStore):
    # dies in the gap between a worker's commit and the event that records it
    def __init__(self, task_id: str) -> None:
        super().__init__()
        self.task_id: str | None = task_id

    def append(self, event: RunEvent) -> None:
        if isinstance(event, TaskCompletedEvent) and event.task_id == self.task_id:
            raise PersistenceError("disk full")
        super().append(event)


@pytest.mark.parametrize("new_process", [True, False])
def test_unrecorded_completion_runs_again(repo: Path, new_process: bool) -> None:
    graph = _graph("A", "B", edges=[("A", "B")])
    scripts = {
        "A": _attempts([_write("lost.txt")], [_write("a.txt")]),
        "B": [_write("b.txt")],
    }

    def make_executor(graph: TaskGraph) -> CodingAgentExecutor:
        return CodingAgentExecutor(
            WorktreeManager(repo, run_id="run"), ScriptedAgentBackend(scripts), graph
        )

    store = _LosesCompletionOf("A")
    scheduler = Scheduler(graph, make_executor(graph), event_store=store, run_id="run")
    with pytest.raises(PersistenceError, match="disk full"):
        asyncio.run(scheduler.run())
    assert _files(repo, "dagvora/run/A") == {"base.txt", "lost.txt"}

    store.task_id = None
    if new_process:
        graph = TaskGraph()
        scheduler = Scheduler.resume("run", store, make_executor(graph), graph=graph)
    summary = asyncio.run(scheduler.run())
    assert summary.completed == ("A", "B")
    assert _files(repo, "dagvora/run/B") == {"base.txt", "a.txt", "b.txt"}


# expansion while running


def test_proposed_prerequisite_runs_in_its_own_worktree(repo: Path) -> None:
    graph = _graph("A", "B", edges=[("A", "B")])
    propose = AgentStepResponse(
        tool_calls=(
            ToolCall("1", "write_file", {"path": "a.txt", "content": "a\n"}),
            ToolCall(
                "2",
                "propose_task",
                {"id": "M", "title": "Migrate", "prerequisites": ["A"]},
            ),
            ToolCall(
                "3", "propose_dependency", {"prerequisite_id": "M", "dependent_id": "B"}
            ),
        ),
        stop_reason="tool_use",
    )
    manager = WorktreeManager(repo, run_id="run")
    where: list[str] = []

    def migrate(messages: list[dict[str, Any]]) -> AgentStepResponse:
        where.extend(path.name for path in manager.worktree_root.iterdir())
        return _write("m.txt") if len(messages) == 1 else AgentStepResponse()

    executor = CodingAgentExecutor(
        manager,
        ScriptedAgentBackend(
            {
                # the retry proposes the same task again, which is rejected
                "A": _attempts(
                    [propose, AgentBackendError("overloaded")], [propose]
                ),
                "M": migrate,
                "B": [_write("b.txt")],
            }
        ),
        graph,
    )
    summary = asyncio.run(
        Scheduler(graph, executor, config=SchedulerConfig(max_retries=1)).run()
    )
    assert summary.completed == ("A", "B", "M")
    assert [outcome.applied for outcome in summary.proposals] == [
        *(True, True),
        # the duplicate task, then an edge that already exists
        *(False, True),
    ]
    assert set(where) == {"M"}
    assert executor.records["M"].files_changed == ("m.txt",)
    assert _files(repo, "dagvora/run/B") == {"base.txt", "a.txt", "m.txt", "b.txt"}


def test_worker_expands_its_task_with_the_planner(repo: Path) -> None:
    draft = {
        "tasks": [
            {"id": "docs", "title": "D", "prerequisites": ["code"]},
            {"id": "code", "title": "C", "prerequisites": ["root"]},
        ]
    }
    planner = DAGPlanner(CallablePlannerBackend(lambda system, user: json.dumps(draft)))

    async def expand(messages: list[dict[str, Any]]) -> AgentStepResponse:
        if len(messages) > 1:
            return AgentStepResponse()
        result = await planner.expand_task("split the work", current_proposals())
        assert result.tasks_added == ("code", "docs")
        return _write("root.txt")

    graph = _graph("root")
    executor = CodingAgentExecutor(
        WorktreeManager(repo, run_id="run"),
        ScriptedAgentBackend(
            {
                "root": expand,
                "code": [_write("code.txt")],
                "docs": [_write("docs.txt")],
            }
        ),
        graph,
    )
    summary = asyncio.run(Scheduler(graph, executor).run())
    assert summary.completed == ("code", "docs", "root")
    assert _files(repo, "dagvora/run/docs") == {
        *("base.txt", "root.txt", "code.txt", "docs.txt")
    }


# replacing and discovering worktrees


@pytest.mark.parametrize(
    "damage", ["none", "directory gone", "git file gone", "unregistered", "locked"]
)
def test_replace_existing_recovers_from_any_leftover(repo: Path, damage: str) -> None:
    async def scenario() -> None:
        old = await WorktreeManager(repo, run_id="run").create_worktree("A")
        (old.path / "dirty.txt").write_text("dirty\n")
        if damage == "directory gone":
            old.path.rename(repo.parent / "moved")
        if damage in ("git file gone", "locked"):
            (old.path / ".git").unlink()
        if damage == "locked":
            # what a crash in the middle of git worktree add leaves
            (repo / ".git/worktrees/A/locked").write_text("initializing")
        if damage == "unregistered":
            (old.path / ".git").unlink()
            _git(repo, "worktree", "prune")
            _git(repo, "branch", "-D", old.branch)

        manager = WorktreeManager(repo, run_id="run")
        with pytest.raises(WorktreeError, match="already exists"):
            await manager.create_worktree("A")
        new = await manager.create_worktree("A", replace_existing=True)
        assert new == old
        assert {path.name for path in new.path.iterdir()} == {".git", "base.txt"}
        assert _git(new.path, "branch", "--show-current") == new.branch
        assert _worktree_count(repo) == 2

    asyncio.run(scenario())


def test_replace_existing_finds_a_worktree_under_another_root(
    repo: Path, tmp_path: Path
) -> None:
    async def scenario() -> None:
        old = await WorktreeManager(repo, run_id="run").create_worktree("A")
        manager = WorktreeManager(repo, run_id="run", worktree_root=tmp_path / "trees")
        new = await manager.create_worktree("A", replace_existing=True)
        assert not old.path.exists() and new.path.exists()

    asyncio.run(scenario())


def test_replace_existing_spares_what_the_run_does_not_own(
    repo: Path, tmp_path: Path
) -> None:
    async def scenario() -> None:
        root = tmp_path / "shared"
        other = await WorktreeManager(
            repo, run_id="other", worktree_root=root
        ).create_worktree("A")
        (root / "B").mkdir()
        (root / "B" / "notes.txt").write_text("mine\n")

        manager = WorktreeManager(repo, run_id="run", worktree_root=root)
        for task_id in ("A", "B"):
            with pytest.raises(WorktreeError, match="cannot replace"):
                await manager.create_worktree(task_id, replace_existing=True)
        assert _git(other.path, "branch", "--show-current") == "dagvora/other/A"
        assert (root / "B" / "notes.txt").read_text() == "mine\n"

    asyncio.run(scenario())


def test_new_manager_gives_tasks_the_names_they_had(repo: Path) -> None:
    # a and A must differ on a filesystem that ignores case, so one of them gets
    # a suffix; asking in another order must not swap or delete their branches
    async def scenario() -> None:
        first = WorktreeManager(repo, run_id="run")
        old = {
            task_id: await first.create_worktree(task_id) for task_id in ("a", "A")
        }
        lone = await first.create_worktree("b")

        found = await WorktreeManager(repo, run_id="run").discover_branches(["A", "a"])
        assert found == {task_id: tree.branch for task_id, tree in old.items()}

        manager = WorktreeManager(repo, run_id="run")
        # never run, so it must not be taken for b
        assert await manager.discover_branches(["B"]) == {}
        for task_id in ("A", "a"):
            replaced = await manager.create_worktree(task_id, replace_existing=True)
            assert replaced == old[task_id]
        other = await manager.create_worktree("B", replace_existing=True)
        assert other.branch.casefold() != lone.branch.casefold()
        assert lone.path.exists()

    asyncio.run(scenario())


def test_discover_branches_sees_only_its_own_run(repo: Path) -> None:
    async def scenario() -> None:
        await WorktreeManager(repo, run_id="run").create_worktree("a/b")
        await WorktreeManager(repo, run_id="run-2").create_worktree("other")
        manager = WorktreeManager(repo, run_id="run")
        found = await manager.discover_branches(["a/b", "other", "missing"])
        assert list(found) == ["a/b"]
        assert _branches(repo).count(found["a/b"]) == 1

    asyncio.run(scenario())


# package


def test_public_api_is_exported() -> None:
    expected = {
        *("DAGPlanner", "PlanDraft", "PlanResult", "PlannerBackend", "PlannerError"),
        *("WorktreeManager", "WorktreeError", "MergeConflictError", "TaskWorktree"),
        *("CodingAgentExecutor", "WorkspaceTools", "ScriptedAgentBackend"),
        *("AnthropicAgentBackend", "AnthropicPlannerBackend", "VerificationError"),
        *("SQLiteEventStore", "InMemoryEventStore", "EventStore", "PersistenceError"),
        *("SchedulerConfig", "Scheduler", "RunSummary", "RunEvent", "replay_events"),
    }
    assert expected <= set(dagvora.__all__)
    assert len(dagvora.__all__) == len(set(dagvora.__all__))
    # constants, then classes, then functions, each in alphabetical order
    assert dagvora.__all__ == sorted(
        dagvora.__all__,
        key=lambda name: (0 if name.isupper() else 1 if name[0].isupper() else 2, name),
    )
    for name in dagvora.__all__:
        assert getattr(dagvora, name) is not None
