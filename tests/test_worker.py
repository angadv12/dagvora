import asyncio
import email.message
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from dagvora.exceptions import ProposalContextError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.proposals import ProposalHandle, ProposalQueue, bind_proposals
from dagvora.scheduler import Executor, RunSummary, Scheduler
from dagvora.worker import (
    AgentBackendError,
    AgentStepResponse,
    AgentUsage,
    AnthropicAgentBackend,
    CodingAgentExecutor,
    ModelPricing,
    PathEscapeError,
    Script,
    ScriptedAgentBackend,
    ToolCall,
    WorkerError,
    WorkspaceTools,
)
from dagvora.worktree import (
    MergeConflictError,
    VerificationError,
    WorktreeError,
    WorktreeManager,
)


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
    (path / "shared.txt").write_text("one\ntwo\nthree\n")
    _git(path, "add", "--all")
    _git(
        path,
        *("-c", "user.name=Test", "-c", "user.email=test@local"),
        *("commit", "--quiet", "-m", "base"),
    )
    return path


@pytest.fixture
def tools(tmp_path: Path) -> WorkspaceTools:
    root = tmp_path / "workspace"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret\n")
    return WorkspaceTools(root)


def _graph(*task_ids: str, edges: tuple[tuple[str, str], ...] = ()) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(TaskSpec(id=task_id, title=f"Do {task_id}"))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _calls(
    *calls: tuple[str, dict[str, Any]], usage: AgentUsage | None = None
) -> AgentStepResponse:
    return AgentStepResponse(
        tool_calls=tuple(
            ToolCall(f"call-{index}", name, arguments)
            for index, (name, arguments) in enumerate(calls)
        ),
        stop_reason="tool_use",
        usage=usage or AgentUsage(),
    )


def _write(path: str, content: str) -> AgentStepResponse:
    return _calls(("write_file", {"path": path, "content": content}))


def _run(
    repo: Path, graph: TaskGraph, scripts: Mapping[str, Script], **options: Any
) -> tuple[RunSummary, CodingAgentExecutor, WorktreeManager]:
    async def scenario() -> tuple[RunSummary, CodingAgentExecutor, WorktreeManager]:
        manager = WorktreeManager(repo, run_id="run")
        executor = CodingAgentExecutor(
            manager, ScriptedAgentBackend(scripts), graph, **options
        )
        return await Scheduler(graph, executor).run(), executor, manager

    return asyncio.run(scenario())


# workspace tools


@pytest.mark.parametrize("path", ["../secret.txt", "a/../../secret.txt", "/etc/passwd"])
def test_paths_outside_the_workspace_are_rejected(
    tools: WorkspaceTools, tmp_path: Path, path: str
) -> None:
    with pytest.raises(PathEscapeError):
        tools.read_file(path)
    with pytest.raises(PathEscapeError):
        tools.write_file(path, "overwritten")
    with pytest.raises(PathEscapeError):
        tools.edit_file(path, "secret", "changed")
    assert (tmp_path / "secret.txt").read_text() == "secret\n"


def test_symlinks_out_of_the_workspace_are_rejected(
    tools: WorkspaceTools, tmp_path: Path
) -> None:
    (tools.root / "file").symlink_to(tmp_path / "secret.txt")
    (tools.root / "directory").symlink_to(tmp_path)
    (tools.root / "loop").symlink_to(tools.root / "loop")
    for path in ("file", "directory/secret.txt"):
        with pytest.raises(PathEscapeError):
            tools.read_file(path)
    with pytest.raises(PathEscapeError):
        tools.write_file("directory/new.txt", "x")
    with pytest.raises((PathEscapeError, OSError)):
        tools.read_file("loop")
    assert not (tmp_path / "new.txt").exists()
    assert tools.search_files("secret") == []


def test_git_metadata_is_rejected(tools: WorkspaceTools) -> None:
    (tools.root / ".git").write_text("gitdir: elsewhere\n")
    (tools.root / "alias").symlink_to(tools.root / ".git")
    for path in (".git", ".GIT/config", "alias"):
        with pytest.raises(PathEscapeError, match="git metadata"):
            tools.write_file(path, "gitdir: /tmp\n")
    assert tools.search_files("gitdir") == []


def test_read_file_line_ranges(tools: WorkspaceTools) -> None:
    tools.write_file("a.txt", "one\ntwo\nthree")
    assert tools.read_file("a.txt") == "one\ntwo\nthree"
    assert tools.read_file("a.txt", start_line=2) == "two\nthree"
    assert tools.read_file("a.txt", start_line=2, end_line=2) == "two\n"
    assert tools.read_file("a.txt", start_line=9) == ""
    # an absolute path is fine while it stays inside
    assert tools.read_file(str(tools.root / "a.txt"), end_line=1) == "one\n"
    with pytest.raises(ValueError, match="start_line"):
        tools.read_file("a.txt", start_line=0)
    with pytest.raises(ValueError, match="end_line"):
        tools.read_file("a.txt", start_line=3, end_line=2)


def test_write_file_creates_parents(tools: WorkspaceTools) -> None:
    assert tools.write_file("a/b/c.txt", "hi") == "wrote 2 characters to a/b/c.txt"
    assert (tools.root / "a/b/c.txt").read_text() == "hi"


def test_edit_file_needs_exactly_one_match(tools: WorkspaceTools) -> None:
    tools.write_file("a.py", "x = 1\r\ny = 1\r\naaa\r\n")
    tools.edit_file("a.py", "x = 1", "x = 2")
    expected = b"x = 2\r\ny = 1\r\naaa\r\n"
    assert (tools.root / "a.py").read_bytes() == expected
    with pytest.raises(ValueError, match="not found"):
        tools.edit_file("a.py", "z = 1", "z = 2")
    with pytest.raises(ValueError, match="not unique"):
        tools.edit_file("a.py", " = ", " == ")
    with pytest.raises(ValueError, match="not unique"):
        tools.edit_file("a.py", "aa", "b")
    with pytest.raises(ValueError, match="empty"):
        tools.edit_file("a.py", "", "b")
    assert (tools.root / "a.py").read_bytes() == expected


def test_search_files(tools: WorkspaceTools) -> None:
    tools.write_file("a.py", "def run():\n    pass\n")
    tools.write_file("sub/b.py", "x = 1\nrun()\n")
    tools.write_file("sub/c.txt", "run()\n")
    (tools.root / "binary").write_bytes(b"\xff\xferun()")
    assert tools.search_files(r"^def \w+") == [
        {"path": "a.py", "line": 1, "text": "def run():"}
    ]
    # valid as a regex, but the literal text is what matches
    hits = tools.search_files("run()", glob="**/*.py")
    assert [(hit["path"], hit["line"]) for hit in hits] == [
        ("a.py", 1),
        ("sub/b.py", 2),
    ]
    # not a valid regex
    assert len(tools.search_files("run(")) == 3
    with pytest.raises(PathEscapeError):
        tools.search_files("secret", glob="../*")


def test_run_command_and_timeout(tools: WorkspaceTools) -> None:
    async def scenario() -> None:
        done = await tools.run_command(
            [sys.executable, "-c", "import os; print(os.getcwd())"]
        )
        assert (done.exit_code, done.stdout.strip()) == (0, str(tools.root))
        stuck = await tools.run_command(
            [sys.executable, "-c", "import signal; signal.pause()"], timeout_s=0.2
        )
        assert stuck.timed_out
        with pytest.raises(ValueError, match="timeout_s"):
            await tools.run_command(["true"], timeout_s=1e9)

    asyncio.run(scenario())


def test_proposal_tools_queue_through_the_bound_handle(tools: WorkspaceTools) -> None:
    async def scenario() -> None:
        with pytest.raises(ProposalContextError):
            tools.propose_task("B", "Do B")
        queue = ProposalQueue()
        bind_proposals(ProposalHandle("A", queue))
        assert tools.propose_task("B", "Do B", prerequisites=["A"]) == {
            "status": "queued",
            "proposed_by": "A",
            "id": "B",
            "title": "Do B",
            "prerequisites": ["A"],
        }
        assert tools.propose_dependency("B", "C")["dependent_id"] == "C"
        assert len(queue) == 2

    asyncio.run(scenario())


def test_dispatch_tool_validates_and_renders(tools: WorkspaceTools) -> None:
    async def scenario() -> None:
        await tools.dispatch_tool("write_file", {"path": "a.txt", "content": "hello"})
        assert await tools.dispatch_tool("read_file", {"path": "a.txt"}) == "hello"
        found = await tools.dispatch_tool("search_files", {"pattern": "ell"})
        assert json.loads(found) == [{"path": "a.txt", "line": 1, "text": "hello"}]
        ran = await tools.dispatch_tool("run_command", {"command": ["cat", "a.txt"]})
        assert json.loads(ran) == {
            "exit_code": 0,
            "timed_out": False,
            "stdout": "hello",
            "stderr": "",
        }
        for name, arguments in (
            ("delete_everything", {}),
            ("read_file", {}),
            ("read_file", {"path": 3}),
            ("read_file", {"path": "a.txt", "extra": 1}),
            ("run_command", {"command": "cat a.txt"}),
        ):
            with pytest.raises(ValueError):
                await tools.dispatch_tool(name, arguments)
        tools.write_file("big.txt", "x" * 60_000)
        big = await tools.dispatch_tool("read_file", {"path": "big.txt"})
        assert big.endswith("[truncated to the first 50000 characters]")

    asyncio.run(scenario())


def test_every_schema_matches_a_tool(tools: WorkspaceTools) -> None:
    schemas = tools.tool_schemas()
    assert [schema["name"] for schema in schemas] == [
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "run_command",
        "propose_task",
        "propose_dependency",
    ]
    for schema in schemas:
        method = getattr(tools, schema["name"])
        names = set(method.__annotations__) - {"return"}
        assert set(schema["input_schema"]["properties"]) == names
    # a caller cannot change the schemas other workers get
    schemas[0]["name"] = "changed"
    assert tools.tool_schemas()[0]["name"] == "read_file"


# executor


def test_single_task_is_committed_and_recorded(repo: Path) -> None:
    seen: list[list[dict[str, Any]]] = []

    def finish(messages: list[dict[str, Any]]) -> AgentStepResponse:
        seen.append(messages)
        return AgentStepResponse(text="done", usage=AgentUsage(5, 1, 0.5))

    first = _calls(
        ("write_file", {"path": "a.py", "content": "a = 1\n"}),
        ("read_file", {"path": "../secret"}),
        usage=AgentUsage(10, 2, 0.25),
    )
    summary, executor, manager = _run(repo, _graph("A"), {"A": [first, finish]})

    assert summary.completed == ("A",)
    record = executor.records["A"]
    assert record.succeeded and record.error is None
    assert record.branch == "dagvora/run/A" == executor.branches["A"]
    assert record.commit_sha == _git(repo, "rev-parse", "dagvora/run/A")
    assert record.files_changed == ("a.py",)
    assert (record.turns, record.tool_calls, record.proposed_count) == (2, 2, 0)
    assert record.usage == AgentUsage(15, 3, 0.75)
    assert record.verification is None
    assert _git(repo, "log", "-1", "--format=%s", "dagvora/run/A") == "Do A"
    assert not (manager.worktree_root / "A").exists()

    # both results come back in one message, and a bad call does not fail the task
    prompt, assistant, results = seen[0]
    assert "Do A" in prompt["content"]
    assert [block["type"] for block in assistant["content"]] == ["tool_use"] * 2
    assert [block["tool_use_id"] for block in results["content"]] == [
        "call-0",
        "call-1",
    ]
    assert "is_error" not in results["content"][0]
    assert results["content"][1]["is_error"] is True
    assert "PathEscapeError" in results["content"][1]["content"]


def test_dependent_sees_the_work_of_both_parents(repo: Path) -> None:
    graph = _graph("A", "B", "C", edges=(("A", "C"), ("B", "C")))
    # C fails unless it starts from both parents' files
    check = "import a, b; open('c.py', 'w').write(f'c = {a.a + b.b}\\n')"
    summary, executor, _ = _run(
        repo,
        graph,
        {
            "A": [_write("a.py", "a = 1\n")],
            "B": [_write("b.py", "b = 2\n")],
            "C": [_calls(("run_command", {"command": [sys.executable, "-c", check]}))],
        },
    )
    assert summary.completed == ("A", "B", "C")
    # no bytecode from the check
    assert executor.records["C"].files_changed == ("c.py",)
    assert _git(repo, "show", f"{executor.branches['C']}:c.py") == "c = 3"


def test_conflicting_parents_fail_the_dependent(repo: Path) -> None:
    graph = _graph("A", "B", "C", "D", edges=(("A", "C"), ("B", "C"), ("C", "D")))
    summary, executor, manager = _run(
        repo,
        graph,
        {
            "A": [_write("shared.txt", "from a\n")],
            "B": [_write("shared.txt", "from b\n")],
            "C": [],
            "D": [],
        },
    )
    assert (summary.completed, summary.failed) == (("A", "B"), ("C",))
    assert summary.blocked == ("D",)
    record = executor.records["C"]
    assert not record.succeeded and record.branch is None and record.turns == 0
    assert record.error is not None
    assert record.error.startswith(MergeConflictError.__name__)
    assert "shared.txt" in record.error
    assert not manager.worktree_root.joinpath("C").exists()


def test_failed_verification_fails_only_that_branch(repo: Path) -> None:
    graph = _graph("bad", "good", "after-bad", edges=(("bad", "after-bad"),))
    summary, executor, _ = _run(
        repo,
        graph,
        {
            "bad": [_write("value.py", "value = 1\n")],
            "good": [_write("value.py", "value = 2\n")],
            "after-bad": [],
        },
        verify_command=[sys.executable, "-c", "import value; assert value.value == 2"],
    )
    assert summary.completed == ("good",)
    assert summary.failed == ("bad",)
    assert summary.blocked == ("after-bad",)
    good, bad = executor.records["good"], executor.records["bad"]
    assert good.verification is not None and good.verification.exit_code == 0
    assert bad.verification is not None and bad.verification.exit_code == 1
    assert bad.commit_sha is None
    assert bad.error is not None and "AssertionError" in bad.error
    assert "bad" not in executor.branches


def test_verification_error_carries_the_result(repo: Path) -> None:
    async def scenario() -> None:
        command = (sys.executable, "-c", "print('out'); exit(4)")
        executor: Executor = CodingAgentExecutor(
            WorktreeManager(repo),
            ScriptedAgentBackend({"A": []}),
            _graph("A"),
            verify_command=command,
        )
        with pytest.raises(VerificationError) as caught:
            await executor.execute(TaskSpec(id="A", title="Do A"))
        assert caught.value.command == command
        assert caught.value.exit_code == 4
        assert caught.value.stdout == "out\n"
        assert caught.value.stderr == ""

    asyncio.run(scenario())


def test_turn_limit(repo: Path) -> None:
    summary, executor, _ = _run(
        repo,
        _graph("A"),
        # one callable answers every turn, so this never finishes on its own
        {"A": lambda messages: _write("a.py", "a = 1\n")},
        max_turns=3,
    )
    assert summary.failed == ("A",)
    record = executor.records["A"]
    assert record.turns == 3
    assert record.error == "WorkerError: task A did not finish in 3 turns"


def test_cost_limit_stops_before_the_tools_run(repo: Path) -> None:
    step = _calls(
        ("write_file", {"path": "a.py", "content": ""}),
        usage=AgentUsage(cost_usd=0.4),
    )
    summary, executor, _ = _run(
        repo, _graph("A"), {"A": [step, step, step]}, max_cost_usd=0.5
    )
    assert summary.failed == ("A",)
    record = executor.records["A"]
    assert (record.turns, record.tool_calls) == (2, 1)
    assert record.usage.cost_usd == pytest.approx(0.8)
    assert record.error is not None and "cost limit" in record.error
    assert issubclass(WorkerError, WorktreeError)
    assert issubclass(WorkerError, RuntimeError)


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_cut_short_responses_fail_without_running_tools(
    repo: Path, stop_reason: str
) -> None:
    call = ToolCall("1", "write_file", {"path": "a.py", "content": "half"})
    summary, executor, _ = _run(
        repo,
        _graph("A"),
        {"A": [AgentStepResponse(tool_calls=(call,), stop_reason=stop_reason)]},
    )
    assert summary.failed == ("A",)
    assert executor.records["A"].tool_calls == 0


def test_missing_script_fails_the_task(repo: Path) -> None:
    summary, executor, _ = _run(repo, _graph("A", "B"), {"B": []})
    assert (summary.completed, summary.failed) == (("B",), ("A",))
    assert executor.records["A"].error == (
        "AgentBackendError: no script for task: A"
    )


def test_keep_worktrees(repo: Path) -> None:
    _, _, manager = _run(
        repo, _graph("A"), {"A": [_write("a.py", "a = 1\n")]}, keep_worktrees=True
    )
    assert (manager.worktree_root / "A" / "a.py").exists()
    asyncio.run(manager.cleanup_run(delete_branches=True))
    assert not manager.worktree_root.exists()


def test_parallel_workers_edit_the_same_file(repo: Path) -> None:
    names = [f"task-{index}" for index in range(8)]

    async def scenario() -> None:
        # nobody continues until every worker is mid conversation
        barrier = asyncio.Barrier(len(names))

        def script(name: str) -> Script:
            async def edit(messages: list[dict[str, Any]]) -> AgentStepResponse:
                await barrier.wait()
                arguments = {"path": "shared.txt", "old_text": "two", "new_text": name}
                return _calls(("edit_file", arguments))

            return [edit]

        graph = _graph(*names)
        backend = ScriptedAgentBackend({name: script(name) for name in names})
        executor = CodingAgentExecutor(WorktreeManager(repo), backend, graph)
        summary = await Scheduler(graph, executor).run()
        assert summary.completed == tuple(names)
        for name, branch in executor.branches.items():
            assert _git(repo, "show", f"{branch}:shared.txt") == f"one\n{name}\nthree"
        assert _git(repo, "status", "--porcelain") == ""

    asyncio.run(scenario())


def test_end_to_end_run_with_a_task_proposed_midway(repo: Path) -> None:
    # A discovers that B needs a migration nobody planned
    graph = _graph("A", "B", edges=(("A", "B"),))
    discover = _calls(
        ("write_file", {"path": "schema.py", "content": "VERSION = 0\n"}),
        ("edit_file", {"path": "schema.py", "old_text": "0", "new_text": "1"}),
        ("propose_task", {"id": "M", "title": "Migrate", "prerequisites": ["A"]}),
        ("propose_dependency", {"prerequisite_id": "M", "dependent_id": "B"}),
    )
    check = (
        "import pathlib, schema; assert schema.VERSION == 1; "
        "[compile(p.read_text(), p, 'exec') for p in pathlib.Path().glob('*.py')]"
    )
    build = "import migrate; open('api.py', 'w').write(f'API = {migrate.TO}\\n')"
    summary, executor, manager = _run(
        repo,
        graph,
        {
            "A": [discover],
            "M": [_write("migrate.py", "from schema import VERSION as TO\n")],
            "B": [_calls(("run_command", {"command": [sys.executable, "-c", build]}))],
        },
        verify_command=["python3", "-c", check],
    )
    assert summary.completed == ("A", "B", "M")
    assert [outcome.applied for outcome in summary.proposals] == [True, True]
    records = executor.records
    assert records["A"].proposed_count == 2
    assert {record.branch for record in records.values()} == {
        "dagvora/run/A",
        "dagvora/run/B",
        "dagvora/run/M",
    }
    assert all(
        record.verification is not None and record.verification.exit_code == 0
        for record in records.values()
    )
    # B ran after M and built on its branch
    assert _git(repo, "show", "dagvora/run/B:api.py") == "API = 1"
    tree = _git(repo, "ls-tree", "--name-only", "dagvora/run/B").splitlines()
    assert tree == ["api.py", "migrate.py", "schema.py", "shared.txt"]
    # the main checkout is untouched and no worktree is left
    assert _git(repo, "status", "--porcelain") == ""
    assert not (repo / "schema.py").exists()
    assert list(manager.worktree_root.iterdir()) == []


# anthropic backend


class _Api:
    # a transport that replays canned bodies and records each request
    def __init__(self, *replies: dict[str, Any] | Exception) -> None:
        self._replies = list(replies)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        # a copy, since the caller keeps appending to its messages
        self.requests.append((url, dict(headers), json.loads(json.dumps(payload))))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _body(
    *content: dict[str, Any], stop_reason: str = "end_turn", **usage: int
) -> dict[str, Any]:
    return {
        "content": list(content),
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 0, "output_tokens": 0, **usage},
    }


def _step(backend: AnthropicAgentBackend) -> AgentStepResponse:
    messages = [{"role": "user", "content": "hi"}]
    return asyncio.run(backend.step("system", messages, [{"name": "read_file"}]))


def test_anthropic_backend_request_and_response() -> None:
    thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
    tool_use = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "read_file",
        "input": {"path": "a.py"},
    }
    text = {"type": "text", "text": "Reading."}
    api = _Api(
        _body(
            thinking,
            text,
            tool_use,
            stop_reason="tool_use",
            input_tokens=1_000,
            cache_creation_input_tokens=2_000,
            cache_read_input_tokens=10_000,
            output_tokens=500,
        )
    )
    response = _step(AnthropicAgentBackend(api_key="key", transport=api))

    url, headers, payload = api.requests[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "key"
    assert headers["anthropic-version"] == "2026-10-21"
    assert payload["model"] == "claude-sonnet-5-6"
    assert payload["system"] == "system"
    assert payload["messages"] == [{"role": "user", "content": "hi"}]
    assert payload["tools"] == [{"name": "read_file"}]
    assert payload["tool_choice"] == {"type": "auto"}

    assert response.text == "Reading."
    assert response.tool_calls == (ToolCall("toolu_1", "read_file", {"path": "a.py"}),)
    assert response.stop_reason == "tool_use"
    assert response.content == (thinking, text, tool_use)
    assert (response.usage.input_tokens, response.usage.output_tokens) == (13_000, 500)
    # $2 in, $2.50 cache write, $0.10 cache read, $10 out per million
    assert response.usage.cost_usd == pytest.approx(0.013)


def test_anthropic_backend_drives_a_task(repo: Path) -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "write_file",
            "input": {"path": "a.py", "content": "a = 1\n"},
        },
    ]
    api = _Api(
        _body(*content, stop_reason="tool_use"), _body({"type": "text", "text": "ok"})
    )

    async def scenario() -> None:
        graph = _graph("A")
        backend = AnthropicAgentBackend(api_key="key", transport=api)
        executor = CodingAgentExecutor(WorktreeManager(repo), backend, graph)
        summary = await Scheduler(graph, executor).run()
        assert summary.completed == ("A",)
        assert executor.records["A"].files_changed == ("a.py",)

    asyncio.run(scenario())
    first, second = (payload["messages"] for _, _, payload in api.requests)
    # history only grows, and thinking blocks are replayed unchanged
    assert second[: len(first)] == first
    assert second[1] == {"role": "assistant", "content": content}
    assert second[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "wrote 6 characters to a.py",
        }
    ]


def test_anthropic_backend_retries_only_transient_errors() -> None:
    overloaded = AgentBackendError("overloaded", retryable=True)
    options: dict[str, Any] = {"api_key": "key", "retry_delay_s": 0}
    api = _Api(overloaded, overloaded, _body())
    assert _step(AnthropicAgentBackend(transport=api, **options)).text == ""

    api = _Api(overloaded, overloaded, overloaded)
    with pytest.raises(AgentBackendError, match="overloaded"):
        _step(AnthropicAgentBackend(transport=api, **options))
    assert len(api.requests) == 3

    api = _Api(AgentBackendError("bad request"))
    with pytest.raises(AgentBackendError, match="bad request"):
        _step(AnthropicAgentBackend(transport=api, **options))
    assert len(api.requests) == 1


def test_anthropic_backend_configuration_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AgentBackendError, match="no api key"):
        _step(AnthropicAgentBackend(transport=_Api()))
    # an unpriced model would never reach a cost limit
    with pytest.raises(AgentBackendError, match="no known price"):
        AnthropicAgentBackend(model="unknown")
    AnthropicAgentBackend(model="unknown", pricing=ModelPricing(1.0, 1.0, 1.0))
    with pytest.raises(AgentBackendError, match="malformed"):
        _step(AnthropicAgentBackend(api_key="key", transport=_Api({"content": []})))


def test_default_transport_maps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[urllib.request.Request] = []
    replies: list[Any] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> Any:
        sent.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def http_error(code: int, retry_after: str | None = None) -> Exception:
        headers = email.message.Message()
        if retry_after is not None:
            headers["retry-after"] = retry_after
        body = io.BytesIO(b'{"error": "details"}')
        return urllib.error.HTTPError("url", code, "status", headers, body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    ok = io.BytesIO(json.dumps(_body({"type": "text", "text": "ok"})).encode())
    replies[:] = [http_error(429, "0"), urllib.error.URLError("reset"), ok]
    backend = AnthropicAgentBackend(api_key="key", retry_delay_s=0)
    assert _step(backend).text == "ok"
    assert [request.get_method() for request in sent] == ["POST"] * 3
    assert json.loads(sent[0].data)["model"] == "claude-sonnet-5-6"

    replies[:] = [http_error(400)]
    with pytest.raises(AgentBackendError, match="400.*details") as caught:
        _step(backend)
    assert not caught.value.retryable
