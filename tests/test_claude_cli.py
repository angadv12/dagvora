import asyncio
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from dagvora.claude_cli import (
    PROPOSALS_FILE,
    ClaudeCLIError,
    ClaudeCLIExecutor,
    ClaudeCLIPlannerBackend,
    scan_repo_context,
)
from dagvora.exceptions import DagvoraError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.observability import RunTelemetry
from dagvora.persistence import SQLiteEventStore
from dagvora.planner import DAGPlanner, PlanDraft, TokenUsage
from dagvora.scheduler import RunSummary, Scheduler, SchedulerConfig
from dagvora.worker import AgentUsage
from dagvora.worktree import CommandResult, WorktreeManager

_AUTHOR = ("-c", "user.name=Test", "-c", "user.email=test@local")
_PLAN = {"tasks": [{"id": "a", "title": "Do a"}]}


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
    _commit(path, "base.txt")
    return path


def _commit(repo: Path, *names: str) -> None:
    for name in names:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("base\n")
    _git(repo, "add", "--all", "--force")
    _git(repo, *_AUTHOR, "commit", "--quiet", "-m", "base")


def _files(repo: Path, ref: str) -> set[str]:
    return set(_git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


def _branches(repo: Path) -> list[str]:
    return _git(
        repo, "for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads/dagvora/"
    ).splitlines()


def _worktree_count(repo: Path) -> int:
    # includes the main checkout
    return _git(repo, "worktree", "list", "--porcelain").count("worktree ")


def _graph(*task_ids: str, edges: Sequence[tuple[str, str]] = ()) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(TaskSpec(id=task_id, title=f"Do {task_id}"))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _reply(exit_code: int = 0, **fields: Any) -> CommandResult:
    # the fields of a real claude 2.1.358 envelope that dagvora reads
    body = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": "end_turn",
        "terminal_reason": "completed",
        "api_error_status": None,
        "num_turns": 2,
        "result": "done",
        "total_cost_usd": 0.25,
        "usage": {
            "input_tokens": 2,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 30,
            "output_tokens": 7,
        },
        **fields,
    }
    return CommandResult(("claude",), exit_code, json.dumps(body), "")


_API_ERROR = {
    "is_error": True,
    "terminal_reason": "api_error",
    "api_error_status": 401,
    "result": "Please run /login",
}


@dataclass(frozen=True)
class _Call:
    argv: tuple[str, ...]
    cwd: Path | None
    stdin_text: str
    timeout_s: float

    def option(self, name: str) -> str:
        return self.argv[self.argv.index(name) + 1]


class _PlannerRunner:
    # returns one reply per call
    def __init__(self, *replies: CommandResult) -> None:
        self._replies = list(replies)
        self.calls: list[_Call] = []

    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        self.calls.append(_Call(tuple(argv), cwd, stdin_text, timeout_s))
        return self._replies.pop(0)


Work = Callable[[Path], CommandResult | None]


class _WorkerRunner:
    # plays claude in a worktree: one function per attempt of each task; a task
    # without any writes a file named after itself
    def __init__(self, **work: Work | list[Work]) -> None:
        self._work = {
            task_id: list(steps) if isinstance(steps, list) else [steps]
            for task_id, steps in work.items()
        }
        self.calls: dict[str, _Call] = {}
        self.seen: dict[str, set[str]] = {}

    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        assert cwd is not None
        task_id = cwd.name
        self.calls[task_id] = _Call(tuple(argv), cwd, stdin_text, timeout_s)
        self.seen[task_id] = {path.name for path in cwd.iterdir()} - {".git"}
        steps = self._work.get(task_id)
        if steps is None:
            (cwd / f"{task_id}.txt").write_text("done\n")
            return _reply()
        return steps.pop(0)(cwd) or _reply()


def _proposes(content: Any, name: str = "work.txt") -> Work:
    def work(cwd: Path) -> None:
        text = content if isinstance(content, str) else json.dumps(content)
        (cwd / PROPOSALS_FILE).write_text(text)
        (cwd / name).write_text("done\n")

    return work


def _run(
    repo: Path,
    graph: TaskGraph,
    runner: _WorkerRunner,
    *,
    config: SchedulerConfig | None = None,
    **options: Any,
) -> tuple[RunSummary, ClaudeCLIExecutor]:
    executor = ClaudeCLIExecutor(
        WorktreeManager(repo, run_id="run"), graph, runner=runner, **options
    )
    summary = asyncio.run(Scheduler(graph, executor, config=config).run())
    return summary, executor


# scan_repo_context


def test_scan_lists_tracked_files_only(repo: Path) -> None:
    _commit(repo, "src/app.py", "src/lib/util.py", "docs/guide.md")
    (repo / "scratch.txt").write_text("untracked\n")
    context = scan_repo_context(str(repo), constraints=["Keep it small"])
    assert context.files == (
        "base.txt",
        "docs/guide.md",
        "src/app.py",
        "src/lib/util.py",
    )
    assert context.constraints == ("Keep it small",)
    assert "4 files, 1 at the top level" in context.summary
    assert "docs/ (1), src/ (2)" in context.summary


_SKIPPED = (
    ".dagvora/x.txt",
    ".venv/lib/x.py",
    "node_modules/pkg/index.js",
    "src/__pycache__/x.pyc",
    ".pytest_cache/x",
)


def test_scan_skips_generated_directories_that_are_tracked(repo: Path) -> None:
    _commit(repo, *_SKIPPED)
    assert scan_repo_context(repo).files == ("base.txt",)


def test_scan_walks_a_directory_that_is_not_a_repository(tmp_path: Path) -> None:
    root = tmp_path / "plain"
    for name in (*_SKIPPED, ".git/config", "src/a.py", "README.md"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x\n")
    assert scan_repo_context(root).files == ("README.md", "src/a.py")


def test_scan_works_without_git(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    assert scan_repo_context(repo).files == ("base.txt",)


def test_scan_ignores_an_inherited_git_dir(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    (repo / "untracked.txt").write_text("x\n")
    assert scan_repo_context(repo).files == ("base.txt",)


def test_scan_cuts_the_deepest_files_first(repo: Path) -> None:
    _commit(repo, "a/b/c/deep.py", "a/mid.py", "z.py")
    context = scan_repo_context(repo, max_files=3)
    assert context.files == ("a/mid.py", "base.txt", "z.py")
    assert "shows 3 of 4 files" in context.summary
    assert "shows" not in scan_repo_context(repo, max_files=4).summary


def test_scan_reports_manifests_even_when_the_list_is_cut(repo: Path) -> None:
    _commit(repo, "pyproject.toml", "web/package.json", "go.mod", "Makefile")
    context = scan_repo_context(repo, max_files=0)
    assert context.files == ()
    assert "Manifests: Makefile, go.mod, pyproject.toml, web/package.json" in (
        context.summary
    )


def test_scan_rejects_bad_arguments(repo: Path) -> None:
    with pytest.raises(ValueError, match="max_files"):
        scan_repo_context(repo, max_files=-1)
    with pytest.raises(TypeError, match="constraints"):
        scan_repo_context(repo, constraints="one string")
    with pytest.raises(NotADirectoryError):
        scan_repo_context(repo / "base.txt")


# planner backend


def _generate(*replies: CommandResult, **options: Any) -> Any:
    runner = _PlannerRunner(*replies)
    backend = ClaudeCLIPlannerBackend(runner=runner, **options)
    return asyncio.run(backend.generate("the system", "the goal")), runner


def test_planner_command_line(tmp_path: Path) -> None:
    _, runner = _generate(_reply(structured_output=_PLAN), cwd=tmp_path, timeout_s=9)
    [call] = runner.calls
    assert call.argv == (
        *("claude", "-p", "--output-format", "json", "--no-session-persistence"),
        *("--tools", "", "--strict-mcp-config", "--model", "sonnet"),
        *("--system-prompt", "the system"),
        *("--json-schema", json.dumps(PlanDraft.model_json_schema())),
    )
    # it would turn off the subscription login
    assert "--bare" not in call.argv
    assert (call.cwd, call.stdin_text, call.timeout_s) == (tmp_path, "the goal", 9)


def test_planner_options_reach_the_command_line() -> None:
    _, runner = _generate(_reply(), binary="/opt/claude", model="opus", effort="high")
    [call] = runner.calls
    assert call.argv[0] == "/opt/claude"
    assert (call.option("--model"), call.option("--effort")) == ("opus", "high")
    with pytest.raises(ValueError, match="timeout_s"):
        ClaudeCLIPlannerBackend(timeout_s=0)


def test_planner_prefers_structured_output() -> None:
    response, _ = _generate(_reply(result="prose", structured_output=_PLAN))
    assert response.draft == PlanDraft.model_validate(_PLAN)
    assert json.loads(response.raw_text) == _PLAN
    assert response.error is None


def test_planner_passes_an_invalid_plan_on_for_repair() -> None:
    response, _ = _generate(_reply(structured_output={"tasks": []}))
    assert response.draft is None and response.error is None
    assert json.loads(response.raw_text) == {"tasks": []}


def test_planner_falls_back_to_the_result_text() -> None:
    text = f"Here it is:\n```json\n{json.dumps(_PLAN)}\n```"
    response, _ = _generate(_reply(result=text))
    assert (response.raw_text, response.draft) == (text, None)


def test_planner_reads_a_verbose_envelope() -> None:
    result = json.loads(_reply(structured_output=_PLAN).stdout)
    stdout = json.dumps([{"type": "system"}, {"type": "assistant"}, result])
    response, _ = _generate(CommandResult(("claude",), 0, stdout, ""))
    assert response.draft is not None


def test_planner_counts_cached_input_tokens_and_cost() -> None:
    response, _ = _generate(_reply())
    assert response.usage == TokenUsage(
        input_tokens=132, output_tokens=7, cost_usd=0.25
    )


@pytest.mark.parametrize("usage", [None, [], {"input_tokens": None}])
def test_planner_tolerates_missing_usage(usage: Any) -> None:
    response, _ = _generate(_reply(usage=usage, total_cost_usd=None))
    assert response.usage == TokenUsage()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"subtype": "error_max_turns", "result": None, "errors": ["too long"]},
            r"\(error_max_turns\): too long",
        ),
        ({"is_error": True, "result": "it broke"}, "it broke"),
        ({"stop_reason": "refusal"}, "stopped with refusal"),
        ({"stop_reason": "max_tokens"}, "stopped with max_tokens"),
    ],
)
def test_planner_never_uses_the_plan_of_a_failed_reply(
    fields: dict[str, Any], message: str
) -> None:
    # claude exits with 1 when it reports an error
    response, _ = _generate(_reply(1, structured_output=_PLAN, **fields))
    assert response.draft is None
    assert response.usage.cost_usd == 0.25
    assert re.search(message, response.error)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (CommandResult(("claude",), 2, "", "unknown option"), "2: unknown option"),
        (CommandResult(("claude",), 0, "not json", ""), "malformed.*not json"),
        (CommandResult(("claude",), 0, "{}", ""), "malformed"),
        (CommandResult(("claude",), 0, "[]", ""), "malformed"),
        (CommandResult(("claude",), 0, "", ""), "no output"),
        (CommandResult(("claude",), -9, "", "", timed_out=True), "timed out after 180"),
        (_reply(3, structured_output=_PLAN), "exited with 3"),
        (_reply(1, **_API_ERROR), "run /login"),
    ],
)
def test_planner_raises_when_claude_itself_fails(
    reply: CommandResult, message: str
) -> None:
    with pytest.raises(ClaudeCLIError, match=message) as caught:
        _generate(reply)
    assert isinstance(caught.value, DagvoraError)


def _plan(*replies: CommandResult) -> tuple[Any, TaskGraph, _PlannerRunner]:
    runner = _PlannerRunner(*replies)
    graph = TaskGraph()
    planner = DAGPlanner(ClaudeCLIPlannerBackend(runner=runner))
    result = asyncio.run(planner.plan_into("Ship it", Scheduler(graph, _Never())))
    return result, graph, runner


class _Never:
    async def execute(self, spec: TaskSpec) -> None:
        raise AssertionError("planning must not run tasks")


def test_dag_planner_repairs_a_plan_from_the_cli() -> None:
    cycle = {
        "tasks": [
            {"id": "a", "title": "A", "prerequisites": ["b"]},
            {"id": "b", "title": "B", "prerequisites": ["a"]},
        ]
    }
    fixed = {
        "tasks": [
            {"id": "a", "title": "A"},
            {"id": "b", "title": "B", "prerequisites": ["a"]},
        ]
    }
    result, graph, runner = _plan(
        _reply(structured_output=cycle),
        _reply(1, subtype="error_max_structured_output_retries", result=None),
        _reply(structured_output={"tasks": [{"id": "a"}]}),
        _reply(structured_output=fixed),
    )
    assert result.applied and result.repairs == 3
    assert graph.dependencies == {"a": set(), "b": {"a"}}
    assert result.usage.cost_usd == pytest.approx(1.0)
    prompt = runner.calls[-1].stdin_text
    assert "CycleError" in prompt
    assert "error_max_structured_output_retries" in prompt
    assert "tasks.0.title" in prompt


def test_dag_planner_spends_no_repairs_on_a_failed_login() -> None:
    result, graph, runner = _plan(_reply(1, **_API_ERROR))
    assert not result.applied and not graph.tasks
    assert len(runner.calls) == 1
    assert "run /login" in result.history[0].errors[0]


# default runner, with a script in place of claude


def _fake_claude(tmp_path: Path, code: str) -> str:
    path = tmp_path / "bin" / "fake-claude"
    path.parent.mkdir()
    path.write_text(f"#!{sys.executable}\nimport json, os, signal, sys\n{code}\n")
    path.chmod(0o755)
    return str(path)


def _generate_with(binary: str, prompt: str = "goal", **options: Any) -> Any:
    backend = ClaudeCLIPlannerBackend(binary=binary, **options)
    return asyncio.run(backend.generate("system", prompt))


def test_default_runner_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        *("CLAUDECODE", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"),
        *("CLAUDE_CONFIG_DIR", "GIT_DIR"),
    ):
        monkeypatch.setenv(name, "set")
    binary = _fake_claude(
        tmp_path, "print(json.dumps({'result': ' '.join(sorted(os.environ))}))"
    )
    names = set(_generate_with(binary).raw_text.split())
    # a nested session must start, and it signs in the way the user does
    assert "CLAUDECODE" not in names and "GIT_DIR" not in names
    assert names >= {
        *("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CONFIG_DIR")
    }


def test_default_runner_sends_a_large_prompt_on_stdin(tmp_path: Path) -> None:
    code = "text = sys.stdin.read()\nprint(json.dumps({'result': text[::-1]}))"
    prompt = "é" + "x" * 500_000
    response = _generate_with(_fake_claude(tmp_path, code), prompt, cwd=tmp_path)
    assert response.raw_text == prompt[::-1]


def test_default_runner_survives_an_unread_prompt(tmp_path: Path) -> None:
    binary = _fake_claude(tmp_path, "sys.exit('bad option')")
    with pytest.raises(ClaudeCLIError, match="exited with 1: bad option"):
        _generate_with(binary, "x" * 1_000_000)


def test_default_runner_stops_claude_on_timeout(tmp_path: Path) -> None:
    binary = _fake_claude(tmp_path, "signal.pause()")
    with pytest.raises(ClaudeCLIError, match=r"timed out after 0\.1s"):
        _generate_with(binary, timeout_s=0.1)


def test_missing_binary_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ClaudeCLIError, match="cannot find 'no-such-claude'"):
        _generate_with("no-such-claude")
    binary = _fake_claude(tmp_path, "")
    with pytest.raises(ClaudeCLIError, match="cannot run"):
        _generate_with(binary, cwd=tmp_path / "missing")


# executor


def test_diamond_runs_in_worktrees_and_merges_both_parents(repo: Path) -> None:
    graph = _graph(
        *"ABCD", edges=[("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
    )
    runner = _WorkerRunner()
    summary, executor = _run(repo, graph, runner)

    assert summary.completed == ("A", "B", "C", "D")
    assert runner.seen["D"] == {"base.txt", "A.txt", "B.txt", "C.txt"}
    assert runner.seen["B"] == {"base.txt", "A.txt"}
    assert _files(repo, "dagvora/run/D") == runner.seen["D"] | {"D.txt"}
    assert executor.branches == {t: f"dagvora/run/{t}" for t in "ABCD"}
    assert _worktree_count(repo) == 1
    assert _git(repo, "status", "--porcelain") == ""

    record = executor.records["D"]
    assert record.succeeded and record.error is None
    assert record.commit_sha == _git(repo, "rev-parse", "dagvora/run/D")
    assert (record.files_changed, record.turns) == (("D.txt",), 2)
    assert record.usage == AgentUsage(132, 7, 0.25)
    assert executor.total_usage() == AgentUsage(528, 28, 1.0)
    telemetry = RunTelemetry()
    telemetry.attach_usage_from(executor)
    assert telemetry.usage is not None and telemetry.usage.cost_usd == 1.0


def test_independent_tasks_run_at_the_same_time(repo: Path) -> None:
    async def scenario() -> RunSummary:
        both_started = asyncio.Barrier(2)

        async def runner(argv: Sequence[str], **options: Any) -> CommandResult:
            # never returns unless the other worker is running too
            await both_started.wait()
            return _reply()

        graph = _graph("A", "B")
        manager = WorktreeManager(repo, run_id="run")
        executor = ClaudeCLIExecutor(manager, graph, runner=runner)
        config = SchedulerConfig(task_timeout_s=30)
        return await Scheduler(graph, executor, config=config).run()

    assert asyncio.run(scenario()).completed == ("A", "B")


def test_worker_command_line_and_prompt(repo: Path) -> None:
    graph = TaskGraph()
    graph.add_task(TaskSpec(id="A", title="First"))
    graph.add_task(TaskSpec(id="B", title="Second", description="Use `$HOME`"))
    graph.add_dependency("A", "B")
    runner = _WorkerRunner()
    _run(repo, graph, runner, task_timeout_s=42)
    call = runner.calls["B"]
    assert call.argv == (
        *("claude", "-p", "--output-format", "json", "--no-session-persistence"),
        *("--permission-mode", "acceptEdits", "--model", "sonnet"),
        "--strict-mcp-config",
    )
    assert call.cwd == repo / ".dagvora/worktrees/run/B"
    assert call.timeout_s == 42
    for text in (
        *("Task B: Second", "Use `$HOME`", "Completed prerequisites: A"),
        *("- A: First", PROPOSALS_FILE),
    ):
        assert text in call.stdin_text


def test_worker_options_reach_the_command_line(repo: Path) -> None:
    runner = _WorkerRunner()
    _run(
        repo,
        _graph("A"),
        runner,
        binary="claude-next",
        model="opus",
        effort="high",
        permission_mode="bypassPermissions",
        max_budget_usd=1.5,
        user_mcp_servers=True,
    )
    call = runner.calls["A"]
    assert call.argv[0] == "claude-next"
    assert call.option("--model") == "opus"
    assert call.option("--effort") == "high"
    assert call.option("--permission-mode") == "bypassPermissions"
    assert call.option("--max-budget-usd") == "1.5"
    assert "--strict-mcp-config" not in call.argv and "--bare" not in call.argv


@pytest.mark.parametrize("option", ["task_timeout_s", "max_budget_usd"])
def test_worker_limits_must_be_positive(repo: Path, option: str) -> None:
    with pytest.raises(ValueError, match=option):
        ClaudeCLIExecutor(WorktreeManager(repo), TaskGraph(), **{option: 0})


def test_worker_that_changes_nothing_still_completes(repo: Path) -> None:
    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=lambda cwd: None))
    assert summary.completed == ("A",)
    assert executor.records["A"].files_changed == ()
    assert executor.records["A"].commit_sha == _git(repo, "rev-parse", "main")


# proposals


def test_proposed_prerequisite_runs_in_its_own_worktree(repo: Path) -> None:
    graph = _graph("schema", "api", edges=[("schema", "api")])
    runner = _WorkerRunner(
        schema=_proposes(
            {
                "tasks": [
                    {
                        "id": "migration",
                        "title": "Migrate rows",
                        "description": "Backfill",
                        "prerequisites": ["schema"],
                    }
                ],
                "dependencies": [
                    {"prerequisite_id": "migration", "dependent_id": "api"}
                ],
            },
            name="schema.txt",
        )
    )
    summary, executor = _run(repo, graph, runner)

    assert summary.completed == ("api", "migration", "schema")
    assert [outcome.applied for outcome in summary.proposals] == [True, True]
    assert {outcome.proposal.proposed_by for outcome in summary.proposals} == {"schema"}
    assert graph.tasks["migration"].description == "Backfill"
    assert graph.dependencies["api"] == {"schema", "migration"}
    assert runner.calls["migration"].cwd == repo / ".dagvora/worktrees/run/migration"
    assert runner.seen["api"] == {"base.txt", "schema.txt", "migration.txt"}
    assert executor.records["schema"].proposed_count == 2
    assert _git(repo, "log", "--all", "--format=%H", "--", PROPOSALS_FILE) == ""


def test_proposed_tasks_are_submitted_after_the_tasks_they_need(repo: Path) -> None:
    tasks = [
        {"id": "z", "title": "Z", "prerequisites": ["y"]},
        {"id": "y", "title": "Y", "prerequisites": ["x"]},
        {"id": "x", "title": "X"},
    ]
    runner = _WorkerRunner(A=_proposes({"tasks": tasks}))
    summary, _ = _run(repo, _graph("A"), runner)
    assert summary.completed == ("A", "x", "y", "z")


def test_cyclic_proposals_are_left_to_the_scheduler(repo: Path) -> None:
    tasks = [
        {"id": "x", "title": "X", "prerequisites": ["y"]},
        {"id": "y", "title": "Y", "prerequisites": ["x"]},
    ]
    runner = _WorkerRunner(A=_proposes({"tasks": tasks}))
    summary, _ = _run(repo, _graph("A"), runner)
    assert summary.completed == ("A",)
    assert [outcome.applied for outcome in summary.proposals] == [False, False]


@pytest.mark.parametrize(
    "content", ["{not json", "[]", "", '{"task": []}', '{"tasks": "x"}', "\x00"]
)
def test_malformed_proposals_do_not_fail_the_task_or_reach_git(
    repo: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    runner = _WorkerRunner(A=_proposes(content))
    summary, executor = _run(repo, _graph("A"), runner)
    assert (summary.completed, summary.proposals) == (("A",), ())
    assert _files(repo, "dagvora/run/A") == {"base.txt", "work.txt"}
    assert executor.records["A"].proposed_count == 0
    assert "unreadable" in caplog.text


def test_invalid_entries_do_not_discard_valid_ones(
    repo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    content = {
        "tasks": [{"id": "bad"}, 7, {"id": "good", "title": "Good"}],
        "dependencies": [{"from": "good", "to": "A"}],
    }
    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=_proposes(content)))
    assert summary.completed == ("A", "good")
    assert executor.records["A"].proposed_count == 1
    assert caplog.text.count("invalid proposal") == 3


def test_odd_proposal_paths_are_removed(repo: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_PLAN))

    def link(cwd: Path) -> None:
        (cwd / PROPOSALS_FILE).symlink_to(outside)

    def directory(cwd: Path) -> None:
        (cwd / PROPOSALS_FILE).mkdir()
        (cwd / PROPOSALS_FILE / "x").write_text("x\n")

    summary, _ = _run(repo, _graph("A", "B"), _WorkerRunner(A=link, B=directory))
    assert (summary.completed, summary.proposals) == (("A", "B"), ())
    assert outside.exists()
    for task_id in "AB":
        assert _files(repo, f"dagvora/run/{task_id}") == {"base.txt"}


def test_proposals_committed_by_the_worker_leave_no_history(repo: Path) -> None:
    def work(cwd: Path) -> None:
        _proposes({"tasks": [{"id": "extra", "title": "Extra"}]})(cwd)
        _git(cwd, "add", "--all")
        _git(cwd, *_AUTHOR, "commit", "--quiet", "-m", "against instructions")

    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=work))
    assert summary.completed == ("A", "extra")
    assert executor.records["A"].files_changed == ("work.txt",)
    assert _files(repo, "dagvora/run/A") == {"base.txt", "work.txt"}
    log = _git(repo, "log", "--full-history", "--format=%H", "dagvora/run/A", "--")
    assert len(log.splitlines()) == 2
    assert _git(repo, "log", "--all", "--format=%H", "--", PROPOSALS_FILE) == ""


def test_other_commits_of_the_worker_are_kept(repo: Path) -> None:
    def work(cwd: Path) -> None:
        (cwd / "own.txt").write_text("x\n")
        _git(cwd, "add", "--all")
        _git(cwd, *_AUTHOR, "commit", "--quiet", "-m", "own commit")

    _run(repo, _graph("A"), _WorkerRunner(A=work))
    assert _git(repo, "log", "-1", "--format=%s", "dagvora/run/A") == "own commit"


def test_proposals_already_in_the_repository_are_not_submitted(repo: Path) -> None:
    (repo / PROPOSALS_FILE).write_text(json.dumps(_PLAN))
    _git(repo, "add", "--all")
    _git(repo, *_AUTHOR, "commit", "--quiet", "-m", "leftover")
    runner = _WorkerRunner()
    summary, _ = _run(repo, _graph("A"), runner)
    assert summary.proposals == ()
    assert PROPOSALS_FILE not in runner.seen["A"]


# failures


def test_failed_verification_cleans_up_so_a_retry_succeeds(repo: Path) -> None:
    def write(value: int, *more: str) -> Work:
        def work(cwd: Path) -> None:
            (cwd / "value.py").write_text(f"value = {value}\n")
            for name in more:
                (cwd / name).write_text("x\n")

        return work

    runner = _WorkerRunner(A=[write(1, "junk.txt"), write(2)])
    summary, executor = _run(
        repo,
        _graph("A", "B", edges=[("A", "B")]),
        runner,
        config=SchedulerConfig(max_retries=1),
        verify_command=_python("import value; assert value.value == 2"),
    )
    assert summary.completed == ("A", "B")
    assert summary.attempts == {"A": 2, "B": 1}
    assert _files(repo, "dagvora/run/A") == {"base.txt", "value.py"}
    verification = executor.records["A"].verification
    assert verification is not None and verification.exit_code == 0
    assert "This command must succeed" in runner.calls["A"].stdin_text
    # the record has the last attempt, the total has both
    assert executor.records["A"].usage.cost_usd == 0.25
    assert executor.total_cost_usd() == pytest.approx(0.75)


def test_verification_does_not_see_the_proposals(repo: Path) -> None:
    check = f"import os; assert not os.path.exists({PROPOSALS_FILE!r})"
    runner = _WorkerRunner(A=_proposes({}))
    summary, _ = _run(repo, _graph("A"), runner, verify_command=_python(check))
    assert summary.completed == ("A",)


@pytest.mark.parametrize(
    ("reply", "error", "cost"),
    [
        (_reply(1, **_API_ERROR), "task A: claude reported an error", 0.25),
        (_reply(1, subtype="error_max_budget_usd"), "error_max_budget_usd", 0.25),
        (_reply(stop_reason="refusal"), "stopped with refusal", 0.25),
        (_reply(5), "exited with 5", 0.25),
        (CommandResult(("claude",), 1, "", "boom"), "exited with 1: boom", 0.0),
        (CommandResult(("claude",), -9, "", "", timed_out=True), "timed out", 0.0),
    ],
)
def test_claude_failure_fails_the_task_and_leaves_nothing(
    repo: Path, reply: CommandResult, error: str, cost: float
) -> None:
    def work(cwd: Path) -> CommandResult:
        (cwd / "half.txt").write_text("x\n")
        return reply

    graph = _graph("A", "B", edges=[("A", "B")])
    summary, executor = _run(repo, graph, _WorkerRunner(A=work))
    assert (summary.failed, summary.blocked) == (("A",), ("B",))
    record = executor.records["A"]
    assert record.error is not None and record.error.startswith("ClaudeCLIError: ")
    assert error in record.error
    assert (record.branch, record.usage.cost_usd) == (None, cost)
    assert executor.total_cost_usd() == cost
    assert executor.branches == {} and _branches(repo) == []
    assert _worktree_count(repo) == 1


def test_proposals_of_a_failed_worker_are_still_submitted(repo: Path) -> None:
    def work(cwd: Path) -> CommandResult:
        _proposes({"tasks": [{"id": "extra", "title": "Extra"}]})(cwd)
        return _reply(is_error=True)

    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=work))
    assert (summary.failed, summary.completed) == (("A",), ("extra",))
    assert executor.records["A"].proposed_count == 1


def test_kept_worktree_of_a_failed_task_has_no_proposals_file(repo: Path) -> None:
    def work(cwd: Path) -> CommandResult:
        _proposes({})(cwd)
        return _reply(is_error=True)

    runner = _WorkerRunner(A=work)
    _, executor = _run(repo, _graph("A"), runner, keep_worktrees=True)
    kept = repo / ".dagvora/worktrees/run/A"
    assert {path.name for path in kept.iterdir()} == {".git", "base.txt", "work.txt"}
    assert executor.records["A"].branch == "dagvora/run/A"


def test_total_cost_stops_a_run_over_budget(repo: Path) -> None:
    graph = _graph(*"ABC", edges=[("A", "B"), ("B", "C")])
    executor = ClaudeCLIExecutor(
        WorktreeManager(repo, run_id="run"), graph, runner=_WorkerRunner()
    )
    config = SchedulerConfig(max_cost_usd=0.3, cost_provider=executor.total_cost_usd)
    summary = asyncio.run(Scheduler(graph, executor, config=config).run())
    assert summary.completed == ("A", "B")
    assert summary.budget_exhausted


# resume


def test_resume_finds_the_branches_of_finished_prerequisites(
    repo: Path, tmp_path: Path
) -> None:
    async def interrupted(store: SQLiteEventStore) -> None:
        # stops the whole run, as ctrl-c would, while C is working
        def stop(cwd: Path) -> None:
            run.cancel()

        graph = _graph(*"ABC", edges=[("A", "C"), ("B", "C")])
        executor = ClaudeCLIExecutor(
            WorktreeManager(repo, run_id="run"), graph, runner=_WorkerRunner(C=stop)
        )
        scheduler = Scheduler(graph, executor, event_store=store, run_id="run")
        run = asyncio.create_task(scheduler.run())
        with pytest.raises(asyncio.CancelledError):
            await run

    with SQLiteEventStore(tmp_path / "events.db") as store:
        asyncio.run(interrupted(store))

        # a new process knows only the run id
        runner = _WorkerRunner()
        live = TaskGraph()
        second = ClaudeCLIExecutor(
            WorktreeManager(repo, run_id="run"), live, runner=runner
        )
        scheduler = Scheduler.resume("run", store, second, graph=live)
        summary = asyncio.run(scheduler.run())

    assert summary.completed == ("A", "B", "C")
    assert runner.calls.keys() == {"C"}
    assert runner.seen["C"] == {"base.txt", "A.txt", "B.txt"}


def test_sync_completed_branches_returns_what_it_found(repo: Path) -> None:
    _run(repo, _graph("A", "B"), _WorkerRunner())
    executor = ClaudeCLIExecutor(WorktreeManager(repo, run_id="run"), TaskGraph())
    found = asyncio.run(executor.sync_completed_branches(iter(["A", "missing"])))
    assert found == {"A": "dagvora/run/A"} == executor.branches
