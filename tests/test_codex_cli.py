import asyncio
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from dagvora.claude_cli import PROPOSALS_FILE
from dagvora.codex_cli import (
    CODEX_PRICING,
    CodexCLIError,
    CodexCLIExecutor,
    CodexCLIPlannerBackend,
    CodexOutput,
    _strict_json_schema,
    parse_codex_jsonl,
)
from dagvora.exceptions import DagvoraError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.observability import RunTelemetry
from dagvora.persistence import SQLiteEventStore
from dagvora.planner import DAGPlanner, PlanDraft, TokenUsage
from dagvora.scheduler import RunSummary, Scheduler, SchedulerConfig
from dagvora.worker import AgentUsage, CodingAgentExecutor
from dagvora.worktree import CommandResult, WorktreeManager

_AUTHOR = ("-c", "user.name=Test", "-c", "user.email=test@local")
_PLAN = {"tasks": [{"id": "a", "title": "Do a"}]}
# what strict mode makes of the same plan
_STRICT_PLAN = {
    "tasks": [{"id": "a", "title": "Do a", "description": None, "prerequisites": None}],
    "dependencies": None,
    "rationale": None,
}
_MODEL = "gpt-6.2-sol"
# of one _reply with _MODEL: 60 fresh, 40 cached, and 10 output tokens
_COST = (60 * 2.0 + 40 * 0.10 + 10 * 10.0) / 1_000_000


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
    _commit(path, "base")
    return path


def _commit(path: Path, message: str) -> None:
    _git(path, "add", "--all")
    _git(path, *_AUTHOR, "commit", "--quiet", "-m", message)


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


# the events of a real codex 0.180.0 run


def _item(kind: str, **fields: Any) -> dict[str, Any]:
    return {"type": "item.completed", "item": {"id": "item_0", "type": kind, **fields}}


def _said(text: str) -> dict[str, Any]:
    return _item("agent_message", text=text)


def _turn(input_tokens: int = 100, cached: int = 40, output: int = 10) -> dict:
    return {
        "type": "turn.completed",
        "usage": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "cache_write_input_tokens": 0,
            "output_tokens": output,
            "reasoning_output_tokens": 3,
        },
    }


def _error(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}


def _turn_failed(message: str) -> list[dict[str, Any]]:
    # codex reports the same failure twice
    return [_error(message), {"type": "turn.failed", "error": {"message": message}}]


def _jsonl(*events: Any) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def _events(*events: Any, exit_code: int = 0, stderr: str = "") -> CommandResult:
    started = ({"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"})
    stdout = _jsonl(*started, *events)
    return CommandResult(("codex",), exit_code, stdout, stderr)


def _reply(text: str = "done") -> CommandResult:
    return _events(_said(text), _turn())


def _failure(message: str) -> CommandResult:
    return _events(*_turn_failed(message), exit_code=1)


_UNAUTHORIZED = "unexpected status 401 Unauthorized"
_CUT_OFF = "Incomplete response returned, reason: max_output_tokens"
_TIMEOUT = CommandResult(("codex",), -9, "", "", timed_out=True)


@dataclass(frozen=True)
class _Call:
    argv: tuple[str, ...]
    cwd: Path | None
    stdin_text: str
    timeout_s: float

    def option(self, name: str) -> str:
        return self.argv[self.argv.index(name) + 1]


class _PlannerRunner:
    # returns one reply per call, and writes the text given with it, if any, to
    # the file that codex was told to use
    def __init__(self, *replies: CommandResult | tuple[CommandResult, str]) -> None:
        self._replies = list(replies)
        self.calls: list[_Call] = []
        self.schemas: list[Any] = []

    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        call = _Call(tuple(argv), cwd, stdin_text, timeout_s)
        self.calls.append(call)
        self.schemas.append(json.loads(Path(call.option("--output-schema")).read_text()))
        reply = self._replies.pop(0)
        if isinstance(reply, tuple):
            reply, text = reply
            Path(call.option("-o")).write_text(text)
        return reply


Work = Callable[[Path], CommandResult | None]


class _WorkerRunner:
    # plays codex in a worktree: one function per attempt of each task; a task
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


_EXTRA = {"tasks": [{"id": "extra", "title": "Extra"}]}


def _executor(
    repo: Path, graph: TaskGraph, runner: _WorkerRunner, **options: Any
) -> CodexCLIExecutor:
    manager = WorktreeManager(repo, run_id="run")
    return CodexCLIExecutor(manager, graph, runner=runner, **options)


def _run(
    repo: Path,
    graph: TaskGraph,
    runner: _WorkerRunner,
    *,
    config: SchedulerConfig | None = None,
    **options: Any,
) -> tuple[RunSummary, CodexCLIExecutor]:
    executor = _executor(repo, graph, runner, **options)
    summary = asyncio.run(Scheduler(graph, executor, config=config).run())
    return summary, executor


# strict schema


def _subschemas(schema: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield schema
    children = [
        *schema.get("$defs", {}).values(),
        *schema.get("properties", {}).values(),
        *schema.get("anyOf", ()),
        *([schema["items"]] if "items" in schema else ()),
    ]
    for child in children:
        yield from _subschemas(child)


def _accepts(schema: dict[str, Any], value: Any, root: dict[str, Any]) -> bool:
    # the parts of json schema that the strict plan schema uses
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return _accepts(root["$defs"][name], value, root)
    if "anyOf" in schema:
        return any(_accepts(option, value, root) for option in schema["anyOf"])
    match schema["type"]:
        case "null":
            return value is None
        case "string":
            return isinstance(value, str)
        case "array":
            return (
                isinstance(value, list)
                and len(value) >= schema.get("minItems", 0)
                and all(_accepts(schema["items"], item, root) for item in value)
            )
        case "object":
            return (
                isinstance(value, dict)
                and value.keys() >= set(schema["required"])
                and value.keys() <= schema["properties"].keys()
                and all(
                    _accepts(schema["properties"][name], item, root)
                    for name, item in value.items()
                )
            )
    raise AssertionError(f"unexpected type: {schema['type']}")


def test_strict_schema_closes_every_object_and_requires_every_property() -> None:
    schema = _strict_json_schema(PlanDraft.model_json_schema())
    objects = [part for part in _subschemas(schema) if part.get("type") == "object"]
    assert len(objects) == 3
    for part in objects:
        assert part["additionalProperties"] is False
        assert part["required"] == list(part["properties"])
    # title is also a keyword, and must survive as a property
    task = schema["$defs"]["PlannedTask"]
    assert task["required"] == ["id", "title", "description", "prerequisites"]


def test_strict_schema_uses_only_keywords_that_openai_accepts() -> None:
    schema = _strict_json_schema(PlanDraft.model_json_schema())
    assert {key for part in _subschemas(schema) for key in part} == {
        *("$defs", "$ref", "anyOf", "type", "items", "minItems"),
        *("properties", "required", "additionalProperties"),
    }


def test_strict_schema_makes_only_optional_properties_nullable() -> None:
    schema = _strict_json_schema(PlanDraft.model_json_schema())
    null = {"type": "null"}
    task = schema["$defs"]["PlannedTask"]["properties"]
    assert task["title"] == {"type": "string"}
    # already nullable, so null is not added twice
    assert task["description"] == {"anyOf": [{"type": "string"}, null]}
    assert null in task["prerequisites"]["anyOf"]
    assert schema["properties"]["tasks"]["type"] == "array"
    assert null in schema["properties"]["dependencies"]["anyOf"]


def test_strict_schema_leaves_its_input_alone() -> None:
    original = PlanDraft.model_json_schema()
    _strict_json_schema(original)
    assert original == PlanDraft.model_json_schema()


def test_strict_schema_accepts_plans_and_rejects_others() -> None:
    schema = _strict_json_schema(PlanDraft.model_json_schema())
    full = {
        "tasks": [
            {"id": "a", "title": "A", "description": "x", "prerequisites": ["b"]}
        ],
        "dependencies": [{"prerequisite_id": "a", "dependent_id": "b"}],
        "rationale": "because",
    }
    assert _accepts(schema, _STRICT_PLAN, schema)
    assert _accepts(schema, full, schema)
    for wrong in (_PLAN, {**full, "tasks": []}, {**full, "more": 1}):
        assert not _accepts(schema, wrong, schema)


# parse_codex_jsonl


def test_parse_sums_the_usage_of_every_turn() -> None:
    stdout = _jsonl(_said("one"), _turn(100, 40, 10), _said("two"), _turn(50, 0, 5))
    output = parse_codex_jsonl(stdout)
    # cached tokens are part of the input already, unlike with claude
    assert output == CodexOutput("two", turns=2, usage=AgentUsage(150, 15))


def test_parse_counts_tool_calls() -> None:
    stdout = _jsonl(
        _said("on it"),
        {"type": "item.started", "item": {"type": "command_execution"}},
        # wraps the commands that a model runs from code
        _item("tool_call", tool="exec"),
        _item("command_execution", command="ls"),
        _item("file_change"),
        _turn(),
    )
    output = parse_codex_jsonl(stdout)
    assert (output.message, output.tool_calls) == ("on it", 2)


def test_parse_prices_cached_and_written_tokens_separately() -> None:
    turn = _turn(1_000_000, cached=500_000, output=100_000)
    turn["usage"]["cache_write_input_tokens"] = 200_000
    output = parse_codex_jsonl(_jsonl(turn), pricing=CODEX_PRICING[_MODEL])
    # 300k fresh, 500k cached, and 200k written tokens
    assert output.usage.cost_usd == pytest.approx(0.6 + 0.05 + 0.5 + 1.0)
    assert parse_codex_jsonl(_jsonl(turn)).usage.cost_usd == 0.0


@pytest.mark.parametrize(
    ("events", "error"),
    [
        (_turn_failed("no quota"), "no quota"),
        ([_error("bad model")], "bad model"),
        ([{"type": "turn.failed", "error": "plain"}], "plain"),
        ([{"type": "turn.failed"}], "no details"),
        ([_turn(), *_turn_failed("second turn")], "second turn"),
    ],
)
def test_parse_captures_errors(events: list[Any], error: str) -> None:
    assert parse_codex_jsonl(_jsonl(*events)).error == error


def test_parse_forgets_an_error_that_codex_recovered_from() -> None:
    lost = _error("Reconnecting... 1/5 (stream disconnected before completion)")
    output = parse_codex_jsonl(_jsonl(lost, _said("done"), _turn()))
    assert (output.error, output.message) == (None, "done")


def test_parse_ignores_what_it_does_not_know() -> None:
    noise = '\nWARN something\n[]\n7\nnull\n{"type": "item.completed"}\n{"cut": '
    odd = _jsonl(
        {"type": ["list"]},
        _item("agent_message", text=None),
        {"type": "turn.completed", "usage": None},
        {"type": "turn.completed", "usage": {"input_tokens": "7"}},
    )
    output = parse_codex_jsonl(f"{_jsonl(_said('kept'))}{noise}\n{odd}")
    assert output == CodexOutput("kept", turns=2)
    assert parse_codex_jsonl("") == CodexOutput()


def test_parse_keeps_unusual_line_separators_inside_a_message() -> None:
    # codex does not escape these, and str.splitlines would split at them
    text = "a\u2028b\x85c"
    line = json.dumps(_said(text), ensure_ascii=False)
    assert parse_codex_jsonl(f"{line}\r\n{_jsonl(_turn())}").message == text


# planner backend


def _generate(*replies: Any, **options: Any) -> Any:
    runner = _PlannerRunner(*replies)
    backend = CodexCLIPlannerBackend(runner=runner, **options)
    return asyncio.run(backend.generate("the system", "the goal")), runner


def test_planner_command_line(repo: Path) -> None:
    _, runner = _generate(_reply(), cwd=repo, timeout_s=9)
    [call] = runner.calls
    schema_file = call.option("--output-schema")
    assert call.argv == (
        *("codex", "exec", "--ephemeral", "--json", "--no-subagents"),
        *("--web-search", "disabled", "--ignore-user-config", "--disable", "apps"),
        *("--sandbox", "read-only", "--output-schema", schema_file),
        *("-o", call.option("-o"), "-C", str(repo), "-"),
    )
    assert runner.schemas == [_strict_json_schema(PlanDraft.model_json_schema())]
    assert (call.cwd, call.timeout_s) == (repo, 9)
    assert call.stdin_text == "the system\n\nthe goal"


def test_planner_options_reach_the_command_line() -> None:
    _, runner = _generate(_reply(), binary="/opt/codex", model=_MODEL, effort="high")
    [call] = runner.calls
    assert (call.argv[0], call.argv[-1]) == ("/opt/codex", "-")
    assert (call.option("-m"), call.option("--effort")) == (_MODEL, "high")
    with pytest.raises(ValueError, match="timeout_s"):
        CodexCLIPlannerBackend(timeout_s=0)


def test_planner_skips_the_repo_check_only_outside_a_repository(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / "sub").mkdir()
    (tmp_path / "plain").mkdir()
    monkeypatch.chdir(tmp_path)
    for cwd, skipped in (
        *((None, True), (tmp_path / "plain", True)),
        *((repo, False), (repo / "sub", False), (Path("repo"), False)),
    ):
        _, runner = _generate(_reply(), cwd=cwd)
        [call] = runner.calls
        assert ("--skip-git-repo-check" in call.argv) is skipped
        assert ("-C" in call.argv) is (cwd is not None)
        if cwd is not None:
            assert call.option("-C") == str(tmp_path / cwd)


def test_planner_prefers_the_output_file() -> None:
    response, _ = _generate((_reply("prose"), json.dumps(_STRICT_PLAN)))
    assert response.draft == PlanDraft.model_validate(_PLAN)
    assert json.loads(response.raw_text) == _PLAN
    assert response.error is None


@pytest.mark.parametrize("written", [None, "", "\n"])
def test_planner_falls_back_to_the_last_message(written: str | None) -> None:
    reply = _events(_said("thinking"), _said(json.dumps(_STRICT_PLAN)), _turn())
    response, _ = _generate(reply if written is None else (reply, written))
    assert response.draft == PlanDraft.model_validate(_PLAN)


def test_planner_passes_unusable_text_on_for_repair() -> None:
    response, _ = _generate(_reply('{"tasks": []}'))
    assert (response.raw_text, response.draft) == ('{"tasks": []}', None)
    prose = f"Here it is:\n```json\n{json.dumps(_PLAN)}\n```"
    response, _ = _generate(_reply(prose))
    assert (response.raw_text, response.draft) == (prose, None)
    assert response.error is None


def test_planner_reports_usage_and_estimated_cost() -> None:
    response, _ = _generate(_reply(), model=_MODEL)
    assert (response.usage.input_tokens, response.usage.output_tokens) == (100, 10)
    assert response.usage.cost_usd == pytest.approx(_COST)
    for unknown in (None, "gpt-unlisted"):
        response, _ = _generate(_reply(), model=unknown)
        assert response.usage == TokenUsage(input_tokens=100, output_tokens=10)


def test_planner_never_uses_a_plan_that_was_cut_off() -> None:
    reply = _events(_said(json.dumps(_PLAN)), *_turn_failed(_CUT_OFF), exit_code=1)
    response, _ = _generate(reply)
    assert response.draft is None
    assert "max_output_tokens" in response.error


_FATAL = [
    (_failure(_UNAUTHORIZED), "401 Unauthorized"),
    (_failure("exceeded retry limit, last status: 429"), "429"),
    (_failure("model is not supported"), "not supported"),
    (_events(exit_code=1, stderr="Not logged in."), "exited with 1: Not logged in"),
    (_events(_said("x"), _turn(), exit_code=3), "exited with 3"),
    (CommandResult(("codex",), 2, "", "error: bad flag"), "exited with 2: .*bad flag"),
    (CommandResult(("codex",), 0, "not json", ""), "completed no turn: not json"),
    (CommandResult(("codex",), 0, "", ""), "no output"),
    (_TIMEOUT, "timed out after 180s"),
]


@pytest.mark.parametrize(("reply", "message"), _FATAL)
def test_planner_raises_when_codex_itself_fails(
    reply: CommandResult, message: str
) -> None:
    with pytest.raises(CodexCLIError, match=message) as caught:
        _generate(reply)
    assert isinstance(caught.value, DagvoraError)


@pytest.mark.parametrize("reply", [_reply(), _failure(_UNAUTHORIZED), _TIMEOUT])
def test_planner_removes_its_temporary_files(reply: CommandResult) -> None:
    runner = _PlannerRunner((reply, "text"))
    backend = CodexCLIPlannerBackend(runner=runner)
    asyncio.run(asyncio.wait_for(_settle(backend.generate("s", "u")), 30))
    directory = Path(runner.calls[0].option("-o")).parent
    assert directory == Path(runner.calls[0].option("--output-schema")).parent
    assert not directory.exists()


async def _settle(awaitable: Any) -> None:
    await asyncio.gather(awaitable, return_exceptions=True)


class _Never:
    async def execute(self, spec: TaskSpec) -> None:
        raise AssertionError("planning must not run tasks")


def _plan(*replies: Any) -> tuple[Any, TaskGraph, _PlannerRunner]:
    runner = _PlannerRunner(*replies)
    graph = TaskGraph()
    planner = DAGPlanner(CodexCLIPlannerBackend(runner=runner, model=_MODEL))
    result = asyncio.run(planner.plan_into("Ship it", Scheduler(graph, _Never())))
    return result, graph, runner


def _strict_task(task_id: str, *prerequisites: str) -> dict[str, Any]:
    return {
        **{"id": task_id, "title": task_id, "description": None},
        "prerequisites": list(prerequisites) or None,
    }


def test_dag_planner_repairs_a_plan_from_the_cli() -> None:
    def written(*tasks: dict[str, Any]) -> tuple[CommandResult, str]:
        return _reply(), json.dumps({**_STRICT_PLAN, "tasks": tasks})

    result, graph, runner = _plan(
        written(_strict_task("a", "b"), _strict_task("b", "a")),
        _failure(_CUT_OFF),
        written({**_strict_task("a"), "title": None}),
        written(_strict_task("a"), _strict_task("b", "a")),
    )
    assert result.applied and result.repairs == 3
    assert graph.dependencies == {"a": set(), "b": {"a"}}
    assert result.usage.cost_usd == pytest.approx(3 * _COST)
    prompt = runner.calls[-1].stdin_text
    assert "CycleError" in prompt
    assert "max_output_tokens" in prompt
    assert "tasks.0.title" in prompt


def test_dag_planner_spends_no_repairs_on_a_failed_login() -> None:
    result, graph, runner = _plan(_failure(_UNAUTHORIZED))
    assert not result.applied and not graph.tasks
    assert len(runner.calls) == 1
    assert _UNAUTHORIZED in result.history[0].errors[0]


# default runner, with a script in place of codex


def _fake_codex(tmp_path: Path, code: str) -> str:
    path = tmp_path / "bin" / "fake-codex"
    path.parent.mkdir()
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, sys\n"
        "def say(text):\n"
        "    item = {'type': 'agent_message', 'text': text}\n"
        "    print(json.dumps({'type': 'item.completed', 'item': item}))\n"
        "    print(json.dumps({'type': 'turn.completed', 'usage': {}}))\n"
        f"{code}\n"
    )
    path.chmod(0o755)
    return str(path)


def _generate_with(binary: str, prompt: str = "goal", **options: Any) -> Any:
    backend = CodexCLIPlannerBackend(binary=binary, **options)
    return asyncio.run(backend.generate("system", prompt))


def test_default_runner_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("CODEX_HOME", "CODEX_API_KEY", "ANTHROPIC_API_KEY", "GIT_DIR"):
        monkeypatch.setenv(name, "set")
    names = set(
        _generate_with(_fake_codex(tmp_path, "say(' '.join(os.environ))"))
        .raw_text.split()
    )
    # codex signs in the way the user does, and gets nobody else's key
    assert names >= {"CODEX_HOME", "CODEX_API_KEY"}
    assert names.isdisjoint({"ANTHROPIC_API_KEY", "GIT_DIR"})


def test_default_runner_sends_a_large_prompt_on_stdin(tmp_path: Path) -> None:
    code = "text = sys.stdin.read()\nsay(text[::-1])"
    prompt = "é" + "x" * 500_000
    response = _generate_with(_fake_codex(tmp_path, code), prompt, cwd=tmp_path)
    assert response.raw_text == f"system\n\n{prompt}"[::-1]


def test_default_runner_reads_the_file_that_codex_wrote(tmp_path: Path) -> None:
    code = (
        "path = sys.argv[sys.argv.index('-o') + 1]\n"
        f"open(path, 'w').write({json.dumps(_STRICT_PLAN)!r})\n"
        "say('other')"
    )
    response = _generate_with(_fake_codex(tmp_path, code))
    assert response.draft == PlanDraft.model_validate(_PLAN)


def test_default_runner_survives_an_unread_prompt(tmp_path: Path) -> None:
    binary = _fake_codex(tmp_path, "sys.exit('bad option')")
    with pytest.raises(CodexCLIError, match="exited with 1: bad option"):
        _generate_with(binary, "x" * 1_000_000)


def test_default_runner_stops_codex_on_timeout(tmp_path: Path) -> None:
    binary = _fake_codex(tmp_path, "signal.pause()")
    with pytest.raises(CodexCLIError, match=r"timed out after 0\.1s"):
        _generate_with(binary, timeout_s=0.1)


def test_missing_binary_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(CodexCLIError, match="cannot find 'no-such-codex'"):
        _generate_with("no-such-codex")
    binary = _fake_codex(tmp_path, "")
    with pytest.raises(CodexCLIError, match="cannot run"):
        _generate_with(binary, cwd=tmp_path / "missing")


# executor


def test_diamond_runs_in_worktrees_and_merges_both_parents(repo: Path) -> None:
    graph = _graph(
        *"ABCD", edges=[("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
    )
    runner = _WorkerRunner()
    summary, executor = _run(repo, graph, runner, model=_MODEL)

    assert isinstance(executor, CodingAgentExecutor)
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
    assert (record.files_changed, record.turns) == (("D.txt",), 1)
    assert record.usage == AgentUsage(100, 10, pytest.approx(_COST))
    assert executor.total_usage() == AgentUsage(400, 40, pytest.approx(4 * _COST))
    assert executor.total_cost_usd() == executor.total_usage().cost_usd


def test_telemetry_reads_the_usage_of_the_workers(repo: Path) -> None:
    _, executor = _run(repo, _graph("A", "B"), _WorkerRunner(), model=_MODEL)
    telemetry = RunTelemetry()
    telemetry.attach_usage_from(executor)
    assert telemetry.usage is not None
    assert telemetry.usage.input_tokens == 200
    assert telemetry.usage.cost_usd == pytest.approx(2 * _COST)


def test_independent_tasks_run_at_the_same_time(repo: Path) -> None:
    async def scenario() -> RunSummary:
        both_started = asyncio.Barrier(2)

        async def runner(argv: Sequence[str], **options: Any) -> CommandResult:
            # never returns unless the other worker is running too
            await both_started.wait()
            return _reply()

        graph = _graph("A", "B")
        manager = WorktreeManager(repo, run_id="run")
        executor = CodexCLIExecutor(manager, graph, runner=runner)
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
    worktree = repo / ".dagvora/worktrees/run/B"
    assert call.argv == (
        *("codex", "exec", "--ephemeral", "--json", "--no-subagents"),
        *("--web-search", "disabled", "--ignore-user-config", "--disable", "apps"),
        *("--sandbox", "workspace-write", "-C", str(worktree), "-"),
    )
    assert (call.cwd, call.timeout_s) == (worktree, 42)
    for text in (
        *("Task B: Second", "Use `$HOME`", "Completed prerequisites: A"),
        *("- A: First", PROPOSALS_FILE),
    ):
        assert text in call.stdin_text


def test_worker_options_reach_the_command_line(repo: Path) -> None:
    runner = _WorkerRunner()
    options = {"binary": "codex-next", "model": _MODEL, "effort": "xhigh"}
    _run(repo, _graph("A"), runner, user_config=True, **options)
    call = runner.calls["A"]
    assert call.argv[0] == "codex-next"
    assert (call.option("-m"), call.option("--effort")) == (_MODEL, "xhigh")
    assert "--ignore-user-config" not in call.argv and "--disable" not in call.argv


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"sandbox": "read-only"}, ("--sandbox", "read-only")),
        ({"sandbox": "danger-full-access"}, ("--sandbox", "danger-full-access")),
        # codex refuses to start with this and --sandbox
        ({"approve_for_me": True}, ("--approve-for-me",)),
        (
            {"bypass_approvals_and_sandbox": True},
            ("--dangerously-bypass-approvals-and-sandbox",),
        ),
    ],
)
def test_worker_sandbox_options(
    repo: Path, options: dict[str, Any], expected: tuple[str, ...]
) -> None:
    runner = _WorkerRunner()
    _run(repo, _graph("A"), runner, **options)
    argv = runner.calls["A"].argv
    assert argv[argv.index("apps") + 1 : argv.index("-C")] == expected


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"task_timeout_s": 0}, "task_timeout_s"),
        ({"sandbox": "none"}, "sandbox must be one of read-only, .*'none'"),
        ({"approve_for_me": True, "sandbox": "read-only"}, "needs workspace-write"),
        (
            {"bypass_approvals_and_sandbox": True, "sandbox": "read-only"},
            "undo read-only",
        ),
        (
            {"approve_for_me": True, "bypass_approvals_and_sandbox": True},
            "exclude each other",
        ),
    ],
)
def test_worker_rejects_bad_options(
    repo: Path, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CodexCLIExecutor(WorktreeManager(repo), TaskGraph(), **options)


def test_worker_that_changes_nothing_still_completes(repo: Path) -> None:
    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=lambda cwd: None))
    assert summary.completed == ("A",)
    assert executor.records["A"].files_changed == ()
    assert executor.records["A"].commit_sha == _git(repo, "rev-parse", "main")


def test_worker_tool_calls_are_recorded(repo: Path) -> None:
    reply = _events(_item("command_execution"), _item("file_change"), _turn())
    _, executor = _run(repo, _graph("A"), _WorkerRunner(A=lambda cwd: reply))
    assert executor.records["A"].tool_calls == 2


# proposals


def test_proposed_prerequisite_runs_in_its_own_worktree(repo: Path) -> None:
    graph = _graph("schema", "api", edges=[("schema", "api")])
    content = {
        "tasks": [
            {
                **{"id": "migration", "title": "Migrate rows"},
                **{"description": "Backfill", "prerequisites": ["schema"]},
            }
        ],
        "dependencies": [{"prerequisite_id": "migration", "dependent_id": "api"}],
    }
    runner = _WorkerRunner(schema=_proposes(content, name="schema.txt"))
    summary, executor = _run(repo, graph, runner)

    assert summary.completed == ("api", "migration", "schema")
    assert [outcome.applied for outcome in summary.proposals] == [True, True]
    assert {outcome.proposal.proposed_by for outcome in summary.proposals} == {"schema"}
    assert graph.dependencies["api"] == {"schema", "migration"}
    assert runner.calls["migration"].cwd == repo / ".dagvora/worktrees/run/migration"
    assert runner.seen["api"] == {"base.txt", "schema.txt", "migration.txt"}
    assert executor.records["schema"].proposed_count == 2
    assert _git(repo, "log", "--all", "--format=%H", "--", PROPOSALS_FILE) == ""


def test_proposals_committed_by_the_worker_leave_no_history(repo: Path) -> None:
    def work(cwd: Path) -> None:
        _proposes(_EXTRA)(cwd)
        _commit(cwd, "against instructions")

    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=work))
    assert summary.completed == ("A", "extra")
    assert executor.records["A"].files_changed == ("work.txt",)
    assert _files(repo, "dagvora/run/A") == {"base.txt", "work.txt"}
    assert _git(repo, "rev-list", "--count", "dagvora/run/A") == "2"
    assert _git(repo, "log", "--all", "--format=%H", "--", PROPOSALS_FILE) == ""


def test_malformed_proposals_do_not_fail_the_task_or_reach_git(
    repo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=_proposes("{bad")))
    assert (summary.completed, summary.proposals) == (("A",), ())
    assert _files(repo, "dagvora/run/A") == {"base.txt", "work.txt"}
    assert executor.records["A"].proposed_count == 0
    assert "unreadable" in caplog.text


def test_proposals_already_in_the_repository_are_not_submitted(repo: Path) -> None:
    (repo / PROPOSALS_FILE).write_text(json.dumps(_EXTRA))
    _commit(repo, "leftover")
    runner = _WorkerRunner()
    summary, _ = _run(repo, _graph("A"), runner)
    assert summary.proposals == ()
    assert PROPOSALS_FILE not in runner.seen["A"]


def test_proposals_of_a_failed_worker_are_still_submitted(repo: Path) -> None:
    def work(cwd: Path) -> CommandResult:
        _proposes(_EXTRA)(cwd)
        return _failure("it broke")

    summary, executor = _run(repo, _graph("A"), _WorkerRunner(A=work))
    assert (summary.failed, summary.completed) == (("A",), ("extra",))
    assert executor.records["A"].proposed_count == 1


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
        model=_MODEL,
        verify_command=_python("import value; assert value.value == 2"),
    )
    assert summary.completed == ("A", "B")
    assert summary.attempts == {"A": 2, "B": 1}
    assert _files(repo, "dagvora/run/A") == {"base.txt", "value.py"}
    verification = executor.records["A"].verification
    assert verification is not None and verification.exit_code == 0
    assert "This command must succeed" in runner.calls["A"].stdin_text
    # the record has the last attempt, the total has both
    assert executor.records["A"].usage.input_tokens == 100
    assert executor.total_cost_usd() == pytest.approx(3 * _COST)


def test_failed_verification_fails_the_task(repo: Path) -> None:
    # it also shows that the proposals file is gone before verification
    check = f"import os, sys; sys.exit(3 + os.path.exists({PROPOSALS_FILE!r}))"
    summary, executor = _run(
        *(repo, _graph("A"), _WorkerRunner(A=_proposes({}))),
        verify_command=_python(check),
    )
    assert summary.failed == ("A",)
    verification = executor.records["A"].verification
    assert verification is not None and verification.exit_code == 3
    assert _branches(repo) == []


@pytest.mark.parametrize(
    ("reply", "error", "tokens"),
    [
        (_failure(_UNAUTHORIZED), f"task A: .*{_UNAUTHORIZED}", 0),
        (_events(_turn(), *_turn_failed(_CUT_OFF), exit_code=1), "Incomplete", 100),
        (_events(_turn(), exit_code=5), "exited with 5", 100),
        (_events(exit_code=1, stderr="boom"), "exited with 1: boom", 0),
        (CommandResult(("codex",), 0, "", ""), "completed no turn", 0),
        (_TIMEOUT, "timed out after 600s", 0),
    ],
)
def test_codex_failure_fails_the_task_and_leaves_nothing(
    repo: Path, reply: CommandResult, error: str, tokens: int
) -> None:
    def work(cwd: Path) -> CommandResult:
        (cwd / "half.txt").write_text("x\n")
        return reply

    graph = _graph("A", "B", edges=[("A", "B")])
    summary, executor = _run(repo, graph, _WorkerRunner(A=work))
    assert (summary.failed, summary.blocked) == (("A",), ("B",))
    record = executor.records["A"]
    assert record.error is not None and record.error.startswith("CodexCLIError: ")
    assert re.search(error, record.error)
    assert (record.branch, record.usage.input_tokens) == (None, tokens)
    assert executor.total_usage().input_tokens == tokens
    assert executor.branches == {} and _branches(repo) == []
    assert _worktree_count(repo) == 1


def test_kept_worktree_of_a_failed_task_has_no_proposals_file(repo: Path) -> None:
    def work(cwd: Path) -> CommandResult:
        _proposes({})(cwd)
        return _failure("it broke")

    runner = _WorkerRunner(A=work)
    _, executor = _run(repo, _graph("A"), runner, keep_worktrees=True)
    kept = repo / ".dagvora/worktrees/run/A"
    assert {path.name for path in kept.iterdir()} == {".git", "base.txt", "work.txt"}
    assert executor.records["A"].branch == "dagvora/run/A"


def test_missing_binary_fails_the_task(repo: Path) -> None:
    graph = _graph("A")
    manager = WorktreeManager(repo, run_id="run")
    executor = CodexCLIExecutor(manager, graph, binary="no-such-codex")
    summary = asyncio.run(Scheduler(graph, executor).run())
    assert summary.failed == ("A",)
    assert "cannot find 'no-such-codex'" in (executor.records["A"].error or "")


def test_default_runner_starts_codex_in_the_worktree(
    repo: Path, tmp_path: Path
) -> None:
    code = (
        "assert os.getcwd() == sys.argv[sys.argv.index('-C') + 1]\n"
        "open('made.txt', 'w').write(sys.stdin.read())\n"
        "say('done')"
    )
    graph = _graph("A")
    manager = WorktreeManager(repo, run_id="run")
    executor = CodexCLIExecutor(manager, graph, binary=_fake_codex(tmp_path, code))
    summary = asyncio.run(Scheduler(graph, executor).run())
    assert summary.completed == ("A",)
    assert "Task A: Do A" in _git(repo, "show", "dagvora/run/A:made.txt")
    assert not os.path.exists(repo / "made.txt")


# resume


def test_resume_finds_the_branches_of_finished_prerequisites(
    repo: Path, tmp_path: Path
) -> None:
    async def interrupted(store: SQLiteEventStore) -> None:
        # stops the whole run, as ctrl-c would, while C is working
        def stop(cwd: Path) -> None:
            run.cancel()

        graph = _graph(*"ABC", edges=[("A", "C"), ("B", "C")])
        executor = _executor(repo, graph, _WorkerRunner(C=stop))
        scheduler = Scheduler(graph, executor, event_store=store, run_id="run")
        run = asyncio.create_task(scheduler.run())
        with pytest.raises(asyncio.CancelledError):
            await run

    with SQLiteEventStore(tmp_path / "events.db") as store:
        asyncio.run(interrupted(store))

        # a new process knows only the run id
        runner = _WorkerRunner()
        live = TaskGraph()
        second = _executor(repo, live, runner)
        scheduler = Scheduler.resume("run", store, second, graph=live)
        summary = asyncio.run(scheduler.run())

    assert summary.completed == ("A", "B", "C")
    assert runner.calls.keys() == {"C"}
    assert runner.seen["C"] == {"base.txt", "A.txt", "B.txt"}


def test_sync_completed_branches_returns_what_it_found(repo: Path) -> None:
    _run(repo, _graph("A", "B"), _WorkerRunner())
    executor = _executor(repo, TaskGraph(), _WorkerRunner())
    found = asyncio.run(executor.sync_completed_branches(iter(["A", "missing"])))
    assert found == {"A": "dagvora/run/A"} == executor.branches
