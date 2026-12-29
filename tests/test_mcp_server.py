import asyncio
import io
import json
import logging
import os
import select
import signal
import subprocess
import sys
import tomllib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest

from dagvora import mcp_server
from dagvora.claude_cli import (
    PROPOSALS_FILE,
    ClaudeCLIExecutor,
    ClaudeCLIPlannerBackend,
)
from dagvora.graph import TaskGraph
from dagvora.mcp_server import (
    DagvoraMCPServer,
    DefaultBackendFactory,
    MCPServerError,
    PlanArguments,
    ResumeArguments,
    RunArguments,
)
from dagvora.persistence import RunFinishedEvent, SQLiteEventStore
from dagvora.planner import CallablePlannerBackend, PlannerBackend
from dagvora.worktree import CommandResult, WorktreeManager

_AUTHOR = ("-c", "user.name=Test", "-c", "user.email=test@local")
_TOOLS = [
    "dagvora_plan",
    "dagvora_run",
    "dagvora_resume",
    "dagvora_inspect",
    "dagvora_rollback",
]
# b and c both need a
_PLAN = {
    "tasks": [
        {"id": "a", "title": "Do a"},
        {"id": "b", "title": "Do b", "prerequisites": ["a"]},
        {"id": "c", "title": "Do c", "prerequisites": ["a"]},
    ]
}
_BAD_PLAN = {"tasks": [{"id": "a", "title": "A", "prerequisites": ["nope"]}]}

# receives the worktree and the number of times the task has started, from 1
_Work = Callable[[Path, int], Any]


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=path, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _files(repo: Path, ref: str) -> set[str]:
    return set(_git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


class _Factory:
    # the real planner and executor over a stand-in for the claude process
    def __init__(self) -> None:
        self.plans: list[Any] = [_PLAN]
        self.work: dict[str, _Work] = {}
        self.starts: list[str] = []
        self.arguments: list[Any] = []

    def create_planner(self, arguments: Any, repo: Path) -> PlannerBackend:
        self.arguments.append(arguments)
        return ClaudeCLIPlannerBackend(cwd=repo, runner=self._run)

    def create_executor(
        self,
        arguments: Any,
        worktrees: WorktreeManager,
        graph: TaskGraph,
        base_ref: str,
    ) -> ClaudeCLIExecutor:
        self.arguments.append(arguments)
        return ClaudeCLIExecutor(
            worktrees,
            graph,
            base_ref=base_ref,
            verify_command=arguments.verify_command,
            runner=self._run,
        )

    async def _run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        assert cwd is not None
        if "--json-schema" in argv:
            # the last plan answers every later request too
            plan = self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
            return self._reply(argv, structured_output=plan)
        task_id = cwd.name
        self.starts.append(task_id)
        (cwd / f"{task_id}.txt").write_text(task_id)
        if task_id in self.work:
            result = self.work[task_id](cwd, self.starts.count(task_id))
            if asyncio.iscoroutine(result):
                await result
        return self._reply(argv, result="done")

    def _reply(self, argv: Sequence[str], **fields: Any) -> CommandResult:
        body = {
            "type": "result",
            "subtype": "success",
            "total_cost_usd": 0.25,
            "usage": {"input_tokens": 100, "output_tokens": 10},
            **fields,
        }
        return CommandResult(tuple(argv), 0, json.dumps(body), "")


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "global.gitconfig"
    config.write_text("[user]\n\tuseConfigOnly = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def factory() -> _Factory:
    return _Factory()


@pytest.fixture
def server(factory: _Factory) -> DagvoraMCPServer:
    return DagvoraMCPServer(backend_factory=factory)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "--quiet", "-b", "main")
    (path / "base.txt").write_text("base\n")
    _git(path, "add", "--all")
    _git(path, *_AUTHOR, "commit", "--quiet", "-m", "base")
    return path


def _message(method: str, request_id: Any = 1, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def _call_message(name: str, request_id: Any = 1, **arguments: Any) -> dict[str, Any]:
    return _message("tools/call", request_id, name=name, arguments=arguments)


def _handle(server: DagvoraMCPServer, message: Any) -> Any:
    return asyncio.run(server.handle_message(message))


def _tool_result(response: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    result = response["result"]
    (content,) = result["content"]
    assert content["type"] == "text"
    assert json.loads(content["text"]) == result["structuredContent"]
    return result["structuredContent"], result["isError"]


def _call(server: DagvoraMCPServer, name: str, **arguments: Any) -> dict[str, Any]:
    payload, is_error = _tool_result(_handle(server, _call_message(name, **arguments)))
    assert not is_error, payload
    return payload


def _call_error(
    server: DagvoraMCPServer, name: str, **arguments: Any
) -> dict[str, Any]:
    payload, is_error = _tool_result(_handle(server, _call_message(name, **arguments)))
    assert is_error, payload
    return payload


def _run_keys(payload: dict[str, Any]) -> dict[str, str]:
    return {key: payload[key] for key in ("db_path", "run_id")}


def _fail(path: Path, start: int) -> None:
    raise RuntimeError(f"boom {start}")


# protocol


@pytest.mark.parametrize(
    ("asked", "answered"),
    [
        ("2025-03-26", "2025-03-26"),
        ("2024-11-05", "2024-11-05"),
        ("2099-01-01", "2025-03-26"),
        (None, "2025-03-26"),
    ],
)
def test_initialize_negotiates_the_version(
    server: DagvoraMCPServer, asked: str | None, answered: str
) -> None:
    response = _handle(server, _message("initialize", protocolVersion=asked))
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == answered
    assert result["serverInfo"] == {"name": "dagvora", "version": "0.1.0"}
    assert result["capabilities"] == {"tools": {}}


@pytest.mark.parametrize(
    "message",
    [
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/unknown", "params": {}},
        {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 9},
        },
        # a response to a request that was never made
        {"jsonrpc": "2.0", "id": 5, "result": {}},
    ],
)
def test_notifications_get_no_response(
    server: DagvoraMCPServer, message: dict[str, Any]
) -> None:
    assert _handle(server, message) is None


@pytest.mark.parametrize("request_id", [0, 1, "abc"])
def test_ping_echoes_the_id(server: DagvoraMCPServer, request_id: Any) -> None:
    response = _handle(server, _message("ping", request_id))
    assert response == {"jsonrpc": "2.0", "id": request_id, "result": {}}
    assert type(response["id"]) is type(request_id)


@pytest.mark.parametrize("line", [b"{not json", b"\xff\xfe", b"[" * 100_000])
def test_unreadable_input_is_a_parse_error(
    server: DagvoraMCPServer, line: bytes
) -> None:
    response = asyncio.run(server.handle_line(line))
    assert response["error"]["code"] == -32700
    assert response["id"] is None


@pytest.mark.parametrize(
    ("message", "request_id"),
    [
        ("hello", None),
        ([], None),
        ({"id": 1, "method": "ping"}, 1),
        ({"jsonrpc": "2.0", "id": 1}, 1),
        ({"jsonrpc": "2.0", "id": 1, "method": 7}, 1),
        ({"jsonrpc": "2.0", "id": None, "method": "ping"}, None),
        ({"jsonrpc": "2.0", "id": True, "method": "ping"}, None),
        ({"jsonrpc": "2.0", "id": [1], "method": "ping"}, None),
    ],
)
def test_malformed_requests_are_invalid(
    server: DagvoraMCPServer, message: Any, request_id: Any
) -> None:
    response = _handle(server, message)
    assert response["error"]["code"] == -32600
    assert response["id"] == request_id


def test_unknown_method(server: DagvoraMCPServer) -> None:
    error = _handle(server, _message("resources/list"))["error"]
    assert error == {"code": -32601, "message": "method not found: resources/list"}


def test_params_must_be_an_object(server: DagvoraMCPServer) -> None:
    message = {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}
    assert _handle(server, message)["error"]["code"] == -32602


def test_a_batch_is_answered_as_a_batch(server: DagvoraMCPServer) -> None:
    initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    batch = [_message("ping", 1), initialized, _message("nope", 2), 3]
    responses = _handle(server, batch)
    assert [response["id"] for response in responses] == [1, 2, None]
    assert _handle(server, [initialized]) is None


# protocol 2026-07-28: stateless, so nothing here calls initialize first


_META = "io.modelcontextprotocol/"
_SERVER_INFO = {f"{_META}serverInfo": {"name": "dagvora", "version": "0.1.0"}}
_VERSIONS = ["2026-07-28", "2025-11-25", "2025-03-26", "2024-11-05"]


def _modern(message: dict[str, Any], version: Any = "2026-07-28") -> dict[str, Any]:
    meta = {
        f"{_META}protocolVersion": version,
        f"{_META}clientInfo": {"name": "test", "version": "1"},
        f"{_META}clientCapabilities": {},
    }
    return {**message, "params": {**message["params"], "_meta": meta}}


def _assert_discovered(result: dict[str, Any]) -> None:
    assert "dagvora_plan" in result.pop("instructions")
    assert result == {
        "resultType": "complete",
        "supportedVersions": _VERSIONS,
        "capabilities": {"tools": {}},
        "_meta": _SERVER_INFO,
        "ttlMs": 300_000,
        "cacheScope": "public",
    }


def test_discover_describes_the_server(server: DagvoraMCPServer) -> None:
    response = _handle(server, _modern(_message("server/discover", "d")))
    assert response["id"] == "d"
    _assert_discovered(response["result"])


@pytest.mark.parametrize("params", [{}, {"params": {}}, {"params": {"_meta": {}}}])
def test_discover_answers_a_bare_probe(
    server: DagvoraMCPServer, params: dict[str, Any]
) -> None:
    message = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", **params}
    _assert_discovered(_handle(server, message)["result"])


def test_modern_tools_list_needs_no_handshake(server: DagvoraMCPServer) -> None:
    result = _handle(server, _modern(_message("tools/list")))["result"]
    legacy = _handle(server, _message("tools/list"))["result"]
    assert [tool["name"] for tool in result["tools"]] == _TOOLS
    assert result == {
        **legacy,
        "resultType": "complete",
        "_meta": _SERVER_INFO,
        "ttlMs": 300_000,
        "cacheScope": "public",
    }


def test_modern_ping_needs_no_handshake(server: DagvoraMCPServer) -> None:
    result = _handle(server, _modern(_message("ping")))["result"]
    assert result == {"resultType": "complete", "_meta": _SERVER_INFO}


def test_modern_calls_share_a_run_by_its_handle_alone(
    factory: _Factory, repo: Path
) -> None:
    # a new server for each call: no state may live in the process
    def call(name: str, **arguments: Any) -> dict[str, Any]:
        response = _handle(
            DagvoraMCPServer(backend_factory=factory),
            _modern(_call_message(name, **arguments)),
        )
        result = response["result"]
        assert result["resultType"] == "complete"
        assert result["_meta"] == _SERVER_INFO
        # only lists and discovery may be cached
        assert not result.keys() & {"ttlMs", "cacheScope"}
        payload, is_error = _tool_result(response)
        assert not is_error, payload
        return payload

    planned = call("dagvora_plan", goal="Build it", repo=str(repo))
    seen = call("dagvora_inspect", **_run_keys(planned))
    assert seen["run_id"] == planned["run_id"]
    assert factory.starts == []
    resumed = call("dagvora_resume", repo=str(repo), **_run_keys(planned))
    assert resumed["status"] == "completed"


def test_a_failed_modern_tool_call_is_a_complete_result(
    server: DagvoraMCPServer, tmp_path: Path
) -> None:
    message = _call_message("dagvora_inspect", db_path=str(tmp_path / "no.db"))
    response = _handle(server, _modern(message))
    assert _tool_result(response)[1] is True
    assert response["result"]["resultType"] == "complete"
    assert response["result"]["_meta"] == _SERVER_INFO


@pytest.mark.parametrize("version", ["1900-01-01", "2099-01-01", "2025-06-18", ""])
@pytest.mark.parametrize(
    "message",
    [
        _message("server/discover"),
        _message("tools/list"),
        _message("ping"),
        _message("resources/list"),
    ],
    ids=lambda message: message["method"],
)
def test_an_unsupported_version_is_refused(
    server: DagvoraMCPServer, message: dict[str, Any], version: str
) -> None:
    assert _handle(server, _modern(message, version)) == {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {"supported": _VERSIONS, "requested": version},
        },
    }


def test_an_unsupported_version_starts_no_tool(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    message = _call_message("dagvora_run", goal="Build it", repo=str(repo))
    error = _handle(server, _modern(message, "2099-01-01"))["error"]
    assert error["code"] == -32022
    assert error["data"] == {"supported": _VERSIONS, "requested": "2099-01-01"}
    assert factory.arguments == []
    assert not (repo / ".dagvora").exists()


@pytest.mark.parametrize("version", [None, 20260728, ["2026-07-28"]])
def test_a_version_must_be_a_string(server: DagvoraMCPServer, version: Any) -> None:
    error = _handle(server, _modern(_message("tools/list"), version))["error"]
    assert error["code"] == -32602
    assert "data" not in error


def test_a_modern_request_may_omit_its_capabilities(server: DagvoraMCPServer) -> None:
    message = _message("tools/list", _meta={f"{_META}protocolVersion": "2026-07-28"})
    assert _handle(server, message)["result"]["resultType"] == "complete"


def test_modern_protocol_errors_keep_their_codes(server: DagvoraMCPServer) -> None:
    unknown_method = _handle(server, _modern(_message("resources/list")))
    unknown_tool = _handle(server, _modern(_call_message("dagvora_nope")))
    assert unknown_method["error"]["code"] == -32601
    assert unknown_tool["error"]["code"] == -32602


@pytest.mark.parametrize(
    ("asked", "answered"),
    [
        ("2025-11-25", "2025-11-25"),
        # neither may be offered a version that it cannot speak
        ("2025-06-18", "2025-03-26"),
        ("2026-07-28", "2025-03-26"),
        (["2025-11-25"], "2025-03-26"),
    ],
)
def test_initialize_never_offers_the_modern_version(
    server: DagvoraMCPServer, asked: Any, answered: str
) -> None:
    message = _message("initialize", protocolVersion=asked)
    legacy = _handle(server, message)["result"]
    assert legacy["protocolVersion"] == answered
    assert legacy.keys() == {
        "protocolVersion",
        "capabilities",
        "serverInfo",
        "instructions",
    }
    # initialize means legacy, whatever its _meta says
    assert _handle(server, _modern(message))["result"] == legacy


@pytest.mark.parametrize("meta", [{}, {"progressToken": 7}, "odd"])
def test_other_metadata_leaves_a_legacy_request_alone(
    server: DagvoraMCPServer, meta: Any
) -> None:
    result = _handle(server, _message("tools/list", _meta=meta))["result"]
    assert result.keys() == {"tools"}


def test_both_eras_are_served_by_one_process(
    server: DagvoraMCPServer, repo: Path
) -> None:
    inspect = _call_message("dagvora_inspect", 4, db_path=str(repo / "no.db"))
    responses = _serve(
        server,
        [
            _modern(_message("server/discover", 0)),
            _message("initialize", 1, protocolVersion="2025-11-25"),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            _message("tools/list", 2),
            _modern(_message("tools/list", 3)),
            inspect,
            _modern({**inspect, "id": 5}),
        ],
    )
    results = {response["id"]: response["result"] for response in responses}
    assert results.keys() == set(range(6))
    assert results[1]["protocolVersion"] == "2025-11-25"
    # each request is judged alone, so neither era leaks into the other
    assert [id for id in sorted(results) if "resultType" in results[id]] == [0, 3, 5]
    assert [id for id in sorted(results) if "_meta" in results[id]] == [0, 3, 5]
    assert results[2]["tools"] == results[3]["tools"]


@pytest.mark.parametrize(
    ("mode", "version"), [("auto", "2026-07-28"), ("legacy", "2025-11-25")]
)
def test_the_official_client_can_use_the_server(
    tmp_path: Path, mode: str, version: str
) -> None:
    # not a dependency; run it with: uv run --with mcp pytest
    pytest.importorskip("mcp.client.client", reason="needs the mcp package, 2 or later")
    from mcp import Client, StdioServerParameters

    async def talk() -> None:
        command = StdioServerParameters(
            command=sys.executable, args=["-m", "dagvora.mcp_server"], cwd=tmp_path
        )
        async with Client(command, mode=mode, read_timeout_seconds=30) as client:
            assert client.protocol_version == version
            assert client.server_info.name == "dagvora"
            assert [tool.name for tool in (await client.list_tools()).tools] == _TOOLS
            result = await client.call_tool(
                "dagvora_inspect", {"db_path": str(tmp_path / "no.db")}
            )
            assert result.is_error
            assert "no.db" in result.content[0].text

    asyncio.run(talk())


# tools


def test_tools_list_describes_every_tool(server: DagvoraMCPServer) -> None:
    tools = _handle(server, _message("tools/list"))["result"]["tools"]
    assert [tool["name"] for tool in tools] == _TOOLS
    for tool in tools:
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])
        for field in schema["properties"].values():
            assert field["description"]
            assert "title" not in field
            assert "type" in field or "anyOf" in field
        # an optional argument is left out, not passed as null
        assert "null" not in json.dumps(schema)
    read_only = [t["name"] for t in tools if t["annotations"]["readOnlyHint"]]
    assert read_only == ["dagvora_inspect"]


def test_tool_schemas_have_the_documented_options(server: DagvoraMCPServer) -> None:
    tools = _handle(server, _message("tools/list"))["result"]["tools"]
    schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
    required = {name: set(schema["required"]) for name, schema in schemas.items()}
    assert required == {
        "dagvora_plan": {"goal", "repo"},
        "dagvora_run": {"goal", "repo"},
        "dagvora_resume": {"db_path", "run_id", "repo"},
        "dagvora_inspect": {"db_path"},
        "dagvora_rollback": {"db_path", "run_id", "target_version"},
    }
    defaults = {
        name: field["default"]
        for name, field in schemas["dagvora_run"]["properties"].items()
        if "default" in field
    }
    assert defaults == {
        "backend": "claude-cli",
        "permission_mode": "acceptEdits",
        "sandbox": "workspace-write",
        "concurrency": 4,
        "retries": 1,
        "timeout_s": 600.0,
        "max_repairs": 3,
        "keep_worktrees": False,
    }
    assert schemas["dagvora_plan"]["properties"]["timeout_s"]["default"] == 300.0
    for name in ("dagvora_plan", "dagvora_run", "dagvora_resume"):
        backend = schemas[name]["properties"]["backend"]
        assert backend["enum"] == ["claude-cli", "codex-cli", "anthropic"]


@pytest.mark.parametrize("name", ["dagvora_nope", None, ["dagvora_run"]])
def test_unknown_tool(server: DagvoraMCPServer, name: Any) -> None:
    error = _handle(server, _message("tools/call", name=name))["error"]
    assert error["code"] == -32602
    assert "unknown tool" in error["message"]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("dagvora_plan", {"goal": "Build it"}, "repo: Field required"),
        ("dagvora_plan", {"goal": " ", "repo": "."}, "goal:"),
        ("dagvora_run", {"goal": "x", "repo": ".", "backend": "z"}, "backend:"),
        ("dagvora_run", {"goal": "x", "repo": ".", "concurrency": 0}, "concurrency:"),
        ("dagvora_run", {"goal": "x", "repo": ".", "timeout": 5}, "timeout: Extra"),
        ("dagvora_run", {"goal": "x", "repo": ".", "verify_command": ""}, "empty"),
        ("dagvora_run", {"goal": "x", "repo": ".", "verify_command": "a 'b"}, "quot"),
        ("dagvora_rollback", {"db_path": "x", "run_id": "r"}, "target_version:"),
        ("dagvora_inspect", ["x"], "arguments:"),
    ],
)
def test_invalid_arguments_name_the_problem(
    server: DagvoraMCPServer, name: str, arguments: Any, expected: str
) -> None:
    message = _message("tools/call", name=name, arguments=arguments)
    error = _handle(server, message)["error"]
    assert error["code"] == -32602
    assert name in error["message"]
    assert expected in error["message"]


# plan


def test_plan_stores_a_run_without_starting_work(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    payload = _call(server, "dagvora_plan", goal="Build it", repo=str(repo))

    assert payload["applied"] is True
    assert (payload["attempts"], payload["repairs"]) == (1, 0)
    assert payload["repo"] == str(repo)
    assert payload["db_path"] == str(repo / ".dagvora" / "runs.db")
    assert payload["tasks"][1] == {
        "id": "b",
        "title": "Do b",
        "description": None,
        "prerequisites": ["a"],
    }
    assert payload["edges"] == [["a", "b"], ["a", "c"]]
    assert payload["usage"] == {
        "input_tokens": 100,
        "output_tokens": 10,
        "cost_usd": 0.25,
    }
    assert "├── b" in payload["tree"]
    assert payload["warnings"] == payload["errors"] == []
    assert factory.starts == []
    assert _git(repo, "branch", "--list", "dagvora/*") == ""
    # the event log must not make the repository look changed
    assert _git(repo, "status", "--porcelain") == ""


def test_plan_counts_repairs(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    factory.plans = [_BAD_PLAN, _PLAN]
    payload = _call(server, "dagvora_plan", goal="Build it", repo=str(repo))
    assert (payload["attempts"], payload["repairs"]) == (2, 1)
    assert payload["errors"] == []


def test_plan_reports_a_rejected_plan(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    factory.plans = [_BAD_PLAN]
    payload = _call_error(
        server, "dagvora_plan", goal="Build it", repo=str(repo), max_repairs=1
    )
    assert payload["applied"] is False
    assert payload["run_id"] is None
    assert payload["attempts"] == 2
    assert "nope" in payload["errors"][0]
    assert payload["error"]["type"] == "PlannerError"
    assert _call(server, "dagvora_inspect", db_path=payload["db_path"])["runs"] == []


def test_plan_reports_a_missing_or_empty_repo(
    server: DagvoraMCPServer, factory: _Factory, tmp_path: Path
) -> None:
    plain, empty = tmp_path / "plain", tmp_path / "empty"
    plain.mkdir()
    empty.mkdir()
    _git(empty, "init", "--quiet")
    for path, message in (
        (tmp_path / "missing", "no such directory"),
        (plain, "not a git repository"),
        (empty, "has no commits yet"),
    ):
        payload = _call_error(server, "dagvora_plan", goal="x", repo=str(path))
        assert message in payload["error"]["message"]
    assert factory.arguments == []


# plan, inspect, resume


def test_a_plan_can_be_inspected_and_then_carried_out(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    planned = _call(server, "dagvora_plan", goal="Build it", repo=str(repo))
    inspected = _call(server, "dagvora_inspect", **_run_keys(planned))
    assert inspected["status"] == "planned"
    assert inspected["tasks"] == planned["tasks"]
    assert inspected["states"] == dict.fromkeys("abc", "PENDING")

    # the check sees the prerequisite's work next to the task's own
    check = "import pathlib; assert pathlib.Path('a.txt').read_text() == 'a'"
    payload = _call(
        server,
        "dagvora_resume",
        **_run_keys(planned),
        repo=str(repo),
        verify_command=[sys.executable, "-c", check],
        merge_branch="main",
    )
    assert payload["run_id"] == planned["run_id"]
    assert payload["status"] == "completed"
    assert payload["completed"] == ["a", "b", "c"]
    # planning was paid for by the earlier call
    assert payload["usage"]["input_tokens"] == 300
    assert sorted(factory.starts) == ["a", "b", "c"]
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}

    inspected = _call(server, "dagvora_inspect", **_run_keys(planned))
    assert inspected["status"] == "completed"
    assert inspected["states"] == dict.fromkeys("abc", "COMPLETED")
    assert inspected["event_counts"]["task_completed"] == 3
    assert inspected["interrupted_tasks"] == []


def test_resume_tries_failed_tasks_again(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    factory.work["b"] = _fail
    first = _call(
        server,
        "dagvora_run",
        goal="Build it",
        repo=str(repo),
        retries=0,
        merge_branch="main",
    )
    assert first["status"] == "partial"
    assert first["failed"] == ["b"]
    assert "boom 1" in first["task_errors"]["b"]
    assert sorted(first["branches"]) == ["a", "c"]
    assert first["merged_commits"] == []
    assert any("nothing was merged into main" in text for text in first["warnings"])
    assert _files(repo, "main") == {"base.txt"}
    inspected = _call(server, "dagvora_inspect", **_run_keys(first))
    assert inspected["status"] == "partial"
    assert "boom 1" in inspected["task_errors"]["b"]

    del factory.work["b"]
    factory.starts.clear()
    second = _call(
        server,
        "dagvora_resume",
        **_run_keys(first),
        repo=str(repo),
        merge_branch="main",
    )
    assert factory.starts == ["b"]
    assert second["status"] == "completed"
    assert second["task_errors"] == {}
    # a and c were finished by the first call
    assert sorted(second["branches"]) == ["a", "b", "c"]
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_resume_merges_a_finished_run_without_running_it(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    first = _call(server, "dagvora_run", goal="Build it", repo=str(repo))
    factory.starts.clear()
    keys = _run_keys(first)

    second = _call(
        server, "dagvora_resume", **keys, repo=str(repo), merge_branch="main"
    )
    assert factory.starts == []
    assert second["status"] == "completed"
    assert len(second["merged_commits"]) == 3
    assert second["duration_s"] == 0.0
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}

    # everything is in main now, so there is nothing to merge
    third = _call(server, "dagvora_resume", **keys, repo=str(repo), merge_branch="main")
    assert third["merged_commits"] == []


def test_resume_warns_when_completed_work_is_missing(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    first = _call(server, "dagvora_run", goal="Build it", repo=str(repo))
    _git(repo, "branch", "-D", first["branches"]["c"])
    second = _call(server, "dagvora_resume", **_run_keys(first), repo=str(repo))
    assert "no branch for completed tasks: c;" in second["warnings"][0]


def test_resume_reports_an_unknown_run(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    db_path = _call(server, "dagvora_plan", goal="x", repo=str(repo))["db_path"]
    payload = _call_error(
        server, "dagvora_resume", db_path=db_path, run_id="nope", repo=str(repo)
    )
    assert "no run nope" in payload["error"]["message"]


# run


def test_run_verifies_commits_and_merges(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    _git(repo, "branch", "target")
    before = _git(repo, "rev-parse", "main")
    (repo / "base.txt").write_text("edited\n")
    together: asyncio.Barrier | None = None

    async def meet(path: Path, start: int) -> None:
        # passes only if b and c run at the same time
        nonlocal together
        together = together or asyncio.Barrier(2)
        await together.wait()

    factory.work = {"b": meet, "c": meet}
    payload = _call(
        server,
        "dagvora_run",
        goal="Build it",
        repo=str(repo),
        verify_command=f"{sys.executable} -c 'open(\"a.txt\")'",
        merge_branch="target",
        timeout_s=30,
    )

    run_id = payload["run_id"]
    assert payload["status"] == "completed"
    assert payload["completed"] == ["a", "b", "c"]
    for key in ("failed", "blocked", "timed_out", "proposals"):
        assert payload[key] == []
    assert payload["budget_exhausted"] is False
    assert payload["graph_version"] == 3
    assert payload["branches"] == {
        task_id: f"dagvora/{run_id}/{task_id}" for task_id in "abc"
    }
    assert payload["merged_commits"][0]["task_id"] == "a"
    assert payload["merged_commits"][-1]["commit"] == _git(repo, "rev-parse", "target")
    assert payload["duration_s"] > 0
    assert payload["usage"] == {
        "input_tokens": 400,
        "output_tokens": 40,
        "cost_usd": 1.0,
    }
    assert "Tasks: 3 completed" in payload["tree"]
    (warning,) = payload["warnings"]
    assert "uncommitted changes" in warning

    assert _files(repo, "target") == {"base.txt", "a.txt", "b.txt", "c.txt"}
    assert _git(repo, "rev-parse", "main") == before
    # the worktrees are gone, and only the main checkout is left
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_run_reports_what_workers_proposed(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    def propose(path: Path, start: int) -> None:
        proposals = {
            "tasks": [{"id": "d", "title": "Do d", "prerequisites": ["a"]}],
            "dependencies": [
                {"prerequisite_id": "d", "dependent_id": "b"},
                {"prerequisite_id": "b", "dependent_id": "a"},
            ],
        }
        (path / PROPOSALS_FILE).write_text(json.dumps(proposals))

    factory.work["a"] = propose
    payload = _call(server, "dagvora_run", goal="Build it", repo=str(repo))
    assert payload["completed"] == ["a", "b", "c", "d"]
    added, edge, refused = payload["proposals"]
    assert added == {
        "proposed_by": "a",
        "change": "add task d after a",
        "applied": True,
        "reason": None,
    }
    assert (edge["change"], edge["applied"]) == ("add edge d -> b", True)
    assert refused["applied"] is False
    assert refused["reason"]

    inspected = _call(server, "dagvora_inspect", **_run_keys(payload))
    assert inspected["rejected_proposals"] == [refused]
    assert inspected["graph_versions"][-1] == {
        "version": 5,
        "change": "added edge d -> b (a)",
    }


def test_run_reports_a_failed_plan_and_keeps_serving(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    factory.plans = [_BAD_PLAN]
    payload = _call_error(
        server, "dagvora_run", goal="Build it", repo=str(repo), max_repairs=0
    )
    assert payload["status"] == "plan_failed"
    assert payload["run_id"] is None
    assert payload["completed"] == []
    assert payload["usage"]["cost_usd"] == 0.25
    assert "nope" in payload["error"]["message"]
    assert factory.starts == []

    factory.plans = [_PLAN]
    payload = _call(server, "dagvora_run", goal="Build it", repo=str(repo))
    assert payload["status"] == "completed"


def test_run_stops_at_the_budget(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    payload = _call(
        server,
        "dagvora_run",
        goal="Build it",
        repo=str(repo),
        max_budget_usd=0.3,
        concurrency=1,
    )
    assert payload["status"] == "partial"
    assert payload["budget_exhausted"] is True
    assert payload["blocked"] == ["c"]
    assert "budget ran out" in payload["warnings"][0]


def test_run_reports_a_timed_out_task(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    factory.plans = [{"tasks": [{"id": "a", "title": "Do a"}]}]
    factory.work["a"] = lambda path, start: asyncio.Event().wait()
    payload = _call(
        server, "dagvora_run", goal="x", repo=str(repo), retries=0, timeout_s=0.3
    )
    assert payload["status"] == "partial"
    assert payload["timed_out"] == payload["failed"] == ["a"]


def test_run_reports_a_merge_conflict(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    for task_id in ("b", "c"):
        factory.work[task_id] = lambda path, _: (path / "same.txt").write_text(
            path.name
        )
    payload = _call_error(
        server, "dagvora_run", goal="Build it", repo=str(repo), merge_branch="main"
    )
    # the tasks are done; only merging them is not
    assert payload["status"] == "completed"
    assert payload["error"]["type"] == "MergeConflictError"
    assert payload["error"]["conflicted_files"] == ["same.txt"]
    assert payload["error"]["task_id"] in ("b", "c")
    assert len(payload["merged_commits"]) == 2


def test_run_checks_the_merge_branch_before_planning(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    payload = _call_error(
        server, "dagvora_run", goal="Build it", repo=str(repo), merge_branch="nope"
    )
    assert "no branch nope" in payload["error"]["message"]
    assert factory.arguments == []
    assert not (repo / ".dagvora").exists()


def test_an_unexpected_error_is_a_tool_error(
    repo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(_Factory):
        def create_planner(self, arguments: Any, repo: Path) -> PlannerBackend:
            raise KeyError("oops")

    server = DagvoraMCPServer(backend_factory=Broken())
    payload = _call_error(server, "dagvora_plan", goal="x", repo=str(repo))
    assert payload == {"error": {"type": "KeyError", "message": "'oops'"}}
    assert "dagvora_plan failed" in caplog.text


# inspect


def test_inspect_lists_runs_oldest_first(
    server: DagvoraMCPServer, factory: _Factory, repo: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "logs" / "runs.db"
    options = {"goal": "Build it", "repo": str(repo), "db_path": str(db_path)}
    first = _call(server, "dagvora_run", **options)
    second = _call(server, "dagvora_plan", **options)

    payload = _call(server, "dagvora_inspect", db_path=str(db_path))
    assert payload["db_path"] == str(db_path)
    assert [
        (run["run_id"], run["status"], run["tasks"], run["completed"])
        for run in payload["runs"]
    ] == [(first["run_id"], "completed", 3, 3), (second["run_id"], "planned", 3, 0)]


def test_inspect_never_creates_or_changes_a_file(
    server: DagvoraMCPServer, tmp_path: Path
) -> None:
    missing, text = tmp_path / "no.db", tmp_path / "notes.txt"
    text.write_text("not a database, and long enough to have a header" * 3)
    before = text.read_bytes()

    payload = _call_error(server, "dagvora_inspect", db_path=str(missing))
    assert "no such file" in payload["error"]["message"]
    assert not missing.exists()
    payload = _call_error(server, "dagvora_inspect", db_path=str(text))
    assert "not a database" in payload["error"]["message"]
    assert text.read_bytes() == before


# rollback


def test_rollback_drops_unstarted_tasks(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    planned = _call(server, "dagvora_plan", goal="Build it", repo=str(repo))
    payload = _call(server, "dagvora_rollback", **_run_keys(planned), target_version=2)
    assert payload["graph_version"] == 4
    assert [task["id"] for task in payload["tasks"]] == ["a", "b"]
    assert payload["edges"] == [["a", "b"]]
    assert "c" not in payload["tree"].split("Tasks:")[0].split("\n", 1)[1]

    # it was stored, so a resumed run does without the task
    resumed = _call(server, "dagvora_resume", **_run_keys(planned), repo=str(repo))
    assert resumed["completed"] == ["a", "b"]
    assert sorted(factory.starts) == ["a", "b"]


def test_rollback_refuses_to_remove_a_started_task(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    run = _call(server, "dagvora_run", goal="Build it", repo=str(repo))
    before = _call(server, "dagvora_inspect", **_run_keys(run))
    payload = _call_error(
        server, "dagvora_rollback", **_run_keys(run), target_version=1
    )
    assert payload["error"]["type"] == "TaskStartedError"
    assert "already started" in payload["error"]["message"]
    assert _call(server, "dagvora_inspect", **_run_keys(run)) == before


def test_rollback_refuses_an_unknown_version(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    planned = _call(server, "dagvora_plan", goal="Build it", repo=str(repo))
    payload = _call_error(
        server, "dagvora_rollback", **_run_keys(planned), target_version=9
    )
    assert "out of range: 0 to 3" in payload["error"]["message"]


# transport


def _serve(server: DagvoraMCPServer, lines: Iterable[Any]) -> list[Any]:
    # every line that the server wrote, decoded
    stdin = io.BytesIO(
        b"".join(
            (line if isinstance(line, bytes) else json.dumps(line).encode()) + b"\n"
            for line in lines
        )
    )
    stdout = io.BytesIO()
    asyncio.run(server.serve(stdin, stdout))
    output = stdout.getvalue()
    assert output == b"" or output.endswith(b"\n")
    return [json.loads(line) for line in output.split(b"\n")[:-1]]


def test_serve_writes_only_responses(
    server: DagvoraMCPServer,
    factory: _Factory,
    repo: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    responses = _serve(
        server,
        [
            _message("initialize", 0, protocolVersion="2025-03-26"),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            b"",
            _message("tools/list", 1),
            b"{broken",
            _call_message("dagvora_run", "run", goal="Build é ✓", repo=str(repo)),
            _call_message("dagvora_inspect", 3, db_path=str(repo / "no.db")),
            _message("nope", 4),
        ],
    )
    assert all(response["jsonrpc"] == "2.0" for response in responses)
    by_id = {response["id"]: response for response in responses}
    assert len(responses) == len(by_id) == 6
    assert _tool_result(by_id["run"])[0]["status"] == "completed"
    assert _tool_result(by_id[3])[1] is True
    assert by_id[None]["error"]["code"] == -32700
    assert by_id[4]["error"]["code"] == -32601
    # nothing reached the real stdout either
    assert capfd.readouterr().out == ""


def test_serve_replaces_text_that_utf_8_cannot_hold(
    server: DagvoraMCPServer,
) -> None:
    (response,) = _serve(server, [b'{"jsonrpc":"2.0","id":1,"method":"\\ud800"}'])
    assert response["error"]["message"] == "method not found: ?"


def test_serve_ends_when_the_client_is_gone(
    server: DagvoraMCPServer, caplog: pytest.LogCaptureFixture
) -> None:
    class Closed(io.BytesIO):
        def write(self, data: Any) -> int:
            raise BrokenPipeError

    stdin = io.BytesIO(json.dumps(_message("ping")).encode() + b"\n")
    asyncio.run(server.serve(stdin, Closed()))
    assert "client is gone" in caplog.text


class _Client:
    # talks to a server that is still running, unlike _serve
    def __init__(self) -> None:
        reading, writing = os.pipe()
        self.stdin = os.fdopen(reading, "rb")
        self._writer = os.fdopen(writing, "wb")
        self._responses: asyncio.Queue[Any] = asyncio.Queue()

    def write(self, data: bytes) -> None:
        self._responses.put_nowait(json.loads(data))

    def flush(self) -> None:
        pass

    def send(self, message: Any) -> None:
        self._writer.write(json.dumps(message).encode() + b"\n")
        self._writer.flush()

    async def ask(self, message: Any) -> Any:
        self.send(message)
        return await self.receive()

    async def receive(self) -> Any:
        return await asyncio.wait_for(self._responses.get(), 30)

    def close(self) -> None:
        self._writer.close()


def _converse(
    server: DagvoraMCPServer, talk: Callable[[_Client], Awaitable[None]]
) -> None:
    async def run() -> None:
        client = _Client()
        serving = asyncio.create_task(server.serve(client.stdin, client))  # type: ignore[arg-type]
        try:
            await talk(client)
        finally:
            client.close()
            await asyncio.wait_for(serving, 30)
        client.stdin.close()

    asyncio.run(run())


def test_the_server_answers_during_a_run_and_guards_it(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    async def talk(client: _Client) -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def hold(path: Path, start: int) -> None:
            started.set()
            await release.wait()

        factory.work["a"] = hold
        client.send(_call_message("dagvora_run", 1, goal="x", repo=str(repo)))
        await asyncio.wait_for(started.wait(), 30)
        assert (await client.ask(_message("ping", 2)))["id"] == 2

        db_path = str(repo / ".dagvora" / "runs.db")
        listed = await client.ask(_call_message("dagvora_inspect", 3, db_path=db_path))
        (run,) = _tool_result(listed)[0]["runs"]
        assert run["status"] == "running"
        keys = {"db_path": db_path, "run_id": run["run_id"]}
        shown = _tool_result(
            await client.ask(_call_message("dagvora_inspect", 4, **keys))
        )[0]
        assert shown["states"]["a"] == "RUNNING"
        assert shown["interrupted_tasks"] == []

        for name, extra in (
            ("dagvora_resume", {"repo": str(repo)}),
            ("dagvora_rollback", {"target_version": 0}),
        ):
            refused = await client.ask(_call_message(name, 5, **keys, **extra))
            payload, is_error = _tool_result(refused)
            assert is_error
            assert "still in progress" in payload["error"]["message"]

        release.set()
        finished = await client.receive()
        assert finished["id"] == 1
        assert _tool_result(finished)[0]["status"] == "completed"

    _converse(server, talk)


def test_a_cancelled_run_gets_no_answer_and_can_be_resumed(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    async def talk(client: _Client) -> None:
        started, stopped = asyncio.Event(), asyncio.Event()

        async def hold(path: Path, start: int) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        factory.work["b"] = hold
        client.send(
            _call_message("dagvora_run", 7, goal="x", repo=str(repo), concurrency=1)
        )
        await asyncio.wait_for(started.wait(), 30)
        client.send(
            {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 7, "reason": "changed my mind"},
            }
        )
        await asyncio.wait_for(stopped.wait(), 30)
        del factory.work["b"]
        # the next response belongs to the next request
        assert (await client.ask(_message("ping", 8)))["id"] == 8

    _converse(server, talk)

    db_path = str(repo / ".dagvora" / "runs.db")
    (run,) = _call(server, "dagvora_inspect", db_path=db_path)["runs"]
    assert run["status"] == "unfinished"
    keys = {"db_path": db_path, "run_id": run["run_id"]}
    assert _call(server, "dagvora_inspect", **keys)["interrupted_tasks"] == ["b"]
    resumed = _call(server, "dagvora_resume", **keys, repo=str(repo))
    assert resumed["status"] == "completed"
    assert factory.starts == ["a", "b", "b", "c"]


# backends


def _create(tmp_path: Path, repo: Path, **options: Any) -> tuple[Any, Any]:
    factory = DefaultBackendFactory()
    arguments = RunArguments(goal="x", repo=str(repo), **options)
    return (
        factory.create_planner(arguments, repo),
        factory.create_executor(arguments, WorktreeManager(repo), TaskGraph(), "HEAD"),
    )


def test_claude_backend_gets_the_options(tmp_path: Path, repo: Path) -> None:
    planner, executor = _create(
        tmp_path,
        repo,
        model="opus",
        planner_model="haiku",
        effort="low",
        permission_mode="dontAsk",
        verify_command="pytest -q",
    )
    assert planner._model == "haiku"
    argv = executor._argv
    assert argv[argv.index("--model") + 1] == "opus"
    assert argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert executor._verify_command == ("pytest", "-q")


def test_anthropic_backend_needs_a_key(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(MCPServerError, match="ANTHROPIC_API_KEY"):
        _create(tmp_path, repo, backend="anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    planner, executor = _create(tmp_path, repo, backend="anthropic")
    assert planner._model == "claude-sonnet-5-6"
    assert executor.total_usage().cost_usd == 0
    with pytest.raises(MCPServerError, match="effort"):
        _create(tmp_path, repo, backend="anthropic", effort="low")


def test_codex_backend_is_loaded_when_asked_for(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class Codex:
        def CodexCLIPlannerBackend(self, **options: Any) -> PlannerBackend:  # noqa: N802
            calls.append(("planner", options))
            return CallablePlannerBackend(lambda *_: "")

        def CodexCLIExecutor(self, *_: Any, **options: Any) -> None:  # noqa: N802
            calls.append(("executor", options))

    monkeypatch.setitem(sys.modules, "dagvora.codex_cli", Codex())  # type: ignore[arg-type]
    _create(tmp_path, repo, backend="codex-cli", effort="high", sandbox="read-only")
    assert calls == [
        (
            "planner",
            {
                "model": "gpt-6.2-sol",
                "effort": "high",
                "timeout_s": 600.0,
                "cwd": repo,
            },
        ),
        (
            "executor",
            {
                "model": "gpt-6.2-sol",
                "effort": "high",
                "sandbox": "read-only",
                "base_ref": "HEAD",
                "verify_command": None,
                "task_timeout_s": 600.0,
                "keep_worktrees": False,
            },
        ),
    ]


def test_codex_backend_prefers_a_given_model(tmp_path: Path, repo: Path) -> None:
    chosen = {"model": "gpt-6-luna", "planner_model": "gpt-6.3-astra"}
    planner, executor = _create(tmp_path, repo, backend="codex-cli", **chosen)
    assert (planner._model, executor._model) == ("gpt-6.3-astra", "gpt-6-luna")
    planner, executor = _create(tmp_path, repo, backend="codex-cli", model="gpt-6-luna")
    assert (planner._model, executor._model) == ("gpt-6-luna", "gpt-6-luna")


def test_a_missing_codex_backend_is_a_tool_error(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(mcp_server.importlib, "import_module", missing)
    payload = _call_error(
        DagvoraMCPServer(), "dagvora_run", goal="x", repo=str(repo), backend="codex-cli"
    )
    assert "codex-cli backend is not installed" in payload["error"]["message"]
    assert not (repo / ".dagvora").exists()


def test_arguments_split_a_command_line() -> None:
    options = {"db_path": "x", "run_id": "r", "repo": "."}
    split = ResumeArguments(verify_command="sh -c 'exit 0'", **options)
    assert split.verify_command == ["sh", "-c", "exit 0"]
    listed = ResumeArguments(verify_command=["a b", "c"], **options)
    assert listed.verify_command == ["a b", "c"]
    assert PlanArguments(goal="x", repo=".").timeout_s == 300


# command line


def test_print_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert mcp_server.main(["--print-config"]) == 0
    output = capsys.readouterr().out
    for name in ("Claude Code", "Codex", "Blob"):
        assert f"# {name}" in output
    assert "claude mcp add-json --scope user dagvora" in output

    # the codex part is valid toml, up to the next comment
    toml = output[output.index("[mcp_servers.dagvora]") :].split("\n\n")[0]
    codex = tomllib.loads(toml)["mcp_servers"]["dagvora"]
    # the default of a minute would end every real run
    assert codex["tool_timeout_sec"] >= 3600
    assert Path(codex["command"]).is_absolute()


def _spawn(cwd: Path, **env: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "dagvora.mcp_server"],
        cwd=cwd,
        env={**os.environ, **env},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _read_soon(descriptor: int) -> bytes:
    readable, _, _ = select.select([descriptor], [], [], 30)
    assert readable, "nothing to read after 30 seconds"
    return os.read(descriptor, 100)


def test_main_serves_until_stdin_ends(tmp_path: Path) -> None:
    process = _spawn(tmp_path)
    request = json.dumps(_message("ping")).encode() + b"\n"
    output, errors = process.communicate(request, timeout=30)
    assert json.loads(output) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert errors == b""
    assert process.returncode == 0


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_stops_the_server_and_its_workers(
    tmp_path: Path, repo: Path, signum: signal.Signals
) -> None:
    # a worker keeps the fifo open for as long as it lives
    fifo, binaries = tmp_path / "fifo", tmp_path / "bin"
    os.mkfifo(fifo)
    # non-blocking, so opening it does not wait for the worker
    worker = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    binaries.mkdir()
    plan = {"tasks": [{"id": "a", "title": "Do a"}]}
    envelope = json.dumps({"type": "result", "structured_output": plan})
    claude = binaries / "claude"
    claude.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f"*--json-schema*) echo '{envelope}' ;;\n"
        f"*) exec 3>'{fifo}'; echo ready >&3; exec sleep 60 ;;\n"
        "esac\n"
    )
    claude.chmod(0o755)

    process = _spawn(tmp_path, PATH=f"{binaries}{os.pathsep}{os.environ['PATH']}")
    try:
        assert process.stdin is not None
        message = _call_message("dagvora_run", goal="x", repo=str(repo))
        process.stdin.write(json.dumps(message).encode() + b"\n")
        process.stdin.flush()
        assert _read_soon(worker) == b"ready\n"
        process.send_signal(signum)
        # the end of the fifo, which comes only once the worker is dead
        assert _read_soon(worker) == b""
        # stdin is still open, so the server is not just at the end of its input
        assert process.wait(timeout=30) == 0
        assert process.stdout is not None and process.stdout.read() == b""
        assert process.stderr is not None
        assert b"stopped by a signal" in process.stderr.read()
    finally:
        os.close(worker)
        process.kill()
        process.communicate()

    with SQLiteEventStore(repo / ".dagvora" / "runs.db") as store:
        (run_id,) = store.list_runs()
        assert not isinstance(store.load(run_id)[-1], RunFinishedEvent)


def test_warnings_go_to_stderr(tmp_path: Path) -> None:
    script = (
        "import logging, sys\n"
        "from dagvora import mcp_server\n"
        "class Noisy(mcp_server.DagvoraMCPServer):\n"
        "    async def handle_line(self, line):\n"
        "        print('stray')\n"
        "        logging.getLogger('dagvora.x').warning('odd')\n"
        "        return await super().handle_line(line)\n"
        "mcp_server.DagvoraMCPServer = Noisy\n"
        "sys.exit(mcp_server.main([]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        input=json.dumps(_message("ping")).encode() + b"\n",
        capture_output=True,
        timeout=30,
    )
    assert json.loads(result.stdout)["result"] == {}
    assert b"stray" in result.stderr
    assert b"WARNING: odd" in result.stderr
    assert logging.getLogger("dagvora").handlers == []
