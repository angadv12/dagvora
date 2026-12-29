import asyncio
import io
import json
import logging
import os
import re
import select
import signal
import socket
import subprocess
import sys
import tomllib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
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
from dagvora.mcp_http import _LONG_TOOLS, StreamableHTTPServer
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
_SECRET = "s3cret-Token_0123456789~+/="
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
_VERSIONS = ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]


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


@pytest.mark.parametrize("version", ["1900-01-01", "2099-01-01", "2025-06-17", ""])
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
        # what codex asks for
        ("2025-06-18", "2025-06-18"),
        # may not be offered a version that it cannot speak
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
            command=sys.executable,
            args=["-m", "dagvora.mcp_server", "--stdio"],
            cwd=tmp_path,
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


@pytest.mark.parametrize(
    ("mode", "version"), [("auto", "2026-07-28"), ("legacy", "2025-11-25")]
)
def test_the_official_client_can_use_the_server_over_http(
    server: DagvoraMCPServer, repo: Path, mode: str, version: str
) -> None:
    pytest.importorskip("mcp.client.client", reason="needs the mcp package, 2 or later")
    from mcp import Client

    async def talk(port: int) -> None:
        url = f"http://127.0.0.1:{port}/mcp"
        async with Client(url, mode=mode, read_timeout_seconds=30) as client:
            assert client.protocol_version == version
            assert client.server_info.name == "dagvora"
            assert [tool.name for tool in (await client.list_tools()).tools] == _TOOLS
            # answered at once, and answered as a stream
            missing = {"db_path": str(repo / "no.db")}
            inspected = await client.call_tool("dagvora_inspect", missing)
            assert inspected.is_error
            assert "no.db" in inspected.content[0].text
            goal = {"goal": "x", "repo": str(repo)}
            ran = await client.call_tool("dagvora_run", goal)
            assert not ran.is_error
            assert ran.structured_content["status"] == "completed"

    _over_http(server, talk)


@pytest.mark.parametrize(
    ("mode", "version"), [("auto", "2026-07-28"), ("legacy", "2025-11-25")]
)
def test_the_official_client_can_present_a_token(
    server: DagvoraMCPServer, repo: Path, mode: str, version: str
) -> None:
    pytest.importorskip("mcp.client.client", reason="needs the mcp package, 2 or later")
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    async def talk(port: int) -> None:
        url = f"http://127.0.0.1:{port}/mcp"

        statuses = []

        async def note(response: Any) -> None:
            statuses.append(response.status_code)

        async def use(token: str) -> None:
            headers = {"Authorization": f"Bearer {token}"}
            hooks = {"response": [note]}
            async with (
                httpx2.AsyncClient(
                    headers=headers, event_hooks=hooks, timeout=30
                ) as http,
                Client(
                    streamable_http_client(url, http_client=http),
                    mode=mode,
                    read_timeout_seconds=30,
                ) as client,
            ):
                assert client.protocol_version == version
                tools = (await client.list_tools()).tools
                assert [tool.name for tool in tools] == _TOOLS
                goal = {"goal": "x", "repo": str(repo)}
                ran = await client.call_tool("dagvora_run", goal)
                assert ran.structured_content["status"] == "completed"

        await use(_SECRET)
        assert 401 not in statuses
        statuses.clear()
        with pytest.raises(ExceptionGroup):
            await use("wrong")
        assert set(statuses) == {401}

    _over_http(server, talk, auth_token=_SECRET)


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


# streamable http


@dataclass
class _Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def json(self) -> Any:
        assert self.headers["content-type"] == "application/json"
        return json.loads(self.body)

    @property
    def event(self) -> Any:
        # the one message of a stream, which comes last
        assert self.headers["content-type"] == "text/event-stream"
        *comments, data, end = self.body.replace(b"\r\n", b"\n").split(b"\n")[:-1]
        assert end == b""
        assert set(comments) <= {b":"}
        assert data.startswith(b"data: ")
        return json.loads(data[6:])


def _over_http(
    server: DagvoraMCPServer,
    talk: Callable[[int], Awaitable[None]],
    **options: Any,
) -> None:
    async def run() -> None:
        async with StreamableHTTPServer(server, port=0, **options) as http:
            await asyncio.wait_for(talk(http.bound_port), 30)

    asyncio.run(run())


def _http_request(
    message: Any = b"", method: str = "POST", path: str = "/mcp", **headers: str | None
) -> bytes:
    # a header given as none is left out
    body = message if isinstance(message, bytes) else json.dumps(message).encode()
    fields: dict[str, str | None] = {
        "Host": "127.0.0.1",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(body)),
        **{name.replace("_", "-"): value for name, value in headers.items()},
    }
    lines = [f"{name}: {value}" for name, value in fields.items() if value is not None]
    head = "\r\n".join([f"{method} {path} HTTP/1.1", *lines])
    return head.encode() + b"\r\n\r\n" + body


async def _connect(port: int, data: bytes) -> tuple[Any, Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(data)
    await writer.drain()
    return reader, writer


def _parse_reply(data: bytes) -> _Reply:
    head, _, body = data.partition(b"\r\n\r\n")
    status, *lines = head.decode().split("\r\n")
    headers = {
        name.lower(): value for name, value in (line.split(": ", 1) for line in lines)
    }
    # there is no next request on the connection
    assert headers["connection"] == "close"
    if "content-length" in headers and body:
        assert int(headers["content-length"]) == len(body)
    return _Reply(int(status.split()[1]), headers, body)


async def _exchange(port: int, data: bytes) -> _Reply:
    reader, writer = await _connect(port, data)
    reply = _parse_reply(await reader.read())
    writer.close()
    return reply


async def _post(port: int, message: Any, **headers: str | None) -> _Reply:
    return await _exchange(port, _http_request(message, **headers))


def _ask_http(server: DagvoraMCPServer, data: bytes, **options: Any) -> _Reply:
    replies = []

    async def talk(port: int) -> None:
        replies.append(await _exchange(port, data))

    _over_http(server, talk, **options)
    return replies[0]


def _modern_headers(message: dict[str, Any]) -> dict[str, str]:
    headers = {
        "MCP_Protocol_Version": "2026-07-28",
        "Mcp_Method": message["method"],
        "Accept": "application/json, text/event-stream",
    }
    if "name" in message["params"]:
        headers["Mcp_Name"] = message["params"]["name"]
    return headers


class _Hold:
    # work that lasts until it is released or cancelled
    def __init__(self) -> None:
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.stopped = asyncio.Event()

    async def __call__(self, path: Path, start: int) -> None:
        self.started.set()
        try:
            await self.release.wait()
        finally:
            self.stopped.set()


def test_health(server: DagvoraMCPServer) -> None:
    reply = _ask_http(server, _http_request(method="GET", path="/health"), path="x/y")
    assert reply.status == 200
    assert reply.json == {
        "status": "ok",
        "server": "dagvora",
        "version": "0.1.0",
        "endpoint": "/x/y",
    }
    head = _ask_http(server, _http_request(method="HEAD", path="/health"))
    assert (head.status, head.body) == (200, b"")
    refused = _ask_http(server, _http_request(path="/health"))
    assert (refused.status, refused.headers["allow"]) == (405, "GET, HEAD")


@pytest.mark.parametrize("method", ["GET", "DELETE", "PUT", "OPTIONS"])
def test_the_endpoint_takes_only_posts(server: DagvoraMCPServer, method: str) -> None:
    reply = _ask_http(server, _http_request(method=method))
    assert (reply.status, reply.headers["allow"]) == (405, "POST")


@pytest.mark.parametrize("path", ["/", "/mcp/", "/other", "//mcp"])
def test_an_unknown_path_is_not_found(server: DagvoraMCPServer, path: str) -> None:
    assert _ask_http(server, _http_request(_message("ping"), path=path)).status == 404


@pytest.mark.parametrize("path", ["/mcp?a=1", "http://127.0.0.1/mcp"])
def test_other_forms_of_the_target_are_understood(
    server: DagvoraMCPServer, path: str
) -> None:
    assert _ask_http(server, _http_request(_message("ping"), path=path)).status == 200


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("https://evil.example", 403),
        ("null", 403),
        ("", 403),
        ("http://localhost.evil.example", 403),
        ("http://localhost:3000@evil.example", 403),
        ("http://127.0.0.1.evil.example", 403),
        ("http://localhost:3000", 200),
        ("http://127.0.0.1", 200),
        ("http://[::1]:8080", 200),
        ("https://app.example", 200),
        ("https://app.example:444", 403),
    ],
)
def test_foreign_origins_are_refused(
    server: DagvoraMCPServer, origin: str, status: int
) -> None:
    for request in (
        _http_request(_message("ping"), Origin=origin),
        _http_request(method="GET", path="/health", Origin=origin),
    ):
        reply = _ask_http(server, request, allowed_origins=["https://App.example/"])
        assert reply.status == status
        if status == 403:
            assert reply.json["error"]["code"] == -32600
            assert "id" not in reply.json


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("evil.example", 403),
        ("127.0.0.1.evil.example:80", 403),
        ("localhost, evil.example", 403),
        ("0.0.0.0", 403),
        ("", 403),
        (None, 400),
        ("LOCALHOST:1", 200),
        ("[::1]:8766", 200),
    ],
)
def test_foreign_hosts_are_refused(
    server: DagvoraMCPServer, host: str | None, status: int
) -> None:
    reply = _ask_http(server, _http_request(_message("ping"), Host=host))
    assert reply.status == status


def test_any_host_may_be_named_when_not_bound_to_loopback(
    server: DagvoraMCPServer,
) -> None:
    request = _http_request(_message("ping"), Host="box.example:8766")
    assert _ask_http(server, request, host="0.0.0.0").status == 200


@pytest.mark.parametrize(
    "allowed",
    ["box.example.ts.net", "BOX.example.ts.net:10000", " box.example.ts.net "],
)
@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("box.example.ts.net", 200),
        ("box.example.ts.net:443", 200),
        ("Box.Example.ts.net:8443", 200),
        ("127.0.0.1:8766", 200),
        ("localhost", 200),
        ("evil.example", 403),
        ("box.example.ts.net.evil.example", 403),
        ("evil.box.example.ts.net", 403),
        ("box.example.ts.net, evil.example", 403),
        ("box.example.ts.net:x", 403),
        ("", 403),
    ],
)
def test_the_host_of_a_proxy_can_be_allowed(
    server: DagvoraMCPServer, allowed: str, host: str, status: int
) -> None:
    for request in (
        _http_request(_message("ping"), Host=host),
        _http_request(method="GET", path="/health", Host=host),
    ):
        reply = _ask_http(server, request, allowed_hosts=[allowed])
        assert reply.status == status


def test_an_allowlist_also_counts_when_not_bound_to_loopback(
    server: DagvoraMCPServer,
) -> None:
    options = {"host": "0.0.0.0", "allowed_hosts": ["box.example"]}
    for host, status in (("box.example:1", 200), ("other.example", 403)):
        request = _http_request(_message("ping"), Host=host)
        assert _ask_http(server, request, **options).status == status


@pytest.mark.parametrize("host", ["", "https://box.example", "a b", "a/b", "u@box"])
def test_only_a_host_name_can_be_allowed(server: DagvoraMCPServer, host: str) -> None:
    with pytest.raises(ValueError, match="not a host name"):
        StreamableHTTPServer(server, allowed_hosts=[host])


# authentication


def _assert_unauthorized(reply: _Reply) -> None:
    assert reply.status == 401
    assert reply.headers["www-authenticate"] == 'Bearer realm="dagvora"'
    assert reply.json == {
        "jsonrpc": "2.0",
        "error": {"code": -32001, "message": "Unauthorized"},
    }


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Bearer wrong",
        f"Basic {_SECRET}",
        _SECRET,
        f"Bearer{_SECRET}",
        f"Bearer {_SECRET}x",
        f"Bearer {_SECRET[:-1]}",
        f"Bearer {_SECRET.lower()}",
        f'Bearer "{_SECRET}"',
        f"Bearer {_SECRET}, Bearer {_SECRET}",
        "Bearer t\u00f6ken",
    ],
)
def test_a_request_without_the_token_is_unauthorized(
    server: DagvoraMCPServer, authorization: str | None
) -> None:
    request = _http_request(_message("ping"), Authorization=authorization)
    _assert_unauthorized(_ask_http(server, request, auth_token=_SECRET))


@pytest.mark.parametrize("method", ["GET", "DELETE", "PUT", "OPTIONS"])
def test_every_method_needs_the_token(server: DagvoraMCPServer, method: str) -> None:
    refused = _ask_http(server, _http_request(method=method), auth_token=_SECRET)
    _assert_unauthorized(refused)
    request = _http_request(method=method, Authorization=f"Bearer {_SECRET}")
    assert _ask_http(server, request, auth_token=_SECRET).status == 405


@pytest.mark.parametrize("scheme", ["Bearer ", "bearer ", "BEARER ", "Bearer  "])
def test_the_scheme_may_be_written_in_any_case(
    server: DagvoraMCPServer, scheme: str
) -> None:
    request = _http_request(_message("ping"), Authorization=f"{scheme}{_SECRET}")
    assert _ask_http(server, request, auth_token=_SECRET).status == 200


def test_the_token_opens_every_method(server: DagvoraMCPServer, repo: Path) -> None:
    async def talk(port: int) -> None:
        async def ask(message: dict[str, Any]) -> _Reply:
            headers = _modern_headers(message)
            _assert_unauthorized(await _post(port, message, **headers))
            token = f"Bearer {_SECRET}"
            return await _post(port, message, **headers, Authorization=token)

        discovered = await ask(_modern(_message("server/discover")))
        assert discovered.status == 200
        _assert_discovered(discovered.json["result"])
        listed = await ask(_modern(_message("tools/list")))
        assert listed.status == 200
        assert [tool["name"] for tool in listed.json["result"]["tools"]] == _TOOLS
        call = _call_message("dagvora_plan", goal="x", repo=str(repo))
        planned = await ask(_modern(call))
        assert planned.status == 200
        payload, is_error = _tool_result(planned.event)
        assert not is_error
        # only the authorized call has done anything
        with SQLiteEventStore(Path(payload["db_path"])) as store:
            assert len(store.list_runs()) == 1

        notification = _message("notifications/initialized")
        del notification["id"]
        assert (await ask(_modern(notification))).status == 202

    _over_http(server, talk, auth_token=_SECRET)


def test_health_needs_no_token(server: DagvoraMCPServer) -> None:
    request = _http_request(method="GET", path="/health")
    reply = _ask_http(server, request, auth_token=_SECRET)
    assert (reply.status, reply.json["status"]) == (200, "ok")


@pytest.mark.parametrize(
    "header", [{"Host": "evil.example"}, {"Origin": "https://evil.example"}]
)
def test_the_token_does_not_excuse_a_foreign_sender(
    server: DagvoraMCPServer, header: dict[str, str]
) -> None:
    for token in (None, f"Bearer {_SECRET}"):
        request = _http_request(_message("ping"), Authorization=token, **header)
        assert _ask_http(server, request, auth_token=_SECRET).status == 403


def test_a_body_is_not_awaited_without_the_token(server: DagvoraMCPServer) -> None:
    # it announces a body that never comes
    request = _http_request(Content_Length="1000")
    _assert_unauthorized(_ask_http(server, request, auth_token=_SECRET))


@pytest.mark.parametrize("token", ["", " ", "a b", "a\n", "t\u00f6ken"])
def test_a_token_that_cannot_be_presented_is_refused(
    server: DagvoraMCPServer, token: str
) -> None:
    with pytest.raises(ValueError, match="the bearer token"):
        StreamableHTTPServer(server, auth_token=token)


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Content_Type": "text/plain"}, 415),
        ({"Content_Type": None}, 415),
        ({"Content_Type": "application/json; charset=utf-8"}, 200),
        ({"Accept": "text/html"}, 406),
        ({"Accept": "application/json;q=0"}, 406),
        ({"Accept": None}, 200),
        ({"Accept": "text/html, */*;q=0.1"}, 200),
        ({"Accept": "text/event-stream"}, 200),
    ],
)
def test_media_types_are_checked(
    server: DagvoraMCPServer, headers: dict[str, str | None], status: int
) -> None:
    reply = _ask_http(server, _http_request(_message("ping"), **headers))
    assert reply.status == status


@pytest.mark.parametrize("body", [b"{not json", b"", b"\xff\xfe", b"[" * 100_000])
def test_an_unreadable_body_is_a_parse_error(
    server: DagvoraMCPServer, body: bytes
) -> None:
    reply = _ask_http(server, _http_request(body))
    assert reply.status == 400
    assert reply.json["error"]["code"] == -32700
    assert reply.json["id"] is None


def _chunked(*chunks: bytes, end: bytes = b"0\r\n\r\n") -> bytes:
    head = _http_request(Content_Length=None, Transfer_Encoding="chunked")
    return head + b"".join(b"%x;x=1\r\n%b\r\n" % (len(c), c) for c in chunks) + end


def test_a_chunked_body_is_put_together(server: DagvoraMCPServer) -> None:
    body = json.dumps(_message("ping", "é")).encode()
    for end in (b"0\r\n\r\n", b"0\r\nTrailer: x\r\n\r\n"):
        reply = _ask_http(server, _chunked(body[:7], body[7:], end=end))
        assert (reply.status, reply.json["id"]) == (200, "é")


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"hello\r\n\r\n", 400),
        (b"POST /mcp HTTP/2.0\r\n\r\n", 400),
        (b"POST /mcp HTTP/1.1\r\nHost : localhost\r\n\r\n", 400),
        (b"POST /mcp HTTP/1.1\r\nHost: localhost\r\n folded\r\n\r\n", 400),
        (b"POST /mcp HTTP/1.1\r\nX: " + b"x" * 70_000 + b"\r\n\r\n", 431),
        (_http_request(Content_Length="-1"), 400),
        (_http_request(Content_Length="2, 2"), 400),
        (_http_request(b"{}", Transfer_Encoding="chunked"), 400),
        (_http_request(Content_Length=None, Transfer_Encoding="gzip"), 501),
        (_chunked(end=b"-5\r\n\r\n"), 400),
        (_chunked(end=b"2\r\n{}xx0\r\n\r\n"), 400),
        # larger than allowed, whether or not it says so first
        (_http_request(b"x" * 101), 413),
        (_chunked(b"x" * 60, b"x" * 60), 413),
        # these never arrive in full
        (b"POST /mcp HT", 408),
        (_http_request(Content_Length="50"), 408),
    ],
)
def test_broken_requests_are_refused(
    server: DagvoraMCPServer, data: bytes, status: int
) -> None:
    reply = _ask_http(server, data, max_body_bytes=100, request_timeout_s=0.1)
    assert reply.status == status
    assert "id" not in reply.json


def test_a_refused_upload_still_gets_to_read_why(server: DagvoraMCPServer) -> None:
    # more than fits in the buffers of the connection, so it is still being sent when
    # the server has made up its mind
    reply = _ask_http(server, _http_request(b"x" * 20_000_000))
    assert reply.status == 413


def test_a_client_may_ask_before_it_sends_the_body(server: DagvoraMCPServer) -> None:
    head, _, body = _http_request(_message("ping"), Expect="100-continue").partition(
        b"\r\n\r\n"
    )

    async def talk(port: int) -> None:
        reader, writer = await _connect(port, head + b"\r\n\r\n")
        interim = await reader.readuntil(b"\r\n\r\n")
        assert interim == b"HTTP/1.1 100 Continue\r\n\r\n"
        writer.write(body)
        assert _parse_reply(await reader.read()).status == 200
        writer.close()

    _over_http(server, talk)


@pytest.mark.parametrize("version", ["2025-11-25", "2099-01-01"])
def test_a_version_header_must_match_the_message(
    server: DagvoraMCPServer, version: str
) -> None:
    message = _modern(_message("tools/list", 5))
    reply = _ask_http(server, _http_request(message, mcp_protocol_version=version))
    assert (reply.status, reply.json["id"]) == (400, 5)
    assert reply.json["error"]["code"] == -32020
    assert "MCP-Protocol-Version" in reply.json["error"]["message"]


@pytest.mark.parametrize("in_body", [False, True])
def test_an_unsupported_version_is_refused_over_http(
    server: DagvoraMCPServer, in_body: bool
) -> None:
    message = _message("tools/list")
    request = (
        _http_request(_modern(message, "2099-01-01"))
        if in_body
        else _http_request(message, MCP_Protocol_Version="2099-01-01")
    )
    reply = _ask_http(server, request)
    assert reply.status == 400
    assert reply.json == {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {"supported": _VERSIONS, "requested": "2099-01-01"},
        },
    }


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Mcp_Method": "tools/list"}, 400),
        ({"Mcp_Name": "dagvora_run"}, 400),
        ({"Mcp_Name": "=?base64?!?="}, 400),
        ({"Mcp_Method": "tools/call", "Mcp_Name": "dagvora_inspect"}, 200),
        ({"Mcp_Name": "=?base64?ZGFndm9yYV9pbnNwZWN0?="}, 200),
    ],
)
def test_mirrored_headers_must_match_the_message(
    server: DagvoraMCPServer, headers: dict[str, str], status: int
) -> None:
    message = _modern(_call_message("dagvora_inspect", db_path="/no.db"))
    reply = _ask_http(server, _http_request(message, **headers))
    assert reply.status == status
    if status == 400:
        assert reply.json["error"]["code"] == -32020


@pytest.mark.parametrize("params", [{}, {"params": None}, {"params": {"_meta": {}}}])
def test_the_version_header_alone_makes_a_request_modern(
    server: DagvoraMCPServer, params: dict[str, Any]
) -> None:
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", **params}
    request = _http_request(message, MCP_Protocol_Version="2026-07-28")
    result = _ask_http(server, request).json["result"]
    assert result["resultType"] == "complete"
    assert result["_meta"] == _SERVER_INFO


@pytest.mark.parametrize(
    ("version", "status"), [("2026-07-28", 404), (None, 404), ("2025-06-18", 200)]
)
def test_an_unknown_method_over_http(
    server: DagvoraMCPServer, version: str | None, status: int
) -> None:
    # a legacy client would take 404 for the end of its session
    request = _http_request(_message("resources/list"), MCP_Protocol_Version=version)
    reply = _ask_http(server, request)
    assert (reply.status, reply.json["error"]["code"]) == (status, -32601)


@pytest.mark.parametrize(
    ("message", "headers", "status"),
    [
        ({"jsonrpc": "2.0", "method": "notifications/initialized"}, {}, 202),
        ({"jsonrpc": "2.0", "id": 5, "result": {}}, {}, 202),
        ([{"jsonrpc": "2.0", "method": "notifications/initialized"}], {}, 202),
        (
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"MCP_Protocol_Version": "2099-01-01"},
            400,
        ),
        ({"jsonrpc": "2.0", "id": 1}, {}, 400),
        (7, {}, 400),
        ([_message("ping")], {"MCP_Protocol_Version": "2026-07-28"}, 400),
        ([_message("ping")], {"MCP_Protocol_Version": "2025-03-26"}, 200),
        (_modern(_message("ping"), 7), {}, 400),
    ],
)
def test_messages_that_are_no_single_request(
    server: DagvoraMCPServer, message: Any, headers: dict[str, str], status: int
) -> None:
    reply = _ask_http(server, _http_request(message, **headers))
    assert reply.status == status
    if status == 202:
        assert reply.body == b""


def test_modern_calls_over_http(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    async def talk(port: int) -> None:
        async def ask(message: dict[str, Any]) -> _Reply:
            reply = await _post(port, _modern(message), **_modern_headers(message))
            assert reply.status == 200
            assert "mcp-session-id" not in reply.headers
            return reply

        async def call(name: str, **arguments: Any) -> dict[str, Any]:
            reply = await ask(_call_message(name, **arguments))
            response = reply.event if name in _LONG_TOOLS else reply.json
            assert response["result"]["resultType"] == "complete"
            payload, is_error = _tool_result(response)
            assert not is_error, payload
            return payload

        _assert_discovered((await ask(_message("server/discover"))).json["result"])
        listed = (await ask(_message("tools/list"))).json["result"]["tools"]
        assert [tool["name"] for tool in listed] == _TOOLS

        planned = await call("dagvora_plan", goal="Build é ✓", repo=str(repo))
        assert factory.starts == []
        seen = await call("dagvora_inspect", **_run_keys(planned))
        assert seen["status"] == "planned"
        ran = await call("dagvora_run", goal="x", repo=str(repo), merge_branch="main")
        assert ran["status"] == "completed"
        assert {"a.txt", "b.txt", "c.txt"} <= _files(repo, "main")

    _over_http(server, talk)


def test_legacy_calls_over_http(server: DagvoraMCPServer, repo: Path) -> None:
    async def talk(port: int) -> None:
        asked = _message("initialize", 0, protocolVersion="2025-06-18")
        opened = await _post(port, asked)
        assert opened.json["result"]["protocolVersion"] == "2025-06-18"
        initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        inspect = _call_message("dagvora_inspect", 2, db_path=str(repo / "no.db"))
        run = _call_message("dagvora_run", 3, goal="x", repo=str(repo))
        # neither the version nor the session has to be repeated, nor known
        for headers in (
            {},
            {"MCP_Protocol_Version": "2025-06-18"},
            {"Mcp_Session_Id": opened.headers["mcp-session-id"]},
            {"Mcp_Session_Id": "from-before-a-restart"},
        ):
            accepted = await _post(port, initialized, **headers)
            assert (accepted.status, accepted.body) == (202, b"")
            listed = (await _post(port, _message("tools/list"), **headers)).json
            assert listed["result"].keys() == {"tools"}
            assert _tool_result((await _post(port, inspect, **headers)).json)[1]
        ran = await _post(port, run)
        assert _tool_result(ran.json)[0]["status"] == "completed"

    _over_http(server, talk)


def test_every_streamed_tool_exists() -> None:
    assert set(_TOOLS) > _LONG_TOOLS


def test_a_long_call_is_streamed_and_kept_alive(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    async def talk(port: int) -> None:
        hold = factory.work["a"] = _Hold()
        message = _modern(_call_message("dagvora_run", 7, goal="x", repo=str(repo)))
        reader, writer = await _connect(
            port, _http_request(message, **_modern_headers(message))
        )
        head = await reader.readuntil(b"\r\n\r\n")
        # nothing has finished yet, so these came while the call was running
        comments = await reader.readexactly(9)
        assert comments == b":\r\n" * 3
        await hold.started.wait()

        # other clients are served meanwhile, also with the same request id
        db_path = str(repo / ".dagvora" / "runs.db")
        inspect = _call_message("dagvora_inspect", 7, db_path=db_path)
        (run,) = _tool_result((await _post(port, inspect)).json)[0]["runs"]
        assert run["status"] == "running"

        hold.release.set()
        reply = _parse_reply(head + comments + await reader.read())
        writer.close()
        assert reply.status == 200
        assert reply.headers["cache-control"] == "no-cache"
        assert reply.headers["x-accel-buffering"] == "no"
        assert reply.event["id"] == 7
        assert _tool_result(reply.event)[0]["status"] == "completed"

    _over_http(server, talk, keep_alive_s=0.02)


@pytest.mark.parametrize("accept", ["application/json", "*/*"])
def test_a_long_call_is_not_streamed_unless_asked_for(
    server: DagvoraMCPServer, repo: Path, accept: str
) -> None:
    message = _call_message("dagvora_plan", goal="x", repo=str(repo))
    reply = _ask_http(server, _http_request(message, Accept=accept), keep_alive_s=0.001)
    assert _tool_result(reply.json)[0]["applied"]


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
def test_hanging_up_cancels_the_run_which_can_be_resumed(
    server: DagvoraMCPServer,
    factory: _Factory,
    repo: Path,
    caplog: pytest.LogCaptureFixture,
    accept: str,
) -> None:
    async def talk(port: int) -> None:
        hold = factory.work["b"] = _Hold()
        run = _call_message("dagvora_run", goal="x", repo=str(repo), concurrency=1)
        _, writer = await _connect(port, _http_request(run, Accept=accept))
        await hold.started.wait()
        writer.close()
        await hold.stopped.wait()
        assert not hold.release.is_set()
        del factory.work["b"]

        db_path = str(repo / ".dagvora" / "runs.db")
        while True:
            inspect = _call_message("dagvora_inspect", db_path=db_path)
            (run,) = _tool_result((await _post(port, inspect)).json)[0]["runs"]
            # the worker has stopped, but its worktree may still be being removed
            if run["status"] != "running":
                break
        assert run["status"] == "unfinished"
        keys = {"db_path": db_path, "run_id": run["run_id"]}
        resume = _call_message("dagvora_resume", **keys, repo=str(repo))
        resumed = _tool_result((await _post(port, resume)).json)[0]
        assert resumed["status"] == "completed"

    _over_http(server, talk)
    assert factory.starts == ["a", "b", "b", "c"]
    assert "a client hung up" in caplog.text
    assert "exception" not in caplog.text


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
def test_a_legacy_client_cancels_only_its_own_call(
    server: DagvoraMCPServer, factory: _Factory, repo: Path, accept: str
) -> None:
    async def talk(port: int) -> None:
        hold = factory.work["a"] = _Hold()
        opened = await _post(port, _message("initialize", 0))
        session = {"Mcp_Session_Id": opened.headers["mcp-session-id"]}
        run = _call_message("dagvora_run", 7, goal="x", repo=str(repo))
        running = asyncio.create_task(_post(port, run, Accept=accept, **session))
        await hold.started.wait()

        cancel = {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 7},
        }
        other = (await _post(port, _message("initialize", 0))).headers["mcp-session-id"]
        for headers in ({}, {"Mcp_Session_Id": other}):
            assert (await _post(port, cancel, **headers)).status == 202
            assert (await _post(port, _message("ping", 7), **headers)).status == 200
            assert not hold.stopped.is_set()

        assert (await _post(port, cancel, **session)).status == 202
        reply = await running
        assert hold.stopped.is_set()
        assert reply.body == b""

    _over_http(server, talk)


def test_closing_the_server_cancels_calls_and_frees_the_port(
    server: DagvoraMCPServer, factory: _Factory, repo: Path
) -> None:
    async def run() -> None:
        hold = factory.work["a"] = _Hold()
        http = StreamableHTTPServer(server, port=0)
        with pytest.raises(RuntimeError, match="not running"):
            _ = http.bound_port
        await http.start()
        port = http.bound_port
        assert http.url == f"http://127.0.0.1:{port}/mcp"
        message = _call_message("dagvora_run", goal="x", repo=str(repo))
        # the writers are kept, because losing one closes its connection
        running, running_writer = await _connect(
            port, _http_request(message, Accept="text/event-stream")
        )
        # one that has sent nothing must not hold up the end either
        idle, idle_writer = await _connect(port, b"")
        await hold.started.wait()
        await http.close()
        assert hold.stopped.is_set()
        assert b"data:" not in await running.read()
        assert await idle.read() == b""
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", port)
        # closing twice is harmless
        await http.close()
        running_writer.close()
        idle_writer.close()

    asyncio.run(asyncio.wait_for(run(), 30))
    with SQLiteEventStore(repo / ".dagvora" / "runs.db") as store:
        (run_id,) = store.list_runs()
        assert not isinstance(store.load(run_id)[-1], RunFinishedEvent)


def test_a_port_check_is_not_an_error(
    server: DagvoraMCPServer, caplog: pytest.LogCaptureFixture
) -> None:
    async def talk(port: int) -> None:
        reader, writer = await _connect(port, b"")
        writer.write_eof()
        assert await reader.read() == b""
        writer.close()
        assert (await _post(port, _message("ping"))).status == 200

    _over_http(server, talk)
    assert caplog.text == ""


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


def test_print_config_for_stdio(capsys: pytest.CaptureFixture[str]) -> None:
    assert mcp_server.main(["--stdio", "--print-config"]) == 0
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
    # without it, the client would start an http server and wait forever
    assert codex["args"][-1] == "--stdio"
    assert output.count('"--stdio"') == 4


def _http_config(
    capsys: pytest.CaptureFixture[str], *flags: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    assert mcp_server.main(["--print-config", *flags]) == 0
    output = capsys.readouterr().out
    toml = output[output.index("[mcp_servers.dagvora]") :].split("\n\n")[0]
    plugin = output[output.index("# .mcp.json\n") + 12 :].split("\n\n")[0]
    return (
        output,
        tomllib.loads(toml)["mcp_servers"]["dagvora"],
        json.loads(plugin)["mcpServers"]["dagvora"],
    )


def test_print_config_describes_http(capsys: pytest.CaptureFixture[str]) -> None:
    output, codex, plugin = _http_config(capsys)
    url = "http://127.0.0.1:8766/mcp"
    for name in ("Claude Code", "Codex", "Blob"):
        assert f"# {name}" in output
    assert f"claude mcp add --transport http --scope user dagvora {url}\n" in output
    assert codex == {"url": url, "tool_timeout_sec": 7200}
    # without a type, claude code ignores the entry
    assert plugin == {"type": "http", "url": url, "timeout": 7_200_000}
    assert f"add-json --scope user dagvora '{json.dumps(plugin)}'\n" in output
    assert "dagvora-mcp --stdio --print-config" in output


def test_print_config_repeats_the_flags(capsys: pytest.CaptureFixture[str]) -> None:
    flags = ["--host", "0.0.0.0", "--port", "9000", "--path", "/x"]
    output, codex, plugin = _http_config(capsys, *flags)
    # a client cannot connect to a wildcard
    assert codex["url"] == plugin["url"] == "http://127.0.0.1:9000/x"
    assert f" {' '.join(flags)}\n" in output


def test_print_config_for_a_public_url(capsys: pytest.CaptureFixture[str]) -> None:
    url = "https://example.ts.net/mcp"
    output, codex, plugin = _http_config(capsys, "--public-url", url)
    header = "Authorization: Bearer ${DAGVORA_MCP_TOKEN}"
    assert codex["url"] == plugin["url"] == url
    assert codex["bearer_token_env_var"] == "DAGVORA_MCP_TOKEN"
    assert plugin["headers"] == dict([header.split(": ")])
    assert f"add-json --scope user dagvora '{json.dumps(plugin)}'\n" in output
    assert f"dagvora {url} --header '{header}'\n" in output
    assert "Authorization: Bearer <your-token>" in output
    # the server that it says to start is one that this url reaches, and is protected
    serve = " --allow-host example.ts.net --auth-token-env DAGVORA_MCP_TOKEN\n"
    assert serve in output


@pytest.mark.parametrize(
    ("flags", "url"),
    [
        (["https://example.ts.net:8443/"], "https://example.ts.net:8443/mcp"),
        (["https://example.ts.net", "--path", "/x"], "https://example.ts.net/x"),
        (["https://example.ts.net/a/b"], "https://example.ts.net/a/b"),
    ],
)
def test_a_public_url_may_leave_out_the_path(
    capsys: pytest.CaptureFixture[str], flags: list[str], url: str
) -> None:
    _, codex, plugin = _http_config(capsys, "--public-url", *flags)
    assert codex["url"] == plugin["url"] == url


@pytest.mark.parametrize("public", [[], ["--public-url", "https://example.ts.net/mcp"]])
@pytest.mark.parametrize("source", ["env", "file"])
def test_print_config_never_shows_the_token(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: str,
    public: list[str],
) -> None:
    file = tmp_path / "mcp.token"
    file.write_text(_SECRET)
    monkeypatch.setenv("MY_TOKEN", _SECRET)
    variable = {"env": "MY_TOKEN", "file": "DAGVORA_MCP_TOKEN"}[source]
    flags = [f"--auth-token-{source}", {"env": "MY_TOKEN", "file": str(file)}[source]]
    output, codex, plugin = _http_config(capsys, *flags, *public)
    assert _SECRET not in output
    assert plugin["headers"] == {"Authorization": f"Bearer ${{{variable}}}"}
    assert codex["bearer_token_env_var"] == variable
    assert f" {' '.join(flags)}\n" in output
    assert f"export {variable}=" in output


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--stdio", "--allow-host", "x"], "--allow-host cannot be used"),
        (["--stdio", "--auth-token-file", "x"], "--auth-token-file cannot be used"),
        (["--stdio", "--auth-token-env", "x"], "--auth-token-env cannot be used"),
        (["--allow-host", "https://x.example"], "not a host name"),
        (["--auth-token-file", "x", "--auth-token-env", "X"], "not allowed with"),
        (["--public-url", "https://x.example"], "only be used with --print-config"),
        (["--print-config", "--public-url", "x.example"], "not the url of a server"),
        (["--print-config", "--public-url", "ftp://x"], "not the url of a server"),
        (["--print-config", "--public-url", "https://u:p@x"], "not the url"),
        (["--stdio", "--port", "0"], "--port cannot be used with --stdio"),
        (["--stdio", "--allow-origin", "x"], "--allow-origin cannot be used"),
        (["--port", "65536"], "not a port"),
        (["--path", "/health"], "health check"),
        (["--path", "/a b"], "not a plain url path"),
    ],
)
def test_flags_that_make_no_sense(
    capsys: pytest.CaptureFixture[str], flags: list[str], message: str
) -> None:
    with pytest.raises(SystemExit):
        mcp_server.main(flags)
    assert message in capsys.readouterr().err


def test_main_serves_http_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served = []

    async def serve_http(self: Any, *address: Any, **options: Any) -> None:
        served.append((address, options["allowed_origins"]))
        assert options["auth_token"] is None

    monkeypatch.setattr(DagvoraMCPServer, "serve_http", serve_http)
    assert mcp_server.main([]) == 0
    assert capsys.readouterr().err == ""
    flags = ["--host", "0.0.0.0", "--port", "1", "--path", "x"]
    assert mcp_server.main([*flags, "--allow-origin", "a", "--allow-origin", "b"]) == 0
    assert served == [
        (("127.0.0.1", 8766, "/mcp"), ()),
        (("0.0.0.0", 1, "/x"), ["a", "b"]),
    ]


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    # the options of each server that main would have started
    calls: list[dict[str, Any]] = []

    async def serve_http(self: Any, *_: Any, **options: Any) -> None:
        calls.append(options)

    monkeypatch.setattr(DagvoraMCPServer, "serve_http", serve_http)
    return calls


def test_the_token_comes_from_a_file(
    served: list[dict[str, Any]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "mcp.token"
    file.write_text(f"  {_SECRET}\n")
    flags = ["--allow-host", "box.example:443", "--allow-host", "b.example"]
    assert mcp_server.main(["--auth-token-file", str(file), *flags]) == 0
    assert served[0]["auth_token"] == _SECRET
    assert served[0]["allowed_hosts"] == ["box.example", "b.example"]
    # with a token, being reachable is nothing to warn about
    assert capsys.readouterr().err == ""


def test_the_token_comes_from_the_environment(
    served: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_TOKEN", f"{_SECRET}\n")
    assert mcp_server.main(["--auth-token-env", "MY_TOKEN"]) == 0
    assert served[0]["auth_token"] == _SECRET
    # workers inherit the environment
    assert "MY_TOKEN" not in os.environ


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "cannot read the bearer token from"),
        (b"", "is empty"),
        (b" \n", "is empty"),
        (b"hush one\nhush two\n", "must be one line"),
        (b"\xff\xfe", "is not a text file"),
    ],
)
def test_a_bad_token_file_stops_the_start(
    served: list[dict[str, Any]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: bytes | None,
    message: str,
) -> None:
    file = tmp_path / "mcp.token"
    if content is not None:
        file.write_bytes(content)
    assert mcp_server.main(["--auth-token-file", str(file)]) == 1
    errors = capsys.readouterr().err
    assert message in errors and str(file) in errors
    assert "hush" not in errors
    assert served == []


@pytest.mark.parametrize(
    ("value", "message"), [(None, "is not set"), ("", "is empty"), (" ", "is empty")]
)
def test_a_bad_token_variable_stops_the_start(
    served: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str | None,
    message: str,
) -> None:
    monkeypatch.delenv("MY_TOKEN", raising=False)
    if value is not None:
        monkeypatch.setenv("MY_TOKEN", value)
    assert mcp_server.main(["--auth-token-env", "MY_TOKEN"]) == 1
    errors = capsys.readouterr().err
    assert message in errors and "MY_TOKEN" in errors
    assert served == []


def test_generate_token(capsys: pytest.CaptureFixture[str]) -> None:
    tokens = set()
    for _ in range(2):
        assert mcp_server.main(["--generate-token"]) == 0
        output = capsys.readouterr().out
        # 32 bytes as base64 without padding
        assert re.fullmatch(r"[A-Za-z0-9_-]{43}\n", output)
        tokens.add(output)
    assert len(tokens) == 2


@pytest.mark.parametrize(
    "flags", [["--allow-host", "box.example"], ["--host", "0.0.0.0"]]
)
def test_being_reachable_without_a_token_is_warned_about(
    served: list[dict[str, Any]], caplog: pytest.LogCaptureFixture, flags: list[str]
) -> None:
    assert mcp_server.main(flags) == 0
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert flags[1] in record.getMessage()
    assert "no authentication without --auth-token-file" in record.getMessage()


def test_a_protected_server_behind_a_proxy(tmp_path: Path) -> None:
    # as a whole, in a process of its own
    host = ["--port", "0", "--allow-host", "box.example.ts.net"]
    for flags, warned in (([], True), (["--auth-token-env", "MY_TOKEN"], False)):
        process = _spawn(tmp_path, *host, *flags, MY_TOKEN=_SECRET)
        try:
            assert process.stderr is not None
            line = process.stderr.readline().decode()
            assert ("WARNING: anyone who can reach box.example" in line) == warned
            if warned:
                line = process.stderr.readline().decode()
            url = re.search(r"http://127\.0\.0\.1:(\d+)/mcp", line)
            assert url is not None, line
            port = int(url[1])
            proxied = {"Host": "box.example.ts.net:443"}
            bare = asyncio.run(_post(port, _message("ping"), **proxied))
            assert bare.status == (200 if warned else 401)
            proxied["Authorization"] = f"Bearer {_SECRET}"
            assert asyncio.run(_post(port, _message("ping"), **proxied)).status == 200
        finally:
            process.terminate()
            _, errors = process.communicate(timeout=30)
        assert _SECRET.encode() not in errors


def test_a_taken_port_is_reported(
    server: DagvoraMCPServer, tmp_path: Path
) -> None:
    async def talk(port: int) -> None:
        process = await asyncio.to_thread(_spawn, tmp_path, "--port", str(port))
        output, errors = await asyncio.to_thread(process.communicate, None, 30)
        assert (process.returncode, output) == (1, b"")
        assert errors.count(b"\n") == 1
        assert f"cannot listen on 127.0.0.1:{port}".encode() in errors

    _over_http(server, talk)


def _spawn(cwd: Path, *flags: str, **env: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "dagvora.mcp_server", *flags],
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
    process = _spawn(tmp_path, "--stdio")
    request = json.dumps(_message("ping")).encode() + b"\n"
    output, errors = process.communicate(request, timeout=30)
    assert json.loads(output) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert errors == b""
    assert process.returncode == 0


@pytest.mark.parametrize("flags", [["--stdio"], ["--port", "0"]], ids=lambda f: f[0])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_stops_the_server_and_its_workers(
    tmp_path: Path, repo: Path, signum: signal.Signals, flags: list[str]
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

    path = f"{binaries}{os.pathsep}{os.environ['PATH']}"
    process = _spawn(tmp_path, *flags, PATH=path)
    client = None
    try:
        assert process.stdin is not None and process.stderr is not None
        message = _call_message("dagvora_run", goal="x", repo=str(repo))
        if flags == ["--stdio"]:
            process.stdin.write(json.dumps(message).encode() + b"\n")
            process.stdin.flush()
        else:
            # the one line that it prints at the start
            line = process.stderr.readline().decode()
            url = re.search(r"http://127\.0\.0\.1:(\d+)/mcp", line)
            assert url is not None, line
            client = socket.create_connection(("127.0.0.1", int(url[1])), 30)
            client.sendall(_http_request(message))
        assert _read_soon(worker) == b"ready\n"
        process.send_signal(signum)
        # the end of the fifo, which comes only once the worker is dead
        assert _read_soon(worker) == b""
        # stdin is still open, so the server is not just at the end of its input
        assert process.wait(timeout=30) == 0
        assert process.stdout is not None and process.stdout.read() == b""
        assert b"stopped by a signal" in process.stderr.read()
    finally:
        if client is not None:
            client.close()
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
        "sys.exit(mcp_server.main(['--stdio']))\n"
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
