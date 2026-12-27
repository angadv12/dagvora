import asyncio
import copy
import http.client
import inspect
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import validate_call

from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .proposals import current_proposals
from .worktree import (
    CommandResult,
    TaskWorktree,
    VerificationError,
    WorktreeError,
    WorktreeManager,
    run_process,
)

_MAX_TOOL_OUTPUT_CHARS = 50_000
_MAX_TOOL_TIMEOUT_S = 600.0
_PROPOSAL_TOOLS = frozenset({"propose_task", "propose_dependency"})
# any other stop reason means the response is cut short or was declined
_USABLE_STOP_REASONS = frozenset({"end_turn", "stop_sequence", "tool_use"})


class PathEscapeError(DagvoraError):
    pass


class WorkerError(WorktreeError, RuntimeError):
    pass


class AgentBackendError(DagvoraError, RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s


def _tool(
    name: str,
    description: str,
    properties: dict[str, dict[str, Any]],
    required: Sequence[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    }


_PATH = {"type": "string", "description": "Path relative to the workspace root."}
_STRINGS = {"type": "array", "items": {"type": "string"}}
_TOOL_SCHEMAS = (
    _tool(
        "read_file",
        "Read a UTF-8 text file, or an inclusive range of its lines.",
        {
            "path": _PATH,
            "start_line": {
                "type": "integer",
                "minimum": 1,
                "description": "First line to return, counting from 1.",
            },
            "end_line": {
                "type": "integer",
                "minimum": 1,
                "description": "Last line to return. Omit to read to the end.",
            },
        },
        ["path"],
    ),
    _tool(
        "write_file",
        "Create a file or replace its whole content. Creates parent directories.",
        {"path": _PATH, "content": {"type": "string"}},
        ["path", "content"],
    ),
    _tool(
        "edit_file",
        "Replace one exact occurrence of old_text with new_text. Fails if "
        "old_text is missing or occurs more than once.",
        {
            "path": _PATH,
            "old_text": {
                "type": "string",
                "description": "Exact text, with enough context to be unique.",
            },
            "new_text": {"type": "string"},
        },
        ["path", "old_text", "new_text"],
    ),
    _tool(
        "search_files",
        "Find lines that contain a pattern, as a regular expression or as "
        "literal text.",
        {
            "pattern": {"type": "string"},
            "glob": {
                "type": "string",
                "description": "Files to search, such as **/*.py. Default **/*.",
            },
        },
        ["pattern"],
    ),
    _tool(
        "run_command",
        "Run a program in the workspace root and return its exit code and "
        "output. There is no shell: pass each argument as its own item.",
        {
            "command": {**_STRINGS, "minItems": 1},
            "timeout_s": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": _MAX_TOOL_TIMEOUT_S,
                "description": "Seconds before the program is stopped. Default 30.",
            },
        },
        ["command"],
    ),
    _tool(
        "propose_task",
        "Propose a new task for another worker, for work this task uncovered but "
        "should not do itself. The scheduler validates it later, so a queued "
        "proposal can still be rejected.",
        {
            "id": {"type": "string", "description": "A new, unique task id."},
            "title": {"type": "string"},
            "description": {
                "type": "string",
                "description": "Everything the other worker needs to know.",
            },
            "prerequisites": {
                **_STRINGS,
                "description": "Ids of tasks that must complete first.",
            },
        },
        ["id", "title"],
    ),
    _tool(
        "propose_dependency",
        "Propose that a task which has not started must wait for another task. "
        "The scheduler validates it later.",
        {
            "prerequisite_id": {"type": "string"},
            "dependent_id": {"type": "string"},
        },
        ["prerequisite_id", "dependent_id"],
    ),
)


class WorkspaceTools:
    # the file tools are confined to root; run_command only starts there and is
    # not a sandbox
    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve(strict=True)

    @property
    def root(self) -> Path:
        return self._root

    def read_file(
        self, path: str, *, start_line: int = 1, end_line: int | None = None
    ) -> str:
        if start_line < 1:
            raise ValueError("start_line must be at least 1")
        if end_line is not None and end_line < start_line:
            raise ValueError("end_line must not be before start_line")
        lines = self._read(self._resolve(path)).splitlines(keepends=True)
        return "".join(lines[start_line - 1 : end_line])

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._write(target, content)
        return f"wrote {len(content)} characters to {self._relative(target)}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if not old_text:
            raise ValueError("old_text must not be empty")
        target = self._resolve(path)
        content = self._read(target)
        index = content.find(old_text)
        if index < 0:
            raise ValueError(f"old_text not found in {path}")
        # from the next character, so overlapping matches count as ambiguous
        if content.find(old_text, index + 1) >= 0:
            raise ValueError(f"old_text is not unique in {path}")
        self._write(
            target, content[:index] + new_text + content[index + len(old_text) :]
        )
        return f"edited {self._relative(target)}"

    def search_files(
        self, pattern: str, *, glob: str = "**/*"
    ) -> list[dict[str, object]]:
        if not pattern:
            raise ValueError("pattern must not be empty")
        if Path(glob).is_absolute() or ".." in Path(glob).parts:
            raise PathEscapeError(f"glob leaves the workspace: {glob}")
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))
        matches: list[dict[str, object]] = []
        for candidate in sorted(self._root.glob(glob)):
            try:
                target = self._resolve(str(candidate))
                if not target.is_file():
                    continue
                lines = self._read(target).splitlines()
            except (PathEscapeError, UnicodeDecodeError, OSError):
                # git metadata, links out of the workspace, and binary files
                continue
            matches.extend(
                {"path": self._relative(candidate), "line": number, "text": line}
                for number, line in enumerate(lines, start=1)
                if pattern in line or regex.search(line)
            )
        return matches

    async def run_command(
        self, command: Sequence[str], *, timeout_s: float = 30.0
    ) -> CommandResult:
        if not 0 < timeout_s <= _MAX_TOOL_TIMEOUT_S:
            raise ValueError(f"timeout_s must be in (0, {_MAX_TOOL_TIMEOUT_S:g}]")
        return await run_process(command, cwd=self._root, timeout_s=timeout_s)

    def propose_task(
        self,
        id: str,
        title: str,
        description: str | None = None,
        prerequisites: Sequence[str] = (),
    ) -> dict[str, object]:
        proposal = current_proposals().propose_task(
            TaskSpec(id=id, title=title, description=description),
            prerequisites=prerequisites,
        )
        return {
            "status": "queued",
            "proposed_by": proposal.proposed_by,
            "id": proposal.task.id,
            "title": proposal.task.title,
            "prerequisites": list(proposal.prerequisites),
        }

    def propose_dependency(
        self, prerequisite_id: str, dependent_id: str
    ) -> dict[str, object]:
        proposal = current_proposals().propose_dependency(prerequisite_id, dependent_id)
        return {
            "status": "queued",
            "proposed_by": proposal.proposed_by,
            "prerequisite_id": proposal.prerequisite_id,
            "dependent_id": proposal.dependent_id,
        }

    def tool_schemas(self) -> list[dict[str, Any]]:
        return copy.deepcopy(list(_TOOL_SCHEMAS))

    async def dispatch_tool(self, name: str, arguments: Mapping[str, Any]) -> str:
        handlers: dict[str, Callable[..., Any]] = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "search_files": self.search_files,
            "run_command": self.run_command,
            "propose_task": self.propose_task,
            "propose_dependency": self.propose_dependency,
        }
        if name not in handlers:
            raise ValueError(f"unknown tool: {name}")
        # the arguments come from a model, so check them against the signature
        result = validate_call(handlers[name])(**arguments)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, CommandResult):
            result = {
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                # the end of the output is where failures are reported
                "stdout": _clip(result.stdout, _MAX_TOOL_OUTPUT_CHARS // 2, tail=True),
                "stderr": _clip(result.stderr, _MAX_TOOL_OUTPUT_CHARS // 2, tail=True),
            }
            return json.dumps(result)
        text = result if isinstance(result, str) else json.dumps(result)
        return _clip(text, _MAX_TOOL_OUTPUT_CHARS)

    def _resolve(self, path: str) -> Path:
        # resolve follows symlinks, so a link out of the root is caught too
        try:
            target = (self._root / path).resolve()
        except (OSError, RuntimeError) as error:
            raise PathEscapeError(f"cannot resolve path: {path}") from error
        if not target.is_relative_to(self._root):
            raise PathEscapeError(f"path leaves the workspace: {path}")
        # rewriting .git would point the worktree at another repository
        if any(
            part.casefold() == ".git" for part in target.relative_to(self._root).parts
        ):
            raise PathEscapeError(f"git metadata is off limits: {path}")
        return target

    def _relative(self, target: Path) -> str:
        return target.relative_to(self._root).as_posix()

    @staticmethod
    def _read(target: Path) -> str:
        # bytes, so line endings survive a read and write round trip
        return target.read_bytes().decode("utf-8")

    @staticmethod
    def _write(target: Path, content: str) -> None:
        target.write_bytes(content.encode("utf-8"))


def _clip(text: str, limit: int, *, tail: bool = False) -> str:
    if len(text) <= limit:
        return text
    if tail:
        return f"[truncated to the last {limit} characters]\n{text[-limit:]}"
    return f"{text[:limit]}\n[truncated to the first {limit} characters]"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AgentUsage:
    # every input token, whether or not it was served from the prompt cache
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "AgentUsage") -> "AgentUsage":
        return AgentUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class AgentStepResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = "end_turn"
    usage: AgentUsage = AgentUsage()
    # the provider's own content blocks, replayed unchanged on the next step;
    # claude rejects a history whose thinking blocks were dropped or edited
    content: tuple[dict[str, Any], ...] = ()


class AgentModelBackend(Protocol):
    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentStepResponse:
        ...


# set by the executor for the span of one task, because step has no task id
_current_task_id: ContextVar[str | None] = ContextVar(
    "dagvora_worker_task_id", default=None
)

ScriptFunction = Callable[
    [list[dict[str, Any]]], AgentStepResponse | Awaitable[AgentStepResponse]
]
Script = Sequence[AgentStepResponse | ScriptFunction] | ScriptFunction


class ScriptedAgentBackend:
    # a script is a list of turns, or one callable asked for every turn; a turn
    # may itself be a callable that receives the conversation so far
    def __init__(self, scripts: Mapping[str, Script]) -> None:
        self._scripts = dict(scripts)

    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentStepResponse:
        task_id = _current_task_id.get()
        if task_id is None or task_id not in self._scripts:
            raise AgentBackendError(f"no script for task: {task_id}")
        script = self._scripts[task_id]
        if callable(script):
            turn: AgentStepResponse | ScriptFunction = script
        else:
            # the conversation records the position, so the backend is stateless
            position = sum(message["role"] == "assistant" for message in messages)
            # a script that ran out has finished its task
            turn = script[position] if position < len(script) else AgentStepResponse()
        if isinstance(turn, AgentStepResponse):
            return turn
        response = turn(messages)
        return await response if inspect.isawaitable(response) else response


@dataclass(frozen=True)
class ModelPricing:
    # us dollars per million tokens
    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        # the rate for the five minute cache, the only one this client uses
        return self.input * 1.25


_PRICING: Mapping[str, ModelPricing] = {
    "claude-fable-5-2": ModelPricing(8.0, 40.0, 0.20),
    "claude-opus-5-6": ModelPricing(4.0, 20.0, 0.20),
    "claude-opus-5-5": ModelPricing(4.0, 20.0, 0.20),
    "claude-sonnet-5-6": ModelPricing(2.0, 10.0, 0.10),
    "claude-sonnet-5-5": ModelPricing(2.0, 10.0, 0.10),
}

# url, headers, and json payload in; the decoded json response out
Transport = Callable[[str, Mapping[str, str], Mapping[str, Any]], Mapping[str, Any]]


def _parse_retry_after(value: str | None) -> float | None:
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


class AnthropicAgentBackend:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "claude-sonnet-5-6",
        max_tokens: int = 16_000,
        effort: str | None = "medium",
        pricing: ModelPricing | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout_s: float = 600.0,
        max_retries: int = 2,
        retry_delay_s: float = 1.0,
        transport: Transport | None = None,
    ) -> None:
        resolved = pricing or _PRICING.get(model)
        if resolved is None:
            # a cost of zero would silently disable the executor's cost limit
            raise AgentBackendError(f"no known price for {model}: pass pricing")
        self._pricing = resolved
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort
        self._url = f"{base_url.rstrip('/')}/v1/messages"
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._retry_delay_s = retry_delay_s
        self._transport = transport or self._post

    async def step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AgentStepResponse:
        if not self._api_key:
            raise AgentBackendError("no api key: set ANTHROPIC_API_KEY or pass api_key")
        headers = {
            "content-type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2026-10-21",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system_prompt,
            "messages": messages,
            "tools": tools,
            "tool_choice": {"type": "auto"},
            # each turn resends the whole conversation, so cache the prefix
            "cache_control": {"type": "ephemeral"},
        }
        if self._effort is not None:
            payload["output_config"] = {"effort": self._effort}
        attempt = 0
        while True:
            try:
                body = await asyncio.to_thread(
                    self._transport, self._url, headers, payload
                )
                return self._parse(body)
            except AgentBackendError as error:
                if not error.retryable or attempt >= self._max_retries:
                    raise
                delay = error.retry_after_s
                if delay is None:
                    delay = self._retry_delay_s * 2**attempt
            attempt += 1
            await asyncio.sleep(delay)

    def _parse(self, body: Mapping[str, Any]) -> AgentStepResponse:
        try:
            content = tuple(body["content"])
            usage = body["usage"]
            fresh = usage["input_tokens"]
            written = usage.get("cache_creation_input_tokens") or 0
            cached = usage.get("cache_read_input_tokens") or 0
            generated = usage["output_tokens"]
            price = self._pricing
            cost = (
                fresh * price.input
                + written * price.cache_write
                + cached * price.cache_read
                + generated * price.output
            ) / 1_000_000
            return AgentStepResponse(
                text="".join(
                    block["text"] for block in content if block["type"] == "text"
                ),
                tool_calls=tuple(
                    ToolCall(block["id"], block["name"], dict(block["input"]))
                    for block in content
                    if block["type"] == "tool_use"
                ),
                stop_reason=body["stop_reason"],
                usage=AgentUsage(fresh + written + cached, generated, cost),
                content=content,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise AgentBackendError(f"malformed api response: {error!r}") from error

    def _post(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        # runs in a thread, off the event loop
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            raise AgentBackendError(
                f"api returned {error.code}: {detail}",
                retryable=error.code in (408, 409, 429) or error.code >= 500,
                retry_after_s=_parse_retry_after(error.headers.get("retry-after")),
            ) from error
        except (OSError, http.client.HTTPException) as error:
            raise AgentBackendError(
                f"api request failed: {error}", retryable=True
            ) from error
        except ValueError as error:
            raise AgentBackendError(f"api returned invalid json: {error}") from error


@dataclass(frozen=True)
class WorkerRunRecord:
    task_id: str
    # none when the task failed and left no branch to look at
    branch: str | None
    commit_sha: str | None
    files_changed: tuple[str, ...]
    turns: int
    tool_calls: int
    usage: AgentUsage
    verification: CommandResult | None
    # proposals queued by this worker; the run summary says which were applied
    proposed_count: int
    succeeded: bool
    error: str | None


@dataclass
class _Progress:
    # mutable while the worker runs, so a failure still records what happened
    branch: str | None = None
    commit_sha: str | None = None
    files_changed: tuple[str, ...] = ()
    turns: int = 0
    tool_calls: int = 0
    usage: AgentUsage = field(default_factory=AgentUsage)
    verification: CommandResult | None = None
    proposed_count: int = 0


_SYSTEM_PROMPT = """\
You are a coding agent completing one task in a larger project. You work in your \
own git worktree, which already contains the finished work of this task's \
prerequisites. Other agents are working on other tasks at the same time, and you \
cannot see their unfinished changes.

Use the tools to read the code, make the change, and check that it works. Keep to \
the task you were given. If you find separate work that the project needs, propose \
it with propose_task instead of doing it here.

Your changes are committed for you when you finish, so do not run git commit or \
switch branches. When the task is done, reply with a short summary and no tool \
calls."""


class CodingAgentExecutor:
    def __init__(
        self,
        worktrees: WorktreeManager,
        backend: AgentModelBackend,
        graph: TaskGraph,
        *,
        base_ref: str = "HEAD",
        verify_command: Sequence[str] | None = None,
        max_turns: int = 12,
        max_cost_usd: float | None = None,
        # also keeps the branch of a failed attempt, until a retry replaces it
        keep_worktrees: bool = False,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self._worktrees = worktrees
        self._backend = backend
        # read only: the scheduler is the graph's single writer
        self._graph = graph
        self._base_ref = base_ref
        self._verify_command = tuple(verify_command) if verify_command else None
        self._max_turns = max_turns
        self._max_cost_usd = max_cost_usd
        self._keep_worktrees = keep_worktrees
        self._branches: dict[str, str] = {}
        self._records: dict[str, WorkerRunRecord] = {}

    @property
    def branches(self) -> dict[str, str]:
        # completed tasks only
        return self._branches.copy()

    @property
    def records(self) -> dict[str, WorkerRunRecord]:
        return self._records.copy()

    async def sync_completed_branches(self, completed_task_ids: Iterable[str]) -> None:
        # picks up branches that an earlier process finished; each task looks up
        # its own prerequisites, so a resumed run needs this only to list them all
        missing = [
            task_id for task_id in completed_task_ids if task_id not in self._branches
        ]
        if missing:
            self._branches.update(await self._worktrees.discover_branches(missing))

    async def execute(self, spec: TaskSpec) -> None:
        progress = _Progress()
        failure: str | None = None
        token = _current_task_id.set(spec.id)
        try:
            await self._run(spec, progress)
        except BaseException as error:
            failure = f"{type(error).__name__}: {error}"
            raise
        finally:
            _current_task_id.reset(token)
            self._records[spec.id] = WorkerRunRecord(
                task_id=spec.id,
                branch=progress.branch,
                commit_sha=progress.commit_sha,
                files_changed=progress.files_changed,
                turns=progress.turns,
                tool_calls=progress.tool_calls,
                usage=progress.usage,
                verification=progress.verification,
                proposed_count=progress.proposed_count,
                succeeded=failure is None,
                error=failure,
            )

    async def _run(self, spec: TaskSpec, progress: _Progress) -> None:
        prerequisites = sorted(self._graph.dependencies[spec.id])
        # the scheduler starts a task only once its prerequisites completed, so
        # any branch they have is finished work
        await self.sync_completed_branches(prerequisites)
        # an interrupted run can execute a task again after it finished here
        self._branches.pop(spec.id, None)
        worktree = await self._worktrees.create_worktree(
            spec.id,
            base_ref=self._base_ref,
            # a prerequisite with no branch was completed before this run, so its
            # work is expected in base_ref
            merge_refs=[
                self._branches[task_id]
                for task_id in prerequisites
                if task_id in self._branches
            ],
            # being asked to run this task means no earlier attempt counts
            replace_existing=True,
        )
        progress.branch = worktree.branch
        try:
            await self._converse(spec, prerequisites, worktree, progress)
            await self._verify(worktree, progress)
            commit = await self._worktrees.commit_changes(
                worktree, f"{spec.title}\n\nDagvora-Task: {spec.id}"
            )
            progress.commit_sha = commit.sha
            progress.files_changed = commit.files_changed
        except BaseException as error:
            if not self._keep_worktrees:
                try:
                    await self._worktrees.cleanup_worktree(worktree, delete_branch=True)
                    progress.branch = None
                except WorktreeError as cleanup_error:
                    # the next attempt replaces what is left, so report the
                    # failure that matters
                    error.add_note(f"cleanup also failed: {cleanup_error}")
            raise
        if not self._keep_worktrees:
            # the branch stays, because dependents merge it
            await self._worktrees.cleanup_worktree(worktree)
        self._branches[spec.id] = worktree.branch

    async def _converse(
        self,
        spec: TaskSpec,
        prerequisites: Sequence[str],
        worktree: TaskWorktree,
        progress: _Progress,
    ) -> None:
        tools = WorkspaceTools(worktree.path)
        schemas = tools.tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._task_prompt(spec, prerequisites)}
        ]
        while progress.turns < self._max_turns:
            response = await self._backend.step(_SYSTEM_PROMPT, messages, schemas)
            progress.turns += 1
            progress.usage += response.usage
            if (
                self._max_cost_usd is not None
                and progress.usage.cost_usd > self._max_cost_usd
            ):
                raise WorkerError(
                    f"task {spec.id} exceeded its cost limit: "
                    f"${progress.usage.cost_usd:.4f} > ${self._max_cost_usd:.4f}"
                )
            if response.stop_reason not in _USABLE_STOP_REASONS:
                # its tool calls may be incomplete, so none of them run
                raise WorkerError(
                    f"model stopped early on task {spec.id}: {response.stop_reason}"
                )
            if not response.tool_calls:
                return
            messages.append(
                {"role": "assistant", "content": _assistant_content(response)}
            )
            # in order, since a later call may depend on an earlier edit, and in
            # one message, as the api requires
            results = [
                await self._call_tool(tools, call, progress)
                for call in response.tool_calls
            ]
            messages.append({"role": "user", "content": results})
        raise WorkerError(f"task {spec.id} did not finish in {self._max_turns} turns")

    async def _call_tool(
        self, tools: WorkspaceTools, call: ToolCall, progress: _Progress
    ) -> dict[str, Any]:
        progress.tool_calls += 1
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id}
        try:
            result["content"] = await tools.dispatch_tool(call.name, call.arguments)
        except (DagvoraError, OSError, ValueError) as error:
            # the model can correct a bad call, so it does not fail the task
            result["content"] = f"{type(error).__name__}: {error}"
            result["is_error"] = True
        else:
            progress.proposed_count += call.name in _PROPOSAL_TOOLS
        return result

    async def _verify(self, worktree: TaskWorktree, progress: _Progress) -> None:
        if self._verify_command is None:
            return
        result = await self._worktrees.run_verification(worktree, self._verify_command)
        progress.verification = result
        # a process can catch the stop signal and still exit with zero
        if result.exit_code != 0 or result.timed_out:
            raise VerificationError(
                result.command,
                result.exit_code,
                result.stdout,
                result.stderr,
                timed_out=result.timed_out,
            )

    def _task_prompt(self, spec: TaskSpec, prerequisites: Sequence[str]) -> str:
        lines = [f"Task {spec.id}: {spec.title}"]
        if spec.description:
            lines += ["", spec.description]
        if prerequisites:
            lines += ["", f"Completed prerequisites: {', '.join(prerequisites)}"]
        if self._verify_command is not None:
            command = json.dumps(list(self._verify_command))
            lines += ["", f"This command must succeed when you finish: {command}"]
        others = [task for task in self._graph.tasks.values() if task.id != spec.id]
        if others:
            lines += ["", "Other tasks in the project:"]
            lines += [f"- {task.id}: {task.title}" for task in others]
        return "\n".join(lines)


def _assistant_content(response: AgentStepResponse) -> list[dict[str, Any]]:
    if response.content:
        return list(response.content)
    blocks: list[dict[str, Any]] = []
    if response.text:
        blocks.append({"type": "text", "text": response.text})
    blocks += [
        {
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": call.arguments,
        }
        for call in response.tool_calls
    ]
    return blocks
