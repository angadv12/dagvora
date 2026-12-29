import asyncio
import json
import os
import shutil
import signal
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from .claude_cli import (
    _WORKER_INSTRUCTIONS,
    PROPOSALS_FILE,
    ClaudeCLIExecutor,
    CLIRunner,
    _count,
    _tail,
    _take_file,
)
from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .planner import PlanBackendResponse, PlanDraft, TokenUsage
from .worker import (
    AgentModelBackend,
    AgentUsage,
    CodingAgentExecutor,
    ModelPricing,
    _Progress,
)
from .worktree import (
    _KILL_GRACE_S,
    _MAX_OUTPUT_BYTES,
    CommandResult,
    TaskWorktree,
    WorktreeManager,
    _child_env,
    _OutputBuffer,
)

SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")

# standard rates from openai's price list; a request over 272k input tokens costs
# more, which the estimate ignores because codex reports only totals
CODEX_PRICING: Mapping[str, ModelPricing] = {
    "gpt-6.3-astra": ModelPricing(8.0, 40.0, 0.40),
    "gpt-6.2-astra": ModelPricing(8.0, 40.0, 0.40),
    "gpt-6-astra": ModelPricing(10.0, 50.0, 1.0),
    "gpt-6.2-sol": ModelPricing(2.0, 10.0, 0.10),
    "gpt-6.1-sol": ModelPricing(2.0, 10.0, 0.10),
    "gpt-6-sol": ModelPricing(2.0, 10.0, 0.20),
    "gpt-6.1-terra": ModelPricing(1.0, 5.0, 0.05),
    "gpt-6-luna": ModelPricing(0.10, 0.50, 0.01),
}

# a turn that failed this way got a reply, only a cut off or filtered one, so
# another prompt can help; after any other failure it cannot
_REPAIRABLE_ERROR = "Incomplete response returned"
_TOOL_ITEMS = frozenset({"command_execution", "file_change", "mcp_tool_call"})

# what openai's strict mode accepts; it refuses a schema with other keywords,
# such as the minLength and default that pydantic writes
_STRICT_KEYWORDS = frozenset(
    {
        *("$ref", "anyOf", "type", "description", "enum", "const"),
        *("items", "minItems", "maxItems", "pattern", "format", "multipleOf"),
        *("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
    }
)


class CodexCLIError(DagvoraError):
    pass


async def _run_codex(
    argv: Sequence[str], *, cwd: Path | None, stdin_text: str, timeout_s: float
) -> CommandResult:
    env = _child_env(cwd or Path.cwd())
    binary = shutil.which(argv[0], path=env.get("PATH"))
    if binary is None:
        raise CodexCLIError(
            f"cannot find {argv[0]!r}: install the Codex CLI or pass binary"
        )
    try:
        process = await asyncio.create_subprocess_exec(
            # a relative match would be looked up again from cwd
            os.path.abspath(binary),
            *argv[1:],
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # its own process group, so a timeout also reaches the commands that
            # codex started
            start_new_session=True,
        )
    except OSError as error:
        raise CodexCLIError(f"cannot run {argv[0]!r}: {error}") from error
    stdin = process.stdin
    streams = (process.stdout, process.stderr)
    assert stdin is not None and streams[0] is not None and streams[1] is not None
    # cutting stdout could drop an event that matters, such as an error
    stdout, stderr = _OutputBuffer(None), _OutputBuffer(_MAX_OUTPUT_BYTES)

    async def feed() -> None:
        # codex can exit before it reads the prompt; its exit code says why
        with suppress(BrokenPipeError, ConnectionResetError):
            stdin.write(stdin_text.encode("utf-8", "replace"))
            await stdin.drain()
        stdin.close()

    async def finish() -> None:
        await asyncio.gather(
            stdout.drain(streams[0]), stderr.drain(streams[1]), process.wait()
        )

    async def stop(signum: signal.Signals) -> None:
        # the group may already be gone, and a process that left the group can
        # hold the pipes open, so the wait is always bounded
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signum)
        with suppress(TimeoutError):
            await asyncio.wait_for(finish(), _KILL_GRACE_S)

    timed_out = False
    try:
        await asyncio.wait_for(asyncio.gather(feed(), finish()), timeout_s)
    except TimeoutError:
        timed_out = True
        await stop(signal.SIGTERM)
    finally:
        # also covers cancellation and background processes left by codex
        await stop(signal.SIGKILL)
    exit_code = process.returncode
    return CommandResult(
        tuple(argv),
        exit_code if exit_code is not None else -signal.SIGKILL,
        stdout.text(),
        stderr.text(),
        timed_out,
    )


@dataclass(frozen=True)
class CodexOutput:
    # the last thing the agent said
    message: str = ""
    turns: int = 0
    tool_calls: int = 0
    usage: AgentUsage = AgentUsage()
    # none when the last turn completed
    error: str | None = None


def parse_codex_jsonl(
    stdout: str, *, pricing: ModelPricing | None = None
) -> CodexOutput:
    message, error = "", None
    turns = tool_calls = 0
    usage = AgentUsage()
    # not splitlines: json strings may hold other line separators unescaped
    for line in stdout.split("\n"):
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        match event.get("type"):
            case "turn.completed":
                turns += 1
                usage += _read_usage(event.get("usage"), pricing)
                # an error before this was one that codex recovered from, such as
                # a lost connection
                error = None
            case "turn.failed":
                error = _error_message(event.get("error"))
            case "error":
                error = _error_message(event)
            case "item.completed":
                item = event.get("item")
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if item.get("type") == "agent_message" and isinstance(text, str):
                    message = text
                tool_calls += item.get("type") in _TOOL_ITEMS
    return CodexOutput(message, turns, tool_calls, usage, error)


def _error_message(error: Any) -> str:
    message = error.get("message") if isinstance(error, dict) else error
    return _tail(str(message or "")) or "no details"


def _read_usage(usage: Any, pricing: ModelPricing | None) -> AgentUsage:
    if not isinstance(usage, dict):
        return AgentUsage()
    # unlike claude, codex includes the cached tokens in input_tokens
    total = _count(usage.get("input_tokens"))
    cached = _count(usage.get("cached_input_tokens"))
    written = _count(usage.get("cache_write_input_tokens"))
    generated = _count(usage.get("output_tokens"))
    cost = 0.0
    if pricing is not None:
        cost = (
            max(total - cached - written, 0) * pricing.input
            + cached * pricing.cache_read
            + written * pricing.cache_write
            + generated * pricing.output
        ) / 1_000_000
    return AgentUsage(total, generated, cost)


def _read_output(
    completed: CommandResult, timeout_s: float, model: str | None
) -> CodexOutput:
    if completed.timed_out:
        raise CodexCLIError(f"codex timed out after {timeout_s:g}s")
    # an unlisted model costs 0.0
    output = parse_codex_jsonl(
        completed.stdout, pricing=CODEX_PRICING.get(model or "")
    )
    if output.error is not None:
        return replace(output, error=f"codex reported an error: {output.error}")
    if completed.exit_code == 0 and output.turns > 0:
        return output
    detail = _tail(completed.stderr) or _tail(completed.stdout) or "no output"
    if completed.exit_code != 0:
        return replace(
            output, error=f"codex exited with {completed.exit_code}: {detail}"
        )
    return replace(output, error=f"codex completed no turn: {detail}")


def _base_argv(
    binary: str,
    model: str | None,
    effort: str | None,
    *options: str,
    user_config: bool = False,
) -> list[str]:
    argv = [binary, "exec", "--ephemeral", "--json", "--no-subagents"]
    argv += ["--web-search", "disabled"]
    if not user_config:
        # leaves out the user's own mcp servers and, with the feature off, the
        # apps connected to their chatgpt account, such as their email; the login
        # still works
        argv += ["--ignore-user-config", "--disable", "apps"]
    argv += options
    if model is not None:
        argv += ["-m", model]
    if effort is not None:
        argv += ["--effort", effort]
    return argv


def _strict_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    # openai requires every property, so one that was optional accepts null
    # instead; _drop_nulls turns that back into a missing one
    strict = {key: value for key, value in schema.items() if key in _STRICT_KEYWORDS}
    if "$defs" in schema:
        strict["$defs"] = {
            name: _strict_json_schema(definition)
            for name, definition in schema["$defs"].items()
        }
    if "anyOf" in schema:
        strict["anyOf"] = [_strict_json_schema(option) for option in schema["anyOf"]]
    if "items" in schema:
        strict["items"] = _strict_json_schema(schema["items"])
    if schema.get("type") == "object":
        required = schema.get("required", ())
        strict["properties"] = {
            name: (
                _strict_json_schema(definition)
                if name in required
                else _nullable(_strict_json_schema(definition))
            )
            for name, definition in schema.get("properties", {}).items()
        }
        strict["required"] = list(strict["properties"])
        strict["additionalProperties"] = False
    return strict


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    null = {"type": "null"}
    options = schema.get("anyOf", [schema])
    return schema if null in options else {"anyOf": [*options, null]}


def _drop_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_nulls(item) for key, item in value.items() if item is not None
        }
    if isinstance(value, list):
        return [_drop_nulls(item) for item in value]
    return value


class CodexCLIPlannerBackend:
    def __init__(
        self,
        *,
        binary: str = "codex",
        # none is the default of codex itself, not the one in the user's config
        model: str | None = None,
        effort: str | None = None,
        timeout_s: float = 180.0,
        cwd: Path | None = None,
        runner: CLIRunner | None = None,
    ) -> None:
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be > 0: {timeout_s}")
        self._binary = binary
        self._model = model
        self._effort = effort
        self._timeout_s = timeout_s
        self._cwd = cwd
        self._runner = runner or _run_codex

    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        with tempfile.TemporaryDirectory(prefix="dagvora-codex-") as directory:
            schema_file = Path(directory, "schema.json")
            message_file = Path(directory, "last_message.txt")
            schema = _strict_json_schema(PlanDraft.model_json_schema())
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            completed = await self._runner(
                self._argv(schema_file, message_file),
                cwd=self._cwd,
                # codex exec has no option for a system prompt
                stdin_text=f"{system_prompt}\n\n{user_prompt}",
                timeout_s=self._timeout_s,
            )
            text = ""
            with suppress(OSError):
                text = message_file.read_text(encoding="utf-8", errors="replace")
        output = _read_output(completed, self._timeout_s, self._model)
        if output.error is not None and _REPAIRABLE_ERROR not in output.error:
            # raising stops the planner, which would otherwise spend its repairs
            raise CodexCLIError(output.error)
        raw_text, draft = _read_plan(text if text.strip() else output.message)
        return PlanBackendResponse(
            raw_text,
            # a reply that was cut off can still parse as a smaller valid plan
            draft=draft if output.error is None else None,
            usage=TokenUsage(
                input_tokens=output.usage.input_tokens,
                output_tokens=output.usage.output_tokens,
                cost_usd=output.usage.cost_usd,
            ),
            error=output.error,
        )

    def _argv(self, schema_file: Path, message_file: Path) -> list[str]:
        options = ["--sandbox", "read-only"]
        options += ["--output-schema", str(schema_file), "-o", str(message_file)]
        if self._cwd is not None:
            # absolute, because codex already starts in cwd
            options += ["-C", os.path.abspath(self._cwd)]
        if self._cwd is None or not _in_git_repo(self._cwd):
            options.append("--skip-git-repo-check")
        return [*_base_argv(self._binary, self._model, self._effort, *options), "-"]


def _in_git_repo(path: Path) -> bool:
    path = path.resolve()
    return any((parent / ".git").exists() for parent in (path, *path.parents))


def _read_plan(text: str) -> tuple[str, PlanDraft | None]:
    try:
        plan = json.loads(text)
    except (ValueError, RecursionError):
        # the planner looks for a plan inside the text
        return text, None
    plan = _drop_nulls(plan)
    draft = None
    # on failure the planner parses the text again and reports what is wrong
    with suppress(ValidationError):
        draft = PlanDraft.model_validate(plan)
    return json.dumps(plan), draft


class CodexCLIExecutor(CodingAgentExecutor):
    # differs from its parent only in who does the work: one codex process per
    # task instead of a conversation with a model backend

    def __init__(
        self,
        worktrees: WorktreeManager,
        graph: TaskGraph,
        *,
        binary: str = "codex",
        # none is the default of codex itself, unless user_config is set
        model: str | None = None,
        effort: str | None = None,
        sandbox: str = "workspace-write",
        # lets a reviewer model approve commands that need to leave the sandbox;
        # without it they are refused
        approve_for_me: bool = False,
        bypass_approvals_and_sandbox: bool = False,
        # also gives workers the mcp servers and settings of the user's codex
        user_config: bool = False,
        base_ref: str = "HEAD",
        verify_command: Sequence[str] | None = None,
        task_timeout_s: float = 600.0,
        keep_worktrees: bool = False,
        runner: CLIRunner | None = None,
    ) -> None:
        if not task_timeout_s > 0:
            raise ValueError(f"task_timeout_s must be > 0: {task_timeout_s}")
        super().__init__(
            worktrees,
            # only the parent's _converse uses it, and that is replaced below
            cast(AgentModelBackend, None),
            graph,
            base_ref=base_ref,
            verify_command=verify_command,
            keep_worktrees=keep_worktrees,
        )
        self._argv = tuple(
            _base_argv(
                binary,
                model,
                effort,
                *_sandbox_options(
                    sandbox, approve_for_me, bypass_approvals_and_sandbox
                ),
                user_config=user_config,
            )
        )
        self._model = model
        self._task_timeout_s = task_timeout_s
        self._runner = runner or _run_codex
        self._total_usage = AgentUsage()

    def total_usage(self) -> AgentUsage:
        # every attempt, while records keep only the last one of each task
        return self._total_usage

    def total_cost_usd(self) -> float:
        return self._total_usage.cost_usd

    async def sync_completed_branches(
        self, completed_task_ids: Iterable[str]
    ) -> dict[str, str]:
        task_ids = tuple(completed_task_ids)
        await super().sync_completed_branches(task_ids)
        return {
            task_id: self._branches[task_id]
            for task_id in task_ids
            if task_id in self._branches
        }

    async def _converse(
        self,
        spec: TaskSpec,
        prerequisites: Sequence[str],
        worktree: TaskWorktree,
        progress: _Progress,
    ) -> None:
        # one that was committed to the repository is not this worker's
        _take_file(worktree.path / PROPOSALS_FILE)
        start = await self._worktrees._git("rev-parse", "HEAD", cwd=worktree.path)
        task_prompt = self._task_prompt(spec, prerequisites)
        try:
            completed = await self._runner(
                (*self._argv, "-C", str(worktree.path), "-"),
                cwd=worktree.path,
                stdin_text=f"{_WORKER_INSTRUCTIONS}\n\n{task_prompt}\n",
                timeout_s=self._task_timeout_s,
            )
        finally:
            content = _take_file(worktree.path / PROPOSALS_FILE)
        # what a worker found out is useful even if it then failed
        if content is not None:
            progress.proposed_count = self._submit_proposals(spec.id, content)
        output = _read_output(completed, self._task_timeout_s, self._model)
        progress.turns = output.turns
        progress.tool_calls = output.tool_calls
        progress.usage = output.usage
        self._total_usage += output.usage
        if output.error is not None:
            raise CodexCLIError(f"task {spec.id}: {output.error}")
        await self._uncommit_proposals(worktree, start.stdout.strip())

    # the same bridge for both commands; these use only what every
    # CodingAgentExecutor has
    _submit_proposals = ClaudeCLIExecutor._submit_proposals
    _uncommit_proposals = ClaudeCLIExecutor._uncommit_proposals


def _sandbox_options(
    sandbox: str, approve_for_me: bool, bypass_approvals_and_sandbox: bool
) -> tuple[str, ...]:
    if sandbox not in SANDBOX_MODES:
        raise ValueError(
            f"sandbox must be one of {', '.join(SANDBOX_MODES)}: {sandbox!r}"
        )
    if approve_for_me and bypass_approvals_and_sandbox:
        raise ValueError(
            "approve_for_me and bypass_approvals_and_sandbox exclude each other"
        )
    if bypass_approvals_and_sandbox:
        if sandbox == "read-only":
            raise ValueError("bypass_approvals_and_sandbox would undo read-only")
        return ("--dangerously-bypass-approvals-and-sandbox",)
    if approve_for_me:
        # codex refuses --sandbox next to it, and always uses workspace-write
        if sandbox != "workspace-write":
            raise ValueError(f"approve_for_me needs workspace-write, not {sandbox}")
        return ("--approve-for-me",)
    return ("--sandbox", sandbox)
