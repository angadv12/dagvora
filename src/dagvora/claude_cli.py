import asyncio
import json
import logging
import math
import os
import shutil
import signal
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, TypeVar, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from .exceptions import DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .planner import (
    PlanBackendResponse,
    PlanDraft,
    PlannedDependency,
    PlannedTask,
    RepoContext,
    TokenUsage,
)
from .proposals import current_proposals
from .worker import AgentModelBackend, AgentUsage, CodingAgentExecutor, _Progress
from .worktree import (
    _KILL_GRACE_S,
    _MAX_OUTPUT_BYTES,
    _STRIPPED_ENV,
    CommandResult,
    TaskWorktree,
    WorktreeManager,
    _child_env,
    _OutputBuffer,
)

_logger = logging.getLogger(__name__)

PROPOSALS_FILE = ".dagvora-proposals.json"

_MAX_ERROR_CHARS = 500
# claude refuses or changes how it starts when it finds the marker of an outer
# session
_NESTING_ENV = "CLAUDECODE"
# worktree processes run without these, but claude itself may sign in with them
_CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
# any other stop reason means the reply is cut short or was declined
_USABLE_STOP_REASONS = frozenset({None, "end_turn", "stop_sequence", "tool_use"})

_SKIPPED_DIRECTORIES = frozenset(
    {".git", ".dagvora", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
)
_MANIFESTS = frozenset(
    {"pyproject.toml", "package.json", "go.mod", "Cargo.toml", "Makefile"}
)
# keeps the summary short for a repository with very many packages
_MAX_SUMMARY_ITEMS = 30


class ClaudeCLIError(DagvoraError):
    pass


class CLIRunner(Protocol):
    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        ...


def _claude_env(cwd: Path) -> dict[str, str]:
    env = _child_env(cwd)
    for name in _CREDENTIAL_ENV:
        if name in os.environ:
            env[name] = os.environ[name]
    env.pop(_NESTING_ENV, None)
    return env


async def _run_claude(
    argv: Sequence[str], *, cwd: Path | None, stdin_text: str, timeout_s: float
) -> CommandResult:
    env = _claude_env(cwd or Path.cwd())
    binary = shutil.which(argv[0], path=env.get("PATH"))
    if binary is None:
        raise ClaudeCLIError(
            f"cannot find {argv[0]!r}: install Claude Code or pass binary"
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
            # claude started
            start_new_session=True,
        )
    except OSError as error:
        raise ClaudeCLIError(f"cannot run {argv[0]!r}: {error}") from error
    stdin = process.stdin
    streams = (process.stdout, process.stderr)
    assert stdin is not None and streams[0] is not None and streams[1] is not None
    # the envelope is one json object, so cutting stdout would make it unreadable
    stdout, stderr = _OutputBuffer(None), _OutputBuffer(_MAX_OUTPUT_BYTES)

    async def feed() -> None:
        # claude can exit before it reads the prompt; its exit code says why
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
        # also covers cancellation and background processes left by claude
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
class _Envelope:
    result: str
    # none when claude returned only text
    structured_output: Any
    turns: int
    usage: AgentUsage
    error: str | None
    # true when another prompt would fail the same way, such as a failed login
    fatal: bool


def _read_envelope(completed: CommandResult, timeout_s: float) -> _Envelope:
    if completed.timed_out:
        raise ClaudeCLIError(f"claude timed out after {timeout_s:g}s")
    try:
        body = json.loads(completed.stdout)
    except (ValueError, RecursionError):
        body = None
    if isinstance(body, list):
        # the verbose setting returns every message, with the result last
        body = next(
            (
                message
                for message in reversed(body)
                if isinstance(message, dict) and message.get("type") == "result"
            ),
            None,
        )
    if not isinstance(body, dict) or not (
        body.keys() & {"result", "structured_output", "subtype"}
    ):
        detail = _tail(completed.stderr) or _tail(completed.stdout) or "no output"
        if completed.exit_code != 0:
            raise ClaudeCLIError(
                f"claude exited with {completed.exit_code}: {detail}"
            )
        raise ClaudeCLIError(f"claude returned a malformed JSON envelope: {detail}")

    error = _envelope_error(body)
    fatal = (
        body.get("terminal_reason") == "api_error"
        or body.get("api_error_status") is not None
    )
    if error is None and completed.exit_code != 0:
        error = f"claude exited with {completed.exit_code}: {_tail(completed.stderr)}"
        fatal = True
    result = body.get("result")
    return _Envelope(
        result=result if isinstance(result, str) else "",
        structured_output=body.get("structured_output"),
        turns=_count(body.get("num_turns")),
        usage=_read_usage(body),
        error=error,
        fatal=error is not None and fatal,
    )


def _envelope_error(body: Mapping[str, Any]) -> str | None:
    subtype, stop_reason = body.get("subtype"), body.get("stop_reason")
    if body.get("is_error") or subtype not in (None, "success"):
        # an api error is reported with the subtype success
        kind = f" ({subtype})" if subtype not in (None, "success") else ""
        errors = body.get("errors")
        detail = body.get("result") or (
            "; ".join(map(str, errors)) if isinstance(errors, list) else ""
        )
        return f"claude reported an error{kind}: {_tail(str(detail)) or 'no details'}"
    if stop_reason not in _USABLE_STOP_REASONS:
        return f"response is unusable: claude stopped with {stop_reason}"
    return None


def _read_usage(body: Mapping[str, Any]) -> AgentUsage:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    cost = body.get("total_cost_usd")
    return AgentUsage(
        # claude caches nearly all of its input, so input_tokens alone is tiny
        input_tokens=sum(
            _count(usage.get(name))
            for name in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        ),
        output_tokens=_count(usage.get("output_tokens")),
        cost_usd=(
            float(cost)
            if isinstance(cost, int | float) and math.isfinite(cost) and cost > 0
            else 0.0
        ),
    )


def _count(value: Any) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def _tail(text: str) -> str:
    return text.strip()[-_MAX_ERROR_CHARS:]


def _base_argv(
    binary: str, model: str, effort: str | None, *options: str
) -> list[str]:
    # never --bare: it ignores the claude subscription and needs an api key
    argv = [binary, "-p", "--output-format", "json", "--no-session-persistence"]
    argv += [*options, "--model", model]
    if effort is not None:
        argv += ["--effort", effort]
    return argv


# leaves out the user's own mcp servers, whose tools --tools does not cover: they
# can add 100k tokens to every prompt and reach things like the user's email
_NO_MCP = "--strict-mcp-config"


class ClaudeCLIPlannerBackend:
    def __init__(
        self,
        *,
        binary: str = "claude",
        model: str = "sonnet",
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
        self._runner = runner or _run_claude

    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        argv = _base_argv(
            self._binary, self._model, self._effort, "--tools", "", _NO_MCP
        )
        argv += ["--system-prompt", system_prompt]
        argv += ["--json-schema", json.dumps(PlanDraft.model_json_schema())]
        completed = await self._runner(
            argv, cwd=self._cwd, stdin_text=user_prompt, timeout_s=self._timeout_s
        )
        envelope = _read_envelope(completed, self._timeout_s)
        if envelope.error is not None and envelope.fatal:
            # raising stops the planner, which would otherwise spend its repairs
            raise ClaudeCLIError(envelope.error)
        structured = envelope.structured_output
        draft = None
        if structured is not None and envelope.error is None:
            # on failure the planner parses raw_text again and reports what is
            # wrong
            with suppress(ValidationError):
                draft = PlanDraft.model_validate(structured)
        return PlanBackendResponse(
            envelope.result if structured is None else json.dumps(structured),
            draft=draft,
            usage=TokenUsage(
                input_tokens=envelope.usage.input_tokens,
                output_tokens=envelope.usage.output_tokens,
                cost_usd=envelope.usage.cost_usd,
            ),
            error=envelope.error,
        )


class _ProposalsFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # entries are validated one by one, so a bad one does not discard the others
    tasks: tuple[Any, ...] = ()
    dependencies: tuple[Any, ...] = ()


_Entry = TypeVar("_Entry", bound=BaseModel)


def _valid_entries(
    task_id: str, model: type[_Entry], entries: Iterable[Any]
) -> list[_Entry]:
    valid: list[_Entry] = []
    for entry in entries:
        try:
            valid.append(model.model_validate(entry))
        except ValidationError as error:
            _logger.warning("task %s wrote an invalid proposal: %s", task_id, error)
    return valid


_WORKER_INSTRUCTIONS = f"""\
You are a coding agent completing one task in a larger project. The current \
directory is your own git worktree, which already contains the finished work of \
this task's prerequisites. Other agents are working on other tasks at the same \
time, and you cannot see their unfinished changes.

Make the change and check that it works. Keep to the task you were given and to \
this directory. Your changes are committed for you when you finish, so do not run \
git commit or switch branches. Nobody can answer questions.

If you discover that the project needs a task nobody planned, or that a task is \
missing a prerequisite, do not do that work here. Propose it by writing \
{PROPOSALS_FILE} in the root of the worktree, with only the entries you need:
{{"tasks": [{{"id": "new-id", "title": "...", "description": "...", \
"prerequisites": ["task-id"]}}], "dependencies": [{{"prerequisite_id": "new-id", \
"dependent_id": "task-id"}}]}}
prerequisites lists the tasks that must finish before the new one. An entry in \
dependencies makes an existing task wait for another; that task must not have \
started, so it can never be your own. The file is read and deleted when you finish."""


class ClaudeCLIExecutor(CodingAgentExecutor):
    # differs from its parent only in who does the work: one claude process per
    # task instead of a conversation with a model backend

    def __init__(
        self,
        worktrees: WorktreeManager,
        graph: TaskGraph,
        *,
        binary: str = "claude",
        model: str = "sonnet",
        effort: str | None = None,
        permission_mode: str = "acceptEdits",
        base_ref: str = "HEAD",
        verify_command: Sequence[str] | None = None,
        task_timeout_s: float = 600.0,
        max_budget_usd: float | None = None,
        keep_worktrees: bool = False,
        # also gives workers the mcp servers from the user's claude settings
        user_mcp_servers: bool = False,
        runner: CLIRunner | None = None,
    ) -> None:
        if not task_timeout_s > 0:
            raise ValueError(f"task_timeout_s must be > 0: {task_timeout_s}")
        if max_budget_usd is not None and not max_budget_usd > 0:
            raise ValueError(f"max_budget_usd must be > 0: {max_budget_usd}")
        super().__init__(
            worktrees,
            # only the parent's _converse uses it, and that is replaced below
            cast(AgentModelBackend, None),
            graph,
            base_ref=base_ref,
            verify_command=verify_command,
            keep_worktrees=keep_worktrees,
        )
        argv = _base_argv(binary, model, effort, "--permission-mode", permission_mode)
        if not user_mcp_servers:
            argv.append(_NO_MCP)
        if max_budget_usd is not None:
            argv += ["--max-budget-usd", str(max_budget_usd)]
        self._argv = tuple(argv)
        self._task_timeout_s = task_timeout_s
        self._runner = runner or _run_claude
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
                self._argv,
                cwd=worktree.path,
                stdin_text=f"{_WORKER_INSTRUCTIONS}\n\n{task_prompt}\n",
                timeout_s=self._task_timeout_s,
            )
        finally:
            content = _take_file(worktree.path / PROPOSALS_FILE)
        # what a worker found out is useful even if it then failed
        if content is not None:
            progress.proposed_count = self._submit_proposals(spec.id, content)
        envelope = _read_envelope(completed, self._task_timeout_s)
        progress.turns = envelope.turns
        progress.usage = envelope.usage
        self._total_usage += envelope.usage
        if envelope.error is not None:
            raise ClaudeCLIError(f"task {spec.id}: {envelope.error}")
        await self._uncommit_proposals(worktree, start.stdout.strip())

    def _submit_proposals(self, task_id: str, content: bytes) -> int:
        try:
            file = _ProposalsFile.model_validate_json(content)
        except ValidationError as error:
            _logger.warning(
                "task %s wrote an unreadable %s: %s", task_id, PROPOSALS_FILE, error
            )
            return 0
        pending = _valid_entries(task_id, PlannedTask, file.tasks)
        edges = _valid_entries(task_id, PlannedDependency, file.dependencies)
        count = len(pending) + len(edges)
        if count == 0:
            return 0
        handle = current_proposals()
        while pending:
            # the scheduler applies proposals in order, so a task goes after the
            # new tasks it needs; it rejects a cycle, whatever the order
            waiting = {task.id for task in pending}
            ready = [
                task for task in pending if waiting.isdisjoint(task.prerequisites)
            ] or pending
            for task in ready:
                handle.propose_task(
                    TaskSpec(
                        id=task.id, title=task.title, description=task.description
                    ),
                    prerequisites=task.prerequisites,
                )
            pending = [task for task in pending if task not in ready]
        for edge in edges:
            handle.propose_dependency(edge.prerequisite_id, edge.dependent_id)
        return count

    async def _uncommit_proposals(self, worktree: TaskWorktree, start: str) -> None:
        # a worker can commit in spite of its instructions; if the proposals went
        # in too, its commits are folded into the one that dagvora makes
        path, git = worktree.path, self._worktrees._git
        head = await git("symbolic-ref", "--quiet", "HEAD", cwd=path, check=False)
        if head.stdout.strip() != f"refs/heads/{worktree.branch}":
            # commit_changes refuses this worktree, and the reset would move a
            # branch that is not ours
            return
        commits = await git(
            "log",
            "--full-history",
            "--format=%H",
            f"{start}..HEAD",
            "--",
            PROPOSALS_FILE,
            cwd=path,
        )
        if commits.stdout:
            await git("reset", "--soft", start, cwd=path)


def _take_file(path: Path) -> bytes | None:
    # removes whatever is there, and returns the content of a regular file
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
        return None
    content = None
    if path.is_file() and not path.is_symlink():
        with suppress(OSError):
            content = path.read_bytes()
    path.unlink(missing_ok=True)
    return content


def scan_repo_context(
    repo_path: Path | str,
    *,
    max_files: int = 200,
    constraints: Sequence[str] = (),
) -> RepoContext:
    if max_files < 0:
        raise ValueError(f"max_files must be >= 0: {max_files}")
    if isinstance(constraints, str):
        raise TypeError("constraints must be a sequence of strings, not a string")
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    paths = [
        path
        for path in map(PurePosixPath, _git_files(root) or _walk_files(root))
        if _SKIPPED_DIRECTORIES.isdisjoint(path.parts)
    ]
    # the shallowest files say most about a repository, so they are cut last
    paths.sort(key=lambda path: (len(path.parts), path))
    shown = sorted(paths[:max_files])
    return RepoContext(
        summary=_summarize(root.name, paths, len(shown)),
        files=tuple(map(str, shown)),
        constraints=tuple(constraints),
    )


def _git_files(root: Path) -> list[str]:
    # tracked files only, because a worktree has no others; empty when root is
    # not in a repository
    env = {
        name: value for name, value in os.environ.items() if name not in _STRIPPED_ENV
    }
    try:
        listing = subprocess.run(
            ("git", "-c", "core.fsmonitor=false", "ls-files", "-z"),
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
    except OSError:
        return []
    if listing.returncode != 0:
        return []
    names = listing.stdout.decode("utf-8", "replace").split("\0")
    # a conflicted file is listed once per side
    return list(dict.fromkeys(name for name in names if name))


def _walk_files(root: Path) -> list[str]:
    files: list[str] = []
    for directory, subdirectories, names in os.walk(root):
        # in place, so that walk does not descend into them
        subdirectories[:] = [
            name for name in subdirectories if name not in _SKIPPED_DIRECTORIES
        ]
        parent = Path(directory).relative_to(root)
        files += [(parent / name).as_posix() for name in names]
    return files


def _summarize(name: str, paths: Sequence[PurePosixPath], shown: int) -> str:
    # paths are ordered from the shallowest
    directories = Counter(path.parts[0] for path in paths if len(path.parts) > 1)
    breakdown = [
        f"{directory}/ ({count})" for directory, count in sorted(directories.items())
    ]
    top_level = len(paths) - directories.total()
    manifests = [str(path) for path in paths if path.name in _MANIFESTS]
    lines = [f"Repository {name}: {len(paths)} files, {top_level} at the top level."]
    if breakdown:
        lines.append(f"Top-level directories (files): {_join(breakdown)}")
    if manifests:
        lines.append(f"Manifests: {_join(manifests)}")
    if shown < len(paths):
        lines.append(f"The file list shows {shown} of {len(paths)} files.")
    return "\n".join(lines)


def _join(items: Sequence[str]) -> str:
    text = ", ".join(items[:_MAX_SUMMARY_ITEMS])
    hidden = len(items) - _MAX_SUMMARY_ITEMS
    return f"{text}, and {hidden} more" if hidden > 0 else text
