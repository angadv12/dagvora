import asyncio
import hashlib
import os
import re
import shutil
import signal
import uuid
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .exceptions import DagvoraError

# how long a signalled process group gets to exit and flush its output
_KILL_GRACE_S = 2.0
_MAX_OUTPUT_BYTES = 1_000_000
_MAX_NAME_LENGTH = 60

# these bind git to a repository or identity other than the one we ask for,
# for example when dagvora itself runs inside a git hook
_STRIPPED_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_AUTHOR_DATE",
        "GIT_AUTHOR_EMAIL",
        "GIT_AUTHOR_NAME",
        "GIT_COMMITTER_DATE",
        "GIT_COMMITTER_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_WORK_TREE",
        # model-written code runs in these processes and must not see our keys
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    }
)

# user config that would prompt, spawn daemons, stash someone's changes, or
# silently resolve a conflict we need to report
_GIT_CONFIG = (
    "commit.gpgSign=false",
    "core.fsmonitor=false",
    "core.hooksPath=/dev/null",
    "gc.auto=0",
    "maintenance.auto=false",
    "merge.autoStash=false",
    "rerere.enabled=false",
)
_GIT = ("git", *(part for item in _GIT_CONFIG for part in ("-c", item)))

_DEFAULT_AUTHOR_NAME = "Dagvora Worker"
_DEFAULT_AUTHOR_EMAIL = "dagvora@local"


class WorktreeError(DagvoraError):
    pass


class MergeConflictError(WorktreeError):
    def __init__(
        self, task_id: str, source_ref: str, conflicted_files: Sequence[str]
    ) -> None:
        self.task_id = task_id
        self.source_ref = source_ref
        self.conflicted_files = tuple(conflicted_files)
        super().__init__(
            f"merge conflict for task {task_id} merging {source_ref}: "
            + ", ".join(self.conflicted_files)
        )


class VerificationError(WorktreeError):
    def __init__(
        self,
        command: Sequence[str],
        exit_code: int,
        stdout: str,
        stderr: str,
        *,
        timed_out: bool = False,
    ) -> None:
        self.command = tuple(command)
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        outcome = "timed out" if timed_out else f"exited with {exit_code}"
        detail = (stderr.strip() or stdout.strip())[-500:]
        super().__init__(
            f"verification {outcome}: {' '.join(self.command)}"
            + (f"\n{detail}" if detail else "")
        )


@dataclass(frozen=True)
class TaskWorktree:
    task_id: str
    path: Path
    branch: str
    base_ref: str


@dataclass(frozen=True)
class CommitResult:
    committed: bool
    # the branch head after the call, whether or not a commit was made
    sha: str | None
    files_changed: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class CommandResult:
    command: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class _OutputBuffer:
    # keeps the end of the output, where failures are reported
    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self._data = bytearray()
        self._dropped = False

    async def drain(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(65536):
            self._data.extend(chunk)
            if self._limit is not None and len(self._data) > self._limit:
                del self._data[: -self._limit]
                self._dropped = True

    def text(self) -> str:
        text = self._data.decode("utf-8", errors="replace")
        return f"[earlier output truncated]\n{text}" if self._dropped else text


def _child_env(cwd: Path) -> dict[str, str]:
    env = {
        name: value for name, value in os.environ.items() if name not in _STRIPPED_ENV
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    # a worktree that lost its .git file must not resolve to the repository
    # that contains the worktree root
    env["GIT_CEILING_DIRECTORIES"] = str(cwd.parent)
    # bytecode written by a check would be committed and conflict on merge
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


async def run_process(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float | None = None,
    max_output_bytes: int | None = _MAX_OUTPUT_BYTES,
) -> CommandResult:
    if isinstance(command, str) or not command:
        raise ValueError("command must be a non-empty sequence of arguments")
    argv = tuple(command)
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=_child_env(cwd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # its own process group, so a timeout also reaches grandchildren
            start_new_session=True,
        )
    except OSError as error:
        # the shell convention for a command that could not be started
        return CommandResult(argv, 127, "", f"cannot run {argv[0]}: {error}")
    assert process.stdout is not None and process.stderr is not None
    stdout, stderr = _OutputBuffer(max_output_bytes), _OutputBuffer(max_output_bytes)
    streams = (process.stdout, process.stderr)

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
        await asyncio.wait_for(finish(), timeout_s)
    except TimeoutError:
        timed_out = True
        await stop(signal.SIGTERM)
    finally:
        # also covers cancellation and background processes left by the command
        await stop(signal.SIGKILL)
    exit_code = process.returncode
    return CommandResult(
        argv,
        exit_code if exit_code is not None else -signal.SIGKILL,
        stdout.text(),
        stderr.text(),
        timed_out,
    )


def _safe_name(raw: str) -> str:
    # letters, digits, dash and underscore are valid in every ref and filename
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-")[:_MAX_NAME_LENGTH]
    return safe if safe == raw else _with_digest(safe or "task", raw)


def _with_digest(safe: str, raw: str) -> str:
    # keeps ids that sanitize to the same text apart
    return f"{safe}-{hashlib.sha256(raw.encode()).hexdigest()[:8]}"


def _split_nul(output: str) -> tuple[str, ...]:
    return tuple(sorted(name for name in output.split("\0") if name))


class WorktreeManager:
    def __init__(
        self,
        repo_path: Path | str,
        *,
        run_id: str | None = None,
        worktree_root: Path | str | None = None,
    ) -> None:
        self._repo = Path(repo_path).resolve()
        # .git is a file when the repository is itself a linked worktree
        if not (self._repo / ".git").exists():
            raise WorktreeError(f"not the root of a git repository: {self._repo}")
        self._run_id = _safe_name(run_id) if run_id else uuid.uuid4().hex[:8]
        self._branch_prefix = f"dagvora/{self._run_id}/"
        self._owns_root = worktree_root is None
        self._root = (
            self._repo / ".dagvora" / "worktrees" / self._run_id
            if worktree_root is None
            else Path(worktree_root).resolve()
        )
        # safe names never contain a dot, so this cannot collide with a task
        self._integration_root = self._root / f".integration-{self._run_id}"
        self._names: dict[str, str] = {}
        # held for every change to shared refs or worktree metadata; work inside
        # one worktree has its own index and branch and does not need it
        self._lock = asyncio.Lock()

    @property
    def repo_path(self) -> Path:
        return self._repo

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def worktree_root(self) -> Path:
        return self._root

    async def create_worktree(
        self,
        task_id: str,
        *,
        base_ref: str = "HEAD",
        merge_refs: Sequence[str] = (),
        # discards whatever an earlier attempt at this task left behind, even
        # its commits, instead of failing because it exists
        replace_existing: bool = False,
    ) -> TaskWorktree:
        name = await self._claim_name(task_id)
        worktree = TaskWorktree(
            task_id=task_id,
            path=self._root / name,
            branch=self._branch_prefix + name,
            base_ref=base_ref,
        )
        # resolve every ref first, so a missing one creates nothing
        base_sha = await self._resolve_commit(base_ref)
        sources = [
            (ref, await self._resolve_commit(ref)) for ref in dict.fromkeys(merge_refs)
        ]
        async with self._lock:
            if replace_existing:
                await self._discard_leftovers(worktree)
            elif worktree.path.exists() or await self._branch_exists(worktree.branch):
                raise WorktreeError(f"worktree already exists for task {task_id}")
            self._prepare_root()
            try:
                await self._git(
                    "worktree",
                    "add",
                    "--no-track",
                    "-b",
                    worktree.branch,
                    str(worktree.path),
                    base_sha,
                )
            except BaseException:
                await self._remove(worktree.path)
                await self._delete_branches(worktree.branch)
                raise
        try:
            for ref, sha in sources:
                await self._merge(
                    worktree.path, task_id, ref, sha, into=worktree.branch
                )
        except BaseException:
            await self.cleanup_worktree(worktree, delete_branch=True)
            raise
        return worktree

    async def discover_branches(self, task_ids: Iterable[str]) -> dict[str, str]:
        # read from git, so a new manager with the same run id finds the work of
        # one that died; a branch can also belong to an unfinished attempt, so
        # only the caller knows which tasks completed
        names = await self._branch_names()
        found: dict[str, str] = {}
        for task_id in task_ids:
            name = self._name_for(task_id, names)
            if name in names:
                self._names[task_id] = name
                found[task_id] = self._branch_prefix + name
        return found

    async def commit_changes(
        self,
        worktree: TaskWorktree,
        message: str,
        *,
        author_name: str = _DEFAULT_AUTHOR_NAME,
        author_email: str = _DEFAULT_AUTHOR_EMAIL,
    ) -> CommitResult:
        path = worktree.path
        # a worker can run git itself; a commit made off the task branch would
        # be invisible to dependents
        head = await self._git("symbolic-ref", "--quiet", "HEAD", cwd=path, check=False)
        if head.stdout.strip() != f"refs/heads/{worktree.branch}":
            raise WorktreeError(
                f"worktree for task {worktree.task_id} is not on {worktree.branch}"
            )
        status = await self._git(
            "status", "--porcelain", "--untracked-files=all", cwd=path
        )
        files: tuple[str, ...] = ()
        if status.stdout:
            await self._git("add", "--all", cwd=path)
            staged = await self._git(
                "diff", "--cached", "--name-only", "--no-renames", "-z", cwd=path
            )
            files = _split_nul(staged.stdout)
        if not files:
            sha = await self._resolve_commit("HEAD", cwd=path)
            return CommitResult(False, sha, (), "no changes")
        await self._git(
            "-c",
            f"user.name={author_name}",
            "-c",
            f"user.email={author_email}",
            "commit",
            "--quiet",
            "-m",
            message,
            cwd=path,
        )
        sha = await self._resolve_commit("HEAD", cwd=path)
        noun = "file" if len(files) == 1 else "files"
        return CommitResult(True, sha, files, f"{len(files)} {noun} changed")

    async def run_verification(
        self,
        worktree: TaskWorktree,
        command: Sequence[str],
        *,
        timeout_s: float = 120.0,
    ) -> CommandResult:
        return await run_process(command, cwd=worktree.path, timeout_s=timeout_s)

    async def merge_to_branch(self, worktree: TaskWorktree, target_branch: str) -> str:
        async with self._lock:
            # needs only the task branch, so it works after the task's worktree
            # has been cleaned up
            source = await self._resolve_commit(f"refs/heads/{worktree.branch}")
            target = await self._resolve_commit(f"refs/heads/{target_branch}")
            self._prepare_root()
            path = self._integration_root / uuid.uuid4().hex[:8]
            try:
                await self._git("worktree", "add", "--detach", str(path), target)
                await self._merge(
                    path,
                    worktree.task_id,
                    worktree.branch,
                    source,
                    into=target_branch,
                )
                merged = await self._resolve_commit("HEAD", cwd=path)
            finally:
                await self._remove(path)
                with suppress(OSError):
                    self._integration_root.rmdir()
            if merged != target:
                await self._advance_branch(target_branch, target, merged)
            return merged

    async def cleanup_worktree(
        self, worktree: TaskWorktree, *, delete_branch: bool = False
    ) -> None:
        async with self._lock:
            await self._remove(worktree.path)
            if delete_branch:
                await self._delete_branches(worktree.branch)

    async def cleanup_run(self, *, delete_branches: bool = False) -> None:
        async with self._lock:
            # read from git rather than memory, so a new manager with the same
            # run id can clean up after one that died
            own_paths = {self._root / name for name in self._names.values()}
            for path, branch in await self._list_worktrees():
                if (
                    path in own_paths
                    or path.is_relative_to(self._integration_root)
                    or (branch or "").startswith(self._branch_prefix)
                ):
                    await self._remove(path)
            await self._git("worktree", "prune")
            with suppress(OSError):
                self._integration_root.rmdir()
            if self._owns_root:
                with suppress(OSError):
                    self._root.rmdir()
            if delete_branches:
                await self._delete_branches(
                    *(self._branch_prefix + name for name in await self._branch_names())
                )

    async def _claim_name(self, task_id: str) -> str:
        if task_id not in self._names:
            existing = await self._branch_names()
            # no await between choosing and claiming, so names stay distinct
            self._names[task_id] = self._name_for(task_id, existing)
        return self._names[task_id]

    def _name_for(self, task_id: str, existing: set[str]) -> str:
        if task_id in self._names:
            return self._names[task_id]
        name = _safe_name(task_id)
        distinct = _with_digest(name, task_id)
        # "A" and "a" are one path on a case-insensitive filesystem; the names
        # in git count too, so a resumed run gives each task the name it had
        # whatever order the tasks come back in
        taken = {used.casefold() for used in self._names.values()}
        taken |= {other.casefold() for other in existing if other != name}
        if distinct in existing or name.casefold() in taken:
            return distinct
        return name

    async def _branch_names(self) -> set[str]:
        # the run's branches, without the prefix they share
        refs = await self._git(
            "for-each-ref",
            "--format=%(refname:lstrip=2)",
            f"refs/heads/{self._branch_prefix}",
        )
        return {
            branch.removeprefix(self._branch_prefix)
            for branch in refs.stdout.splitlines()
        }

    async def _discard_leftovers(self, worktree: TaskWorktree) -> None:
        # the caller holds the lock
        registered = await self._list_worktrees()
        if (
            not self._owns_root
            and worktree.path.exists()
            and (worktree.path, worktree.branch) not in registered
        ):
            # a root the caller chose can hold other runs and other files
            raise WorktreeError(
                f"cannot replace {worktree.path}: not a worktree of {worktree.branch}"
            )
        for path, branch in registered:
            # the run that died may have used a different root
            if branch == worktree.branch and path != worktree.path:
                await self._remove(path)
        await self._remove(worktree.path)
        await self._delete_branches(worktree.branch)

    def _prepare_root(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        if self._owns_root:
            # keeps the worktrees out of the main checkout's status
            ignore = self._repo / ".dagvora" / ".gitignore"
            if not ignore.exists():
                ignore.write_text("*\n")

    async def _git(
        self, *args: str, cwd: Path | None = None, check: bool = True
    ) -> CommandResult:
        result = await run_process(
            (*_GIT, *args), cwd=cwd or self._repo, max_output_bytes=None
        )
        if check and result.exit_code != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise WorktreeError(
                f"git {' '.join(args)} exited with {result.exit_code}: {detail}"
            )
        return result

    async def _resolve_commit(self, ref: str, *, cwd: Path | None = None) -> str:
        # a leading dash would be read as an option
        if not ref.startswith("-"):
            result = await self._git(
                "rev-parse",
                "--verify",
                "--quiet",
                f"{ref}^{{commit}}",
                cwd=cwd,
                check=False,
            )
            if result.exit_code == 0:
                return result.stdout.strip()
        raise WorktreeError(f"not a commit: {ref}")

    async def _branch_exists(self, branch: str) -> bool:
        result = await self._git(
            "show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False
        )
        return result.exit_code == 0

    async def _merge(
        self, path: Path, task_id: str, ref: str, sha: str, *, into: str
    ) -> None:
        result = await self._git(
            "-c",
            f"user.name={_DEFAULT_AUTHOR_NAME}",
            "-c",
            f"user.email={_DEFAULT_AUTHOR_EMAIL}",
            "merge",
            "--no-edit",
            "--no-ff",
            "-m",
            f"Merge {ref} into {into}",
            sha,
            cwd=path,
            check=False,
        )
        if result.exit_code == 0:
            return
        unmerged = await self._git(
            "diff", "--name-only", "--diff-filter=U", "-z", cwd=path
        )
        # fails harmlessly when the merge never started
        await self._git("merge", "--abort", cwd=path, check=False)
        conflicted = _split_nul(unmerged.stdout)
        if conflicted:
            raise MergeConflictError(task_id, ref, conflicted)
        raise WorktreeError(
            f"cannot merge {ref} for task {task_id}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    async def _advance_branch(self, branch: str, old: str, new: str) -> None:
        for path, checked_out in await self._list_worktrees():
            if checked_out == branch and path.exists():
                # moving the ref alone would leave this checkout stale; a fast
                # forward updates its files, keeps unrelated uncommitted edits,
                # and refuses without changing anything if an edit overlaps
                await self._git("merge", "--ff-only", "--quiet", new, cwd=path)
                return
        # the old value makes this fail if the branch moved since the merge
        await self._git("update-ref", f"refs/heads/{branch}", new, old)

    async def _list_worktrees(self) -> list[tuple[Path, str | None]]:
        listing = await self._git("worktree", "list", "--porcelain")
        entries: list[tuple[Path, str | None]] = []
        for record in listing.stdout.split("\n\n"):
            fields = dict(
                line.partition(" ")[::2] for line in record.splitlines() if line
            )
            if "worktree" in fields:
                branch = fields.get("branch")
                entries.append(
                    (
                        Path(fields["worktree"]),
                        branch.removeprefix("refs/heads/") if branch else None,
                    )
                )
        return entries

    async def _remove(self, path: Path) -> None:
        # the second force also removes a locked worktree
        await self._git(
            "worktree", "remove", "--force", "--force", str(path), check=False
        )
        # git refuses paths it no longer tracks; never delete outside our root
        if path.exists() and self._root in path.parents:
            await asyncio.to_thread(shutil.rmtree, path, ignore_errors=True)
            # prune skips a locked entry, which a crash during worktree add leaves
            await self._git(
                "worktree", "remove", "--force", "--force", str(path), check=False
            )
        if path.exists():
            raise WorktreeError(f"cannot remove worktree: {path}")
        await self._git("worktree", "prune")

    async def _delete_branches(self, *branches: str) -> None:
        existing = [name for name in branches if await self._branch_exists(name)]
        if existing:
            await self._git("branch", "--quiet", "-D", "--", *existing)
