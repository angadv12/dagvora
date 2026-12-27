import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from dagvora.exceptions import DagvoraError
from dagvora.worktree import (
    CommitResult,
    MergeConflictError,
    TaskWorktree,
    VerificationError,
    WorktreeError,
    WorktreeManager,
    run_process,
)

# blocks until signalled, without sleeping
_BLOCK = "import signal; signal.pause()"


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=path, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _commit_all(path: Path, message: str) -> str:
    _git(path, "add", "--all")
    _git(
        path,
        *("-c", "user.name=Test", "-c", "user.email=test@local"),
        *("commit", "--quiet", "-m", message),
    )
    return _git(path, "rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def global_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # an empty global config, so nothing relies on the developer's identity
    config = tmp_path / "global.gitconfig"
    config.write_text("[user]\n\tuseConfigOnly = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return config


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "--quiet", "-b", "main")
    (path / "shared.txt").write_text("one\ntwo\nthree\n")
    _commit_all(path, "base")
    return path


async def _task(
    manager: WorktreeManager,
    task_id: str,
    files: dict[str, str],
    merge_refs: tuple[str, ...] = (),
) -> TaskWorktree:
    worktree = await manager.create_worktree(task_id, merge_refs=merge_refs)
    for name, content in files.items():
        (worktree.path / name).write_text(content)
    await manager.commit_changes(worktree, f"work on {task_id}")
    return worktree


def test_errors_are_dagvora_errors() -> None:
    assert issubclass(WorktreeError, DagvoraError)
    assert issubclass(MergeConflictError, WorktreeError)
    assert issubclass(VerificationError, WorktreeError)


def test_manager_rejects_a_directory_that_is_not_a_repository(tmp_path: Path) -> None:
    with pytest.raises(WorktreeError, match="not the root of a git repository"):
        WorktreeManager(tmp_path)


def test_default_root_is_per_run_and_hidden_from_status(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        other = WorktreeManager(repo)
        assert manager.run_id != other.run_id
        assert manager.worktree_root == repo / ".dagvora/worktrees" / manager.run_id

        worktree = await manager.create_worktree("A")
        assert worktree == TaskWorktree(
            task_id="A",
            path=manager.worktree_root / "A",
            branch=f"dagvora/{manager.run_id}/A",
            base_ref="HEAD",
        )
        assert _git(worktree.path, "branch", "--show-current") == worktree.branch
        assert _git(repo, "status", "--porcelain") == ""

    asyncio.run(scenario())


def test_custom_root_and_base_ref(repo: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        first = _git(repo, "rev-parse", "HEAD")
        (repo / "later.txt").write_text("later\n")
        _commit_all(repo, "later")

        manager = WorktreeManager(repo, run_id="r1", worktree_root=tmp_path / "trees")
        worktree = await manager.create_worktree("A", base_ref=first)
        assert worktree.path == tmp_path / "trees" / "A"
        assert worktree.branch == "dagvora/r1/A"
        assert not (worktree.path / "later.txt").exists()
        assert not (repo / ".dagvora").exists()

    asyncio.run(scenario())


def test_task_ids_become_safe_distinct_names(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo, run_id="r1")
        task_ids = [
            "a/b",
            "a b",
            "a-b",
            "A-B",
            "../../escape",
            "-D",
            "x.lock",
            "..",
            "é",
            "n" * 300,
        ]
        trees = [await manager.create_worktree(task_id) for task_id in task_ids]
        # casefold, because some filesystems ignore case
        assert len({str(tree.path).casefold() for tree in trees}) == len(task_ids)
        for tree in trees:
            assert tree.path.parent == manager.worktree_root
            assert tree.branch.startswith("dagvora/r1/")
            assert _git(tree.path, "branch", "--show-current") == tree.branch

    asyncio.run(scenario())


def test_duplicate_task_keeps_the_first_worktree(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        first = await _task(manager, "A", {"a.py": "a = 1\n"})
        with pytest.raises(WorktreeError, match="already exists"):
            await manager.create_worktree("A")
        assert (first.path / "a.py").read_text() == "a = 1\n"

    asyncio.run(scenario())


@pytest.mark.parametrize("ref", ["missing", "--all"])
def test_unknown_ref_creates_nothing(repo: Path, ref: str) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        with pytest.raises(WorktreeError, match="not a commit"):
            await manager.create_worktree("A", base_ref=ref)
        with pytest.raises(WorktreeError, match="not a commit"):
            await manager.create_worktree("A", merge_refs=[ref])
        assert _git(repo, "branch", "--list", "dagvora/*") == ""
        assert not manager.worktree_root.exists()

    asyncio.run(scenario())


def test_parallel_tasks_are_isolated(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        count = 12
        # every worktree exists before any commit, so all commits overlap
        barrier = asyncio.Barrier(count)

        async def work(index: int) -> tuple[TaskWorktree, CommitResult]:
            worktree = await manager.create_worktree(f"task-{index}")
            (worktree.path / "shared.txt").write_text(f"edit {index}\n")
            await barrier.wait()
            result = await manager.commit_changes(worktree, f"edit {index}")
            await manager.cleanup_worktree(worktree)
            return worktree, result

        done = await asyncio.gather(*(work(index) for index in range(count)))

        assert len({result.sha for _, result in done}) == count
        for index, (worktree, result) in enumerate(done):
            assert result.files_changed == ("shared.txt",)
            content = _git(repo, "show", f"{worktree.branch}:shared.txt")
            assert content == f"edit {index}"
        assert (repo / "shared.txt").read_text() == "one\ntwo\nthree\n"
        assert _git(repo, "status", "--porcelain") == ""

    asyncio.run(scenario())


def test_merge_refs_combine_both_parents(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        a = await _task(manager, "A", {"a.py": "a = 1\n"})
        b = await _task(manager, "B", {"b.py": "b = 2\n"})
        c = await manager.create_worktree("C", merge_refs=[a.branch, b.branch])
        assert (c.path / "a.py").read_text() == "a = 1\n"
        assert (c.path / "b.py").read_text() == "b = 2\n"
        subjects = _git(c.path, "log", "--first-parent", "--format=%s").splitlines()
        assert subjects == [
            f"Merge {b.branch} into {c.branch}",
            f"Merge {a.branch} into {c.branch}",
            "base",
        ]

    asyncio.run(scenario())


def test_merge_conflict_names_files_and_leaves_nothing_behind(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        a = await _task(manager, "A", {"shared.txt": "from a\n", "a.py": ""})
        b = await _task(manager, "B", {"shared.txt": "from b\n", "b.py": ""})
        with pytest.raises(MergeConflictError) as caught:
            await manager.create_worktree("C", merge_refs=[a.branch, b.branch])
        assert caught.value.task_id == "C"
        assert caught.value.source_ref == b.branch
        assert caught.value.conflicted_files == ("shared.txt",)
        assert not (manager.worktree_root / "C").exists()
        assert _git(repo, "branch", "--list", "dagvora/*/C") == ""

        # the task can be tried again once the conflict is gone
        assert await manager.create_worktree("C", merge_refs=[a.branch])

    asyncio.run(scenario())


def test_recorded_conflict_resolutions_are_not_reused(
    repo: Path, global_git_config: Path
) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        a = await _task(manager, "A", {"shared.txt": "from a\n"})
        b = await _task(manager, "B", {"shared.txt": "from b\n"})
        # teach rerere how to resolve this exact conflict
        with global_git_config.open("a") as config:
            config.write("[rerere]\n\tenabled = true\n\tautoUpdate = true\n")
        _git(repo, "checkout", "--quiet", "-b", "manual", a.branch)
        merge = subprocess.run(("git", "merge", b.branch), cwd=repo, check=False)
        assert merge.returncode != 0
        (repo / "shared.txt").write_text("resolved\n")
        _commit_all(repo, "resolved by hand")

        with pytest.raises(MergeConflictError) as caught:
            await manager.create_worktree("C", merge_refs=[a.branch, b.branch])
        assert caught.value.conflicted_files == ("shared.txt",)

    asyncio.run(scenario())


def test_commit_reports_every_kind_of_change(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        (worktree.path / "shared.txt").unlink()
        (worktree.path / "sub dir").mkdir()
        (worktree.path / "sub dir" / "né.py").write_text("x = 1\n")
        result = await manager.commit_changes(
            worktree, "change", author_name="Ada", author_email="ada@local"
        )
        assert result.committed
        assert result.sha == _git(repo, "rev-parse", worktree.branch)
        assert result.files_changed == ("shared.txt", "sub dir/né.py")
        assert result.summary == "2 files changed"
        author = _git(worktree.path, "log", "-1", "--format=%an <%ae> %cn %s")
        assert author == "Ada <ada@local> Ada change"

    asyncio.run(scenario())


def test_commit_with_no_changes(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        result = await manager.commit_changes(worktree, "nothing")
        head = _git(repo, "rev-parse", "HEAD")
        assert result == CommitResult(False, head, (), "no changes")

    asyncio.run(scenario())


def test_commit_refuses_a_worktree_that_left_its_branch(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        moved = await manager.create_worktree("moved")
        _git(moved.path, "checkout", "--quiet", "-b", "elsewhere")
        with pytest.raises(WorktreeError, match="is not on"):
            await manager.commit_changes(moved, "lost")

        # with no .git file, git must not fall through to the main checkout
        broken = await manager.create_worktree("broken")
        (broken.path / ".git").unlink()
        head = _git(repo, "rev-parse", "HEAD")
        with pytest.raises(WorktreeError, match="is not on"):
            await manager.commit_changes(broken, "wrong repository")
        assert _git(repo, "rev-parse", "HEAD") == head

    asyncio.run(scenario())


def test_verification_reports_exit_code_and_output(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        code = "import os, sys; print(os.getcwd()); sys.stderr.write('bad'); exit(3)"
        result = await manager.run_verification(worktree, [sys.executable, "-c", code])
        assert result.exit_code == 3
        assert result.stdout.strip() == str(worktree.path)
        assert result.stderr == "bad"
        assert not result.timed_out

        missing = await manager.run_verification(worktree, ["no-such-program"])
        assert missing.exit_code == 127
        assert "no-such-program" in missing.stderr

    asyncio.run(scenario())


def test_verification_timeout_stops_the_whole_process_group(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        # the background child holds the pipes, so this only returns if it dies too
        script = '"$0" -c "$1" & echo started; wait'
        result = await manager.run_verification(
            worktree, ["sh", "-c", script, sys.executable, _BLOCK], timeout_s=0.5
        )
        assert result.timed_out
        assert result.exit_code != 0
        assert result.stdout == "started\n"

    asyncio.run(scenario())


def test_run_process_rejects_bad_commands_and_keeps_the_end_of_output(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        for command in ("ls -la", []):
            with pytest.raises(ValueError, match="non-empty sequence"):
                await run_process(command, cwd=tmp_path)
        code = "print('x' * 200_000 + 'end')"
        result = await run_process(
            [sys.executable, "-c", code], cwd=tmp_path, max_output_bytes=10
        )
        assert result.stdout == "[earlier output truncated]\nxxxxxxend\n"

    asyncio.run(scenario())


def test_child_processes_do_not_see_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-key")
    code = "import os; print('secret-key' in os.environ.values())"
    result = asyncio.run(run_process([sys.executable, "-c", code], cwd=tmp_path))
    assert result.stdout == "False\n"


def test_merge_to_branch_that_is_not_checked_out(repo: Path) -> None:
    async def scenario() -> None:
        _git(repo, "branch", "release")
        (repo / "shared.txt").write_text("uncommitted\n")
        manager = WorktreeManager(repo)
        worktree = await _task(manager, "A", {"shared.txt": "from a\n"})
        # only the branch is needed
        await manager.cleanup_worktree(worktree)
        sha = await manager.merge_to_branch(worktree, "release")
        assert _git(repo, "rev-parse", "release") == sha
        assert _git(repo, "show", "release:shared.txt") == "from a"
        assert (repo / "shared.txt").read_text() == "uncommitted\n"
        # nothing new to merge the second time
        assert await manager.merge_to_branch(worktree, "release") == sha
        assert len(_git(repo, "worktree", "list").splitlines()) == 1

    asyncio.run(scenario())


def test_merge_to_checked_out_branch_keeps_unrelated_edits(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await _task(manager, "A", {"a.py": "a = 1\n"})
        (repo / "shared.txt").write_text("uncommitted\n")
        sha = await manager.merge_to_branch(worktree, "main")
        assert _git(repo, "rev-parse", "HEAD") == sha
        assert (repo / "a.py").read_text() == "a = 1\n"
        assert (repo / "shared.txt").read_text() == "uncommitted\n"
        assert _git(repo, "diff", "--name-only", "HEAD") == "shared.txt"

    asyncio.run(scenario())


def test_merge_to_checked_out_branch_refuses_to_overwrite_edits(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await _task(manager, "A", {"shared.txt": "from a\n"})
        (repo / "shared.txt").write_text("uncommitted\n")
        head = _git(repo, "rev-parse", "main")
        with pytest.raises(WorktreeError, match="shared.txt"):
            await manager.merge_to_branch(worktree, "main")
        assert _git(repo, "rev-parse", "main") == head
        assert (repo / "shared.txt").read_text() == "uncommitted\n"

    asyncio.run(scenario())


def test_merge_to_branch_conflict_changes_nothing(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        a = await _task(manager, "A", {"shared.txt": "from a\n"})
        b = await _task(manager, "B", {"shared.txt": "from b\n"})
        merged = await manager.merge_to_branch(a, "main")
        with pytest.raises(MergeConflictError) as caught:
            await manager.merge_to_branch(b, "main")
        assert caught.value.conflicted_files == ("shared.txt",)
        assert caught.value.source_ref == b.branch
        assert _git(repo, "rev-parse", "main") == merged
        assert _git(repo, "status", "--porcelain") == ""

        with pytest.raises(WorktreeError, match="not a commit"):
            await manager.merge_to_branch(a, "no-such-branch")

    asyncio.run(scenario())


def test_parallel_merges_to_one_branch_all_land(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        trees = [
            await _task(manager, name, {f"{name}.py": f"{name}\n"}) for name in "abcd"
        ]
        await asyncio.gather(*(manager.merge_to_branch(tree, "main") for tree in trees))
        assert sorted(path.name for path in repo.glob("*.py")) == [
            "a.py",
            "b.py",
            "c.py",
            "d.py",
        ]

    asyncio.run(scenario())


def test_cleanup_worktree_is_idempotent(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        (worktree.path / "untracked.txt").write_text("dirty\n")
        await manager.cleanup_worktree(worktree)
        await manager.cleanup_worktree(worktree)
        assert not worktree.path.exists()
        assert _git(repo, "rev-parse", "--verify", worktree.branch)
        for _ in range(2):
            await manager.cleanup_worktree(worktree, delete_branch=True)
        assert _git(repo, "branch", "--list", "dagvora/*") == ""

    asyncio.run(scenario())


def test_cleanup_never_deletes_outside_the_worktree_root(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        with pytest.raises(WorktreeError, match="cannot remove"):
            await manager.cleanup_worktree(TaskWorktree("A", repo, "main", "HEAD"))
        assert (repo / "shared.txt").exists()

    asyncio.run(scenario())


def test_cleanup_run_removes_only_its_own_run(repo: Path) -> None:
    async def scenario() -> None:
        mine = WorktreeManager(repo, run_id="mine")
        other = WorktreeManager(repo, run_id="other")
        for task_id in ("A", "B"):
            await mine.create_worktree(task_id)
        kept = await other.create_worktree("A")

        # a new manager with the same run id, as after a crash
        await WorktreeManager(repo, run_id="mine").cleanup_run()
        assert not mine.worktree_root.exists()
        assert len(_git(repo, "branch", "--list", "dagvora/mine/*").splitlines()) == 2

        for _ in range(2):
            await mine.cleanup_run(delete_branches=True)
        assert _git(repo, "branch", "--list", "dagvora/mine/*") == ""
        assert kept.path.exists()
        assert _git(repo, "rev-parse", "--verify", kept.branch)

    asyncio.run(scenario())


def test_cancelled_verification_stops_its_process(repo: Path) -> None:
    async def scenario() -> None:
        manager = WorktreeManager(repo)
        worktree = await manager.create_worktree("A")
        task = asyncio.create_task(
            manager.run_verification(worktree, [sys.executable, "-c", _BLOCK])
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(task, 0.2)
        assert task.cancelled()
        await manager.cleanup_worktree(worktree)
        assert not worktree.path.exists()

    asyncio.run(scenario())
