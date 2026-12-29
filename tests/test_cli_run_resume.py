import asyncio
import json
import logging
import re
import shlex
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

import dagvora
from dagvora import claude_cli, cli, codex_cli, planner, worker
from dagvora.persistence import (
    RunEvent,
    RunFinishedEvent,
    SQLiteEventStore,
    TaskCompletedEvent,
    TaskDispatchedEvent,
)
from dagvora.worktree import CommandResult

_AUTHOR = ("-c", "user.name=Test", "-c", "user.email=test@local")
# b and c both need a
_PLAN = {
    "tasks": [
        {"id": "a", "title": "Do a"},
        {"id": "b", "title": "Do b", "prerequisites": ["a"]},
        {"id": "c", "title": "Do c", "prerequisites": ["a"]},
    ]
}

# receives the worktree and the number of times the task has started, from 1
_Work = Callable[[Path, int], Any]


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=path, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _files(repo: Path, ref: str) -> set[str]:
    return set(_git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())


class _Claude:
    # stands in for the claude process, below everything the cli builds
    def __init__(self) -> None:
        self.plan: Any = _PLAN
        self.work: dict[str, _Work] = {}
        self.starts: list[str] = []
        self.planner_argv: list[tuple[str, ...]] = []
        self.worker_argv: list[tuple[str, ...]] = []

    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        assert cwd is not None
        if "--json-schema" in argv:
            self.planner_argv.append(tuple(argv))
            return self._reply(argv, structured_output=self.plan)
        self.worker_argv.append(tuple(argv))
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


class _Codex(_Claude):
    # the same for the codex process
    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        stdin_text: str,
        timeout_s: float,
    ) -> CommandResult:
        assert cwd is not None
        if "--output-schema" in argv:
            self.planner_argv.append(tuple(argv))
            return self._say(argv, json.dumps(self.plan))
        self.worker_argv.append(tuple(argv))
        task_id = cwd.name
        self.starts.append(task_id)
        (cwd / f"{task_id}.txt").write_text(task_id)
        if task_id in self.work:
            self.work[task_id](cwd, self.starts.count(task_id))
        return self._say(argv, "done")

    def _say(self, argv: Sequence[str], text: str) -> CommandResult:
        # a million fresh tokens, so the cost is the model's input price
        usage = {"input_tokens": 1_000_000, "output_tokens": 0}
        events = (
            {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": usage},
        )
        return CommandResult(tuple(argv), 0, "\n".join(map(json.dumps, events)), "")


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "global.gitconfig"
    config.write_text("[user]\n\tuseConfigOnly = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> _Claude:
    fake = _Claude()
    monkeypatch.setattr(claude_cli, "_run_claude", fake)
    return fake


@pytest.fixture
def codex(monkeypatch: pytest.MonkeyPatch) -> _Codex:
    fake = _Codex()
    monkeypatch.setattr(codex_cli, "_run_codex", fake)
    return fake


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "--quiet", "-b", "main")
    (path / "base.txt").write_text("base\n")
    _git(path, "add", "--all")
    _git(path, *_AUTHOR, "commit", "--quiet", "-m", "base")
    return path


def _run(repo: Path, *flags: str) -> int:
    return cli.main(["run", "Build it", "--repo", str(repo), "--no-tui", *flags])


def _events(repo: Path) -> list[RunEvent]:
    with SQLiteEventStore(repo / ".dagvora" / "runs.db") as store:
        (run_id,) = store.list_runs()
        return store.load(run_id)


def _printed_command(output: str) -> list[str]:
    # what someone who pastes the printed command would run
    (line,) = re.findall(r"dagvora (resume .*)", output)
    return shlex.split(line)


def _after(argv: Sequence[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _fail(path: Path, start: int) -> None:
    raise RuntimeError(f"boom {start}")


def _fail_once(path: Path, start: int) -> None:
    if start == 1:
        raise RuntimeError("boom")


async def _interrupt_once(path: Path, start: int) -> None:
    if start == 1:
        # ctrl-c while the worker is busy
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()


# run


def test_plan_only_prints_the_plan_and_runs_nothing(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, "--plan-only") == 0
    output = capsys.readouterr().out

    assert "Tasks (3):\n  a: Do a\n  b: Do b\n  c: Do c\n" in output
    assert "Dependencies (2):\n  a -> b\n  a -> c\n" in output
    assert claude.worker_argv == []
    assert _git(repo, "branch", "--list", "dagvora/*") == ""
    # the event log must not make the repository look changed
    assert _git(repo, "status", "--porcelain") == ""


def test_a_stored_plan_can_be_carried_out_later(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, "--plan-only", "--merge", "main") == 0
    command = _printed_command(capsys.readouterr().out)

    assert cli.main(command) == 0
    assert sorted(claude.starts) == ["a", "b", "c"]
    assert len(claude.planner_argv) == 1
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_run_verifies_commits_and_merges(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "branch", "target")
    before = _git(repo, "rev-parse", "main")
    # the check sees the prerequisite's work next to the task's own
    check = "import pathlib; assert pathlib.Path('a.txt').read_text() == 'a'"
    verify = shlex.join([sys.executable, "-c", check])
    assert _run(repo, "--verify", verify, "--merge", "target") == 0
    output = capsys.readouterr().out

    assert _files(repo, "target") == {"base.txt", "a.txt", "b.txt", "c.txt"}
    assert _git(repo, "rev-parse", "main") == before
    merged = re.findall(r"merged (\w) into target", output)
    assert merged[0] == "a"
    assert sorted(merged) == ["a", "b", "c"]
    assert "Merged into target." in output

    events = _events(repo)
    assert isinstance(events[-1], RunFinishedEvent)
    assert events[-1].completed == ("a", "b", "c")
    run_id = events[0].run_id
    assert f"Event log: {repo / '.dagvora' / 'runs.db'}\nRun ID: {run_id}\n" in output
    subject = _git(repo, "log", "-1", "--format=%s", f"dagvora/{run_id}/a")
    assert subject == "Do a"
    # the worktrees are gone, and only the main checkout is left
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_run_without_merge_says_how_to_merge(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo) == 0
    command = _printed_command(capsys.readouterr().out)
    assert _files(repo, "main") == {"base.txt"}
    assert command[-2:] == ["--merge", "BRANCH"]
    claude.starts.clear()

    assert cli.main([*command[:-1], "main"]) == 0
    output = capsys.readouterr().out
    assert "already finished: 3 tasks completed" in output
    assert claude.starts == []
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_run_passes_its_flags_to_claude(claude: _Claude, repo: Path) -> None:
    flags = ["--model", "opus", "--planner-model", "haiku", "--effort", "low"]
    assert _run(repo, *flags, "--permission-mode", "dontAsk") == 0

    (planning,), working = claude.planner_argv, claude.worker_argv[0]
    assert planning[planning.index("--model") + 1] == "haiku"
    assert working[working.index("--model") + 1] == "opus"
    assert working[working.index("--permission-mode") + 1] == "dontAsk"
    for argv in (planning, working):
        assert argv[argv.index("--effort") + 1] == "low"


def test_run_finds_the_root_from_a_subdirectory(claude: _Claude, repo: Path) -> None:
    (repo / "src").mkdir()
    assert _run(repo / "src", "--plan-only") == 0
    assert (repo / ".dagvora" / "runs.db").is_file()


def test_run_creates_the_directory_of_a_chosen_log(
    claude: _Claude, repo: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "logs" / "deep" / "runs.db"
    assert _run(repo, "--plan-only", "--db", str(db_path)) == 0
    assert db_path.is_file()


def test_run_shows_what_planning_and_work_used(
    claude: _Claude, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usages: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli.LiveTerminalUI, "set_usage", lambda self, **usage: usages.append(usage)
    )
    assert _run(repo, "--concurrency", "1") == 0

    assert usages[-1] == {"input_tokens": 400, "output_tokens": 40, "cost_usd": 1.0}
    costs = [usage["cost_usd"] for usage in usages]
    assert costs == sorted(costs)
    assert set(costs) == {0.0, 0.25, 0.5, 0.75, 1.0}


def test_run_works_in_the_live_view(
    claude: _Claude, repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(
        cli, "_terminal_ui", lambda _: cli.LiveTerminalUI(interactive=True)
    )
    claude.work["b"] = lambda *_: logging.getLogger("dagvora.x").warning("odd")
    assert cli.main(["run", "Build it", "--repo", str(repo)]) == 0
    captured = capsys.readouterr()

    assert "Done 3/3" in captured.out
    # stderr would be drawn across the view
    assert "warning: odd" in captured.out
    assert captured.err == ""
    assert logging.getLogger("dagvora").handlers == []


# warnings


def test_run_warns_about_an_api_key(
    claude: _Claude,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(repo, "--plan-only") == 0
    assert "warning" not in capsys.readouterr().out

    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-key")
    assert _run(repo, "--plan-only") == 0
    output = capsys.readouterr().out
    assert "warning: ANTHROPIC_API_KEY is set" in output
    assert "secret-key" not in output


def test_run_warns_about_uncommitted_changes(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "base.txt").write_text("edited\n")
    assert _run(repo, "--plan-only") == 0
    assert "warning: uncommitted changes" in capsys.readouterr().out


# failures


def test_a_rejected_plan_fails_cleanly(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.plan = {"tasks": [{"id": "a", "title": "A", "prerequisites": ["nope"]}]}
    assert _run(repo, "--max-repairs", "1") == 1
    captured = capsys.readouterr()

    assert "plan attempt 1:" in captured.out
    assert "plan attempt 2:" in captured.out
    assert "phase: Plan failed" in captured.out
    assert "planning failed after 2 attempt(s)" in captured.err
    assert "nope" in captured.err
    assert "dagvora resume" not in captured.out
    assert claude.worker_argv == []


def test_a_failed_task_leaves_a_command_that_finishes_the_run(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.work["b"] = _fail
    verify = f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(0)'"
    flags = ["--retries", "0", "--merge", "main", "--verify", verify]
    assert _run(repo, *flags) == 1
    output = capsys.readouterr().out
    run_id = _events(repo)[0].run_id
    db_path = repo / ".dagvora" / "runs.db"

    assert "Failed tasks:\n  b:\n    RuntimeError: boom 1\n" in output
    assert f"dagvora resume {db_path} {run_id} --repo {repo}" in output
    assert _files(repo, "main") == {"base.txt"}

    # the pasted command keeps the flags, and tries the failed task again
    command = _printed_command(output)
    parsed = cli._parser().parse_args(command)
    assert parsed.verify == (sys.executable, "-c", "import sys; sys.exit(0)")
    del claude.work["b"]
    claude.starts.clear()
    assert cli.main([*command, "--no-tui"]) == 0
    assert "trying failed tasks again: b" in capsys.readouterr().out
    assert claude.starts == ["b"]
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_resume_reports_a_task_that_fails_again(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.work["a"] = _fail
    assert _run(repo) == 1
    command = _printed_command(capsys.readouterr().out)

    assert cli.main(command) == 1
    output = capsys.readouterr().out
    # the default single retry applies to each invocation
    assert claude.starts == ["a"] * 4
    assert "boom 4" in output
    assert _printed_command(output) == command


def test_a_failed_verification_fails_the_task(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check = "import sys; print('2 tests failed'); sys.exit(1)"
    verify = shlex.join([sys.executable, "-c", check])
    assert _run(repo, "--verify", verify, "--retries", "0") == 1
    output = capsys.readouterr().out

    assert "VerificationError: verification exited with 1" in output
    assert "\n    2 tests failed\n" in output
    assert claude.starts == ["a"]


def test_a_retry_recovers_within_one_run(claude: _Claude, repo: Path) -> None:
    claude.work["a"] = _fail_once
    assert _run(repo) == 0
    assert claude.starts.count("a") == 2


def test_the_budget_stops_the_run_and_resume_continues_it(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flags = ["--max-budget-usd", "0.3", "--concurrency", "1"]
    assert _run(repo, *flags) == 1
    output = capsys.readouterr().out
    assert claude.starts == ["a", "b"]
    assert "The budget ran out" in output

    assert cli.main([*_printed_command(output), "--no-tui"]) == 0
    assert claude.starts == ["a", "b", "c"]


def test_a_merge_conflict_can_be_resolved_and_continued(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for task_id in ("b", "c"):
        claude.work[task_id] = lambda path, _: (path / "same.txt").write_text(path.name)
    assert _run(repo, "--merge", "main") == 1
    output = capsys.readouterr().out
    assert "Merging stopped: merge conflict for task" in output
    assert "same.txt" in output

    (branch,) = set(re.findall(r"merging (dagvora/\S+):", output))
    _git(repo, *_AUTHOR, "merge", "--quiet", "-X", "ours", branch)
    claude.starts.clear()
    assert cli.main(_printed_command(output)) == 0
    assert claude.starts == []
    assert _files(repo, "main") >= {"a.txt", "b.txt", "c.txt", "same.txt"}


# resume


def test_resume_finishes_an_interrupted_run(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.work["b"] = _interrupt_once
    assert _run(repo, "--concurrency", "1", "--merge", "main") == 130
    output = capsys.readouterr().out
    assert "phase: Stopped (CancelledError)" in output
    interrupted = _events(repo)
    assert not isinstance(interrupted[-1], RunFinishedEvent)
    assert claude.starts == ["a", "b"]

    assert cli.main([*_printed_command(output), "--no-tui"]) == 0
    output = capsys.readouterr().out
    assert claude.starts == ["a", "b", "b", "c"]
    assert "1/3 tasks completed" in output
    # a was finished by the first process, so only git knows its branch
    assert "merged a into main" in output
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}

    events = _events(repo)
    assert events[: len(interrupted)] == interrupted
    completed = [e.task_id for e in events if isinstance(e, TaskCompletedEvent)]
    assert completed == ["a", "b", "c"]
    attempts = [
        (e.task_id, e.attempt) for e in events if isinstance(e, TaskDispatchedEvent)
    ]
    assert attempts == [("a", 1), ("b", 1), ("b", 2), ("c", 1)]


def test_an_interrupted_plan_leaves_nothing_to_resume(
    claude: _Claude,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def interrupted(*_: Any, **__: Any) -> CommandResult:
        await _interrupt_once(repo, 1)
        raise AssertionError("not cancelled")

    monkeypatch.setattr(claude_cli, "_run_claude", interrupted)
    assert _run(repo) == 130
    output = capsys.readouterr().out
    assert "nothing to resume" in output
    assert "dagvora resume" not in output


def test_resume_of_a_finished_run_does_nothing(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo) == 0
    events = _events(repo)
    claude.starts.clear()
    capsys.readouterr()

    db_path = str(repo / ".dagvora" / "runs.db")
    assert cli.main(["resume", db_path, events[0].run_id, "--repo", str(repo)]) == 0
    assert "already finished: 3 tasks completed" in capsys.readouterr().out
    assert claude.starts == []
    assert _events(repo) == events


def test_resume_reports_a_missing_log_or_run(
    claude: _Claude, repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no.db"
    assert cli.main(["resume", str(missing), "r"]) == 1
    assert f"no such file: {missing}" in capsys.readouterr().err
    assert not missing.exists()

    assert _run(repo, "--plan-only") == 0
    capsys.readouterr()
    db_path = str(repo / ".dagvora" / "runs.db")
    assert cli.main(["resume", db_path, "nope", "--repo", str(repo)]) == 1
    assert "no run nope" in capsys.readouterr().err


def test_resume_warns_when_completed_work_is_missing(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.work["b"] = _fail
    assert _run(repo, "--retries", "0") == 1
    command = _printed_command(capsys.readouterr().out)
    _git(repo, "branch", "-D", f"dagvora/{command[2]}/c")

    cli.main([*command, "--no-tui"])
    assert "has no branch for completed tasks: c;" in capsys.readouterr().out


# bad input


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--merge", "nope"], "no branch nope"),
        (["--backend", "anthropic", "--effort", "low"], "--effort works only with"),
        (["--backend", "anthropic"], "needs ANTHROPIC_API_KEY"),
    ],
)
def test_run_rejects_options_before_planning(
    claude: _Claude,
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    message: str,
) -> None:
    assert _run(repo, *flags) == 1
    assert message in capsys.readouterr().err
    assert claude.planner_argv == []
    assert not (repo / ".dagvora").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--concurrency", "0"],
        ["--retries", "-1"],
        ["--timeout", "0"],
        ["--timeout", "nan"],
        ["--max-budget-usd", "0"],
        ["--max-repairs", "-1"],
        ["--verify", ""],
        ["--verify", "echo 'open"],
        ["--permission-mode", "plan"],
    ],
)
def test_run_rejects_invalid_values(
    claude: _Claude, repo: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        _run(repo, *flags)
    assert exited.value.code == 2
    assert f"argument {flags[0]}" in capsys.readouterr().err


def test_run_needs_a_repository_with_a_commit(
    claude: _Claude, tmp_path: Path, capsys: pytest.CaptureFixture[str]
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
        assert _run(path) == 1
        assert message in capsys.readouterr().err
    assert claude.planner_argv == []


def test_run_leaves_an_unrelated_database_alone(
    claude: _Claude, repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other.db"
    other.write_text("not a database, and long enough to have a header" * 3)
    before = other.read_bytes()

    assert _run(repo, "--db", str(other)) == 1
    assert "file is not a database" in capsys.readouterr().err
    assert other.read_bytes() == before


# the anthropic backend


def test_run_and_resume_with_the_anthropic_backend(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    models: list[str] = []

    def plan(request: Any, _: float) -> bytes:
        models.append(json.loads(request.data)["model"])
        block = {"type": "tool_use", "name": "submit_plan", "input": _PLAN}
        body = {"content": [block], "usage": usage, "stop_reason": "tool_use"}
        return json.dumps(body).encode()

    def work(self: Any, url: str, headers: Any, payload: Any) -> dict[str, Any]:
        models.append(payload["model"])
        content = [{"type": "text", "text": "done"}]
        return {"content": content, "usage": usage, "stop_reason": "end_turn"}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setattr(planner, "_urllib_transport", plan)
    monkeypatch.setattr(worker.AnthropicAgentBackend, "_post", work)
    # each task costs $2, so the second one exceeds the budget
    flags = ["--backend", "anthropic", "--concurrency", "1", "--max-budget-usd", "3"]
    assert _run(repo, *flags) == 1
    output = capsys.readouterr().out
    assert models == ["claude-sonnet-5-6"] * 3
    assert "warning" not in output

    assert cli.main([*_printed_command(output), "--no-tui", "--merge", "main"]) == 0
    assert models == ["claude-sonnet-5-6"] * 4
    assert "a has nothing new to merge" in capsys.readouterr().out


# the codex backend

_CODEX = ("--backend", "codex-cli")
_BYPASS = "--dangerously-bypass-approvals-and-sandbox"


def test_run_with_the_codex_backend_uses_its_defaults(
    codex: _Codex,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # it matters only to claude
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert _run(repo, *_CODEX, "--merge", "main") == 0
    assert "warning" not in capsys.readouterr().out

    assert sorted(codex.starts) == ["a", "b", "c"]
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}
    for argv in (*codex.planner_argv, *codex.worker_argv):
        # without a model codex would pick a costlier one
        assert _after(argv, "-m") == "gpt-6.2-sol"
        assert "--effort" not in argv
    assert _after(codex.planner_argv[0], "--sandbox") == "read-only"
    assert _after(codex.worker_argv[0], "--sandbox") == "workspace-write"


def test_run_passes_models_and_effort_to_codex(codex: _Codex, repo: Path) -> None:
    flags = ["--model", "gpt-6-luna", "--planner-model", "gpt-6.3-astra"]
    assert _run(repo, *_CODEX, *flags, "--effort", "high") == 0

    (planning,), working = codex.planner_argv, codex.worker_argv[0]
    assert _after(planning, "-m") == "gpt-6.3-astra"
    assert _after(working, "-m") == "gpt-6-luna"
    assert _after(planning, "--effort") == _after(working, "--effort") == "high"


def test_the_codex_planner_uses_the_model_of_the_workers(
    codex: _Codex, repo: Path
) -> None:
    assert _run(repo, *_CODEX, "--model", "gpt-6-luna", "--plan-only") == 0
    assert _after(codex.planner_argv[0], "-m") == "gpt-6-luna"


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--sandbox", "read-only"], ["--sandbox", "read-only"]),
        (["--sandbox", "danger-full-access"], ["--sandbox", "danger-full-access"]),
        (["--approve-for-me"], ["--approve-for-me"]),
        (["--approve-for-me", "--sandbox", "workspace-write"], ["--approve-for-me"]),
        (["--bypass-sandbox"], [_BYPASS]),
        (["--bypass-sandbox", "--sandbox", "danger-full-access"], [_BYPASS]),
    ],
)
def test_run_passes_the_sandbox_to_codex_workers(
    codex: _Codex, repo: Path, flags: list[str], expected: list[str]
) -> None:
    assert _run(repo, *_CODEX, *flags) == 0
    options = {"--sandbox", "--approve-for-me", _BYPASS}
    for argv in codex.worker_argv:
        assert options.intersection(argv) == {expected[0]}
        start = argv.index(expected[0])
        assert list(argv[start : start + len(expected)]) == expected
    # planning never needs more than to read
    assert _after(codex.planner_argv[0], "--sandbox") == "read-only"


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--sandbox", "read-only"], "--sandbox works only with"),
        # also when it is what codex-cli would use anyway
        (["--sandbox", "workspace-write"], "--sandbox works only with"),
        (["--approve-for-me"], "--approve-for-me works only with"),
        (["--bypass-sandbox"], "--bypass-sandbox works only with"),
    ],
)
@pytest.mark.parametrize("backend", ["claude-cli", "anthropic"])
def test_codex_flags_need_the_codex_backend(
    claude: _Claude,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    flags: list[str],
    message: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert _run(repo, "--backend", backend, *flags) == 1
    assert f"{message} --backend codex-cli" in capsys.readouterr().err
    assert claude.planner_argv == []
    assert not (repo / ".dagvora").exists()


@pytest.mark.parametrize("backend", ["codex-cli", "anthropic"])
def test_the_permission_mode_needs_the_claude_backend(
    codex: _Codex,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert _run(repo, "--backend", backend, "--permission-mode", "auto") == 1
    error = capsys.readouterr().err
    assert "--permission-mode works only with --backend claude-cli" in error
    assert codex.planner_argv == []


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--approve-for-me", "--bypass-sandbox"], "exclude each other"),
        (["--approve-for-me", "--sandbox", "read-only"], "with --sandbox read-only"),
        (
            ["--approve-for-me", "--sandbox", "danger-full-access"],
            "with --sandbox danger-full-access",
        ),
        (["--bypass-sandbox", "--sandbox", "read-only"], "would undo"),
    ],
)
def test_run_rejects_codex_flags_that_contradict_each_other(
    codex: _Codex,
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    message: str,
) -> None:
    assert _run(repo, *_CODEX, *flags) == 1
    assert message in capsys.readouterr().err
    assert codex.planner_argv == []
    assert not (repo / ".dagvora").exists()


def test_run_rejects_an_unknown_sandbox(
    codex: _Codex, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        _run(repo, *_CODEX, "--sandbox", "none")
    assert exited.value.code == 2
    assert "argument --sandbox" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--sandbox", "danger-full-access"],
        ["--approve-for-me"],
        ["--bypass-sandbox"],
        ["--model", "gpt-6-luna", "--effort", "low"],
    ],
)
def test_the_printed_command_resumes_with_the_codex_flags(
    codex: _Codex, repo: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    codex.work["a"] = _fail
    assert _run(repo, *_CODEX, *flags, "--retries", "0", "--merge", "main") == 1
    command = _printed_command(capsys.readouterr().out)
    assert command[5:] == [
        *_CODEX,
        *flags,
        *("--retries", "0", "--merge", "main", "--no-tui"),
    ]

    del codex.work["a"]
    assert cli.main(command) == 0
    assert codex.starts[:2] == ["a", "a"]
    # the resumed worker is started exactly like the first one
    first, second = (argv[: argv.index("-C")] for argv in codex.worker_argv[:2])
    assert first == second
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_a_run_can_change_to_the_codex_backend(
    claude: _Claude, codex: _Codex, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.work["b"] = _fail
    assert _run(repo, "--retries", "0", "--concurrency", "1") == 1
    command = _printed_command(capsys.readouterr().out)
    assert sorted(claude.starts) == ["a", "b", "c"]

    assert cli.main([*command, *_CODEX, "--merge", "main"]) == 0
    assert codex.starts == ["b"]
    assert _after(codex.worker_argv[0], "-m") == "gpt-6.2-sol"
    assert _files(repo, "main") == {"base.txt", "a.txt", "b.txt", "c.txt"}


def test_resume_checks_the_codex_flags(
    codex: _Codex, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, *_CODEX, "--plan-only") == 0
    command = _printed_command(capsys.readouterr().out)
    assert cli.main([*command, "--approve-for-me", "--bypass-sandbox"]) == 1
    assert "exclude each other" in capsys.readouterr().err
    assert cli.main([*command, "--backend", "claude-cli", "--approve-for-me"]) == 1
    assert "works only with --backend codex-cli" in capsys.readouterr().err
    assert codex.starts == []


def test_the_budget_counts_what_codex_workers_cost(
    codex: _Codex, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # each task costs $2, so the second one exceeds the budget
    assert _run(repo, *_CODEX, "--concurrency", "1", "--max-budget-usd", "3") == 1
    assert "The budget ran out" in capsys.readouterr().out
    assert codex.starts == ["a", "b"]


# demo and exports


@pytest.mark.parametrize("flags", [["--no-tui"], []])
def test_live_demo_prints_plain_lines_without_a_terminal(
    capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    assert cli.main(["demo", "--live", *flags]) == 0
    output = capsys.readouterr().out

    assert "dispatch schema (attempt 1)" in output
    assert "proposal applied: schema -> +task migration" in output
    assert "Tasks: 6 completed, 0 failed, 0 blocked" in output
    assert "gives the same graph and states" in output
    assert "\x1b" not in output


def test_live_demo_is_slow_enough_to_watch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    slowdowns: list[float] = []

    class Executor(cli._DemoExecutor):
        def __init__(self, slowdown: float) -> None:
            slowdowns.append(slowdown)
            super().__init__(1)

    monkeypatch.setattr(cli, "_DemoExecutor", Executor)
    monkeypatch.setattr(
        cli, "_terminal_ui", lambda _: cli.LiveTerminalUI(interactive=True)
    )
    assert cli.main(["demo", "--live"]) == 0
    assert slowdowns == [cli._LIVE_DEMO_SLOWDOWN]
    assert "Done 6/6" in capsys.readouterr().out


def test_the_package_exports_the_claude_cli_and_live_view() -> None:
    from dagvora import (
        ClaudeCLIError,
        ClaudeCLIExecutor,
        ClaudeCLIPlannerBackend,
        LiveTerminalUI,
        scan_repo_context,
    )

    exported = (
        ClaudeCLIError,
        ClaudeCLIExecutor,
        ClaudeCLIPlannerBackend,
        LiveTerminalUI,
        scan_repo_context,
    )
    assert {item.__name__ for item in exported} <= set(dagvora.__all__)
    assert all(hasattr(dagvora, name) for name in dagvora.__all__)


def test_the_package_exports_the_codex_cli() -> None:
    names = {
        "CODEX_PRICING",
        "SANDBOX_MODES",
        "CodexCLIError",
        "CodexCLIExecutor",
        "CodexCLIPlannerBackend",
        "CodexOutput",
        "parse_codex_jsonl",
    }
    assert names <= set(dagvora.__all__)
    for name in names:
        assert getattr(dagvora, name) is getattr(codex_cli, name)


def test_the_mcp_module_starts_without_a_warning() -> None:
    # importing it from the package would make python warn on stderr
    completed = subprocess.run(
        (sys.executable, "-m", "dagvora.mcp_server", "--print-config"),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert completed.stderr == ""
