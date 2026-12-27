# Runs Dagvora's real scheduler, planner, worktree manager, and event store, and
# measures them. Nothing calls a network or a model: task work is a timed sleep,
# and model replies are scripted. BENCHMARKS.md says what that does and does not
# show.
#
#     uv run python benchmarks/run_benchmarks.py

import argparse
import asyncio
import copy
import json
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.observability import RunTelemetry
from dagvora.persistence import (
    RunEvent,
    RunStartedEvent,
    SQLiteEventStore,
    TaskCompletedEvent,
    TaskDispatchedEvent,
)
from dagvora.planner import CallablePlannerBackend, DAGPlanner, PlanBackendResponse
from dagvora.proposals import current_proposals
from dagvora.scheduler import RunSummary, Scheduler, SchedulerConfig
from dagvora.state import ExecutionState, TaskState
from dagvora.worker import (
    AgentStepResponse,
    CodingAgentExecutor,
    ScriptedAgentBackend,
    ToolCall,
)
from dagvora.worktree import TaskWorktree, WorktreeManager, run_process

Edge = tuple[str, str]


def _build_graph(task_ids: Iterable[str], edges: Iterable[Edge]) -> TaskGraph:
    graph = TaskGraph()
    for task_id in task_ids:
        graph.add_task(TaskSpec(id=task_id, title=f"Do {task_id}"))
    for prerequisite_id, dependent_id in edges:
        graph.add_dependency(prerequisite_id, dependent_id)
    return graph


def _percent(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def _ratio(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 2)


# --- suite 1: scheduling strategies ---

SEQUENTIAL = "Sequential Single Agent"
STATIC = "Static Parallel DAG"
DYNAMIC = "Dynamic Mutable DAG (Dagvora)"
STRATEGIES = (SEQUENTIAL, STATIC, DYNAMIC)


@dataclass(frozen=True)
class HiddenTask:
    # work the plan missed; needed_by cannot succeed until it is done
    id: str
    duration_ms: int
    # the planned or hidden task that notices it halfway through its own work
    found_by: str
    needed_by: tuple[str, ...]


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str
    durations_ms: Mapping[str, int]
    edges: tuple[Edge, ...]
    hidden: tuple[HiddenTask, ...] = ()
    # failures before the first success, by task
    transient_failures: Mapping[str, int] = field(default_factory=dict)
    max_retries: int = 0


def _durations(task_ids: Iterable[str]) -> dict[str, int]:
    # 10 to 16 ms, spread evenly and the same on every run
    return {task_id: 10 + index * 3 % 7 for index, task_id in enumerate(task_ids)}


def _fan_out(width: int, **extra: Any) -> dict[str, Any]:
    modules = [f"module-{index:02}" for index in range(width)]
    return {
        "durations_ms": _durations(["plan", *modules, "integrate"]),
        "edges": tuple(
            edge
            for module in modules
            for edge in (("plan", module), (module, "integrate"))
        ),
        **extra,
    }


def _diamonds(count: int, width: int, **extra: Any) -> dict[str, Any]:
    # a chain of diamonds: each join is the next one's root
    task_ids, edges = ["join-0"], []
    for level in range(count):
        sides = [f"side-{level}-{index}" for index in range(width)]
        join = f"join-{level + 1}"
        task_ids += [*sides, join]
        for side in sides:
            edges += [(f"join-{level}", side), (side, join)]
    return {"durations_ms": _durations(task_ids), "edges": tuple(edges), **extra}


def _pipelines(lanes: int, depth: int, **extra: Any) -> dict[str, Any]:
    task_ids = [f"lane-{lane}-{step}" for lane in range(lanes) for step in range(depth)]
    edges = tuple(
        (f"lane-{lane}-{step}", f"lane-{lane}-{step + 1}")
        for lane in range(lanes)
        for step in range(depth - 1)
    )
    return {"durations_ms": _durations(task_ids), "edges": edges, **extra}


def _scheduling_scenarios() -> list[Scenario]:
    def group(kind: str, *members: tuple[str, dict[str, Any]]) -> list[Scenario]:
        return [Scenario(name, kind, **shape) for name, shape in members]

    return [
        *group(
            "Wide fan-out",
            *((f"{width} modules", _fan_out(width)) for width in (8, 10, 12, 14, 16)),
        ),
        *group(
            "Diamond build",
            ("one diamond, 2 wide", _diamonds(1, 2)),
            ("one diamond, 5 wide", _diamonds(1, 5)),
            ("two diamonds, 3 wide", _diamonds(2, 3)),
            ("three diamonds, 2 wide", _diamonds(3, 2)),
        ),
        *group(
            "Deep pipeline",
            ("1 lane, 6 deep", _pipelines(1, 6)),
            ("1 lane, 9 deep", _pipelines(1, 9)),
            ("2 lanes, 5 deep", _pipelines(2, 5)),
            ("3 lanes, 4 deep", _pipelines(3, 4)),
        ),
        *group(
            "Discovered prerequisite",
            (
                "migration missing before one module",
                _fan_out(
                    4, hidden=(HiddenTask("migration", 20, "plan", ("module-02",)),)
                ),
            ),
            (
                "helper shared by three modules",
                _fan_out(
                    6,
                    hidden=(
                        HiddenTask(
                            "helper",
                            15,
                            "plan",
                            ("module-00", "module-02", "module-04"),
                        ),
                    ),
                ),
            ),
            (
                "config missing before integration",
                _fan_out(
                    5, hidden=(HiddenTask("config", 12, "module-03", ("integrate",)),)
                ),
            ),
            (
                "two discoveries by different modules",
                _fan_out(
                    5,
                    hidden=(
                        HiddenTask("fixtures", 18, "module-00", ("integrate",)),
                        HiddenTask("licence", 10, "module-04", ("integrate",)),
                    ),
                ),
            ),
            (
                "discovery inside a diamond",
                _diamonds(
                    2, 3, hidden=(HiddenTask("codegen", 25, "join-0", ("side-1-1",)),)
                ),
            ),
            (
                "discovery late in a pipeline",
                _pipelines(
                    2, 5, hidden=(HiddenTask("index", 20, "lane-0-2", ("lane-0-4",)),)
                ),
            ),
            (
                "a discovered task discovers another",
                _pipelines(
                    2,
                    5,
                    hidden=(
                        HiddenTask("backfill", 20, "lane-1-0", ("lane-1-4",)),
                        HiddenTask("reindex", 15, "backfill", ("lane-1-4",)),
                    ),
                ),
            ),
        ),
        *group(
            "Transient failure",
            (
                "one flaky module",
                _fan_out(6, transient_failures={"module-01": 1}, max_retries=2),
            ),
            (
                "three flaky modules",
                _fan_out(
                    6,
                    transient_failures={"module-01": 1, "module-03": 2, "module-05": 1},
                    max_retries=2,
                ),
            ),
            (
                "flaky join",
                _diamonds(2, 3, transient_failures={"join-1": 2}, max_retries=2),
            ),
            (
                "flaky pipeline step",
                _pipelines(2, 5, transient_failures={"lane-0-2": 1}, max_retries=2),
            ),
        ),
    ]


class MissingPrerequisite(Exception):
    pass


class TransientFailure(Exception):
    pass


class ScenarioExecutor:
    # the same simulated world for every strategy; they differ only in what a
    # worker may do about work the plan missed
    def __init__(self, scenario: Scenario, strategy: str) -> None:
        self._scenario = scenario
        self._strategy = strategy
        self._hidden = {task.id: task for task in scenario.hidden}
        self._attempts: Counter[str] = Counter()
        self._hidden_done: set[str] = set()
        # time spent in attempts that failed
        self.wasted_s = 0.0

    async def execute(self, spec: TaskSpec) -> None:
        started_at = time.perf_counter()
        try:
            await self._work(spec.id)
        except (MissingPrerequisite, TransientFailure):
            self.wasted_s += time.perf_counter() - started_at
            raise

    async def _work(self, task_id: str) -> None:
        self._attempts[task_id] += 1
        if self._strategy == SEQUENTIAL:
            # one agent owns the whole job, so it does the missing work itself
            for task in self._missing_for(task_id):
                await asyncio.sleep(task.duration_ms / 1000)
                self._hidden_done.add(task.id)

        planned = task_id not in self._hidden
        half_s = (
            self._scenario.durations_ms[task_id]
            if planned
            else self._hidden[task_id].duration_ms
        ) / 2000
        await asyncio.sleep(half_s)
        if missing := self._missing_for(task_id):
            raise MissingPrerequisite(", ".join(task.id for task in missing))
        if self._attempts[task_id] <= self._scenario.transient_failures.get(task_id, 0):
            raise TransientFailure(task_id)
        if self._strategy == DYNAMIC:
            self._propose_discoveries(task_id)
        await asyncio.sleep(half_s)
        if not planned:
            self._hidden_done.add(task_id)

    def _missing_for(self, task_id: str) -> list[HiddenTask]:
        return [
            task
            for task in self._scenario.hidden
            if task_id in task.needed_by and task.id not in self._hidden_done
        ]

    def _propose_discoveries(self, task_id: str) -> None:
        for task in self._scenario.hidden:
            if task.found_by == task_id:
                proposals = current_proposals()
                proposals.propose_task(TaskSpec(id=task.id, title=f"Do {task.id}"))
                for dependent_id in task.needed_by:
                    proposals.propose_dependency(task.id, dependent_id)


async def _run_scenario(scenario: Scenario, strategy: str) -> dict[str, Any]:
    executor = ScenarioExecutor(scenario, strategy)
    telemetry = RunTelemetry()
    summary = await Scheduler(
        _build_graph(scenario.durations_ms, scenario.edges),
        executor,
        config=SchedulerConfig(
            max_concurrency=1 if strategy == SEQUENTIAL else None,
            max_retries=scenario.max_retries,
        ),
        observer=telemetry.on_event,
    ).run()
    return {
        "resolved": not summary.failed and not summary.blocked,
        "completed": len(summary.completed),
        "failed": len(summary.failed),
        "blocked": len(summary.blocked),
        "wall_s": summary.duration_s,
        "peak_concurrency": telemetry.peak_concurrency,
        "retries": telemetry.retries,
        "wasted_s": executor.wasted_s,
        "mutations_applied": telemetry.mutations_applied,
    }


async def run_scheduling_suite(*, quick: bool = False) -> dict[str, Any]:
    scenarios = _scheduling_scenarios()
    if quick:
        # the smallest of each kind
        by_size = sorted(scenarios, key=lambda scenario: len(scenario.durations_ms))
        smallest = {scenario.kind: scenario for scenario in reversed(by_size)}
        scenarios = [
            scenario for scenario in scenarios if scenario is smallest[scenario.kind]
        ]
    rows = []
    for scenario in scenarios:
        runs = {
            strategy: await _run_scenario(scenario, strategy)
            for strategy in STRATEGIES
        }
        rows.append(
            {
                "scenario": scenario.name,
                "kind": scenario.kind,
                "planned_tasks": len(scenario.durations_ms),
                "speedup": _ratio(
                    runs[SEQUENTIAL]["wall_s"], runs[DYNAMIC]["wall_s"]
                ),
                "runs": runs,
            }
        )

    def total(strategy: str, metric: str) -> float:
        return sum(row["runs"][strategy][metric] for row in rows)

    strategies = {}
    for strategy in STRATEGIES:
        peaks = [row["runs"][strategy]["peak_concurrency"] for row in rows]
        resolved = int(total(strategy, "resolved"))
        strategies[strategy] = {
            "resolved": resolved,
            "resolution_rate_pct": _percent(resolved, len(rows)),
            "wall_s": total(strategy, "wall_s"),
            "mean_peak_concurrency": round(statistics.mean(peaks), 1),
            "max_peak_concurrency": max(peaks),
            "retries": total(strategy, "retries"),
            "wasted_s": total(strategy, "wasted_s"),
            "mutations_applied": total(strategy, "mutations_applied"),
        }
    kinds = {}
    for kind in dict.fromkeys(row["kind"] for row in rows):
        members = [row for row in rows if row["kind"] == kind]
        kinds[kind] = {
            "scenarios": len(members),
            "resolved": {
                strategy: sum(row["runs"][strategy]["resolved"] for row in members)
                for strategy in STRATEGIES
            },
            "median_speedup": round(
                statistics.median(row["speedup"] for row in members), 2
            ),
        }
    return {
        "scenario_count": len(rows),
        "strategies": strategies,
        "kinds": kinds,
        "total_speedup": _ratio(
            total(SEQUENTIAL, "wall_s"), total(DYNAMIC, "wall_s")
        ),
        "median_speedup": round(statistics.median(row["speedup"] for row in rows), 2),
        "scenarios": rows,
    }


# --- suite 2: planner validation and repair ---

MAX_REPAIRS = 3


@dataclass(frozen=True)
class PlanScenario:
    name: str
    failure_mode: str | None
    # the plan the scripted model wants to submit
    draft: Mapping[str, Any]
    # how it writes the first reply
    encode: Callable[[Any], str] = json.dumps
    # false for a model that repeats its mistake whatever the errors say
    follows_feedback: bool = True


def _task(task_id: str, *prerequisites: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": task_id,
        "title": f"Do {task_id}",
        "prerequisites": list(prerequisites),
        **extra,
    }


def _edge(prerequisite_id: str, dependent_id: str) -> dict[str, str]:
    return {"prerequisite_id": prerequisite_id, "dependent_id": dependent_id}


def _plan(*tasks: dict[str, Any], edges: Sequence[dict[str, str]] = ()) -> dict:
    return {"tasks": list(tasks), "dependencies": list(edges)}


def _planner_scenarios() -> list[PlanScenario]:
    chain = _plan(_task("model"), _task("api", "model"), _task("ui", "api"))
    cycle = _plan(_task("a", "c"), _task("b", "a"), _task("c", "b"))
    wrong_field = {"id": "api", "title": "Do api", "depends_on": ["model"]}
    return [
        PlanScenario("chain", None, chain),
        PlanScenario(
            "new work before a pending live task",
            None,
            _plan(_task("audit", "base"), edges=[_edge("audit", "release")]),
        ),
        PlanScenario(
            "valid plan inside prose and a code fence",
            None,
            chain,
            encode=lambda draft: f"The plan:\n```json\n{json.dumps(draft)}\n```\nDone.",
        ),
        PlanScenario(
            "two-task cycle", "Cycle", _plan(_task("a", "b"), _task("b", "a"))
        ),
        PlanScenario("three-task cycle", "Cycle", cycle),
        PlanScenario("task depends on itself", "Cycle", _plan(_task("a", "a"))),
        PlanScenario(
            "cycle through a live task",
            "Cycle",
            _plan(_task("audit", "release"), edges=[_edge("audit", "release")]),
        ),
        PlanScenario(
            "unknown prerequisite",
            "Missing prerequisite",
            _plan(_task("api", "auth"), _task("ui", "api")),
        ),
        PlanScenario(
            "edge from an unknown task",
            "Missing prerequisite",
            _plan(_task("api"), edges=[_edge("schema", "release")]),
        ),
        PlanScenario(
            "same id twice", "Duplicate id", _plan(_task("api"), _task("api"))
        ),
        PlanScenario(
            "id of a live task",
            "Duplicate id",
            _plan(_task("base"), _task("api", "base")),
        ),
        PlanScenario(
            "depends_on instead of prerequisites",
            "Unknown field",
            _plan(_task("model"), wrong_field),
        ),
        PlanScenario(
            "invented priority field",
            "Unknown field",
            _plan(_task("api", priority="high")),
        ),
        PlanScenario(
            "truncated json",
            "Malformed JSON",
            chain,
            encode=lambda draft: json.dumps(draft)[:-25],
        ),
        PlanScenario("single-quoted json", "Malformed JSON", chain, encode=str),
        PlanScenario(
            "prerequisite for a running task",
            "Started-task edge",
            _plan(_task("lint"), edges=[_edge("lint", "active")]),
        ),
        PlanScenario(
            "prerequisite for a completed task",
            "Started-task edge",
            _plan(_task("lint"), edges=[_edge("lint", "base")]),
        ),
        PlanScenario(
            "unknown field hides a cycle and a repeated id",
            "Compound",
            _plan(
                _task("model", "ui"), wrong_field, _task("ui", "api"), _task("model")
            ),
        ),
        PlanScenario(
            "never fixes its cycle",
            "Ignores feedback",
            cycle,
            follows_feedback=False,
        ),
        PlanScenario(
            "never writes valid json",
            "Ignores feedback",
            chain,
            encode=str,
            follows_feedback=False,
        ),
    ]


class ScriptedPlannerModel:
    # stands in for a model that knows only what the planner tells it: each fix
    # is read out of the error text in the prompt, so a plan is repaired only if
    # that text names the exact field, task, or edge that is wrong
    def __init__(
        self, scenario: PlanScenario, check_untouched: Callable[[], None]
    ) -> None:
        self._draft = copy.deepcopy(dict(scenario.draft))
        self._encode = scenario.encode
        self._follows_feedback = scenario.follows_feedback
        self._check_untouched = check_untouched

    def reply(self, system_prompt: str, user_prompt: str) -> PlanBackendResponse:
        # each earlier attempt has been rejected by now
        self._check_untouched()
        _, found, feedback = user_prompt.rpartition("\nErrors:\n")
        if found and self._follows_feedback:
            for line in feedback.splitlines():
                if line.startswith("- "):
                    self._fix(line.removeprefix("- "))
        return PlanBackendResponse(self._encode(self._draft))

    def _fix(self, error: str) -> None:
        tasks = self._draft["tasks"]
        if match := re.search(r"form a cycle: (.+); remove", error):
            prerequisite_id, dependent_id = match[1].split(" -> ")[:2]
            self._remove_edge(prerequisite_id, dependent_id)
        elif match := re.search(r"cannot add prerequisite '(.+?)' to '(.+?)'", error):
            self._remove_edge(match[1], match[2])
        elif match := re.search(r"references unknown task '(.+?)'", error):
            if all(task["id"] != match[1] for task in tasks):
                tasks.append(_task(match[1]))
        elif match := re.search(r"task id '(.+?)' appears more than once", error):
            repeats = [task for task in tasks if task["id"] == match[1]][1:]
            for number, task in enumerate(repeats, start=2):
                task["id"] = f"{match[1]}-{number}"
        elif match := re.search(r"task id '(.+?)' already exists", error):
            tasks[:] = [task for task in tasks if task["id"] != match[1]]
        elif match := re.search(r"at tasks\.(\d+)\.(\w+): Extra inputs", error):
            value = tasks[int(match[1])].pop(match[2])
            if match[2] == "depends_on":
                tasks[int(match[1])]["prerequisites"] = value
        elif "Invalid JSON" in error:
            self._encode = json.dumps

    def _remove_edge(self, prerequisite_id: str, dependent_id: str) -> None:
        for task in self._draft["tasks"]:
            if task["id"] == dependent_id and prerequisite_id in task["prerequisites"]:
                task["prerequisites"].remove(prerequisite_id)
        self._draft["dependencies"] = [
            edge
            for edge in self._draft["dependencies"]
            if edge != _edge(prerequisite_id, dependent_id)
        ]


def _live_scheduler() -> Scheduler:
    # one completed, one running, and one pending task
    graph = _build_graph(
        ("base", "active", "release"), [("base", "active"), ("active", "release")]
    )
    state = ExecutionState(graph.tasks)
    for task_id, path in (
        ("base", (TaskState.READY, TaskState.RUNNING, TaskState.COMPLETED)),
        ("active", (TaskState.READY, TaskState.RUNNING)),
    ):
        for task_state in path:
            state.transition(task_id, task_state)
    return Scheduler(graph, _Unused(), state)


class _Unused:
    async def execute(self, spec: TaskSpec) -> None:
        raise AssertionError("the planner suite never runs a task")


def _fingerprint(scheduler: Scheduler) -> tuple[Any, ...]:
    graph = scheduler.graph
    return copy.deepcopy(
        (
            graph.tasks,
            graph.dependencies,
            graph.dependents,
            scheduler.state.snapshot(),
            scheduler.graph_version,
        )
    )


async def _run_plan_scenario(scenario: PlanScenario) -> dict[str, Any]:
    scheduler = _live_scheduler()
    before = _fingerprint(scheduler)
    checks: list[bool] = []

    def check_untouched() -> None:
        checks.append(_fingerprint(scheduler) == before)

    model = ScriptedPlannerModel(scenario, check_untouched)
    result = await DAGPlanner(
        CallablePlannerBackend(model.reply), max_repairs=MAX_REPAIRS
    ).plan_into("Ship the feature", scheduler)
    if result.applied:
        # exactly the reported plan was added, on top of an intact graph
        tasks, dependencies, _, states, _ = before
        expected = {key: set(ids) for key, ids in dependencies.items()}
        expected |= {task_id: set() for task_id in result.tasks_added}
        for prerequisite_id, dependent_id in result.edges_added:
            expected[dependent_id].add(prerequisite_id)
        after = scheduler.state.snapshot()
        checks.append(
            scheduler.graph.dependencies == expected
            and all(scheduler.graph.tasks[key] == spec for key, spec in tasks.items())
            and all(after[key] is state for key, state in states.items())
            and len(scheduler.graph.topological_sort()) == len(expected)
        )
    else:
        check_untouched()
    return {
        "scenario": scenario.name,
        "failure_mode": scenario.failure_mode,
        "initially_valid": result.history[0].accepted,
        "applied": result.applied,
        "attempts": result.attempts,
        "first_errors": list(result.history[0].errors),
        "invariant_checks": len(checks),
        "invariant_violations": checks.count(False),
    }


async def run_planner_suite() -> dict[str, Any]:
    rows = [await _run_plan_scenario(scenario) for scenario in _planner_scenarios()]
    invalid = [row for row in rows if not row["initially_valid"]]
    recovered = [row for row in invalid if row["applied"]]
    exhausted = [row for row in invalid if not row["applied"]]
    modes = {}
    for mode in dict.fromkeys(row["failure_mode"] for row in invalid):
        members = [row for row in invalid if row["failure_mode"] == mode]
        modes[mode] = {
            "scenarios": len(members),
            "recovered": sum(row["applied"] for row in members),
            "mean_attempts": round(
                statistics.mean(row["attempts"] for row in members), 2
            ),
        }
    return {
        "scenario_count": len(rows),
        "max_repairs": MAX_REPAIRS,
        "initially_valid": len(rows) - len(invalid),
        "initial_valid_rate_pct": _percent(len(rows) - len(invalid), len(rows)),
        "initially_invalid": len(invalid),
        "recovered": len(recovered),
        "repair_recovery_rate_pct": _percent(len(recovered), len(invalid)),
        "mean_attempts": round(statistics.mean(row["attempts"] for row in rows), 2),
        "mean_attempts_recovered": round(
            statistics.mean(row["attempts"] for row in recovered), 2
        ),
        "exhausted": len(exhausted),
        "invariant_checks": sum(row["invariant_checks"] for row in rows),
        "invariant_violations": sum(row["invariant_violations"] for row in rows),
        "failure_modes": modes,
        "scenarios": rows,
    }


# --- suite 3: git worktrees ---

# each agent takes three turns, and a real model would think before each one
MODEL_LATENCY_S = 0.01
TURNS_PER_TASK = 3
WORKTREE_CONCURRENCY = 6

# runs every check in the tree, so it covers merged prerequisites too
VERIFY_COMMAND = (
    sys.executable,
    "-c",
    "import pathlib, runpy\n"
    "checks = sorted(pathlib.Path('checks').glob('*.py'))\n"
    "assert checks, 'no checks found'\n"
    "for check in checks:\n"
    "    runpy.run_path(str(check))\n",
)

FEATURES: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "auth": {
        "users": (),
        "passwords": (),
        "tokens": (),
        "sessions": ("users", "tokens"),
        "login": ("passwords", "sessions"),
    },
    "billing": {
        "prices": (),
        "taxes": (),
        "invoices": ("prices", "taxes"),
        "receipts": ("invoices",),
    },
    "search": {
        "tokenizer": (),
        "stemmer": ("tokenizer",),
        "stopwords": ("tokenizer",),
        "index": ("stemmer", "stopwords"),
    },
    "reports": {
        "loader": (),
        "daily": ("loader",),
        "weekly": ("loader",),
        "monthly": ("loader",),
    },
    "notifications": {
        "templates": (),
        "email": ("templates",),
        "sms": ("templates",),
        "push": ("templates",),
        "digest": ("email", "push"),
    },
    "imports": {
        "csv_reader": (),
        "json_reader": (),
        "xml_reader": (),
        "registry": ("csv_reader", "json_reader", "xml_reader"),
    },
}


def _expected_value(feature: Mapping[str, tuple[str, ...]], task_id: str) -> int:
    return 1 + sum(_expected_value(feature, parent) for parent in feature[task_id])


def _module_files(
    feature: Mapping[str, tuple[str, ...]], task_id: str
) -> dict[str, str]:
    # the module calls its prerequisites' modules, so its check can only pass in
    # a worktree that has their branches merged in
    parents = feature[task_id]
    imports = "".join(f"from app import {parent}\n" for parent in parents)
    total = " + ".join(["1", *(f"{parent}.value()" for parent in parents)])
    expected = _expected_value(feature, task_id)
    return {
        f"app/{task_id}.py": f"{imports}\n\ndef value():\n    return {total}\n",
        f"checks/check_{task_id}.py": (
            f"from app import {task_id}\n\nassert {task_id}.value() == {expected}\n"
        ),
    }


class IsolationProbe:
    # every task writes its own id to the same path, waits out a turn while
    # others do the same, and reads it back; one shared directory would show
    # somebody else's id
    PATH = ".scratch/owner"

    def __init__(self) -> None:
        self.reads: dict[str, str] = {}

    @property
    def collisions(self) -> int:
        return sum(owner != task_id for task_id, owner in self.reads.items())


def _agent_script(
    task_id: str, files: Mapping[str, str], probe: IsolationProbe
) -> Callable[[list[dict[str, Any]]], Awaitable[AgentStepResponse]]:
    (module, source), (check, check_source) = files.items()

    def write(path: str, content: str) -> ToolCall:
        return ToolCall(
            f"write {path}", "write_file", {"path": path, "content": content}
        )

    async def step(messages: list[dict[str, Any]]) -> AgentStepResponse:
        await asyncio.sleep(MODEL_LATENCY_S)
        turn = sum(message["role"] == "assistant" for message in messages)
        if turn == 0:
            calls = (write(probe.PATH, task_id), write(module, source))
        elif turn == 1:
            read = ToolCall("read owner", "read_file", {"path": probe.PATH})
            calls = (read, write(check, check_source))
        else:
            probe.reads[task_id] = messages[-1]["content"][0]["content"]
            calls = ()
        return AgentStepResponse(tool_calls=calls)

    return step


async def _create_repo(path: Path) -> None:
    (path / "app").mkdir(parents=True)
    (path / "app" / "__init__.py").write_text("")
    (path / ".gitignore").write_text(".scratch/\n.dagvora/\n")
    for command in (
        ("init", "--quiet", "-b", "main"),
        ("add", "--all"),
        (
            *("-c", "user.name=Benchmark", "-c", "user.email=benchmark@local"),
            *("-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null"),
            *("commit", "--quiet", "-m", "base"),
        ),
    ):
        result = await run_process(("git", *command), cwd=path)
        if result.exit_code != 0:
            raise RuntimeError(f"git {command[0]} failed: {result.stderr}")


async def _run_feature(
    feature: Mapping[str, tuple[str, ...]], repo: Path, concurrency: int
) -> dict[str, Any]:
    graph = _build_graph(
        feature,
        [
            (parent, task_id)
            for task_id, parents in feature.items()
            for parent in parents
        ],
    )
    files = {task_id: _module_files(feature, task_id) for task_id in feature}
    probe = IsolationProbe()
    worktrees = WorktreeManager(repo)
    executor = CodingAgentExecutor(
        worktrees,
        ScriptedAgentBackend(
            {
                task_id: _agent_script(task_id, files[task_id], probe)
                for task_id in feature
            }
        ),
        graph,
        verify_command=VERIFY_COMMAND,
    )
    telemetry = RunTelemetry()
    summary = await Scheduler(
        graph,
        executor,
        config=SchedulerConfig(max_concurrency=concurrency),
        observer=telemetry.on_event,
    ).run()
    records = executor.records
    return {
        "integrate": lambda: _integrate(worktrees, graph, summary, executor.branches),
        "wall_s": summary.duration_s,
        "tasks": len(feature),
        "peak_concurrency": telemetry.peak_concurrency,
        "task_s": [task.duration_s for task in telemetry.tasks.values()],
        "verified": sum(
            record.succeeded
            and record.verification is not None
            and record.verification.exit_code == 0
            for record in records.values()
        ),
        "probe_reads": len(probe.reads),
        "probe_collisions": probe.collisions,
        # each commit must hold its own task's files and nobody else's
        "foreign_files": sum(
            len(set(record.files_changed) ^ files[task_id].keys())
            for task_id, record in records.items()
        ),
    }


async def _integrate(
    worktrees: WorktreeManager,
    graph: TaskGraph,
    summary: RunSummary,
    branches: Mapping[str, str],
) -> bool:
    # merges the last tasks into main, whose branches contain all the others, and
    # runs every check on the result
    if summary.failed or summary.blocked:
        return False
    for task_id in sorted(graph.tasks):
        if not graph.dependents[task_id]:
            path = worktrees.worktree_root / task_id
            await worktrees.merge_to_branch(
                TaskWorktree(task_id, path, branches[task_id], "HEAD"), "main"
            )
    checks = list((worktrees.repo_path / "checks").glob("*.py"))
    result = await run_process(VERIFY_COMMAND, cwd=worktrees.repo_path)
    return result.exit_code == 0 and len(checks) == len(graph.tasks)


async def run_worktree_suite(
    workspace: Path, *, quick: bool = False
) -> dict[str, Any]:
    names = list(FEATURES)[:1] if quick else list(FEATURES)
    modes = {"sequential": 1, "concurrent": WORKTREE_CONCURRENCY}
    repos = {
        (name, mode): workspace / f"{name}-{mode}" for name in names for mode in modes
    }
    # only the scheduler runs are timed, so the work around them can overlap
    await asyncio.gather(*map(_create_repo, repos.values()))
    rows = []
    for index, name in enumerate(names):
        # swap the order each time, so neither mode always gets the warm cache
        order = list(modes) if index % 2 == 0 else list(reversed(modes))
        runs = {
            mode: await _run_feature(FEATURES[name], repos[name, mode], modes[mode])
            for mode in order
        }
        rows.append(
            {
                "feature": name,
                "speedup": _ratio(
                    runs["sequential"]["wall_s"], runs["concurrent"]["wall_s"]
                ),
                "runs": {mode: runs[mode] for mode in modes},
            }
        )
    everything = [run for row in rows for run in row["runs"].values()]
    integrated = await asyncio.gather(*(run.pop("integrate")() for run in everything))
    for run, passed in zip(everything, integrated, strict=True):
        run["integrated"] = passed

    def total(metric: str, runs: Iterable[Mapping[str, Any]] = everything) -> Any:
        return sum(run[metric] for run in runs)

    sequential = [row["runs"]["sequential"] for row in rows]
    concurrent = [row["runs"]["concurrent"] for row in rows]
    return {
        "feature_count": len(rows),
        "max_concurrency": WORKTREE_CONCURRENCY,
        "simulated_model_s_per_task": MODEL_LATENCY_S * TURNS_PER_TASK,
        "median_sequential_task_s": statistics.median(
            seconds for run in sequential for seconds in run["task_s"]
        ),
        "sequential_wall_s": total("wall_s", sequential),
        "concurrent_wall_s": total("wall_s", concurrent),
        "total_speedup": _ratio(
            total("wall_s", sequential), total("wall_s", concurrent)
        ),
        "median_speedup": round(statistics.median(row["speedup"] for row in rows), 2),
        "tasks_run": total("tasks"),
        "tasks_verified": total("verified"),
        "verification_pass_rate_pct": _percent(total("verified"), total("tasks")),
        "integrations": len(everything),
        "integrations_passed": total("integrated"),
        "integration_pass_rate_pct": _percent(total("integrated"), len(everything)),
        "probe_reads": total("probe_reads"),
        "probe_collisions": total("probe_collisions"),
        "foreign_files": total("foreign_files"),
        "features": rows,
    }


# --- suite 4: crash recovery ---

RECOVERY_SIZES = (50, 200)
RECOVERY_TRIALS = 10
RECOVERY_CONCURRENCY = 8
_LAYER_WIDTH = 10


def _layered_graph(size: int) -> TaskGraph:
    # each task needs two tasks from the layer before it
    task_ids = [f"task-{index:03}" for index in range(size)]
    edges = [
        (task_ids[parent], task_ids[index])
        for index in range(_LAYER_WIDTH, size)
        for parent in (
            index - _LAYER_WIDTH,
            index - index % _LAYER_WIDTH - _LAYER_WIDTH + (index + 1) % _LAYER_WIDTH,
        )
    ]
    return _build_graph(task_ids, edges)


class RecoveryExecutor:
    # every tenth task adds a follow-up, so the log being replayed holds graph
    # changes and not only task results
    def __init__(self) -> None:
        self.executions: Counter[str] = Counter()

    async def execute(self, spec: TaskSpec) -> None:
        self.executions[spec.id] += 1
        if spec.id.startswith("task-") and spec.id.endswith("5"):
            current_proposals().propose_task(
                TaskSpec(id=f"follow-up-{spec.id}", title="Follow up"),
                prerequisites=[spec.id],
            )
        await asyncio.sleep(0.001)


async def _crash_image(
    size: int, crash_after: int, directory: Path
) -> tuple[str, Path]:
    # copies the database and its write-ahead log between two events, which is
    # what a killed process leaves on disk; the original run is then thrown away
    source, image = directory / "source.db", directory / "image.db"
    completions = 0

    def crash(event: RunEvent) -> None:
        nonlocal completions
        completions += isinstance(event, TaskCompletedEvent)
        if completions == crash_after and not image.exists():
            for suffix in ("-wal", ""):
                shutil.copyfile(f"{source}{suffix}", f"{image}{suffix}")
            running.cancel()

    with SQLiteEventStore(source) as store:
        scheduler = Scheduler(
            _layered_graph(size),
            RecoveryExecutor(),
            config=SchedulerConfig(max_concurrency=RECOVERY_CONCURRENCY),
            event_store=store,
            observer=crash,
        )
        running = asyncio.create_task(scheduler.run())
        with suppress(asyncio.CancelledError):
            await running
    if not image.exists():
        raise RuntimeError("the run ended before its crash point")
    return scheduler.run_id, image


async def _run_recovery_trial(
    size: int, crash_after: int, directory: Path
) -> dict[str, Any]:
    run_id, image = await _crash_image(size, crash_after, directory)
    executor = RecoveryExecutor()

    started_at = time.perf_counter()
    store = SQLiteEventStore(image)
    scheduler = Scheduler.resume(
        run_id,
        store,
        executor,
        config=SchedulerConfig(max_concurrency=RECOVERY_CONCURRENCY),
    )
    recovery_s = time.perf_counter() - started_at

    with store:
        events = store.load(run_id)
        done = {
            event.task_id for event in events if isinstance(event, TaskCompletedEvent)
        }
        started = {
            event.task_id for event in events if isinstance(event, TaskDispatchedEvent)
        }
        summary = await scheduler.run()
    planned = {
        task.id
        for event in events
        if isinstance(event, RunStartedEvent)
        for task in event.tasks
    }
    return {
        "crash_after": crash_after,
        "events_replayed": len(events),
        "recovery_ms": recovery_s * 1000,
        "completed_before_crash": len(done),
        "duplicate_executions": sum(executor.executions[task_id] for task_id in done),
        # these never reported a result, so running them again is correct
        "interrupted_tasks_rerun": sum(
            executor.executions[task_id] for task_id in started - done
        ),
        "finished": (
            not summary.failed
            and not summary.blocked
            and planned <= set(summary.completed)
        ),
    }


async def run_recovery_suite(
    workspace: Path, *, quick: bool = False
) -> dict[str, Any]:
    sizes = RECOVERY_SIZES[:1] if quick else RECOVERY_SIZES
    trials = 2 if quick else RECOVERY_TRIALS
    results = {}
    for size in sizes:
        rows = []
        for trial in range(1, trials + 1):
            directory = workspace / f"{size}-{trial}"
            directory.mkdir()
            # crash points spread evenly over the run
            crash_after = round(size * trial / (trials + 1))
            rows.append(await _run_recovery_trial(size, crash_after, directory))
        latencies = [row["recovery_ms"] for row in rows]
        results[str(size)] = {
            "trials": len(rows),
            "median_ms": statistics.median(latencies),
            # interpolated between the two slowest trials
            "p95_ms": statistics.quantiles(latencies, n=20, method="inclusive")[18],
            "max_events_replayed": max(row["events_replayed"] for row in rows),
            "completed_before_crash": sum(
                row["completed_before_crash"] for row in rows
            ),
            "duplicate_executions": sum(row["duplicate_executions"] for row in rows),
            "interrupted_tasks_rerun": sum(
                row["interrupted_tasks_rerun"] for row in rows
            ),
            "runs_finished": sum(row["finished"] for row in rows),
            "rows": rows,
        }
    return {"sizes": results}


# --- reporting ---


def _system_info() -> dict[str, Any]:
    def output(*command: str) -> str | None:
        try:
            result = subprocess.run(
                command,
                cwd=Path(__file__).parent,
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    return {
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "sqlite": sqlite3.sqlite_version,
        "git": output("git", "--version"),
        "dagvora_commit": output("git", "rev-parse", "--short", "HEAD"),
    }


async def _run_suites(quick: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="dagvora-bench-") as directory:
        workspace = Path(directory)
        repos, databases = workspace / "repos", workspace / "databases"
        repos.mkdir()
        databases.mkdir()
        # one after another, so no suite skews another one's timings
        suites = {}
        for name, suite in (
            ("scheduling", run_scheduling_suite(quick=quick)),
            ("planner", run_planner_suite()),
            ("worktrees", run_worktree_suite(repos, quick=quick)),
            ("recovery", run_recovery_suite(databases, quick=quick)),
        ):
            started_at = time.perf_counter()
            suites[name] = await suite
            suites[name]["elapsed_s"] = time.perf_counter() - started_at
        return suites


def run_benchmarks(*, quick: bool = False) -> dict[str, Any]:
    started_at = time.perf_counter()
    suites = asyncio.run(_run_suites(quick))
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick": quick,
        "elapsed_s": time.perf_counter() - started_at,
        "system": _system_info(),
        "broken_invariants": broken_invariants(suites),
        "suites": suites,
    }


def broken_invariants(suites: Mapping[str, Any]) -> list[str]:
    # correctness, not speed: any of these makes the command fail
    planner, worktrees = suites["planner"], suites["worktrees"]
    sizes = suites["recovery"]["sizes"].values()
    checks = {
        "a rejected plan changed the live graph": planner["invariant_violations"],
        "a worktree saw another task's file": worktrees["probe_collisions"],
        "a commit held the wrong files": worktrees["foreign_files"],
        "a worktree task was not verified": (
            worktrees["tasks_run"] - worktrees["tasks_verified"]
        ),
        "an isolation probe did not run": (
            worktrees["tasks_run"] - worktrees["probe_reads"]
        ),
        "an integrated branch failed its checks": (
            worktrees["integrations"] - worktrees["integrations_passed"]
        ),
        "a completed task ran again after a crash": sum(
            size["duplicate_executions"] for size in sizes
        ),
        "a resumed run did not finish": sum(
            size["trials"] - size["runs_finished"] for size in sizes
        ),
    }
    return [f"{name} ({count})" for name, count in checks.items() if count]


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in lines)


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms"


def render_markdown(results: Mapping[str, Any]) -> str:
    system, suites = results["system"], results["suites"]
    scheduling, planner = suites["scheduling"], suites["planner"]
    worktrees, recovery = suites["worktrees"], suites["recovery"]
    count = scheduling["scenario_count"]
    broken = results["broken_invariants"]
    quick_note = (
        "**This is a `--quick` run of a small subset, not the full suite.**\n\n"
        if results["quick"]
        else ""
    )

    strategy_table = _table(
        (
            "Strategy",
            "Resolved",
            "Total time",
            "Mean / max peak concurrency",
            "Retries",
            "Wasted work",
            "Mutations applied",
        ),
        (
            (
                name,
                f"{row['resolved']}/{count} ({row['resolution_rate_pct']}%)",
                f"{row['wall_s']:.2f} s",
                f"{row['mean_peak_concurrency']} / {row['max_peak_concurrency']}",
                row["retries"],
                _ms(row["wasted_s"]),
                row["mutations_applied"],
            )
            for name, row in scheduling["strategies"].items()
        ),
    )
    kind_table = _table(
        (
            "Scenario kind",
            "Scenarios",
            "Sequential resolved",
            "Static resolved",
            "Dynamic resolved",
            "Median speedup, dynamic vs. sequential",
        ),
        (
            (
                kind,
                row["scenarios"],
                *(row["resolved"][strategy] for strategy in STRATEGIES),
                f"{row['median_speedup']}x",
            )
            for kind, row in scheduling["kinds"].items()
        ),
    )
    planner_table = _table(
        ("Metric", "Measured"),
        (
            (
                "First reply valid",
                f"{planner['initially_valid']}/{planner['scenario_count']} "
                f"({planner['initial_valid_rate_pct']}%)",
            ),
            (
                "Invalid plans recovered by the repair loop",
                f"{planner['recovered']}/{planner['initially_invalid']} "
                f"({planner['repair_recovery_rate_pct']}%)",
            ),
            ("Mean attempts, all scenarios", planner["mean_attempts"]),
            ("Mean attempts, recovered plans", planner["mean_attempts_recovered"]),
            ("Plans that exhausted their repairs", planner["exhausted"]),
            (
                "Live graph checks that found a change they should not",
                f"{planner['invariant_violations']} of {planner['invariant_checks']}",
            ),
        ),
    )
    mode_table = _table(
        ("Injected failure", "Scenarios", "Recovered", "Mean attempts"),
        (
            (mode, row["scenarios"], row["recovered"], row["mean_attempts"])
            for mode, row in planner["failure_modes"].items()
        ),
    )
    feature_table = _table(
        ("Feature", "Tasks", "Sequential", "Concurrent", "Peak", "Speedup"),
        (
            (
                row["feature"],
                row["runs"]["concurrent"]["tasks"],
                _ms(row["runs"]["sequential"]["wall_s"]),
                _ms(row["runs"]["concurrent"]["wall_s"]),
                row["runs"]["concurrent"]["peak_concurrency"],
                f"{row['speedup']}x",
            )
            for row in worktrees["features"]
        ),
    )
    recovery_table = _table(
        (
            "Planned tasks",
            "Trials",
            "Median recovery",
            "p95 recovery",
            "Most events replayed",
            "Completed tasks run again",
            "Interrupted tasks run again",
            "Runs finished",
        ),
        (
            (
                size,
                row["trials"],
                f"{row['median_ms']:.2f} ms",
                f"{row['p95_ms']:.2f} ms",
                row["max_events_replayed"],
                f"{row['duplicate_executions']} of {row['completed_before_crash']}",
                row["interrupted_tasks_rerun"],
                f"{row['runs_finished']}/{row['trials']}",
            )
            for size, row in recovery["sizes"].items()
        ),
    )
    return f"""\
# Dagvora benchmarks

{quick_note}Every number here was measured by this command, which also rewrites this \
file and `results.json`:

```bash
uv run python benchmarks/run_benchmarks.py
```

No network or model is involved. The scheduler, planner, worktree manager, git, and \
SQLite are real; the work inside each task is simulated. Timings change from run to \
run and machine to machine. The counts do not.

- Measured: {results["generated_at"]}, in {results["elapsed_s"]:.1f} s
- Python: {system["python"]}, SQLite {system["sqlite"]}, {system["git"]}
- System: {system["os"]}, {system["machine"]}, {system["logical_cpus"]} logical CPUs
- Commit checked out: {system["dagvora_commit"]}
- Broken invariants: {"; ".join(broken) if broken else "none"}

## 1. Scheduling strategies

{count} task graphs, each run once under three strategies. A planned task \
is a sleep of 10 to 16 ms.

{strategy_table}

Dynamic vs. sequential: **{scheduling["total_speedup"]}x** on total time, \
{scheduling["median_speedup"]}x for the median scenario.

{kind_table}

How to read this:

- All three use Dagvora's scheduler. Sequential is limited to one task at a time, and \
static workers cannot propose changes.
- In the discovery scenarios the plan is missing a task that another one needs. The \
sequential agent does the missing work itself. The dynamic worker that notices it \
proposes a new task. A static worker is assumed to stay within its own task, so the \
task that needs the work fails. Static losing these follows from that assumption; what \
is measured is that the dynamic graph completes them, and how fast.
- Static total time leaves out the work it never reached, so it is not comparable \
where scenarios went unresolved.
- Sleeps do not compete for CPU, so these speedups are what the graph shapes allow, \
not a prediction for real agents.

## 2. Planner validation and repair

{planner["scenario_count"]} plans go through `DAGPlanner` with \
`max_repairs={planner["max_repairs"]}`, into a live graph that has a completed, a \
running, and a pending task.

{planner_table}

{mode_table}

How to read this:

- The first-reply rate is the mix of failures injected here. It says nothing about how \
often a real model gets a plan right.
- The scripted model fixes only what the planner's error text names, so recovery shows \
that the feedback is specific enough to act on. A real model may do better or worse.
- Two scenarios ignore all feedback on purpose, to exhaust the repairs. They count \
against the recovery rate.
- The live graph and state are compared with a copy before every model reply and after \
planning ends.

## 3. Git worktrees

{worktrees["feature_count"]} Python features, each built in a new repository, once \
with one agent at a time and once with up to {worktrees["max_concurrency"]}.

{feature_table}

- Speedup: **{worktrees["total_speedup"]}x** on total time, \
{worktrees["median_speedup"]}x for the median feature
- Tasks whose verification passed: {worktrees["tasks_verified"]}/\
{worktrees["tasks_run"]} ({worktrees["verification_pass_rate_pct"]}%)
- Features that merged into `main` and passed every check there: \
{worktrees["integrations_passed"]}/{worktrees["integrations"]} \
({worktrees["integration_pass_rate_pct"]}%)
- Isolation probes that read another task's file: {worktrees["probe_collisions"]} of \
{worktrees["probe_reads"]}
- Files missing from a commit or that belonged to another task: \
{worktrees["foreign_files"]}

How to read this:

- Each task includes {_ms(worktrees["simulated_model_s_per_task"])} of simulated model \
time. The median sequential task took {_ms(worktrees["median_sequential_task_s"])}, so \
the rest is git, file, and Python work. Real model time is far longer, which hides \
more of that overhead.
- Each module imports the modules it depends on, so its check passes only if their \
branches were merged into its worktree.
- The probe has every task write its id to the same path and read it back a turn later.

## 4. Crash recovery

Each trial copies the SQLite database and its write-ahead log partway through a run, \
at crash points spread over the run, then resumes from the copy and finishes.

{recovery_table}

How to read this:

- Recovery time covers opening the database, loading and validating every event, and \
rebuilding the graph and state, up to a scheduler that is ready to run. The files are \
in the page cache.
- With {next(iter(recovery["sizes"].values()))["trials"]} trials per size, p95 is \
close to the slowest trial.
- Interrupted tasks had started but not reported a result. They run again by design, \
so a task's own side effects should be safe to repeat.
- The copy stands in for a killed process. Loss of power is not tested.
"""


def render_summary(results: Mapping[str, Any]) -> str:
    suites = results["suites"]
    scheduling, planner = suites["scheduling"], suites["planner"]
    worktrees = suites["worktrees"]
    lines = [f"Dagvora benchmarks ({results['elapsed_s']:.1f}s)", ""]
    lines.append(f"1. Scheduling, {scheduling['scenario_count']} scenarios")
    for name, row in scheduling["strategies"].items():
        lines.append(
            f"   {name:<30} {row['resolution_rate_pct']:>5}% resolved  "
            f"{row['wall_s']:>5.2f}s  peak {row['max_peak_concurrency']:>2}  "
            f"{row['wasted_s'] * 1000:>4.0f}ms wasted  "
            f"{row['mutations_applied']} mutations"
        )
    lines.append(
        f"   Dynamic vs. sequential: {scheduling['total_speedup']}x total, "
        f"{scheduling['median_speedup']}x median"
    )
    lines += [
        "",
        f"2. Planner, {planner['scenario_count']} scenarios",
        f"   {planner['initial_valid_rate_pct']}% valid at first, "
        f"{planner['repair_recovery_rate_pct']}% of the rest recovered, "
        f"{planner['mean_attempts']} attempts on average",
        f"   {planner['invariant_violations']} unwanted changes in "
        f"{planner['invariant_checks']} live graph checks",
        "",
        f"3. Git worktrees, {worktrees['feature_count']} features",
        f"   {worktrees['total_speedup']}x total speedup, "
        f"{worktrees['median_speedup']}x median",
        f"   {worktrees['tasks_verified']}/{worktrees['tasks_run']} tasks verified, "
        f"{worktrees['integrations_passed']}/{worktrees['integrations']} features "
        f"merged and passing, {worktrees['probe_collisions']} collisions",
        "",
        "4. Crash recovery",
    ]
    for size, row in suites["recovery"]["sizes"].items():
        lines.append(
            f"   {size:>3} tasks: {row['median_ms']:.2f}ms median, "
            f"{row['p95_ms']:.2f}ms p95, {row['duplicate_executions']} completed "
            f"tasks run again, {row['runs_finished']}/{row['trials']} finished"
        )
    for problem in results["broken_invariants"]:
        lines.append(f"\nBROKEN: {problem}")
    return "\n".join(lines)


def run_and_report(output_dir: Path, *, quick: bool = False) -> int:
    results = run_benchmarks(quick=quick)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    report_path = output_dir / "BENCHMARKS.md"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_markdown(results), encoding="utf-8")
    print(render_summary(results))
    print(f"\nWrote {results_path} and {report_path}")
    return 1 if results["broken_invariants"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Dagvora benchmarks.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument(
        "--quick", action="store_true", help="a small subset, to check that it works"
    )
    arguments = parser.parse_args()
    return run_and_report(arguments.output_dir, quick=arguments.quick)


if __name__ == "__main__":
    raise SystemExit(main())
