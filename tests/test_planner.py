import asyncio
import io
import json
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from email.message import Message
from typing import Any

import pytest
from pydantic import ValidationError

from dagvora.exceptions import DagvoraError, ProposalContextError
from dagvora.graph import TaskGraph
from dagvora.models import TaskSpec
from dagvora.planner import (
    DEFAULT_MODEL,
    AnthropicPlannerBackend,
    CallablePlannerBackend,
    DAGPlanner,
    PlanBackendResponse,
    PlanDraft,
    PlannedTask,
    PlannerError,
    PlanResult,
    RepoContext,
    TokenUsage,
)
from dagvora.proposals import (
    AddDependencyProposal,
    AddTaskProposal,
    ProposalHandle,
    ProposalQueue,
    current_proposals,
)
from dagvora.scheduler import RunSummary, Scheduler
from dagvora.state import ExecutionState, TaskState

Reply = PlanBackendResponse | PlanDraft | str | Exception
Script = Callable[[], Awaitable[None]]


class _ScriptedBackend:
    # returns one reply per call and records every prompt it was given
    def __init__(self, *replies: Reply) -> None:
        self._replies = list(replies)
        self.prompts: list[tuple[str, str]] = []

    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        self.prompts.append((system_prompt, user_prompt))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, PlanBackendResponse):
            return reply
        if isinstance(reply, PlanDraft):
            return PlanBackendResponse("", draft=reply)
        return PlanBackendResponse(reply)


class _ScriptedExecutor:
    # runs an optional async script per task id and records start and finish
    def __init__(self) -> None:
        self.scripts: dict[str, Script] = {}
        self.events: list[tuple[str, str]] = []

    def before(self, first: tuple[str, str], second: tuple[str, str]) -> bool:
        return self.events.index(first) < self.events.index(second)

    async def execute(self, spec: TaskSpec) -> None:
        self.events.append(("start", spec.id))
        script = self.scripts.get(spec.id)
        if script is not None:
            await script()
        self.events.append(("finish", spec.id))


class _Runtime:
    # a scheduler with its stores kept in reach for assertions
    def __init__(self, *task_ids: str, edges: tuple[tuple[str, str], ...] = ()) -> None:
        self.graph = TaskGraph()
        for task_id in task_ids:
            self.graph.add_task(TaskSpec(id=task_id, title=task_id))
        for prerequisite_id, dependent_id in edges:
            self.graph.add_dependency(prerequisite_id, dependent_id)
        self.state = ExecutionState(task_ids)
        self.executor = _ScriptedExecutor()
        self.scheduler = Scheduler(self.graph, self.executor, self.state)

    def move(self, task_id: str, *states: TaskState) -> None:
        for state in states:
            self.state.transition(task_id, state)

    def snapshot(self) -> tuple[object, ...]:
        return (
            dict(self.graph.tasks),
            {key: set(ids) for key, ids in self.graph.dependencies.items()},
            {key: set(ids) for key, ids in self.graph.dependents.items()},
            self.state.snapshot(),
        )

    def plan(self, planner: DAGPlanner, **options: Any) -> PlanResult:
        return asyncio.run(planner.plan_into("ship it", self.scheduler, **options))

    def run(self) -> RunSummary:
        return asyncio.run(self.scheduler.run())


def _draft(
    tasks: dict[str, tuple[str, ...]], *dependencies: tuple[str, str]
) -> PlanDraft:
    return PlanDraft.model_validate(
        {
            "tasks": [
                {"id": task_id, "title": task_id, "prerequisites": prerequisite_ids}
                for task_id, prerequisite_ids in tasks.items()
            ],
            "dependencies": [
                {"prerequisite_id": prerequisite_id, "dependent_id": dependent_id}
                for prerequisite_id, dependent_id in dependencies
            ],
        }
    )


GOOD = _draft({"a": (), "b": ("a",)})
CYCLE = _draft({"a": ("b",), "b": ("a",)})


# schemas


@pytest.mark.parametrize(
    "fields",
    [
        {"id": "", "title": "t"},
        {"id": "a", "title": ""},
        {"id": "a", "title": "t", "prerequisites": [""]},
        {"id": "a", "title": "t", "depends_on": ["b"]},
    ],
)
def test_planned_task_rejects_invalid_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PlannedTask.model_validate(fields)


def test_plan_draft_requires_a_task_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        PlanDraft(tasks=())
    with pytest.raises(ValidationError):
        GOOD.rationale = "changed"  # type: ignore[misc]


def test_token_usage_adds_every_field() -> None:
    first = TokenUsage(input_tokens=1, output_tokens=2, cost_usd=0.25)
    second = TokenUsage(input_tokens=10, output_tokens=20, cost_usd=0.5)
    expected = TokenUsage(input_tokens=11, output_tokens=22, cost_usd=0.75)

    assert first + second == expected
    assert first.add(second) == expected


# plan_into: accepted plans


def test_plan_is_applied_to_an_empty_scheduler_and_runs() -> None:
    runtime = _Runtime()
    draft = _draft({"a": (), "b": ("a",), "c": ("a",), "d": ("b", "c")})

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft)))
    summary = runtime.run()

    assert result.applied
    assert (result.attempts, result.repairs) == (1, 0)
    assert result.tasks_added == ("a", "b", "c", "d")
    assert result.edges_added == (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"))
    assert summary.completed == ("a", "b", "c", "d")
    events = runtime.executor
    assert events.before(("finish", "a"), ("start", "b"))
    assert events.before(("finish", "a"), ("start", "c"))
    assert events.before(("finish", "b"), ("start", "d"))
    assert events.before(("finish", "c"), ("start", "d"))


def test_outcomes_record_the_applied_proposals() -> None:
    runtime = _Runtime("old")

    result = runtime.plan(
        DAGPlanner(_ScriptedBackend(_draft({"a": ()}, ("a", "old")))),
        proposed_by="architect",
    )

    assert [outcome.proposal for outcome in result.outcomes] == [
        AddTaskProposal(proposed_by="architect", task=TaskSpec(id="a", title="a")),
        AddDependencyProposal(
            proposed_by="architect", prerequisite_id="a", dependent_id="old"
        ),
    ]
    assert all(outcome.applied for outcome in result.outcomes)


def test_out_of_order_tasks_are_sorted_with_ties_in_draft_order() -> None:
    runtime = _Runtime()
    draft = _draft({"d": ("c", "b"), "c": ("a",), "z": (), "b": ("a",), "a": ()})

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft)))

    assert result.tasks_added == ("z", "a", "c", "b", "d")
    assert runtime.graph.dependencies["d"] == {"b", "c"}


def test_task_descriptions_reach_the_graph() -> None:
    runtime = _Runtime()
    task = PlannedTask(id="a", title="Title", description="Details")

    runtime.plan(DAGPlanner(_ScriptedBackend(PlanDraft(tasks=(task,)))))

    assert runtime.graph.tasks["a"] == TaskSpec(
        id="a", title="Title", description="Details"
    )


def test_repeated_edges_are_added_once() -> None:
    runtime = _Runtime()
    draft = _draft({"a": (), "b": ("a", "a")}, ("a", "b"))

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft)))

    assert result.edges_added == (("a", "b"),)


def test_plan_extends_a_scheduler_that_already_has_tasks() -> None:
    runtime = _Runtime("old", "later", edges=(("old", "later"),))
    draft = _draft({"new": ("old",)}, ("new", "later"))

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft)))
    summary = runtime.run()

    assert result.edges_added == (("old", "new"), ("new", "later"))
    assert summary.completed == ("later", "new", "old")
    assert runtime.executor.before(("finish", "old"), ("start", "new"))
    assert runtime.executor.before(("finish", "new"), ("start", "later"))


def test_ready_task_returns_to_pending_behind_a_new_prerequisite() -> None:
    runtime = _Runtime("old")
    runtime.move("old", TaskState.READY)

    runtime.plan(DAGPlanner(_ScriptedBackend(_draft({"new": ()}, ("new", "old")))))

    assert runtime.state.state_of("old") is TaskState.PENDING


def test_edge_already_in_the_graph_is_not_added_again() -> None:
    runtime = _Runtime("a", "b", edges=(("a", "b"),))

    result = runtime.plan(
        DAGPlanner(_ScriptedBackend(_draft({"new": ()}, ("a", "b"))))
    )

    assert result.applied
    assert result.edges_added == ()


# plan_into: repairs


def test_cycle_is_fed_back_and_repaired() -> None:
    runtime = _Runtime()
    backend = _ScriptedBackend(CYCLE, GOOD)

    result = runtime.plan(DAGPlanner(backend))

    assert result.applied
    assert (result.attempts, result.repairs) == (2, 1)
    assert [attempt.accepted for attempt in result.history] == [False, True]
    assert result.history[0].draft == CYCLE
    (error,) = result.history[0].errors
    assert error.startswith("CycleError: dependencies form a cycle: a -> b -> a")
    assert "Attempt 1" not in backend.prompts[0][1]
    assert error in backend.prompts[1][1]
    assert CYCLE.model_dump_json() in backend.prompts[1][1]


def test_self_dependency_is_repaired() -> None:
    runtime = _Runtime()

    result = runtime.plan(DAGPlanner(_ScriptedBackend(_draft({"a": ("a",)}), GOOD)))

    assert result.repairs == 1
    assert "a -> a" in result.history[0].errors[0]


def test_cycle_through_existing_tasks_is_rejected() -> None:
    runtime = _Runtime("x", "y", edges=(("x", "y"),))
    before = runtime.snapshot()
    draft = _draft({"new": ("y",)}, ("new", "x"))

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft), max_repairs=0))

    assert not result.applied
    assert "new -> x -> y -> new" in result.history[0].errors[0]
    assert runtime.snapshot() == before


def test_missing_prerequisite_is_repaired() -> None:
    runtime = _Runtime()
    backend = _ScriptedBackend(_draft({"b": ("ghost",)}), GOOD)

    result = runtime.plan(DAGPlanner(backend))

    assert result.applied
    assert result.repairs == 1
    assert "MissingTaskError" in backend.prompts[1][1]
    assert "'ghost'" in backend.prompts[1][1]


def test_dependency_on_a_missing_dependent_is_rejected() -> None:
    draft = _draft({"a": ()}, ("a", "ghost"))

    result = _Runtime().plan(DAGPlanner(_ScriptedBackend(draft), max_repairs=0))

    assert "unknown task 'ghost'" in result.history[0].errors[0]


def test_duplicate_id_within_the_draft_is_repaired() -> None:
    task = PlannedTask(id="a", title="a")
    backend = _ScriptedBackend(PlanDraft(tasks=(task, task)), GOOD)

    result = _Runtime().plan(DAGPlanner(backend))

    assert result.repairs == 1
    assert "'a' appears more than once" in result.history[0].errors[0]


def test_duplicate_of_an_existing_task_is_repaired() -> None:
    runtime = _Runtime("a")
    backend = _ScriptedBackend(GOOD, _draft({"b": ("a",)}))

    result = runtime.plan(DAGPlanner(backend))

    assert result.tasks_added == ("b",)
    assert "'a' already exists" in result.history[0].errors[0]


@pytest.mark.parametrize(
    "states",
    [
        (TaskState.RUNNING,),
        (TaskState.RUNNING, TaskState.COMPLETED),
        (TaskState.RUNNING, TaskState.FAILED),
    ],
)
def test_new_prerequisite_of_a_started_task_is_rejected(
    states: tuple[TaskState, ...],
) -> None:
    runtime = _Runtime("old")
    runtime.move("old", TaskState.READY, *states)
    before = runtime.snapshot()
    draft = _draft({"new": ()}, ("new", "old"))

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft), max_repairs=0))

    (error,) = result.history[0].errors
    assert error.startswith("TaskStartedError")
    assert states[-1].value in error
    assert runtime.snapshot() == before


def test_every_error_in_a_draft_is_reported_at_once() -> None:
    runtime = _Runtime("old")
    draft = _draft({"old": (), "a": ("b", "ghost"), "b": ("a",)})

    result = runtime.plan(DAGPlanner(_ScriptedBackend(draft), max_repairs=0))

    assert [error.split(":")[0] for error in result.history[0].errors] == [
        "DuplicateTaskError",
        "MissingTaskError",
        "CycleError",
    ]


def test_graph_change_during_generation_is_validated_against() -> None:
    runtime = _Runtime()
    calls: list[str] = []

    async def generate(system_prompt: str, user_prompt: str) -> PlanDraft:
        calls.append(user_prompt)
        if len(calls) == 1:
            # another writer takes the id while the model is thinking
            runtime.scheduler.add_task(TaskSpec(id="a", title="a"))
            return GOOD
        return _draft({"b": ("a",)})

    result = runtime.plan(DAGPlanner(CallablePlannerBackend(generate)))

    assert result.repairs == 1
    assert "Existing tasks" not in calls[0]
    assert '{"id": "a", "state": "PENDING"}' in calls[1]


def test_id_known_only_to_the_state_store_is_rejected_before_any_write() -> None:
    graph = TaskGraph()
    state = ExecutionState(["b"])
    scheduler = Scheduler(graph, _ScriptedExecutor(), state)
    planner = DAGPlanner(_ScriptedBackend(GOOD), max_repairs=0)

    result = asyncio.run(planner.plan_into("ship it", scheduler))

    assert not result.applied
    assert graph.tasks == {}
    assert state.snapshot() == {"b": TaskState.PENDING}


# plan_into: parsing


@pytest.mark.parametrize(
    "template",
    [
        "PLAN",
        "```json\nPLAN\n```",
        "```\nPLAN\n```",
        "Here is the {draft}:\n\nPLAN\n\nLet me know.",
    ],
)
def test_plan_is_extracted_from_raw_text(template: str) -> None:
    # the fence inside a string must not end the plan early
    task = PlannedTask(id="a", title="a", description="run ```make``` {now}")
    plan = PlanDraft(tasks=(task,))
    text = template.replace("PLAN", plan.model_dump_json())

    result = _Runtime().plan(DAGPlanner(_ScriptedBackend(text), max_repairs=0))

    assert result.history[0].draft == plan


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"tasks": [{"id": "a", "title": "a"},]}', "Invalid JSON"),
        ("I cannot help with that.", "Invalid JSON"),
        ("", "Invalid JSON"),
        ('{"tasks": []}', "invalid plan at tasks:"),
        ('{"tasks": [{"id": "a"}]}', "invalid plan at tasks.0.title:"),
    ],
)
def test_unparseable_output_is_repaired(text: str, expected: str) -> None:
    backend = _ScriptedBackend(text, GOOD.model_dump_json())

    result = _Runtime().plan(DAGPlanner(backend))

    assert result.applied
    assert result.repairs == 1
    assert expected in result.history[0].errors[0]
    assert result.history[0].draft is None
    assert expected in backend.prompts[1][1]


def test_response_marked_unusable_is_repaired_even_if_it_parses() -> None:
    cut_off = PlanBackendResponse(GOOD.model_dump_json(), error="cut off")

    result = _Runtime().plan(DAGPlanner(_ScriptedBackend(cut_off, GOOD)))

    assert result.repairs == 1
    assert result.history[0].errors == ("cut off",)


# plan_into: failure


def test_exhausted_repairs_leave_the_scheduler_unchanged() -> None:
    runtime = _Runtime("x", "y", edges=(("x", "y"),))
    runtime.move("x", TaskState.READY)
    before = runtime.snapshot()
    # the valid task must not leak out of a draft that is rejected as a whole
    draft = _draft({"fine": (), "bad": ("ghost",)}, ("fine", "x"))
    backend = _ScriptedBackend(draft, CYCLE, "nonsense")

    result = runtime.plan(DAGPlanner(backend, max_repairs=2))

    assert not result.applied
    assert (result.attempts, result.repairs) == (3, 2)
    assert (result.tasks_added, result.edges_added, result.outcomes) == ((), (), ())
    assert [attempt.attempt for attempt in result.history] == [1, 2, 3]
    assert runtime.snapshot() == before
    # the last prompt carries the errors of both earlier attempts
    assert "'ghost'" in backend.prompts[2][1]
    assert "CycleError" in backend.prompts[2][1]


def test_exhausted_repairs_raise_when_asked() -> None:
    runtime = _Runtime("x")
    before = runtime.snapshot()
    planner = DAGPlanner(
        _ScriptedBackend(CYCLE, CYCLE), max_repairs=1, raise_on_failure=True
    )

    with pytest.raises(PlannerError, match=r"after 2 attempt.*CycleError") as caught:
        runtime.plan(planner)

    assert isinstance(caught.value, DagvoraError)
    assert caught.value.result is not None
    assert caught.value.result.attempts == 2
    assert runtime.snapshot() == before


def test_backend_failure_stops_planning_without_using_repairs() -> None:
    runtime = _Runtime("x")
    before = runtime.snapshot()
    usage = TokenUsage(input_tokens=5)
    backend = _ScriptedBackend(
        PlanBackendResponse("", draft=CYCLE, usage=usage), RuntimeError("offline")
    )

    result = runtime.plan(DAGPlanner(backend, max_repairs=5))

    assert not result.applied
    assert result.attempts == 2
    assert result.usage == usage
    assert result.history[1].errors == ("backend failed: RuntimeError: offline",)
    assert runtime.snapshot() == before


def test_backend_failure_is_chained_when_raising() -> None:
    cause = RuntimeError("offline")
    planner = DAGPlanner(_ScriptedBackend(cause), raise_on_failure=True)

    with pytest.raises(PlannerError, match="offline") as caught:
        _Runtime().plan(planner)

    assert caught.value.__cause__ is cause


def test_usage_accumulates_across_repairs() -> None:
    def reply(draft: PlanDraft, tokens: int) -> PlanBackendResponse:
        usage = TokenUsage(input_tokens=tokens, output_tokens=1, cost_usd=0.5)
        return PlanBackendResponse("", draft=draft, usage=usage)

    backend = _ScriptedBackend(reply(CYCLE, 10), reply(CYCLE, 20), reply(GOOD, 30))

    result = _Runtime().plan(DAGPlanner(backend))

    assert result.usage == TokenUsage(input_tokens=60, output_tokens=3, cost_usd=1.5)
    assert [attempt.usage.input_tokens for attempt in result.history] == [10, 20, 30]


def test_invalid_arguments_are_rejected() -> None:
    backend = _ScriptedBackend()
    with pytest.raises(ValueError, match="max_repairs"):
        DAGPlanner(backend, max_repairs=-1)
    with pytest.raises(ValueError, match="goal"):
        asyncio.run(DAGPlanner(backend).plan_into(" ", _Runtime().scheduler))
    with pytest.raises(ValueError, match="proposed_by"):
        _Runtime().plan(DAGPlanner(backend), proposed_by="")
    assert backend.prompts == []


# prompts


def test_prompts_carry_the_goal_context_existing_tasks_and_schema() -> None:
    runtime = _Runtime("x", "y", edges=(("x", "y"),))
    runtime.move("x", TaskState.READY, TaskState.RUNNING)
    backend = _ScriptedBackend(GOOD)
    context = RepoContext(
        summary="A DAG runtime", files=("src/a.py",), constraints=("no new deps",)
    )

    runtime.plan(DAGPlanner(backend), context=context)

    system_prompt, user_prompt = backend.prompts[0]
    assert '"prerequisites"' in system_prompt
    for expected in (
        "ship it",
        "A DAG runtime",
        "- src/a.py",
        "- no new deps",
        '{"id": "x", "state": "RUNNING"}',
        '{"id": "y", "state": "PENDING", "prerequisites": ["x"]}',
    ):
        assert expected in user_prompt


# callable backend


def test_callable_backend_accepts_sync_and_async_callables() -> None:
    async def reply_async(system_prompt: str, user_prompt: str) -> PlanDraft:
        return GOOD

    async def scenario() -> None:
        response = PlanBackendResponse("raw", usage=TokenUsage(input_tokens=1))
        as_is = CallablePlannerBackend(lambda system, user: response)
        text = CallablePlannerBackend(lambda system, user: f"{system}|{user}")

        assert await as_is.generate("s", "u") is response
        assert (await text.generate("s", "u")).raw_text == "s|u"
        drafted = await CallablePlannerBackend(reply_async).generate("s", "u")
        assert drafted.draft == GOOD

    asyncio.run(scenario())


def test_callable_backend_rejects_other_return_types() -> None:
    backend = CallablePlannerBackend(lambda system, user: 7)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="not int"):
        asyncio.run(backend.generate("s", "u"))


# expand_task


def test_worker_expands_the_running_graph_and_the_new_tasks_execute() -> None:
    runtime = _Runtime("scout", "release", edges=(("scout", "release"),))
    draft = _draft({"fix": ("audit",), "audit": ("scout",)}, ("fix", "release"))
    backend = _ScriptedBackend(draft)
    results: list[PlanResult] = []

    async def scout() -> None:
        results.append(
            await DAGPlanner(backend).expand_task(
                "cover the gap", current_proposals(), ["scout", "release"]
            )
        )
        # the plan was only queued; the scheduler is still the single writer
        assert set(runtime.graph.tasks) == {"scout", "release"}

    runtime.executor.scripts["scout"] = scout
    summary = runtime.run()

    (result,) = results
    assert result.applied
    assert result.tasks_added == ("audit", "fix")
    assert result.edges_added == (
        ("scout", "audit"),
        ("audit", "fix"),
        ("fix", "release"),
    )
    assert result.outcomes == ()
    assert summary.completed == ("audit", "fix", "release", "scout")
    assert [outcome.applied for outcome in summary.proposals] == [True] * 3
    assert {o.proposal.proposed_by for o in summary.proposals} == {"scout"}
    assert runtime.executor.before(("finish", "audit"), ("start", "fix"))
    assert runtime.executor.before(("finish", "fix"), ("start", "release"))
    assert "running task 'scout'" in backend.prompts[0][1]


def test_expanded_tasks_run_while_the_proposing_worker_is_still_running() -> None:
    runtime = _Runtime("scout")

    async def scenario() -> RunSummary:
        helped = asyncio.Event()

        async def scout() -> None:
            planner = DAGPlanner(_ScriptedBackend(_draft({"help": ()})))
            await planner.expand_task("get help", current_proposals())
            await helped.wait()

        async def help_scout() -> None:
            helped.set()

        runtime.executor.scripts = {"scout": scout, "help": help_scout}
        return await asyncio.wait_for(runtime.scheduler.run(), timeout=5)

    assert asyncio.run(scenario()).completed == ("help", "scout")


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        (CYCLE, "CycleError"),
        (_draft({"a": ("ghost",)}), "MissingTaskError"),
        (_draft({"known": ()}), "DuplicateTaskError"),
        (_draft({"scout": ()}), "DuplicateTaskError"),
        (_draft({"a": ()}, ("a", "scout")), "TaskStartedError"),
    ],
)
def test_expand_repairs_invalid_drafts_before_proposing(
    draft: PlanDraft, expected: str
) -> None:
    queue = ProposalQueue()
    handle = ProposalHandle("scout", queue)
    planner = DAGPlanner(_ScriptedBackend(draft, _draft({"a": ("known",)})))

    result = asyncio.run(planner.expand_task("more", handle, ["known"]))

    assert result.repairs == 1
    assert result.history[0].errors[0].startswith(expected)
    assert queue.drain() == [
        AddTaskProposal(
            proposed_by="scout",
            task=TaskSpec(id="a", title="a"),
            prerequisites=("known",),
        )
    ]


def test_failed_expand_proposes_nothing() -> None:
    queue = ProposalQueue()
    handle = ProposalHandle("scout", queue)

    quiet = DAGPlanner(_ScriptedBackend(CYCLE), max_repairs=0)
    assert not asyncio.run(quiet.expand_task("more", handle)).applied
    loud = DAGPlanner(_ScriptedBackend(CYCLE), max_repairs=0, raise_on_failure=True)
    with pytest.raises(PlannerError):
        asyncio.run(loud.expand_task("more", handle))

    assert len(queue) == 0


def test_expand_through_a_closed_handle_proposes_nothing() -> None:
    queue = ProposalQueue()
    handle = ProposalHandle("scout", queue)
    handle.close()

    with pytest.raises(ProposalContextError):
        asyncio.run(DAGPlanner(_ScriptedBackend(GOOD)).expand_task("more", handle))

    assert len(queue) == 0


# anthropic backend


class _Transport:
    # stands in for the network: records requests and replays one reply
    def __init__(self, reply: dict[str, Any] | bytes | Exception) -> None:
        self._reply = reply
        self.requests: list[tuple[urllib.request.Request, float]] = []

    def __call__(self, request: urllib.request.Request, timeout_s: float) -> bytes:
        self.requests.append((request, timeout_s))
        if isinstance(self._reply, Exception):
            raise self._reply
        if isinstance(self._reply, bytes):
            return self._reply
        return json.dumps(self._reply).encode()


def _message(*content: dict[str, Any], stop_reason: str = "tool_use") -> dict[str, Any]:
    return {
        "type": "message",
        "content": list(content),
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }


def _tool_use(plan: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_1", "name": "submit_plan", "input": plan}


def _generate(
    reply: dict[str, Any] | bytes | Exception, **options: Any
) -> PlanBackendResponse:
    backend = AnthropicPlannerBackend(
        api_key="test-key", transport=_Transport(reply), **options
    )
    return asyncio.run(backend.generate("system", "user"))


def _http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.anthropic.com", code, "reason", Message(), io.BytesIO(body)
    )


def test_anthropic_request_payload() -> None:
    transport = _Transport(_message(_tool_use(GOOD.model_dump(mode="json"))))
    backend = AnthropicPlannerBackend(
        api_key="test-key", max_tokens=99, timeout_s=7, transport=transport
    )

    asyncio.run(backend.generate("system prompt", "user prompt"))

    ((request, timeout_s),) = transport.requests
    assert timeout_s == 7
    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert request.get_method() == "POST"
    headers = {name.lower(): value for name, value in request.header_items()}
    assert headers["x-api-key"] == "test-key"
    assert headers["anthropic-version"] == "2026-10-21"
    assert headers["content-type"] == "application/json"
    payload = json.loads(request.data)
    assert payload["model"] == DEFAULT_MODEL == "claude-sonnet-5-6"
    assert payload["max_tokens"] == 99
    assert payload["system"].startswith("system prompt")
    assert "submit_plan" in payload["system"]
    assert payload["messages"] == [{"role": "user", "content": "user prompt"}]
    (tool,) = payload["tools"]
    assert tool["name"] == "submit_plan"
    assert tool["input_schema"] == PlanDraft.model_json_schema()
    # current models reject a forced tool choice
    assert payload["tool_choice"]["type"] == "auto"


def test_anthropic_tool_use_is_parsed_with_usage_and_cost() -> None:
    response = _generate(
        _message(
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": "Submitting."},
            _tool_use(GOOD.model_dump(mode="json")),
        )
    )

    assert response.draft == GOOD
    assert response.error is None
    assert response.usage.input_tokens == 1000
    assert response.usage.output_tokens == 200
    # 1000 tokens at $2 and 200 at $10 per million
    assert response.usage.cost_usd == pytest.approx(0.004)


@pytest.mark.parametrize(
    ("options", "cost"),
    [
        ({"model": "claude-opus-5-6"}, 0.008),
        ({"model": "custom", "prices": (1.0, 5.0)}, 0.002),
        ({"model": "custom"}, 0.0),
    ],
)
def test_anthropic_cost_follows_the_model(options: dict[str, Any], cost: float) -> None:
    response = _generate(_message(), **options)

    assert response.usage.cost_usd == pytest.approx(cost)


def test_anthropic_text_reply_falls_back_to_json_in_text() -> None:
    text = f"Here you go:\n```json\n{GOOD.model_dump_json()}\n```"
    reply = _message({"type": "text", "text": text}, stop_reason="end_turn")
    backend = AnthropicPlannerBackend(api_key="test-key", transport=_Transport(reply))
    runtime = _Runtime()

    result = runtime.plan(DAGPlanner(backend, max_repairs=0))

    assert result.applied
    assert set(runtime.graph.tasks) == {"a", "b"}


def test_anthropic_invalid_tool_input_becomes_a_repairable_error() -> None:
    backend = AnthropicPlannerBackend(
        api_key="test-key",
        transport=_Transport(_message(_tool_use({"tasks": [{"id": "a"}]}))),
    )

    result = _Runtime().plan(DAGPlanner(backend, max_repairs=0))

    assert "tasks.0.title" in result.history[0].errors[0]


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("max_tokens", "cut off at 16000"), ("refusal", "stopped with refusal")],
)
def test_anthropic_incomplete_reply_is_not_used(
    stop_reason: str, expected: str
) -> None:
    response = _generate(
        _message(_tool_use(GOOD.model_dump(mode="json")), stop_reason=stop_reason)
    )

    assert response.draft is None
    assert response.error is not None
    assert expected in response.error
    assert response.usage.output_tokens == 200


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            _http_error(
                401,
                b'{"error": {"type": "authentication_error", "message": "bad key"}}',
            ),
            "HTTP 401: authentication_error: bad key",
        ),
        (_http_error(502, b"<html>"), "HTTP 502: <html>"),
        (_http_error(500, b""), "HTTP 500: reason"),
        (urllib.error.URLError("no route"), "request failed: .*no route"),
        (TimeoutError("timed out"), "request failed: timed out"),
    ],
)
def test_anthropic_transport_errors_become_planner_errors(
    error: Exception, expected: str
) -> None:
    with pytest.raises(PlannerError, match=expected) as caught:
        _generate(error)

    assert "test-key" not in str(caught.value)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"content": [{}]}'])
def test_anthropic_unexpected_body_becomes_a_planner_error(body: bytes) -> None:
    with pytest.raises(PlannerError, match="unexpected Anthropic API response"):
        _generate(body)


def test_anthropic_api_key_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _Transport(_message())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")

    asyncio.run(AnthropicPlannerBackend(transport=transport).generate("s", "u"))

    assert transport.requests[0][0].get_header("X-api-key") == "env-key"


def test_anthropic_missing_api_key_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(PlannerError, match="ANTHROPIC_API_KEY"):
        AnthropicPlannerBackend()


@pytest.mark.parametrize("options", [{"max_tokens": 0}, {"timeout_s": 0}])
def test_anthropic_limits_must_be_positive(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be"):
        AnthropicPlannerBackend(api_key="test-key", **options)
