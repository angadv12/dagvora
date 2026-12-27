import asyncio
import heapq
import inspect
import json
import os
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .exceptions import CycleError, DagvoraError
from .graph import TaskGraph
from .models import TaskSpec
from .proposals import AddDependencyProposal, AddTaskProposal, ProposalHandle
from .scheduler import ProposalOutcome, Scheduler
from .state import TaskState

TaskId = Annotated[str, Field(min_length=1)]


class PlannedTask(BaseModel):
    # unknown keys are rejected so a misnamed field such as depends_on becomes
    # repair feedback instead of a silently dropped edge
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: TaskId
    title: str = Field(min_length=1)
    description: str | None = None
    prerequisites: tuple[TaskId, ...] = ()


class PlannedDependency(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # the edge runs from prerequisite to dependent
    prerequisite_id: TaskId
    dependent_id: TaskId


class PlanDraft(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[PlannedTask, ...] = Field(min_length=1)
    # prerequisites cover edges into new tasks; these are the only way to make
    # an existing task wait for a new one
    dependencies: tuple[PlannedDependency, ...] = ()
    rationale: str | None = None


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)

    def add(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return self.add(other)


NO_USAGE = TokenUsage()


@dataclass(frozen=True)
class RepoContext:
    summary: str = ""
    files: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanBackendResponse:
    raw_text: str
    # none when the planner should parse raw_text itself
    draft: PlanDraft | None = None
    usage: TokenUsage = NO_USAGE
    # set when the output must not be used even if it parses, such as a reply
    # cut off at the token limit; it becomes repair feedback
    error: str | None = None


@dataclass(frozen=True)
class PlanAttempt:
    attempt: int
    accepted: bool
    errors: tuple[str, ...]
    usage: TokenUsage
    draft: PlanDraft | None = None


@dataclass(frozen=True)
class PlanResult:
    # plan_into: the plan is in the scheduler
    # expand_task: the plan passed validation and was queued as proposals
    applied: bool
    attempts: int
    repairs: int
    tasks_added: tuple[str, ...]
    edges_added: tuple[tuple[str, str], ...]
    # empty for expand_task: the scheduler rules on queued proposals later and
    # reports its verdicts in RunSummary.proposals
    outcomes: tuple[ProposalOutcome, ...]
    usage: TokenUsage
    history: tuple[PlanAttempt, ...]


class PlannerError(DagvoraError, RuntimeError):
    def __init__(self, message: str, result: PlanResult | None = None) -> None:
        super().__init__(message)
        # the failed result, so its history and usage survive the raise
        self.result = result


class PlannerBackend(Protocol):
    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        ...


BackendReply = PlanBackendResponse | PlanDraft | str


class CallablePlannerBackend:
    # a sync callable runs on the event loop, so one that blocks should be
    # wrapped in asyncio.to_thread by its author
    def __init__(
        self, function: Callable[[str, str], BackendReply | Awaitable[BackendReply]]
    ) -> None:
        self._function = function

    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        reply = self._function(system_prompt, user_prompt)
        if inspect.isawaitable(reply):
            reply = await reply
        if isinstance(reply, PlanBackendResponse):
            return reply
        if isinstance(reply, PlanDraft):
            return PlanBackendResponse(reply.model_dump_json(), draft=reply)
        if isinstance(reply, str):
            return PlanBackendResponse(reply)
        raise TypeError(
            "planner callable must return PlanBackendResponse, PlanDraft, or "
            f"str, not {type(reply).__name__}"
        )


ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_MODEL = "claude-sonnet-5-6"
SUBMIT_PLAN_TOOL = "submit_plan"

# usd per million input and output tokens, from the public price list
MODEL_PRICES: Mapping[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    # prompts over 100k tokens cost more; the estimate ignores that tier
    "claude-haiku-5-5": (0.1, 0.5),
    "claude-haiku-4-5": (1.0, 5.0),
}

# any other stop reason means the reply is cut short, refused, or unusable
_USABLE_STOP_REASONS = frozenset({None, "tool_use", "end_turn", "stop_sequence"})

# sends the request and returns the response body; raises urllib's HTTPError,
# URLError, or TimeoutError on failure
Transport = Callable[[urllib.request.Request, float], bytes]


def _urllib_transport(request: urllib.request.Request, timeout_s: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read()


class AnthropicPlannerBackend:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16_000,
        timeout_s: float = 300.0,
        prices: tuple[float, float] | None = None,
        transport: Transport | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise PlannerError(
                "missing Anthropic API key: pass api_key or set ANTHROPIC_API_KEY"
            )
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1: {max_tokens}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0: {timeout_s}")
        self._api_key = resolved_key
        self._model = model
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        # an unlisted model costs 0.0 unless the caller passes its prices
        self._prices = prices or MODEL_PRICES.get(model, (0.0, 0.0))
        self._transport = transport or _urllib_transport

    async def generate(
        self, system_prompt: str, user_prompt: str
    ) -> PlanBackendResponse:
        request = self._build_request(system_prompt, user_prompt)
        try:
            body = await asyncio.to_thread(
                self._transport, request, self._timeout_s
            )
        except urllib.error.HTTPError as error:
            raise PlannerError(
                f"Anthropic API returned HTTP {error.code}: "
                f"{_http_error_detail(error)}"
            ) from error
        except OSError as error:
            # URLError and TimeoutError are both OSError
            raise PlannerError(f"Anthropic API request failed: {error}") from error
        return self._parse_response(body)

    def _build_request(
        self, system_prompt: str, user_prompt: str
    ) -> urllib.request.Request:
        payload = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": (
                f"{system_prompt}\n\nSubmit the plan by calling the "
                f"{SUBMIT_PLAN_TOOL} tool exactly once."
            ),
            "messages": [{"role": "user", "content": user_prompt}],
            "tools": [
                {
                    "name": SUBMIT_PLAN_TOOL,
                    "description": "Submit the complete task plan.",
                    "input_schema": PlanDraft.model_json_schema(),
                }
            ],
            # current models reject a forced tool choice, so the system prompt
            # asks for the call and the text fallback covers a miss
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        return urllib.request.Request(
            ANTHROPIC_MESSAGES_URL,
            data=json.dumps(payload).encode(),
            headers={
                "content-type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
            method="POST",
        )

    def _parse_response(self, body: bytes) -> PlanBackendResponse:
        try:
            message = json.loads(body)
            blocks = message["content"]
            usage = self._usage(message.get("usage") or {})
            stop_reason = message.get("stop_reason")
            plans = [
                block["input"]
                for block in blocks
                if block["type"] == "tool_use" and block["name"] == SUBMIT_PLAN_TOOL
            ]
            text = "\n".join(
                block["text"] for block in blocks if block["type"] == "text"
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise PlannerError(
                f"unexpected Anthropic API response: {type(error).__name__}: {error}"
            ) from error

        raw_text = json.dumps(plans[0]) if plans else text
        if stop_reason not in _USABLE_STOP_REASONS:
            # a truncated tool input can still parse as a smaller valid plan
            return PlanBackendResponse(
                raw_text,
                usage=usage,
                error=_stop_reason_error(stop_reason, self._max_tokens),
            )
        draft = None
        if plans:
            try:
                draft = PlanDraft.model_validate(plans[0])
            except ValidationError:
                # the planner parses raw_text again and reports what is wrong
                draft = None
        return PlanBackendResponse(raw_text, draft=draft, usage=usage)

    def _usage(self, usage: Mapping[str, Any]) -> TokenUsage:
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        input_price, output_price = self._prices
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=(input_tokens * input_price + output_tokens * output_price)
            / 1_000_000,
        )


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read().decode(errors="replace")
    except OSError:
        return str(error.reason)
    try:
        detail = json.loads(body)["error"]
        return f"{detail['type']}: {detail['message']}"
    except (ValueError, KeyError, TypeError):
        return body[:500] or str(error.reason)


def _stop_reason_error(stop_reason: str, max_tokens: int) -> str:
    if stop_reason == "max_tokens":
        return (
            f"response was cut off at {max_tokens} output tokens; "
            "submit a shorter plan"
        )
    return f"response is unusable: the model stopped with {stop_reason}"


@dataclass(frozen=True)
class _Baseline:
    # what a draft is checked against; graph is a private copy that validation
    # may write to, and a state is none when the caller cannot see it
    graph: TaskGraph
    states: Mapping[str, TaskState | None]


@dataclass(frozen=True)
class _ValidPlan:
    # in dependency order, each with its complete prerequisites
    tasks: tuple[tuple[TaskSpec, tuple[str, ...]], ...]
    # edges into tasks that already exist
    dependencies: tuple[tuple[str, str], ...]

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(spec.id for spec, _ in self.tasks)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        task_edges = tuple(
            (prerequisite_id, spec.id)
            for spec, prerequisite_ids in self.tasks
            for prerequisite_id in prerequisite_ids
        )
        return task_edges + self.dependencies


@dataclass(frozen=True)
class _Drafted:
    # plan is none when every attempt failed
    plan: _ValidPlan | None
    history: tuple[PlanAttempt, ...]
    # the exception that stopped planning early, if the backend raised
    cause: Exception | None = None


class DAGPlanner:
    def __init__(
        self,
        backend: PlannerBackend,
        *,
        max_repairs: int = 3,
        raise_on_failure: bool = False,
    ) -> None:
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0: {max_repairs}")
        self._backend = backend
        self._max_repairs = max_repairs
        self._raise_on_failure = raise_on_failure

    async def plan_into(
        self,
        goal: str,
        scheduler: Scheduler,
        *,
        context: RepoContext | None = None,
        proposed_by: str = "planner",
    ) -> PlanResult:
        _require_text("goal", goal)
        _require_text("proposed_by", proposed_by)
        drafted = await self._draft(
            lambda: _live_baseline(scheduler),
            lambda baseline: _user_prompt(goal, context, baseline),
        )
        if drafted.plan is None:
            return self._failure(drafted)

        # no await since the plan was validated, so the live graph still matches
        # the baseline and none of these calls can be rejected
        outcomes: list[ProposalOutcome] = []
        for spec, prerequisite_ids in drafted.plan.tasks:
            task_proposal = AddTaskProposal(
                proposed_by=proposed_by, task=spec, prerequisites=prerequisite_ids
            )
            scheduler.add_task(
                task_proposal.task, prerequisites=task_proposal.prerequisites
            )
            outcomes.append(ProposalOutcome(task_proposal, applied=True))
        for prerequisite_id, dependent_id in drafted.plan.dependencies:
            edge_proposal = AddDependencyProposal(
                proposed_by=proposed_by,
                prerequisite_id=prerequisite_id,
                dependent_id=dependent_id,
            )
            scheduler.add_dependency(
                edge_proposal.prerequisite_id, edge_proposal.dependent_id
            )
            outcomes.append(ProposalOutcome(edge_proposal, applied=True))
        return _result(drafted, tuple(outcomes))

    async def expand_task(
        self,
        goal: str,
        handle: ProposalHandle,
        existing_task_ids: Iterable[str] = (),
        *,
        context: RepoContext | None = None,
    ) -> PlanResult:
        # a worker cannot see the graph or the state, so this checks only what
        # the ids allow; the scheduler still validates every proposal it drains
        _require_text("goal", goal)
        known_ids = tuple(dict.fromkeys((handle.task_id, *existing_task_ids)))
        drafted = await self._draft(
            lambda: _worker_baseline(handle.task_id, known_ids),
            lambda baseline: _user_prompt(
                goal, context, baseline, current_task_id=handle.task_id
            ),
        )
        if drafted.plan is None:
            return self._failure(drafted)

        # submitted without an await, so the scheduler drains the plan as a whole
        for spec, prerequisite_ids in drafted.plan.tasks:
            handle.propose_task(spec, prerequisites=prerequisite_ids)
        for prerequisite_id, dependent_id in drafted.plan.dependencies:
            handle.propose_dependency(prerequisite_id, dependent_id)
        return _result(drafted)

    async def _draft(
        self,
        read_baseline: Callable[[], _Baseline],
        build_prompt: Callable[[_Baseline], str],
    ) -> _Drafted:
        system_prompt = _system_prompt()
        history: list[PlanAttempt] = []
        feedback: list[str] = []

        for attempt in range(1, self._max_repairs + 2):
            user_prompt = "\n\n".join([build_prompt(read_baseline()), *feedback])
            try:
                response = await self._backend.generate(system_prompt, user_prompt)
            except Exception as error:
                # a new prompt cannot fix the backend, so spend no repairs on it
                reason = f"backend failed: {type(error).__name__}: {error}"
                history.append(PlanAttempt(attempt, False, (reason,), NO_USAGE))
                return _Drafted(None, tuple(history), cause=error)

            draft, errors = _read_draft(response)
            plan = None
            if draft is not None:
                # read again: the graph may have changed during the await
                plan, errors = _validate(draft, read_baseline())
            history.append(
                PlanAttempt(attempt, plan is not None, errors, response.usage, draft)
            )
            if plan is not None:
                return _Drafted(plan, tuple(history))
            feedback.append(_repair_feedback(attempt, response, errors))

        return _Drafted(None, tuple(history))

    def _failure(self, drafted: _Drafted) -> PlanResult:
        result = _result(drafted)
        if self._raise_on_failure:
            raise PlannerError(
                f"planning failed after {result.attempts} attempt(s): "
                + "; ".join(drafted.history[-1].errors),
                result,
            ) from drafted.cause
        return result


def _require_text(name: str, value: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} must not be blank")


def _result(
    drafted: _Drafted, outcomes: tuple[ProposalOutcome, ...] = ()
) -> PlanResult:
    plan = drafted.plan
    return PlanResult(
        applied=plan is not None,
        attempts=len(drafted.history),
        repairs=len(drafted.history) - 1,
        tasks_added=plan.task_ids if plan is not None else (),
        edges_added=plan.edges if plan is not None else (),
        outcomes=outcomes,
        usage=sum((attempt.usage for attempt in drafted.history), NO_USAGE),
        history=tuple(drafted.history),
    )


def _live_baseline(scheduler: Scheduler) -> _Baseline:
    # the scheduler has no public read access; this only copies from it
    live = scheduler._graph
    graph = TaskGraph()
    graph.tasks = dict(live.tasks)
    graph.dependencies = {key: set(ids) for key, ids in live.dependencies.items()}
    graph.dependents = {key: set(ids) for key, ids in live.dependents.items()}
    return _Baseline(graph, scheduler._state.snapshot())


def _worker_baseline(task_id: str, known_ids: Iterable[str]) -> _Baseline:
    graph = TaskGraph()
    states: dict[str, TaskState | None] = {}
    for known_id in known_ids:
        graph.add_task(TaskSpec(id=known_id, title=known_id))
        states[known_id] = None
    # the proposing worker is running, so nothing can be added in front of it
    states[task_id] = TaskState.RUNNING
    return _Baseline(graph, states)


def _read_draft(
    response: PlanBackendResponse,
) -> tuple[PlanDraft | None, tuple[str, ...]]:
    if response.error is not None:
        return None, (response.error,)
    if response.draft is not None:
        return response.draft, ()
    try:
        return PlanDraft.model_validate_json(_extract_json(response.raw_text)), ()
    except ValidationError as error:
        return None, tuple(
            f"invalid plan at {'.'.join(map(str, detail['loc'])) or 'top level'}: "
            f"{detail['msg']}"
            for detail in error.errors(include_url=False)
        )


def _extract_json(text: str) -> str:
    # decoding from each brace finds the plan inside code fences or prose, and
    # is not confused by a fence inside one of the plan's own strings
    decoder = json.JSONDecoder()
    start = text.find("{")
    first = start
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            pass
        else:
            if "tasks" in value:
                return text[start:end]
        start = text.find("{", start + 1)
    # no plan found; keep the outermost braces so the parse error is precise
    return text[first : text.rfind("}") + 1] if first != -1 else text.strip()


def _validate(
    draft: PlanDraft, baseline: _Baseline
) -> tuple[_ValidPlan | None, tuple[str, ...]]:
    graph, states = baseline.graph, baseline.states
    # the scheduler refuses an id that either store holds and a reference that
    # either store lacks
    taken_ids = graph.tasks.keys() | states.keys()
    known_ids = graph.tasks.keys() & states.keys()
    # a dict keeps the errors in order and drops repeats
    errors: dict[str, None] = {}

    tasks: dict[str, PlannedTask] = {}
    for task in draft.tasks:
        if task.id in tasks:
            errors[
                f"DuplicateTaskError: task id {task.id!r} appears more than once "
                "in the plan; give each task a unique id"
            ] = None
        elif task.id in taken_ids:
            errors[
                f"DuplicateTaskError: task id {task.id!r} already exists; choose a "
                "new id, or reference the existing task without listing it"
            ] = None
        else:
            tasks[task.id] = task
            graph.add_task(_to_spec(task))

    prerequisites = {
        task_id: dict.fromkeys(task.prerequisites) for task_id, task in tasks.items()
    }
    existing_edges: dict[tuple[str, str], None] = {}
    for edge in draft.dependencies:
        if edge.dependent_id in tasks:
            # belongs to a new task, so it is added together with that task
            prerequisites[edge.dependent_id][edge.prerequisite_id] = None
        else:
            existing_edges[(edge.prerequisite_id, edge.dependent_id)] = None

    known_ids = known_ids | tasks.keys()
    added_edges: list[tuple[str, str]] = []
    new_edges = [
        (prerequisite_id, task_id)
        for task_id, prerequisite_ids in prerequisites.items()
        for prerequisite_id in prerequisite_ids
    ]
    for prerequisite_id, dependent_id in [*new_edges, *existing_edges]:
        missing_ids = [
            task_id
            for task_id in dict.fromkeys((prerequisite_id, dependent_id))
            if task_id not in known_ids
        ]
        for missing_id in missing_ids:
            errors[
                f"MissingTaskError: dependency {prerequisite_id!r} -> "
                f"{dependent_id!r} references unknown task {missing_id!r}; add that "
                "task to the plan or remove the reference"
            ] = None
        if missing_ids:
            continue
        if dependent_id not in tasks:
            if prerequisite_id in graph.dependencies[dependent_id]:
                # already in the live graph, so there is nothing to change
                continue
            state = states[dependent_id]
            if state not in (None, TaskState.PENDING, TaskState.READY):
                errors[
                    f"TaskStartedError: cannot add prerequisite {prerequisite_id!r} "
                    f"to {dependent_id!r}, which is already {state.value}; remove "
                    "that dependency"
                ] = None
                continue
            added_edges.append((prerequisite_id, dependent_id))
        try:
            graph.add_dependency(prerequisite_id, dependent_id)
        except CycleError:
            cycle = [prerequisite_id, *_path(graph, dependent_id, prerequisite_id)]
            errors[
                f"CycleError: dependencies form a cycle: {' -> '.join(cycle)}; "
                "remove one of these edges"
            ] = None

    if errors:
        return None, tuple(errors)
    return (
        _ValidPlan(
            tasks=tuple(
                (_to_spec(tasks[task_id]), tuple(prerequisites[task_id]))
                for task_id in _topological_order(prerequisites)
            ),
            dependencies=tuple(added_edges),
        ),
        (),
    )


def _to_spec(task: PlannedTask) -> TaskSpec:
    return TaskSpec(id=task.id, title=task.title, description=task.description)


def _path(graph: TaskGraph, start_id: str, target_id: str) -> list[str]:
    # shortest path along dependents; the caller knows that one exists
    parents: dict[str, str | None] = {start_id: None}
    pending = deque([start_id])
    while target_id not in parents:
        task_id = pending.popleft()
        for dependent_id in sorted(graph.dependents[task_id]):
            if dependent_id not in parents:
                parents[dependent_id] = task_id
                pending.append(dependent_id)
    path: list[str] = []
    step: str | None = target_id
    while step is not None:
        path.append(step)
        step = parents[step]
    return path[::-1]


def _topological_order(prerequisites: Mapping[str, Iterable[str]]) -> list[str]:
    # kahn's algorithm over the new tasks of an acyclic plan; ties keep the
    # draft's order, which TaskGraph.topological_sort does not promise
    task_ids = list(prerequisites)
    positions = {task_id: index for index, task_id in enumerate(task_ids)}
    indegrees = dict.fromkeys(task_ids, 0)
    dependents: dict[str, list[str]] = {task_id: [] for task_id in task_ids}
    for task_id, prerequisite_ids in prerequisites.items():
        for prerequisite_id in prerequisite_ids:
            if prerequisite_id in positions:
                indegrees[task_id] += 1
                dependents[prerequisite_id].append(task_id)

    # built in ascending order, so it is already a heap
    ready = [positions[task_id] for task_id in task_ids if indegrees[task_id] == 0]
    ordered: list[str] = []
    while ready:
        task_id = task_ids[heapq.heappop(ready)]
        ordered.append(task_id)
        for dependent_id in dependents[task_id]:
            indegrees[dependent_id] -= 1
            if indegrees[dependent_id] == 0:
                heapq.heappush(ready, positions[dependent_id])
    return ordered


def _system_prompt() -> str:
    schema = json.dumps(PlanDraft.model_json_schema(), indent=2)
    return f"""\
You are the planner for Dagvora, a runtime that executes a DAG of tasks and runs \
independent tasks concurrently. Break the goal into concrete tasks.

Rules:
- Give every new task a unique, short, descriptive id.
- List in prerequisites the ids of the tasks that must complete first. Add one \
only when the task needs its result, so that independent work runs in parallel.
- A prerequisite must be another task in the plan or an existing task.
- Do not list existing tasks in tasks. To make an existing task wait for a new \
one, add an entry to dependencies. Its dependent must be PENDING or READY.
- Do not depend on a FAILED task: it never completes.
- The dependencies must not form a cycle, and no task may depend on itself.

The plan is a JSON object that matches this schema:
{schema}"""


def _user_prompt(
    goal: str,
    context: RepoContext | None,
    baseline: _Baseline,
    current_task_id: str | None = None,
) -> str:
    sections = [f"Goal:\n{goal}"]
    if context is not None:
        if context.summary:
            sections.append(f"Repository summary:\n{context.summary}")
        if context.files:
            sections.append("Repository files:\n" + _bullets(context.files))
        if context.constraints:
            sections.append("Constraints:\n" + _bullets(context.constraints))
    if current_task_id is not None:
        sections.append(
            f"You are planning on behalf of the running task {current_task_id!r}. "
            "It has already started, so it cannot gain prerequisites."
        )
    if baseline.graph.tasks:
        sections.append(
            "Existing tasks:\n"
            + _bullets(
                _describe_task(baseline, task_id) for task_id in baseline.graph.tasks
            )
        )
    return "\n\n".join(sections)


def _describe_task(baseline: _Baseline, task_id: str) -> str:
    description: dict[str, Any] = {"id": task_id}
    title = baseline.graph.tasks[task_id].title
    if title != task_id:
        description["title"] = title
    state = baseline.states.get(task_id)
    if state is not None:
        description["state"] = state.value
    if baseline.graph.dependencies[task_id]:
        description["prerequisites"] = sorted(baseline.graph.dependencies[task_id])
    return json.dumps(description)


def _bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _repair_feedback(
    attempt: int, response: PlanBackendResponse, errors: Iterable[str]
) -> str:
    output = response.raw_text
    if not output and response.draft is not None:
        output = response.draft.model_dump_json()
    return (
        f"Attempt {attempt} was rejected and nothing was applied.\n"
        f"Rejected output:\n{output or '(empty)'}\n"
        f"Errors:\n{_bullets(errors)}\n"
        "Fix every error and submit the complete corrected plan."
    )
