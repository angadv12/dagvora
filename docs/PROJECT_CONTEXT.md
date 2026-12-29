# Dagvora project context

## Purpose

Dagvora is an agent runtime built around a task DAG that can change while work is running.

Workers may discover missing prerequisites and propose new tasks or dependencies. Only the orchestrator may validate and apply those changes.

The central V1 goal is safe runtime DAG mutation without cycles, changes to already-started work, or concurrent workers corrupting shared state.

## Core design

Dagvora separates three concepts:

```text
TaskSpec = what a task is
TaskGraph = how tasks depend on each other
ExecutionState = what is happening to each task
```

Workers execute tasks and submit results or mutation proposals. They never directly change the graph or execution state.

The orchestrator is the single writer for mutable runtime state.

## V1 behavior

Task states:

```text
PENDING
READY
RUNNING
COMPLETED
FAILED
```

A task is ready when it is `PENDING` and every dependency is `COMPLETED`.

Ready tasks run concurrently through an async scheduler.

For an edge `A -> B`, `A` is the prerequisite and `B` depends on `A`:

```python
graph.add_dependency("A", "B")
```

Before adding `A -> B`, search for an existing path from `B` to `A`. If one exists, reject the edge because it would create a cycle.

Runtime dependencies may only be added to `PENDING` or `READY` tasks. Workers submit mutation proposals through a queue, and the orchestrator validates and applies them.

If one task fails:

- Mark it `FAILED`
- Continue independent branches
- Leave its dependents `PENDING`
- Report remaining pending tasks as blocked in the final run summary

With default settings (`SchedulerConfig()`), a failed task is not retried or cancelled; opt-in `SchedulerConfig` and `EventStore` (Stage 7) add bounded retries, per-attempt timeouts, cost budgets, SQLite WAL event-sourced checkpoint/resume, and graph-version rollback.

## Technical choices

- Python 3.11+
- Pydantic for externally produced structured data such as `TaskSpec`
- Plain Python for internal runtime bookkeeping
- In-memory state for V1
- Kahn's algorithm for topological sorting
- DFS or BFS reachability for mutation-time cycle checks
- `asyncio.wait(..., return_when=asyncio.FIRST_COMPLETED)` for scheduling
- Single-writer orchestrator to avoid concurrent graph mutation

## Current state

Stages 1 through 10 are complete.

Stages 1–4 (V1 core) remain intact and backward-compatible:
- Stage 1: graph core (`models.py`, `graph.py`) — COMPLETE
- Stage 2: execution core (`state.py`, `scheduler.py`) — COMPLETE
- Stage 3: live graph mutation (`Scheduler.add_task`, `Scheduler.add_dependency`) — COMPLETE
- Stage 4: structured mutation proposal queue (`proposals.py`, `ContextVar` `ProposalHandle`) — COMPLETE

Stage 5, LLM planner (`src/dagvora/planner.py`):
- Frozen Pydantic `PlannedTask`, `PlannedDependency`, and `PlanDraft` models (rejecting unknown fields so malformed LLM output enters the repair loop rather than silently dropping edges)
- `DAGPlanner.plan_into` validates every draft against a snapshot copy of the live graph and state, feeding exact error messages (including cycle paths) back into a bounded repair loop (`max_repairs`), and applies accepted plans atomically in topological order with zero partial writes on failure
- `DAGPlanner.expand_task` allows running workers to plan newly discovered prerequisites strictly through `ProposalHandle`
- Pluggable `PlannerBackend` protocol with `CallablePlannerBackend` and zero-extra-dependency `AnthropicPlannerBackend` (defaulting to `claude-sonnet-5-6` with `tool_choice: auto`)

Stage 6, isolated git worktrees & coding-agent workers (`src/dagvora/worktree.py`, `src/dagvora/worker.py`):
- Async `WorktreeManager` with lock-serialized repo ref mutations, multi-parent DAG prerequisite branch merging, conflict detection (`MergeConflictError`), verification command execution, temporary-worktree target-branch merging, and safe retry/resume worktree replacement (`replace_existing`, `discover_branches`)
- Path-jailed `WorkspaceTools` rejecting `../` and symlink escapes, bridging `propose_task` / `propose_dependency` into `current_proposals()`, and stripping Anthropic API keys from subprocess `run_command` environments
- `CodingAgentExecutor` with pluggable `AgentModelBackend` (`AnthropicAgentBackend`, `ScriptedAgentBackend`), turn/cost limits, verification gating, and automatic prerequisite branch lookup across `Scheduler.resume()`

Stage 7, hardening & event-sourced persistence (`src/dagvora/persistence.py`, `src/dagvora/scheduler.py`, `src/dagvora/state.py`):
- `SchedulerConfig`: `max_concurrency`, per-attempt `asyncio.timeout` (`task_timeout_s`), bounded retries (`max_retries`, `retry_backoff_s`), and cost-budget enforcement (`max_cost_usd` + `cost_provider`)
- Event-sourced `RunEvent` discriminated union persisted via `EventStore` (`InMemoryEventStore`, WAL-mode `SQLiteEventStore`), deterministic `replay_events` / `graph_at`, crash-recovery `Scheduler.resume()` (resetting interrupted `RUNNING` tasks without re-executing `COMPLETED` tasks), and atomic `Scheduler.rollback_graph(target_version)`
- Decoupled `observer` callback hook on `Scheduler`

Stage 8, observability, CLI & empirical benchmarks (`src/dagvora/observability.py`, `src/dagvora/cli.py`, `benchmarks/run_benchmarks.py`):
- `RunTelemetry`, ASCII DAG tree renderer (`render_run_tree`), `OTelObserver` (compatible with `opentelemetry-sdk` plus zero-dependency `InMemoryTracer`), and `combine_observers`
- `dagvora` CLI (`demo`, `inspect`, `bench`)
- Reproducible 4-suite benchmark harness (`benchmarks/run_benchmarks.py`) generating `benchmarks/BENCHMARKS.md` and `benchmarks/results.json`

Stage 9, Claude Code backend, live view & end-user CLI (`src/dagvora/claude_cli.py`, `src/dagvora/tui.py`, `src/dagvora/cli.py`):
- `ClaudeCLIPlannerBackend` and `ClaudeCLIExecutor` run the `claude` command, so a Claude subscription is enough. Workers propose graph changes by writing `.dagvora-proposals.json`, which the executor turns into `ProposalHandle` calls. `scan_repo_context` summarizes the tracked files for the planner
- `LiveTerminalUI` is an observer that draws the DAG from events alone, so a resumed run looks like a fresh one once `load_events` has the stored log. Without a terminal it prints one line per event. While it is active nothing else may write to stdout, so the CLI also routes `dagvora` log warnings through it. A narrow header drops the version, run id, and running count before the usage
- `dagvora run` pins `HEAD` once and uses one run id for the event log, worktrees, and branches. It checks everything it can (repository, target branch, flags) before the planner costs anything
- `dagvora resume` continues a run that was interrupted, ran out of budget, was only planned, or ended with failed tasks. A run whose tasks all completed is left alone, except that `--merge` still merges it, which is also how to continue after a merge conflict
- `--merge` runs only after a run with no failed or blocked tasks, one task branch at a time in topological order. Each merge advances the target, so a conflict leaves the earlier ones in place. The merged result is not verified again
- `Scheduler.retry_failed()` returns failed tasks to `PENDING` with a fresh set of attempts, and is the only way out of `FAILED`. The log has no event for it: a dispatch of a failed task records it, so a crash before that dispatch leaves the task failed
- `--max-budget-usd` counts the workers of one invocation. Planning is shown in the usage but not counted, and a resumed run starts from zero

Stage 10, Codex CLI backend & MCP server (`src/dagvora/codex_cli.py`, `src/dagvora/mcp_server.py`, `src/dagvora/cli.py`):
- `CodexCLIPlannerBackend` and `CodexCLIExecutor` run `codex exec`, with the same proposal file and git handling as the Claude executor. Cost is estimated from token counts with `CODEX_PRICING`; an unlisted model costs 0, so a budget cannot stop it
- Codex runs with `--ignore-user-config`, which keeps the user's MCP servers and apps away from workers but also drops their chosen model. Codex would then use its own, costlier default, so `dagvora` and `dagvora-mcp` always pass a model, `gpt-6.2-sol` unless told otherwise. The classes in `codex_cli.py` themselves still default to none
- `--backend codex-cli` works with `dagvora run` and `dagvora resume`. `--sandbox`, `--approve-for-me`, and `--bypass-sandbox` belong to it, and `--permission-mode` to `claude-cli`; a flag of another backend is an error, not ignored. `--sandbox` has no argparse default, so that giving it explicitly can be noticed. The planner is always read-only
- `dagvora-mcp` serves five tools: `dagvora_plan`, `dagvora_run`, `dagvora_resume`, `dagvora_inspect`, and `dagvora_rollback`, over Streamable HTTP by default and over stdio with `--stdio`. `--print-config` prints the setup for Claude Code, Codex, and Blob, with a 2-hour tool timeout because Codex's default is one minute. A call that is cancelled or times out leaves a run that `dagvora_resume` continues
- `dagvora-mcp` is a dual-era MCP server. A request whose `_meta` names `2026-07-28` is served statelessly (SEP-2575), and its result carries `resultType`, `serverInfo` in `_meta`, and, for `server/discover` and `tools/list`, the required cache hints. Runs are explicit SQLite handles, `db_path` and `run_id`, never session state (SEP-2567). A request without `_meta` keeps the legacy result shapes
- `initialize` negotiates only `2025-11-25`, `2025-06-18` (which Codex asks for), `2025-03-26`, and `2024-11-05`, and answers any other version with `2025-03-26`: a legacy client cannot move up to `2026-07-28`, and an older one may refuse `2025-11-25`
- Two leniencies towards `2026-07-28` clients: `ping` is still answered although that revision removed it, and a request without the required `clientCapabilities` is served, because no tool needs any
- The HTTP server (`src/dagvora/mcp_http.py`) is written on `asyncio.start_server`, so pydantic stays the only dependency. `DagvoraMCPServer` knows nothing about HTTP; `src/dagvora/mcp_protocol.py` holds what both need
- One connection serves one request and is then closed. So whatever the client does to the connection during a call is about that call: hanging up cancels it, in both eras, because no client could come back for the answer. A cancelled run can be resumed
- `dagvora_plan`, `dagvora_run`, and `dagvora_resume` are answered as an SSE stream when `Accept` names `text/event-stream`, with a comment every 15 seconds to keep the connection open. Everything else is answered as JSON
- `Origin` must be localhost or given with `--allow-origin`, and `Host` must be loopback or given with `--allow-host`, whatever its port. Only a server bound to another address and without `--allow-host` accepts any `Host`. There are no CORS headers, so a web page still cannot call the server directly
- With `--auth-token-file` or `--auth-token-env`, every request to the endpoint needs `Authorization: Bearer <token>`. The checks run in this order: `Host` and `Origin` (403), `/health` (open), unknown path (404), token (401 with `-32001`, before the body is read), then method and media types. An empty or unusable token stops the start instead of leaving the server open. Without either flag there is no authentication, and `DAGVORA_MCP_TOKEN` is not picked up by itself
- Behind Tailscale Funnel or another tunnel the server stays on loopback with `--allow-host <public name>` and a token; it warns at the start when it is exposed without one. `--print-config` never reads the token: clients take it from `DAGVORA_MCP_TOKEN` (or the `--auth-token-env` name), and `--public-url` adds the `--allow-host` and token flags that such a server needs. A token variable is removed from the server's environment, so workers do not inherit it
- `MCP-Protocol-Version`, `Mcp-Method`, and `Mcp-Name` must match the message (`-32020` if not). Missing ones are tolerated, although `2026-07-28` requires them, and the version header alone makes a request modern
- An unknown method is a 404, except for a request whose header names a legacy version. There 404 means that the session has expired, and Codex asks for `resources/list` whether or not a server offers resources
- `initialize` returns an `Mcp-Session-Id`, which nothing requires or checks. It exists because legacy clients cancel with a separate `notifications/cancelled`, whose request id may be in use by other clients too. Without the session id such a notification is ignored
- While serving over stdio, only protocol messages may reach stdout. `dagvora/__init__.py` must not import `mcp_server`, or `python -m dagvora.mcp_server` prints a `RuntimeWarning`
- The MCP tools expose `sandbox` but not `--approve-for-me` or `--bypass-sandbox`

## Roadmap

- Stage 1: graph core, COMPLETE
- Stage 2: execution core, COMPLETE
- Stage 3: live graph mutation, COMPLETE
- Stage 4: structured mutation proposal queue, COMPLETE
- Stage 5: LLM planner & repair loop, COMPLETE
- Stage 6: isolated git-worktree coding-agent workers, COMPLETE
- Stage 7: retries, timeouts, budgets, SQLite WAL persistence, checkpoint/resume & graph rollback, COMPLETE
- Stage 8: observability, OpenTelemetry tracing, CLI & empirical benchmarks, COMPLETE
- Stage 9: Claude Code backend, live terminal view, `dagvora run` & `dagvora resume`, COMPLETE
- Stage 10: Codex CLI backend & `dagvora-mcp` server (Streamable HTTP with bearer tokens, and stdio), COMPLETE

Future work: distributed multi-host worker pools (Redis/Postgres backends), OS/container command sandboxing, and live SWE-bench evaluation runs.