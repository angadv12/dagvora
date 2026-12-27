# Dagvora

An agentic software-engineering runtime built around a **runtime-mutable directed acyclic graph (DAG)**. Dagvora decomposes goals into task graphs, executes independent coding agents concurrently in isolated git worktrees, and lets running workers safely propose newly discovered prerequisite tasks or dependencies without introducing cycles or corrupting shared state.

## Architecture

Dagvora enforces a strict **single-writer orchestrator** invariant across eight implemented stages:

1. **Graph Core (`dagvora.models`, `dagvora.graph`)** — Frozen Pydantic `TaskSpec` models, bidirectional adjacency maps, O(V + E) DFS cycle rejection with atomic rollback, and Kahn topological sorting.
2. **Execution Core (`dagvora.state`, `dagvora.scheduler`)** — Explicit `TaskState` machine (`PENDING -> READY -> RUNNING -> COMPLETED | FAILED`, plus `READY -> PENDING`), `asyncio.wait(..., return_when=FIRST_COMPLETED)` scheduling, and branch-isolated error handling.
3. **Live Graph Mutation (`Scheduler.add_task`, `Scheduler.add_dependency`)** — Synchronous event-loop mutations with atomic multi-prerequisite validation, started-task protection (`TaskStartedError`), and wakeup-future dispatch for newly unlocked work.
4. **Structured Mutation Proposal Queue (`dagvora.proposals`)** — Workers never mutate graph or state directly; each worker receives a `ContextVar`-scoped, thread-checked `ProposalHandle` that closes on settlement and drains into `Scheduler` before every readiness check.
5. **LLM Planner & Bounded Repair Loop (`dagvora.planner`)** — `DAGPlanner` translates natural-language goals into typed Pydantic `PlanDraft`s, dry-run validates against a live graph snapshot (catching schema errors, unknown fields, cycles, duplicate IDs, missing prerequisites, and started-task conflicts), repairs rejected drafts up to `max_repairs` times, and commits atomically via `MutationProposal`s. Includes `AnthropicPlannerBackend` (`claude-sonnet-5-6`, stdlib HTTP) and mid-run `expand_task`.
6. **Isolated Git Worktrees & Coding-Agent Workers (`dagvora.worktree`, `dagvora.worker`)** — `WorktreeManager` creates lock-serialized per-task git worktrees, merges multi-parent DAG prerequisite branches cleanly (raising `MergeConflictError` with conflicted paths on conflict), runs verification commands, and merges verified task branches back to a target branch. `CodingAgentExecutor` drives a tool-calling agent loop (`AnthropicAgentBackend` / `ScriptedAgentBackend`) over path-jailed `WorkspaceTools` (`read_file`, `write_file`, `edit_file`, `search_files`, `run_command`, `propose_task`, `propose_dependency`).
7. **Hardening & Event-Sourced Persistence (`dagvora.persistence`, `SchedulerConfig`)** — Bounded concurrency (`max_concurrency`), per-attempt `asyncio.timeout`, retries with exponential backoff, cost-budget enforcement, append-only SQLite WAL event log (`SQLiteEventStore`), crash-recovery checkpoint/resume (`Scheduler.resume()`), and graph-version rollback (`Scheduler.rollback_graph()`).
8. **Observability, CLI & Empirical Benchmarks (`dagvora.observability`, `dagvora.cli`, `benchmarks/`)** — Event-driven `RunTelemetry`, ASCII DAG tree renderer (`render_run_tree`), OpenTelemetry span adapter (`OTelObserver` with zero-dependency `InMemoryTracer` fallback), `dagvora` CLI (`demo`, `inspect`, `bench`), and a reproducible 4-suite benchmark harness.

## Quick start

```bash
uv sync
uv run pytest -q
uv run dagvora demo
```

Inspect a persisted SQLite event log or reproduce the full benchmark suite:

```bash
uv run dagvora demo --db /tmp/dagvora.db
uv run dagvora inspect /tmp/dagvora.db
uv run python benchmarks/run_benchmarks.py
```

## Benchmarks

See [benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md) for the exact methodology, caveats, and reproducible numbers measured by `uv run python benchmarks/run_benchmarks.py` across:
- **Scheduling strategies** (24 scenarios: Sequential vs. Static Parallel DAG vs. Dynamic Mutable DAG)
- **Planner validation & repair loop** (20 injected-failure scenarios with live-graph immutability checks)
- **Real git-worktree multi-file coding** (6 multi-task Python features with DAG branch merging, verification gates, and isolation probes)
- **SQLite WAL crash recovery** (50-task and 200-task DAG replay latency and zero-duplicate-execution checks)

## Documentation

- [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) — Stage-by-stage design invariants and runtime semantics
- [benchmarks/BENCHMARKS.md](benchmarks/BENCHMARKS.md) — Reproducible benchmark results and caveats
