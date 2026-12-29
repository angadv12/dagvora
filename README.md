# Dagvora

An agentic software-engineering runtime built around a **runtime-mutable directed acyclic graph (DAG)**. Dagvora decomposes goals into task graphs, executes independent coding agents concurrently in isolated git worktrees, and lets running workers safely propose newly discovered prerequisite tasks or dependencies without introducing cycles or corrupting shared state.

## Architecture

Dagvora enforces a strict **single-writer orchestrator** invariant across ten implemented stages:

1. **Graph Core (`dagvora.models`, `dagvora.graph`)** — Frozen Pydantic `TaskSpec` models, bidirectional adjacency maps, O(V + E) DFS cycle rejection with atomic rollback, and Kahn topological sorting.
2. **Execution Core (`dagvora.state`, `dagvora.scheduler`)** — Explicit `TaskState` machine (`PENDING -> READY -> RUNNING -> COMPLETED | FAILED`, plus `READY -> PENDING`), `asyncio.wait(..., return_when=FIRST_COMPLETED)` scheduling, and branch-isolated error handling.
3. **Live Graph Mutation (`Scheduler.add_task`, `Scheduler.add_dependency`)** — Synchronous event-loop mutations with atomic multi-prerequisite validation, started-task protection (`TaskStartedError`), and wakeup-future dispatch for newly unlocked work.
4. **Structured Mutation Proposal Queue (`dagvora.proposals`)** — Workers never mutate graph or state directly; each worker receives a `ContextVar`-scoped, thread-checked `ProposalHandle` that closes on settlement and drains into `Scheduler` before every readiness check.
5. **LLM Planner & Bounded Repair Loop (`dagvora.planner`)** — `DAGPlanner` translates natural-language goals into typed Pydantic `PlanDraft`s, dry-run validates against a live graph snapshot (catching schema errors, unknown fields, cycles, duplicate IDs, missing prerequisites, and started-task conflicts), repairs rejected drafts up to `max_repairs` times, and commits atomically via `MutationProposal`s. Includes `AnthropicPlannerBackend` (`claude-sonnet-5-6`, stdlib HTTP) and mid-run `expand_task`.
6. **Isolated Git Worktrees & Coding-Agent Workers (`dagvora.worktree`, `dagvora.worker`)** — `WorktreeManager` creates lock-serialized per-task git worktrees, merges multi-parent DAG prerequisite branches cleanly (raising `MergeConflictError` with conflicted paths on conflict), runs verification commands, and merges verified task branches back to a target branch. `CodingAgentExecutor` drives a tool-calling agent loop (`AnthropicAgentBackend` / `ScriptedAgentBackend`) over path-jailed `WorkspaceTools` (`read_file`, `write_file`, `edit_file`, `search_files`, `run_command`, `propose_task`, `propose_dependency`).
7. **Hardening & Event-Sourced Persistence (`dagvora.persistence`, `SchedulerConfig`)** — Bounded concurrency (`max_concurrency`), per-attempt `asyncio.timeout`, retries with exponential backoff, cost-budget enforcement, append-only SQLite WAL event log (`SQLiteEventStore`), crash-recovery checkpoint/resume (`Scheduler.resume()`), and graph-version rollback (`Scheduler.rollback_graph()`).
8. **Observability, CLI & Empirical Benchmarks (`dagvora.observability`, `dagvora.cli`, `benchmarks/`)** — Event-driven `RunTelemetry`, ASCII DAG tree renderer (`render_run_tree`), OpenTelemetry span adapter (`OTelObserver` with zero-dependency `InMemoryTracer` fallback), `dagvora` CLI (`demo`, `inspect`, `bench`), and a reproducible 4-suite benchmark harness.
9. **Claude Code Backend, Live View & End-User CLI (`dagvora.claude_cli`, `dagvora.tui`, `dagvora run` / `dagvora resume`)** — Plans with and runs workers on the `claude` command (no API key needed), redraws the changing DAG in the terminal, and carries a goal from plan to merged branches.
10. **Codex Backend & MCP Server (`dagvora.codex_cli`, `dagvora.mcp_server`, `dagvora-mcp`)** — Plans with and runs workers on the `codex` command, and offers planning, running, resuming, inspecting, and rolling back as tools to any MCP client over Streamable HTTP or stdio.

## Quick start

```bash
uv sync
uv run pytest -q
uv run dagvora demo          # prints the finished run
uv run dagvora demo --live   # watch the DAG change in the terminal
```

## Using Dagvora on a real repository

You need a git repository with at least one commit, and [Claude Code](https://claude.com/claude-code) signed in (or the Codex CLI, see [below](#using-codex-instead-of-claude)). Run these from the Dagvora checkout and point `--repo` at the project.

See the plan first. This runs no workers:

```bash
uv run dagvora run "Add a --json flag to the export command, with tests" \
  --repo ~/code/myproject --plan-only
```

It prints the tasks, their dependencies, and a `dagvora resume` command that carries out that same plan. To plan and run in one step, and merge the result if every task succeeds:

```bash
uv run dagvora run "Add a --json flag to the export command, with tests" \
  --repo ~/code/myproject \
  --verify "uv run pytest -q" \
  --merge main
```

Each task gets its own worktree and branch, starting from `HEAD`, so commit first anything the workers should see. `--verify` must succeed before a task's work is committed. It runs without a shell (for `&&` or pipes use `--verify "sh -c '...'"`) and is stopped after 120 seconds. It checks each task's branch, not the merged result, so run your tests once more after merging. Without `--merge`, the work stays on `dagvora/<run id>/*` branches and the command to merge it is printed.

If tasks fail, the budget runs out, or you press Ctrl-C, Dagvora prints the exact command that continues the run (from the checkout, put `uv run` in front of it):

```bash
uv run dagvora resume ~/code/myproject/.dagvora/runs.db 3f2a9c0d1e4b \
  --repo ~/code/myproject --verify "uv run pytest -q" --merge main
```

Completed tasks are not run again; interrupted and failed ones are. Do not resume a run that is still going in another terminal.

Useful flags for both commands (`--help` lists all of them):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--backend` | `claude-cli` | `codex-cli` uses the `codex` command; `anthropic` uses the Anthropic API with `ANTHROPIC_API_KEY` |
| `--model` | `sonnet` | `gpt-6.2-sol` with `codex-cli`, `claude-sonnet-5-6` with `anthropic`; `run` also has `--planner-model` |
| `--effort` | unset | reasoning effort, for `claude-cli` and `codex-cli` |
| `--permission-mode` | `acceptEdits` | what `claude` may do without asking; it cannot ask, so anything else is denied (`claude-cli` only) |
| `--sandbox` | `workspace-write` | what the commands of `codex` workers may touch (`codex-cli` only) |
| `--concurrency`, `--retries` | 4, 1 | tasks at once, and extra attempts per task |
| `--timeout` | 600 | seconds for one attempt at a task |
| `--max-budget-usd` | none | start no more tasks once the workers have cost more than this |
| `--no-tui` | off | plain lines instead of the live view |

If `ANTHROPIC_API_KEY` is set, `claude` may bill it instead of your Claude subscription; `dagvora` warns when it is.

### Using Codex instead of Claude

With the [Codex CLI](https://github.com/openai/codex) signed in, add `--backend codex-cli` to `run` or `resume`:

```bash
uv run dagvora run "Add a --json flag to the export command, with tests" \
  --repo ~/code/myproject --backend codex-cli --effort high \
  --verify "uv run pytest -q" --merge main
```

Codex runs without your own Codex configuration, so the model set there is not used. The default is `gpt-6.2-sol`; choose another with `--model`. A model that is not in Dagvora's price list (`CODEX_PRICING`) counts as costing nothing, so `--max-budget-usd` cannot stop it.

Workers run in Codex's `workspace-write` sandbox, and commands that need more are refused. To change that, use one of:

- `--approve-for-me`: a reviewer model decides about commands that need to leave the sandbox
- `--sandbox danger-full-access`: no sandbox
- `--bypass-sandbox`: no sandbox and no approvals at all; only for a machine that is itself isolated

The resume command that Dagvora prints repeats these flags. A run may also change backend when you resume it.

## Using Dagvora as an MCP Server (`dagvora-mcp`)

`dagvora-mcp` lets agents such as Claude Code or Codex plan and run goals through Dagvora. Start it and keep it running; every client on this computer shares it:

```bash
uv run dagvora-mcp   # serves http://127.0.0.1:8766/mcp until you press Ctrl-C
```

Then print the setup for each client:

```bash
uv run dagvora-mcp --print-config
```

- **Claude Code:** run the printed `claude mcp add-json` command once.
- **Codex:** add the printed `[mcp_servers.dagvora]` block to `~/.codex/config.toml`.
- **Blob:** have Blob run `dagvora-mcp` as a service on this computer, and make a plugin on the Customize page with the two printed files. Use it in sessions on this computer.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--host` | `127.0.0.1` | address to listen on |
| `--port` | `8766` | port to listen on; `0` picks a free one |
| `--path` | `/mcp` | path of the MCP endpoint |
| `--allow-origin` | none | another `Origin` to accept besides localhost; repeatable |
| `--allow-host` | none | another `Host` to accept besides loopback, for a tunnel or reverse proxy; the port is ignored; repeatable |
| `--auth-token-file` | none | require the bearer token in this file |
| `--auth-token-env` | none | require the bearer token in this environment variable |
| `--stdio` | off | serve one client over stdin and stdout instead |

`GET /health` answers `200` with a small JSON status, for service checks. It never needs a token.

**Keep it on `127.0.0.1`.** Whoever can use the server can run coding agents on this computer, and without a token that is everyone who can reach it. On that address it also refuses requests that a web page sends from another origin or under another host name. To use it from elsewhere, put an HTTPS tunnel in front of it and require a token, as below.

**Hanging up cancels.** A client that closes the connection during a call cancels it, and so does stopping the server. Continue the run with `dagvora_resume`.

It is a dual-era MCP server. Clients that speak the stateless `2026-07-28` protocol need no handshake: each request names its version, and `server/discover` lists what the server supports. Clients that open with `initialize` get `2025-11-25`, `2025-06-18`, `2025-03-26`, or `2024-11-05`. Both kinds refer to a run by the `db_path` and `run_id` that the tools return, so a run outlives the connection and the server process.

### Over the internet, with a token

A tunnel such as Tailscale Funnel, Cloudflare Tunnel, or ngrok gives the server a public HTTPS address while it stays on `127.0.0.1`. With Tailscale Funnel, where `box.example.ts.net` stands for the name of your computer:

```bash
# once: a random token that only you can read
mkdir -p ~/.config/dagvora
(umask 077 && uv run dagvora-mcp --generate-token > ~/.config/dagvora/mcp.token)

# keep this running
uv run dagvora-mcp --allow-host box.example.ts.net --auth-token-file ~/.config/dagvora/mcp.token

# make it public at https://box.example.ts.net/mcp
tailscale funnel --bg 8766
```

Every request to the MCP endpoint must then carry `Authorization: Bearer <your-token>`, and gets a `401` otherwise. A request under a host name that is neither loopback nor given with `--allow-host` gets a `403`.

Print the setup for the clients with the same flags and the public address:

```bash
uv run dagvora-mcp --print-config --public-url https://box.example.ts.net/mcp \
  --auth-token-file ~/.config/dagvora/mcp.token
```

The output never contains the token. Claude Code and Codex read it from the environment variable `DAGVORA_MCP_TOKEN`; in Blob, add the public URL as an MCP server on the Customize page, with the header.

- There is no flag that takes the token itself, because every user of the computer could read it in `ps`. `--auth-token-env NAME` reads it from a variable instead, which the server then removes from its environment so that workers do not inherit it.
- With `--allow-host`, or a `--host` other than loopback, the server warns at the start if it has no token.
- Always use HTTPS: the token is sent with every request. The server itself speaks only plain HTTP.
- To replace the token, write a new one to the file and restart the server.

### Over stdio

With `--stdio`, each client starts a server of its own, and there is nothing to keep running. Print that setup with `uv run dagvora-mcp --stdio --print-config`.

**If you registered `dagvora-mcp` before it served HTTP,** add `--stdio` to the `args` of that registration, or replace it with the HTTP one. Without the flag the client starts an HTTP server and waits for an answer that never comes.

### Tools

| Tool | What it does |
| --- | --- |
| `dagvora_plan` | plans a goal and stores it as a run, without changing any code |
| `dagvora_run` | plans a goal and carries it out in one call |
| `dagvora_resume` | carries out a stored plan, or continues a run that stopped or failed |
| `dagvora_inspect` | lists the runs in an event log, or shows one; changes nothing |
| `dagvora_rollback` | returns a run's task graph to an earlier version; never touches code |

`dagvora_plan`, `dagvora_run`, and `dagvora_resume` take the same `backend` choices and default models as the CLI.

**Keep the printed timeout.** A run can take hours, but Codex gives up on a tool call after a minute by default. The printed configuration allows 2 hours (`tool_timeout_sec = 7200` for Codex, `"timeout": 7200000` for the others). `claude mcp add --transport http` cannot set it, which is why the printed command is `add-json`. A call that still times out loses no completed work: find the run with `dagvora_inspect` and continue it with `dagvora_resume`.

## Event logs and benchmarks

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
