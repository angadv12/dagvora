# Dagvora benchmarks

Every number here was measured by this command, which also rewrites this file and `results.json`:

```bash
uv run python benchmarks/run_benchmarks.py
```

No network or model is involved. The scheduler, planner, worktree manager, git, and SQLite are real; the work inside each task is simulated. Timings change from run to run and machine to machine. The counts do not.

- Measured: 2026-12-27T16:47:55+00:00, in 13.7 s
- Python: CPython 3.13.18, SQLite 3.53.1, git version 2.56.0
- System: Linux 7.2.15-1-omarchy, x86_64, 12 logical CPUs
- Commit checked out: af73310
- Broken invariants: none

## 1. Scheduling strategies

24 task graphs, each run once under three strategies. A planned task is a sleep of 10 to 16 ms.

| Strategy | Resolved | Total time | Mean / max peak concurrency | Retries | Wasted work | Mutations applied |
| --- | --- | --- | --- | --- | --- | --- |
| Sequential Single Agent | 24/24 (100.0%) | 3.37 s | 1 / 1 | 8 | 64 ms | 0 |
| Static Parallel DAG | 17/24 (70.8%) | 1.41 s | 5.1 / 16 | 8 | 130 ms | 0 |
| Dynamic Mutable DAG (Dagvora) | 24/24 (100.0%) | 1.50 s | 5.4 / 16 | 8 | 66 ms | 20 |

Dynamic vs. sequential: **2.25x** on total time, 2.32x for the median scenario.

| Scenario kind | Scenarios | Sequential resolved | Static resolved | Dynamic resolved | Median speedup, dynamic vs. sequential |
| --- | --- | --- | --- | --- | --- |
| Wide fan-out | 5 | 5 | 5 | 5 | 4.66x |
| Diamond build | 4 | 4 | 4 | 4 | 1.5x |
| Deep pipeline | 4 | 4 | 4 | 4 | 1.46x |
| Discovered prerequisite | 7 | 7 | 0 | 7 | 2.34x |
| Transient failure | 4 | 4 | 4 | 4 | 2.15x |

How to read this:

- All three use Dagvora's scheduler. Sequential is limited to one task at a time, and static workers cannot propose changes.
- In the discovery scenarios the plan is missing a task that another one needs. The sequential agent does the missing work itself. The dynamic worker that notices it proposes a new task. A static worker is assumed to stay within its own task, so the task that needs the work fails. Static losing these follows from that assumption; what is measured is that the dynamic graph completes them, and how fast.
- Static total time leaves out the work it never reached, so it is not comparable where scenarios went unresolved.
- Sleeps do not compete for CPU, so these speedups are what the graph shapes allow, not a prediction for real agents.

## 2. Planner validation and repair

20 plans go through `DAGPlanner` with `max_repairs=3`, into a live graph that has a completed, a running, and a pending task.

| Metric | Measured |
| --- | --- |
| First reply valid | 3/20 (15.0%) |
| Invalid plans recovered by the repair loop | 15/17 (88.2%) |
| Mean attempts, all scenarios | 2.1 |
| Mean attempts, recovered plans | 2.07 |
| Plans that exhausted their repairs | 2 |
| Live graph checks that found a change they should not | 0 of 62 |

| Injected failure | Scenarios | Recovered | Mean attempts |
| --- | --- | --- | --- |
| Cycle | 4 | 4 | 2 |
| Missing prerequisite | 2 | 2 | 2 |
| Duplicate id | 2 | 2 | 2 |
| Unknown field | 2 | 2 | 2 |
| Malformed JSON | 2 | 2 | 2 |
| Started-task edge | 2 | 2 | 2 |
| Compound | 1 | 1 | 3 |
| Ignores feedback | 2 | 0 | 4 |

How to read this:

- The first-reply rate is the mix of failures injected here. It says nothing about how often a real model gets a plan right.
- The scripted model fixes only what the planner's error text names, so recovery shows that the feedback is specific enough to act on. A real model may do better or worse.
- Two scenarios ignore all feedback on purpose, to exhaust the repairs. They count against the recovery rate.
- The live graph and state are compared with a copy before every model reply and after planning ends.

## 3. Git worktrees

6 Python features, each built in a new repository, once with one agent at a time and once with up to 6.

| Feature | Tasks | Sequential | Concurrent | Peak | Speedup |
| --- | --- | --- | --- | --- | --- |
| auth | 5 | 742 ms | 475 ms | 3 | 1.56x |
| billing | 4 | 592 ms | 456 ms | 2 | 1.3x |
| search | 4 | 602 ms | 461 ms | 2 | 1.3x |
| reports | 4 | 592 ms | 309 ms | 3 | 1.91x |
| notifications | 5 | 752 ms | 466 ms | 3 | 1.61x |
| imports | 4 | 592 ms | 326 ms | 3 | 1.82x |

- Speedup: **1.55x** on total time, 1.58x for the median feature
- Tasks whose verification passed: 52/52 (100.0%)
- Features that merged into `main` and passed every check there: 12/12 (100.0%)
- Isolation probes that read another task's file: 0 of 52
- Files missing from a commit or that belonged to another task: 0

How to read this:

- Each task includes 30 ms of simulated model time. The median sequential task took 149 ms, so the rest is git, file, and Python work. Real model time is far longer, which hides more of that overhead.
- Each module imports the modules it depends on, so its check passes only if their branches were merged into its worktree.
- The probe has every task write its id to the same path and read it back a turn later.

## 4. Crash recovery

Each trial copies the SQLite database and its write-ahead log partway through a run, at crash points spread over the run, then resumes from the copy and finishes.

| Planned tasks | Trials | Median recovery | p95 recovery | Most events replayed | Completed tasks run again | Interrupted tasks run again | Runs finished |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | 0.74 ms | 1.05 ms | 102 | 0 of 250 | 38 | 10/10 |
| 200 | 10 | 2.16 ms | 3.16 ms | 401 | 0 of 1000 | 40 | 10/10 |

How to read this:

- Recovery time covers opening the database, loading and validating every event, and rebuilding the graph and state, up to a scheduler that is ready to run. The files are in the page cache.
- With 10 trials per size, p95 is close to the slowest trial.
- Interrupted tasks had started but not reported a result. They run again by design, so a task's own side effects should be safe to repeat.
- The copy stands in for a killed process. Loss of power is not tested.
