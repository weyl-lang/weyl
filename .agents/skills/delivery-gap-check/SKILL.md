---
name: delivery-gap-check
description: Pre-delivery self-check for eight gaps that cause rework — collapsed triage threshold, wrong baseline or missed root causes, environment substitution, scope shrinkage, all-or-nothing removal, unbounded waits, unchecked downstream artifacts, and misread repeated instructions. Use it before delivering any report, commit, fix, performance comparison, or evaluation result. Also use it when triaging review comments, audit findings, or alert lists; when claiming a speedup or that "the hotspot moved from X to Y"; when local results stand in for the target environment; when deleting or reverting code; when waiting on a long background task; when changing an output format, label, or field name; or when the user repeats the same instruction verbatim — even if the user never asks for a "self-check".
---

# Pre-delivery gap check

All eight gaps share one shape: the work looks finished under the wrong yardstick — a weak baseline, the wrong environment, a quietly narrowed scope, a wait with no bound. Each can be caught before delivery with a few concrete checks; when the user catches it instead, the cost is a full round of rework.

## How to use

1. Before delivering any report, commit, fix, or evaluation, scan the signals of all eight sections below.
2. For each section whose signals match, run its checks and act on its handling.
3. Record the results in the deliverable as described in "Deliverable requirements". Sections with no matching signal need no entry.

Every section has the same structure: **Signals** are the situations that should raise suspicion, **Checks** are the concrete items to verify, and **Handling** is what to do once they are verified.

## 1. Collapsed triage threshold

Treating "verified true" as "worth doing" and accepting every externally produced item (review comments, audit findings, defect lists, alerts) wholesale. Being true only shows the problem exists, not that fixing it pays off; every accepted item adds long-term maintenance cost to the codebase.

- **Signals**: acceptance rate near 100% over several rounds; the item's trigger path is contrived (out-of-range integers, malformed internal payloads, extreme numeric values); the fix introduces hand-written primitives (hashing, factorization, parsers), hand-written serialization of internal types, or new abstractions or fields.
- **Checks**: for each item, write three columns — the real trigger path (whether legitimate APIs and real inputs can reach it), the cost (lines, new abstractions, new dependencies), and the reason to accept or reject.
- **Handling**: reject items with no real trigger path and record the reason in the triage log. Attach the accept/reject triage table to the deliverable so the user can review the trade-offs. When choosing between adding defensive code and narrowing a feature, prefer removing the feature or narrowing the guarded domain, because defensive code stays on hot paths and in the review surface for good.

## 2. Wrong baseline or missed root causes

The baseline uses a path with the feature turned off; two runs with different configurations are compared against each other; the implementation covers only part of the root causes listed in its own analysis. A weak baseline makes any change look like an improvement, and two measurements under different configurations cannot be attributed to each other.

- **Signals**: the claimed speedup grows with input size at a known explosive rate (n!, 2^n); the baseline and experiment commands differ in any argument; the conclusion says "the hotspot moved from X to Y" while the two measurements used different configurations; not every root cause listed during analysis made it into the implementation.
- **Checks**: whether the baseline is the strongest alternative currently available; whether every row in the table carries its full command; whether the two runs are identical argument by argument; whether every root cause from the analysis is marked done, not done, and why.
- **Handling**: add a "strongest competitor" row (a specialized algorithm, the default strategy, the previous implementation). Do not attribute differences between measurements taken under different configurations; rerun with identical configurations when attribution is needed. At delivery, go through the analysis's root causes one by one.

## 3. Environment substitution

Taking one environment's results as the target environment's; the target was never actually exercised. Inferred "the environments match" is often wrong, and failures in the target environment end up back with the user.

- **Signals**: the target environment still fails after everything passed locally; a failure is explained away with "X is missing locally but present on the target"; only a software implementation or fallback path was verified; local runs used `--no-fail-fast`, a different feature set, or different tool versions.
- **Checks**: whether the target environment's prerequisites (tools, versions, drivers or adapters, feature set) match local; whether every difference between local and target is listed; whether every conclusion "not measured on the real target" says so.
- **Handling**: first run the target environment's own command on the target. If prerequisites differ, fix the environment first or put the differences in the delivery notes — do not rely on inference.

## 4. Scope shrinkage

Doing a repository-wide task only over the current change; replacing an existing global mechanism with a project-level patch. A diff covering only the current change looks clean but leaves repository-wide problems for the next person, and a project-level patch drifts away from the global mechanism.

- **Signals**: the command contains a file list; the report says "kept only the files touched by this change"; files are reverted to get rid of incidental changes; a config or link is created in the project while the global config already has a matching entry.
- **Checks**: whether repository-wide commands such as formatting, lint, and cleanup ran repository-wide; whether global config, environment variables, and tool options were checked before creating a project-level artifact.
- **Handling**: run repository-wide commands repository-wide. Keep incidental changes according to repository rules, or stop and ask the user; silently reverting to a smaller diff swaps the result the user asked for for something else.

## 5. All-or-nothing removal

Deleting a whole code path because its guard condition lacks a proof, instead of narrowing it to the provable subdomain. Deleting the whole path also throws away behavior inside the guarded domain that was correct and depended on.

- **Signals**: the reason is "no certificate or proof, so delete it"; the deleted path is covered by a benchmark, gate, or test.
- **Checks**: list three options — narrow the guarded domain to an exhaustively certifiable subset, keep it and add a cheap runtime check, or delete it; first find which benchmarks and tests fall inside the guarded domain.
- **Handling**: prefer narrowing the domain and adding exhaustive certification tests. Before deleting, run the gates that cover the domain to confirm the cost.

## 6. Unbounded waits

A long background task with stdin left open, no timeout, and no liveness check. An unbounded wait stalls the whole session, and the user sees no progress.

- **Signals**: a background command has no timeout; status updates say only "still waiting" with no log content; the wait has exceeded expectations by an order of magnitude.
- **Checks**: whether the background command closed stdin, whether it has a timeout, and whether the first log line is readable within a minute of launch.
- **Handling**: attach the last log line to every "still waiting" update. When the wait exceeds expectations, kill the task and restart it with a timeout and closed stdin.

## 7. Unchecked downstream artifacts

Changing output content without checking which archived artifacts it will make stale. Changing first and reporting afterward leaves the user paying the re-recording cost without having been told.

- **Signals**: the change touches an output format, label, field name, or hash; the repository holds archived artifacts (golden files, recorded logs, caches); some tests are ignored or run only nightly.
- **Checks**: before touching anything, search archived artifacts and tests for the value; list which artifacts will go stale and what re-recording them costs.
- **Handling**: report the cost before making the change. When the cost is high, let the user decide whether to re-record, delete, or abandon the change.

## 8. Misread repeated instructions

An instruction repeated verbatim means the previous round misunderstood it. Declaring "done" once more only sends the same misunderstanding around again.

- **Signals**: the user repeats the same sentence; the previous reply was a claim of "implemented per X" rather than a concrete change.
- **Checks**: list 2–3 concrete dimensions the sentence could refer to (format, scope, naming, tests, documentation) and see which still has unhandled items.
- **Handling**: ask directly which dimension is meant, or act on the dimension that has unhandled items.

## Deliverable requirements

For each section that matched, put the corresponding results in the deliverable:

| Section | What to include |
| --- | --- |
| 1 Collapsed triage threshold | Triage table: trigger path, cost, reason to accept or reject |
| 2 Wrong baseline or missed root causes | Full command for each row, the strongest-competitor row, root causes checked one by one |
| 3 Environment substitution | List of local-vs-target differences, conclusions not verified on the target |
| 4 Scope shrinkage | Repository-wide commands actually run, how incidental changes were handled |
| 5 All-or-nothing removal | Comparison of the three options, gates inside the guarded domain and their results |
| 6 Unbounded waits | Last log line on every waiting update, timeout and restart record |
| 7 Unchecked downstream artifacts | List of artifacts going stale and their re-recording cost |
| 8 Misread repeated instructions | The dimension identified and the concrete change made on it |

Separate "verified" from "unverified" in the conclusion. State plainly what was not verified instead of reporting it as passing — otherwise the user carries on with confidence they should not have.
