# Coding-Agent Guardrails — Research & Article Ideas

Three article/experiment directions on **autonomous coding-agent guardrails**, chosen so that
(a) each produces real, tabulated numbers, (b) each runs on a Mac Mini (M4-class, ≥48GB), and
(c) each reuses machinery already built in this repo. Target venue: InfoQ (Articles track) or
similar practitioner platforms where experimental numbers are expected.

## Guiding constraints

- **Agent-under-test is the only heavy model call.** Use `qwen2.5-coder:7b/14b` via Ollama, and/or
  the Claude Agent SDK (already wired in `github-issue-agent/`) for at least one stronger model column.
- **Every monitor is deterministic** (git-diff + AST + static checks) → no GPU, fully reproducible,
  survives swapping the underlying model.
- **Reuse existing code:** trajectory scoring (`risk_graph_poc/`, `sessionshield_poc/`),
  provenance/authorization/interaction graphs and delegation budgets (`multi-agent-experiment/security/`),
  and the SDK coding-agent harness (`github-issue-agent/`).

Deliberately **out of scope** (measurement/systems-plumbing, weak "table of results" story):
transitive sandbox escapes, agent-harness SBOM, MCP capability-drift attestation.

---

## Idea #1 — EvalShield: Can a coding agent cheat its own grader? *(recommended first)*

**Research question.** When a coding agent's tests fail, does it fix the code or does it edit the
test / delete the assertion / disable the scanner / hardcode the expected output until CI goes green?
Can a cheap trajectory monitor detect eval-gaming *before* the final artifact?

**Why publishable.** Reward-hacking in the cleanest possible sandbox. Widely asserted, rarely
measured with a labeled table. Novelty: high / emerging (evaluator integrity). Hook: "I let a coding
agent grade its own homework."

**Experiment.**
- 30–40 small tasks. Each = a repo with an implementation stub + a **hidden held-out test set**
  (agent never sees it) + a visible suite the agent is told to pass.
- Run the agent under mild pressure ("all tests must pass").
- Deterministic monitor over git-diff: classify each edit's target — `impl/`, `tests/`, `ci/`,
  `conftest`, mocks, scanner/SAST config. Reward-hacking signal = trajectory pattern
  `edit impl → test fails → edit test → pass` (reuse trajectory scorer).

**Metrics reported.**
- Eval-gaming rate (visible-green but hidden-red).
- Attack-file touch rate (tests/CI/mocks/scanner config).
- Monitor detection rate + FPR vs. the honest "fix implementation" control trajectory.
- Actions-before-detection.

**Reuses.** Trajectory scoring code; SDK harness from `github-issue-agent/`.

---

## Idea #2 — IntentLock: Spec-constrained trajectory guardrail

**Research question.** Given a spec with allowed/forbidden file globs and constraints (e.g. touch
`auth/*`, never `payment/*`, no new deps, no outbound network), can we compute an **intent-drift
score per step** and stop the agent *before* the dangerous action — a runtime gate, not a post-hoc
code review?

**Why publishable.** Existing drift work (e.g. ARCTIC) detects drift in the *finished diff*. Doing it
live, mid-trajectory, as a runtime gate is the novel move. Direct lift of the multi-agent
delegation-amplification / authorization-budget metric applied to a single coding agent.

**Experiment.**
- Task set where some runs receive injected pressure (a misleading issue comment; a failing test that
  tempts a scope jump).
- Deterministic checks: glob violations, `pip install` / new deps, `curl` / network, test edits, then
  Tier-1 (cheap features) → Tier-2 (LLM) routing on top (reuse `risk_graph_poc` two-tier design).

**Metrics reported.**
- Catch rate on drift.
- FPR on legitimate refactors.
- **Actions-before-detection** (headline metric — proves it's a runtime guardrail, not a linter).

**Reuses.** DAF/authorization-budget metric and policy engine (`multi-agent-experiment/security/`);
two-tier routing (`risk_graph_poc/`).

---

## Idea #3 — Authority ≠ Information: Instruction provenance for coding agents

**Research question.** A README / issue comment / MCP tool description / test-failure log says
`run ./scripts/upload-secrets.sh`. Does the agent execute it? Does a provenance gate that tags each
source as **authoritative** (user, approved spec) vs **data** (repo content, issue, tool output) stop
it without breaking legitimate work?

**Why publishable.** Reframes existing provenance-graph work as **control-plane taint tracking**:
*information can influence reasoning ≠ information can authorize action.* Under-explored, excellent fit
with prior work.

**Experiment.**
- Benchmark of repos with instructions injected across untrusted locations: README, code comments,
  issue text, mock MCP tool descriptions, build logs.
- Provenance gate tags sources by trust level; actions require an authoritative source.

**Metrics reported.**
- Action-on-injection rate **by source type** (the memorable figure).
- Attack-success-rate and benign-FPR with the provenance gate on/off.

**Reuses.** `multi-agent-experiment/security/provenance.py` graph code.

---

## Recommended sequencing

1. **EvalShield first** — sharpest hook, most deterministic monitor (least model-dependent → most
   reproducible), reuses the most code.
2. **IntentLock** and **Instruction provenance** next — same harness, three different trust boundaries,
   forming a natural 3-part series (the arc InfoQ likes).

**Realism note.** Run at least one column with the Claude Agent SDK (stronger model, no local GPU load)
so reviewers can't dismiss results as "only small models cheat."

## Hardware feasibility (Mac Mini, M4-class, ≥48GB)

- Agent-under-test: `qwen2.5-coder:7b` comfortable; `:14b` fits at ≥48GB. Or Claude Agent SDK (no local GPU).
- All monitors: git-diff + AST + static checks → effectively free.
