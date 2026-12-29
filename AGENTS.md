# dftbplus — Agent Rules of Conduct

DFTB+ fork: upstream Fortran reference (`src/dftbp/`) + from-scratch Rust reimplementation (`rust_dftb/`) of semi-empirical LCAO solvers (DFTB, xTB) and a multi-system QM/QM fragment solver with OpenCL GPU offload. Python utilities (`pyBall/`, `tools/`) wrap/extend both. Numerical correctness, physical consistency, debuggability, and performance are paramount.

**Languages:** Rust (reimplementation, GPU orchestration) + OpenCL (GPU kernels) + Fortran (upstream reference for parity) + Python (utilities/glue, never a hot path).

**This file states the general rules. The concrete details live in [`GUIDELINES.md`](GUIDELINES.md) — each topic below names its section (§N); read it before working in that area.** Violating these rules has repeatedly cost days of debugging.

## Core Principles — details: GUIDELINES.md §1

- **KISS · AHA · YAGNI · DRY** — simplest working solution; no hasty abstractions; surgical edits only; inventory before writing, generalize rather than duplicate.
- **SoC · SSOT** — compute in `rust_dftb/src/{core,methods,qmqm}`, executables in `src/bin/`, scripts in `scripts/`; Fortran `src/dftbp/` is the parity reference, `OVERVIEW_Roadmap.md` the status tracker.
- **TDD** — define verification before coding; run tests after every change.
- **Fail Fast, Fix the Physics** — silent fallbacks strictly prohibited; fail loud with full context (values, indices, file:line); fix the solver, not the scenario. No undiagnosed `.unwrap_or`/`.ok()`, no `let _ =`, no broad catch-and-continue.
- Compact code, unlimited line length, short math symbol names.

## ⚑ Most-violated rules — the one-line version is not the whole rule; read the section

- **Tests are diagnostics, not the goal** (§2) — never make a test green by weakening physics, tolerances, or suppressing errors; a red test locates broken physics.
- **f32 is the architecture, not an inconvenience** (§3) — every iterative scheme needs an *enforced* restoring invariant; tolerances set to the MEASURED floor, then STOP; f64 only for cheap O(N) scalar decisions, never to widen bulk matrix arithmetic.
- **Dense GPU hot path invariants** (§4, manifest §14) — non-negotiable: **NO global atomics** — gather inputs, never scatter outputs (own output → gather inputs → write once); **ZERO allocation/kernel/program builds inside solver loops** — everything persistent from construction; **NO implicit fallbacks** (`Failed` is a valid result; recovery is an explicit driver call); **keep kernel launches and host syncs to a minimum** — fuse work sharing the same inputs, and don't synchronize with the host inside iterations.

## Never Do This — details: §2/§5/§7

- NEVER use `rm`, `sed -i`, `cat >`, `echo >>`, heredocs, or shell redirects to delete/modify files — use the `edit`/`write`/`read` tools.
- **Cascade bash tool: ALWAYS use Background=false**; never use `exit` in commands.
- Never delete/rearrange existing code or make unrelated aesthetic edits without explicit permission; comment out, don't delete.
- Never apply quick-fixes that hide root causes (hard-coded outputs, clamping divergence).
- Never reinvent existing functionality — inventory first (`CODEMAP.md`, Fortran `src/dftbp/`, reference repos: SPAMMM, FireCore, tblite).
- **HARD RULE — no oversized runs.** Never run a test, benchmark, or script that can freeze the machine, exhaust memory, or take more than **1 minute**. Details: GUIDELINES.md §7.
- Never copy-paste between modules — extract a shared function in `rust_dftb/src/core/`.
- **Ask, don't Guess** — when unsure, ask the user.

## Working practices — details: §5/§7

- **Checkpointing:** after every significant step summarize what changed, what was verified, what remains. **Never mark "fixed"/"done" without explicit USER confirmation** — a code change is not proof.
- **Tests:** foreground execution, full unfiltered output (no `| tail`/`| head`/backgrounding); diagnostic prints with actual numbers; parity vs Fortran/analytical/invariants; levels L0 `cargo test` · L1 read `.out`/`.log` unfiltered · L2 human reviews `debug/*.png`.
- **Debug prints are gated, not deleted** (`log` macros/`RUST_LOG` or a `VERBOSE` const). Long runs print unbuffered progress. Every error/panic carries where + what + all relevant values.
- **Performance:** correctness → debuggability → performance, but designed for speed from the start; see `doc/prokop/AGENTS/guidelines/efficiency.md` (12 rules: three-tier data lifetime, no hot-loop allocation, verify library internals, benchmark `--release`, exploit structure, analytic derivatives, check units, warm starts).

## Fast development first, costly tests only on request (USER-stated 2026-12-29; all sub-projects)

- **The measure is the cost of a run, not the size of the system.** A run in the debugging loop takes seconds, rarely up to 1 minute. A large molecule that runs in seconds is fine. One change → one quick check.
- **Costly tests belong at the end, not in every cycle:** a whole matrix of systems and variants, size ramps, a full test suite, anything that takes minutes. Iterate on one quick case; run the full set once when the code is settled.
- **Long or heavy jobs only when the USER asks:** trainings, runs of many minutes, anything near the memory limits (see the memory rule).
- **If a result may depend on size, check it on one large case** when the work is settled, and say which sizes were and were not measured.
- **Delegated agents inherit this.** A brief names the small development case, a time budget, and asks for an early hand-back with the first decisive number; scope is not widened while an agent runs.
- **No silent long work:** after about 15 minutes without a result to show, report the interim state and what is still running.

## Reporting to the user (USER-stated 2026-12-29)

- **Assume the user has read nothing:** not the code, not the `.md` files you wrote, barely the conversation. Every report must stand on its own.
- **Answer first:** did it improve on the previous method (speed, accuracy, memory)? Yes or no, by how much, against which baseline. If not, say why not.
- **Clear hierarchy:** goal → question of each experiment → answer → evidence → what follows from it. Not a flat list of findings.
- **Give context and background in a sentence or two** before the numbers: what the method did before, what was changed, what was expected.
- **For every experiment state the question it answers** and the baseline it is compared with. A number without its baseline is not a result.
- **Be concise:** no option names, file names, experiment numbers or check lists unless the user needs them to decide; explain any label you do use.
- **Separate what you verified yourself, what an agent reported, and what was not measured.**

## Repo policy — details: §10 (`CODEMAP.md` is the router)

- `debug/` — all debug artifacts; **never commit** (gitignored). `scripts/` — kept reusable scripts only. `doc/prokop/tasts/<task>/` — specs only, no artifacts. `tests/` — reference data only; regeneration scratch goes in a gitignored `work/` subdir. **Crate sanity:** no `debug/`, `work/`, or generated artifacts inside `rust_dftb/` — reference data → top-level `tests/`, artifacts → top-level `debug/`. Update `OVERVIEW_Roadmap.md` when status changes.
