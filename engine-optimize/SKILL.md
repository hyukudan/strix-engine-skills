---
name: engine-optimize
description: Use when asked to speed up decode or prefill of this inference engine, close the gap to the roof or to another engine, review an optimization change, or plan or run a performance A/B measurement. Method - find the serving command and gates, pick the family from a measured budget (receipt or trace), name the cause with file:line plus one decisive check, fix it as a trait in the shared core, keep EXACT bitwise, gate FAST/TURBO levers, pre-flight the diff (precheck_diff.py), read the ISA, and measure on a quiet, explicitly chosen GPU with the engine's own timers.
---

# Optimize the engine without breaking it

Facts are in the sibling skill `strix-engine-kb` (device rates, tiers and gate limits, where each
family lives); this skill carries no hardware rates. The budget comes from `engine-roofline`. This
skill is the method. Any number below that is not a rule from the engine repo is illustrative.

**Start here (engine repo, paths relative to its root).**
- `AGENTS.md`, section "Production defaults for humans and coding agents": the recommended serving
  command per engine, how to inspect the resolved configuration, and the baseline switch.
- The bench kit in the same section: `scripts/bench/bench.sh list`, then `check` / `run` with
  `--engine E --only exactness` for the built-in exactness gates (verdicts `EXACT`, `MISMATCH`,
  `NO-REFERENCE`; missing reference data is not a pass).
- `AGENTS.md`, "Performance tiers, quality gate and the route to main": tiers, the FAST / TURBO gate
  (`tools/strix-gate/gate_v2.py`, see `tools/strix-gate/README.md`) and merge conditions.

**Paths.** `scripts/precheck_diff.py` sits next to this file (`${CLAUDE_SKILL_DIR}` in Claude
Code; the loaded skill directory elsewhere). Python 3.8+, standard library only.

## Principles

1. **Measured cost first, then mechanism.** Before writing code, state: the measured cost (receipt),
   the responsible source path, why it is inefficient, how the shared-core change removes it, the
   exactness or quality invariant, which engines and backends it applies to, and a bounded expected
   effect. Measurements test that hypothesis; they are not a search. No blind trials, no switches
   added "to see if it wins".
2. **Data flow over kernels.** Sketch producers, consumers, lifetimes in registers / LDS / cache, and
   DRAM crossings. Fused is the default; split only where a dependency, residency, spills or a
   measured critical-path cost demands it.
3. **Cheapest tool first.** Reading code and ISA beats a device run; a kernel A/B beats a model run;
   unit tests run before integration tests; one decisive check beats a sweep.

## The loop

1. **Choose the target from the budget.** Run `engine-roofline` on the row's receipt (step family
   timer lines). No receipt yet: run the recommended command once under a rocprofv3 kernel trace
   and use `engine-roofline`'s trace mode (`family_roofline.py trace ...`). Take the family with the
   most time over budget that has an actionable cause. Being within budget at its byte format closes
   only the hypothesis you measured (fewer bytes per element is a FAST question); exact scheduling
   can still remove repeated reads, materialization, launch gaps or idle time, so check those
   before calling the family done for EXACT.
2. **Cause, with file:line on both sides.** If a better mechanism exists elsewhere (another
   engine, a paper, a vendor library), cite where it lives (file:line) and where ours does the
   expensive thing (file:line). Study mechanisms; do not copy code whose license does not allow it.
   Name **one decisive check** that would prove or kill the cause:
   - ISA: loads in flight between waits, VGPR count, occupancy, scratch, spills, instruction mix;
   - counter or trace: launches per round, idle gaps, bytes moved vs logical bytes;
   - receipt: a family's ms moves (or does not) when the suspected work is skipped or doubled.
   Prefer artifacts you already have. Write the expected outcome before you look.
3. **Fix in the shared core.** The change is a trait or policy on the existing shared kernel or plan
   (`src/core`, `src/moe_core`, `src/attn_core`, `src/cuda/core`, serve / session code), bound by
   every engine that uses it. Models only adapt. If one engine is slower on a shared path, fix the
   shared path. Never add a parallel copy in a model directory; delete any copy you find, with proof.
   Both backends: the planning half is backend-neutral; a HIP body and a CUDA body follow the same
   plan.
4. **Exactness.** EXACT must stay bitwise: same ids, logits or state digests, same reduction order,
   identical machine code for untouched kernels. A bit-changing variant goes behind the profile
   resolver as a FAST or TURBO lever and passes `tools/strix-gate/gate_v2.py` on its declared
   inputs: held-out plain-text windows with content classes (`tools/strix-gate/heldout/`), a null
   arm, and the limits in `AGENTS.md`; cite the gate set and verdict. Correctness tests on
   real serving shapes (real packed weights, pitches, masks, partial tiles), with a negative control
   that must fail on a deliberately wrong result. Compare the first differing stage, not only logits.
5. **Pre-flight on the CPU, no GPU needed.**
   - `python "$SKILL/scripts/precheck_diff.py" --git BASE --forbid 'WORD1|WORD2' --message-file MSG`
     catches a string literal broken by a real newline (an editor turned `\n` into a line break:
     costs a whole build slot), raw `getenv` (use the config layer), and words that must not ship.
     It lexes each hunk with its context lines; a `[note]` says a hunk had no context (`-U0`):
     add `--source-root .` to lex the whole new file from the working tree.
   - Compile every touched translation unit for every backend you can build under the pinned CI
     warning set (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`; defined in
     `CMakeLists.txt`, `strix_apply_target_warnings`, option `STRIX_WARNINGS_AS_ERRORS`; required
     by `AGENTS.md` "Route to main").
   - Read the instantiated ISA of every kernel you touched: VGPR, LDS, scratch 0, spills 0, and the
     loads / waits pattern your cause predicted. A change whose ISA does not show the predicted
     difference will not show it on the device either.
6. **Measure (see below).** Kernel A/B in isolation on serving shapes first, then the integrated
   preset for the row, interleaved against the pinned base.
7. **Keep or close, with evidence.** Keep a change that wins in its regime and keeps its invariant.
   Record losses and ties with their receipts; they close hypotheses. Remove dead experimental code
   instead of shipping it switched off. Closing applies to the hypothesis measured, not to the
   family. Close a lever when its mechanism is within budget, its whole
   removable share is immaterial to the row, two structurally different designs tie within noise,
   a correctness constraint blocks it, or it degrades another required row. One failed design leaves
   the family open.

```bash
SKILL="${CLAUDE_SKILL_DIR}"      # Claude Code; elsewhere: the absolute directory holding this SKILL.md
python "$SKILL/scripts/precheck_diff.py" --git origin/main...HEAD
```

## Measuring safely

- **Pick the GPU explicitly.** On a machine with more than one GPU never rely on the default
  enumeration order: select the device by a stable identifier through the runtime's visibility
  controls, then confirm inside the run (the vendor's device listing, the engine's device line)
  that the device in use is the one you meant. A GPU you were not given is not yours to use.
- **Keep the machine quiet.** No builds, no other GPU jobs, no background load during a timing run.
  Note host load before and after. Measure after clocks settle; record power mode, power draw and
  temperature. Keep runs short and bounded; stop on any guard failure.
- **Use the engine's own timers and receipts.** The step family timer for per-family decode time,
  rocprofv3 kernel trace for per-kernel time, the engine receipt for the identity of the run. Prefer
  them over external profilers; heavyweight replay profilers serialize and distort the step.
  Timer-on runs perturb short work: speed claims use timer-off wall time.
- **Interleave.** Same device, identical prompts, prefix treatment, warm-up and concurrency, run
  ABBA (or AB/BA). Arms that differ by a switch or profile use one binary. Source A/B (base vs
  patch, no shared switch) uses two binaries built from pinned commits with identical build
  configuration, compiler and flags; record both commits. After every load, discard the first
  request from timing. Before comparing any time, check that the arms' token ids and logits /
  state digests match the baseline identity (or that the gate verdict covers the difference).
  Report medians and spread; a difference inside the base's run-to-run band is a tie.
- **One question per run.** Ablation (skip, double, zero-work arm) answers one attribution question
  when launch counts and workload are verified; a doubled kernel can re-read cache instead of DRAM,
  a skipped one changes state and the next kernel's cache. Record the distortion with the result.
- **Claims.** No speed claim from an isolated kernel, a synthetic fixture, a roofline or a timer-on
  run. State class, device and power state with every number; label predictions.

## Report

The row and its receipt; the family and its budget line; cause with both file:line; the decisive
check and what it showed; the shared-core change and the engines it binds; exactness proof (EXACT
identity or gate verdict); ISA summary (VGPR, scratch, spills); the A/B with spread; the stop reason
if the lever is closed.

## Self-test

`python -m unittest discover -s "$SKILL/scripts" -p "test_*.py"` (synthetic inputs).
