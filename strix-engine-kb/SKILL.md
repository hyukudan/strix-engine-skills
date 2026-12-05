---
name: strix-engine-kb
description: Facts lookup for this inference engine - hardware numbers for Strix Halo gfx1151 and RTX PRO 6000 Blackwell sm_120 (nominal and measured bandwidth, WMMA / MMA peaks, cache sizes, launch and gap costs, weight-format bytes), the EXACT / FAST / TURBO tier rules and gate limits, and where each kernel family lives in the shared core. Use when a question needs one of these facts or a number needs a source, e.g. "what is the DRAM rate on gfx1151", "which tier may change bits", "where is the MoE / attention kernel".
---

# Engine knowledge base

Facts live here once. The workflow skills (`engine-roofline`, `engine-optimize`) hold process
and send you here. Each reference file starts with how fresh it is; trust the engine repository
over this skill when they disagree, and correct the file that was wrong.

**Paths.** Files below are relative to this `SKILL.md`. In Claude Code the folder is
`${CLAUDE_SKILL_DIR}`; on other hosts use the directory the skill was loaded from. Engine paths
(`src/...`, `include/...`, `tools/...`) are relative to the engine repository root.

## Read only what the question needs

| Question | Read |
|---|---|
| Roof, peak, launch cost, cache size, operand class of a device | [reference/hardware.md](reference/hardware.md) |
| Which tier may change bits, what proves EXACT, gate limits for FAST / TURBO, how to label a number | [reference/tiers.md](reference/tiers.md) |
| Where a family's kernel, plan or binding lives; what a model may own; envcfg; receipts and timers | [reference/engine-layout.md](reference/engine-layout.md) |
| Bytes per weight of a quant format and its hot-path cost | [reference/hardware.md](reference/hardware.md), "Weight formats" |

## Five facts that change decisions most often

1. **Decode is a bandwidth problem until proven otherwise.** On gfx1151 the nominal DRAM rate is
   256 GB/s; a 1 GiB streaming-read microbenchmark reached about 228 GB/s (engine measurement,
   unverified estimate: re-measure on your board). Use your measured rate for "is this family at
   the roof", and keep the nominal rate visible when a table uses it.
2. **Theoretical matrix peaks are not floors.** gfx1151 FP16 WMMA is about 59.4 TFLOP/s on paper
   (40 CUs x 512 FLOP/clk x 2.9 GHz); a register-only loop with random FP16 operands sustained about
   44-48 depending on power (community measurement, unverified estimate). Constant or zero operands
   read high. gfx1151 has no native FP8 WMMA.
3. **The 32 MiB MALL lies to benchmarks.** In a synthetic streaming microbenchmark a small repeated
   tensor that fits it read 2-5x faster than a production-sized one (engine measurement, unverified
   estimate). Cycle production-sized distinct tensors when measuring a bandwidth question.
4. **Shared core first.** A model adds data and a thin family adapter. A variant is a trait or
   policy on the existing shared kernel, never a copy in a model directory.
5. **EXACT is bitwise.** Any bit change belongs to FAST (or TURBO) behind the profile resolver and
   needs its tier's quality gate plus a measured gain in the enabled regime (for TURBO: a gain over
   FAST), with an individual off switch. "Gate not run" and "gate failed" are the only
   reportable states for an ungated lever.

## Keeping this current

When a measurement contradicts a figure here, replace the figure, state its provenance (build, device,
power state, workload, fixture) and date it. Remove facts that no longer hold instead of adding caveats.
