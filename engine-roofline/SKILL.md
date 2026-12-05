---
name: engine-roofline
description: Per-family time budget and % of roofline for this engine from its own measurements - a rocprofv3 kernel trace CSV, or step family timer lines (strix-step-family/v1) on timer-capable builds - using family_roofline.py, a byte/FLOP budget per family and the board's roof. Ranks priced families by signed gap to budget (floor / 0.90) and lists unpriced families separately, so the next optimization target is chosen by measured evidence. Use when asked "where does the decode / prefill step go", "how far from the roof is each family", "which family is over budget", or before choosing what to optimize.
---

# Family roofline from measurements

Facts (device rates, family names, where measurements come from) are in the sibling skill
`strix-engine-kb`; read its `reference/hardware.md` for the roof and
`reference/engine-layout.md` for the receipt formats. This skill is the procedure and the tool.

**Paths.** The script is `scripts/family_roofline.py` next to this file (`${CLAUDE_SKILL_DIR}`
in Claude Code; the loaded skill directory elsewhere). Python 3.8+, standard library only. Run it
by absolute path; it never touches the GPU. Bad input or output exits 2 with file and line.

```bash
SKILL="${CLAUDE_SKILL_DIR}"      # Claude Code; elsewhere: the absolute directory holding this SKILL.md
```

**Try it first (CPU only, synthetic data shipped in `examples/`):**

```bash
python "$SKILL/scripts/family_roofline.py" trace "$SKILL/examples/trace-example.csv" \
    --map "$SKILL/examples/map-example.json" --agent 1 \
    --window 1000000:3100000 --unit round --per 2 \
    --budget "$SKILL/examples/budget-example.json"
```

All numbers in the examples are illustrative; replace every one with your own.

## 1. Pin one row

One workload, one build, one device, one denominator. Write down: build and binary hash,
resolved profile (EXACT / FAST / TURBO) and route, weight and KV layout, board and memory config,
power state, context length, chunk size, live and physical rows, speculation policy, and the
measurement window. Pick the unit: one decode round, one committed token, one prompt token, one
four-stream pass. Every time and every byte below is per that unit. For speculative decode, tokens
per round come from the measured committed tokens, not a model.

## 2. Measured time per family

**rocprofv3 kernel trace** (works on any public build; prefill or decode):

```bash
rocprofv3 --kernel-trace --output-format csv -d trace_out -- <engine command for the pinned row>
python "$SKILL/scripts/family_roofline.py" trace trace_out/.../*_kernel_trace.csv --map map.json \
    --agent AGENT_ID --window START_NS:END_NS --unit round --per N_UNITS
```

Columns read: `Kernel_Name`, `Start_Timestamp`, `End_Timestamp` (ns); optional `Agent_Id`
(several agents in one trace are an error until `--agent` picks one device) and
`Scratch_Size` / `Private_Segment_Size` (nonzero is listed). Duplicate columns and ragged rows are
rejected. The map is an ordered list of `{pattern, family}` regexes, first match wins (start from
`examples/map-example.json`).

- Denominator: with `--window` it is the window (kernels crossing an edge are clipped; gaps at the
  edges count as idle); without it, the kernel envelope (first start to latest end). Use a window
  that holds exactly `--per` units of the measured steps (load and warm-up out).
- The output adds an `(idle gaps)` row (denominator minus busy union), the overlap (summed kernel
  time minus union), the largest unclassified kernels (extend the map until they are small), and
  kernels with scratch > 0 (read their ISA for spills).
- Coverage: the trace sees kernel dispatches on that agent. Nodes of a captured graph may be
  reported differently from eager launches depending on the runtime and profiler version, and
  copies, host work and other devices are not kernel rows. Check that the busy union matches an
  independent wall measurement before trusting the rows.

**Step family timer receipts** (optional; only builds that have the step family timer, any log or
measurement report containing the lines):

```bash
python "$SKILL/scripts/family_roofline.py" steps run.log --list-runs
python "$SKILL/scripts/family_roofline.py" steps run.log --run 0           # last 3 windows, first skipped
python "$SKILL/scripts/family_roofline.py" steps run.log --windows 8:10    # exactly these windows
python "$SKILL/scripts/family_roofline.py" steps run.log --cell-marker '^== arm' --run 1
```

A run splits at a file change, a `--cell-marker` line, a window-counter reset or jump, or a change
of the family table. **A workload change that keeps the counter and family names is invisible**, so
give one input per workload, mark cells, or pick `--windows`; several runs without `--run` or
`--windows` is an error. The tool prints the source lines and window range it used: check them.
Windows are averaged weighted by their round counts; every receipt needs `window`, `rounds`,
`round_ms` and `<family>_ms` + `<family>_launches` for each family (`host` is a family).

A window spread over 3 % is a signal, not a diagnosis: a workload or cell change inside the
selection, a dependency or clock change, or interference all fit. Check a matching timeline before
attributing it. `skipped stamps > 0` means stamps from another device were dropped and per-family
time is partial.

## 3. Count work and price the floor

For each family that matters, per unit: compulsory **bytes** (resident weight image of the dense
sweep, the routed expert union per layer and pass, KV and state per lane, actual head calls,
unavoidable materialization) and useful **FLOP** where compute can bind (prefill GEMM
`2 * M * N * K`, causal attention). A one-term roofline reducer (such as a prefill attention
calculator) gives only a single-term ceiling for one kernel class; the family budget here is the
separate per-family calculation. Write a budget file (`examples/budget-example.json`, schema
`engine-family-budget/v1`):

```json
{"schema": "engine-family-budget/v1", "unit": "round",
 "device": {"name": "ryzen-ai-max-lpddr5x-8000-256bit", "peaks_TFLOPs": {"fp16_wmma": 44.0}},
 "families": {"moe_gate_up": {"bytes": 48, "bytes_unit": "MB", "source": "8 experts x 48 layers x ..."},
              "attn_core":   {"bytes": 64, "bytes_unit": "MB", "flop": 1e10, "peak": "fp16_wmma",
                              "serial_ms": 0.0, "source": "..."}}}
```

- `floor = max(bytes / bandwidth, flop / peak) + serial_ms`; `serial_ms` only for a demonstrated
  serial cost. `% roof = floor / measured` (undefined at zero measured time); `budget = floor / 0.90`;
  `gap = measured - budget` (signed).
- `unit` is required and must match the measurement: step receipts are per `round` (convert the
  budget yourself; there is no implicit conversion), a trace must pass the same `--unit`. Optional
  `"scope": {"per": N, "window_ns": "A:B"}` must then equal the trace's `--per` and `--window`.
- Bandwidth: a board preset `device.name` (one board + memory config each:
  `ryzen-ai-max-lpddr5x-8000-256bit` 256 GB/s, `rtx-pro-6000-blackwell-gddr7-512bit` 1792 GB/s,
  nominal), or `device.bw_GBps`, or `--bw 228` for a measured streaming rate. A bare architecture
  name is not a preset, and `--device` cannot reuse another board's `bw_GBps` / peaks. The output and
  JSON report board, rate, rate source and budget fraction; quote them.
- Peaks: the **sustained** rate for the operand class the kernel really issues. A family with flop
  but no matching peak is an error. Fields must be finite and nonnegative; unknown and duplicate
  keys are errors.
- Workload checklist: short decode (dense weights once per sweep, active experts per visit, shared
  experts, head calls, state); long context (KV separate from weights, per layer and lane, window vs
  global layers); prefill (real chunk boundaries and prefixes, two prompt lengths to split fixed
  from per-token cost); four streams (steady interval with all four decoding; union of active
  experts per pass: for uniform top-k over r rows, `E * (1 - (1 - k/E)^r)`, but prefer route data).

```bash
python "$SKILL/scripts/family_roofline.py" steps run.log --run 0 --budget budget.json --bw 228 --json out.json
```

## 4. Read the table

Priced rows (with a budget entry and measured time) rank by signed gap. Then come budgeted rows with
zero measured time (ratio undefined), then **unpriced** rows: they have no budget, so their time is
unexplained, not time over budget; price them before ranking them. The footer lists unpriced
families, budget entries with no measured family, and the summed floors of priced families as
**aggregate work**, not wall time. Kernels can overlap and devices can run in parallel: a gap is
removable wall time only with per-device and overlap evidence (a matching timeline).

- **Negative gap** or > 100 % roof: the scope, units, cache reuse (MALL), overlap or missing work
  is wrong. Investigate, do not celebrate.
- **Large `launches/round` with a low GB/s** suggests launch structure or latency, not bytes.
- **`(idle gaps)` or `host`** large: hypotheses include host submit or graph gaps, dependencies and
  synchronization, copies, and device work the trace or timer does not see. Check a matching
  timeline before naming the cause.
- A family near its floor is closed for bytes at this format; a smaller byte class is a FAST
  question, not an EXACT one.

## 5. Report

Pinned row; wall and coverage (rows sum vs denominator, overlap); then
`family | measured | bytes | flop | rate (source) | floor | % roof | budget | gap`, unpriced rows
separate. End with the largest actionable priced gap and hand it to `engine-optimize` with its one
decisive check. Keep the JSON (`--json`) with the log or measurement report it came from.

## Self-test

`python -m unittest discover -s "$SKILL/scripts" -p "test_*.py"` (synthetic inputs, no GPU).
