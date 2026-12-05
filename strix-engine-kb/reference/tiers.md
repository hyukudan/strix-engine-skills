# Tiers, gates and how to label a number

Source of truth: the engine's `AGENTS.md` (engine repository root), section
`AGENTS.md#performance-tiers-quality-gate-and-the-route-to-main`, with the gate rules in
`AGENTS.md#quality-gate-for-fast-levers` and `AGENTS.md#quality-gate-for-turbo-levers` and the
opt-in quality profile in `AGENTS.md#optional-quality-controls`. This page summarizes them as of
2026-12; if they differ, `AGENTS.md` wins. Read the exact sections before you promote a lever.

## One resolver, three tiers

All tiers come from the shared `strix::profile` resolver (`include/strix/engine_profile.hpp`),
selected with `--profile exact|fast|turbo`. One build serves every tier and lever setting.

| Tier | May change bits? | What a lever needs |
|---|---|---|
| **EXACT** | No. Bitwise the engine's reference path. | An identity proof: token ids, logits or state digest equal, and identical machine code for untouched kernels. Reduction order and state are part of the bits. An engine without a bitwise host reference calls its class BASE and says so next to every number. |
| **FAST** (default profile) | Yes | (1) the FAST quality gate against the same engine's EXACT path and (2) a measured gain in the regime where it is enabled. No minimum gain. Once both exist it is a registry row, on by default under `--profile fast` in that regime. |
| **TURBO** | Yes, more | (1) the TURBO quality gate (`gate_v2.py qual --tier turbo`) and (2) a receipt showing it beats FAST in the regime where it is enabled; only then does it turn on automatically under `--profile turbo` in that regime. Nested: the turbo set contains the fast set. A lever that passes the FAST gate belongs in FAST. |

Every lever is data: name, versioned identity, receipts, regime, default per tier and an
**individual runtime off switch** that restores the incumbent. Server and CLI resolve through the
same code (a parity test covers it). EXACT admits only bit-exact levers.

## Gate (`tools/strix-gate/gate_v2.py`: PASS / UNRESOLVED / FAIL, HOLD)

Pooled bars over the gate set:

| | KL | top-1 agreement | dNLL | other |
|---|---:|---:|---:|---|
| FAST (pooled) | <= 0.02 | >= 0.93 | <= 0.01 | absolute for the default verdict; NULL-FLOOR diagnostic always printed |
| TURBO (pooled, `qual --tier turbo`) | <= 0.12 | >= 0.85 | <= 0.06 | route flip ratio <= 3.0 |

Promotion guardrails (from `AGENTS.md`; read it for the full text):

- **Matched null arm.** The null of a window is the distance between two EXACT runs that differ
  only in evaluation order (one-ulp class), measured on that same window. A re-run that reproduces
  the same bits is not a null. An engine without a null arm gets no verdict (the tool refuses it)
  until it binds a null hook.
- **Null floor is advisory.** Only an explicit `qual --allow-null-floor` may use relaxed pooled
  bars to decide: a pooled bar whose pooled null fails it, or is within 2 null row standard errors
  of failing, relaxes to `KL <= null + 0.02`, `top-1 >= null - 0.01` or `dNLL <= null + 0.01`
  (never stricter than the absolute bar). It never relaxes a window, a content class or the route
  flip ratio.
- **Per window** (FAST limits shown; TURBO uses the same formulas with its limits), n scored rows:
  - KL passes up to `max(0.02, 1.5 x null KL)`.
  - top-1: with `L = max(0.07, 1.5 x null disagreement)`, pass at disagreement `<= L`, fail above
    `L + 2 x sqrt(L (1 - L) / n)`, unresolved in between.
  - dNLL: pass at `<= 0.01`, fail above `0.01 + 2 x se`, unresolved in between; `se` is the
    standard error of the per-row difference, capped at 1.5 x the null's.
- **Per content class.** Every window's class (prose, code, structured output, each prompt-length
  band) is declared before scoring. A class pools its rows and is judged by the same rule. A class
  verdict is final on at least **800 scored rows**; a verdict with an unresolved class, or on fewer
  rows, is provisional and the lever stays opt-in for that class or band until more held-out rows
  of the same class settle it. An unresolved window or class is not a pass.
- **TURBO hard fails.** Any window with KL > 0.5 or top-1 agreement < 0.70 fails outright,
  including on the free-running arm.
- **HOLD (reference suspect).** A window where the lever beats the EXACT reference on the true text
  by more than 3 standard errors, and the null does not move the same way, is a HOLD, never a pass:
  examine the exact path on that window first and re-run the gate after the finding. A window whose
  reference NLL is far above the rest of the set is flagged off-distribution and holds the verdict
  the same way.
- **MoE.** The lever arm replays the reference arm's expert routes, so the gate measures
  arithmetic; the free-running route flip rate is reported.
- **Windows.** dNLL is scored on ids neither arm generated, with its standard error printed. Gate
  windows are plain text (no control or chat-template ids); timing prompts are never gate windows.

## Quality profile and quality-for-compute options (outside the speed tiers)

- `--profile quality` is a base tier (EXACT or FAST) plus extra depth (`--loop`, the model's
  `[loop]` section). It may be slower per token, so the speed ladder does not apply; a quality gate
  judges it. Opt-in, never a default.
- `--loop`, `--loop-exit` and `--scl` default to off; off runs the native schedule and keeps the
  EXACT bits. Optional quality claims need Q-gate evidence (`docs/quality/q-gate.md`): frozen tasks,
  aligned windows and arm identities, the reference and both null arms, bitwise bypass parity,
  per-class correctness, token budgets, answer latency and applicable MoE routes. See
  `AGENTS.md#optional-quality-controls` and `docs/quality/adaptive-depth.md`.

## Labeling a number

- State the class (EXACT / BASE / FAST / TURBO), the device and its power state with every number.
- Label predictions as predictions. A roofline floor is a prediction of a lower bound, not a speed.
- Multi-device: report the one-device number, the multi-device number and their ratio, for decode
  and prefill.
- A negative result needs a device receipt, not reasoning. A technique known to work elsewhere that
  loses here is an implementation defect until measured otherwise.
- Speed claims come from the integrated preset run (the real serving configuration), never from an
  isolated kernel or a synthetic fixture.
