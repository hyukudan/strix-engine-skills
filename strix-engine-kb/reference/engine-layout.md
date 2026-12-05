# Shared-core layout and where each family lives

As of 2026-12. Verify a path with `git ls-files <path>` before citing it; files move.

## Rule

Models are specifications on the shared core. Device kernels, loading, KV and state, placement,
speculation and serving live in their shared owner. A model directory (`src/<model>/`) holds only
tensor layouts and names, numerics the model requires, its family adapter (hooks the shared layer
calls) and `models/<model>.toml` settings. One kernel family per operation class and backend; a
second family in a model directory is a defect to fold back. Backend-neutral planning (tiles,
windows, operand policy, quant contracts, identities, gates, cost models, placement, the option
resolver) is shared by CUDA and HIP; only kernel bodies are per backend.

## Shared homes

| Home | Holds |
|---|---|
| `src/core` | HIP kernel bodies and plans: dense / tall GEMM and GEMV (`dense_linear.hpp`), integer and 4-bit linears, controller rows (`controller_block_rows.hpp`), LM head (`hip_screened_head.hpp`, `screened_sampled_head.hpp`), sampling, recurrent state store |
| `src/cuda/core` | CUDA kernel bodies of the same families (MMA tiles in `mma_tile.cuh`) |
| `src/moe_core` | MoE routing, grouped GEMM and dispatch (`grouped_dispatch.hpp`), one-row decode experts (`microscaled_r1.hpp`), activation quantization policies |
| `src/attn_core` | attention: prefill flash (`dense_flash_prefill.hpp`), key-split decode (`dense_flash_keysplit.hpp`), prepared BF16 step attention (`prepared_bf16_attention.hpp`) |
| `include/strix/cuda_core/gdn*.hpp`, `src/hip_gdn_*` | gated delta-net recurrence (prefill chunks, verify replay) |
| `include/strix/session`, `include/strix/serve`, `src/serve` | engine contract, KV / prefix / conversation caches, scheduling, batching, row budget (`src/serve/row_budget.cpp`), receipts |
| `include/strix/pair`, `include/strix/dist` | two-node pipelines, transports, exchange overlap |
| `src/ggml_dequant.cpp` | weight codecs (block formats) |

## Families as the step timer names them

The step family timer (`strix-step-family/v1`, see below) charges device time to these families;
use the same names in budgets so `engine-roofline` can join them:

`host, other, controller, dense_proj, attn_prologue, attn_core, attn_out, attn_glue,
attn_kv_store, attn_merge, attn_finite, conv_residual, moe_route, moe_plan, moe_experts,
moe_gate_up, moe_down, moe_combine, head, head_readout, head_draft, sampler, drafter, copies`

The set grows with the build; parse names from the receipt rather than hard-coding them.

## Configuration and switches

- Read environment switches only through the engine's config layer (`include/strix/env_flags.hpp`,
  namespace `strix::envcfg`), never raw `std::getenv`. A new switch has a default, a doc line and a
  resolver entry; a FAST / TURBO lever is selected by the profile, not by a private flag.
- No device, node count, memory size or measured cost is compiled in: those come from device and
  topology declarations or a calibration at load.

## Receipts and timers

| Source | Gives | Limits |
|---|---|---|
| `STRIX_STEP_FAMILY_TIMER=1` (build that carries the step family timer) | one `strix-step-family/v1` line per window of rounds (`_EVERY`, default 32): `round_ms`, `device_ms`, `host_ms`, per family `<f>_ms`, `<f>_launches`, `<f>_stamps` per round, `skipped` | a stamp is a graph node and perturbs short work; unstamped work is charged to the enclosing family; with two streams the newest stamp owns the interval; level 2 also stamps eager copies/clears. Use timer-off wall receipts for any claim. |
| rocprofv3 `--kernel-trace` CSV | per-dispatch `Kernel_Name`, start/end ns, VGPR, scratch, grid | sums kernel time; idle gaps and overlap must be computed; window out load and warm-up |
| `tools/roofline/roofline.py` | strict CSV + family map + one ceiling per family -> measured vs ceiling table | one floor term per family; see its README |
| `tools/roofline/prefill_attention.py` | useful causal attention work (full / sliding, with prefix) | prefill only |
| engine receipt `strix-engine-receipt/v1` (contract: `docs/engine/receipts.md`, `include/strix/engine_profile.hpp`) | identity of the run: numerical identity, resolved profile, route | attach it to every number |
