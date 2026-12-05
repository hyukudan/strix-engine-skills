# Hardware facts

As of 2026-12. These are public reference targets for the engine, not a description of any
particular machine. **Nominal** = vendor specification or spec-sheet arithmetic. **Measured** = a
reading on real hardware; the operand class, power state, working set and fixture are part of the
number. Every measured figure below is a community/engine measurement and an **unverified
estimate: re-measure on your board** before you call a family "at the roof".

Units: cache and memory sizes in binary units (KiB, MiB, GiB); bandwidth in decimal GB/s and compute
in decimal TFLOP/s, as vendors quote them.

## Devices

| | AMD Ryzen AI Max+ 395 (Strix Halo), gfx1151, RDNA 3.5 APU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, sm_120 |
|---|---|---|
| Compute units | 40 CUs on this SKU (other Strix Halo SKUs ship fewer CUs). wave32 is the default and preferred mode; gfx1151 also supports wave64. | 188 SMs |
| Memory | 256-bit LPDDR5X-8000, unified with the CPU | 96 GB GDDR7, 512-bit (vendor figure) |
| DRAM nominal | 256 GB/s (256 bit x 8000 MT/s / 8) | 1792 GB/s |
| DRAM measured (unverified estimate) | about 228 GB/s on a 1 GiB streaming-read microbenchmark; well-shaped dense decode sweeps logged 225-235 GB/s logical | calibrate locally with a streaming read; well-shaped MoE expert sweeps at batch 1 have been logged at roughly 880-980 GB/s logical (about half of nominal), no public receipt |
| Last-level cache | 32 MiB MALL (Infinity Cache) | 128 MiB L2 (131,072 KiB) |
| Matrix unit | WMMA 16x16x16, FP16 / BF16 / INT8 / INT4; no native FP8. See "Matrix peaks" below. | `mma.sync` family; block-scaled FP4 / FP6 / FP8 MMA needs an `sm_120a` or `sm_120f` target (see "Board capability vs compiler target"). No `wgmma` and no tensor memory on sm_120. |
| Launch / gaps | about 2 us per kernel launch (see below); an in-order queue serializes independent kernels. Graph replay removes host submit cost but not the per-node device gap. | graph replay; per-node gaps are small but add up over hundreds of nodes per decode step |

Sources: [AMD product specifications](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html),
[AMD ROCm GPU specifications](https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html),
[NVIDIA RTX Blackwell PRO architecture whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf).

### Matrix peaks (gfx1151)

- **Theoretical FP16 dense WMMA**: 40 CUs x 512 FP16 FLOP/clk per CU (256 WMMA FMA/clk) x 2.9 GHz
  peak GPU clock = 40 x 512 x 2.9e9 = **about 59.4 TFLOP/s**. INT8 WMMA has the same per-clock rate
  in ops. Check the clock against your SKU's spec sheet; sustained clocks are lower.
- **Register-only WMMA loop, measured (community measurement, unverified estimate (a))**: with
  random FP16 operands at about 85 W package power, 43.8 TFLOP/s FP16 and 43.9 TOPS INT8; best
  random FP16 about 48.4 TFLOP/s at about 123 W. Constant operands read 54.5-54.7 TFLOP/s, so
  constant or zero data is not a valid compute benchmark. The rate depends on operand type, operand
  entropy and power limit; report all three.

### Board capability vs compiler target

A board supporting an instruction does not mean your build emits it. The PTX target decides:

- Block-scaled MMA (`mma.sync ... .block_scale`, FP4 / FP6 / FP8 with E8M0 scales) on this RTX
  family needs an architecture-specific or family target, `sm_120a` or `sm_120f`. Bare `sm_120`
  does not enable it.
- `tcgen05` and tensor memory need e.g. `sm_100a` / `sm_100f`; bare `sm_100` does not enable them,
  and sm_120 has neither. sm_120 also has no `wgmma` (that is sm_90a).
- On gfx1151, WMMA is reached through the RDNA WMMA builtins (wave32 forms are the default).

Sources: [NVIDIA PTX ISA, warp-level matrix instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma),
[AMD WMMA builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html).

### Launch and gap costs (gfx1151)

- **About 2 us per kernel**: the engine's decision register records 1.98 us per kernel on the
  decode loop, 1.82 us with hipGraph capture, and no ROCm environment setting that lowered the
  floor (`docs/decisions/decision-register.md`, D-029). Engine measurement on its decode path;
  re-measure on your board.
- A one-row MoE router fixture measured about 1.9 us of launch split (engine measurement, unverified
  estimate: single-row router microbenchmark only).

(a) Quoted from the published measurements of the MIT skill suite credited in `NOTICE`; not
re-verified here.

### Another RDNA device, for scale only

Radeon AI PRO R9700, gfx1201, nominal: 64 CUs, 256-bit GDDR6, 640 GB/s, 64 MiB Infinity Cache
([AMD workstation GPU specifications](https://www.amd.com/en/products/graphics/workstations.html),
[AMD ROCm GPU specifications](https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html)).
Measured rows come from an **R9700S** fixture (a variant of the same gfx1201 family; check its own
spec sheet) and are community measurements, unverified estimates (a): about 613 GB/s streaming
read; 0.6-0.7 us between back-to-back launches; 1.3-1.9 us per phase for a device-scope software
grid barrier.

## What the numbers mean in practice

- **Floor of a family** = `max(bytes / bandwidth, ops / sustained rate)` plus only a demonstrated
  serial cost (a dependent state update, an unavoidable reduction). `engine-roofline` computes it.
- **MALL effect** (gfx1151): a working set that fits the 32 MiB MALL reads faster than DRAM in a
  synthetic streaming microbenchmark (2-5x was observed for a small repeated tensor vs a
  production-sized one; engine measurement, unverified estimate). Cycle production-sized distinct
  tensors when measuring a bandwidth question.
- **UMA** (gfx1151): CPU and GPU share physical RAM. Account for temporary copies, KV workspace and
  double residency of a weight image before calling a long prefill stall GEMM time.
- **Clocks and power**: measure after boost settles; report package power and temperature with
  compute numbers. Zero inputs can raise clocks; use real packed weights and nonconstant
  activations in compute A/B.
- **ISA matters more than tile size.** Count loads between waits and useful matrix ops, then read
  VGPR, LDS, scratch and spills. Extra waves or deeper unroll can reduce useful loads in flight or
  thrash MALL and the instruction cache (in one decode attention kernel body the code footprint
  reached a 16 KiB instruction-cache limit; engine observation on gfx1151, scope: that kernel
  only, unverified estimate). On gfx1151 dequant VALU work competes with WMMA issue.
- **A persistent kernel is not free**: a software grid barrier can cost more than the launches it
  replaces. Measure handoff cost before converting.

## Weight formats

Stored geometry (the file format's block size and bytes) is listed below. It comes from the
engine's codec table, `src/ggml_dequant.cpp:246` (block size, bytes per block; IQ3_S at line 261),
and for MXFP4 from `include/strix/weight/formats/microscaled.hpp:483` (split storage: one E8M0 scale
per 32 columns, low nibble first). Runtime repacks are separate: for example the MXFP4 device row
image at `include/strix/weight/formats/microscaled.hpp:544` interleaves scale and nibbles into
17-byte blocks. Use the *resident* image (after repack, alignment, padding, side planes) for byte
counts, and check the selected kernel's operand route too.

| Format | Stored bytes / values (bits per weight) | Hot-path cost to look for |
|---|---:|---|
| FP16 / BF16, FP32 | 2 / 1 (16), 4 / 1 (32) | high bytes, no unpack |
| Q8_0 | 34 / 32 (8.5) | signed byte + FP16 block scale; integer dot vs float decode are different identities |
| Q4_0, Q5_0, Q5_1 | 18 / 32 (4.5), 22 / 32 (5.5), 24 / 32 (6) | nibble unpack, fifth-bit plane, affine min (Q5_1) |
| Q4_K, Q5_K, Q6_K | 144 / 256 (4.5), 176 / 256 (5.5), 210 / 256 (6.5625) | sub-block scale/min unpack; Q6_K joins two planes and can cost more issue than Q4_K |
| Q3_K, IQ3_S, IQ4_NL, IQ4_XS | 110 / 256 (3.4375), 110 / 256 (3.4375), 18 / 32 (4.5), 136 / 256 (4.25) | bit-plane joins, codebook lookup, signs; equal bit rates can cost different instructions |
| MXFP4 | 17 / 32 (4.25): 16 nibble bytes + 1 E8M0 scale | E2M1 nibbles + E8M0 scale; verify nibble order and exponent range per layout |

Label bytes as *logical* (what the format must move) or *physical* (counter or trace measured).
Count a materialized dequant image or a repeated activation read when it crosses DRAM.
