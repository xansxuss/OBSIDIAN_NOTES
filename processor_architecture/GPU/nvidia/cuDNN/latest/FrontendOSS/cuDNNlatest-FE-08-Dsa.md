---
title: cuDNN Latest FE-OSS APIs 08 - DeepSeek Sparse Attention (DSA)（第 1/3 部分）
source: https://docs.nvidia.com/cudnn/fe-oss-apis/dsa
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「DeepSeek Sparse Attention (DSA)」（第 1/3 部分）（FE-OSS APIs）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/FrontendOSS
tags:
  - cuDNN
  - nvidia
  - GPU
  - FE-OSS-APIs
  - latest
---

# 8. DeepSeek Sparse Attention (DSA)（第 1/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/fe-oss-apis/dsa>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 這些 kernel 針對 Blackwell（SM100／SM103／SM120）；指令集背景見 [[PTX/_index|PTX ISA 索引]]。

**This is an experimental API and subject to change.**

Torch-facing calls accept the ordinary default stream or a concrete
`torch.cuda.Stream` / raw stream handle. The special `CUstream(2)` per-thread
default sentinel is rejected by Torch interop: it cannot safely represent an
allocator stream identity across host threads. Use a concrete stream instead.

## Overview

The DeepSeek Sparse Attention (DSA) module integrates a set of CuTe-DSL
kernels that support the sparse-attention path used by DeepSeek-style models.
Most kernels target Hopper (SM90) and Blackwell (SM100+) GPUs. Sparse-attention
forward and the combined compressed-logits + Top-K path are SM100-only;
sparse-attention forward is limited to the mapped SM100-family capabilities
10.0, 10.3, and 10.7. Dense Indexer Forward and standalone Indexer Top-K
support both architectures. The kernels are delivered as Python classes /
wrappers that follow the same `APIBase` pattern as other cuDNN Frontend
operations.

**Scope:** this module ships CuTe-DSL kernels for sparse-attention forward and
backward, indexer scores/top-K, sparse/dense score recompute, and sparse/dense
indexer backward. Sparse forward covers regular H64 and small-top-k Prefill
H128; it does not include the H128 decode/split-KV mode.

The module packages the following operations:

1. **Sparse Attention Forward** – sparse Prefill MQA for the supported SM100
   H64/H128 shapes.
2. **Sparse Attention Backward** – DSA backward for flat MQA tensors on
   SM90/SM100.
3. **Indexer Forward** – CuTe-DSL score kernel (Q @ K^T, ReLU, head reduce,
   ratio causal mask) that materializes dense scores.
4. **Combined Indexer Forward + Top-K** – SM100 compact score generation,
   Top-K selection, and optional Top-K softmax in one public API call.
5. **Indexer Top-K** – SM90+ CuTe-DSL radix top-K kernel with per-row
   ``seq_lens``.
6. **Sparse Indexer / Attention Score Recompute** – sparse (top-K) recompute
   of indexer and attention scores for training loss.
7. **Dense Indexer / Attention Score Recompute** – dense (full-KV) analogues
   of the above.
8. **Indexer Backward** – three-stage pipeline (score-grad, three
   GEMMs, dtype cast) for sparse top-K score tensors.
9. **Dense Indexer Backward** – full-KV counterpart of Indexer Backward.

### Architecture

```text
Q, K, W ──┬─► IndexerForward ──► scores ──► IndexerTopK ──► topk_idxs
          └─► IndexerForwardTopK ──► topk_idxs, logits, predict
                                                             │
                                                             v
                              SparseAttentionForward ──► out, lse
                                                             │
                                                      dout ──┤
                                                             v
                                               SparseAttentionBackward
                                                             │
                                                             v
                                                    dq, dkv, d_sink

Training-score loss path:
   attn_score, index_score ──► IndexerBackward ──► d_index_q, d_weights, d_index_k
   (SparseIndexer/AttnScoreRecompute and DenseIndexer/AttnScoreRecompute
   produce these score tensors; DenseIndexerBackward consumes dense raw scores.)
```

---

## Installation

```bash
pip install nvidia-cudnn-frontend
```

---

## API Usage

### DSA Namespace

```python
from cudnn import DSA

DSA.SparseAttentionBackward
DSA.sparse_attention_backward_wrapper

DSA.SparseAttentionForward
DSA.sparse_attention_forward_wrapper

DSA.IndexerForward
DSA.indexer_forward_wrapper
DSA.indexer_forward_top_k_wrapper
DSA.compress_topk_cand_buffer_size
DSA.compress_topk_cand_buffer_size_thd

DSA.IndexerTopK
DSA.indexer_top_k_wrapper
DSA.local_to_global_wrapper
DSA.compactify_wrapper

DSA.SparseIndexerScoreRecompute
DSA.sparse_indexer_score_recompute_wrapper

DSA.SparseAttnScoreRecompute
DSA.sparse_attn_score_recompute_wrapper

DSA.DenseIndexerScoreRecompute
DSA.dense_indexer_score_recompute_wrapper

DSA.DenseAttnScoreRecompute
DSA.dense_attn_score_recompute_wrapper

DSA.IndexerBackward
DSA.indexer_backward_wrapper

DSA.DenseIndexerBackward
DSA.dense_indexer_backward_wrapper
```

---

## Components

### 1. Sparse Attention Forward

Sparse Prefill forward for flat MQA tensors. For query row `t`, head `h`, and
valid top-k slot `j`, the score is
`softmax_scale * dot(q[t,h,:], kv[topk_idxs[t,j],:])`. Invalid and OOB indices
have score `-inf`; duplicate indices remain distinct softmax slots. The
attention sink participates only in the output denominator, not in any stats.

- **Inputs**
  - `q`: `(total_S_q, H, D_qk)` FP16 or BF16
  - `kv`: `(total_S_kv, D_qk)`, with the same dtype as `q` (K = V latent; MQA)
  - `topk_idxs`: `(total_S_q, K)` INT32 global token ids; K may be any
    nonnegative value and is padded internally to a multiple of 64
  - `attn_sink` (optional): `(H,)` FP32
  - `topk_length` (optional): `(total_S_q,)` INT32, clamped to `[0, K]`
  - `softmax_scale` (optional runtime float): defaults to `1 / sqrt(D_qk)`
  - `indexer_topk`: compile-time prefix length
- **Outputs** — stable `TupleDict` keys:
  - `out`: `(total_S_q, H, 512)`, with the same dtype as `q`
  - `max_logits`: `(total_S_q, H)` FP32
  - `lse`: `(total_S_q, H)` FP32, KV-only and excluding the sink
  - `lse_indexer`: `(total_S_q, H)` FP32, or `None` for `indexer_topk=0`
- **Variants**
  - H64: `D_qk in {512, 576}`, `indexer_topk in {0, 512, 1024, 2048}`
  - H128 small-top-k Prefill: `D_qk=512`,
    `indexer_topk in {0, 512, 1024}`
- **Indexer prefix constraint** — `indexer_topk <= K`; when `topk_length` is
  supplied and indexer LSE is enabled, every row must have
  `topk_length >= indexer_topk`, matching the tile-boundary snapshot
  contract.
- **Empty rows** — `out=0`, `max_logits=-inf`, `lse=+inf`; an enabled
  `lse_indexer` is also `+inf`.
- **Compilation lifecycle** — `SparseAttentionForward.compile()` validates
  and primes the API object, while the concrete CuTe kernel is JIT-compiled
  on its first `execute()`/wrapper call because padding and live DLPack
  layouts are runtime properties.
- **Layout and stream** — non-contiguous or under-aligned Q/KV inputs are
  materialized on the selected stream. An explicit `stream` must be a
  `cuda.bindings.driver.CUstream` belonging to `q.device`.

For `D_qk=576`, QK uses all 576 dimensions while V/output uses only the first
512 KV dimensions. `attn_sink=None` is equivalent to an all-`-inf` sink.

```python
import math

result = DSA.sparse_attention_forward_wrapper(
    q,
    kv,
    topk_idxs,
    attn_sink=attn_sink,
    topk_length=topk_length,
    softmax_scale=1.0 / math.sqrt(q.shape[-1]),
    indexer_topk=512,
)
out = result["out"]
max_logits = result["max_logits"]
lse = result["lse"]
lse_indexer = result["lse_indexer"]
```

### 2. Sparse Attention Backward

Backward pass for DeepSeek Sparse Attention. Expects the forward wrapper's
`out` and KV-only `lse` (or equivalent tensors).

- **Inputs**
  - `q`: `(total_S_q, H, D)` BF16/FP16
  - `kv`: `(total_S_kv, D)` (K = V; MQA)
  - `out`, `dout`: `(total_S_q, H, D_v)`
  - `lse`: `(total_S_q, H)` FP32
  - `attn_sink`: `(H,)` FP32
  - `topk_idxs`: `(total_S_q, topk_max)` INT32 (global)
  - `topk_length` (optional): `(total_S_q,)` INT32 — per-query valid count.
    The H128 two-CTA backends (D512 and D576) clamp it to `[0, topk_max]`
    and ignore every slot after that prefix, including valid indices pointing
    to nonfinite KV rows; the other backends expect `topk_length <= topk_max`.
    Omitting this tensor uses all `topk_max` slots.

On Blackwell SM100/SM103, the public backward entry point automatically selects
the tuned kernel from the device, dtype, and tensor shape. On SM100 (10, 0) and
SM103 (10, 3) devices, BF16 H128 with `head_dim = head_dim_v = 512` and
`topk_max ∈ {128, 512, 1024, 1152, 2048}` uses the two-CTA specialization.
Contiguous BF16 H128 with `head_dim = 576`, `head_dim_v = 512`, and the same
`topk_max` set uses the H128/D576 two-CTA specialization. H16 with
`head_dim=576` uses the dedicated M128 sparse-row pipeline. FP16, other head
counts and dimensions, and every other `topk_max` retain the existing
generic/H16/H32 selection. Other compute capabilities, including SM107, do not
select the two-CTA paths. No backend or tile-size argument is required. SM90
continues to use its Hopper-specific implementation. Every input must be
contiguous on every route: `check_support()` declines a strided tensor with
`NotImplementedError` naming it and its strides, and `execute()` rejects one
with `ValueError`; the plan never repacks an input.

The SM100 H16/H32/H96 D576 specializations compile the physical row stride of
`topk_idxs` from `topk_max`, while the query count and per-query `topk_length`
remain dynamic. H64 and the generic/H128 D512 paths retain their existing
layout; H128 D576 already uses a static `topk_max` stride.

For contiguous BF16 H16/H32 D576 inputs, `q_cluster_mode="adaptive_pair"`
enables adjacent-query KV sharing. A device-side transform partitions each
pair into one tile-aligned intersection and two unique segments, then evaluates
the intersection with twice the head count. Its bounded hash storage scales
with `topk_max` rather than `total_S_kv`; invalid, duplicate, low-overlap, and
an odd final query retain the ordinary per-query work. The mode is opt-in,
non-deterministic, CUDA Graph compatible, and supports `topk_max <= 2048`.
It is intended for high-overlap workloads; the device-side partition still
runs when a pair falls back to ordinary work. H16 `topk_max <= 256` and H32
`topk_max <= 128` accept the mode but compile the ordinary backend directly.

With the default `deterministic=False`, the H128 specialization keeps the five tensor-core products in one
two-CTA main kernel. It publishes FP32 O-dot-dO and folded-LSE statistics to the
caller-provided scratch workspace, converts the FP32 dKV workspace to the public BF16
output, and completes dSink with a separate FP32 reduction kernel. The helper
launches do not change the two-CTA topology of the core computation.

The H128/D576 specialization applies the same two-CTA topology to the MLA
layout (`head_dim = 576`, `head_dim_v = 512`). Its compiled sequence
with `deterministic=False` initializes the FP32 dKV workspace and the dSink output on the launch stream,
accumulates dKV in that workspace, and converts it to the public BF16 output
with a helper kernel. With the default `deterministic=False`, short query
batches split each query's top-k range across otherwise idle two-SM clusters;
the split count is fixed when the plan is compiled.

On SM90, `deterministic=True` uses a row-aware relay with logical cluster size
`C in {4, 8, 16, 32, 64}` for H16/H32/H64/H96/H128. The public
`deterministic_relay_cluster_size` argument selects `C` and defaults to 16.
Each 128-query wave gives one FP32 dKV plane to every logical relay group. C4,
C8, and C16 launch one physical cluster per group; C32 and C64 run each group
as two or four same-stream physical C16 phases. Kernel completion orders phase
reuse without making a CTA wait for a nonresident cluster. A setup kernel builds
packed `C`-bit rank masks for every referenced
`(query wave, M64 head tile, KV row)`. A relay CTA waits only for lower logical
ranks that actually update the same row; a 128-thread WG1
barrier carries the acquired visibility to every reducer lane, and the matching
barrier publishes all relaxed FP32 reductions before one lane release-clears
that rank's ownership bit at GPU scope when a successor exists. Head tiles and
later query waves are stream-ordered, while disjoint sparse rows within a
cluster can progress independently. The postprocess kernel combines the
`128 / C` planes in fixed order, and one warp per head computes `d_sink` with a
fixed strided-lane/tree reduction order. Duplicate valid top-k indices within
one query row remain outside this deterministic contract.

The SM90 deterministic dKV allocation is
`(128 / C) * (K64 + mask_rows) * D32 * sizeof(float)`, where
`K64 = round_up(total_S_kv, 64)`, `D32 = round_up(D, 32)`, and
`mask_rows = ceil(ceil(total_S_q / 128) * ceil(H / 64) *
(K64 / (mask_bits / C)) * (mask_bits / 32) / D32)`, where `mask_bits` is
64 for C64 and 32 otherwise.
The caller-owned workspace is cleared and the masks are rebuilt on every
execution, so changing `topk_idxs` or `topk_length` between launches is safe.
After one eager execution populates the SM90 concrete-tensor compile caches,
the caller-owned output/workspace path is CUDA Graph capturable. Replay keeps
the declared tensor shapes and addresses fixed while allowing tensor contents,
including `topk_idxs` and `topk_length`, to change.
On the target H200 sweep (BF16 H64 D576/Dv512, KV=65536, top-k 2048), C16
measured 1.47--1.54x the non-deterministic latency with 1.13--1.26 GiB of
workspace and remains the conservative default. C32 measured 1.34--1.37x
with 0.57--0.70 GiB, the best time/memory point in that workload. C64 reduced
workspace further to 0.29--0.41 GiB, but four sequential physical phases
raised latency to 2.30--2.37x non-deterministic. C32 and C64 are therefore
explicit workload-specific choices rather than the automatic default; the
full table and environment are recorded in `benchmark/dsa/README.md`.

On SM100/SM103, `deterministic=True` retains the two-CTA Tensor Core kernels
for the supported BF16 H128/D512 and H128/D576 envelopes above. Queries run in
same-stream waves of at most 74 query tokens, with one two-CTA pair per query.
Private FP32 accumulator slots and ordered duplicate-index writers give each
update a fixed accumulation order. Stream ordering serializes slot reuse
between waves, and fixed-order reductions produce `dKV` and `d_sink`. Both
specializations keep the public workspace capacity of 128 FP32 dKV planes.

Other deterministic envelopes with H16/H32/H64/H96/H128 use the bounded-wave
M64 implementation. Ordinary extents select 32 dKV shards for
`total_S_q <= 128`, 64 for `129..256`, and 128 for larger query batches.
Queries run in same-stream waves with one CTA per shard; CTA lane `i` is the
sole writer of FP32 dKV shard `i` in each wave. H16/H32 use a masked M64 head
tile. H96/H128 split each query wave into ordered M64 head-block launches,
preserving single-writer ownership without multiplying the number of shards.
Kernel launch ordering serializes both head blocks and shard reuse across
waves. The 32-shard specialization converts with one fixed-order reduction;
the 64- and 128-shard specializations first fold groups of eight and then
combine those groups in fixed order.

If the selected bounded-wave layout would exceed 16 GiB, the generic M64 plan
keeps each query wave at 128 CTAs and assigns one FP32 dKV plane to each
cluster. Queries below 8192 rows prefer sixteen eight-CTA clusters; larger
queries prefer thirty-two four-CTA clusters for additional reducer parallelism.
If that preferred layout's complete FP32-plane and packed-mask allocation would
exceed 32 GiB, the plan selects an eight-plane, sixteen-CTA memory-first relay.
The long-query policy deliberately skips cluster-8: GB200 sweeps at 393K, 512K,
and 768K KV found it slower than cluster-16 while retaining twice as many FP32
planes. A setup kernel builds packed 4-, 8-, 16-, 32-, or 64-bit rank masks for
every `(query wave, head block, KV row)`. Reducer threads wait only for lower cluster
ranks that actually update the same KV row, then publish that row with
GPU-scope release/acquire ordering. The participating reducer-thread CTA
barrier carries the release/acquire causality, so no additional GPU-wide fence
is needed. Rank zero skips the predecessor handoff, the last rank skips the
successor publication, and the final release needs no second rendezvous.
Disjoint sparse rows continue in parallel; the fixed rank order handles both
low- and high-overlap top-k rows without a global semaphore dependency on
non-resident CTAs. The selected 2, 4, 8, 16, or 32 planes are combined directly in
the fixed-order conversion kernel, without an intermediate FP32 prefold.
Duplicate top-k indices within one query row remain outside the deterministic
contract, as in the bounded-wave path. This condition is not checked at
runtime; callers that require bitwise repeatability must provide unique valid
indices within each query's active top-k prefix.

Callers that have profiled their exact SM100 workload may set
`deterministic_relay_cluster_size` to `4`, `8`, `16`, `32`, or `64` to select
that many CTAs per logical relay group instead of using the automatic policy.
The corresponding number of FP32 relay planes is `32`, `16`, `8`, `4`, or
`2`. Because SM100 hardware clusters contain at most 16 CTAs, the logical
32- and 64-CTA groups run as two and four same-stream 16-CTA phases,
respectively. Each kernel boundary completes the preceding physical phase
before the next ranks reuse the same plane, avoiding cross-cluster residency
dependencies. Cluster-64 uses a 64-bit packed row mask and is intended as an
explicit emergency memory-first choice; the automatic policy never selects
it because its lower per-phase parallelism regresses profiled workloads. This
is a plan-time specialization: it is part of the compile/cache key, fixes the workspace size,
and remains unchanged during `execute()` and CUDA Graph replay. The default
`None` preserves automatic selection. Requests on non-deterministic plans,
non-generic backends, or shapes that do not require the large-context relay are
rejected rather than silently ignored. An explicit choice may exceed the
automatic policy's 32 GiB memory-first budget, so callers should always allocate
the exact value returned by `scratch_workspace_bytes()`.

For the ordinary policy, additional dKV workspace is
`selected_shards * K8 * D8 * sizeof(float)`, where
`K8 = round_up(total_S_kv, 8)` and `D8 = round_up(D, 8)`. The cluster relay
uses `relay_planes * (K8 + mask_rows) * D8 * sizeof(float)`, where
`relay_planes = 128 / relay_width`. The packed mask uses a 32-bit word for
relay widths up to 32 and a 64-bit word for relay width 64. With
`mask_word_bits` equal to 32 or 64, its FP32 storage rows are
`mask_rows = ceil(ceil(total_S_q / 128) * ceil(H / 64) *
ceil(K8 / (mask_word_bits / relay_width)) * (mask_word_bits / 32) / D8)`.
One CTA per head reduces `d_sink`. Use `scratch_workspace_bytes()` as the
authoritative full scratch size; a larger reusable workspace remains valid.
Treat this as a reproducibility requirement rather than a performance-tuning
knob: keep the default `False` when bitwise run-to-run stability is not needed.

On GB200 with BF16, `total_S_q=16384`, `top_k=2048`, `H=64`, `D_qk=576`, and
`D_v=512`, the memory-first cluster-16 route reduces full scratch from
288.008 GiB to 20.008 GiB at `total_S_kv=1048576`. The upstream allocation
does not fit on the 185.0 GiB test GPU. At `total_S_kv=524288`, where both
implementations fit, scratch falls from 144.008 GiB to 10.008 GiB and warmed
`execute()` latency changes from 99.973 ms to 98.999 ms.

At `total_S_kv=1048576` with CP64 (`total_S_q=16384` per launch), BF16,
top-k 2048, D576/Dv512, and contiguous inputs, the official upstream baseline
and this change require:

| Heads | Upstream scratch | This change scratch | Scratch reduction |
|---:|---:|---:|---:|
| 16 | 288.002 GiB | 20.002 GiB | 268.000 GiB (93.1%) |
| 32 | 288.004 GiB | 20.004 GiB | 268.000 GiB (93.1%) |
| 64 | 288.008 GiB | 20.008 GiB | 268.000 GiB (93.1%) |

The upstream 128-plane baseline does not fit in the test system's 185.0 GiB
usable memory, so its 1M-KV latency cannot be measured. The following direct
A/B covers every deterministic dispatch selected by the adaptive policy, plus
the unchanged H128/D576 two-CTA control. All rows use BF16, D576/Dv512,
top-k 2048, and contiguous inputs; H is 64 except for the H128 control.

| Dispatch | Q | KV | Upstream scratch | This change scratch | Scratch change | Upstream latency | This change latency | Latency change |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary 32-plane | 128 | 32768 | 2.250 GiB | 2.250 GiB | 0.0% | 1.737 ms | 1.737 ms | +0.01% |
| ordinary 64-plane | 256 | 32768 | 4.500 GiB | 4.500 GiB | 0.0% | 2.845 ms | 2.844 ms | -0.03% |
| ordinary 128-plane | 16384 | 32768 | 9.008 GiB | 9.008 GiB | 0.0% | 38.566 ms | 38.551 ms | -0.04% |
| cluster-8 / 16-plane | 4096 | 65536 | 18.002 GiB | 2.283 GiB | -87.3% | 16.967 ms | 23.618 ms | +39.2% |
| cluster-4 / 32-plane | 16384 | 131072 | 36.008 GiB | 9.258 GiB | -74.3% | 49.858 ms | 57.753 ms | +15.8% |
| cluster-16 / 8-plane | 16384 | 524288 | 144.008 GiB | 10.008 GiB | -93.1% | 99.973 ms | 98.999 ms | -1.0% |
| H128/D576 two-CTA | 16384 | 32768 | 6.766 GiB | 6.766 GiB | 0.0% | 58.482 ms | 58.651 ms | +0.3% |

Latency values are medians of three alternating-order A/B rounds, each with
three warm-ups and 20 timed, allocation-free `execute()` calls. The unchanged
ordinary and two-CTA routes stay within 0.3%. Cluster-8 and cluster-4 trade
39.2% and 15.8% latency, respectively, for substantial workspace reduction;
at 512K KV, cluster-16 is 1.0% faster than upstream while using 93.1% less
scratch.

The follow-up relay scheduling pass was measured against merged commit
`1dea4471a6e6c05e29d3bf281281fd156d345a84` on the same SM100 environment with
PyTorch 2.14.1+cu130, CuTe DSL 4.8.1, cuDNN 9.24.0, BF16 H64, top-k 2048,
five warm-ups, and 40 allocation-free calls. The automatic policy preserves
the conservative eight-CTA layout below Q=8K because an earlier cluster-4
crossover did not generalize across SM100 devices.

| Dqk | Q | KV | Merged latency | Optimized latency | Speedup | Merged scratch | Optimized scratch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 576 | 1024 | 65536 | 6.957 ms | 4.466 ms | 1.56x | 2.258 GiB | 2.258 GiB |
| 576 | 8192 | 131072 | 31.677 ms | 24.142 ms | 1.31x | 9.129 GiB | 9.129 GiB |
| 576 | 16384 | 262144 | 64.390 ms | 48.320 ms | 1.33x | 18.508 GiB | 18.508 GiB |
| 576 | 16384 | 524288 | 101.409 ms | 64.426 ms | 1.57x | 10.008 GiB | 10.008 GiB |
| 512 | 8192 | 131072 | 29.207 ms | 21.055 ms | 1.39x | 8.129 GiB | 8.129 GiB |
| 512 | 16384 | 262144 | 60.060 ms | 42.305 ms | 1.42x | 16.508 GiB | 16.508 GiB |
| 512 | 16384 | 524288 | 96.221 ms | 60.170 ms | 1.60x | 9.008 GiB | 9.008 GiB |

For H64, a three-round, 20-call, reversed-order A/B measured prepared-plan
eager execution at 104.579 ms and CUDA Graph replay at 104.225 ms (0.997x).
Capture completed with PyTorch synchronization-debug error mode enabled. The
cluster-16 regression also passed 100 repeated bitwise executions, graph
capture/replay with poisoned outputs and workspace, and changed device-side
`topk_length` values. Compilation and allocation remain plan-time operations;
capture uses caller-owned outputs and workspace, and replay requires the same
declared tensor shapes and storage addresses while their contents may change.

`SparseAttentionBackward.scratch_workspace_bytes()` reports the full scratch
requirement on every backend: the SM100 FP32 statistics and dKV-accumulator
planes, and on SM90 the FP32 dPsum and log2-scaled LSE vectors plus the dKV
accumulator. The ordinary SM90 dKV term is
`align128(round64(total_S_kv) * round32(D) * 4)` bytes; deterministic SM90 uses
the selected relay term above. Both add
`2 * align128(round64(total_S_q) * H * 4)` bytes of statistics. Pass a contiguous CUDA
`uint8` tensor of at least this size to `execute(..., workspace=workspace)` and
reuse it across calls; the launch sequence re-initializes the accumulators on
every execution (in-kernel on SM100, and with one stream-ordered memset for the
SM90 dKV accumulator and for `d_sink` on the routes that accumulate it
atomically). `execute(q, kv, out, dout, lse, attn_sink, topk_idxs, dq, dkv,
..., d_sink=...)` requires caller-provided `dq`, `dkv`, and the keyword-only
`d_sink` on every backend and never allocates or copies during execution.
Every SM100 plan compiles its selected ordinary, deterministic, two-CTA, or
adaptive-pair artifact in `compile()` from storage-free tensor metadata, so
its first `execute()` performs no CuTe JIT and may be captured directly. The
SM90 implementation retains its concrete-tensor compile caches and compiles on
its first execution. The high-level wrapper allocates the outputs and the
scratch on the launch stream when they are omitted. Inputs, outputs, and the
live workspace must not alias; concurrent executions need distinct output and
workspace storage.

- **Outputs** — tuple `(dq, dkv, d_sink)`
- **Constraints** — SM90 or Blackwell SM100/SM103; SM90 supports flat MQA tensors with `head_dim ∈ {512, 576}`

```python
result = DSA.sparse_attention_backward_wrapper(
    q, kv, out, dout, lse, attn_sink, topk_idxs,
    softmax_scale=1.0 / math.sqrt(D),
    topk_length=topk_length,
    deterministic=True,  # optional; SM90/SM100 H16/H32/H64/H96/H128
    deterministic_relay_cluster_size=None,  # optional: force 4, 8, 16, 32, or 64 CTAs/group
    q_cluster_mode="off",  # optional: "adaptive_pair" for SM100 H16/H32 D576
)
dq, dkv, d_sink = result["dq"], result["dkv"], result["d_sink"]
```

### 3. Indexer Forward (score-only)

Computes dense indexer scores:
``S[b, q, k] = sum_h ReLU(Q_h · K_h^T) · W_h`` with a ratio-causal mask.
For local query row `q_local`, valid KV columns satisfy
`k_local < clamp((q_causal_offsets[b] + q_local + 1) // ratio, 0, seqlen_k_b)`.
When `q_causal_offsets` is omitted, all offsets are zero.

`q_causal_offsets[b]` is the global uncompressed token index corresponding to
local `q[0]` for batch or THD segment `b`. It is not the packed storage offset
from `cu_seqlens_q`: `cu_seqlens_q` locates where a local Q segment is stored,
while `q_causal_offsets` locates that segment in the global causal timeline.
The K columns are assumed to be a compressed-KV prefix starting at global
compressed column 0.

- **Inputs**
  - `q`: `(B, S_q, H_q, D)` BF16, or the architecture-specific FP8 or FP4
    format described below (packed FP4 stores `D // 2` per row).
  - `k`: `(B, S_k, H_kv, D)` BF16, or the architecture-specific FP8 or FP4
    format described below.
  - `w`: `(B, S_q, H_q)` BF16 or FP32 with BF16 Q/K, on SM90 and SM100.
    FP32 head weights retain their precision through score generation, without
    changing the Q/K dtype; FP32 W requires unit stride in its last dimension.
    Unsupported strides are rejected instead of copied. The SM90 FP8 path also
    accepts FP32 when weights have already been pre-scaled by
    `q_scale * sm_scale`; SM100 MXFP8 and MXFP4 require BF16 weights.
  - `q_causal_offsets` (optional): CUDA INT32 tensor with one entry per
    batch/THD segment, on the same device as `q`.
- **Output** — `scores`: `(B, S_q, S_k)` FP32. On SM100 this is the
  `[..., :S_k]` view over a `(B, S_q, ceil4(S_k))` (THD:
  `(total_q, ceil4(max_seqlen_k))`) allocation: the kernel binds `out` through
  a 16-byte-aligned layout, so the fp32 row stride must be a multiple of 4
  elements and at least `ceil4(S_k)`. When `S_k % 4 != 0` the returned tensor
  is therefore a strided view, not a fresh contiguous copy. A caller-provided
  `out` must be such a view (`ValueError` otherwise); nothing is staged or
  copied back. `IndexerForward` takes the contiguous padded
  `(B, S_q, S_k_padded)` buffer both at construction and in `execute()`, binds
  `out[..., :S_k]` directly, and never writes columns `[S_k, S_k_padded)`.
- **Strided inputs** — `IndexerForward.check_support()` declines `q`/`k`/`w`
  whose innermost stride is not 1 with `NotImplementedError` (the kernel
  addresses them natively; nothing is repacked), and `execute()` raises
  `ValueError` for such live tensors. `indexer_forward_wrapper` and
  `indexer_forward_top_k_wrapper` make strided inputs contiguous on the launch
  stream as a torch-op convenience, at the cost of one copy kernel per strided
  tensor.
- **Scope** — FP32 weights are supported by Indexer Forward and Combined
  Indexer Forward + Top-K. The separate indexer score-recompute and backward
  APIs still require BF16 weights.
- **Precision paths** — selected by `precision` on `indexer_forward_wrapper`
  and `indexer_forward_top_k_wrapper`; the `IndexerForward` class is
  BF16-only.
  - SM90 `precision="fp8"`: Q/K use E4M3 and `q_scale`/`k_scale` are FP32
    descales with one value per token/head. Set `return_lse=True` (or provide
    `lse_out`) to compute LSE in the same kernel invocation.
  - SM100 `precision="mxfp8"`: Q/K use E4M3 with block-scaled, packed E8M0
    scale tensors; `sf_vec_size` is currently fixed at 32 and
    `qhead_per_kv_head ∈ {4, 8, 16, 32, 64}` (the tile is always 128 packed
    rows -- the scale atom -- so a 4-head group packs 32 query tokens per
    tile; all-ones scale blobs make it a plain E4M3 x E4M3 scorer).
    THD inputs additionally require
    `cu_seqlens_q_scale_padded`/`cu_seqlens_k_scale_padded`: contiguous CUDA
    INT32 prefix tensors of shape `(B + 1,)` on the Q/K device. The interface
    deliberately performs no device-to-host copy to inspect their values.
    The caller guarantees that each device-side prefix starts at zero, is
    monotonic, covers the corresponding logical sequence, satisfies the
    packed-row alignment (each Q span times `qhead_per_kv_head` is a multiple
    of 128 rows; each K span is a multiple of 128 tokens), and stays within
    the packed scale storage.
  - SM100 `precision="mxfp4"`: Q/K are `torch.float4_e2m1fn_x2`, two E2M1
    values per byte with element `2i` in the low nibble, so their last dim is
    `D // 2` (64); a packed `uint8` buffer passes zero-copy through
    `.view(torch.float4_e2m1fn_x2)`. `q_scale`/`k_scale` are the MXFP8 E8M0
    scales unchanged: one per 32 head_dim values, so `D // 32` (4) per row
    although the last dim is `D // 2`, in the same packed layout, built
    from logical `(..., D // 32)` scales by the packers in
    `cudnn.deepseek_sparse_attention.utils.sm100.mxfp8_scale_utils`:
    `pack_q_scale_bshd`/`pack_k_scale_bshd` for BSHD, and
    `pack_q_scale_thd`/`pack_k_scale_thd` into a caller-provided `out` with
    prefixes from `make_scale_cu_seqlens_padded` for THD.
    `sf_vec_size` is fixed at 32, and THD inputs take the same
    `cu_seqlens_q_scale_padded`/`cu_seqlens_k_scale_padded` scale-prefix
    contract. Its kernel differs from the MXFP8 one only in the MMA:
    tcgen05 `kind::mxf4`, K = 64 per MMA. Requires a PyTorch build with
    `torch.float4_e2m1fn_x2`; otherwise `precision="mxfp4"` raises
    `NotImplementedError`.
- **Constraints** — `head_dim == 128`. The SM90 direct path supports
  `qhead_per_kv_head ∈ {16, 32, 64}` and currently requires `H_kv == 1`;
  SM100 BF16 dense and combined Top-K paths support
  `qhead_per_kv_head ∈ {4, 8, 16, 32, 64}` (a group packs up to 8 query
  tokens per MMA tile: 4 heads x 8 tokens = 32 columns, ..., 64 heads x 2
  tokens = 128), their MXFP8 and MXFP4 paths the same set at a fixed
  128-row tile (4 heads x 32 tokens, ..., 64 heads x 2 tokens). All currently
  require `H_kv == 1` (MQA). A query may be up to `ratio - 1` tokens longer
  than `ratio * seqlen_k` (its trailing tokens have not completed a compressed
  block and score the complete blocks only); a longer one is refused.

```python
result = DSA.indexer_forward_wrapper(
    q, k, w, ratio=4, q_causal_offsets=q_causal_offsets,
)
scores = result["scores"]
```


---
上一篇：[[cuDNNlatest-FE-07-Csa]]｜索引：[[cuDNN/latest/FrontendOSS/_index|索引]]｜下一篇：[[cuDNNlatest-FE-08-Dsa-P2]]
