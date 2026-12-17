---
title: cuDNN Latest FE-OSS APIs 08 - DeepSeek Sparse Attention (DSA)（第 2/3 部分）
source: https://docs.nvidia.com/cudnn/fe-oss-apis/dsa
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「DeepSeek Sparse Attention (DSA)」（第 2/3 部分）（FE-OSS APIs）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/FrontendOSS
tags:
  - cuDNN
  - nvidia
  - GPU
  - FE-OSS-APIs
  - latest
---

# 8. DeepSeek Sparse Attention (DSA)（第 2/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/fe-oss-apis/dsa>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 這些 kernel 針對 Blackwell（SM100／SM103／SM120）；指令集背景見 [[PTX/_index|PTX ISA 索引]]。

### 4. Combined Indexer Forward + Top-K

`DSA.indexer_forward_top_k_wrapper` provides a one-call alternative to the
two-call dense `indexer_forward_wrapper` + `indexer_top_k_wrapper` sequence
when compact score generation is desired. It returns aligned `indices` INT32
and `logits` FP32, plus `softmax` FP32 by default, without materializing dense
scores. Pass
`return_softmax=False` to omit `softmax`. BSHD output shape is
`(B, S_q, top_k)`; THD output shape is `(total_q, top_k)`. Padded slots are
`-1`/`-inf`. The selected set is Top-K, but its slot order is not guaranteed to
be descending. Set `deterministic=True` to break exact-value ties at the K-th
boundary toward the smallest local KV indices, making the selected set
reproducible across launches. This does not sort the output slots; the default
`False` path retains the faster scheduling-dependent tie-break.

The combined compressed path is SM100-only. Both BSHD and THD support
BF16 Q/K with BF16 or FP32 weights, and MXFP8 or MXFP4 Q/K with BF16 weights.
`topk_indices_global=True` is the default. Optional caller-owned
candidate/output/softmax/LSE buffers avoid per-call allocations; size the
candidate buffer with `compress_topk_cand_buffer_size` for BSHD or
`compress_topk_cand_buffer_size_thd` for THD. LSE is supported for BSHD and THD
with BF16, MXFP8, and MXFP4. Explicit microbatching is BF16 BSHD-only and cannot
be combined with LSE or explicit `q_causal_offsets`. BSHD with explicit
`q_causal_offsets` currently computes its per-batch candidate offsets eagerly
and is not CUDA-graph-capturable; THD capture requires the caller-provided
offsets and buffers returned by `compress_topk_cand_buffer_size_thd`. Compact
addressing requires `0 <= q_causal_offsets[b]`; rows extending beyond the KV
prefix are clamped to `seqlen_k_b`. THD MXFP8 and MXFP4 use the same
caller-guaranteed device-side scale-prefix contract described in §3; the
interface does not validate prefix values with a device-to-host copy.

Leave `microbatch_rows=-1` to use the BSHD long-sequence memory policy; it
enables windowing only for compatible BF16 shapes. Pass `0` to force one
launch, or a positive value only when deliberately controlling the scratch
footprint. Size the buffer with the launch's `microbatch_rows` and
`precision`: `compress_topk_cand_buffer_size` sizes MXFP8 and MXFP4 launches,
which never microbatch, for one full launch.

Global versus local ids is primarily an interoperability and allocation
choice, not an Indexer Backward tuning choice. Keep the default global ids
when a downstream consumer requires flat KV ids. If every consumer accepts
local ids, prefer `topk_indices_global=False`. Avoiding the local-to-global
conversion can slightly improve wrapper performance, particularly for short
sequences. Local ids also avoid conversion temporaries and enable a
strictly zero-extra-allocation captured path when all documented buffers are
supplied. The global-id conversion is CUDA-graph-safe; during capture, its
temporaries are recorded in the graph's private pool. Include any downstream
conversion when comparing end-to-end performance.

```python
cand_floats = DSA.compress_topk_cand_buffer_size(
    B, S_q, S_k, ratio=4, return_lse=True,
    precision="bf16",  # must match the launch
)
cand = torch.empty(cand_floats, dtype=torch.float32, device=q.device)

result = DSA.indexer_forward_top_k_wrapper(
    q, k, w, top_k=512,
    ratio=4,
    cand_buffer=cand,
    return_lse=True,
)
topk_indices, topk_logits = result["indices"], result["logits"]
predict = result["softmax"]
lse = result["lse"]
```

### 5. Indexer Top-K

Radix top-K kernel for selecting candidate KV indices from indexer scores,
with variable per-row effective length.

- **Inputs**
  - `input_values`: `(n_rows, num_cols)` FP32/FP16/BF16
  - `seq_lens`: `(batch_size,)` INT32 (per-batch effective column count)
- **Outputs** — tuple `(indices, values)` (values is `None` when
  `return_val=False`). Use `return_val=False` when only the indices are
  consumed, so no values output buffer is allocated or written.
- **Tie policy** — `tie_break=0` (default) permits arbitrary cutoff ties;
  `1` prefers smaller source-column indices and `2` prefers larger indices.
  The selected set follows this policy. When `deterministic=False`, output
  order remains unspecified.
  Ties use equal radix keys: `+0` ranks before `-0`, as in the existing kernel;
  NaN ordering is unspecified. The policy applies only to this standalone API.
- **Deterministic mode** — `deterministic=True` makes the selected set and
  output slots repeatable. With the default `tie_break=0`, smaller source
  indices win a cutoff tie. The returned local indices are canonicalized in
  ascending order, carrying values with them. Selection and canonicalization
  are fused into this CuTe DSL kernel rather than launching a separate finalize
  kernel.
- **Cost** — nonzero tie policies scan source columns inside the selection
  kernel only when equal cutoff keys compete for the remaining slots. The
  scan stops once enough ties are found. Deterministic mode additionally sorts
  the selected indices in CTA shared memory. The compiled specialization
  chooses between an index-bitmap scan and an in-place bitonic sort according
  to the target architecture and shape; on SM100, `top_k < 256` uses bitonic
  ordering directly. Neither path adds a kernel, device allocation, or host
  synchronization; the default specialization retains the existing selection
  path.
- **Constraints** — SM90+, `0 < top_k ≤ 2048`, nonzero row/column/batch
  extents, and `next_n > 0`. `seq_lens` is contiguous INT32 on the input CUDA
  device, and every entry must be in `[0, num_cols]`; the device-resident
  values are not copied to the host for validation. On SM120,
  `deterministic=True` supports at most 16,384 columns for FP32 and 32,768
  columns for FP16/BF16 because of the 99 KiB per-block shared-memory limit;
  `check_support()` rejects larger deterministic shapes before compilation.

```python
result = DSA.indexer_top_k_wrapper(
    scores.reshape(-1, scores.shape[-1]),
    seq_lens,
    top_k=512,
    deterministic=True,
)
indices, values = result["indices"], result["values"]
```

`IndexerTopK` owns no device memory. `execute(input_values, seq_lens,
out_indices, out_values=None, current_stream=None, workspace=None)` writes into
caller-owned outputs: `out_indices` is `(n_rows, top_k)` INT32 and `out_values`
is `(n_rows, top_k)` in the input dtype, both contiguous and on `input_values`'
device. `out_values` is required when the object was built with
`return_val=True` and must be `None` otherwise. The radix scratch is carved from
`workspace`, a CUDA `uint8` tensor of at least `scratch_workspace_bytes()` bytes
(`n_rows * (2 for FP32, else 1) * num_cols * 4`, rounded up to 128) that is
32-byte aligned; an absent or undersized workspace raises before launch.
The writable `out_indices`, optional `out_values`, and carved scratch byte
ranges must not overlap one another or the read-only inputs. Disjoint views of
the same backing allocation are valid. The class API also requires a 32-byte
aligned input base; the eager wrapper copies a contiguous storage-offset view
when needed to satisfy this alignment.
`compile()` builds the kernel from fake tensors and allocates nothing.
`indexer_top_k_wrapper` allocates the outputs and the workspace per call on the
launch stream. Rows the `next_n` stagger leaves empty are canonicalized to
`-1` indices and `-inf` values.

#### Compact vs. non-compact sparse indices

Providing `topk_length` declares a compact input layout for Sparse Attention
Backward and the sparse score-recompute kernels: in each row, the first
`topk_length[row]` slots must contain valid ids and every later slot must be
filled with `-1`. The padding value is required even when `topk_length` is
provided, because the SM100 attention score-recompute wrapper may select a
non-compact kernel that identifies invalid slots by their index values. Use
`compactify_wrapper` first when invalid entries are interspersed. A 3-D input
is returned flattened as `(B * S_q, topk)` with a `(B * S_q,)` length tensor;
reshape both when a BSHD score-recompute wrapper expects batched shapes. The
operation preserves the input id convention; it does not convert local ids to
global ids.

There is no universal faster representation. Compact execution can skip
sparse tiles when valid prefixes are substantially shorter than the physical
top-k width, while non-compact execution can benefit from static loop bounds
when rows are nearly full. The SM100 sparse attention score-recompute wrapper
uses separately tuned tile policies and can internally select its non-compact
path when that has better code generation. If conversion is required solely
for performance, benchmark the entire `compactify_wrapper` + consumer sequence
for the target length distribution. Indexer Backward has no `topk_length`
argument and always processes its fixed slot width; its score tensors and ids
must remain aligned slot-for-slot.

For BF16 workloads with causal sparse indices, the following are useful
starting points; the best choice still depends on the shape and valid-length
distribution:

- On SM100, prefer trying the non-compact path for Sparse Attention Score
  Recompute when optimizing this consumer in isolation; it can be slightly
  faster. For Sparse Indexer Score Recompute, preserve the producer's
  representation, since the performance difference is generally small.
- On SM90, prefer compact inputs for both sparse score-recompute kernels when
  the valid-prefix length is already available; compact execution can be
  slightly faster.
- For Sparse Attention Backward on either architecture, prefer compact inputs
  when the valid-prefix length is already available. The benefit may be small
  when most rows are full.

Retain local ids when the producer and every downstream consumer accept them.
If `compactify_wrapper` or an id conversion must be added, time that operation
together with the consumer before choosing a representation.

### 6. Sparse Indexer Score Recompute

Computes softmax over top-K entries of the indexer score:
``predict[b, q, i] = softmax_i(sum_h ReLU(Q_h · K_{topk[i]}^T) · W_h)``.

- **Inputs**: `q_indexer`, `k_indexer`, `weights`, `topk_indices`
  (optional `topk_length`). `topk_indices` are per-batch local KV ids by
  default; pass `topk_indices_global=True` when using ids encoded as
  `batch_idx * S_k + local_idx`.
- **Output** — `predict`: `(B, S_q, topk)` FP32.
- **Layout contract (class vs wrapper)** — `SparseIndexerScoreRecompute.execute()`
  takes `out` as a required, contiguous FP32 tensor matching `sample_out`;
  `q_indexer` / `k_indexer` / `weights` need a unit innermost stride and
  `topk_indices` / `topk_length` must be contiguous int32. `check_support()`
  declines anything else with `NotImplementedError` naming the tensor and its
  strides, and `execute()` re-validates the live tensors with `ValueError`;
  nothing is copied, cast, or allocated on the execute path. The wrapper keeps
  the convenience: it copies strided inputs contiguous, casts the index tensors
  to int32, and allocates `out` when omitted, all on `stream`.

### 7. Sparse Attn Score Recompute

L1-normalised head-summed softmax over top-K entries:
``target[b, q, i] = sum_h exp(Q_h · K_{topk[i]}^T · scale - LSE_h) / Z``.

- **Inputs**: `q_attn`, `k_attn`, `lse`, `topk_indices`, `softmax_scale`
  (optional `topk_length`). `topk_indices` are per-batch local KV ids by
  default; pass `topk_indices_global=True` when using ids encoded as
  `batch_idx * S_k + local_idx`.
- **Output** — `target`: `(B, S_q, topk)` FP32.
- Note: the wrapper handles the `-log2(e) * lse` preprocessing internally.
- **Layout contract** — as in §6: the class requires a contiguous `out` at
  `execute()`, declines strided `q_attn` / `k_attn` / `lse` and non-contiguous
  or non-int32 `topk_indices` / `topk_length` in `check_support()`, and never
  copies; the wrapper keeps the convenience copies and allocates `out` when
  omitted. On SM100 a plan built without `topk_length` compiles the
  `mTopkLength` operand out entirely (no placeholder tensor).

### 8. Dense Indexer / Dense Attn Score Recompute

Full-KV (no top-K) analogues of §6 and §7. Each returns `{'out', 'denom'}`.
They apply the same ratio-causal mask as Indexer Forward; masked positions are
written as `-inf` and excluded from `denom`. Pass the same `q_causal_offsets` to
all dense score tensors that feed the same loss path.

On SM100, Indexer Forward and Dense Indexer Score Recompute use the same
unified kernel implementation: forward runs it with `compute_lse=False` and
passes `denom=None`, so the LSE slot is compiled out (no placeholder buffer),
while dense indexer score recompute runs it with `compute_lse=True` and a live
`denom`. The shared implementation lives in `score_recompute`;
`indexer_forward` only imports it.
Dense Attention Score Recompute has a separate MXFP8 kernel because its score
and normalization semantics differ from the indexer path.

- **Precision** — on SM100, `dense_indexer_score_recompute_wrapper` takes
  `precision="bf16"`, `"mxfp8"`, or `"mxfp4"` with the Q/K and scale
  contract of Indexer Forward (§3); its block-scaled precisions require
  `qhead_per_kv_head ∈ {32, 64}`. `dense_attn_score_recompute_wrapper` takes
  `"bf16"` or `"mxfp8"` and rejects `"mxfp4"`. The
  `DenseIndexerScoreRecompute` and `DenseAttnScoreRecompute` classes, and
  SM90, are BF16-only.
- **Layouts** — BSHD on SM90 and SM100+. THD packed (`cu_seqlens_q`/`cu_seqlens_k`
  with `q`: `(total_q, H_q, D)`, `out`: `(total_q, max_seqlen_k)`) on SM100+ only:
  SM90 declines THD in `check_support()` with `NotImplementedError` because its
  kernel is BSHD-native and serving THD would need a host copy of `cu_seqlens`
  per call.
- **THD launch envelope** — `DenseIndexerScoreRecompute` / `DenseAttnScoreRecompute`
  take `max_seqlen_q` and `max_seqlen_k` as plan-time ints in `__init__`:
  `max_seqlen_q` is required and `max_seqlen_k` defaults to (and must equal)
  `sample_out.shape[1]`. `execute()` never derives them from `cu_seqlens`, and
  caller-passed values must match the plan's. The wrappers derive them from
  `cu_seqlens` when omitted, at the cost of one blocking device-to-host read per
  call (not CUDA-graph capturable); pass both.
- **Layout contract (class vs wrapper)** — `execute()` takes `out` and
  `denom_out` as required, contiguous FP32 tensors matching the samples;
  `q` / `k` / `weights` (or `lse`) need a unit innermost stride, and
  `cu_seqlens_q` / `cu_seqlens_k` / `q_causal_offsets` must be contiguous 1-D
  int32. `check_support()` declines strided samples with `NotImplementedError`
  naming the tensor and its strides; `execute()` re-validates the live tensors
  with `ValueError`. Nothing is copied, cast, or allocated on the execute path
  (the SM90 kernel's per-head `(B,S,H)->(B,H,S)` operand transpose is the one
  remaining copy, tracked as a deferred kernel change). The wrappers keep the
  convenience: strided inputs are copied contiguous, `cu_seqlens_*` are cast to
  int32, and `out` / `denom_out` are allocated when omitted, all on `stream`.

### 9. Indexer Backward

Three-stage sparse top-K pipeline that produces the training gradients for the
indexer tower:

1. `ScoreGradSm90` / `ScoreGradSm100` (kernel 1) — in-place score-grad precompute
   that overwrites `attn_score` (target) and reads `index_score` (predict)
   without modifying it.
2. `IndexerBackwardSm90` / `IndexerBackwardSm100` (kernel 2) — three
   warp-specialised GEMMs produce `d_index_q`, `d_weights`, and a
   `dIndexK_f32` accumulator.
3. In ordinary execution, a pure-torch dtype cast (kernel 3) converts
   `dIndexK_f32` to a BF16 output. Deterministic execution instead uses the
   fixed-order reduction below to write the requested output dtype directly.

With `deterministic=True` on SM90, SM100 or SM103, kernel 2 uses fixed
producer-plane ownership and accumulates dK into private FP32 workspace. The compile-time
`deterministic_dk_planes` specialization selects 96, 128, or 148 producer
planes (default 96). One CuTe DSL reduction kernel folds the planes in fixed
CTA order, converting only once to the requested `d_index_k` dtype. The dQ
and dW stores remain single-writer.

The plan owns no device memory. For non-deterministic execution, an fp32
`d_index_k` is the accumulator itself (zeroed on the launch stream inside
`execute`); a BF16 `d_index_k` accumulates into a `B * S_k * D` fp32 view carved
from the caller's workspace. `IndexerBackward.scratch_workspace_bytes()` reports
that ordinary scratch size (0 for fp32 `d_index_k` on the default backend).
`execute(..., workspace=)` takes the uint8 buffer on `index_q.device`, and a
missing or undersized buffer raises `ValueError` before `attn_score` is touched.
`indexer_backward_wrapper` allocates it per call on the launch stream and accepts
the same optional `workspace=` keyword for reuse; executions that share one
buffer must not overlap on the device.

`deterministic=True` requires H64 on SM90 or H32/H64 on either SM100 backend,
`D == 128`, `block_I == 128`, and `topk % 128 == 0` for
`128 <= topk <= 2048`. Each producer CTA owns one plane. SM100 kernels use
fixed grid-stride row ownership; the v2 backend disables dynamic ticket assignment.
SM90 submits bounded waves of at most `deterministic_dk_planes` one-row CTAs
on the same stream. A later wave cannot reuse a plane until the previous wave
completes. Scratch is exactly
`ws_align(deterministic_dk_planes * B * S_k * D * sizeof(float))` for either
backend. It is cleared on the launch stream at every execute, then
reduced once in fixed plane order. The live scratch byte range must not overlap
any input or output; `execute` validates this before clearing the planes, while
allowing disjoint views of the same allocation. A warmed plan with caller-owned
outputs and workspace is CUDA Graph compatible. To capture the convenience
wrapper, warm it first and pass every output plus `workspace=` explicitly;
omitted buffers are allocated per call. A fixed plane count is bitwise
reproducible across runs; changing the plane count changes the FP32
accumulation grouping, so results from two plane counts are not required to be
bitwise identical. As with the existing deterministic sparse-attention
backward, valid IDs in a semantic top-k row are expected to be distinct.

**The TileLang fallback present in the upstream repo is dropped here
(CuTe-DSL only).** If the CuTe-DSL path fails the wrapper raises
`RuntimeError` rather than silently falling back.

```python
grad_loss = torch.ones((), dtype=torch.float32, device=index_q.device)
result = DSA.indexer_backward_wrapper(
    index_q, weights, index_k,
    attn_score, index_score, topk_indices,
    grad_loss=grad_loss, sm_scale=1.0, loss_coeff=1.0, block_I=128,
    deterministic=True, deterministic_dk_planes=128,
)
d_index_q, d_weights, d_index_k = (
    result["d_index_q"], result["d_weights"], result["d_index_k"],
)
```

When compressed forward returns its fused `softmax`, backward can skip both
indexer Q@K score recompute and the separate logits softmax. Pass `softmax`
directly as `index_score`; backward treats this buffer as read-only.
`attn_score` must use the same valid-slot mask. Because compressed forward
returns global indices by default, also pass `topk_indices_global=True` unless
forward used `topk_indices_global=False`. The public sparse
`indexer_backward_wrapper` has a
BSHD-shaped interface; BF16 THD tensors can use zero-copy `B=1` views (squeeze
the singleton K head and add a batch dimension) together with global Top-K
indices. FP8, MXFP8, and MXFP4 indexer backward are not currently supported
because the backward wrapper requires BF16 Q/K/W inputs.

For the default SM100 backend, `topk_indices_global` describes the input
encoding; it is not a performance-tuning switch. When Gather4 is available,
local ids are range-checked and converted to flat ids in registers before the
same optimized gather path. Do not add a separate `local_to_global_wrapper`
launch only for Indexer Backward; preserve the producer's id convention and
set `topk_indices_global` to match it.

The default SM100 backend accepts compact H32 `index_q`, `weights`,
`d_index_q`, and `d_weights` tensors directly. TCGEN05 still executes its
minimum M64 tile internally: the upper Q rows and weights are zero-filled, and
the dQ/dW stores are clipped to the logical H32 extent. Callers must not pad
these tensors to H64 or slice H64 outputs. This compact path also applies to
`deterministic=True`: fixed producer ownership changes only the dK destination
and row schedule, while the same H32 input padding and output predicates remain
active. Other sub-M64 head counts remain unsupported; H64 and larger head
counts retain their existing behavior.

On SM90, also prefer preserving the producer's id convention. The performance
difference between local and global ids is generally small, so a separate
conversion solely for Indexer Backward is unlikely to help. Deterministic SM90
uses the same fixed producer-plane ownership and fixed-order reducer described
above. Its stream-ordered bounded waves also form the synchronization boundary:
every one-row CTA in wave N completes before wave N+1 can reuse the same producer
planes, and the fixed reducer runs only after the last wave.

#### SM100-family sparse backward v2 (opt-in)

`backend="sm100_v2"` on `IndexerBackward` / `indexer_backward_wrapper`
selects an alternative kernel-2 (GEMM stage) implementation. `backend` is a
string enum, one of `{"default", "sm100_v2"}` (default `"default"`; an
unknown value raises `ValueError`). The semantics are
**request-or-fail**: outside the envelope below the wrapper raises
`ValueError` (or `RuntimeError` outside SM100/SM103) and never silently falls
back to the default backend.

Start with the default backend when throughput is the goal. Select `sm100_v2` for
its two-term gradient representation, deterministic `d_weights`, or FP32
output contract, not as an automatic performance-tuned alternative; benchmark
the complete wrapper on the target shape when those properties are required.

- **What it computes differently** — weights are upcast to fp32 in-register
  (exact) and the fp32 per-slot gradient matrix is split into a two-term BF16
  expansion (`hi + lo`) before the MMAs, so each individual product in the
  dQ/dK contractions is exact in the fp32 accumulator when it is finite
  there (~675x lower
  gradient-matrix representation error than the default single-BF16 rounding,
  measured as an aggregate over 1e6 random values; individual values gain
  less when their `lo` term is small). `lo` is ~2^-9 of `hi`, so it starts to
  underflow for gradient-matrix magnitudes below ~1e-35 (measured 518x at
  1e-35, 63x at 1e-36, and no advantage left at 1e-38), and the FP32->BF16
  conversion is non-saturating, so a magnitude at or above BF16's
  round-to-nearest overflow threshold (`2^128 - 2^119` ~= 3.3962e38, itself
  above BF16's 3.3895e38 maximum) becomes an infinity in `hi` and the opposite
  infinity in `lo`, which sum to NaN rather than being clamped. `d_weights` is
  reduced deterministically — `d_weights` and `d_index_q` are bitwise
  run-to-run stable. Ordinarily, `d_index_k` stays in the same fp32-atomic
  summation-order class as the default backend; `deterministic=True` routes
  those atomics into fixed-owner planes and folds them in a fixed order,
  making all three gradients bitwise reproducible.
- **Output dtype selects output precision** — `d_weights` and `d_index_k`
  accept FP32 buffers, which receive the fp32 accumulators directly; **the
  headline accuracy gains require caller-supplied FP32 buffers.** The default
  wrapper-allocated outputs keep the input dtypes (BF16), which rounds the
  extra accuracy back to the BF16 representation floor (~1.7e-3 relative).
  FP32 `d_index_k` is zeroed internally (no caller pre-zero contract).
  `d_index_q` is always BF16.
- **Envelope** (validated by `check_support` when a plan is created, and
  re-validated against the real tensors on every execute -- cache hits
  included -- before any buffer is mutated) —
  SM100 (10, 0) or SM103 (10, 3); `H == 64`, `D == 128`, `block_I == 128`;
  `topk % 128 == 0` with `128 <= topk <= 2048`; `sm_scale > 0`; contiguous
  same-device tensors; `attn_score`/`index_score`/`topk_indices` shaped
  `(B, S_q, topk)`. `sm_scale` folds into the gradient in kernel 2 while the
  relu gate reads the *unscaled* score, which is equivalent for any positive
  scale except at the underflow-to-zero boundary: for a slot whose scaled
  score `sm_scale * S` rounds to zero the default backend drops the slot and
  this backend keeps it, and because the gate is a step function that slot's
  full dQ/dK contribution (`g' * w`, not scaled by `S`) is what differs. The
  default backend's multiply preserves subnormals, so reaching it takes an
  exact `sm_scale * S` below `2^-150` (~7.0e-46).
- **Scratch / workspace behavior** — `attn_score` is consumed in place and left
  holding kernel 1's `grad_signal`, while `index_score` is read-only and
  preserved. `sm_scale` folds inside kernel 2 without touching either buffer.
  The plan owns no workspace: `scratch_workspace_bytes()` is
  `ws_align(8)` for the dynamic-ticket counter plus, for a BF16 `d_index_k`,
  the `B * S_k * D` fp32 accumulator (2 MiB = 2,097,152 bytes at B=1,
  S_k=4096, D=128, growing with `S_k`); both are carved from the buffer passed
  to `execute(..., workspace=)` — counter first — and zeroed on the launch
  stream at every execute, so a buffer another engine used in between is
  fine. The wrapper allocates the workspace per call on the launch stream
  unless you pass `workspace=`, and still allocates any output buffer you do
  not pass in.
  With `deterministic=True`, the dense accumulator and counter region are
  replaced by `deterministic_dk_planes` FP32 planes regardless of the output
  dtype; the accepted compile-time values are 96, 128, and 148, and
  deterministic row ownership does not draw tickets.
- **Concurrency** — executions that share one workspace buffer must not
  overlap on the device (ordinary launches would interleave ticket draws;
  deterministic launches would race on the same dK planes); a plan is bound
  to no device and no stream, and
  the workspace must live on `index_q.device` (rejected before `attn_score`
  is overwritten otherwise). The wrapper's per-call workspace makes its calls
  independent; it additionally keys its plan cache on the CUDA device and on
  the **resolved** stream (`stream` when given, otherwise
  `torch.cuda.current_stream()` at call time), so one cached plan's executes
  are stream-ordered. `cudaStreamPerThread` is rejected; use a concrete
  stream for each host thread. Users driving `IndexerBackward`
  objects directly may share one object across streams and devices as long
  as each in-flight execute has its own workspace.
- **Local top-k ids** (`topk_indices_global=False`) are masked against the
  per-batch `S_k` before the batch offset is applied, in-kernel: ids `< 0` or
  `>= S_k` contribute nothing and can never alias a neighbouring batch.

```python
# fp32 output buffers unlock the full accuracy gain
d_weights = torch.empty(B, S_q, H, dtype=torch.float32, device="cuda")
d_index_k = torch.empty(B, S_k, D, dtype=torch.float32, device="cuda")
result = DSA.indexer_backward_wrapper(
    index_q, weights, index_k,
    attn_score, index_score, topk_indices,
    grad_loss=grad_loss, sm_scale=1.0, loss_coeff=1.0, block_I=128,
    backend="sm100_v2",
    d_weights=d_weights, d_index_k=d_index_k,
)
```


---
上一篇：[[cuDNNlatest-FE-08-Dsa]]｜索引：[[cuDNN/latest/FrontendOSS/_index|索引]]｜下一篇：[[cuDNNlatest-FE-08-Dsa-P3]]
