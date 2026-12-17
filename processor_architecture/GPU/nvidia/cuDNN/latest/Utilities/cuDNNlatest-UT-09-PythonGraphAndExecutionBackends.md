---
title: cuDNN Latest Utilities 09 - Python-native cudnn.pygraph and pluggable execution backends（第 1/3 部分）
source: https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Python-native cudnn.pygraph and pluggable execution backends」（第 1/3 部分）（Utilities）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Utilities
tags:
  - cuDNN
  - nvidia
  - GPU
  - Utilities
  - latest
---

# 9. Python-native cudnn.pygraph and pluggable execution backends（第 1/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 相關：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]（CUDA Graphs 等執行模型）。

> Execute-time shape overrides (`override_uids` / `override_shapes` / `override_strides`) are passed directly to native backend plans. Python engines whose compiled plan has `takes_variant_pack=True` receive the normalized override geometry in their `VariantPack`; legacy map-based Python engines reject these overrides before execution. Each engine determines which geometries it supports. See [Execute-Time Shape Overrides](/cudnn/operations/Attention#execute-time-shape-overrides).

## What this is

`cudnn.pygraph` is a Python-native graph class: graph structure (nodes,
tensors, op parameters) lives in Python with full introspection, and execution
dispatches over python DSL engines and the cuDNN C++ backend alike. The C++
graph builder is internal (`cudnn._pybind_module.backend_graph`) and is reached
exclusively through lowering.

```text
cudnn.pygraph (Python IR)  →  create_execution_plans()  →  rank  →  ONE ranked plan list
  nodes / tensors / params        (freeze, analyze,         (the graph's    PlanConfig(engine_id,
  fully introspectable            query the backend)         family)        knobs) — python engines
                                                                            AND backend entries
```

Why: python-DSL engines (CuTe-DSL / cuTile style GEMM and attention fusions)
need to *see* the graph to decide whether and how to run it. Previously that
required monkey-patching the pybind class and recording calls; now the graph
is natively introspectable and an engine is one file implementing
`BaseEngine`.

**"Pluggable" means the library ships a table, not that callers hand engines
over at runtime.** There is no registration call: `engines/manifest.py` is the
only way a python engine exists. An engine handed over at runtime could not be
ranked anyway — it declares no `Capabilities`, so nothing could enumerate its
configs or place it against the backend.

### The dispatch tree

```text
create_execution_plans([heur_mode.A, ...])                    _pygraph.py
│
├─ validate()                    family declares a validator AND a python engine is
│                                a candidate → native semantic validation (no lowering);
│                                otherwise lowers + freezes any graph the backend CAN lower
├─ _finalize_backend_layout()    backend layout inference lands, or records a decline
├─ _freeze()                     whole public surface sealed
├─ _attach_facts()               family_for → resolve_analyzer → ONE parse, hung on the graph
│
└─ heuristics.rank(graph, _candidate_engines(), backend_plan_entries(), modes)
   │                 │                           │
   │                 │                           └─ _create_backend_plans(): one C++
   │                 │                              create_execution_plans PER MODE, spans
   │                 │                              recorded → every entry carries its mode
   │                 │                              (+ the untagged delegating entry)
   │                 └─ manifest.engines_for(graph) — the family's offered slots, nothing else
   │
   ├─ family_for(graph) → resolve_heuristics(family)
   │     declares none → _unranked: accepting engines, then the backend
   │
   └─ _assemble(modes, <family>.recommend(kind, facts, offered), backend_plans)
      │                                    e.g. sdpa/fwd/heuristics.py (propose)
      ├─ A  → per eligible cell: a measured rule (_sm120_tiles) names the config,
      │       runners-up behind it; a cell with one point per axis contributes one
      │       entry. The backend's A block goes where the family's BACKEND marker
      │       sits (sdpa/fwd/placement.py per shard; ours first without a marker).
      ├─ FALLBACK → the config expected to build, + the backend's FALLBACK block
      ├─ OPENSOURCE → our candidates, then the delegating entry (see below)
      └─ dedup by (engine_id, knobs), first position wins

= graph.plans, position for position.  build_plans() walks it.
```

## Architecture

### Graph IR

- `graph_types.Tensor`, `nodes.Node`, `_pygraph.pygraph` — an engine-agnostic
  op DAG. Input/output **port names equal the C++ pybind kwarg names**,
  everywhere.
- Three declarative op mechanisms cover 100% of the C++ op surface:
  `_POINTWISE_TENSOR_ARGS` (54 uniform pointwise ops; `mode` == method name),
  `_STRUCTURED_OPS` (25 ops: norms, reduction, block-scale, MoE, conv,
  structural — one table entry each: ports, attrs, outputs, shape-infer),
  `_CAPTURED_OPS` (6 SDPA variants, ~130 kwargs: generic capture over an
  explicit per-op schema carrying positional order, output-direction kwargs,
  and conditional outputs). `matmul` is explicit for positional ergonomics.

### Backend contract (`engines/`)

- `BaseEngine`: `check_support(graph)` (accept, or decline by raising),
  `build_plan(graph, plan, ctx) → CompiledPlan` (the expensive
  JIT step, once per graph/plan, cached on the graph),
  `CompiledPlan.execute(graph, operands, ExecutionContext)` with explicit
  handle/stream/workspace. Runtime shape/stride overrides are supported by the
  cuDNN backend and compatible `VariantPack` plans. A legacy uid-map plan rejects
  overrides rather than silently ignoring them. Simple eager engines implement
  `execute()` only.

#### Ordered bindings for repeated execution

`graph.execute` accepts either its existing tensor mapping or a tuple/list of
buffers paired with a `tensor_uids` tuple/list. Both forms use the selected plan,
workspace, and handle in the same way for the cuDNN backend and Python engines,
including FROST. There is no additional preparation call:

```python
# Q, K, V, O are graph tensors; q, k, v, out are runtime buffers.
uids = (Q.get_uid(), K.get_uid(), V.get_uid(), O.get_uid())
graph.execute((q, k, v, out), workspace, handle=handle, tensor_uids=uids)
```

UIDs must be distinct integers, with one UID per buffer; their order need not
be sorted. As with mappings, buffers for unused UIDs are ignored, explicit
bindings take precedence over graph-bound inputs, and all required operands
must be supplied. The parameter name `tensor_dict` is retained for existing
keyword callers; it accepts the buffer sequence when `tensor_uids` is present.
`execute_plan_at_index` accepts the same ordered form.

Existing `override_uids`, `override_shapes`, and `override_strides` arguments
also work with ordered bindings. Supply all three together, using the graph's
axis order and element units. Each override UID must name an operand, and
geometry must be supported by the selected plan. This form does not extend an
engine's supported layouts or dynamic-shape envelope.

FE prepares the graph's binding layout internally and reuses the most recent
UID/override metadata by value. Changing a list in place is observed on the
next call. Every execution reads the current buffers and workspace and creates
its own pointer pack; the cache retains no runtime tensors, addresses, or
stream. Buffer descriptions, capacity, and device information remain available
to engine validation. Bare addresses retain the existing caller-responsibility
contract; use real buffer objects when metadata must be validated.

Buffer and workspace lifetimes remain the caller's responsibility through GPU
completion, and through all replays of a captured CUDA graph. Changing a later
call's bindings does not update an already captured graph's addresses.

#### The variant pack is normalized once

`graph.execute()` converts whatever the caller passed — a torch tensor, a
`DeviceView`, any `__dlpack__` / `__cuda_array_interface__` producer, or a bare
device address — into a `VariantPack` at the top, and everything below reads that.
**Do not add a branch on what the caller's object is.** This exists because
there used to be two such branches: the backend path accepted a bare address
(`_native_var_pack`'s `if type(d) is int: return d`) while an engine got the
object untouched and `frost.buffers.probe` refused it. One public call, two
answers, decided by which plan the heuristics happened to pick — which the
caller does not control.

`VariantPack` carries the caller-filled uids ascending and the operands
themselves, held in a C type (`pygraph/variant_pack.cpp`) as one `DLTensor`
each. That type both consumes `__dlpack_c_exchange_api__` — the C function
table a producer publishes on its type, which is how one crossing reads the
whole pack — and implements it, so a kernel reads an operand through the same
fast path it has for a framework tensor. `address` is the pointer array
`_execute_with_raw_ptrs` takes.

The pack's vocabulary distinguishes the position from the thing at it:
`pack.index_of(tensor_or_uid)` gives an operand's POSITION, and
`pack.operands(indices)` turns positions into `OperandBuffer`s — one caller
buffer described (pointer, shape, stride, dtype), non-owning. Resolve positions
once; ask for buffers per call.

**The declaration is the contract; the buffer supplies pointer, bytes and
alignment.** That is how the cuDNN backend has always read a variant pack — it
takes the pointer and nothing else — and callers program against it: FlashInfer
binds a 2-D matrix to a `[1, m, k]` tensor, a flat quantizer blob to a
`[b, bs_m, bs_k]` F8_128x4-reordered scale tensor, a 0-d scalar to `(1, 1, 1)`.
So `_normalize` describes a slot from the graph when the buffer is a DENSE run
of other extents that covers the declared bytes (the 2-D matrix, the flat blob,
the 0-d scalar) — exactly what a bare address gets — and records the slot in
`VariantPack.graph_described`, so an engine that reads the pack answers the way
the backend does and one call cannot get two answers by plan selection. Two
kinds of buffer keep their own description: one with the DECLARED extents under
its own strides (a padded or transposed view of this very tensor — the strides
carry information, and an engine that reads the pack honours them, which is how
the linear-attention engines serve strided inputs), and one that is SMALLER
than the declaration (a packed THD buffer under a padded declaration, say): the
engine decides, and an engine that needs the declared extent refuses it at
execute naming the operand (the backend would read past the allocation). A bare
address lends the declaration outright — it carries no extent, so there is
nothing to compare against: the caller guarantees the allocation covers the
declared bytes and meets the engine's alignment. Rules that follow:

- **The declaration supplies the dtype too.** A buffer re-described from the
  declaration takes its dtype with the extents (a byte blob covering a bf16
  output becomes that output), and a buffer of the declared extents whose
  slots are as wide as the declaration's is read AS the declared dtype
  (FlashInfer binds packed fp4 data and the e4m3 scale blob as `uint8`; the
  backend read a pointer and never knew). A buffer too small for the
  declaration, or whose slots are not as wide as the declaration's, keeps its
  own dtype with its own description.
- `override_shapes` / `override_strides` speak cuDNN **element** units in the
  graph's axis order, like every declaration. They are written INTO the slot
  (in the buffer's axis order, `_in_axis_order_of`), never carried around it, so
  an engine honours them without knowing the concept exists.
- The pack speaks **storage slots**. fp4 packs two elements per slot along the
  unit-stride axis, so a declared or overridden fp4 geometry is converted with
  `_storage_geometry` (extent halves, the other strides halve) before it lands
  in a slot; an odd unit-stride extent has no slot spelling and is refused. An
  engine's per-slot packing factor (`frost_gemm`'s `kpack`) therefore applies
  to every slot alike — this is what stopped `frost_gemm` from doubling K on an
  overridden fp4 operand.
- The pack still carries the shape about to RUN: **read the IR port for the
  shape the plan was built for; read the pack for the shape this call runs**
  (`frost_gemm` reads its M/N/K there, so one plan serves many problem sizes).

The rule is on every execute's critical path, backend plans included, so the
declaration side (`storage_geometry` of every slot) is computed once per graph
into a native `DeclaredLayout` and the comparison runs in one crossing per pack
(`VariantPackNative.describe_from`). Measured at 128×256×128 bf16, host enqueue
per execute on SM100: backend plan 11.7 → 12.0 µs, `frost_gemm` 21.9 → 22.0 µs,
and a FlashInfer-shaped 2-D binding costs what a declared one does (12.1). The
first, per-operand Python form of the same rule was +7.5 µs on both paths and
+10 µs more for the 2-D binding — two crossings and a `storage_geometry` per
operand per call.

Two rules that are easy to break by accident:

- **The pointer array is per call.** Two threads may execute one graph
  concurrently with different buffers. A shared array hands each thread the
  other's pointers, and each pointer in it is individually valid, so the failure
  is a wrong number rather than a raise.
- **The operand order has exactly one source, never a union.** The lowered
  graph's variant-pack template when the graph has one — only C++ sees every
  user slot, since a tensor's `ragged_offset` is an operand but hangs off the
  `Tensor` rather than off a node port, and the slots the graph fills itself
  (pass-by-value scalars, slice replacement destinations, workspace
  modifications) must be excluded. The python IR only for the python-only ops
  that never lower. The two sides do not have to agree: each indexes the layout
  it was handed.

`is_virtual` on a python-only graph does not mean "the caller supplies
nothing" — it is a statement about the backend's lowering, and a gdn graph marks
its own `O` virtual while the caller passes a buffer for it. So the layout there
is every wired port, and an unfilled slot is an optional port the caller did not
request.

`CompiledPlan.takes_variant_pack` is the migration flag. An engine that has not
set it still receives the caller's `{uid: buffer}` map and reaches ports through
`resolve_node_buffers`; the flag and that function both go once the last engine
has moved. `execute()` builds the `Tensor`s only for a plan that sets the flag —
measured, normalizing for a plan that will not read the result costs more than
it saves.

#### What a per-execute path costs

An engine owns its internals, and this section does not change that. It exists
because the default outcome is expensive: an engine that re-derives its per-call
facts lands around **40 µs of host time per execute**, and for a single-kernel
op that is most of what the caller pays. The same kernel with those facts read
once is **20**. Both numbers are `frost_gemm` at 256×256×128 bf16, host
enqueue, min over 25 reps of a 64-call burst from a drained queue.

The budget it has to fit in, all measured on SM100:

| | µs |
|---|---|
| `cuLaunchKernelEx`, untraced | 1.85 |
| one CuTe-DSL entry | ~3.6 |
| `graph.execute()` entry + `_normalize` | ~8 |
| **everything else is the engine's** | |

Do not read a per-call cost out of an nsys trace: CUPTI adds ~2.2 µs per traced
API call, which is more than the call.

**Split the facts by when they are decided.** Operand roles and majors, packing
factors, alignment requirements, output shape rules, which outputs need a seed —
all fixed when the kernel compiled. M/N/K, strides and pointers arrive per call.
Read the first set into a table at build (`gemm/frost/recipe.py` is the worked
example) and let the call read the table. That alone is 44 → 35.

**Then lower the table into one closure per plan**, with its constants captured
and the operand structure flattened into the loop headers, so the call does no
attribute lookup and takes no branch the build already settled. That is 35 → 20.
Two rules make it safe:

- **The lowered path never raises, and it is the only path that runs.** What it
  refuses it hands to a checker that reads the same table, names the rule and
  raises — it launches nothing. A graph the closure cannot serve at all is
  declined when the engine is asked to support it, so it goes to the backend
  rather than to a second executor.
- **So a refusal is the answer, not a slower route.** The set of calls the
  closure refuses should equal the set of illegal calls; a legal call it will
  not serve is a bug. Keeping a reference executor instead would buy a
  differential that catches divergence but never a misconception the two share —
  which is exactly how an axis-order bug survived one here. The tests that
  matter are against intended semantics and against the BACKEND, at the shapes
  where two encodings coincide.

**A loop over a flat table gets almost all of it, so do not hand-unroll per
flavor.** Measured three ways on the same plan and buffers: interpreting the
table 35.8, looping over it flattened 19.7, a hand-written straight line with the
structure unrolled 17.5. The loop is worth 45%; unrolling adds 12% and costs one
closure body per operand shape — six flavors, six bodies to keep in agreement.
One loop over `arg_plan` (the launch argument order as data) serves aux, extra
outputs, multi-GEMM and block scale at 22 µs each, down from 39–50. Source
codegen off the same table is how to buy the last 12% back later, for every
flavor at once rather than for the one that was worth hand-writing.

This is a pattern to copy, not a framework to import. Sharing the code across
engines would couple their kernels' ABIs, which is the thing engine autonomy
buys; sharing the shape of the solution costs nothing.

**Costs that are easy to miss, each measured:**

- A `from x import y` inside a per-call function: **1.1 µs**. It was 65% of
  what `_check_plan_device` cost.
- `torch.Tensor.permute()`: **1.4 µs** per call, per operand.
- Rebuilding a `{id(tensor): buffer}` map to look operands back up, when the
  operand order was settled at build and a list index would do.
- Recomputing a pure function of values every call. `tensor_alignment`'s
  layout half is **1.5 µs** and memoizes on `(shape, stride, elem_bytes)` —
  values, so there is nothing to invalidate; only the pointer half is per call.
- Reading an operand through the exchange vtable is **0.08 µs** against 1.5 for
  the python attribute walk. Framework neutrality is not what costs.

**Measure from a drained queue, and sweep the burst size.** A number that is
flat in the burst size is host-bound; one that climbs with it is the device
rate, and back-to-back timing reads the device rate whenever host and device
are close.
- **An engine does not propose its own plans.** Which configs to try, in what
  order, and where the backend's entries belong is one comparison across every
  candidate, and no engine can make it from the inside — it sees neither its
  siblings nor the backend. That decision lives in `engines/heuristics.py` and
  the per-family hook it dispatches to (see *Ranking and the one plan list*).
- Every engine has a stable `engine_id` in one flat id space
  (`engines/engine_ids.py`: backend `[0, 10_000)`, C++ OSS `[10_000, 20_000)`,
  python `[20_000, …)` with a `FAMILY_BLOCK`-wide block per family) —
  reproducible pinning/autotune. Engines do not DECLARE their id: the manifest
  holds every slot and `instantiate()` hands each factory the ids its engines
  are to use, so an engine cannot claim a number it was not given, the whole
  space is readable in one file, and any id decodes back to a family and a slot
  (`manifest.engine_for_id`) with nothing registered first — which is what lets
  `create_execution_plan(engine_id, knobs)` replay an autotune result.
- An engine declines a graph ONLY via `NotImplementedError`,
  `cudnn.cudnnGraphNotSupportedError`, or `ImportError`; anything else is an
  engine bug and propagates. `ImportError` counts because lowering imports are
  deferred past `check_support()` (see *Import boundaries*), so a missing
  optional dependency can only surface at build time — without it, a host
  lacking the `cutedsl` extra would lose graphs the backend could have served.
- The contract is proven end to end without a GPU in
  `test/python/core/test_dispatch.py`, with stand-in engines injected through the
  manifest — the same path production uses. Those engines do no arithmetic:
  what dispatch is responsible for is reaching the engine and resolving the
  caller's buffers, and checking a result against `torch.matmul` would put a
  torch reference implementation of matmul inside a dispatch test.
- `GdnCuTileEngine` executes the single-node `gdn` and `gdn_bwd` ops (Gated
  DeltaNet linear attention) via the cuTile chunked kernels. Both ops are
  THD-only: token-packed `[total_T, heads, dim]` tensors with a required
  `cu_seqlens` (a dense batch is `[0, T, 2T, ...]`). `gdn_bwd` takes the
  forward inputs plus `dO` (and optionally `d_final_state`) and produces
  `dQ/dK/dV/dG/dBeta` (+ `d_initial_state` iff `initial_state` is given,
  + `d_a_log` iff the node carries `safe_gate` and an `a_log` input, and
  `d_dt_bias` iff it carries `safe_gate` and a `dt_bias` input). Both gate
  parameters are optional under `safe_gate`: an absent `a_log` is unit
  amplitude (`exp(a_log) = 1`), an absent `dt_bias` is zero bias, and no
  zero tensor is materialized for either. `dG`/`dBeta` are in raw-logit
  space under `safe_gate`/`use_beta_sigmoid`;
  the cumulative gate and intra-chunk WY matrix are recomputed inside the
  engine, so the graph contract carries no forward intermediates. Both are
  python-engine-only ops: they have no cuDNN backend lowering, so routing
  them to the backend entry raises `cudnnGraphNotSupportedError` at
  lowering. The kernels live in `cudnn.linear_attention.cutile.kernels.gdn`;
  the torch custom op `cudnn.linear_attention.ops.gated_delta_net` is a thin
  adapter that builds and executes cached `gdn`/`gdn_bwd` graphs (the SDPA
  op pattern), so it inherits whatever engine the planner selects. The
  optional `use_qk_l2norm` attribute asks the engine to L2-normalize the q/k
  rows (`x * rsqrt(sum(x * x) + 1e-6)`, forward and backward Jacobian);
  `GdnFrostEngine` (the SM100-SM103 and SM107 default, serving both `gdn` and
  `gdn_bwd` on the FROST chunked kernels) serves it through a workspace
  helper kernel (normalized q/k copies + saved inverse norms, with the
  backward Jacobian projection applied in place after the head-group fold),
  and likewise serves `safe_gate` (in-kernel raw-logit gate transform, with
  `d_a_log`/`d_dt_bias` for the given parameters produced by a deterministic
  reduction helper) and
  `use_beta_sigmoid`; the cuTile engine remains the fallback for non-128
  head dims. The `gate_domain` attribute (`"log"`, the default, or
  `"linear"`) selects whether `g` is `ln(alpha)` or `alpha` itself; the
  FROST GDN / KDA / GDP / GDN-2 engines serve `"linear"` (forward and
  backward, `dG` with respect to `alpha`); the cuTile engines are log-only.
- `KdaFrostEngine` / `KdaCuTileEngine` do the same for the single-node
  `kda` / `kda_bwd` ops (Kimi Delta Attention). KDA is GDN with a
  per-key-channel decay: its `g` is the log-space vector gate
  `[total_T, HV, K]` (GDN's is the scalar `[total_T, HV]`); `beta` stays
  scalar. The FROST engine (`cudnn.linear_attention.frost.kda_engine`) is
  the forward default on SM100-SM103 and SM107; the node's `use_qk_l2norm` attribute
  (in-kernel L2-normalization of q/k — the KDA model's feature map) passes
  through to the kernel (without the in-kernel norm the caller owns the q/k
  conditioning). It serves `kda_bwd` on the FROST backward kernel,
  regenerating the per-chunk state checkpoints with a recompute pass when
  the graph does not provide them; the cuTile engine
  (`cudnn.linear_attention.cutile.kernels.kda`) is the
  fallback slot. The torch op is
  `cudnn.linear_attention.ops.kimi_delta_attention`.
- Gated DeltaNet v2 (`gdn2` / `gdn2_bwd`) has channel-wise gates — `g`/`beta`
  `[total_T, HO, K]` plus a NEW per-value write gate `w` `[total_T, HO, V]`.
  GDN-2 has **no** cuTile engine; `Gdn2FrostEngine`
  (`cudnn.linear_attention.frost.gdn2_engine`, SM100-SM103 and SM107) is its only
  engine, passes the `use_qk_l2norm` attribute through to the kernel (like
  `KdaFrostEngine`), and serves `gdn2_bwd` the same way (checkpoint
  recompute when the series is absent); the op is
  `cudnn.linear_attention.ops.gated_delta_net_v2`.
- Gated DeltaProduct (`gdp` / `gdp_bwd`) applies `num_householder` beta-gated
  Householder updates per token with one scalar decay per token: the GDN
  recurrence on an expanded sub-token timeline (gate on sub-token 0, readout
  on sub-token `n - 1`). The node carries q/g/O/dO/dQ/dG at real-token rows
  and k/v/beta/dK/dV/dBeta at `total_T * num_householder` rows;
  `num_householder == 1` is exactly `gdn`. `GdpFrostEngine`
  (`cudnn.linear_attention.frost.gdp_engine`, SM100/SM103) is its only
  engine and runs the shared GDN kernels, except the `d_v == 64` backward
  fork `kernel/gdp_bprop_v64_f16.py`, which reads q/dO and writes dQ in the
  token domain. The forward reads q compact: the prefill re-reads each
  64-token q block into every chunk of the block and runs its q-side work
  (readout, rescale, O drain) once per block, so no expanded q copy exists.
  In the `d_v == 128` backward, q and dO are zero-scattered into an expanded
  workspace copy and dQ is gathered back (`frost/common/expand.py`);
  the gate is read compact with the sub-token rows derived in registers,
  O and dG are stored compact in-kernel, and `cu_seqlens` is scaled by `n`
  at every read site. `checkpoint_every_n_tokens` counts expanded sub-tokens (64 = the
  bwd-reusable chunk cadence; a multiple of `lcm(64, n)` puts every
  checkpoint on a real-token boundary). `safe_gate`, `use_beta_sigmoid` and
  `allow_neg_eigval` (beta as `2 * sigmoid(x)`) all pass through. The op is
  `cudnn.linear_attention.ops.gated_delta_product`.
- Mamba-2 SSD (`mamba2` / `mamba2_bwd`) is the gated delta rule without the
  erase term: one scalar `g` per token (the raw `dt`, `[total_T, HO]`) is both
  the decay exponent and the write strength, `dt_t = clamp(softplus(g_t +
  dt_bias), dt_min, dt_max)`, `S_t = exp(A dt_t) S_{t-1} + dt_t k_t^T v_t`. The
  node has no `beta`; it takes the decay rate `a` (A, `[HO]`), optional
  `dt_bias`, an optional skip `d` (`[HO]` or
  `[HO, V]`, `O += d v`) and an optional output gate `z` (`O *= z sigmoid(z)`,
  with the pre-gate `O_pre` output the backward consumes). `q` / `k` (C / B)
  may be grouped over the `v` (x) heads; `v` carries every head. `dt_softplus`,
  `dt_min` and `dt_max` are attributes (the clamp zeroes the gate gradient
  where active). `Mamba2FrostEngine` (`cudnn.linear_attention.frost.mamba2_engine`,
  SM100/SM103/SM107, `d_qk == 128`, `d_v == 64`, chunk 128) is its only
  engine; `mamba2_bwd` returns `dQ, dK, dV, dG, dA, d_initial_state,
  d_dt_bias, dD, dZ` and regenerates the chunk-cadence state series with the
  prefill when the graph passes none (or a coarser one). Long sequences on few
  (sequence, head) tiles run the piece chain in both passes: the prefill in its
  state-only mode summarizes every piece from a zero state (end state and the
  log2 of the piece's decay product), a scalar axpy chain seeds the pieces, and
  the main pass runs them as independent sequences; the backward adds the bprop
  in its dstate-only mode (every piece's start gradient) and the reverse chain.
  The CP summaries are the same two modes over whole sequences:
  `mamba2_summary` (`k, v, g, a, cu_seqlens[, initial_state, dt_bias]` to
  `final_state` and `transition`, `[N, HO]` fp32, the log2 decay product, so
  that across spans `S_final = exp2(transition) S_init + S_H`) and
  `mamba2_summary_bwd` (`q, k, g, a, cu_seqlens, dO[, d_final_state, dt_bias]`
  to `d_initial_state` and `transition`), served by `Mamba2SummaryFrostEngine`.
  The torch ops are `cudnn.linear_attention.ops.mamba2` (`A` bound to `a`
  as is, `dA` returned as is),
  `mamba2_summary` and `mamba2_summary_bwd`.
- The FROST engines are pure pass-through: `check_support` requires the
  kernel-native dtypes (fp32/bf16/fp16 gates — io-dtype `beta`/`w` for GDN-2
  — int32 or int64 `cu_seqlens`, fp32-or-bf16 state ports with matching
  initial/final dtypes, state gradients at the state's own dtype, and
  io-dtype `dBeta`/`dW` for GDN-2) and execute hands the caller's buffers straight to
  the kernels, carving any scratch it needs out of the explicit workspace as
  DLPack views. The cuTile engines follow the same buffer contract: outputs
  are written in place (the caller's output buffers, required in the
  kernel-native dtypes, are planted under the pipelines' terminal workspace
  names), and their chunk-index tables are built on device from
  `cu_seqlens`, so execution stays sync-free. Buffers only need
  `__cuda_array_interface__` or `__dlpack__`; the torch custom ops do the
  dtype normalization on their side.
- Sequence splitting. The main kernels run one persistent CTA per (sequence,
  head), so a long sequence on few tiles leaves SMs idle. `choose_mode`
  (`frost/common/piece_chain.py`) fixes the scheme at build from the declared
  shapes and the device's SM count, identically for the forward and the
  backward, and it is not a node attribute. `chain` cuts the batch into one
  wave of `B * P` unit-aligned pieces, `P = min(num_sm // (B * HO), 16,
  total_chunks // (4 * B * unit))` with `unit = lcm(expand_num, checkpoint
  cadence)` chunks (one wave of tiles, at most 16 pieces, every piece at
  least 4 units long), and it is chosen only when `P >= 3` for a forward plan
  or `P >= 2` for a backward plan; every piece spans
  `ceil(total_chunks / (B * P))` chunks whichever
  sequence it belongs to, so a sequence fills `ceil(len / span)` slots and an
  uneven batch walks the same critical path as an even one (when the
  per-sequence ceilings would overflow the wave the span is recomputed against
  `B * P - (B - 1)` slots). `warmup` (the decay-warmup split-K of
  `frost/common/split_k.py`) serves the band where the chain has no room for
  the scalar-gate ops (GDN, GDP); KDA and GDN-2 run that band `uncut`, one
  item per (sequence, head), because their channel-mixing transition
  `(I - beta k k^T) Diag(alpha)` admits no gate-only decay bound. Under
  `batch_invariant` the geometry comes from the length rule alone, `P =
  clamp(ceil(total / 8192), 1, 16)` slots per sequence, of which each fills
  `clamp(ceil(len / 8192), 1, P)` on device, `uncut` when `total <= 8192`
  (except for the summary ops, which keep a one-piece chain there so that the
  emitting state chain below still composes their tail), so a sequence's
  outputs are bitwise the same alone and in any batch. The chain is
  exact. The chain prologue writes the piece-wise `cu_pieces` (real tokens,
  the slots flat in sequence order: sequence `b` owns slots
  `main_rows[b] // HO .. main_rows[b + 1] // HO`) and the work-item tables
  (every filled slot per head, plus an empty sequence's slot 0 as a
  passthrough; the summary table, which the main ops' summary launch walks,
  only for sequences with two or more filled slots, a one-piece sequence's
  `X` being its seed; the summary ops summarize every filled piece over the
  main table, below); a summary launch produces every multi-piece
  sequence's per-piece state from a zero seed (H) and transition (M) in fp32
  (GDN's summaries read the T pass, the beta-folded chunk factor of
  `kernel/gdn_tinv_f16.py`; a GDN prefill or bprop builds the factor itself
  when it is the tiles' only consumer and, for the prefill, the plan fills at
  least half of the SMs, and reads the tiles otherwise); an fp32 FMA
  chain composes `X_{j+1} = X_j M_j + H_j` from `initial_state` (a one-piece
  sequence's `X` is its seed, copied); the seeded main kernel runs over the
  piece work items as independent sequences and the last filled piece of each
  sequence writes `final_state` in the state dtype. The backward mirrors it
  with M (with H and X when no series is passed back), a G summary from the
  bprop-summary kernel, the reverse chain seeded by `d_final_state`, the bprop
  over the pieces seeded by row 0 of each piece's series, and piece 0 writes
  `d_initial_state`. A one-piece chain is bitwise the uncut run. Workspace
  grows in chain mode by the piece table (`piece_table_layout`), fp32 H, M and
  X slots `[B * P, HO, V or K, K]`, and the T pass tiles (`tinv_rows * HO *
  8 KB`) plus their tensor-map slot. The summary ops (`*_summary`,
  `*_summary_bwd`) use the same rule; their chain summarizes every
  filled piece over the main work-item table (an empty sequence's passthrough
  item yields `H = 0`, `M = I`) and one emitting state chain composes them,
  its tail being `final_state` (in reverse, `d_initial_state`) and its running
  product `transition`.
- In-place state update. The main ops' `overwrite_initial_state` attribute
  (fwd and bwd nodes of GDN, KDA, GDN-2 and GDP) lets one buffer serve as
  `initial_state` and `final_state` (in the backward, as `d_final_state` and
  `d_initial_state`): the planner keeps the chain and the uncut schedule and
  never takes the split-K cut, so the CTA that reads a sequence's incoming
  state (or outgoing gradient) at its first chunk is the one that writes the
  outgoing state (incoming gradient) at its last, after the read. The chain
  is safe as well: the state chain consumes the seed (the reverse chain the
  outgoing gradient) before the seeded main kernel writes the final state
  (piece 0 the initial-state gradient). The attribute requires the
  `initial_state` input and the `final_state` output (bwd: `d_final_state`
  and `d_initial_state`); binding distinct buffers stays allowed. The torch
  ops expose it on the forward only (`cudnn::<op>_fwd_overwrite_state`, a mutating
  op without an autograd formula, inference use); autograd never lets a
  backward mutate an incoming gradient, so the backward alias is a graph-API
  contract for callers that own their gradient buffers.
- Pool-addressed state. The main ops' forward nodes take an optional int32
  `state_indices` input of `[N]` row ids: `initial_state` is then a pool
  `[N_pool, HO, V, K]` whose row `state_indices[i]` seeds sequence `i`, and
  `final_state` (the pool itself under `overwrite_initial_state`, or a
  distinct buffer of the pool's shape) receives that sequence's final state
  at the same row. The pool may pad its slot stride to any 16-byte multiple,
  as serving stacks do; each row stays a dense `[HO, V, K]` block. The chain
  seeds its state chain through the table and the prefill writes through it; the split-K cut stays available when the two
  buffers are distinct. Forward only, not combined with
  `checkpoint_every_n_tokens`, and served by the FROST engines only: the
  cuTile engines, the KDA CAKE engine and the Hopper KDA engine decline a
  graph with `state_indices`. The torch ops route `state_indices` through
  `cudnn::<op>_fwd_overwrite_state`, so the caller's pool is updated in place
  and comes back as `final_state`.
- Context parallelism across devices. The state ops are the per-span
  summaries of a two-tier scheme: every rank summarizes its span at once, the
  ranks exchange the summaries, and every rank runs its span's main op seeded
  by the composition. In the stored domain (state buffers V-major, the buffer
  holds `S^T`) the forward summary `*_summary` returns `H` (the span's
  final state from a zero seed) and `M_buf` (the transition, holding `M^T`),
  composed forward from the incoming state as `X_{j+1} = X_j @ M_buf_j + H_j`;
  the span forward then runs with `initial_state = X_j`. The backward summary
  `*_summary_bwd` returns `G` (the incoming state gradient from a zero
  outgoing gradient) and, with `output_transition=True`, the transition in the
  backward's orientation (`M_buf^T`), composed in reverse from the outgoing
  state gradient as `dX_j = dX_{j+1} @ transition_j + G_j`; the span backward
  then runs with `initial_state = X_j` and `dX_{j+1}` as the gradient on its
  `final_state`. Seeds, summaries and compositions are fp32, and every summary
  is itself the intra-device chain above.


---
上一篇：[[cuDNNlatest-UT-08-HandleFirstClassDesign]]｜索引：[[cuDNN/latest/Utilities/_index|索引]]｜下一篇：[[cuDNNlatest-UT-09-PythonGraphAndExecutionBackends-P2]]
