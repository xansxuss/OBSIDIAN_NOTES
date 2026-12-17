---
title: cuDNN Latest Utilities 09 - Python-native cudnn.pygraph and pluggable execution backends（第 3/3 部分）
source: https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Python-native cudnn.pygraph and pluggable execution backends」（第 3/3 部分）（Utilities）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Utilities
tags:
  - cuDNN
  - nvidia
  - GPU
  - Utilities
  - latest
---

# 9. Python-native cudnn.pygraph and pluggable execution backends（第 3/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 相關：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]（CUDA Graphs 等執行模型）。

### Serializing a python-engine plan

`serialize()` / `deserialize()` keep their classic signatures and follow the
SELECTED plan. A backend plan is the cuDNN backend's blob, as before. A python
engine's plan is not a blob: it is a deterministic function of the graph and its
`(engine_id, knobs)`, the pair `create_execution_plan` replays. So its blob
(`cudnn._plan_serdes`, magic `CUDNN_FE_PYPLAN`) carries:

- **the graph**: every node and tensor of the IR, tensors by uid. A value the
  format cannot represent exactly (a `score_mod` callback, a framework object)
  refuses serialization; nothing is dropped. Buffers bound at build time
  (`_data_bindings`) are not carried; pass them to `execute()`.
- **the plan**: engine id, engine name (checked on load) and public knobs. Ids
  and knob values are append-only, so the recipe stays valid on any frontend
  that still ships the engine.
- **the kernels** (`include_kernels=True`, the default): the compiled-cache
  entries the plan's build used (`compiled_cache.record_entries()` around
  `build_plan`), each with the environment manifest it was compiled under.

`pygraph().deserialize(blob)` rebuilds the IR into an empty graph, installs each
kernel with `compiled_cache.seed_entry` **only when its manifest equals this
process's exactly** (the same identity as the cache directory, so a stale
object is never loaded), then replays `create_execution_plan`, pins it and
builds it: `compile_cached` hits the seeded entries and still checks each
record's key. A refused or missing kernel compiles as usual;
`enforce_precompiled=True` raises instead. Measured on B200 (bf16 SDPA prefill
b2 h8 s1024 d128): build 3.1 s; deserialize into another process with an
empty cache 33 ms, with imports already done (a backend plan takes 23-30 ms).
3 kernels seeded, zero compiles, O bitwise equal.

The kernels are native code: deserialize only blobs from a trusted source. The
C++ `Graph::deserialize` does not read this format. Running a python-engine
plan from C++ is a separate problem: the engine's host logic is Python.

## Key invariants

- **uid ownership**: the Python IR owns the whole uid namespace; every uid is
  pushed explicitly to C++ and a post-build assertion fails loudly on
  violation (C++ auto-assignment never runs for Python-built graphs — its
  enumeration order is nondeterministic for multi-output ops). A user uid
  landing on an auto-assigned one steals it (the holder is renumbered);
  user-user collisions raise.
- **Pure-python or pure-C++**: a graph routed to a python engine never
  touches C++ on the execute path; mixed construction is unsupported.
  (Explicitly querying the backend plan space lowers the backend entry on
  demand — that is the caller asking for the backend.)
- **One-shot planning**: a second `create_execution_plans()` raises (the
  classic C++ graph never supported re-planning — it appends engine configs
  by accident). Switch plans with `select_plan()`; plan differently by
  building a new graph.
- **Whole-surface freeze**: after lowering/planning, every public mutation
  path raises — op builders and fluent setters, direct attribute writes on
  `Tensor`/`Node`/`GraphContext`, dict writes on node ports/params
  (MappingProxy), in-place dim/stride edits (sealed to tuples). Inspection
  stays fully readable. `validate()` lowers and freezes any graph the backend
  CAN lower (classic error timing) unless the graph's family validated it
  natively (see *The manifest*), so the mutable-after-validate window is the ops
  with no backend node (GDN/KDA/…) plus natively validated graphs; a mutation in
  it invalidates the validation and drops the cached candidate list. Planning
  freezes BEFORE it analyses, so facts never describe a graph that can still
  change.
- **Output layout contract**: only USER-assigned output dim/stride are pushed
  to the lowered graph; IR-inferred strides are provisional (row-major) and
  the backend keeps its classic per-op layout inference (e.g. channels-last
  conv). A unified layout resolver across python/cuDNN candidates belongs to
  the heuristics follow-up.
- **Classic parity**: the public `cudnn.pygraph` surface behaves as before —
  `cudnnGraphNotSupportedError` at `validate()` for a semantically invalid
  graph (natively or via the backend; with a python engine candidate, a
  rejection the *backend* alone would raise — version or arch gate — surfaces
  at `plan()` instead, and only if no python engine proposes a plan), conditional outputs return
  `None`, torch dtypes/`torch.Size` accepted, ragged (THD) offsets and
  multipliers on outputs, serialize/deserialize passthrough, plan queries
  delegate to the lowered graph.

## Naming

- `cudnn.pygraph` — THE public graph class (Python IR), implemented in
  `cudnn/_pygraph.py`.
- `cudnn._pybind_module.backend_graph` — the internal C++ builder the IR
  lowers to (renamed from its pre-flip public name to avoid two things called
  `pygraph`).

## Testing the backend path

The `test_native_backend_lowering.py` suite builds graphs natively, lowers,
executes on GPU, and checks numerics against torch references. Dispatch-level
assertions (`selected_engine is None`, backend plans created, lowered graph
present) prove the execution went through the cuDNN backend plan path rather
than a python engine; kernel identity below the backend API is deliberately
not asserted (kernel names are backend-internal and version-dependent).

### What each machine actually covers

A dispatch change needs three runs, because the suites SKIP rather than fail on
the wrong arch — a green sweep on one box says nothing about the others:

| target | covers |
|---|---|
| any GPU (CPU-only logic) | `test_dispatch.py`, `test_graph_native.py`, `test_import_boundaries.py`, `sdpa/frost/test_flashinfer_consumed_surface.py` — the ranking contract, one-shot planning, the at-index APIs, manifest classification, the surface FlashInfer consumes |
| SM100 | every FROST SDPA-forward cell except sm120; the FROST GEMM family; `linear_attention` (GDN / KDA / GDN-2), which is where the cuTile-vs-FROST pin lives |
| SM120 | `sdpa_fwd_prefill_sm120` and its tile rule; `test_mhas_v2` routing tallies; the FROST GEMM family's sm120 tree (warp-level `mma.sync`; dense, block-scale and MoE grouped matmul with fused epilogues): `gemm/frost/sm120/` — the parent suites' sm120 copies, where a case still pinned to an sm100 config skips — plus the parents' own sm120 cases |

Enumerate the device with `torch.cuda.get_device_properties(i).major` and pin
it with `CUDA_VISIBLE_DEVICES` — CUDA's device order is not `nvidia-smi`'s, and
defaulting to device 0 is how an SM100 suite silently skips in full.

## Follow-ups (separate MRs)

- More per-family tuning rules on top of the ranking frame, each with the
  measurements behind it. `sdpa/fwd/heuristics.py::_sm120_tiles` and
  `_pack_gqa_wins` are the two today; every other cell falls back to its
  capability row's sole point per axis, which is the honest answer while
  nobody has timed it.
- FALLBACK is one config per cell today — the smallest tile the row admits, the
  config that asks least of the device. Picking the handful that between them
  cover the plane needs measurements; the TODO is in `_mode_fallback`.
- `sdpa/fwd/placement.py` places the SDPA-forward family using B200 / RTX PRO
  6000 measurements; an untimed row keeps the order this dispatch has always
  had. Rankings are tuned and evaluated offline; unit tests check the planner's
  marker contract independently of workload winners. A cost model
  that can compare a python config against a cuDNN engine on a common currency
  (predicted time) would replace the table with a number.
- DSL engine integration (the cuTile matmul engine lives in this track).
- Structural cleanup: lifecycle state objects, a `CudnnBackendAdapter` to
  remove `selected_engine is None` branching, lowering extracted to its own
  module, op-identity dedup (NodeType vs registry keys), longer-term a typed
  `OpSpec` as the single per-op source for builder/validation/lowering.
- SDPA forward THD, padded Stats: the `-inf` seed of the `(b, s_max, h)` buffer
  is a separate D32 memset ahead of the kernel; fold the tail-row write into the
  kernel's persistent schedule to save the launch on that path. The dense
  padded-Q `.item()` read in `sdpa/fwd/engines.py` runs at execute and breaks
  CUDA-graph capture; decide it at `check_support` or drop it.

---
上一篇：[[cuDNNlatest-UT-09-PythonGraphAndExecutionBackends-P2]]｜索引：[[cuDNN/latest/Utilities/_index|索引]]｜下一篇：[[cuDNNlatest-UT-10-ComposingKernelBlocks]]
