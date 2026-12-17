---
title: cuDNN Latest Utilities 09 - Python-native cudnn.pygraph and pluggable execution backends（第 2/3 部分）
source: https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Python-native cudnn.pygraph and pluggable execution backends」（第 2/3 部分）（Utilities）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Utilities
tags:
  - cuDNN
  - nvidia
  - GPU
  - Utilities
  - latest
---

# 9. Python-native cudnn.pygraph and pluggable execution backends（第 2/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/utilities/python_graph_and_execution_backends>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 相關：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]（CUDA Graphs 等執行模型）。

### The manifest: classify, then let the engine decide

`engines/manifest.py` answers only what an engine cannot answer about itself
without being imported. Everything else is the engine's own `check_support()`.

- **A family is a KIND OF GRAPH** — roughly the backend's operation-graph mode,
  at a granularity of our choosing — not a group of engines that ship together.
  Every graph belongs to exactly one family or to none, so engines within a
  family compete and engines across families never do.
- **Classification is a lookup.** `_ANCHOR_NODE_TO_FAMILY` maps the node types
  that NAME a family; `family_for(graph)` is a function, so "two families
  claimed this graph" is not a case that can arise. A graph naming two (a
  matmul and an sdpa together) belongs to neither and goes to the backend.
- **The table holds anchors, not an envelope.** Node types absent from it —
  `POINTWISE`, `REDUCTION`, anything added tomorrow — are ignored when
  classifying, so `matmul + pointwise` is a gemm graph. Whether a family can
  serve the WHOLE graph is its analyzer's judgment. A coarser copy of that
  judgment here is what `closed_under` was, and it promised RESHAPE support
  nothing implemented.
- **`family_for(graph)` is a pure property of the graph** — no `sm`, no
  environment. What kind of graph something is cannot depend on which machine
  is asking. Availability is separate (`EngineFamily.offered_ids`).
- **What the manifest does NOT decide:** architecture. An engine's
  `Capabilities` declares an arch RANGE (`sm_lo`/`sm_hi`, `major*10 + minor`),
  because an sm100 kernel serves the sm100 LINE — enumerating the members that
  exist today silently declines the ones that ship later.
- **Maturity is per engine** (`EngineSlot.opt_in`, gated by
  `CUDNN_FRONTEND_ENABLE_FROST_ENGINES`), so one implementation can graduate
  while a sibling matures. It lives in the manifest rather than on the engine
  class because the gate must answer without importing the engine.
- **A family may name a `heuristics` hook** — like `analyzer`, a
  `("module", "callable")` pair kept as strings so the coarse key stays
  import-free. It is handed the facts and the family's offered ids and returns
  its proposals; a `BACKEND` marker in that list says where the backend's own
  block goes inside each mode block (ours first when absent). The SDPA-forward
  family decides that per measured shard (`sdpa/fwd/placement.py`).
- **A family may name a `validator` hook** — the same import-free pair,
  `validate_graph(graph) -> bool`. When the manifest offers a python engine for
  the graph, `validate()` runs it instead of the eager C++ lowering: it applies
  the family's version- and arch-agnostic semantic rules with the classic error
  types, and returns False (classic lowering) for a graph holding a node it does
  not cover. It exists because the eager lowering coupled a graph a python
  engine fully serves to the installed backend's version and per-arch gates
  (issue #704); the backend's own verdict is not lost, only deferred to planning
  (`_finalize_backend_layout` records the decline, `plan()` raises it if no
  python engine proposes a plan either). A family without one validates
  classically. `cudnn/_sdpa_validate.py` and `cudnn/_gemm_validate.py` are the
  two today; both import only the IR.
- **There is no registration call.** The manifest is the only way a python
  engine exists, and `_candidate_engines()` is the graph's family and nothing
  else. An engine handed over at runtime could never be ranked anyway: it
  declares no `Capabilities`, so nothing can enumerate its configs or place it
  against the backend — it was an entry point into the plan list, not into the
  decision. Tests inject their fakes as a manifest family, so they reach
  dispatch the way real engines do.

### Facts: one description per graph, shared

A family may name an `analyzer` — a `("module", "callable")` pair, kept as
strings so matching stays import-free. Planning resolves it and attaches the
record to the graph; engines read that record back rather than parsing again.

- **Attached after the freeze.** Planning runs `_finalize_backend_layout()` →
  `_freeze()` → `_attach_facts()`. Analyzing a graph that can still change
  means chasing every mutation point — the layout the backend infers, a dtype
  set between two `validate()` calls — and missing one leaves facts describing
  a graph that is gone. `_facts_for()` memoises only a frozen graph, so there
  is no invalidation rule to get wrong.
- **Keyed by the analyzer itself**, so the ranking (which resolves it from
  `EngineFamily.analyzer`) and the engine (which passes the callable it already
  imports) reach ONE record with no name to keep in sync. Two families MAY
  share an analyzer; SDPA forward and backward do.
- **Facts describe, capabilities judge.** `SdpaGraphFacts` records
  `has_bias=True` as a fact, never an error; each engine's `Capabilities` row
  does the rejecting in `mismatch()`. A shared parser that starts rejecting
  becomes an if-ladder that must know every kernel.
- **Caller hints are facts too.** `cudnn.pygraph(..., is_cuda_graph_replay_expected=True)`
  (keyword-only; `cudnn.graph(...)` forwards it) states that the caller will
  capture `graph.execute` into a CUDA graph and replay it. The SDPA analyzer
  records it as `cuda_graph_replay`, and a family's heuristics may then lead
  with the plan that is fastest on the GPU alone, since per-execute host costs
  are paid once at capture (the SDPA forward d256 decode tile leads with its
  split-KV plan instead of listing it as the runner-up). The hint changes no
  numerics and no support, and it is never forwarded to the backend.
- **Framework-neutral vocabulary**: `cudnn.data_type`, not `torch.dtype`;
  device from `cudnn.create_device_properties()`, the backend's own descriptor.
  Facts are what every engine of a family reads, so expressing them in one
  framework's types would make dispatch require that framework.

### Handle, stream, and device

There is no ambient device state in dispatch. Three separate things:

- **Handle** — `execute(..., handle=h)` if given, else the graph's own. The
  handle is what carries the stream.
- **Stream** — `_resolve_stream(handle)` is `cudnn.get_stream(handle)`. With no
  handle it is `None`, and kernel wrappers then use the default stream. A
  failed query on a SUPPLIED handle raises rather than silently falling back to
  another stream: running on the wrong stream is a correctness bug, not a
  degradation. So it is a fallback for *no handle*, never a fallback for a
  handle whose stream could not be read.
- **Device** — the analyzer reads compute capability and SM count from
  `cudnn.create_device_properties()`, the same serialisable descriptor the C++
  deviceless-AoT path uses, rather than from `torch.cuda.current_device()`.
  Engines re-check the arch in `check_support()` regardless.

### Import boundaries

Deciding whether an engine COULD serve a graph must not cost the machinery that
would serve it — importing the CuTe DSL is ~1 s and 357 modules, and paying it
only to decline is why `closed_under` existed.

- Package `__init__`s under `cudnn/sdpa` are lazy (PEP 562) and
  `EngineSpec.lower` resolves its DSL adapter at build time, so
  `import cudnn.sdpa.graph_analyzer` costs 9 ms and 2 modules rather than
  1059 ms and 381.
- The graph API pulls no framework at all: describing and validating a graph
  imports neither torch nor cutlass — the family validators included (they see
  only the IR).
- A missing or too-old DSL is a DECLINE at `check_support()`, probed without
  executing the module (`importlib.util.find_spec`, `importlib.metadata`).
  `CUTEDSL_MIN_VERSION` in `frost/buffers.py` is the floor these engines want;
  `pyproject` requires `>=4.8.0`. The runtime checks still protect environments
  that bypass dependency resolution and kernels with newer API requirements.
- `test/python/core/test_import_boundaries.py` holds all of this, in a fresh
  interpreter, measuring the delta against an empty one.

### Ranking and the one plan list

- `create_execution_plans()` gathers the parsed facts, eligible engine ids, and
  the backend's `(engine_id, knobs)` entries. `engines/heuristics.py::rank` calls
  the family's hook with `(kind, facts, offered)`. The hook returns its own
  proposals plus an optional internal `cudnn.engines.heuristics.BACKEND` marker.
  `_assemble()` expands that marker into the mode's backend block, then strips
  mode annotations and deduplicates to form the final `graph.plans` list.
- **The backend's entries arrive tagged with the mode that produced them.**
  `_create_backend_plans()` asks C++ one heuristic mode at a time and records
  `get_execution_plan_count()` after each, so a family can say "the backend's
  mode-A entries ahead of ours, its fallbacks behind". C++ appends each query
  to the same plan list, which is exactly what makes the boundaries readable —
  no C++ change was needed.
- **`heur_mode.OPENSOURCE` is mode A without the backend's recommendation**:
  the python engines ARE the open-source implementation. Combine it to measure
  coverage — `[OPENSOURCE, A, FALLBACK]` tries every python config first and
  still has the backend behind it, so a graph that runs on a backend plan is
  one no python engine covers.
- The list IS `graph.plans`, and the classic at-index APIs
  (`get_execution_plan_count()`, `get_plan_name_at_index()`,
  `build_plan_at_index()`, `execute_plan_at_index()`,
  `get_workspace_size_plan_at_index()`) address it, so code that loops over the
  plan count picks up python engines with no change.
- A backend entry carries the `cpp_index` it holds in the lowered graph's own
  plan list, so building it is one `build_plan_at_index`. Backend engine sets
  are still never statically enumerated: they are discovered per graph at plan
  time, and `backend_plan_entries()` returns `[]` when the backend declines the
  graph or is not installed — the backend participates in the ranking, it is
  not a hard dependency.
- **A plan's identity is `(engine_id, knobs)`, never its `cpp_index`.** The
  index only says where one backend query happened to put it, so deduplicating
  on it lets `[A, A]`, or one config both modes return, through twice — and an
  autotuner would build and time the same config twice.
- **Whether a mode SUCCEEDED is tracked per call, not read off the plan
  spans.** An OPENSOURCE query registers a C++ OSS candidate without adding a
  plan, so it contributes no span; judging by spans would rethrow a later
  mode's failure and discard the delegate that successful query earned.
- The family positions the backend block with its marker; without a marker,
  its proposals precede the backend. Ranked indices address the assembled list,
  never the marker or an unexpanded family proposal.
  `BACKEND_HEURISTIC_ENGINE_ID` names one thing only: the delegating entry
  `backend_plan_entries()` appends, where the backend picks among OSS
  candidates it never exposes as plans and which therefore cannot be
  enumerated. It carries no mode. It leads the BACKEND's entries, because
  `Graph::build_plans` tries it before its own engine configs — but it does NOT
  lead the family's, because it is not a pure OSS entry: if the C++ OSS engine
  declines, that same call falls through to the native configs already
  enqueued. Ahead of the family's OPENSOURCE block it would answer an
  OSS-coverage question with a native kernel.
- `build_plans()` walks the list from the selected index and takes the first
  entry that builds; a decline advances to the next. `select_plan(i)` pins,
  and a pinned decline raises instead of running something else.
- Ranking policy has ONE home: the family's `heuristics` hook, replaceable per
  family. Which side leads is meant to be a measurement — a cell timed slower
  than the backend follows it — not a default. Any cell that has not been timed
  keeps the historical order, and the code says so where it is written.
- **A recommendation always names a concrete config.** A knob field is `None`
  only where the capability row declares no domain for that axis. `None` never
  means "engine, pick for me" — that reading is what let the same choice be
  made in two places, once in the ranking and once in the DSL adapter, and
  drift. `sdpa/fwd/heuristics.py::_sm120_tiles` is the worked example of a
  rule: it reads facts only, names its choice first, and puts the rest of the
  domain behind it for a caller that autotunes. To add one — write the
  function, list the cell in `_TILE_RULE_CELLS`, and put the measurement in the
  commit.

### Consumed by FlashInfer: the public surface, kept stable

FlashInfer's cuDNN backend (`flashinfer/cudnn/{prefill,decode,utils}.py`)
programs against this graph API and probes a handful of frontend facts before
it routes work here. Those names are a caller boundary whatever their spelling
(`python/cudnn/AGENTS.md` Rule 9: "a private method consumed outside FE is
still a caller boundary"), so every one of them is public API, kept as
spelled, with a public twin where the spelling was private.
`test/python/sdpa/frost/test_flashinfer_consumed_surface.py` (host-only, L0)
pins each name with its signature, so a rename fails this repository's CI
instead of silently degrading FlashInfer to its fallback path.

| what the caller asks | spelled today (kept) | public spelling |
|---|---|---|
| does the native SDPA binder honor a packed-split / stride contract? | `cudnn._pybind_module._SdpaThdBinder.supports_stats_stride_override`, `.supports_nonpaged_packed_split`, `.supports_paged_split_sink`, ... (static read-only properties, `True`) | `"<cap>" in cudnn.sdpa_capabilities()` -- the frozenset of every `supports_<cap>` flag the build provides; append-only, never renamed |
| which engine serves the selected plan? | `graph.selected_engine` (`None` = the cuDNN backend; else `.name`) | the same property, documented: `.name` is the engine's manifest name, a stable identifier (`sdpa_fwd_prefill_sm100` / `sdpa_fwd_prefill_sm107` / `sdpa_fwd_prefill_sm120`, ...; manifest names and slots are append-only) |
| can the cuDNN backend still serve this graph? | `graph.backend_plan_entries()` after `create_execution_plans` (`[]` = declined, guarded or not installed) | the same method, documented above |
| can the FROST engines run on this install, for this GPU? | `cudnn.frost.buffers.cutedsl_state()` / `cutedsl_too_old(version)` / `CUTEDSL_MIN_VERSION` -- the version half only | `cudnn.frost.cutedsl_runtime_available(device_cc=None)`: the version half, plus -- given a `(major, minor)` cc -- the target half (`cutedsl_arch_requirement_error`). **The floor is 4.7.0 everywhere and 4.8.0 on cc 10.7** (the first public wheel whose `Arch` knows `sm_107a`): a device-blind probe on a cc 10.7 part with a 4.7.x DSL says True while every FROST row declines, so pass the GPU you route to |
| the cuDNN dtype of a torch dtype | `cudnn.datatypes._torch_to_cudnn_data_type(dtype)` | `cudnn.datatypes.torch_to_cudnn_data_type(dtype)` (the private name is an alias of it) |
| the unified attention implementation, the graph helpers, the caller hints | `cudnn.attention_implementation.UNIFIED`, `cudnn.graph_cache(key_fn=)`, `cudnn.jit(heur_modes=)`, `cudnn.graph(handle, **graph_kwargs)`, `cudnn.pygraph(is_override_shape_enabled=, is_cuda_graph_replay_expected=)` | already public; listed so the pin covers them |

Nothing here changes a `Capabilities` row: the probes report what the engines
already decide, and `import cudnn` stays as cheap as before (the device-blind
probe reads package metadata; only the cc 10.7 target check imports the DSL).

### Knobs: one public vocabulary, and every python plan lists the knobs it will build

- `KnobType_t` (`include/cudnn_frontend/knobs.h`, mirrored as `cudnn.knob_type`)
  is the ONE vocabulary for backend and python plans. Backend values `0..32`
  are frozen; python-only axes live in the band from `FRONTEND_KNOB_TYPE_BASE`
  (1000: `SCHED_POLICY`, `PACK_GQA`, `SPLIT_KV`, `PIPELINE_ARCH`, `MMA_TILE_*`,
  `CTA_GROUP`, `WARPS_*`). Both bands are append-only; a frontend-band value
  never reaches the backend (`convert_to_backend_knob_type` refuses it). Reuse
  a backend type when the meaning matches (`TILE_M`, `TILE_CGA_M`, `SPLIT_K_SLC`,
  `SWAP_AB`); mint a frontend one only for an axis the backend has no word for.
- A python engine keeps whatever native knob object it likes in
  `PlanConfig.knobs` (`SdpaFwdKnobs`, `SdpaBwdKnobs`, `GemmKnobs`) and converts
  at the public boundary through `BaseEngine.knobs_to_public` /
  `knobs_from_public`. `get_engine_and_knobs_at_index` always returns a dict
  (`{}` when the plan has no axes, never `None`); `create_execution_plan(
  engine_id, {cudnn.knob_type: int})` replays it; `get_plan_name_at_index`
  prints `engine[SPLIT_KV=2, TILE_M=128, ...]`, sorted by knob name.
- **Every python plan is listed WITH the knobs it will build.** A family's
  `recommend(kind, facts, offered)` proposes complete `PlanConfig(engine_id,
  knobs)` entries from facts alone; the engine builds what was listed. Families
  with a real tuning axis — SDPA forward, SDPA backward (the SM120 row's
  per-head-dim default tile, the MXFP8 row's sole point), frost GEMM (the tile
  config as knobs) — all do this, so a recorded `(engine_id, knobs)` pins the
  kernel across releases even when a default table moves. A family whose
  kernels take no tuning decision (linear attention) lists `{}`, which IS its
  complete record. A knob-less plan whose engine picks inside `build_plan` is a
  bug: the record would replay a different kernel after the pick changes.
- Knobs are performance-only: a plan computes the same function under any knob
  value, so an autotuner may pick freely. Anything numerics-changing
  (`softmax_precision`) or a contract on the inputs (`attn_scale_prefolded`:
  Q already carries the softmax scale) is an **op attribute** declared in the
  op spec's `python_only_attrs`: never forwarded to C++, a SET value (a bool
  attribute set to `False` counts as unset) makes the node backend-unlowerable
  (`serialize()` and `key()` refuse it), and it surfaces as a graph fact the
  capability rows gate on.

### One kernel per layout class, not per shape (SDPA THD)

A `compile()` of an SDPA template used to pin batch, head extents and every
stride in its fakes, so FlashInfer's serving shapes minted one 2.6 s kernel per
`(b, qh, kh, strides)`: 126 forward kernels in FlashInfer's cuDNN attention
tests. The kernels never needed that — `_host` reads `B / QH / KH` from
`problem_size` at run time and the THD token totals were already `sym_int`.
Under `compile(dynamic_bhk=True)` (THD only) the template rebinds `b`, `qh`,
`kh` (and a padded LSE's `s_max`) to `cute.sym_int()` right after the cache
key is taken, keeps plain ints for the `problem_size` fake, and gives the
metadata / O-descriptor fakes fresh symbols (`SymInt` has no `__add__`); a
packed declared stride is passed as `None` so the compact fake derives it from
the dynamic extents, a padded LSE in a compact dim order passes that order
(`lse_padded_order`), and anything else keeps its static key. The adapter
canonicalizes the key (`b = qh = kh = 0`, `lse_padded_rows = 1`) when the
module offers `dynamic_bhk`. What stays static: `d`, dtypes, masks, the GQA
ratio (`CFG.QH_PER_KH`), paged pool strides, dense (non-THD) shapes. Two DSL
facts shaped this: `and` is staged, so `const_expr(CFG.PACK_GQA and
q.shape[2] != ...)` must nest its constant test outside; a `const_expr` on a
dynamic extent or stride is an error, which is why the padded-Stats store
selects on the fake's RANK (rank-4) and not on `shape[0] > 1`.

### Per-port token origins from the bound ragged offsets (SDPA THD backward, SM80)

A ragged graph binds one ragged-offset tensor per port, and a padded THD layout
(TE's `cu_seqlens_padded`) puts a sequence's rows somewhere other than
`prefix(lengths)`. The SM80 backward reads those values on device (issue
#737). Its existing setup launch, which turns the lengths into the compact
`cu_seqlens`, also writes one **token origin per port and sequence**,
`org_p[b] = ro_p[b] × M_p / ts_p` (`M_p` the port's `ragged_offset_multiplier`,
`ts_p` its token stride in the CALLER's buffer, Int64 arithmetic), into an Int64
`[rows, B]` workspace region with one row per port that binds offsets. No extra
launch; the host only binds the current offset pointers, so the origins follow
the bound values on every execute and CUDA-graph replay.

Two kinds of row origin then coexist. The **internal** packed buffers (the fp32
dQ accumulator, `do_dot`, the GQA dK/dV partials) stay at `prefix(lengths)`,
so their sizing and the masks and loop bounds do not change. The **caller's**
ports are addressed at their origins: the Q/dO and K/V loads, the Stats read,
the direct-bound dK/dV stores, and the O·dO dot, dQ cast and dK/dV fold, which
walk `(sequence, row)` over the envelope and touch `origin + row` for
`row < len[b]` only. Gap rows are never read or written. A staged port (a head
dim inside the flavor envelope) keeps its origins: the staging copy moves every
row in place, which is why origins are computed from the caller's token stride.

`tile_dsl.thd.write_thd_port_origins` / `thd_port_origin` are the shared
helpers; each path materializes only the ports it needs. Whole-token offsets
are a supported-input precondition of the FROST engines, not a restriction of
the cuDNN tensor API, and are not checked on device. When the backend cannot
lower a graph, the Python-side variant-pack order includes each port's ragged
offset tensor, so the offsets reach the engine as bound slots.

### Accept means run

For a python plan, `check_support()` accepted ⇒ `build_plans()` and
`execute()` succeed on the buffers a caller binds as the graph declares them,
and — when the graph has a backend plan — the result matches that plan; a
python-only graph (GDN/KDA/…) has no cuDNN reference and is held to its
engine's own numerics tests instead. Nothing an engine can decide from the
DECLARATION (operand rank, blob size, scalar shape, layout) may refuse a call
after acceptance: it is decided at `check_support`, and the pack hands the
engine the declaration. Buffer capacity is not decidable before execute — the
buffers arrive with the call — so a buffer smaller than its declaration is a
caller error refused at execute, not a decline. `test/python/gemm/frost/test_flashinfer_shaped_gemm.py`
and `test/python/sdpa/frost/test_flashinfer_shaped_sdpa.py` re-declare
FlashInfer's graphs and buffers byte for byte and assert exactly this; a decline
at `check_support` is reported as xfail with the row's reason, a refusal after
acceptance fails. They are the acceptance gate for turning the opt-in rows on
by default.
### The compiled-plan cache

`cute.compile` runs the whole backend once per process for every distinct
kernel — 0.7 s for a FROST GEMM, 2.6 s for an SDPA prefill on SM100 — and the
DSL's own file cache stores only MLIR bytecode, so a process that warms tens
of plans pays minutes at start-up. `cudnn.frost.compiled_cache` keeps the
exported tvm-ffi object of every kernel compiled with `--enable-tvm-ffi` and
reloads it in milliseconds. `compile_cached(fn, *args, cache_key=, symbol=,
**kwargs)` is the drop-in for `cute.compile` at a kernel's compile site. Two
families route through it today: the GEMM templates, with the digest of their
generated source as the key (the full GEMM suites: 5655 tests, 20:53 cold,
1:35 warm), and the SDPA forward / backward templates, with
`template_key(globals(), locals(), "<function>")` as the FIRST statement of
each function that compiles — the file + params digest `template_loader`
records as `FROST_SOURCE_DIGEST`, joined with the function's name and its
arguments, which pin shapes, strides and flags the way the params pin dtypes
and masks (SDPA + GEMM suites: 5867 tests, 53:06 cold, 2:53 warm). An
argument that is not a plain value (a tensor, a device, a stream) makes the
key None and the call compiles as before. The GDN/GDP warmup forwards and GDN2/KDA uncut and piece-chain forwards
also use this cache, with their existing static specialization tuples as keys.
Those tuples include dtype, rank/layout specialization, device, schedule and
gate/state flags; packed token totals remain dynamic. Other linear-attention
compilers and the SDPA adapters'
helper kernels in `api_dsl` still compile without persistent artifacts. A
hit is the same object a miss produced, so the reloaded kernel is called
exactly as the in-process one.

The rules, borrowed from FlashInfer's autotune cache v2 so that a stale
artifact can never be reused by accident:

- **Identity is the whole manifest, hashed.** Frontend version AND a digest
  of every `.py` in the `cudnn` package (a kernel is compiled from the shared
  helpers it imports as much as from its template, and the version does not
  move in a checkout someone is editing — an uncommitted edit lands in another
  directory; a wheel hashes the same every process), cutlass-dsl and tvm-ffi
  versions, the CUDA driver, and the device's name, compute capability, SM
  count and L2 size (FROST bakes the last two into kernels) name the directory
  `<root>/v2/<env_hash>/`. Any change lands elsewhere; an unreadable field is
  hashed as `"unknown"`, never skipped.
- **An entry is reused only under its own embedded key.** `entry.json`
  carries the full key, symbol and signature and is compared on load; the
  object is written first and the record after it (the commit marker), both
  via temp file + `os.replace`, so a crash or a concurrent writer never
  yields a loadable entry without its key.
- **Anything doubtful is a miss**: missing, malformed, mismatched, or an
  object `load_module` refuses (an arch the device cannot run). Never an error.
- **Concurrent cold callers share a compilation on POSIX.** A cache miss takes
  an advisory lock for its environment and artifact key, then checks the cache
  again before compiling. Different keys can compile concurrently; cache hits
  do not acquire the lock. The OS releases it when a compiler exits, including
  after a crash. If locking is unavailable, compilation and best-effort export
  continue without deduplication. Empty lock files live in `<root>/.locks/`,
  outside the prunable environments, and are retained to keep one stable lock
  inode per key while other processes may be waiting. Do not unlink them while
  the cache is in use. Filesystems must support POSIX advisory locking to
  deduplicate callers sharing that cache.
- **A hit and a miss run the same thing.** A reloaded tvm-ffi function is
  positional-only, so it is wrapped with the kwargs wrapper the DSL itself
  uses, rebuilt from the RUNTIME spec the record carries (`arg_names`,
  defaults, keyword-only names) — the Python signature minus
  `cutlass.Constexpr` and env-stream parameters, which do not exist at run
  time. A wrapper built from the Python signature would shift every argument
  after a constexpr one (the fp8 SDPA kernels have one). The miss path
  exports and then reloads, so a bad artifact fails at build time, not at the
  next start-up. Kernels whose in-process object converts raw pointer
  arguments, takes a runtime dataclass argument, or has a default JSON cannot
  carry are not persisted. Constexpr dataclasses are exportable when the DSL
  executor can establish that they are absent from the runtime arguments; their
  configuration must still be part of the caller's specialization key.
- **One object per kernel per process.** In front of the files sits an
  in-process memo keyed by the device a build targets, the live CUDA device the
  compile is issued under (the DSL ties a compiled object's executor to a device
  context; the two agree unless a handle scoped the build to another GPU), the
  key, the symbol and the compile options: a second plan over the same
  kernel in the same process gets the object the first plan got — no trace, no
  compile, no file touched — whatever the on-disk cache's state. A graph that
  builds several plans over one kernel, or a test suite that builds one block
  instance per case, otherwise pays a full JIT per plan (`cute.compile` has no
  memo of its own; with the on-disk cache off, the gated-attention-block
  backward suite -- 109 cases -- went from 855 s to 261 s and from 730 to 100
  compiles on a Rubin development part). A kernel without a key is never
  memoised; a failed compile is not memoised; `clear_memo()` forgets the
  objects.
  `CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO=0` turns the memo off — for a
  test that exercises the reload path itself, or an A/B of the memo.
- Location: `CUDNN_FRONTEND_COMPILED_CACHE`, else
  `$XDG_CACHE_HOME/cudnn_frontend/compiled_plans`; `set_cache_dir()` for a
  caller that owns a workspace (FlashInfer); `CUDNN_FRONTEND_DISABLE_COMPILED_CACHE=1`
  turns it off; `stats()` reports hits / misses / bypassed / invalid / pruned /
  memo_hits / seeded / seed_rejected per process. Bump `_SCHEMA` on any incompatible change.
- **Dead environments are retired.** The manifest hashes the package's source,
  so every edited checkout and every CI commit mints an environment directory
  that will never be hit again — a few hundred MB per commit on a runner with a
  persistent home. A process's first write runs `prune()`: whole environment
  directories go (never single entries), dead schema roots first, then oldest
  first, until the root is under `CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES`
  (4 GiB by default; 0 disables); the process's own environment is never a
  candidate. CI should still point `CUDNN_FRONTEND_COMPILED_CACHE` at a
  job-local directory: nothing there is ever warm across commits, and the cap
  is a backstop, not a policy.

Not yet routed: kernels compiled from real tensors at call time (the
remaining linear-attention `chunk_*` launchers, the SDPA adapters' `_dot_fn` /
`_reduce_fn` / `_setup_fn` helpers): a key for them has to spell the traced
tensors' dtype, rank and dynamic marks; same hook once it does.


---
上一篇：[[cuDNNlatest-UT-09-PythonGraphAndExecutionBackends]]｜索引：[[cuDNN/latest/Utilities/_index|索引]]｜下一篇：[[cuDNNlatest-UT-09-PythonGraphAndExecutionBackends-P3]]
