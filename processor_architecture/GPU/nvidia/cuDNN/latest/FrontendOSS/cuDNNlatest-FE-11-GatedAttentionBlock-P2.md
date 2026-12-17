---
title: cuDNN Latest FE-OSS APIs 11 - Gated Attention Block (SM107)（第 2/7 部分）
source: https://docs.nvidia.com/cudnn/fe-oss-apis/gated_attention_block
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Gated Attention Block (SM107)」（第 2/7 部分）（FE-OSS APIs）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/FrontendOSS
tags:
  - cuDNN
  - nvidia
  - GPU
  - FE-OSS-APIs
  - latest
---

# 11. Gated Attention Block (SM107)（第 2/7 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/fe-oss-apis/gated_attention_block>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 這些 kernel 針對 Blackwell（SM100／SM103／SM120）；指令集背景見 [[PTX/_index|PTX ISA 索引]]。

### Serving: index lists and paged KV

The contract a serving stack writes its shim against. It is ONE contract at the block's two entry points -- the block
itself (`GatedAttentionBlockFwd(..., geometry_with_qsa, paged_kv_page_size=P).execute(..., block_ids=, block_lens=,
k_cache=, v_cache=, slot_mapping=, ...)`: the whole sub-layer from `h` to `out`) and the standalone sparse attention core
behind its stage (4) (`cudnn.sdpa.fwd.sparse_gqa_sm107.SparseGqaFwdDslSm107(q=, k=, v=, o=, lse=, block_ids=, block_lens=,
seq_kv_lens=, top_k=)`: the attention call alone, BSHD operands at the strides its docstring admits) -- the block hands the
index tensors to the core unchanged. Everything below is checked for FORM on the host (dtype, rank, shape, contiguity,
device); every VALUE (an id, a count, a slot, a length) is device data the kernels consume, so a stack's tensors are handed
over as they are: never read back, never converted, never reallocated, graph-capturable.

| the stack hands in | form | meaning |
|---|---|---|
| `block_ids` | int32 `[T, top_k]` with `T = B x S_q` (row `b x S_q + s` is query `s` of sequence `b`), or `[B, S_q, top_k]`; contiguous; int32 ONLY (an int64 list is refused, never converted) | per query, the ids of its SELECTED COMPLETE 4-token blocks, RELATIVE to the query's own sequence: block `k` is that sequence's tokens `[4k, 4k + 4)` -- never a page, a slot or a global token index; the valid prefix then `-1`; order unspecified (a top-k output) |
| `block_lens` | int32 `[T]` / `[B, S_q]`, contiguous; optional | the valid-prefix length per query, consumed on device by the count rule below |
| `QsaSpec.index_list_form` (a declaration attribute) | `None` / `"shared"` / `"per_row"` | the decode mode's list form: one step-0 list per sequence (`[B, top_k]`, `S_q <= 4`) or one list per row (`[B, S_q, top_k]`, any `S_q`); `None` = shared up to four rows, per row past them (caller lists) and per row under the in-block indexer over the pools |
| `top_k` | `QsaSpec.top_k`: any multiple of 4 in `[4, 512]` (512 = the 2048-token budget over 4-token blocks, the default) | the list width; it sizes the kernel's per-query index staging, so a list is exactly `top_k` wide |
| `seq_lens` (block) / `seq_kv_lens` (core) | int32 `[B]`, optional and declared (`seq_lens_present=True`) | the KV length of every sequence; a query sees `min(pos + 1, seq_lens[b])` tokens; `0` = a dead sequence |
| `paged_kv_page_size` (`P`, a declaration attribute) | a positive multiple of 16 -- so 4 divides P and a 4-token block never straddles a page | the write-through: pools `k_cache` / `v_cache` `[num_pages, H_kv, P, D]` (HND compact or NHD by strides) and `slot_mapping [T]` int32 / int64 (flat slot `page x P + offset`; a negative slot writes nothing) -- the next section |
| `block_table`, `kv_lens` | int32 `(B, max_pages)`; int32 `[B]` = the logical KV length INCLUDING the step's new tokens | the paged-READ inputs (decode, and chunked prefill over a cached prefix): REQUIRED under `kv_source="paged"` -- the block-sparse DECODE / extend-with-prefix mode (below, and "Serving: the decode form") |
| `kv_cache_dtype` (a declaration attribute) | `None` (= the activation dtype: bf16 / f16 pools) or `torch.float8_e4m3fn` with per-tensor fp32 `k_scale` / `v_scale` at execute (1-element CUDA tensors, value = code x scale) | the pool's dtype: a bf16 Q over a bf16 pool, or a bf16 Q over an e4m3 pool with the attribute (numerics-changing, hence an attribute) -- the quantizing write-through on the prefill forms, the gathered cast + the d256 decode tile on the block-sparse decode mode at `S_q <= 4` ("Serving: the e4m3 KV cache" below); an fp8 Q is not a served form |
| `return_lse` -> `lse` | fp32 `[B, H_q, S_q]`, optional | `max + log(sum)` in natural log over the query's visible keys; `-inf` on a row with no visible key |

**The count rule -- which entries of a row are read.** For a query at position `pos` of its sequence (dense: the row
index `s`; decode mode: `kv_lens[b] - S_q + j`, below) the kernel derives `n_sel_default = min(top_k, floor((pos + 1) / 4))`
-- the complete blocks the query can see -- and reads `count = min(n_sel_default, clamp(block_lens[t], 0, n_sel_default))`
entries when `block_lens` is given, `n_sel_default` entries otherwise. A `-1` at an index BELOW the count is "no key"
(nothing is attended, the bytes of a zero-filled block still cross the fabric -- a stack whose lists are shorter than the
derived default SHOULD pass `block_lens`); an entry at or beyond the count is NEVER read, valid-looking or not. A negative
or oversized `block_lens` value is clamped, never faulted.

**The open tail block is the kernel's -- never list it.** The incomplete block that closes the query's visible range
`n_vis = min(pos + 1, seq_lens[b])` -- the `n_vis % 4` tokens from `4 x floor(n_vis / 4)` to `n_vis - 1`; for a query
inside its sequence, the `(pos + 1) % 4` tokens from `4 x floor((pos + 1) / 4)` to `pos` -- is always visible and
derived on device from the position and the KV length; a list carries complete blocks only. A listed block lying
entirely past the visible range (strictly past the open one) contributes nothing: its keys are masked one by one against
the position and the KV length, never a fault. The open block itself, listed inside the count, is the violation below --
attended twice.

**A list is a SET of distinct complete-block ids; what happens on a violation.** The contract: distinct ids, each a
complete block of the query's visible range (`4k + 3 <= pos`), the valid prefix then `-1`. The kernel does not check it
(the ids are device data; a check would be a read-back) and does not deduplicate: an id listed twice, or the open block
listed inside the count, is attended TWICE -- the softmax over the multiset, finite and bounded, a wrong number, never a
hang or a fault. The selections both serving stacks produce are top-k outputs over complete blocks, so no served list
violates it; the test tree's detector (`block_ids_contract_violations` in
`test/python/gated_attention_block/cutedsl/gated_block_qsa_reference.py`) rejects both forms, and the kernel suite pins the
twice-attended reading so a change of it is visible.

**Dead rows.** A query with no visible key (`seq_lens[b] == 0`; a decode row of an empty sequence) is `out = 0`,
`LSE = -inf` exactly -- a select on the emptiness predicate, never a scaled residue.

**The identity below 2051 visible tokens, and why there is no dense route under caller lists.** A query with `n <= 2051`
visible tokens has at most 512 complete blocks, so the FULL list makes the sparse core compute dense causal attention (the
same function, summed in another order). The block still ALWAYS runs the sparse core under `index_source="caller"`: it
never reads a list, so it cannot know that a list is the identity, and a dense route would ignore the list -- a different
function, never a knob. Under `index_source="indexer"` the block DOES know: at `S <= 2051` it launches no scorer and hands the
sparse core the identity list as a plan-time constant (below); routing that case to the dense SDPA instead of the sparse core
would be a legal performance knob there, and stays a follow-up.

**The decode mode and the speculative (MTP) rows -- served (2026-10-14): a dense `[B, S_q <= 4]` declaration on the `QsaSpec`
geometry with `kv_source="paged"` ("Serving: the decode form" below).** `S_q <= 4` query
rows per sequence (one new token, or `1 + drafts`), attention over the pools through `block_table` / `kv_lens`. ONE list per
sequence, `block_ids [B, top_k]` (+ `block_lens [B]`), selected at the STEP-0 position `pos_0 = kv_lens[b] - S_q` -- never
replicated per draft row. The visible set of row `j` at `pos_j = pos_0 + j` is DEFINED as (i) the listed blocks, complete at
step 0, inside its causal range, plus (ii) EVERY token from the step-0 tail start `4 x floor((pos_0 + 1) / 4)` to `pos_j`
-- so the block completed between `pos_0` and `pos_j`, which the step-0 list cannot hold, stays visible, the row's own token
included. vLLM's index reuse applies the step-0 list with each ROW's own tail (`tail_start = 4 x floor((pos_j + 1) / 4)`),
which at `pos_j = 4k + 3` has an empty tail and hides block `k` from that row: a strict subset of this set; both are
approximations of a per-row re-selection. The reference oracle takes the step-0 position explicitly (`pos0`); passing
`None` yields the per-row-tail reading, so a shim that needs that parity can pin it. Chunked prefill over a cached prefix
is the same paged-READ mode with one list per new row (`[T, top_k]`) at positions `prefix_len + s`: a dense `[B, S_q > 4]`
declaration on the `QsaSpec` geometry with `kv_source="paged"` takes `block_ids [B, S_q, top_k]` / `[T, top_k]` (the list form
is `QsaSpec.index_list_form`: `None` derives it from `S_q` at declaration -- one per sequence up to four rows, one per row past it --,
`"per_row"` declares one list per row at ANY `S_q`, the step's rows at 1 .. 4 included -- the serving stacks' per-row selection, and the
form the in-block indexer's decode step over the pools binds --, `"shared"` the step-0 list at `S_q <= 4` by name), at any `S_q`.

**The indexer fields.** `QsaSpec.index_heads`, `index_kv_heads`, `index_head_dim`, `index_norm_eps` size the fifth
band of `W_qkvg` -- and `index_kv_heads x index_head_dim` the raw indexer key's write-through pool `index_k_raw` (next
section); under `index_source="caller"` no kernel scores with them, under `index_source="indexer"` they are the scorer's.

**The in-block indexer (`QsaSpec(index_source="indexer", index_band=True)`, bf16).** The block derives the selection
from its own fifth band -- five launches at `T <= 4096` (two compress launches, the scorer GEMM, the radix top-k, the row
sort; one more sort window per further 4096 rows; two casts more under the fp8 indexer cache, below), no kernel of its own: (1) the band's indexer QUERIES, RMSNormed with
`w_iq_norm` (`index_norm_eps`) and partially rotated at the token's position -- the block-compress kernel at pool 1 over
the slab's query columns, bitwise the block's own norm + RoPE chain on those rows (one fp32 pass, one rounding); (2) the
COMPRESSED KEYS -- the band's raw key head mean-pooled in fp32 per complete 4-token block, RMSNormed with `w_ik_norm` and
rotated at the block START position `4j`, one rounding -- the same kernel over the slab's raw-key slice; (3) the
SELECTION -- the indexer scorer `sum_h relu(q_h . kbar_j) / sqrt(index_head_dim)` over the blocks below
`floor((pos + 1) / 4)` and the fused radix top-k (ties to the smaller id) -- `cudnn.ops.qsa_select_forward`, the
DSA compressed-logits path, so the dense `[T, n_blocks]` score tensor is never materialized; (4) the CANONICAL ORDER -- the
top-k's set is reproducible but its slot order is not, and the core accumulates in list order, so each row is sorted (the
selected ids descending, the `-1` padding last) before the core: two executes of the block are bitwise, and the list a caller
gets back is canonical. The list is `[T, top_k]` int32 with exactly the derived count `min(top_k, floor((pos + 1) / 4))` of
valid ids then `-1`, so the sparse core takes it without `block_lens`.

| the stack hands in / gets back | form | meaning |
|---|---|---|
| `w_iq_norm`, `w_ik_norm` | `[index_head_dim]` activation dtype, contiguous, 16-byte-aligned base; REQUIRED | the indexer's two RMSNorm weights in the pre-folded `(1 + w)` form the attention's `w_q_norm` / `w_k_norm` use (the loader's convention) |
| `block_ids` / `block_lens` | -- | REFUSED: the block derives the selection |
| `block_ids_out` | int32 `[T, top_k]` or `[B, S_q, top_k]`, contiguous, 16-byte-aligned base; optional | the block's OWN selection in canonical order (ids descending, then `-1`), written in place (the step-0 list a speculative-decoding caller reuses for the drafted rows) |
| `block_lens_out` | int32 `[T]` or `[B, S_q]`, contiguous; optional | the valid-prefix length of every row of that list, `min(top_k, floor((pos + 1) / 4))` -- the position rule, padding rows included |
| `index_k_compressed` | the indexer cache dtype (`QsaSpec.index_cache_dtype`: the activation dtype by default, `torch.float8_e4m3fn` under the fp8 indexer cache) `[B, >= floor(S / 4), index_head_dim]`, contiguous, 16-byte-aligned base; optional | the compressed-key cache: the compress writes rows `[0, floor(S_b / 4))` of every sequence (its complete blocks) and never touches the rest, so a cache sized for a longer context keeps its later rows |

A storage-offset view of the two norm weights, the cache or `block_ids_out` that starts a few bytes off a 16-byte boundary is refused by
name at `execute`, before any stage runs (the compress and cast kernels move those buffers in 16-byte vectors; the list is the sparse
core's TMA / bulk-copy base) -- the rule the caller-list form applies to `block_ids`.

**The RoPE tables are the attention's own.** The compress reads `cos` / `sin` at row `4j` for block `j` (every block start
is a position of the prefill) and the query norm at row `pos`: no appended block-start table and no position ids. A
decode step's per-token tables do not reach a block start; its compress (the step form of the same kernel) states its own
table-extent rule.

**The identity below 2051 visible tokens.** At `S <= QsaSpec.identity_bound` every query's complete blocks fit the list,
so the selection is the identity: the block launches NO scorer and NO query norm, hands the sparse core a plan-time constant
list (`ids[t, j] = j` below the row's count, `-1` past it; copied into `block_ids_out` on request) and reserves no indexer
workspace; the key compress runs only when `index_k_compressed` is given (a serving cache wants the prompt's compressed
keys whatever its length). Past the bound the block is BITWISE the caller-list block fed its own `block_ids_out`.

**Padding rows and `seq_lens`.** A row at or past its sequence's KV length is scored like every other row (the position
rule); the compressed-key rows past the sequence's complete blocks are zero-filled in the block's workspace per execute, so
such a row's extra candidates score 0 -- a positive visible block always wins, a zero-score tie goes to the smaller
(visible) id -- and the sparse core masks every key past the length anyway. The caller's `index_k_compressed` is not
zero-filled (its rows past a sequence's blocks are the caller's); a padding row's list may name blocks past its range,
which attention never reads.

**The fp8 indexer cache (`QsaSpec(index_source="indexer", index_band=True, index_cache_dtype=torch.float8_e4m3fn)`).** The
compressed keys and the indexer queries as plain e4m3 of the RMSNormed + rotated values (no scales -- the serving stacks' fp8 indexer
cache recipe), scored through `cudnn.ops.qsa_select_forward`'s e4m3 arm: the DSA MXFP8 unified scorer with all-ones E8M0
scale blobs, i.e. `sum_h relu(e4m3(q_h) . e4m3(kbar_j)) / sqrt(128)`. No new kernel: the two compress launches keep writing bf16
(the one-rounding chain) and the FP8 pipeline's per-tensor cast (`sat_e4m3(row x 1.0)` -- round-to-nearest-even, saturating at
448, never a NaN) writes the e4m3 operands into two workspace slots appended after the indexer's seven (every layout without the
attribute is byte-identical); the caller's `index_k_compressed` is then an **e4m3** buffer written by one more cast over the
`floor(S / 4)` rows of every sequence -- under `seq_lens` the rows `[floor(S_b / 4), floor(S / 4))` of a padded sequence receive
ZEROS (the bf16 form leaves them untouched); rows at or past `floor(S / 4)` stay the caller's in both forms. Below the identity
bound only the cache launches run (the bf16 compress into a staging slot, the cast into the cache: two launches where the bf16
form runs one); past it the census is the bf16 indexer's plus two casts (plus the cache cast). The selection is a different
FUNCTION of the inputs (3 mantissa bits: on synthetic activations the e4m3 selection agrees with the bf16 one on 99.0 % of the
blocks at S = 4096, 97.4 % at 32768 and 96.5 % at 131072, every flipped block a rank-boundary flip within ~5 % of the row's top
score; bf16 vs fp32 agrees at 99.8 %), so the dtype is a declaration attribute, never a knob, bf16 the default and the reference;
the model-quality question of serving it is the caller's. The e4m3 block's selection is pinned against the top-k of the fp64
scores of its own e4m3 operands (exact up to ties), against the fp32-operand oracle under the margin rule, and against the bf16
block on the same inputs (the agreement reported, every flip within 8 % of the row's top score); its first execute captures and
replays bitwise (`test_block_qsa_end_to_end.py`). The compress kernel's e4m3 store arm would fold the prefill form's casts away (a lever,
not built: the padded-row zero-fill contract decides).

**At decode over the pools (2026-10-21).** The in-block indexer's DECODE step ("The in-block indexer's DECODE step over the pools"
below) serves the attribute WITHOUT casts: the fused prepare's query + compress arms, the step form and the pool-1 compress STORE e4m3
directly -- each row is the bf16 form's packed words rounded once more by `cvt.rn.satfinite.e4m3x2.f32` (round-to-nearest-even,
saturating at +-448, never a NaN), i.e. **the e4m3 cache is the e4m3 cast of the bf16 row** -- plain e4m3 at unit scale, no scale field
anywhere; the ring stays bf16 (a bit copy). That is the serving stacks' indexer-cache chain and the prefill form's own convention, so a
paged cache a stack primes from the prefill form's e4m3 `index_k_compressed` rows and the step appends is ONE chain, bitwise (the
multi-step cell). The paged scorer reads the e4m3 pair on its fp8 `mma.sync.m16n8k32` arm (128-B rows, 4 k-steps, half the shared-memory
ring; every e4m3 x e4m3 product exact in fp32). `sample_index_kv_cache` / `index_kv_cache` are REQUIRED in the declared dtype (refused both
ways, at declaration and at execute); the `ix_q` workspace slot is carved at 1 B per element (every bf16 carve byte-identical); the launch
census is the bf16 form's (8 fused / 11 unfused; no cast kernel). The oracle is EXACT: the step's set == the fp64 top-k of the kernel's own
e4m3 `(ix_q, kbar)` up to ties, the cache rows bitwise the bf16 twin's cast, fused == unfused, two launches / the first-execute capture
bitwise, the multi-step uniform cache; the bf16-vs-e4m3 agreement is a statistic (every flipped block at the rank boundary). The envelope
publishes `decode.index_cache_dtypes == (bf16, e4m3)`; the e4m3 MAIN pool together with the indexer stays declined (`indexer_e4m3_pool`).
Performance (measured 2026-10-22/23: one exclusive Rubin cc 10.7 GPU, 212 SMs at the locked clock, every arm in one process per cell, A/B/A
CUDA-graph replay; speed-ups positive = faster): the lever of the e4m3 cache over the bf16 cache is the scorer's bytes -- +10.8 % (7.4 us)
of the decode step at B 32 x 128K x S_q 1 (the paged scorer 23.8 -> 16.8 us), +1.6 % geomean over 13 page-16 cells, +4.6 % over the B 32
cells, within +-1 % at B <= 4 except the two B 1 x 8K cells (-1.1 / -1.0 %: the e4m3 path's fixed cost in the small prepare / score /
top-k kernels at a 0.26 MB cache, where halving the bytes buys nothing); the block over the e4m3 cache against the serving baseline's own
fp8 indexer path +7.5 % geomean over those 13 cells; the selection exact up to ties and the cache rows bitwise the bf16 twin's cast on
every measured cell. The e4m3 column is a different function in every table; bf16 stays the default and the reference.

**What it costs.** Past the bound the workspace grows by the indexer's queries (`T x index_heads x index_head_dim x 2` B),
the compressed keys (`B x S / 4 x index_head_dim x 2` B), the list, its sorted copy and its scores (`T x top_k x 12` B), the
row sort's index scratch and the scorer's compact-logits scratch, `~ B x S^2 / 8` fp32 (512 MiB per 32K-token sequence):
the price of one launch pair that never
materializes the dense score tensor; a row-windowed selection bounds it and is the lever for longer prompts.
`compile()` warms the scorer and the top-k at the real shape (their compile keys carry it), so `execute` compiles nothing
and allocates nothing of its own on either indexer-cache dtype (the e4m3 scorer's padded scale prefix is a plan constant);
the one allocator transient on the path is torch's: the row sort's 4 KB index template per 4096-row window (`torch.sort`
builds it even into preallocated outputs; an in-kernel row sort would remove it). The plan
constants (the query prefix, the scratch offsets, the counts, the identity list, the casts' scale word) are built on the host
at `compile()` and uploaded on the launch stream by the first `execute()` after it, never written at `compile()` on the ambient
stream; a CUDA graph that captures a block's FIRST execute records those uploads with their values (constants: a replay
re-writes the same ones), so warm the block up on the capture stream before capturing, as every capture of the block does.
`qsa_select_forward` itself creates its cached constants (the constant head weights, the packed-K row offsets, the e4m3 arm's unit scale
blobs) on the launch stream of the first call that needs them and orders a later call on another stream behind that fill through
an event recorded at the creation (not inside a capture, where no such event can be waited on -- the warm-up rule above covers it);
the head weights and the unit scale blobs are bucketed by power-of-two capacity (one flat allocation per bucket, the scorer handed a
view in the exact packed shape), so a serving process's distinct geometries keep O(log n) such constants resident, never one per shape.

**What the suite asserts** (`test_block_qsa_end_to_end.py`, the two-stage oracle): the selection as a SET against the
top-k of the scores recomputed in fp64 from the kernel's own bf16 queries and compressed keys up to ties; against the
fp32-operand oracle under the MARGIN RULE -- a block in exactly one of the two sets is accepted iff its oracle score lies
within `tol` of the row's k-th oracle score, `tol` the measured perturbation of the scores by the bf16 rounding of the
operands (not a tuned number); the same against the HF-rounding oracle (the pooled key cast to bf16 before its norm); the
queries and compressed keys within one bf16 ulp of the once-rounded fp32 chain; the count rule on every row; and attention
EXACT given the kernel's selection -- the block oracle on the kernel's list within the dense suites' budgets.

**The paged decode scorer (standalone).** The first piece of that decode-step indexer ships on its own:
`cudnn.ops.qsa_select_decode_paged_forward(qi, kbar, block_table, kv_lens, seq_q=1, top_k=512)`
scores a decode step's `seq_q` indexer query rows per sequence (`qi [B x seq_q, index_heads, 128]` bf16) against the compressed
keys of the complete 4-token blocks each row can see, read from the PAGED compressed-key cache the serving stacks keep on the
main block table (`kbar [num_pages, page_size / 4, 1, 128]` bf16: block `j` of sequence `b` is row `j % (page_size / 4)` of page
`block_table[b, j // (page_size / 4)]`; a power-of-two page size of at least 8), and selects the `top_k` per row with the
deterministic radix top-k. Row `s` of sequence `b` sits at position `kv_lens[b] - seq_q + s` and sees
`counts = clamp(floor((pos + 1) / 4), 0, n_blocks_max)` complete blocks; the scorer kernel writes `logits[t, 0:counts[t]]`
(`scale x sum_h relu(qi[t, h] . kbar[b, j])` in fp32: the ReLU-summed, head-reduced indexer score) and the counts on device -- no torch
prologue -- and the top-k returns `block_ids [T, top_k]` int32 in ASCENDING order with `-1` past `block_lens = min(top_k, counts)`
(ties to the smaller id), so two calls are bitwise. A `-1` table entry under a visible block reads as a zero key (logit 0);
a padding sequence (`kv_lens == 0`) writes nothing but its counts (0) and never reads the cache. The scorer kernel alone
(`kernels.qsa_score_paged.compile_qsa_score_paged` / `run_qsa_score_paged`: one warp-level `mma.sync.m16n8k16` per 8 keys x 16 D
over the `seq_q x index_heads` query rows padded to 16 -- the query tile staged once per CTA in shared memory behind one CTA
barrier, the keys streamed by `cp.async` through a per-warp ring into the B fragments -- with an L2 evict-first hint on those copies
where the installed DSL's bundled CUDA compiler is 13.4 or later, i.e. the cu13 toolchain of the 4.8.0 wheel, which the DSL binds only
under a CUDA 13 driver (`l2_hint`, a compile key of the kernel-level entry: `None` = that rule; the 13.3 PTX assembler of the public
4.7.0 cu13 wheel mis-encodes the hinted copy on sm_90 / sm_100 and the 12.9 assembler of the cu12 flavour -- what any wheel, 4.8.0
included, binds under a CUDA 12 driver -- emits the same encoding, so below 13.4 the plain copy is traced -- the same bytes, bitwise the
same logits; `True` forced on such a DSL is a typed decline naming the compiler it found, the wheel and the remedy, the cu13 flavour of
4.8.0 or later under a CUDA 13 driver; `False` the plain copy on any DSL); the programmatic-dependent-launch pair under `use_pdl`) runs
on any CuTe DSL device from sm_80; the
paired selector needs the radix top-k's cc 9.0. The e4m3 pair (`qi` and `kbar`
`float8_e4m3fn`: the fp8 indexer cache) is served since 2026-10-21 by the scorer's e4m3 READ arm -- `mma.sync.m16n8k32 .e4m3` on 128-B rows,
sm_89+, a different selection function chosen by the operands' dtype; a mixed pair is a form error; `units_per_warp` (1 / 2 / 4 / 8 units of 32 compressed rows per warp, default 1) and `use_pdl` are performance knobs of the
entry, `ring_depth` (2 / 4 / 8 n-tiles of keys in flight per warp, default 4) and `l2_hint` of the kernel-level compile -- each the same
function. The entry's module and its helpers import no CuTe DSL: the DSL floor, the `sm_107a` target on cc 10.7 and the radix top-k's
cc 9.0 are typed `NotImplementedError`s raised BEFORE the kernel module is imported, so the import path resolves on the public 4.6.2
wheel too;
`stream` takes a `torch.cuda.Stream`, a raw stream handle or `None` (torch's current stream), and every torch operation of the
call runs on it. The in-block binding of this scorer is the decode indexer's step ("The in-block indexer's DECODE step over the pools"
below, 2026-10-21); the dense-cache form of this selection is a follow-up.

**The CuTe DSL floor.** The Rubin sparse core needs the public `nvidia-cutlass-dsl` 4.8.0 wheel (the `sm_107a`
target); below it `check_support()` raises a typed `NotImplementedError` that names the installed version, BEFORE any
kernel module is imported -- never a `KeyError` from inside the DSL. An `index_source="indexer"` block raises the same
decline already at declaration (the declines paragraph above).

A prefill step with write-through into the stack's pools, the stack's own lists:

```python
import torch
from cudnn.gated_attention_block import GatedAttentionBlockFwd, GatedAttentionBlockGeometry, QsaSpec

geometry = GatedAttentionBlockGeometry(d_model=2560, h_q=24, h_kv=2, d_head=256, rope_dim=64, qsa=QsaSpec(top_k=512))
blk = GatedAttentionBlockFwd(h, w_qkvg, w_q_norm, w_k_norm, cos, sin, w_o, out, geometry,
                             return_lse=True, seq_lens_present=True, paged_kv_page_size=16)
blk.check_support()
blk.compile()
workspace = torch.empty(blk.get_workspace_size(), dtype=torch.uint8, device=h.device)
blk.execute(h, w_qkvg, w_q_norm, w_k_norm, cos, sin, w_o, out, workspace,
            seq_lens=seq_lens,                            # [B] int32: the KV length of every sequence (padding below S)
            lse=lse,                                      # [B, H_q, S] fp32, natural log
            block_ids=block_ids, block_lens=block_lens,   # [B * S, 512] int32 sequence-relative block ids, -1 padded; [B * S] int32
            k_cache=k_cache, v_cache=v_cache,             # [num_pages, 2, 16, 256] pools in h's dtype (HND; NHD by strides)
            slot_mapping=slot_mapping)                    # [B * S] int32 / int64 flat slots (page * 16 + offset); negative = no write
```

How a stack's vocabulary maps onto it (the shim is a renaming, not a conversion):

| the stack has | the block / core takes |
|---|---|
| the top-k output over compressed blocks -- vLLM's `block_indices [num_tokens, 512]` BEFORE its block-to-token expansion, SGLang's `topk_indices [rows, 512]` when its backend keeps block indices | `block_ids`, as is (int32, contiguous); no expansion to token ids |
| the stack's own indexer chain (the `index_qk_proj` GEMM, the compress, the scorer, the top-k) | `QsaSpec(index_source="indexer")`: the block's -- the band in the one projection GEMM, two compress launches, the scorer pair, the row sort; `block_ids_out` / `block_lens_out` hand the list back, `index_k_compressed` fills the stack's compressed-key cache |
| the per-row count -- vLLM's `min(visible_blocks, 512)` (the expand kernel's `complete_blocks`), SGLang's visible-block count of its row ranges | `block_lens` (optional; pass it whenever a list is shorter than the derived default) |
| vLLM's packed `[num_tokens, 2052]` buffer of token ids with the trailing count column | not a served form (the token-id arm is a follow-up) -- keep the block-id output of the top-k |
| `slot_mapping` / `out_cache_loc` | `slot_mapping` (flat slot = page x P + offset; negative = no write) |
| the page table at the stack's page granularity, `seq_lens` | `block_table`, `kv_lens` (the paged-READ mode: `kv_source="paged"`, the pools and the table as declaration samples -- the table CONTIGUOUS) |
| `k_scale` / `v_scale` (the per-layer DEscales of an fp8 KV cache; device tensors) | `kv_cache_dtype=torch.float8_e4m3fn` at declaration, `execute(k_scale=, v_scale=)` as 1-element fp32 CUDA tensors (read on device; a host float is refused) |
| the open tail, the causal mask, the per-row `visible_blocks` clamp | nothing -- the kernel derives all three from the position and the KV length |
| the output gate | nothing -- stage (5) is the block's (`sigmoid(gate)` after the dead-row select); a split merge is internal |

**The decode top-k kernel (standalone today).** `cudnn.gated_attention_block.qsa_topk.qsa_topk_decode(logits, counts, block_ids, *,
cluster_ctas=None, threads_per_cta=None, use_pdl=False, stream=None)` -- the DSL-free host entry: the kernel module
`kernels/qsa_topk_decode.py` behind it imports the CuTe DSL at module scope, so the entry gates the DSL version FIRST and imports the
kernel module lazily (a DSL below the floor reads as a typed `NotImplementedError` naming the version, never as an error from inside
the DSL; `qsa_topk_decode_kernel_module()` hands the gated module, with its plan-time / per-execute split, to an engine) -- selects,
per query row, the top-k block ids of the decode scorer's fp32 logits: `logits [T, n_blocks_max]` fp32 (row `t` scored in columns
`[0, counts[t])`; the columns past them never influence the result -- the kernel may read them, so they must be addressable, which
they are inside the tensor), `counts [T]` int32 (the VISIBLE-block count per row, clamped in-kernel to `[0, n_blocks_max]`; a row with more than
`top_k` visible blocks gets the score-based top-k, a row with at most `top_k` the identity list of every visible block -- so never pass
the list length `min(top_k, n_vis)` as the count: every row with more visible blocks than `top_k` would then read as exactly `top_k`,
take the identity path and return its oldest `top_k` blocks instead of a selection, with no error), `block_ids [T, top_k]` int32 -- the CALLER's buffer, nothing is allocated -- written in
CANONICAL order: the `min(top_k, counts[t])` selected ids strictly descending, then `-1`.  The set is the exact top-k of the fp32 values
(every selected logit at or above every unselected one; a tie at the k-th value keeps the smaller ids), so two launches are bitwise and
the list is the form the sparse core's list stage consumes without a sort.  One thread block per row (`threads_per_cta` 512 / 1024), or
the row split over a thread-block cluster of `cluster_ctas` 4 / 8 / 16 CTAs (1024 threads each; the histogram merged cluster-wide by
`st.async` + mbarrier, no release-ordered cluster barrier): the row's keys stay in registers, ONE 4096-bin histogram over the eight
octaves below the row maximum finds the k-th bin, its candidates are ranked exactly (an all-pairs rank up to 128 of them, narrowing
passes beyond), and a per-warp ballot compaction writes the canonical list.  Both knobs are
performance-only (every served value is the same function, pinned bitwise by the tests; no performance number is quoted until one is
measured on an exclusive GPU).  Typed declines: a CuTe DSL below the floor or without the device's target (the version / target named),
`use_pdl=True` below cc 9.0 (`griddepcontrol` exists from Hopper), a per-CTA shared-memory need above the device's opt-in limit (the
bytes named: `smem_bytes_for(cols_cap, cluster_ctas, threads_per_cta, top_k)` -- the 32 KB histogram plus a pool sized by the
fast path's staging regions (`threads / 32 x (top_k + 128)` words, at most 96 KB) or the fallback's list and ballot words, about
114 KB at 32768 columns x 1024 threads x `top_k` 512, above the 99 KB opt-in limit of some parts, which serve 512 threads); `cluster_ctas > 1` below cc 9.0 (clusters and DSMEM exist from Hopper) or on a public CuTe DSL wheel below 4.8.0 (the cluster
exchanges' vector `st.async` stores fail to compile on the released 4.7.0; the single-CTA form serves and the convenience entry picks it
there).  The declines are read in this order: the DSL floor, the geometry, the device's target, the device gates (clusters / DSMEM and
`griddepcontrol`, cc 9.0), the cluster form's DSL floor, the shared-memory limit -- a device gate before a form's DSL gate, so a part
below cc 9.0 is told what it lacks whatever wheel it runs; `ValueError` on any malformed form -- a cluster size outside
1 / 4 / 8 / 16, a thread count outside the domain (1024 for the cluster form), more than 64 keys per thread, a row block of more than 65535
rows.  The
in-block decode indexer binds it over the paged compressed-key cache ("The in-block indexer's DECODE step over the pools" below,
2026-10-21); the dense standalone selector keeps the radix top-k it binds today.



---
上一篇：[[cuDNNlatest-FE-11-GatedAttentionBlock]]｜索引：[[cuDNN/latest/FrontendOSS/_index|索引]]｜下一篇：[[cuDNNlatest-FE-11-GatedAttentionBlock-P3]]
