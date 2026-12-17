---
title: cuDNN Latest FE-OSS APIs 11 - Gated Attention Block (SM107)（第 4/7 部分）
source: https://docs.nvidia.com/cudnn/fe-oss-apis/gated_attention_block
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Gated Attention Block (SM107)」（第 4/7 部分）（FE-OSS APIs）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/FrontendOSS
tags:
  - cuDNN
  - nvidia
  - GPU
  - FE-OSS-APIs
  - latest
---

# 11. Gated Attention Block (SM107)（第 4/7 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/fe-oss-apis/gated_attention_block>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 這些 kernel 針對 Blackwell（SM100／SM103／SM120）；指令集背景見 [[PTX/_index|PTX ISA 索引]]。

### Serving: the e4m3 KV cache (`kv_cache_dtype`)

**The e4m3 KV cache (`kv_cache_dtype=torch.float8_e4m3fn`, 2026-10-14; bf16 activations).** The serving stacks' `--kv-cache-dtype fp8`
recipe: the pools hold e4m3 codes under per-tensor fp32 DEscales `execute(k_scale=, v_scale=)` (value = code x scale; 1-element fp32
CUDA tensors read on device -- vLLM's per-layer `k_scale` / `v_scale`), a bf16 Q attends over the dequantized rows.  A declaration
ATTRIBUTE beside `paged_kv_page_size` (it changes the write-through's numerics), never a knob; `kv_cache_dtype=None` (or the
activation dtype) is the bf16 / f16 pool as before.  Two served forms, one attribute:

* **The quantizing WRITE-THROUGH** on every form that writes through over the block's own K / V (the dense prefill, QsaSpec or dense;
  the packed prefill is a typed decline until its accept cell lands): after norm + RoPE the post-RoPE K / V rows are quantized per
  tensor -- `code = sat_e4m3(row x (1 / scale))`, one fp32 product and one rounding, the FP8 pipeline's own cast kernel over the slab
  band -- into two compact e4m3 workspace slots and bit-copied into the e4m3 pools through their bf16 views (three launches where the
  bf16 write-through runs one; no new kernel).  The raw indexer key keeps its bf16 pool.  `out` is bitwise the bf16-pool block's (the
  write-through never changes attention); the pool rows are bitwise `(row.float() * (1 / scale)).clamp(-448, 448).to(torch.float8_e4m3fn)`.
* **The block-sparse DECODE mode over e4m3 pools** (`kv_source="paged"` on a dense `[B, S_q <= 4]` QsaSpec declaration -- the shared
  list): stage (4) is the gathered cast + the Rubin d256 DECODE tile -- `kernels/qsa_kv_upcast.py` reads, per (token, KV head) item,
  the sequence's listed 4-token blocks and the open tail over `[0, kv_lens[b])` through `block_table[b]`, dequantizes each e4m3 row
  (`bf16(fp32(code) x scale)`) and writes the visible rows COMPACTED in list order into the workspace scratch `[B x S_q x H_kv, 2, 2176,
  256]` bf16 plus a per-item length (0 = a dead item); the decode tile then runs over that scratch as a plain padded dense SDPA (no
  causal mask -- the gathered rows ARE the visible set -- the per-item length on the KV side only, the group packed, unsplit).  The
  sparse core is never taught fp8.  The mode norms + rotates OUT of place (the tile's per-item Q is a view of the compact normed Q alone:
  `inplace_qkv=None` reads as False there, `fuse_norm_rope` is declined) and gates in its own launch (`blk.gate_fused` False whatever
  `fuse_gate` says); `get_workspace_size()` grows by the scratch (2.2 MB per item) and holds it.

Typed declines (each pinned by `test_block_qsa_fp8_kv.py`): `torch.float8_e5m2` (by name) and any other dtype; the attribute without
`paged_kv_page_size`; `quant` / `save_for_backward` with it (the write-through's own rows); f16 activations; over the pools the EXTEND
form and the dense DECODE form (the paged THD body and the decode tile read bf16 / f16 pools: a dense e4m3 pool needs the tile's in-kernel
dequant arm -- a follow-up), `S_q > 4` (the per-token list form: 2.2 MB of scratch per item), `return_lse` (the tile over the scratch
writes item-major Stats), `decode_split_kv > 1` (unsplit over at most 17 KV tiles per item), `fuse_norm_rope` and an explicit
`inplace_qkv=True`; pools of the wrong dtype at declaration and at execute (both ways); `k_scale` / `v_scale` missing under the
attribute or given without it.  `serving_envelope(...).decode.kv_cache_dtypes` names the pool dtypes served at a geometry / dtype
(`(bf16, e4m3)` on a QsaSpec geometry with bf16 activations, the activation dtype alone otherwise).  Validated on Rubin against the fp32
oracle ON THE DEQUANTIZED POOL (the prefix rows quantized by torch with the per-tensor scales, the step rows the block's own write;
the gated O within atol 2e-2, `cos(out) > 0.999`, dead rows exact, the pools' step rows bitwise the torch cast, two launches bitwise;
the distance to the pre-quantization bf16 oracle reported, no gate): `S_q` 1 .. 4, B 1 / 3 / 4, `kv_lens` up to 20000 with dead and
shorter-than-the-step entries, pages 16 / 32 / 64 on HND / unified / NHD pools, `block_lens` given / absent, the indexer band's raw-key
write-through, the 24 / 2 Flash-Next geometry, the MTP residues, the write-through-only prefill form, the workspace sentinel, the
CUDA-graph replay over new scales / lengths / tables / lists / slots / inputs.  Performance: none claimed (functional cells only); the
unfused e4m3 decode step runs 9 launches against the bf16 mode's 5 -- the quantizing write inside the projection epilogue, the reciprocal
inside the write kernel and the in-kernel dequant are the levers a later change measures.

### Serving: the extend form (`kv_source="paged"`, `token_capacity`)

Every serving prefill of a sequence with a cached prefix -- a chunked prefill, a prefix-cache hit, a speculative verify -- is an
EXTEND step: the step's new tokens are written into the pools, and attention runs over each sequence's WHOLE logical KV range
(its prefix and the new tokens) from the pools, on the bottom-right diagonal. `kv_source="paged"` (appended; `"self"` = the block
as before) declares exactly that on a PACKED declaration:

```python
P, B_max, T_max, max_pages = 16, 128, 2048, 2048        # the kernel block size, the step's sequence / token capacities, the table width
geometry = GatedAttentionBlockGeometry(d_model=4096, h_q=32, h_kv=2, d_head=256, rope_dim=64, causal_bottom_right=True)
blk = GatedAttentionBlockFwd(h, w_qkvg, w_q_norm, w_k_norm, cos, sin, w_o, out, geometry,   # h / cos / sin / out: [T_max, .] token matrices
                             thd=True, num_sequences=B_max, max_seq_len=T_max, cu_seqlens=True, token_capacity=T_max,
                             paged_kv_page_size=P, kv_source="paged",
                             sample_k_cache=k_cache, sample_v_cache=v_cache,          # the pools' [num_pages, H_kv, P, D] shape / dtype / strides
                             sample_block_table=block_table)                           # [B_max, max_pages] int32 (a row slice of a wider table binds)
blk.check_support(); blk.compile()
workspace = torch.zeros(blk.get_workspace_size(), dtype=torch.uint8, device=h.device)  # ZEROED once (the bounded-token contract below)
blk.execute(h, w_qkvg, w_q_norm, w_k_norm, cos, sin, w_o, out, workspace,
            seq_lens=query_start_loc,                 # [B_max + 1] int32 prefix sums of the step's NEW tokens per sequence (zero-length pads)
            k_cache=k_cache, v_cache=v_cache,         # the pools the samples described, EXACTLY (shape and strides; the layout is compiled in)
            slot_mapping=slot_mapping,                # [T_max] int32 / int64: the new tokens' slots; -1 on every pad row
            block_table=block_table, kv_lens=kv_lens, # [B_max, >= max_pages] int32 page ids; [B_max] int32 LOGICAL lengths incl. the new tokens
            num_tokens_live=None)                     # or the step's live token count T_live: the token-indexed stages over T_live rows, no recompile
```

Five launches on ONE stream -- four with `fuse_gate=True`: `(1)+(2)+(3)` the projection with norm + RoPE over all `T_max` rows -- or
over the `T_live` rows of `num_tokens_live` -- (or `(1)` then `(2+3)`), `(4w)` the write-through of the new tokens' K / V at
`slot_mapping`, `(4)` the SDPA over the pools -- query row `i` of a sequence with `q_len` new tokens and logical length `kv_len`
attends keys `k <= i + kv_len - q_len` of `block_table[b]`'s pages; under `fuse_gate=True` its epilogue applies `O *= sigmoid(GATE)`
(the paged body carries the Rubin d256 gate seams, so stage `(5)` is not launched) -- then `(5)` the gate (unfused only) and `(6)`
the out projection. On the plain chain the write is ordered before the read by STREAM order alone: no kernel on the chain
launches as a programmatic dependent launch (pinned by `test_block_serving_extend.py`), so a kernel that adopts PDL after a pool
write must wait on its dependent grid before its first K / V load. The EXTEND form's `use_pdl` default is `False` (the measured default
is the DECODE form's, "Serving: the decode form"); under `use_pdl=True` the switch is PER STAGE: the write-through
(and the norm + RoPE pass, the separate gate) launch with the programmatic-stream-serialization attribute and their `griddepcontrol`
pair, while the paged prefill tile -- which carries no sites -- launches plain, so that link serializes and the read still follows the
write; `blk.pdl_stages` names the stages that took the attribute (never `"sdpa"` on this form), `blk.use_pdl_effective` is False,
and `serving_envelope().extend.pdl_stages` says so before anything is declared.

| appended | contract |
|---|---|
| `kv_source` | `"self"` (default) or `"paged"`; `"paged"` requires `paged_kv_page_size > 0`, `thd=True`, `geometry.is_causal=True` and `geometry.causal_bottom_right=True`, bf16 / f16 activations, inference (`save_for_backward=False`), `return_lse=False`, `fuse_gate` as declared (`True` folds stage (5) into the paged SDPA's epilogue), `window_left=-1`, `window_right` unbounded or 0, no `QsaSpec`, `d_head=256`; every other combination is a typed decline naming the feature (`GatedAttentionBlockFwd.serving_envelope` lists them) |
| `token_capacity` | THD only; `None` = the tight contract (lengths sum to `T`), an int = the BOUNDED form and must equal the samples' packed row count `T`: a step's lengths may sum to `T_live <= T`; rows `[T_live, T)` are pad rows -- finite `h` / `cos` / `sin`, slot `-1` (never written to the cache), never attended; their `out` rows are UNSPECIFIED but finite given finite inputs. Zero the workspace once and slice `out[:T_live]`: an unwritten `o` row then reads `0`, so pad rows of `out` are exactly `0` until a later, longer step overwrites those `o` rows (the `o` slot is aliased by no other stage's scratch -- pinned). Refused with `save_for_backward` (the backward's weight-gradient GEMMs contract over every row) |
| `sample_k_cache`, `sample_v_cache`, `sample_block_table` | REQUIRED under `kv_source="paged"`, refused otherwise: the pools' `[num_pages, H_kv, P, D]` shape / dtype / strides (the three stride patterns of the write-through, K and V of one HND / NHD kind, every non-innermost stride a 16-byte multiple) and the `[num_sequences, max_pages]` int32 block table (its row stride is free -- a `[:, :max_pages]` slice of a wider table -- and compiled in); the logical `S_kv` the tables may address is `max_pages * P` |
| `block_table` (execute) | `[num_sequences, >= max_pages]` int32 on `h`'s device, the page axis contiguous, the row stride as declared; row `b` lists sequence `b`'s pages in logical order (the serving stacks' NULL block `0` for a padded entry); read on device |
| `kv_lens` (execute) | `[num_sequences]` int32 contiguous: each sequence's LOGICAL KV length INCLUDING this step's new tokens (`prefix + q_len`); `0` = a padded entry (no keys: its `out` rows, if it has any, are exactly `0`); read on device |
| `k_cache`, `v_cache` (execute) | the pools, matching the samples EXACTLY (shape and strides; another page count or layout is another plan). Rows past `kv_len` inside a sequence's last live page may hold stale values but must be FINITE (a serving pool is zero-initialised); pages past the live page count are never read |
| `num_tokens_live` (execute, appended, the bounded form only) | the step's LIVE token count `T_live` as a HOST int; `None` (default) = the declared capacity, every stage over all `T_max` rows as before. With an int the projection (+ norm + RoPE), the cache write, the gate and the out projection run over `T_live <= T_max` rows with NO recompile (their kernels take the token count symbolically; the SDPA keeps the declared geometry and reads the live total from `seq_lens` on device, so the lengths must sum to `T_live`); `h` / `cos` / `sin` / `slot_mapping` / `out` may carry the declared `T_max` rows (the first `T_live` are read / written) or EXACTLY `T_live` rows -- a serving stack hands `hidden_states[rows]`, `output[rows]` and `slot_mapping[rows]` directly, with no staging copy -- and rows `[T_live, T_max)` of `out` are left UNTOUCHED (not written: slice nothing, or keep them as they were). Typed before any launch: a block declared without `token_capacity` refuses it by name, `T_live` outside `[1, T_max]` names the bound (`T_live > T_max` is the decline: more tokens are another declaration), a quantized pipeline and a dense projection on the graph route (a bounded block declared without `kv_source="paged"`) decline. A CUDA-graph capture bakes the host int into the captured launches: a replay serves the live count it was captured with, so a serving stack captures ONE graph per live-count bucket and pads a shorter step to the bucket (finite `h` / `cos` / `sin` pad rows, slot `-1`); the uncaptured EXTEND steps are where the count removes the staging copies |

`GatedAttentionBlockFwd.serving_envelope(geometry, dtype, device) -> ServingEnvelope` is the static envelope a serving stack's
init-time dispatch predicate reads instead of catching exceptions: the device / DSL facts, and per form (`extend` and `decode`,
described under "Serving: the decode form" below) whether it is served for that geometry and dtype (`served` / `reason`), the declaration it
requires, the validated page sizes and pool layouts, the dtypes, and `declines` -- every typed decline the form raises at
declaration with its exact message, read off the same table the constructor raises from, so no declaration-time decline escapes
the envelope.

Validated on Rubin (cc 10.7) at pages 16 / 32 / 64 / 128 on all three pool layouts, bf16 and f16, with vLLM-shaped buffers: padded
entries (`kv_len = 0`, the NULL block `0`, slot `-1`), prefixes ending mid-page, tail tiles, one / three / four / eight KV tiles, pads at the
end and in the middle of the packing, a row-sliced block table, the 2-chunk extend and the prefix-hit step against the single-shot oracle
within the dense suite's budget (`cos >= 0.999` on `out`, `atol 2e-2` on the gated O), live rows bitwise between a bounded and a tight
declaration, and -- with the projection GEMM driver's capture-safe route in the tree -- a CUDA-graph capture of the first execute replayed
over new lengths / tables / slots; `num_tokens_live` at T_live 412 and 300 of T_max 512: the live rows bitwise the capacity launch and the
rows past them untouched, the token tensors at exactly T_live rows bitwise too, a capture at T_live 412 replaying bitwise and serving the
padded next chunk; the three Qwen3.5-397B tensor-parallel shards (16 / 1, 8 / 1, 4 / 1 over `d_model` 4096, one replicated
KV head -- the table under "Qwen3.8 family" above) each with one EXTEND step at pages 16 / 32 / 64 and one DECODE step at the same
pages -- the rows of the support-matrix
tracker's `Rubin d256 gated attention block -- serving forms` section; the standalone adapter's own paged-prefill contract applies to the
pools (`docs/operations/Attention.md`, "Paged attention").

### Serving: the decode form (`kv_source="paged"` on a dense `[B, S_q]` block)

A decode step hands the attention sub-layer `B` sequences' NEW tokens -- one each, or `1 + num_spec` with speculative
decoding -- whose keys and values live in the paged cache. `GatedAttentionBlockFwd(sample_h [B, S_q, d_model], ...,
paged_kv_page_size=P, kv_source="paged", sample_k_cache=, sample_v_cache=, sample_block_table=)` declares that form: the
step's tokens are written through (4w) and stage (4) attends, per sequence, over the first `kv_lens[b]` keys of the pages
`block_table[b]` lists -- the prefix AND the step's own tokens -- on the bottom-right causal diagonal (the step's rows are
the LAST rows of a `kv_lens[b]`-key sequence; `geometry.is_causal=True` therefore needs `geometry.causal_bottom_right=True`;
`geometry.window_*` are not served). The batch is UNIFORM (`S_q` rows per sequence; a serving stack's padded entry is
`kv_lens = 0` + block table row `0` + slot `-1` and yields `out` rows exactly `0`, nothing written to block `0`). The
pipeline is `(1)+(2)+(3) -> (4w) -> (4) [+ combine] -> (5) -> (6)` -- past decode row counts. **At decode row counts (`B x S_q <= 128`,
the small-M projection route's bound) a `fuse_norm_rope=True` declaration LOWERS stage (1) to the unfused chain**, `(1) -> (2)+(3) -> (4w)
-> (4) [+ combine] -> (5) -> (6)`: the small-M route's slab GEMM and the norm + RoPE pass with the paged write-through folded in --
**`fuse_cache_write_small_m`** (appended; `None` = auto): the post-RoPE K / V rows go to the pools from the norm + RoPE kernel's own tiles
(the V band rides the launch, the pools bitwise the separate write) at `B x S_q < 128` rows or at `S_q = 1` (measured to B 128; past it
the rule is reachable only under an explicit `fuse_norm_rope=False`, the C0 lowering handing rows > 128 to the fused fork), the separate
cache-write launch at `B x S_q >= 128` with `S_q > 1` and wherever an explicit `fuse_cache_write=False` asks for it by name (the request
outranks the AUTO fold) -- six launches with the split combine (seven with the separate write) instead of
the 256-wide fused fork, which pads the step's handful of rows to one token tile and streams the slab weight from a quarter of the SMs (the
measured B 1 .. 32 decode step is faster on the unfused chain). The write-through rule is the measurement on a 212-SM cc 10.7 part: the arm
wins on every B 1 .. 4 cell (+1.1 .. +3.2 % per step on the plain chain, +2.4 .. +4.9 % with PDL on) and at B 32 / 128 x `S_q = 1`, and
loses 0.7-2.7 us per step at B 32 .. 128 x `S_q = 4` (128-512 rows); `True` / `False` pin either arm wherever the arm is served (`True` is a
typed decline on the fused fork, a quantized pipeline, the e4m3 cache, an indexer band, the EXTEND form), `blk.cache_write_in_norm_rope`
reads back what runs, `CACHE_WRITE_SMALL_M_DEFAULT_MAX_ROWS` is the bound. `fuse_norm_rope` stays what was declared,
`blk.fuse_norm_rope_effective` reads back what runs (`cache_write_fused` follows it: the write-through arm lives in the fork), and
`fuse_norm_rope_small_m=True` (a declaration knob, appended; performance-only, the same function either way within the fp32 roundings of two
kernels) keeps the fused fork as declared -- the A/B's control arm; so does an explicit `fuse_cache_write=True` (the write-through arm lives
in the fork, and the request outranks the AUTO lowering: `fuse_norm_rope_effective` reads True, `cache_write_fused` True); only the explicit
contradiction `fuse_norm_rope_small_m=False` + `fuse_cache_write=True` is a typed decline, naming both knobs. bf16 / f16, no indexer band,
16-bit pools, the dense DECODE form only: the EXTEND form, the block-sparse mode and the quantized pipelines
run `fuse_norm_rope` as declared.

**Programmatic dependent launch is the form's default on its decode-tile routes on cc 10.7** (`use_pdl=None` -> True;
`DECODE_PDL_DEFAULT_CCS` names the measured parts and every other part reads False until measured there; `use_pdl=False` is the plain
chain anywhere, `True` the switched chain where it is served): the norm + RoPE pass, the separate cache write, the separate gate, the
decode tile and its split combine launch with the programmatic-stream-serialization attribute and carry their `griddepcontrol` pair (a
wait before the first read of a predecessor's output, a release after the prologue), bitwise the plain chain eagerly and under capture;
the FROST GEMM stages -- the slab GEMM, the out projection and its split-K reducer -- launch with the attribute whatever the switch says
(their templates' own constant), so a `use_pdl=False` chain still holds three programmatic launches. `blk.use_pdl` is the resolved switch,
`blk.use_pdl_requested` the declaration (`None` = auto), `blk.pdl_stages` / `blk.use_pdl_effective` count the switched stages only, and
`serving_envelope().decode.pdl_default` says what auto resolves to on a part before anything is declared (`False` wherever the form is not
served -- another part, an unserved dtype; the per-step reading is `decode.pdl_default and
decode.route(s_q, batch).pdl_capable`, a prefill-route step launching plain).  **The block-sparse decode mode takes the switch too**
(a `QsaSpec` geometry over bf16 / f16 pools): under `use_pdl=True` the sparse core launches with the attribute and carries its
`griddepcontrol` sites (every role's wait before its first read of a predecessor's output -- the slab, the pools, the block list, the
lengths, the table -- and no explicit release: the CTA exit triggers the dependent grid at the core's completion, the placement measured
on the cc 10.7 class, where a release at the core's prologue left the split combine's CTAs resident through the core's whole run and
cost 3.2-4.4 us per step at `B <= 4`) and its split combine takes the pair, bitwise the plain chain eagerly
and under capture (the first execute of a fresh switched declaration, captured with no warm-up, replays bitwise the eager plain chain);
`blk.pdl_stages` then names `sdpa_sparse` (the `sdpa` kind) beside the norm + RoPE pass, the write-through and the separate gate.  Its
AUTO reading stays `False` (`SPARSE_DECODE_PDL_DEFAULT_CCS`, empty: a part enters it only with a measurement meeting the flip bar of
>= 1.0 us and >= 5 % per step at B 1 x 8K and B 1 x 32K; the 212-SM cc 10.7 class read +2.1 % / 0.80 us and +4.1 % / 1.54 us there,
+2.6 % geomean over the B <= 4 cells and no cell slower -- a gain below the bar, taken through the explicit `use_pdl=True`), and `use_pdl=True` with `thd=True` on a `QsaSpec` geometry is a typed decline (the packed form reads the setup
launch's metadata above every role wait). Measured on a 212-SM cc 10.7
part: 1.1-1.5 us per decode step at B 1 (B 1 x KV 4K +5.0 %, 32K +4.0 %, 128K +2.5 %; +2.8 % geomean over the B 1 .. 4 cells), flat within
the control pair where the tile dominates; with the write-through folded in, B 1 x KV 4K 32.3 -> 29.3 us (+10.2 %) against the plain
seven-launch chain. The fused kernel the stage runs is a declaration fact:

The route is TABLE-DRIVEN (the default policy, `decode_route_policy="single_unit"`): ONE ordered table of the Rubin decode tile's
single-unit widths, `config_sm107.D256_DECODE_SINGLE_UNIT_Q_TILES = (16, 32, 64)` (the 64-column tile landed 2026-10-15: four
softmax groups, one unit of up to 64 packed rows, admitted for every packed group of this form -- paged under the bottom-right
causal mask), and ONE rule -- packed rows `S_q x group` within the widest width ride that width in ONE token unit, the KV streamed
once per (sequence, KV head); past the table the step rides the paged d256 PREFILL tile with the whole group packed (one Q tile per
sequence and KV head: the KV streamed once) wherever that tile packs the group -- a group dividing its 128 rows -- AND the step fills
the part: that tile is one UNSPLIT CTA per (sequence, KV head), so it needs `B x H_kv >= DECODE_PREFILL_ROUTE_MIN_CTAS` = 64 CTAs
(measured on the Rubin performance class at 32 / 2, `S_q = 8`, kv 32K: 330.6 us at B 1 against 58.7 on two 64-column units; 389.9 at
B 32 against the two units' 472.6); below the fill, and for a group it cannot pack (12 = 24 / 2), the step keeps the decode tile's
token-unit arm (up to two units of the 64-column tile, two streams, split over the part by the decode split model) and its unpacked
arm past that, the fewest streams any kernel offers a step that keeps the part busy (the prefill tile stays wherever no two-unit route
holds the step, whatever the batch). `DecodeRoute.kv_streams` names the KV streams per (sequence, KV head), `DecodeRoute.tile` /
`policy` / `q_tile_max` / `batch` which kernel ran under which policy, width cap and batch (`decode_route(geometry, S_q, batch=)`;
the envelope's `routes` are the reading without a batch, `serving_envelope().decode.route(S_q, batch=)` the one at a batch):

| `(group = H_q / H_kv, S_q)` | stage (4) | `decode_route(geometry, S_q)` |
|---|---|---|
| `S_q x group` within a width of the table `(16, 32, 64)` | the Rubin d256 **decode tile** (`sm107/decode_d256_f16.py`, the swap-AB tile at that width), the whole group packed, ONE token unit | `tile = "decode_d256_f16"`, `n_q` 16 / 32 / 64, `token_units = 1`, `kv_streams = 1`, `pack_gqa = True` |
| past the table, a group dividing 128 (16 = 32 / 2 and 16 / 1, 8 = 8 / 1, 4 = 4 / 1, 32 = 64 / 2, ...) with `S_q x group <= 128`, the step filling the part (`B x H_kv >= DECODE_PREFILL_ROUTE_MIN_CTAS` = 64) or no two-unit route holding it | the paged d256 **prefill tile** (the shared `sm100/prefill_d256_f16.py` body on its paged THD arm: the EXTEND form's binding at the dense step's `(B, S_q)` envelope, the whole group packed, unsplit, the gate in its epilogue): one Q tile per (sequence, KV head) | `tile = "prefill_d256_f16"`, `n_q = 0`, `token_units = 0`, `kv_streams = 1`, `pack_gqa = True`, `batch` = the declared batch |
| past the table, below that fill (32 / 2 at `S_q` 5 .. 8 under 32 sequences, 8 / 1 at 9 .. 16 and 4 / 1 at 17 .. 32 under 64), a group the prefill tile cannot pack (12), or a step past its 128 rows: up to two TOKEN UNITS of `64 // group` tokens (24 / 2 at `S_q` 6 .. 10) | the 64-column decode tile in token units, `ceil(S_q / (64 // group))` CTAs per (KV head, sequence, split), each streaming the KV range once, split over the part by the decode split model | `n_q = 64`, `token_units = 2`, `kv_streams = 2`, `pack_gqa = True` |
| ... and past two units, up to `S_q = DECODE_MAX_ROWS = 32` (32 / 2 from `S_q` 9, 24 / 2 from 11, 8 / 1 from 17, 24 / 4 from 21; 64 / 2 from 5, 128 / 2 from 3) | the decode tile UNPACKED (the SDPA adapter's own rule, the arm every group had before the table landed): one Q head per CTA, one token unit, `S_q` live rows of the 16-column tile (to 16 tokens) or the 32-column tile (17 .. 32) -- declared, unmeasured | `n_q = 16` / `32`, `token_units = 1`, `kv_streams = group`, `pack_gqa = False` |
| MHA (`group = 1`), `S_q <= 32` | the 16-column tile unpacked (the bit-exact unpacked fold; the 32-column tile from 17 tokens) | `n_q = 16` / `32`, `kv_streams = 1`, `pack_gqa = False` |
| `S_q > 32` (`DECODE_MAX_ROWS = DECODE_MAX_S_Q`) | NOT served -- a typed `NotImplementedError` at declaration (the `decode_rows` row): a longer dense step over the pools is the EXTEND form's PACKED (`thd=True`) business; `DECODE_PREFILL_TILE_ROWS = 128` bounds the prefill route only (past it the token-unit and unpacked arms, never a decline) | `tile = None`, `reason` set |
| `decode_q_tile_max=16` at 17 .. 32 tokens | NOT served -- the cap holds the table below the 32-column tile the unpacked step needs: honoured, never widened (a typed decline naming the cap; the envelope's `routes` predict it) | `tile = None`, `reason` names the cap |

Which `S_q` rides which tile at the served geometries (the default policy; `S_q` 1 .. 8; "prefill" = the prefill tile where the step
fills the part, `B x H_kv >= 64`, and two units of the 64-column tile below it):

| geometry (group) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 32 / 2, 16 / 1 (16) | tile 16 | tile 32 | tile 64 | tile 64 | prefill / tile 64 x 2 units | prefill / tile 64 x 2 | prefill / tile 64 x 2 | prefill (128 rows) / tile 64 x 2 |
| 24 / 2 (12) | tile 16 | tile 32 | tile 64 | tile 64 | tile 64 | tile 64 x 2 units | tile 64 x 2 units | tile 64 x 2 units |
| 8 / 1 (8) | tile 16 | tile 16 | tile 32 | tile 32 | tile 64 | tile 64 | tile 64 | tile 64 |
| 24 / 4, 6 / 1 (6) | tile 16 | tile 16 | tile 32 | tile 32 | tile 32 | tile 64 | tile 64 | tile 64 |
| 4 / 1 (4) | tile 16 | tile 16 | tile 16 | tile 16 | tile 32 | tile 32 | tile 32 | tile 32 |
| 64 / 2 (32) | tile 32 | tile 64 | prefill / tile 64 x 2 | prefill (128 rows) / tile 64 x 2 | unpacked (160 rows, 32 streams) | unpacked | unpacked | unpacked |

Under `decode_q_tile_max=32` (the route before the 64-column tile landed, value for value -- the perf A/B's "develop behaviour"
arm): 32 / 2 rides the prefill tile from `S_q` 3 (below the fill: two units of the 32-column tile at `S_q` 3 / 4, the prefill tile at
5 .. 8 where two units hold no more than 4 tokens); 24 / 2 two units of the 32-column tile at `S_q` 3 / 4 and the 16-column tile
UNPACKED (12 streams) at `S_q` 5 .. 8; 8 / 1 the prefill tile from `S_q` 5 (below the fill two units of the 32-column tile to `S_q` 8);
24 / 4 two units of the 32-column tile at `S_q` 6 .. 8.

`decode_route_policy="token_units"` (a declaration knob, appended; `None` = `"single_unit"`) is the SDPA adapter's own route
verbatim -- the widest admitted width in up to two token units for every packed group past the table (32 / 2 at `S_q` 5 .. 8:
two units of the 64-column tile, two streams), then the unpacked tile, whatever the batch -- the other arm of the two routes' A/B
(below the prefill route's fill the two policies coincide; at the fill the default policy takes the prefill tile and
`token_units` keeps the two units); `decode_q_tile_max` (a declaration knob, appended; `None` = the whole table, `32` = the
measured widths) caps the table under either policy; `decode_route(geometry, S_q, policy=, max_q_tile=, batch=)` and
`serving_envelope(..., decode_route_policy=, decode_q_tile_max=)` read them. The CLAIMED envelope is `1 <= S_q <= DECODE_CLAIMED_MAX_S_Q = 4` on the PACKED decode tile at a
width up to `DECODE_CLAIMED_MAX_N_Q = 32` (`DecodeRoute.claimed`: the measured cells -- 24 / 2 and 32 / 2 at `S_q <= 2`, and at
`S_q` 3 / 4 under `decode_q_tile_max=32`); the served envelope runs to `S_q = DECODE_MAX_S_Q = DECODE_MAX_ROWS = 32` (the unpacked
arm's widest step; an MTP verify step of up to 8 tokens rides the one- and two-stream routes), and the 64-column tile's cells, the
prefill route, the token-unit cells past `S_q = 4` and the unpacked arm are routed and declared, unmeasured (the 64-column tile is
bitwise the two-unit 32-column form at the same split: the SDPA suite's cross-form pin, repeated at the block level). The tail
tile READS the pool rows past `kv_lens[b]` -- the last page's stale rows, and block `0` for the pages a short row does not list
-- and masks them to `P = 0`: they contribute nothing as long as they are FINITE, as a zero-initialized cache's are (a NaN
there is `0 x NaN`). On the decode tile the plan is a split-KV plan whenever the SDPA
heuristics' decode split model says so (`decode_split_kv=None`: an under-full launch splits until its K / V streams
saturate HBM; `decode_split_kv=<int>` pins it) -- fp32 partials in the block's workspace (`get_workspace_size()` holds
them) and ONE combine launch -- and `fuse_gate=True` then rides the split COMBINE: the tile has no gate seams, the combine
multiplies the merged fp32 value by `sigmoid(G)` before the single cast (FROST's one-rounding convention; the split is
floored at 2 under the gate). On an unsplit decode tile the gate is its own launch, stage (5):
`blk.gate_fused` says which runs; `fuse_gate` stays what was declared. On the prefill route the paged body runs UNSPLIT
(`decode_split_kv` must be `None` or 1: a pinned split there is a typed decline) and `fuse_gate=True` rides its epilogue, as on
the EXTEND form (`gate_fused`, no separate launch).

The decode split model behind `decode_split_kv=None` (`cudnn.sdpa.fwd.heuristics.choose_decode_tile_split_kv`, the same
function the SDPA graph API uses for a standalone decode graph; the block hands it the route's token units, the declared
`max_kv_len`, the part's SM count, the tile's width and the step's `(B, H_q, S_q)`) is fitted on the Rubin performance class: it
prices a CTA's KV stream per tile WIDTH (the 64-column tile streams a KV range in about three quarters of the time of two
32-column units, which is why the route takes it wherever two units would be needed), charges a launch of more CTAs than SMs
its tail WAVE in full (a CTA streams its chunk serially, so 256 CTAs on 212 SMs cost two waves, not 1.2) and therefore offers
the splits that fill one wave -- 3 / 5 / 6 / 7 beside the powers of two -- and prices the combine by the kernel the launch takes:
the decode-grid combine kernel (flat in the split count) on a small grid from split 8 on and on any grid inside its bound from
split 32, the lean kernel otherwise, the form pinned at compile. The block reads the model's eager-safe choice (the split path's
second host launch charged against its saving); `decode_split_kv` stays the one performance knob of the form -- the same function
under every value, measured or not -- so a replaying stack whose optimum differs pins it.

| input | shape / dtype | contract |
|---|---|---|
| `sample_k_cache`, `sample_v_cache` (declaration) | `[num_pages, H_kv, P, D]` views in the activation dtype: HND compact, NHD by strides, or the two halves of a unified `[num_pages, H_kv, P, 2D]` row (K at `+0`, V at `+D`), both of ONE layout kind | REQUIRED under `kv_source="paged"`: the strides are compiled into the SDPA's TMA descriptors; `execute`'s pools must be these views (shape AND strides) |
| `sample_block_table` (declaration) | `[B, max_pages]` int32, the page axis contiguous, ANY row stride -- a row slice of a stack's `[num_reqs, max_blocks_per_req]` table binds as a view | REQUIRED; `max_pages * P` bounds the logical KV length |
| `max_kv_len` (declaration) | int, `kv_lens[b] <= max_kv_len <= max_pages * P` | optional; the masks' clamp and the split model's extent; `None` = `max_pages * P` |
| `decode_split_kv` (declaration) | `None` or an int `>= 1` (`> 1` on the decode tile only; the prefill route runs unsplit) | the one performance knob of the form: the same function under every value |
| `decode_route_policy` (declaration) | `None` (= `"single_unit"`) or `"token_units"` | the route policy (the table above / the adapter's token-unit route): a performance-only knob, the same function under either; `DecodeRoute.policy` reads it back, `DecodeRoute.batch` the batch the default policy's prefill-route fill (`DECODE_PREFILL_ROUTE_MIN_CTAS`) was read at |
| `fuse_norm_rope_small_m` (declaration) | `None` (= the lowering at `B x S_q <= 128`, unless `fuse_cache_write=True` asks for the fork's write-through arm), `True` (the fused fork as declared) or `False` (the lowering, explicit; with `fuse_cache_write=True` a typed decline) | whether the fused norm + RoPE projection runs at decode row counts when `fuse_norm_rope=True`: a performance-only knob; `blk.fuse_norm_rope_effective` reads back what runs; refused with `fuse_norm_rope=False` and off the dense DECODE form |
| `decode_q_tile_max` (declaration) | `None` (= the whole table `(16, 32, 64)`) or a width of it (`32` = the route before the 64-column tile landed) | the width cap on the decode tile's single-unit table: a performance-only knob, the same function under every width; `DecodeRoute.q_tile_max` reads it back and the compiled width is pinned against the route at `compile()`; a cap held below the width an unpacked step needs is a typed decline naming it |
| `use_pdl` (declaration) | `None` (default = auto: `True` on the DECODE form's decode-tile routes for the bf16 / f16 block on the parts of `DECODE_PDL_DEFAULT_CCS` -- cc 10.7, the measured part --, `False` everywhere else), `True` or `False` (explicit, honoured on every part) | programmatic dependent launch over the chain: a performance-only knob (bitwise the plain chain, eagerly and under capture), bf16 / f16 only (an explicit `True` is a typed decline with `quant`, the e4m3 KV cache (`kv_cache_dtype=torch.float8_e4m3fn`), and with `thd=True` on a `QsaSpec` geometry; auto reads `False` there and never `True` where the explicit `True` is refused -- pools in the activation dtype, `kv_cache_dtype=None` or that dtype, are the bf16 / f16 block). PER STAGE: the norm + RoPE pass, the separate cache write, the separate sigmoid gate and the decode tile with its split combine take it -- or, on a `QsaSpec` geometry, the block-sparse core with its split combine (`sdpa_sparse`; served since 2026-10-21, auto `False` there until measured: `SPARSE_DECODE_PDL_DEFAULT_CCS`); the paged prefill tile of the prefill route carries no sites and launches plain (the link serializes, correct by PDL's semantics), so auto stays `False` on that route; the FROST GEMM stages launch with the attribute regardless. `blk.use_pdl` is the resolved switch, `blk.use_pdl_requested` the declaration, `blk.pdl_stages` / `blk.use_pdl_effective` read back what launched with the attribute, `DecodeRoute.pdl_capable` says it per route, `serving_envelope().decode.pdl_stages` / `.pdl_default` (the latter for a served form: `DECODE_PDL_DEFAULT_CCS` on the dense form, `SPARSE_DECODE_PDL_DEFAULT_CCS` -- empty until measured -- under the block-sparse mode; the per-step reading is `decode.pdl_default and decode.route(s_q, batch).pdl_capable`) and `.extend.pdl_stages` per form |
| `fuse_cache_write_small_m` (declaration) | `None` (default = auto: the paged write-through folded into the norm + RoPE launch at `B x S_q < CACHE_WRITE_SMALL_M_DEFAULT_MAX_ROWS = 128` rows or at `S_q = 1`, the separate launch at 128+ rows with `S_q > 1` -- the measured rule -- and under an explicit `fuse_cache_write=False`, the separate launch asked for by name), `True` (folded in; a typed decline where the arm is not served; the strongest request, followed beside `fuse_cache_write=False` too) or `False` (the separate launch) | where the paged write-through runs on the DECODE form's UNFUSED chain (the lowered `fuse_norm_rope=True` declaration or `fuse_norm_rope=False`): bf16 / f16, no `quant`, no indexer band, 16-bit pools, the TMA norm + RoPE kernel; a performance-only knob (the pools and the slab bitwise either way, one launch fewer); `blk.cache_write_in_norm_rope` reads back what runs, the stage list loses `"cache_write"` under the arm |
| `block_table` (execute) | `[B, max_pages]` int32 at the declared strides; `0` = the NULL block of a padded entry | REQUIRED; page ids are device data |
| `kv_lens` (execute) | `[B]` int32 contiguous: the LOGICAL KV length of every sequence INCLUDING the step's tokens; `0` = a padded entry | REQUIRED; bound to the SDPA's KV side ONLY (`seq_kv_lens = kv_lens`, `seq_q_lens = None`: every Q row of the step is live) |
| `seq_lens` (execute) | -- | REFUSED under `kv_source="paged"` (the dense block's self-attention length is a Q-side length; the KV length is `kv_lens`) |
| `k_cache`, `v_cache`, `slot_mapping` (execute) | as under "Serving: write-through" (`slot_mapping` is `[B * S_q]`) | REQUIRED (the write-through is part of the form) |

`GatedAttentionBlockFwd.serving_envelope(geometry, dtype, device) -> ServingEnvelope` is the STATIC record a serving stack
reads at construction instead of catching exceptions: the forms served (`forms`, drawn from `extend` / `decode`) and one record
per form (`extend`: `ExtendEnvelope`, `decode`: `DecodeEnvelope` -- `served`, the `reason` it would decline with, every typed
decline of the form in `declines`), `page_sizes` (16 / 32 / 64 / 128), `pool_layouts` (the three stride patterns), the decode
route per `(group, S_q)` (`decode.routes` for `S_q` 1 .. 33 -- the served envelope and its first decline --, `decode.route(s_q)`
for any step, `decode.max_s_q` = `decode.max_rows` = 32 / `decode.claimed_max_s_q` = 4, `decode.policy` / `decode.q_tile_max`; the
policy and the width cap the record reads are `serving_envelope(..., decode_route_policy=, decode_q_tile_max=)`'s), the pool dtypes (`dtypes`: bf16 / f16 -- an e4m3 pool is not served), the part and the CuTe DSL facts
(`device_cc`, `cutedsl_ok` / `cutedsl_reason`) -- derived from the same
helpers the declaration and `check_support` run, so no decline is reachable at `execute` that the record did not predict (the
execute-time refusals are the caller's malformed tensors, form-checked by name). It never raises for a device the block does
not serve. Typed declines of the form, at declaration: `kv_source="paged"` without `paged_kv_page_size`, a packed (`thd=True`)
declaration (the EXTEND form is its own binding), a quantized `quant`, `save_for_backward`, a head dim other than 256, a sparse
geometry on the PACKED form (a dense `QsaSpec` declaration is the block-sparse decode mode below), `is_causal` without
`causal_bottom_right`, a pool or table sample off its contract, `max_kv_len` past the table's reach, a step past
`DECODE_MAX_ROWS = DECODE_MAX_S_Q = 32` tokens (dense geometries; the `decode_rows` row), a `decode_q_tile_max` held below the width
an unpacked step needs, a pinned `decode_split_kv > 1` on the prefill route; `kv_source="self"` refuses every paged-read input rather
than ignoring it.

**On a `QsaSpec` geometry the same declaration is the block-sparse DECODE / extend-with-prefix mode (2026-10-14).**
`GatedAttentionBlockFwd(sample_h [B, S_q, d_model], ..., geometry_with_qsa (causal_bottom_right=True), paged_kv_page_size=P,
kv_source="paged", sample_k_cache=, sample_v_cache=, sample_block_table=)`: the step's tokens are written through (4w) and stage (4)
is the index-list sparse core READING THE POOLS -- per sequence the keys of the listed 4-token blocks and the open tail over the
first `kv_lens[b]` tokens of its `block_table` row, on the bottom-right diagonal (row `j` at `pos_j = kv_lens[b] - S_q + j`; a
negative position -- a sequence shorter than the step -- is a dead row, `kv_lens = 0` a dead entry: `out = 0`, `LSE = -inf`
exactly).  The list form is a DECLARATION fact -- `QsaSpec.index_list_form` (appended; `None` = derived from `S_q`): `"shared"` -- at
`S_q <= 4` ONE list per sequence, `execute(block_ids=)` `[B, top_k]` int32 (+ `block_lens [B]`), selected at the step-0 position
`kv_lens[b] - S_q` and shared by the step's rows (the visible set of "The decode mode and the speculative (MTP) rows" above: the listed
blocks plus every token from the step-0 tail start to the row's own position; the default under caller lists up to four rows, a typed
decline past them); `"per_row"` -- one list per row, `[B, S_q, top_k]` / `[B x S_q, top_k]` (+ `block_lens [B, S_q]` / `[B x S_q]`) at
positions `kv_lens[b] - S_q + j` -- the serving stacks' per-row selection, a chunked prefill over a cached prefix -- at ANY `S_q` (the
default past four rows and under the in-block indexer over the pools; the sparse core runs one work item per query row: no 32-row cap, no
decode-tile route).  What differs from the dense form:
`sample_block_table` must be CONTIGUOUS (the sparse core binds the whole `[B, max_pages]` table, and `execute(block_table=)` is
exactly that table -- a row slice of a wider table is a typed `ValueError`); `return_lse` is served (`[B, H_q, S_q]` fp32,
natural log); `fuse_gate` is served at every split (the core's epilogue unsplit, the split combine otherwise); `decode_split_kv`
is `None` (the fill rule: `ceil(SMs / (B x H_kv x S_q))` chunks, at most `min(16, ceil((top_k + 1) / 32))` -- the cap from the B 1 / B 4 x 32K x S_q 1 split sweeps on a 212-SM part with the pinned decode-grid combine; where that fill leaves a second wave of SMs (`B x H_kv x S_q x split > SMs`: a CTA streams its chunk serially, so 256 equal items on 212 SMs cost two item durations) the wave rule takes the split in `[1, that cap]` with the fewest `waves x (tiles per chunk + 1)`, ties to the smaller -- on a 212-SM part the T 128 step 3 chunks instead of none, B 32 x S_q 1 3 instead of 4, B 4 x S_q 4 6 instead of 7, every one-wave launch its fill-rule split) or an int in
`[1, ceil((top_k + 1) / 32)]` -- the one performance knob (fp32 partials inside `get_workspace_size()`, one combine launch), the
same function under every value; `max_kv_len` keeps its contract (at most the table's reach).  Typed declines: the packed
(`thd=True`) form (the serving table's `sparse` row: the sparse core serves packed sequences and paged pools one at a time), the
a split past the item's tile count, `causal_bottom_right` on the block's OWN K / V (`kv_source="self"`); the in-block indexer over the
pools (`index_source="indexer"`) and `fuse_prepare` on this mode are SERVED since 2026-10-21 (the next paragraph).  The envelope's
`decode.sparse_core` names the stage, `decode.requires` spells both list forms, `decode.routes` is empty (the dense tile's facts
do not apply).  Validated on Rubin against the fp32 oracle over the whole sequence (`test_block_qsa_decode.py`: `S_q` 1 .. 4
shared and 8 / 64 per row, `B` 1 / 2 / 4, `kv_lens` up to 20000 with dead and shorter-than-the-step entries, pages 16 / 32 / 64
on all three layouts, bf16 / f16, splits 1 / 2 / 4 / 17 and the rule, the gate fused and separate, the LSE, the indexer band's
raw-key write-through, the 24 / 2 Flash-Next geometry; the MTP residues on a short sequence; the block's form BITWISE the
standalone adapter on the same views; the workspace sentinel; CUDA-graph capture of the first execute and the replay over new
lengths / tables / lists / slots / inputs bitwise eager -- on the four-band geometry and on the indexer-band one at N 13952, whose
slab rides the small-M route's 128-row tile; the band chain's launch census one above the band-off chain's, the raw-key write).

**The in-block indexer's DECODE step over the pools (`QsaSpec(index_source="indexer", index_band=True)` with
`kv_source="paged"`; bf16; 2026-10-21).** The block-sparse DECODE mode derives the step's selection itself: declare the mode
with the indexer geometry and THREE more samples -- `sample_index_kv_cache [n_pages, P / 4, 1, 128]` (the PAGED compressed-key
cache in the activation dtype: compressed row `j` of sequence `b` lives on page `block_table[b, j // (P / 4)]`, row `j % (P / 4)`;
page 0 is the null page; a page holds its rows contiguously), `sample_index_state_cache [blocks, cap, 1, 128]` (the RING of raw
indexer keys, position-indexed -- the raw key of token position `p` of a sequence lives at row `p % cap` of its block; `cap >=
S_q + 3`, the compress kernel's rule `min_ring_rows`; block 0 is the null block) and `sample_index_state_block_table [B, 1]`
int32 (the ring block per sequence; `0` for a dead entry) -- and `execute(..., w_iq_norm=, w_ik_norm=, index_kv_cache=,
index_state_cache=, index_state_block_table=, cos_pos=, sin_pos=)`, the position tables `[1 or B, >= max_pages x P, rope_dim]`
over the table's whole reach (the table is the CEILING on positions: one row short is a `ValueError` naming the bound before any
stage runs).  `block_ids` / `block_lens`, `index_k_raw` (the raw key lives in the ring), `index_k_compressed` (the cache is paged)
and `n_commit` are refused by name; the optional `block_ids_out [B, S_q, top_k]` / `block_lens_out [B, S_q]` hand the step's
selection back (a serving stack's A/B against its own selector: the caller-list band block fed them is BITWISE this block).  The
list form is per row (`index_list_form` `None` or `"per_row"`; `"shared"` is the typed decline `indexer_shared_list`).  The step:
(1) the band's indexer QUERIES, RMSNormed with `w_iq_norm` and rotated at the token's position (bitwise the prefill form's pool-1
compress); (2) every committed row's raw key into the ring at `pos % cap`, and the row that completes a 4-token block pools the
block's four raw keys (the rows below the step from the ring, the rest from the step) through the compress chain -- RMSNorm with
`w_ik_norm`, partial RoPE at the block START position `cos_pos[4k]` -- into the block's cache row, BITWISE the prefill compress
of the same keys (so a prefill-written row and a decode-written row are one chain); (3) the paged scorer
(`cudnn_block_qsa_score_paged`) over each row's visible complete blocks `floor((pos + 1) / 4)` through the table --
`relu(q_h . kbar_j)` summed over the heads times `1 / sqrt(128)`; `counts` = the VISIBLE count, `block_lens_out = min(top_k,
counts)`; (4) the decode top-k (`cudnn_qsa_topk_decode`, the plan-time knobs from the row count and the table's reach; ids
strictly descending, `-1` past `min(top_k, counts)`) into `block_ids_out` or the workspace; (5) the sparse core over the pools on
the per-row list.  A row at a negative position (`kv_lens[b] < S_q`) and a dead entry (`kv_lens = 0`, ring block 0, page 0) write
nothing, score nothing (`counts 0`, every slot `-1`, `out = 0`, `LSE = -inf`).  Launches: under `fuse_prepare=True` the prepare
launch (`frost_qsa_prepare`) carries the norm + RoPE, the K / V write-through, the indexer-query norm and the ring / compress arm,
and the stage adds the scorer and the top-k -- eight kernels on the whole step with a split (the slab, the prepare, the scorer, the
top-k, the sparse tile, the combine, the out projection and its split-K reducer); under `False` the norm + RoPE pass, the pool-1
query compress, the step compress (`frost_qsa_compress_step`) and the K / V write-through run as their own launches -- eleven;
`None` is the MEASURED default (`serving_envelope(...).decode.fuse_prepare_default`: True on cc 10.7 -- the 2026-10-21 end-to-end
gate on an exclusive 212-SM part measured the fused step +9.6 .. +14.5 % faster at B <= 4 and +4.4 .. +10.0 % at B 32 over 19 decode cells,
bitwise --, `False` on every other part until measured, and `False` out of place -- `inplace_qkv=False` -- on every part: the AUTO reading is
never True where an explicit True is declined); every output, the ring and the cache are BITWISE between the two readings.  `index_state_slot_mapping_present=True`
takes the ring's write rows from `execute(index_state_slot_mapping=)` (`block x cap + pos % cap`, `-1` on a dead row; int32 or
int64 = `slot_mapping`'s dtype) instead of deriving them from the ring table -- bitwise the derived form;
`rope_position_tables_only=True` (fused only) refuses `cos` / `sin` and rotates Q / K and the indexer queries from
`cos_pos` / `sin_pos` at the device-derived position -- bitwise the per-token form; `index_commit_present=True` is a follow-up
(a typed `NotImplementedError`).  No plan constant, allocation or host read on the execute path: the FIRST execute of a fresh
declaration captures into a CUDA graph without a warm-up, and the replay over a new step's tensors is bitwise eager.  The
workspace carve is the caller-list band block's plus five slots at the end (`ix_q`, the logits `[T, max_pages x P / 4]` fp32,
the counts, the ids, the compressed-slot report).  The envelope publishes the facts a serving stack reads (never re-spells):
`decode.index_sources` (`("caller", "indexer")` at bf16 x `index_head_dim` 128), `index_cache_dtypes` (`(bf16, e4m3)`: the e4m3
compressed-key cache served at decode since 2026-10-21, "At decode over the pools" above),
`index_head_dims` (`(128,)`), `index_kv_heads` (`(1,)`), `index_block_sizes` (`(4,)`), `index_top_k_range` (`(4, 512, 4)`),
`index_query_rows_max` (64: `S_q x next_pow2(index_heads)` rows per sequence), `index_state_rows_extra` (3: `cap >= S_q + 3`),
`index_page_sizes` (`(16, 32, 64, 128)`: `P / 4` a power of two), `fuse_prepare_default`; `decode.kv_cache_dtypes` is `(bf16,)`
under the indexer (the e4m3 pools wait for the sparse core's in-kernel dequant arm: `indexer_e4m3_pool`).  Typed declines by
row name (`decode.declines`, each the text the declaration raises): `indexer_query_rows`, `indexer_page_size`,
`indexer_e4m3_pool`, `indexer_shared_list`, `fuse_prepare_rope_tables_unfused`, `indexer_f16`, `indexer_head_dim`, `indexer_thd`
(the `indexer_e4m3_cache` row retired 2026-10-21: the e4m3 cache is served); `use_pdl=True` under the indexer keeps
a typed decline by name (the caller-list sparse chain serves the switch; the indexer's step threads the switch it is handed and is
handed `False` until its own switched chain is measured).  **Limitation:** there is no FROST writer
of the paged compressed-key cache at PREFILL yet -- the prefill form writes `index_k_compressed` densely (`[B, >= floor(S / 4),
128]`); a serving stack scatters those rows into the pages through its table and primes the ring with the prompt's last `cap`
raw keys (the band's `index_k_raw` rows or the slab's band), exactly as the multi-step cell of the end-to-end module does -- under the
e4m3 indexer cache the prefill form's e4m3 rows prime the paged e4m3 cache (one rounding convention, so the scatter is bitwise the step's
own rows).
Validated on Rubin against the two-stage oracle (the step's set equals the fp64 top-k of the block's own operands up to ties; the
attention of every row within the budget of the fp32 oracle fed the kernel's list; the ring rows and the completed cache rows
bitwise the compress kernel; dead rows exact): `S_q` 1 .. 4 x `B` 1 / 2 / 4 x `kv_lens` 2 .. 32768 with dead and
shorter-than-the-step entries, pages 16 / 32 / 64 on the three layouts, both knob readings bitwise with the launch census by
kernel name, the identity region bitwise the caller-list block on the full list, the first-execute capture, the ring-slot and
position-table forms, the MTP residues, the workspace sentinel, and eight carried decode steps after a prefill (a rejected draft
re-stepped; the cache rows bitwise a from-scratch compress of the accepted stream after every step).  Functional cells on a
development node; the fusion's default flipped to True on cc 10.7 after the exclusive-node end-to-end gate measured it (2026-10-21).


---
上一篇：[[cuDNNlatest-FE-11-GatedAttentionBlock-P3]]｜索引：[[cuDNN/latest/FrontendOSS/_index|索引]]｜下一篇：[[cuDNNlatest-FE-11-GatedAttentionBlock-P5]]
