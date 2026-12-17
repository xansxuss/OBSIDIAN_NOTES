---
title: cuDNN Latest FE-OSS APIs 08 - DeepSeek Sparse Attention (DSA)（第 3/3 部分）
source: https://docs.nvidia.com/cudnn/fe-oss-apis/dsa
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「DeepSeek Sparse Attention (DSA)」（第 3/3 部分）（FE-OSS APIs）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/FrontendOSS
tags:
  - cuDNN
  - nvidia
  - GPU
  - FE-OSS-APIs
  - latest
---

# 8. DeepSeek Sparse Attention (DSA)（第 3/3 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/fe-oss-apis/dsa>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 這些 kernel 針對 Blackwell（SM100／SM103／SM120）；指令集背景見 [[PTX/_index|PTX ISA 索引]]。

### 10. Dense Indexer Backward

Full-KV counterpart to Indexer Backward. It consumes raw dense score tensors
and denominators produced by Dense Indexer / Dense Attn Score Recompute.

- **Inputs**
  - `index_q`: `(B, S_q, H, D)` BF16
  - `weights`: `(B, S_q, H)` BF16
  - `index_k`: `(B, S_k, D)` BF16
  - `attn_score`, `index_score`: `(B, S_q, S_k)` FP32 raw dense scores
  - `attn_l1norm`, `index_lse`: `(B, S_q)` FP32 denominators
  - `q_causal_offsets` (optional): same offsets used for the corresponding
    Dense Indexer / Dense Attn Score Recompute outputs.
- **Outputs** — `d_index_q`, `d_weights`, `d_index_k`
- **Constraints** — SM90 or SM100+, `H >= 64`, `ratio >= 1`
- **Scratch** — the dK reduction targets a pre-zeroed fp32 buffer: an fp32
  `d_index_k` in place, a BF16 `d_index_k` through an fp32 accumulator carved
  from the caller's workspace (`DenseIndexerBackward.scratch_workspace_bytes()`
  bytes on `index_q.device`, 0 for fp32 `d_index_k`; `execute(...,
  workspace=)`). `dense_indexer_backward_wrapper` allocates it per call on the
  launch stream unless `workspace=` is passed; calls sharing one buffer must
  not overlap.

```python
grad_loss = torch.ones((), dtype=torch.float32, device=index_q.device)
dense_index = DSA.dense_indexer_score_recompute_wrapper(
    index_q, index_k.unsqueeze(2), weights,
    q_causal_offsets=q_causal_offsets,
)
dense_attn = DSA.dense_attn_score_recompute_wrapper(
    attn_q, attn_k, lse, softmax_scale,
    q_causal_offsets=q_causal_offsets,
)

result = DSA.dense_indexer_backward_wrapper(
    index_q, weights, index_k,
    dense_attn["out"], dense_attn["denom"],
    dense_index["out"], dense_index["denom"],
    grad_loss=grad_loss, sm_scale=1.0, loss_coeff=1.0, block_I=128, ratio=1,
    q_causal_offsets=q_causal_offsets,
)
```

---

## Limitations

- **CuTe DSL requirement** — install `nvidia-cutlass-dsl[cu13]>=4.5.0`.
  Sparse Attention Forward emits the few SM100 instructions that are not yet
  exposed by the public CuTe facade through the MLIR LLVM inline-assembly
  interface shared by CuTe DSL 4.5 and newer releases.
- **Architecture support** — Sparse Attention Forward supports the mapped
  SM100-family capabilities 10.0, 10.3, and 10.7 only.
  Sparse Attention Backward, Score Recompute, Indexer Forward, Indexer Top-K,
  and Indexer Backward support SM90 and SM100. Dense score recompute in the THD
  (`cu_seqlens`) layout is SM100+ only; SM90 serves BSHD. The combined
  compressed-logits + Top-K forward is SM100-only; the standalone Indexer Top-K
  remains SM90+.
- **Forward scope** — only the 11 supported Prefill instances described above;
  no SM90, regular H128, FP8 cache, decode, or split-KV forward path.
- **Sparse gather path** — the public CuTe facade does not yet expose the TMA
  `gather4` operation. Sparse Attention Forward therefore
  uses a feature-local LLVM inline-assembly bridge with the compiler-owned TMA
  descriptor; the issued data movement remains hardware TMA `gather4`.
- **Indexer Forward only supports `head_dim = 128`**. SM90 supports
  `qhead_per_kv_head ∈ {16, 32, 64}` with `H_kv = 1`; SM100 BF16, MXFP8, and
  MXFP4 support `qhead_per_kv_head ∈ {4, 8, 16, 32, 64}`. Both the dense and
  combined Top-K paths require `H_kv = 1`. MXFP4 runs on the SM100-family
  capabilities 10.0, 10.3, and 10.7 (no SM90 path).
- **Standalone Top-K only up to 2048**; `top_k > 2048` is not supported by
  its radix Top-K kernel. The combined compressed path uses a separate stage-2
  implementation.
- **Compressed-path limits** — the stage-1 compact score kernel is MQA-only
  (`H_kv = 1`); MXFP8 and MXFP4 keep their 128-row tile for every head
  group; explicit microbatching cannot be combined with MXFP8, MXFP4, LSE, or
  explicit per-batch causal offsets.


## Native PyTorch training composition

`DSA.sparse_attention` composes the existing native forward and backward
wrappers, without FlashMLA. It accepts contiguous BF16 `q[S_q,H,D]`,
`kv[S_kv,D]`, INT32 `indices[S_q,K]`, optional FP32 `attn_sink[H]`, and
optional INT32 `topk_length[S_q]`, on one SM100 device. Supported pairs are
H16/H32/H64 with D512/D576 and H128 with D512; output V dimension is 512.
H16/H32 forward explicitly pads heads to 64 and slices the result. This cost
belongs to the semantic adapter and is included when benchmarking the call.
Physical K and sequence extents must be positive. K is padded to 128 for launch.

```python
from cudnn import DSA
result = DSA.sparse_attention(q, kv, indices, attn_sink, topk_length=lengths)
result["out"].float().square().mean().backward()
score = DSA.sparse_attention_score_recompute(
    q.detach(), kv.detach(), result["lse"], indices, topk_length=lengths,
)
```

Only `out` is differentiable (Q, KV and sink, first order). `lse` is KV-only
natural-log LSE, excluding sink; `max_logits` and LSE are non-differentiable.
No sink means an effective all-`-inf` sink vector. Launches and adapter tensor
operations use the current PyTorch stream. First use compiles the kernels;
warm before CUDA graph capture. This allocating convenience composition is
not a new allocation-free APIBase `execute` implementation.

Safe mode maps all out-of-range indices to -1, bounds lengths to [0,K], masks
inactive suffixes, and compacts valid entries when lengths are supplied. Both
passes use the same normalized metadata. Duplicate indices remain distinct
slots. `trusted_compact_metadata=True` is an explicit producer contract:
bounded valid active prefixes, negative inactive suffixes, bounded lengths;
without lengths every nonnegative index is in range. It skips normalization,
not launch padding. Violating that contract is unsafe.

Score recompute preserves original slots, including holes, and returns both
`target` and effective `indices`. It sums per-head probabilities, masks invalid
slots, then normalizes across the retained slots; all-masked rows return zeros.
Targets are detached. Indexer training needs its own loss; discrete Top-K
selection is not differentiated. This contract uses the existing native `out`
return key, not the old unmerged bridge's `output` key.

---
上一篇：[[cuDNNlatest-FE-08-Dsa-P2]]｜索引：[[cuDNN/latest/FrontendOSS/_index|索引]]｜下一篇：[[cuDNNlatest-FE-09-EngramSavedGate]]
