---
title: cuDNN Latest Developer Guide 03 - Graphs（第 5/5 部分）
source: https://docs.nvidia.com/cudnn/developer/graph-api
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Graphs」（第 5/5 部分）（Developer Guide）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - Developer
  - latest
---

# 3. Graphs（第 5/5 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/developer/graph-api>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-DG-Ch02-CoreConcepts]]、[[cuDNN897-DG-Ch02-CoreConcepts]]。

### cuDNN JIT Support Surface

The support surface of cuDNN JIT is narrower than the support surface of cuDNN FULL. If your use case is not supported, you might see runtime errors if you use cuDNN JIT.

The following table compares the support and performance of cuDNN JIT and cuDNN FULL across different graph patterns.

| Graph Pattern                                                                                                                        | cuDNN JIT - Support                                                                       | cuDNN JIT - Performance                                                                   |                                                                                                          |                                          |                                          |
| ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ---------------------------------------- |
| [Fused Flash Attention fprop](/cudnn/latest/developer/graph-api#fused-flash-attention-fprop)                                                      | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [Fused Flash Attention bprop](/cudnn/latest/developer/graph-api#fused-flash-attention-bprop)                                                      | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [Fused Flash Attention fprop (FP8)](/cudnn/latest/developer/graph-api#fused-flash-attention-fprop-fp8)                                            | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [Fused Flash Attention bprop (FP8)](/cudnn/latest/developer/graph-api#fused-flash-attention-bprop-fp8)                                            | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [NormalizationForward](/cudnn/latest/developer/graph-api#normalizationforward)                                                                    | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [NormalizationBackward](/cudnn/latest/developer/graph-api#normalizationbackward)                                                                  | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [NormAddRelu](/cudnn/latest/developer/graph-api#normaddrelu)                                                                                      | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [DReluForkDNorm](/cudnn/latest/developer/graph-api#dreluforkdnorm)                                                                                | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [Pointwise and Reduction Fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)                                               | No difference compared to cuDNN FULL                                                      | No difference compared to cuDNN FULL                                                      |                                                                                                          |                                          |                                          |
| [Matmul and fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)                                                            | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | Performance might differ from cuDNN FULL                                                  |                                                                                                          |                                          |                                          |
| [ConvolutionFwd](/cudnn/latest/developer/graph-api#convolutionfwd) and [fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)             |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [Grouped ConvolutionFwd and fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)                                            |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [ConvolutionBwdData](/cudnn/latest/developer/graph-api#convolutionbwddata) and [fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)     |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [Grouped ConvolutionBwdData and fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines)                                        |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [ConvolutionBwdFilter](/cudnn/latest/developer/graph-api#convolutionbwdfilter) and [fusions](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [ConvBNfprop](/cudnn/latest/developer/graph-api#convbnfprop) [^f2]                                                                                |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No support for the `DSBARCS` pattern                                                                     | Performance might differ from cuDNN FULL |                                          |
| [ConvBNwgrad](/cudnn/latest/developer/graph-api#convbnwgrad) [^f2]                                                                                | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | Performance might differ from cuDNN FULL                                                  |                                                                                                          |                                          |                                          |
| [ConvBiasAct](/cudnn/latest/developer/graph-api#convbiasact) [^f2]                                                                                |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | No ${\alpha}$ 1 and ${\alpha}$ 2 support | Performance might differ from cuDNN FULL |
| [ConvScaleBiasAct](/cudnn/latest/developer/graph-api#convscalebiasact) [^f2]                                                                      |                                                                                           | [Certain data alignment constraints](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) | No [NC/32HW32 Memory Layout](/cudnn/latest/developer/core-concepts#nc32hw32-memory-layout) support for ConvolutionFwd | Performance might differ from cuDNN FULL |                                          |
| [DgradDreluBNBwdWeight](/cudnn/latest/developer/graph-api#dgraddrelubnbwdweight)                                                                  | Not supported                                                                             | Not supported                                                                             |                                                                                                          |                                          |                                          |
| [Legacy API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/legacy-api.html#legacy-api)                         | Not supported                                                                             | Not supported                                                                             |                                                                                                          |                                          |                                          |

## Using the Default Kernel Cache or a Custom Kernel Cache

The default kernel cache feature is introduced in **cuDNN Backend 9.22.0**.

When you use dynamic-shape operation graphs with runtime-compiled (RTC) kernels, cuDNN compiles kernels on demand. The kernel cache stores compiled CUBINs so that later plans with the same cache key can reuse them instead of recompiling, which significantly reduces plan build time.

* If you do not need to share caches across CUDA devices and Least Recently Used (LRU) eviction is acceptable, use the [default kernel cache](/cudnn/latest/developer/graph-api#using-the-default-kernel-cache).

* If you want to manage cache lifetime, share a cache across specific plans, or avoid LRU eviction, use a [custom kernel cache](/cudnn/latest/developer/graph-api#using-a-custom-kernel-cache-instead-of-the-default).

### Using the Default Kernel Cache

When the default kernel cache is used, **one** default cache exists per CUDA device (by device ordinal). All plans and handles on the same device share that cache. Each device has its own separate cache. Cached kernels are not shared across devices.

cuDNN uses a per-device deafult kernel cache if both the following conditions are met:

* The `graph.set_kernel_cache(kernel_cache)` function is not called in the frontend to set a kernel cache on your execution plan.
* The `CUDNN_ENABLE_DEFAULT_KERNEL_CACHE` environemnt variable hasn't been set to 0 to turn off the default kernel cache.

To set the maximum size of the default kernel cache on a device, set the `CUDNN_KERNEL_CACHE_SIZE_MB` environment  varaible to the desired size in MB. When the cache reaches this size, cuDNN uses LRU eviction to remove the least-recently-used entries. The default maximum cache size is 100 MB.

#### Cache Keys and Dynamic Shapes

Cache keys depend on the engine and whether dynamic shapes are enabled.

* If dynamic shapes are enabled, matching is topology-based (same engine and engine configuration).
* If dynamic shapes are disabled, the default key does not match, so kernels are recompiled.

For the operations in [Operations That Use the Default Without Dynamic Shapes](/cudnn/latest/developer/graph-api#operations-that-use-the-default-without-dynamic-shapes), cache keys can encode **problem structure**. Therefore, kerenels are cached (either in the default cache or a custom cache) regardless of the dynamic shape setting.

##### Operations That Require Dynamic Shapes

To use the `KernelCache` for runtime-compiled kernels (for example, many fusion, attention, or generic convolution engines), you must enable dynamic shapes. No other code changes are required.

* If you provide a `KernelCache` (as described in [Dynamic Shapes and Kernel Cache ](/cudnn/latest/utilities/dynamic-kernel-cache)), kernels continue to be cached in the user-provided cache.
* Otherwise, the kernels are cached in the default `KernelCache`.

##### Operations That Use the Default Without Dynamic Shapes

The per-device default kernel cache can be used for caching with the following operations **without** turning on dynamic shapes. No API changes are required.

* **Convolution (C1K1):** 1D and 2D convolution with channel size 1 and kernel size 1—forward (fprop), backward data gradient (dgrad), and backward weight gradient (wgrad), in NCHW and NHWC layouts where supported.
* **Layer normalization:** Layer normalization forward and backward (all supported implementations, including persistent and TMA variants).
* **Instance normalization:** Instance normalization forward and backward.
* **SGBN batch normalization:** SGBN batch normalization forward and backward.
* **Tensor IR:** Tensor IR-based engines (for example, MemBound, Matmul Tensor IR) where applicable. For these, cache keys can encode **problem structure**, so caching is possible without dynamic shapes.

### Using a Custom Kernel Cache Instead of the Default

If you want to manage cache lifetime, share a cache across specific plans, or avoid LRU eviction, use a **custom kernel cache** instead of the default. Custom caches use the base `KernelCache` type. They do not apply the default cache’s size limit or LRU eviction unless you implement such behavior yourself.

1. Create a kernel cache (for example, `std::make_shared<cudnn_frontend::KernelCache>()`).
2. Enable dynamic shapes on the graph (`graph.set_dynamic_shape_enabled(true)`).
3. Set the cache on the graph (`graph.set_kernel_cache(kernel_cache)`).

For the full API and more detail, see [Dynamic Shapes and Kernel Cache ](/cudnn/latest/utilities/dynamic-kernel-cache).

### Environment Variables

The following environment variables control the default kernel cache. They are read when the cache is used, for example, when the cache is first obtained for a device. Changing them during a run might not affect a cache that has already been created.

**`CUDNN_ENABLE_DEFAULT_KERNEL_CACHE`**

Specifies whether the default cache is enabled or disabled.

* `0`: The **default** cache is not created or used. RTC engines are recompiled on each use unless you attach a [custom kernel cache ](/cudnn/latest/utilities/dynamic-kernel-cache).
* `1` or unset: The default cache is used for plans with **no** user-provided cache.

**Default:** Enabled (unset or `1`).

**`CUDNN_KERNEL_CACHE_SIZE_MB`**

Specifies the maximum size of the default cache per device in MB and controls LRU eviction behavior.

* A positive floating-point value sets the maximum size of the default cache per device in MB. When the cache reaches this size, LRU eviction removes least recently used entries.
* `0` specifies that caching is effectively disabled for the default cache (no inserts).
* A negative value specifies that the size of the cache is unlimited. Use with care on memory-constrained systems.

**Default:** `100` (100 MB per device).

Invalid or non-numeric values fall back to the default (**100** MB).

**Footnotes**

[^fa]: To log warning messages about which runtime configuration is selected by `AUTO`, set `CUDNN_LOGLEVEL_DBG` to at least 2. For more information, refer to [Error Reporting And API Logging](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/troubleshooting.html#api-logging).

[^f1]: Replaces the `GRAPH_JIT_ONLY` setting, which is now deprecated and might be removed in a future release.

[^f2]: Refer also to [Generic Runtime Fusion Engines](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines).

---
上一篇：[[cuDNNlatest-DG-03-GraphApi-P4]]｜索引：[[cuDNN/latest/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNNlatest-DG-04-ForwardCompatibility]]
