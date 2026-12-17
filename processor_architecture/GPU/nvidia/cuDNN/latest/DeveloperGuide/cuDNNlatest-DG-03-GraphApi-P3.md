---
title: cuDNN Latest Developer Guide 03 - Graphs（第 3/5 部分）
source: https://docs.nvidia.com/cudnn/developer/graph-api
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Graphs」（第 3/5 部分）（Developer Guide）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - Developer
  - latest
---

# 3. Graphs（第 3/5 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/developer/graph-api>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-DG-Ch02-CoreConcepts]]、[[cuDNN897-DG-Ch02-CoreConcepts]]。


> **Note**
>
> For each operation, all applicable tensors must have the same layout.

##### NormalizationBackward

`NormalizationBackward` computes the gradient `dX` and the scale and bias gradients `dScale` and `dBias`. This operation supports multiple modes which are set by the attribute `CUDNN_ATTR_OPERATION_NORM_BWD_MODE`. The mean and variance saved during the forward training pass is passed as input to the `NormBackward` operation.

![NormalizationBackward Engine](/cudnn/_fern-files/_img/b211a0bafc7a2c74743b2d482c2c283f103b1a989939062d37871fe7e66a877c.webp)

For prologue fusion, g1 is a directed linear graph that can consist of zero or any number of the `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` operations.

For epilogue fusion, g2 is a directed linear graph that can consist of zero or any number of the `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` operations.

| Node and Other Attributes                         | Layer Normalization Backward                                  | RMS Normalization Backward                                    | Adaptive Layer Normalization Backward                         |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| ------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | - | ----------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ----------------- | ----------------------- | ---------------------------------------------------------------------------------------------------------- |
| `operation`                                       | `normBwd`                                                     | `normBwd`                                                     | `normBwd`                                                     |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| `X`                                               |                                                               | input                                                         | data type: input type                                         | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |   | input                   | data type: input type   | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |                         | input             | data type: input type   | 3 dims \[B, S, D] or \[S, B, D] where mean and standard deviation are calculated over the last D dimension |
| `Mean`                                            |                                                               | input                                                         | data type: compute type                                       | 2-5 dims \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)           |   | N/A                     |                         | input                                                                                                                                              | data type: compute type | 3 dims \[B, S, 1] |                         |                                                                                                            |
| `InvVariance`                                     |                                                               | input                                                         | data type: compute type                                       | 2-5 dims  \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)          |   | input                   | data type: compute type | 2-5 dims  \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)          |                         | input             | data type: compute type | 3 dims \[B, S, 1]                                                                                          |
| `Scale`                                           |                                                               | input weight (optional)                                       | data type: weight type                                        | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)            |   | input weight (optional) | data type: weight type  | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)            |                         | input weight      | data type: weight type  | 3 dims \[B, 1, D] if X is \[B, S, D] or \[1, B, D] if X is \[S, B, D]                                      |
| `DY`                                              |                                                               | input                                                         | data type: output type                                        | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |   | input                   | data type: output type  | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |                         | input             | data type: output type  | 3 dims \[B, S, D] or \[S, B, D] where mean and standard deviation are calculated over the last D dimension |
| `DX`                                              |                                                               | output                                                        | data type: input type                                         | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |   | output                  | data type: input type   | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W) |                         | output            | data type: input type   | 3 dims \[B, S, D] or \[S, B, D] where mean and standard deviation are calculated over the last D dimension |
| `Dscale`                                          |                                                               | output                                                        | data type: weight type                                        | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)            |   | output                  | data type: weight type  | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time             |                         | output            | data type: weight type  | 3 dims \[B, 1, D] if X is \[B, S, D] or \[1, B, D] if X is \[S, B, D]                                      |
| `Dbias`                                           |                                                               | output                                                        | data type: weight type                                        | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)            |   | output (optional)       | data type: weight type  | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)            |                         | output            | data type: weight type  | 3 dims \[B, 1, D] if X is \[B, S,  D] or \[1, B, D] if X is \[S, B, D]                                     |
| `mode`                                            | `CUDNN_LAYER_NORM`                                            | `CUDNN_RMS_NORM`                                              | `CUDNN_ADA_LAYER_NORM`                                        |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Supported data layout formats                     | NC(D)HW, N(D)HWC, Row-major, Column-major                     | NC(D)HW, N(D)HWC, Row-major, Column-major                     | NC(D)HW, N(D)HWC, Row-major, Column-major                     |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Supported input types                             | FP16, FP32, BF16                                              | FP16, FP32, BF16                                              | FP16, FP32, BF16                                              |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Supported output types                            | FP8, FP16, FP32, BF16                                         | FP8, FP16, FP32, BF16                                         | FP8, FP16, FP32, BF16                                         |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Supported compute type                            | FP32                                                          | FP32                                                          | FP32                                                          |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Supported weight types                            | FP16, FP32, FP32                                              | FP16, FP32, BF16                                              | FP16, FP32, BF16                                              |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |
| Alignment requirements for input and output types | 16 bytes aligned, 128 bytes aligned (compute capability 10.0) | 16 bytes aligned, 128 bytes aligned (compute capability 10.0) | 16 bytes aligned, 128 bytes aligned (compute capability 10.0) |                                                                                                                                                    |   |                         |                         |                                                                                                                                                    |                         |                   |                         |                                                                                                            |

> **Note**
>
> For each operation, all applicable tensors must have the same data layout format (for example,  Row-major). Neither mixed input or output types, nor mixed compute types are supported.

### Specialized Runtime Fusion Engines

The specialized runtime fusion engines target and optimize specialized graph patterns that commonly occur in popular deep learning models. These engines offer limited flexibility regarding supported fusion patterns, supported data types, and supported tensor layouts. Long term, these patterns are expected to be more generic.

The following sections highlight the supported patterns.

#### NormAddRelu

In vision models, normalization followed by ReLU activation is a commonly occurring pattern. The `NormAddRelu` fusion pattern, supported using a runtime compiled engine, aims to optimize this recurring operation graph. This pattern supports two normalization modes, batch normalization and instance normalization. The batch normalization mode also supports single node multi-GPU batch normalization for speeding up batch norm computation in multi-GPU systems. The pattern is intended for use in the forward pass during the training phase. The full pattern `NormAddRelu` with the add node is used in cases where there are skip connections in the model.

The pattern is illustrated in the following diagram and its options and limitations include:

* The pointwise nodes: `Add`, `ReLU`, and `GT` (greater than) are optional.
* All tensors should be in NHWC packed layout format.
* Both 4D and 5D tensors are supported.
* Only ReLU activation is supported.
* The attribute `CUDNN_ATTR_OPERATION_NORM_FWD_MODE` for the norm forward operation must be set to `CUDNN_BATCH_NORM`or `CUDNN_INSTANCE_NORM`.
* The attribute `CUDNN_ATTR_OPERATION_NORM_FWD_PHASE` for the norm forward operation must be set to `CUDNN_NORM_FWD_TRAINING`.
* The norm input tensors: `Scale`, `Bias` (batch norm mode: `Input_running_mean` and `Input_running_var`) must be of `float` data type.
* The norm output tensors: `mean` and `InvVariance`  (batch norm mode: `output_running_mean` and `output_running_var`) must be of `float` data type.
* The norm input tensor `x`, residual input `Z` and output tensor `Y` can be any of `{FP32, FP16, BF16}` data types. For `FP16` and `BF16` data types, the channel count C for the tensors must be a multiple of 8 while for float data type the channel count must be a multiple of 4.
* These patterns are supported on devices with compute capability >= 8.0.

![NormAddRelu cuDNN Operation Graph](/cudnn/_fern-files/_img/56f9f99b0d81a72e53fb2737dc95adb0a3fe4d7ee2aca4ef43c8e3b22d3f8a3b.webp)

In case of single node multi-GPU batch norm, each GPU computes the local statistics based on its input data and writes out the local statistics to the `peerTensors`. Each `peerTensor` resides on a separate GPU on the node and is used for reading and writing local statistics from the peer GPUs. This is followed by a global stats computation phase where each GPU aggregates the statistics from the peers and computes the global mean and variance for the batch norm output  computation on its local data. Apart from the options and limitations listed above, the following additional restrictions apply for using multi-GPU batch norm:

* The attribute `CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS` of the `NormForward` operation must be set.
* The size of the `peerTensors` vector should be equal to the number of GPUs in the node participating in the batch norm computation.
* The maximum size of the `peerTensors` vector is 32.
* Each GPU should operate on the same size of input data \[N,C,H,W].
* The size of each `peerTensor` in the `peerTensors` vector should be equal to `num_gpu * 4 * C` where C is the channel count of the `BN_x` tensor and `num_gpu` is the number of GPUs in the node participating in the batch norm computation.
* All the elements of each tensor in the `peerTensors` vector should be `memset` to `0` before passing that tensor in the variant pack.

![Single Node Multi-GPU Batch Norm](/cudnn/_fern-files/_img/ce16f549d0a44bf906e1cb773a32d1b05579d9de1f0abe3b20d253502c25191d.webp)

#### DReluForkDNorm

Similar to the `NormAddRelu` pattern, the `DReluForkDNorm` pattern also targets vision networks. It is intended to be used in backpropagation during the training phase. The `DReluForkDNorm` pattern is supported through a runtime compiled engine that usually complements the `NormAddRelu` pattern. This pattern supports four normalization modes:

* Batch normalization
* Instance normalization
* RMS normalization
* Layer normalization

It also supports single node multi-GPU batch normalization for speeding up batch norm backward computation in multi-GPU systems.

The pattern is illustrated in the following diagram and its options and limitations include:

* The pointwise multiplication node for `dRelu` is optional.
* The intermediate tensor `dZ` can be virtual or non-virtual for batch and instance normalization, virtual-only for layer and RMS normalization.
* All tensors should be in NHWC packed layout format for batch and instance normalization. NCHW is also supported for layer and RMS normalization.
* Both 4D and 5D tensors are supported.
* Only the backward pass for ReLU activation (`dRelu`) is supported; the backward pass for other activation functions is not supported for norm fusions.
* Bitmask tensor input is needed for the pointwise multiplication `dRelu` node.
* The attribute `CUDNN_ATTR_OPERATION_NORM_BWD_MODE` for the norm backward operation must be set to `CUDNN_BATCH_NORM`, `CUDNN_INSTANCE_NORM`, `CUDNN_LAYER_NORM`, or `CUDNN_RMS_NORM`.
* The norm backward input tensors: `Scale`, `Mean`, `InvVariance` and the output tensors `dScale` and `dBias` must be of `float` data type.
* The`dRelu` input tensor `dY`, norm backward input `x`, input gradient `dZ`, and output tensor `dX` can be any of `{FP32, FP16, BF16}` data types. For `FP16` and `BF16` data types, the channel count C for the tensors must be a multiple of 8 while for `float` data type the channel count must be a multiple of 4.
* These patterns are supported on devices with compute capability >= 8.0.

![DReluForkDNorm cuDNN Operation Graph](/cudnn/_fern-files/_img/72a982db08a7598b00761e34ab23a39e32f7af725f9fe3cf6a7d2e34b4b6a9b2.webp)

The single node multi-GPU batch normalization version of this pattern is typically used for `dScale` and `dBias` gradient aggregation across GPUs. For using the multi-GPU version, the attribute `CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS` of the `NormBackward` operation must be set.  Other restrictions for the `peerTensors` vector listed in the previous section apply for this pattern as well.

#### Fused Flash Attention fprop

cuDNN supports flash fused attention to perform scale dot product attention commonly used in models like GPT, BERT, and so on. The general pattern supported by this engine is BMM-Softmax-BMM with many other optional features that you can opt into. You can choose to create the graph by yourself or use the custom `sdpa` node in [cuDNN frontend](https://github.com/NVIDIA/cudnn-frontend/blob/1.0/pre_release_1/README.FE.1.0.md). Using the frontend node will make opting into the different options like causal mask, dropout, alibi masking, and so on, very easy.

![Snapshot of support of Fused Flash Attention fprop](/cudnn/_fern-files/_img/db185e3a80ba571407ebc26926042916c76ed1cc4b748e9a30ffbf83aa0f4c9e.webp)

The K-cache and V-cache inputs can be non-virtual tensors, or can optionally be composed of paged cache load operations

Pre-softmax optional DAGs cover multiple options for the users to configure:

* pointwise `Multiply` node for attention scale after the first matmul
* pointwise `Add` node for the relative positional encoding to add a bias after the first matmul
* Different masking options like causal masking, padding masking, sliding window attention, and alibi masking. Users can choose multiple masking schemes together or no masking.
* pointwise `Multiply` node that accepts a full tensor that can be used as a custom mask generated by the user
* pointwise nodes that represent activation functions like `CUDNN_POINTWISE_TANH_FWD`

Post-softmax optional DAGs cover multiple options for the users to configure:

* pointwise `Multiply` node with a RNG node to signify dropout
* pointwise `Multiply` node with a user generated tensor acting as the dropout mask

All these DAGs are optional. A user can enable them depending on the cuDNN API they are targeting. If using the `sdpa` node in cuDNN frontend, they can set the provided API options to `true`, for example `use_causal_mask(True)` and internally, the frontend will add the correct graph automatically. While using the graph API directly, users can add the corresponding graph of the operations they want into the cuDNN graph.

The compound operations for example: Causal Mask, Sliding Window Mask, Softmax, and so on, can be represented using the following operation graphs in cuDNN.

**Causal Mask**

![Flash fprop Causal Mask Operation Graph](/cudnn/_fern-files/_img/5c58211ecf8b3e8e2f17676cbac80b7fc9b743076a592f6ffafff841bb71fbc0.webp)

**Padding Mask**

![Flash fprop Padding Mask Operation Graph](/cudnn/_fern-files/_img/4b6a94e3b1a2c9a20d48fb66737497c11e852cca58dbc5379773d07b7cb651ec.webp)

**Sliding Window Mask**

![Flash fprop Sliding Window Mask Operation Graph](/cudnn/_fern-files/_img/a81f9947dc088bc2ece7660a5a2d87986b947bb7121cec6f2ad812fe633e6897.webp)

**Alibi Mask**

![Flash fprop Alibi Mask Operation Graph](/cudnn/_fern-files/_img/d8b3d5d5e6e1f2d5802cde5655db9f82d75dc8d82c8a82f21e1fcec5dc819cf6.webp)

**Softmax**

![Flash fprop Softmax Operation Graph](/cudnn/_fern-files/_img/e4f99d52174e67dd62ab542f5134e1cb9205b8f4288998e42e191b2ef12f8210.webp)

**Dropout**

![Flash fprop Dropout Operation Graph](/cudnn/_fern-files/_img/bdddc5f1442f1f674df2453ab6dcfccab4d212403d2fdf9cf5cf31aa47bc322c.webp)

**Paged KV caches**

![Flash fprop Paged Attention Operation Graph](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/6f5ec188306c7e4fb4549f6d1a73eeab0dda14fe998bafb79507d242a5fb6270/_dot_dot_/images/fprop-paged-kv.webp)

|                                                                                           | Limitation                             |                                                               |                                                                                                                            |                                                                                                                                |                                                                                                                        |                                                                         |                                                                                                                   |                                                                                                                 |                   |                                 |                                                         |
| ----------------------------------------------------------------------------------------- | -------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------- | ------------------------------- | ------------------------------------------------------- |
| `Q`, `K^T`, and `V` tensor                                                                |                                        | All tensors must be either `FP16` or `BF16` data type.        | Contracting dimension for `Q` must be a multiple of 8 with a maximum value of 128 for Ampere GPUs and 256 for Hopper GPUs. | Non-contracting dimension for `V` must be a multiple of 8 with a maximum value of 128 for Ampere GPUs and 256 for Hopper GPUs. | Contracting dimension for `Q` and `K^T` needs to have stride 1 in the layout.                                          | Non-contracting dimension for `V` needs to have stride 1 in the layout. | The second dimension in `K^T` corresponding to the number of heads can be a factor of the number of heads of `Q`. | The second dimension in `V` corresponding to the number of heads can be a factor of the number of heads of `Q`. |                   |                                 |                                                         |
| Tensors for paged attention: `container_K`, `container_V`, `page_table_K`, `page_table_v` |                                        | Both containers have \[num_blocks,h,block_size,d] dimensions. | `block_size` must be a power of two.                                                                                       | Both `page_tables`:                                                                                                            | Have \[b,1,ceil(s_kv/block_size),1] dimensions, where `s_kv` is the maximum sequence size in the associated container. | Have the `INT32` data type.                                             | Must be minimally 4-byte aligned.                                                                                 | For performance reasons SM100 both `page_tables` are strongly suggested to have:                                | 16-byte alignment | Batch size as the out dimension | Total number of pages per batch that is a multiple of 4 |
| Softmax stats                                                                             |                                        | Data type must be `FP32`.                                     | Data must be in row major format.                                                                                          |                                                                                                                                |                                                                                                                        |                                                                         |                                                                                                                   |                                                                                                                 |                   |                                 |                                                         |
| `O` tensor                                                                                |                                        | Data type must be either `FP16` or `BF16`.                    | The stride for the last dimension corresponding to the hidden dim per head should be 1.                                    |                                                                                                                                |                                                                                                                        |                                                                         |                                                                                                                   |                                                                                                                 |                   |                                 |                                                         |
| `Seed` and `Offset`                                                                       | INT32 or INT64 scalar in host or GPU   |                                                               |                                                                                                                            |                                                                                                                                |                                                                                                                        |                                                                         |                                                                                                                   |                                                                                                                 |                   |                                 |                                                         |
| `Scale` to `Pointwise`                                                                    | Attention scale can be FP16/BF16/FP32. |                                                               |                                                                                                                            |                                                                                                                                |                                                                                                                        |                                                                         |                                                                                                                   |                                                                                                                 |                   |                                 |                                                         |

Inference mode can be turned on by passing the Softmax stats as a virtual tensor and setting the RNG node probability to `0.0f`. The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

#### Fused Flash Attention fprop (FP8)

cuDNN also supports Fused Flash Attention in FP8 data type supported on NVIDIA Hopper GPUs. In addition to the standard `fprop` graph, there are additional dequantization scales, quantization scales, and absolute max (amax) calculations. The current FP8 support is a subset of the features supported in BF16 support. We are actively working on expanding the support for the FP8 kernels.

Due to the limited numerical precision of FP8 data type, for practical use cases, you must scale values computed in FP32 format before storing them in FP8 format, and descale the values stored in FP8 format before performing computations on them. For more information, refer to the [Transformer Engine FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html).

**Scaling and Descaling**

In the context of FP8, scaling refers to multiplying each element of a FP32 tensor by a quantization factor.

The quantization factor is computed as: (*Max representable value in the FP8 format*) / (*Max absolute value seen in the tensor*).

For the E4M3 format, the quantization factor is `448.f/ tensor_amax` (rounded to the nearest lower power of two).

For the E5M2 format, the quantization factor is `57344.f / tensor_amax` (rounded to the nearest lower power of two).

The *dequantization factor* is the reciprocal of the quantization factor.

The meaning behind scaling is to spawn the full range of the FP8 format when computing on FP8 values and storing FP8 values, thereby, minimizing the precision loss. True values in FP32 format are multiplied by the quantization factor before storing them as scaled values in FP8 format. Computations on scaled values in FP8 format are descaled by multiplying with the dequantization factor to convert them back to their true values in FP32 format.

Scaling and descaling are critical for convergence with the FP8 data type, hence cuDNN only supports graph patterns for FP8 fused attention with the scaling and descaling  nodes present.

In the following diagram, red tensors indicate FP8 datatype tensors and black tensors are in FP32 datatype.

![FP8 Flash fprop Operation Graph](/cudnn/_fern-files/_img/bfd13783c79fd7b771c1630d5c54458e67bd1527bd9a7d8456aa300708fd8839.webp)

Pre-softmax optional DAGs cover multiple options for you to configure:

* pointwise `Multiply` node for attention scale after the first matmul
* Masking options include causal masking and no masking

Post-softmax optional DAGs cover multiple options for you to configure:

* Currently there is no support for dropout

|                                                                                                                         | Limitation                   |                                                        |                                                                                         |                                                                                       |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |
| ----------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------ | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `Q`, `K^T`, and `V` tensor                                                                                              |                              | All tensors must be either `E4M3` or `E5M2` data type. | Contracting dimension for `Q` must be a multiple of 16 with maximum value of 256.       | Non-contracting dimension for `V` must be a multiple of 16 with maximum value of 256. | Contracting dimension for `Q` and `K^T` needs to have stride 1 in the layout. | Non-contracting dimension for `V` needs to have stride 1 in the layout. | The second dimension in `K^T` corresponding to the number of heads can be a factor of the number of heads of `Q`. | The second dimension in `V` corresponding to the number of heads can be a factor of the number of heads of `Q`. |
| Softmax stats                                                                                                           |                              | Data type must be `FP32`.                              | Data must be in row major format.                                                       |                                                                                       |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |
| `O` tensor                                                                                                              |                              | Data type must be either `E4M3` or `E5M2`.             | The stride for the last dimension corresponding to the hidden dim per head should be 1. |                                                                                       |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |
| `Scale` to `Pointwise`                                                                                                  | Attention scale can be FP32. |                                                        |                                                                                         |                                                                                       |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |
| Dequantization scales (`DeScale Q`, `DeScale K`, `DeScale V`, `DeScale S`) and Quantization scales (`ScaleS`, `ScaleO`) |                              | Data type must be `FP32`.                              | Scalar values with dimension \[1,1,1,1] and stride \[1,1,1,1]                           | Allowed to be on both host or GPU                                                     |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |
| Amax values (`Amax_O`, `Amax_S`)                                                                                        |                              | Data type must be `FP32`.                              | Scalar values with dimension \[1,1,1,1] and stride \[1,1,1,1]                           | GPU tensor                                                                            |                                                                               |                                                                         |                                                                                                                   |                                                                                                                 |

We recommend using the cuDNN frontend scaled dot product attention nodes for cuDNN fused flash attention kernels. The following samples for the cuDNN frontend are available:

* [Attention Python samples](https://github.com/NVIDIA/cudnn-frontend/blob/main/samples/python/50_scaled_dot_product_attention.ipynb)
* [Attention C++ samples](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/sdpa)

For more information about cuDNN frontend scaled dot product attention, refer to [/operations/Attention](/cudnn/latest/operations/Attention).

#### Fused Flash Attention bprop

cuDNN supports the corresponding backpropagation graph for fused flash attention. This can be used together with the `fprop` graph to perform training on Large Language Models (LLMs).

All the options mentioned in `fprop` are applicable in the `bprop` graph as well. The corresponding `bprop` frontend node contains the same options and can be configured to do the `bprop`. Users opting in for the graph API, again need to add the graphs of the operations they want. The graph shown below is for a standard attention layer in GPT with causal masking.

> **Note**

The `bprop` support for activation functions has not been added to NVIDIA Ampere GPUs; it only exists on NVIDIA Hopper GPUs.

For Grouped Query Attention (GQA) and Multi Query Attention (MQA), you can configure an additional reduction node for `dK` and `dV`, which reduces the tensor from the full number of heads (`Q` heads) to the actual `K` and `V` heads.

For the input and output tensors, the limitations from the `fprop` graph are carried over. For the `bprop` specific tensors, the limitations are as follows:

|                             | Limitation |                                                        |                                                                                                                                                          |                                                                                         |                                                                        |
| --------------------------- | ---------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `dQ`, `dK`, and `dV` tensor |            | All tensors must be either `FP16` or `BF16` data type. | The last dimension corresponding to the hidden dim per head must be a multiple of 8 with a maximum value of 128 for Ampere GPUs and 256 for Hopper GPUs. | The stride for the last dimension corresponding to the hidden dim per head should be 1. |                                                                        |
| Softmax sum                 |            | Data type must be `FP32`.                              | Data must be in row major format.                                                                                                                        |                                                                                         |                                                                        |
| `dO` tensor                 |            | Data type must be either `FP16` or `BF16`.             | The last dimension corresponding to the hidden dim per head must be a multiple of 8 with a maximum value of 128 for Ampere GPUs and 256 for Hopper GPUs. | The stride for the last dimension corresponding to the hidden dim per head should be 1. | The layout of the tensor is required to be the same as the `O` tensor. |
| `dqAccum` tensor            |            | Data type must be `FP32`.                              | The tensor must be `memset` to zero before passing to cuDNN.                                                                                             | Data must be in row major format.                                                       |                                                                        |

![Flash bprop cuDNN Operation Graph](/cudnn/_fern-files/_img/19c8be61a8f87d18ceeea7cc014c91301f5747e1e6002e1020bf7512146b4fbe.webp)

The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

#### Fused Flash Attention bprop (FP8)

cuDNN also supports Fused Flash Attention bprop in native FP8 data type supported on NVIDIA Hopper GPUs. In addition to the standard `bprop` graph, there are additional dequantization scales, quantization scales, and absolute max (amax) calculations. The current FP8 Flash Attention `bprop` support is corresponding to the FP8 Flash Attention `fprop` support.

In the following diagram, red tensors indicate FP8 datatype tensors and black tensors are in FP32 datatype.

![FP8 Flash bprop Operation Graph](/cudnn/_fern-files/_img/1aabaa588a38d8d2e485f97f5f21ad34d07e1db300a5065bb5825a8cf8e1a1ac.webp)

|                             | Limitation |                                                        |                                                                          |                                                                                         |                                                                        |
| --------------------------- | ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `dQ`, `dK`, and `dV` tensor |            | All tensors must be either `E4M3` or `E5M2` data type. | The last dimension corresponding to the hidden dim per head must be 128. | The stride for the last dimension corresponding to the hidden dim per head should be 1. |                                                                        |
| `dO` tensor                 |            | Data type must be either `E4M3` or `E5M2`.             | The last dimension corresponding to the hidden dim per head must be 128. | The stride for the last dimension corresponding to the hidden dim per head should be 1. | The layout of the tensor is required to be the same as the `O` tensor. |


---
上一篇：[[cuDNNlatest-DG-03-GraphApi-P2]]｜索引：[[cuDNN/latest/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNNlatest-DG-03-GraphApi-P4]]
