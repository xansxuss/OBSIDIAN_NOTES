---
title: cuDNN Latest Developer Guide 03 - Graphs（第 4/5 部分）
source: https://docs.nvidia.com/cudnn/developer/graph-api
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Graphs」（第 4/5 部分）（Developer Guide）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - Developer
  - latest
---

# 3. Graphs（第 4/5 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/developer/graph-api>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-DG-Ch02-CoreConcepts]]、[[cuDNN897-DG-Ch02-CoreConcepts]]。

### Specialized Pre-Compiled Engines

The pre-compiled specialized engines target and optimize for a specialized graph pattern with a ragged support surface. Because of this targeting, these graphs do not require runtime compilation.

In most cases, the specialized patterns are just special cases of the generic patterns used in the runtime fusion engines, but there are some cases where the specialized pattern does not fit any of the generic patterns. If your graph pattern matches a specialized pattern, you will get at least a pattern matching engine, and you might also get runtime fusion engines as another option.

Currently, the following patterns are supported by the pattern matching engines. Some nodes are optional. Optional nodes are indicated by dashed outlines.

#### ConvBNfprop

The `ConvBNfprop` pattern is illustrated in the following figure. Its restrictions and options include:

* The three pointwise nodes scale, bias, and ReLU are optional.
* X, Z, W, s1, b1 must all be of FP16 data type.
* Z needs to be of shape \[N, C, H, W] with NHWC packed layout.
* W needs to be of shape \[K, C, R, S] with KRSC packed layout.
* s1, b1 need to be of shape \[1, C, 1, 1] with NHWC packed layout.
* Only ReLU activation is supported.
* All of the intermediate tensors need to be virtual, except Y needs to be non-virtual.
* I/O pointers should be 16 bytes aligned.
* This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
* On devices with compute capability >= 9.0, we only support two patterns:

  * the full pattern: scale + bias + ReLU + Conv + GenStats, and
  * the partial pattern: Conv + GenStats.

![ConvBNfprop, A Pre-Compiled Engine, Fuses ConvolutionFwd and GenStats With Several Pointwise Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/dc2c7573fdc5d73226266a8d099bf6ed0b8e3e26b761feaa3165e456b547e6ef/_dot_dot_/images/ConvBNfprop.webp)

Skip connections are commonly observed in ResNet-like models. To support fusions in skip connections, we support a variant of the pattern above, the DBARCS pattern (short for Dual, Scale, Bias, Add, ReLU, Conv genStats). The limitations and options of the DBARCS pattern include:

* The pointwise dual scale and dual bias nodes are either both present or not. This is indicated by the dashed block encircling the dual scale and dual bias nodes. In case both the nodes are missing, the `dual_X` tensor is directly fed as input to the add node.
* The pointwise nodes scale, bias, add, and ReLU are required nodes.
* Currently, only supported on Hopper GPUs.
* For all the other data types, layout and virtualness restrictions of the `ConvBNfprop` pattern apply to this pattern as well.
* `dual_X`, `dual_scale`, and `dual_bias` must all be of FP16 data type.
* `dual_scale` and `dual_bias` must be of shape \[1,C,1,1] with NHWC packed layout.
* Intermediate outputs of the ReLU and Conv nodes: `Relu_Y` and `Y` are non-virtual. All the other intermediate outputs are virtual.
* The weight tensor W for the convolution needs to be of  shape \[K,C,1,1]. Only 1x1 filters with padding 0 are supported for the convolution in the DBARCS pattern.

![DBARCS In The convBNfprop Series For Supporting Fusions Across Skip Connections](/cudnn/_fern-files/_img/a3291669560d24c88ffbeffe9dba22c09f588a4a499586c3940625be886a1783.webp)

#### ConvBNwgrad

The `ConvBNwgrad` pattern is illustrated in the following figure. Its restrictions and options include:

* The three pointwise operations are all optional, as indicated by the dashed outlines.
* Only ReLU activation is supported.
* X, s1, b1, and `dy` must all be of FP16 datatype.
* I/O pointers should be 16 bytes aligned.
* X, s1, b1, and `dy` must all have NHWC packed layouts.
* All the intermediate tensors need to be virtual.
* This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
* On devices with compute capability >= 9.0, support is restricted to:

  * the full pattern: scale + bias + ReLU + `wgrad`.

![ConvBNwgrad, A Pre-Compiled Engine, Fuses ConvolutionBwdFilter With Several (Optional) Pointwise Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/78aa5a02cf91620ec7754a47a0bce0156b491c28d7ebe4f1edefa4b8d90f0733/_dot_dot_/images/ConvBNwgrad.webp)

#### ConvBiasAct

The `ConvBiasAct` pattern is illustrated in the following figure. Its restrictions and options include:

* $\alpha_{1}$ and $\alpha_{2}$ need to be scalars.
* The activation node is optional.
* The size of the bias tensor should be \[1, K, 1, 1].
* Internal conversions are not supported. That is, the virtual output between nodes needs to have the same data type as the nodes compute type, which should be the same as the epilog type of the convolution node.
* There are some restrictions on the supported combination of data types, which can be found in the API Reference (refer to [cudnnConvolutionBiasActivationForward()](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html#cudnnConvolutionBiasActivationForward)).

![ConvBiasAct, A Pre-Compiled Engine, Fuses ConvolutionFwd With Several Pointwise Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/d9fca2c985a1fe3df44777a732610390d75118e5687d839e1338ddbcb1a0166f/_dot_dot_/images/ConvBiasAct.webp)

#### ConvScaleBiasAct

The `ConvScaleBiasAct` pattern is illustrated in the following figure. Its restrictions and options include:

* $\alpha_{1}$, $\alpha_{2}$, and $b_{1}$ should have the same data type/layout and can only be FP32.
* X, W, and Z can only be INT8x4 or INT8x32.
* The size of the bias tensor should be \[1, K, 1, 1].
* Internal conversions are not supported. That is, the virtual output between nodes needs to be the same as their compute type.
* Currently, `Pointwise:ReLU` is the only optional pointwise node.

![ConvScaleBiasAct, A Pre-Compiled Engine](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/babcdb23871233c705a3009d53d1283a1b4b2be8aed40d2d5be145b42782575a/_dot_dot_/images/ConvScaleBiasAct.webp)

This pattern is very similar as `ConvBiasAct`. The difference is that here, the scales $\alpha_{1}$ and $\alpha_{2}$ are tensors, not scalars. If they are scalars, this pattern becomes a normal `ConvBiasAct`.

#### DgradDreluBNBwdWeight

The `DgradDreluBNBwdWeight` pattern is illustrated in the following figure. Its restrictions and options include:

* Dgrad input `dy` and W are of FP16 datatypes.
* Batch norm fwd inputs, `X_bn` is of FP16 datatype while the other tensors `mean_bn`, `invstd_dev_bn`, `scale_bn`, and `bias_bn` are FP32.
* Outputs: `dScale`, `dBias`, A, B, C are of FP32 data type.
* All pointers are 16 byte aligned.
* This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).

`DgradDreluBNBwdWeight` is a pre-compiled engine that can be used in conjunction with the `dBNApply` pattern to compute the backwards path of batch norm.

![DgradDreluBNBwdWeight Pattern For Fusions In The Backward Pass](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/81f11891e155e866a9cd1e52eb9545ecf36c4b85e249fd2a804c124dfbecc317/_dot_dot_/images/DgradDreluBnBwdWeight.webp)

The `BNBwdWeight` operation takes in five inputs: `X_bn`, `mean_bn`, `invstddev_bn`, `scale_bn`, and `dy_bn` (that is, the output from the `ReLUBwd` node).

It produces five outputs: gradients of the batch norm scale and bias params, `dScale`, `dBias`, and coefficients A, B, C. Note that for illustration purposes, the inputs are duplicated. The inputs on the left and right are however exactly the same.

This pattern is typically used in the computation of the Batch Norm Backward Pass.

When computing the backward pass of batch norm, `dScale`, `dBias`, and `dX_bn` are needed. The `DgradDreluBnBwdWeight` pattern computes the former two. Using the generated A, B, and C we can use the following `dBNApply` pattern to compute `dX`, the input gradient, as follows `dx_bn = A*dy_bn + B*X_bn +C`.

![dBNApply Pattern For Final Gradient Computation](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/23b750f295bc355f75fbc6d325730fcbd855572f463ea17b84c8f8e1c0768169/_dot_dot_/images/DgradStandaloneSingleBNApplyMatcher.webp)

The `dBNApply` pattern was initially supported by a pre-compiled static engine but is now supported by the generic runtime fusion engine.

Note that the `DgradDreluBNBwdWeight` pattern is used in combination with the forward pass pattern `ConvBNfprop`. Because of performance reasons, the output of batch norm `Y_bn`, which was calculated in `ConvBNfprop` (output of scale-bias), needs to be recalculated by `DgradDreluBnBwdWeight`. The pointwise add node subtracts `mean_bn` from `X_bn`, hence the `alpha2` parameter for that node should be set to `-1`.

#### FP8 Fused Flash Attention

cuDNN supports fused flash attention with input and output data types being in FP8 format through a pre-compiled engine but with limited shape support and maximum sequence length allowed up to 512. Our general guidance is to use the specialized [Fused Flash Attention fprop (FP8)](/cudnn/latest/developer/graph-api#fused-flash-attention-fprop-fp8) and [Fused Flash Attention bprop (FP8)](/cudnn/latest/developer/graph-api#fused-flash-attention-bprop-fp8) runtime fusion engines for FP8 datatype support.

## Mapping with Backend Descriptors

For readability, the operations used in this section are abbreviated. The mapping with the actual backend descriptors can be found in this table:

| Notations Used In This Section      | Backend Descriptor                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Pointwise:scale`                   | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_MUL` and with operand B broadcasting into operand X                                                                                                                                                                                                                                                                                                                    |
| `Pointwise:bias`                    | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_ADD` and with operand B broadcasting into operand X                                                                                                                                                                                                                                                                                                                    |
| `Pointwise:add`                     | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_ADD` and with operand B with same dimensions as X                                                                                                                                                                                                                                                                                                                      |
| `Pointwise:mul`                     | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_MUL` and with operand B with same dimensions as X                                                                                                                                                                                                                                                                                                                      |
| `Pointwise:ReLU`                    | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_RELU_FWD`                                                                                                                                                                                                                                                                                                                                                              |
| `Pointwise:ReLUBwd`                 | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_RELU_BWD`                                                                                                                                                                                                                                                                                                                                                              |
| `Pointwise:tanh`                    | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_TANH_FWD`                                                                                                                                                                                                                                                                                                                                                              |
| `Pointwise:sigmoid`                 | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_SIGMOID_FWD`                                                                                                                                                                                                                                                                                                                                                           |
| `Pointwise:ELU`                     | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with mode `CUDNN_POINTWISE_ELU_FWD`                                                                                                                                                                                                                                                                                                                                                               |
| `Pointwise:{ReLU,tanh,sigmoid,ELU}` | `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` with one of the following modes: `CUDNN_POINTWISE_RELU_FWD`, `CUDNN_POINTWISE_TANH_FWD`, `CUDNN_POINTWISE_SIGMOID_FWD`, `CUDNN_POINTWISE_ELU_FWD`                                                                                                                                                                                                                                                 |
| `matmul`                            | `CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                                      |
| `ConvolutionFwd`                    | `CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                         |
| `ConvolutionBwdFilter`              | `CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                 |
| `ConvolutionBwdData`                | `CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                   |
| `GenStats`                          | `CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                                   |
| `ResampleFwd`                       | `CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                                |
| `Reduction`                         | `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                                   |
| `BnBwdWeight`                       | `CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                              |
| `NormForward`                       | `CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                                |
| `NormBackward`                      | `CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR`                                                                                                                                                                                                                                                                                                                                                                                               |
| `BOOLEAN` / `packed-BOOLEAN`        | `CUDNN_DATA_BOOLEAN`: As described in the [cuDNN API Reference](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html#api-overview), this type implies that eight boolean values are packed in a single byte, with the lowest index on the right (that is, least significant bit). `packed-BOOLEAN` and `BOOLEAN` are used interchangeably, where the former is used to emphasize and remind the user about the semantics. |
| `INT8`                              | `CUDNN_DATA_INT8`                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `FP8`                               | `CUDNN_DATA_FP8_E4M3` or `CUDNN_DATA_FP8_E5M2`                                                                                                                                                                                                                                                                                                                                                                                                   |
| `FP16`                              | `CUDNN_DATA_HALF`                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `BF16`                              | `CUDNN_DATA_BFLOAT16`                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `FP32`                              | `CUDNN_DATA_FLOAT`                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `TF32`                              | A tensor core operation mode used to accelerate floating point convolutions or matmuls. This can be used for an operation with compute type `CUDNN_DATA_FLOAT`, on NVIDIA Ampere architecture or later and be disabled with `NVIDIA_TF32_OVERRIDE=1`.                                                                                                                                                                                            |

## cuDNN JIT

cuDNN is delivered as a collection of sub-libraries that supports various runtime configurations.

cuDNN JIT is a configuration of cuDNN sub-libraries that provides a significant reduction in the download and installed binary sizes compared to the full configuration (cuDNN FULL). cuDNN JIT achieves this reduction in size by supporting only the runtime fusion engines through the graph API, with some reductions in support surface and performance.  For details, refer to [cuDNN JIT Support Surface](/cudnn/latest/developer/graph-api#cudnn-jit-support-surface).

### cuDNN JIT Requirements and Limitations

* cuDNN JIT requires GPUs based on the NVIDIA Ampere GPU architecture and later architectures (compute capability 80 and above). Earlier GPU architectures are not supported.
* cuDNN JIT supports only the runtime fusion engines, namely, [generic runtime fusion engines](/cudnn/latest/developer/graph-api#generic-runtime-fusion-engines) and [specialized runtime fusion engines](/cudnn/latest/developer/graph-api#specialized-runtime-fusion-engines).
* [Pre-complied single-operation engines](/cudnn/latest/developer/graph-api#pre-compiled-single-operation-engines) and [specialized pre-compiled fusion engines](/cudnn/latest/developer/graph-api#specialized-pre-compiled-engines) are not supported.
* The [cuDNN JIT support surface](/cudnn/latest/developer/graph-api#cudnn-jit-support-surface) is narrower than the cuDNN FULL support surface.
* cuDNN JIT is supported only with the cuDNN dynamic libraries. Static libraries are not supported.

### Installing JIT

For instructions for installing cuDNN JIT packaging, refer to [cuDNN Installation Guide](/cudnn/latest/installation/backend).

### Setting the cuDNN Runtime Configuration

The cuDNN runtime configuration determines which sub-libraries are loaded and how cuDNN features are made available to your application.

To set the cuDNN runtime configuration, set the `CUDNN_LIB_CONFIG` environment variable to one of the values in the following table.

| `CUDNN_LIB_CONFIG` Setting | Summary                                                                                                                                                                                       | Required Sub-Libraries                                                                                                      |                                      |   |               |                     |                                        |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ | - | ------------- | ------------------- | -------------------------------------- |
| `AUTO` [^fa]               | Default setting. Assumed if the `CUDNN_LIB_CONFIG` environment variable is not set. cuDNN sets the runtime configuration automatically based on whether cuDNN JIT or cuDNN FULL is installed. | To run cuDNN JIT, only the cuDNN JIT libraries must be installed. To run cuDNN FULL, all cuDNN libraries must be installed. |                                      |   |               |                     |                                        |
| `FULL`                     | Provides full usage of cuDNN functionality, including all precompiled kernels.                                                                                                                | All                                                                                                                         |                                      |   |               |                     |                                        |
| `JIT` [^f1]                |                                                                                                                                                                                               | Support is limited to runtime fusion engines through the graph API (no precompiled kernels).                                | Does not work with static libraries. |   | `libcudnn.so` | `libcudnn_graph.so` | `libcudnn_engines_runtime_compiled.so` |


---
上一篇：[[cuDNNlatest-DG-03-GraphApi-P3]]｜索引：[[cuDNN/latest/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNNlatest-DG-03-GraphApi-P5]]
