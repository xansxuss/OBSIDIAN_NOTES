---
title: cuDNN 8.9.7 Developer Guide Ch03 - Graph API
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Developer Guide 第 3 章：Graph API
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/DeveloperGuide
tags:
  - cuDNN
  - developer-guide
  - nvidia
  - GPU
---

# 第 3 章 Graph API

> 官方章節：3. Graph API

- 三個關鍵概念：**Operation graph**（以 I/O tensor 隱含相依）、**Engine 與 engine config**（含 knob，如 tile size）、**Heuristics**（`CUDNN_HEUR_MODE_A` 快速、`MODE_B` 較準但 CPU 延遲高、`MODE_FALLBACK` 只求能跑）。
- 建議流程：查詢 heuristic → 找第一個「支援」的 engine config（預期效能最佳）→ 設定並執行。
- 支援的圖樣分四類：預編譯單運算 engine、通用 runtime fusion engine、專用 runtime fusion engine（如 Fused Flash Attention）、專用預編譯 engine（ConvBNfprop、ConvBiasAct…）。
- 入口有 Backend API（C，最底層）與 Frontend API（C++，開源，附 errata filter 與 autotuning）。

## 官方內容（節錄）
The user starts by building a graph of operations. At a high level, the user is describing a dataflow graph of operations on tensors. Given a finalized graph, the user then selects and configures an engine that can execute that graph. There are several methods for selecting and configuring engines, which have tradeoffs with respect to ease-of-use, runtime overhead, and engine p…

- NVIDIA cuDNN Backend API (lowest level entry point into the graph API)
- NVIDIA cuDNN Frontend API (convenience layer on top of the C backend API)
- It is less verbose without loss of control - all functionality accessible through the backend API is also accessible through the frontend API.
- It adds functionality on top of the backend API, like errata filters and autotuning.
- It is open source.
In either case (that is, the backend or frontend API), the high level concepts are the same.

## 3.1. Key Concepts

- Operations and Operation Graphs
- Engines and Engine Configurations
- Heuristics

### 3.1.1. Operations and Operation Graphs

I/O tensors connect the operations implicitly, for example, an operation A may produce a tensor X, which is then consumed by operation B, implying that operation B depends on operation A.

### 3.1.2. Engines and Engine Configurations

An engine has knobs for configuring properties of the engine, like tile size (refer to cudnnBackendKnobType_t).

### 3.1.3. Heuristics

- **`CUDNN_HEUR_MODE_A`**：Intended to be fast and be able to handle most operation graph patterns. It returns a list of engine configs ranked by the expected performance.
- **`CUDNN_HEUR_MODE_B`**：Intended to be more generally accurate than mode A, but with the tradeoff of higher CPU latency to return the list of engine configs. The underlying implementation may fall back to the mode A heuristic in cases where we know mode A can do better.
- **`CUDNN_HEUR_MODE_FALLBACK`**：Intended to be fast and provide functional fallbacks without expectation of optimal performance.
The recommended workflow is to query either mode A or B and check for support. The first engine config with support is expected to have the best performance.

You can “auto-tune”, that is, iterate over the list and time for each engine config and choose the best one for a particular problem on a particular device. The cuDNN frontend API provides a convenient function, cudnnFindPlan(), which does this.

If all the engine configs are not supported, then use the mode fallback to find the functional fallbacks.

Expert users may also want to filter engine configs based on properties of the engine, such as numerical notes, behavior notes, or adjustable knobs. Numerical notes inform the user about the numerical properties of the engine such as whether it does datatype down conversion at the input or during output reduction. The behavior notes can signal something about the underlying imp…

## 3.2. Graph API Example with Operation Fusion

### 3.2.1. Creating Operation and Tensor Descriptors to Specify the Graph Dataflow

As can be seen in Figure 6, the user specified one forward convolution operation (using CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR), a pointwise operation for the bias addition (using CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_ADD), and a pointwise operation for the ReLU activation (using CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with…

- Note that graphs with more than one operation node do not support in-place operations (that is, where any of the input UIDs matches any of the output UIDs). Such in-place operations are considered cyclic in later graph analysis and deemed unsupported. In-place…
- Also note that the operation descriptors can be created and passed into cuDNN in any order, as the tensor UIDs are enough to determine the dependencies in the graph.

### 3.2.2. Finalizing The Operation Graph

### 3.2.3. Configuring An Engine That Can Execute The Operation Graph

- Query heuristics mode A or B.
- Look for the first engine config with functional support (or auto-tune all the engine configs with functional support).
- If no engine config was found in (2), try querying the fallback heuristic for more options.

### 3.2.4. Executing The Engine

## 3.3. Supported Graph Patterns

Since these engines have some overlap in the patterns they support, a given pattern may result in zero, one, or more engines.

### 3.3.1. Pre-compiled Single Operation Engines

#### 3.3.1.1. ConvolutionFwd

#### 3.3.1.2. ConvolutionBwFilter

#### 3.3.1.3. ConvolutionBwData

#### 3.3.1.4. NormalizationForward

This operation supports different normalization modes which are set by the attribute CUDNN_ATTR_OPERATION_NORM_FWD_MODE. The dashed lines indicate optional inputs, which are typically used in the batch norm mode of this operation. Currently, instance norm and layer norm are supported via both precompiled and specialized runtime compiled engines while batch norm and RMS norm are…

| Node and Other Attributes | Instance Normalization Forward | Layer Normalization Forward | RMS Normalization Forward |
|---|---|---|---|
| operation | normFwd | normFwd | normFwd |
| X | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type |
| Mean | [N,C,(1),1,1], output, compute type, only applicable to fmodeCUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type, only applicable to fmodeCUDNN_NORM_FWD_TRAINING | N/A |
| InvVariance | [N,C,(1),1,1], output, compute type, only applicable to fmodeCUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type, only applicable to fmodeCUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type,only applicable to fmodeCUDNN_NORM_FWD_TRAINING |
| Scale | [1,C,(1),1,1], input, compute type | [1,C,(D),H,W], input, compute type or I/O type depending on the engine used | [1,C,(D),H,W], input, I/O type |
| Bias | [1,C,(1),1,1], input, compute type | [1,C,(D),H,W], input, compute type or I/O type depending on the engine used | Optional (no bias by default) |
| Y | [N, C, (D), H, W], output, I/O type | [N, C, (D), H, W], output, I/O type | [N, C, (D), H, W], output, I/O type |
| epsilonDesc | [1,1,1,1], input, constant | [1,1,1,1], input, constant | [1,1,1,1], input, constant |
| mode | CUDNN_INSTANCE_NORM | CUDNN_LAYER_NORM | CUDNN_RMS_NORM |
| Supported fmode | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE |
| Supported layout | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC |
| Supported I/O types | FP16, FP32, BF16 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Supported compute type | FP32 | FP32 | FP32 |
| Alignment requirements for I/O type | 8 bytes aligned | 16 bytes aligned | 16 bytes aligned |

#### 3.3.1.5. NormalizationBackward

| Node and Other Attributes | Instance Normalization Backward | Layer Normalization Backward | RMS Normalization Backward |
|---|---|---|---|
| operation | normBwd | normBwd | normBwd |
| X | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type |
| Mean | [N,C,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type | N/A |
| InvVariance | [N,C,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type |
| Scale | [1,C,(1),1,1], input, compute type | [1,C,(D),H,W], input, compute type | [1,C,(D),H,W], input, I/O type |
| DY | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type | [N, C, (D), H, W], input, I/O type |
| DX | [N, C, (D), H, W], output, I/O type | [N, C, (D), H, W], output, I/O type | [N, C, (D), H, W], output, I/O type |
| Dscale | [1,C,(1),1,1], output, compute type | [1,C,(D),H,W], output, compute type | [1,C,(D),H,W], output, I/O type |
| Dbias | [1,C,(1),1,1], output, compute type | [1,C,(D),H,W], output, compute type | Optional |
| mode | CUDNN_INSTANCE_NORM | CUDNN_LAYER_NORM | CUDNN_RMS_NORM |
| Supported layout | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC |
| Supported I/O types | FP16, FP32, BF16 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Supported compute type | FP32 | FP32 | FP32 |
| Alignment requirements for I/O type | 8 bytes aligned | 16 bytes aligned | 16 bytes aligned |

### 3.3.2. Generic Runtime Fusion Engines

- ConvolutionFwd fusions g 2 ( Y = convolutionFwd   ( X = g 1   ( inputs ) ,   W ) ,   inputs )
- ConvolutionBwFilter fusions g 2 ( dw = convolutionBwFilter   ( dy = g 1   ( inputs ) ,   X ) ,   inputs )
- ConvolutionBwData fusions g 2 ( dx = convolutionBwData   ( dy, W ) ,   inputs )
- MatMul fusions g 2 ( C = matmul   ( A = g 1   ( inputs ) ,   B ) ,   inputs )
- Pointwise fusions g 2 ( inputs )
- CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR
- The arrow going into g2 can go into any of g2’s nodes and does not necessarily need to feed into a root node.
- The abbreviated notations for operations are used in the diagrams and throughout the text for visualization purposes.

#### 3.3.2.1. Limitations

##### Limitations Common to all Generic Patterns

- Concatenation or signaling operations, if present, should be before any pointwise operations.
- For compute capability < 8.0, g1 is not supported.
- For compute capability < 7.0, g2 is not supported.
- As specified in the previous section, g2 can include only Pointwise operations, ResampleFwd, ResampleBwd, GenStats, Signal, and Reduction.
- The I/O (that is, non-virtual) tensor data type can be any of {FP32, INT32, FP16, BF16, INT8, FP8_E4M3, FP8_E5M2, packed-BOOLEAN}.
- For pointwise operations, non-virtual tensors need to be either all NCHW (or row-major), or all NHWC (or column-major).
- The intermediate virtual tensor data type can be any of {FP32, INT32, FP16, BF16, INT8, BOOLEAN}, and this intermediate storage type is obeyed by the code-generator. Generally, FP32 is recommended.
- The input tensor to a ResampleFwd or ResampleBwd operation should not be produced by another operation within this graph, but should come from global memory. The two operations cannot be used in the ConvolutionBwFilter, ConvolutionBwData, and MatMul fusion pat…
- The two operations cannot be used in the ConvolutionBwFilter, ConvolutionBwData, and MatMul fusion patterns.
- Only compute capability >= 7.5 is supported.
- Reduction operations can only be the exit nodes of g2.
- Signaling operations, if present, must be the final nodes in g2. Hence, signaling operations cannot be used in conjunction with reduction operations.

##### Limitations per Generic Pattern for Compute Capability < 9.0

|  | Limitations to g1 |
|---|---|
| ConvolutionFwd fusions | Fusion operations on input tensors can be only a chain of three specific pointwise operations, in this exact order: Pointwise:mul,… |
| ConvolutionBwFilter fusions | Same limitations specified for ConvolutionFwd fusions apply here. |
| ConvolutionBwData fusions | No fusion on input tensors for backward data convolution is supported. |
| MatMul fusions | Can be any combination of pointwise operations. Only fusible with operand A, not with B. Operand A should have an FP16 data type.… |
| Pointwise fusions | Not Applicable |

##### Limitations per Generic Pattern for Compute Capability >= 9.0

|  | Limitations to g1 |
|---|---|
| ConvolutionFwd fusions | Can be any combination of pointwise operations, but only fusible with operand X, not with W. The I/O tensor data types can be a mi… |
| ConvolutionBwFilter fusions | Same limitations specified for ConvolutionFwd fusions apply here. |
| ConvolutionBwData fusions | Same limitations specified for ConvolutionFwd fusions apply here. |
| MatMul fusions | Same limitations specified for ConvolutionFwd fusions apply here. |
| Pointwise fusions | Not Applicable |

##### Tensor Layout Requirements

Lastly, there are some layout requirements to the I/O tensors involved in fusion graphs. For more information, refer to the Tensor Descriptor and Data Layout Formats sections. The following table describes the requirements per fusion pattern:

| Pattern | Layout Requirement |
|---|---|
| ConvolutionFwd, ConvolutionBwFilter, ConvolutionBwData fusions | All tensors are fully packed NHWC. |
| MatMul fusions | Input operands can have either row-major or all column-major. In g1, the tensor operating with Matrix A (dim[B, M, K]) can be eith… |
| Pointwise fusions | If all tensors are 3D, the same layout requirements as matmul g2. If all tensors are 4D or 5D, the same requirements as Convolutio… |

#### 3.3.2.2. Examples of Supported Patterns

For illustration purposes, we abbreviated the operations used. For a full mapping to the actual backend descriptors, refer to the Mapping with Backend Descriptors.

##### 3.3.2.2.1. Single Operation

##### 3.3.2.2.2. Pointwise Operations After Convolution 1

##### 3.3.2.2.3. Pointwise Operations After Convolution 2

##### 3.3.2.2.4. Pointwise Operations Before Matrix Multiplication

##### 3.3.2.2.5. Convolution Producer Node in Middle of DAG

#### 3.3.2.3. Operation specific Constraints for the Runtime Fusion Engines

Note that these constraints are in addition to (1) any constraints mentioned in the NVIDIA cuDNN Backend API, and (2) limitations in relation to other operations in the directed acyclic graph (DAG), as mentioned in the Limitations section.

##### 3.3.2.3.1. Convolutions

- **`ConvolutionFwd`**：This operation represents forward convolution, that is, computing the response tensor of image tensor convoluted with filter tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD…
- **`ConvolutionBwFilter`**：This operation represents convolution backward filters, that is, computing filter gradients from a response and an image tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FI…
- **`ConvolutionBwData`**：This operation represents convolution backward data, that is, computing input data gradients from a response and a filter tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_D…
|  | Input Tensor Attribute Name | Output Tensor Attribute Name |
|---|---|---|
| ConvolutionFwd | CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W | CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y |
| ConvolutionBwFilter | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W |
| ConvolutionBwData | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X |

| Attribute | Support |
|---|---|
| CUDNN_ATTR_CONVOLUTION_MODE | CUDNN_CROSS_CORRELATION |
| CUDNN_ATTR_CONVOLUTION_COMP_TYPE | For ConvolutionFwdCUDNN_DATA_HALF,CUDNN_DATA_INT32, andCUDNN_DATA_FLOAT For ConvolutionBwDataand ConvolutionBwFilter Only CUDNN_DA… |
| CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS | 2 or 3 |
| CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA | 1.0f |
| CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA | 0.0f |

| Tensor X Data Type | Tensor W Data Type | Convolution Compute Type | Tensor Y Data Type | Supported Architecture |
|---|---|---|---|---|
| INT8 | INT8 | INT32 | INT32/FLOAT | Ampere or newer |
| FP8_E4M3 | FP8_E4M3 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E4M3 | FP8_E5M2 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E5M2 | FP8_E4M3 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E5M2 | FP8_E5M2 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP16 | FP16 | FLOAT | FP16/FLOAT | Volta or newer |
| BF16 | BF16 | FLOAT | FLOAT | Volta or newer |
| FP32(TF32) | FP32(TF32) | FLOAT | FLOAT | Ampere or newer |

| Tensor Data Type | Number of input and output channels for NVIDIA Hopper Architecture | Number of input and output channels for NVIDIA Ampere and Ada Lovelace | Number of input and output channels for NVIDIA Volta/Turing Architecture |
|---|---|---|---|
| INT8 | Multiple of 4 | Multiple of 4 | Multiple of 16 |
| FP8 | Multiple of 16 | N/A | N/A |
| FP16/BF16 | Multiple of 2 | Multiple of 2 | Multiple of 8 |
| FP32(TF32) | Any value | Any value | Multiple of 4 |

| Operation | Batch size for FP8 data type on NVIDIA Hopper Architecture | Batch size for other data types |
|---|---|---|
| ConvolutionFwd | Any | Any |
| ConvolutionBwFilter | Multiple of 16 | Any |
| ConvolutionBwData | Multiple of 16 | Any |

The FP8 data type since Hopper architecture has two variants: CUDNN_DATA_FP8_E4M3 and CUDNN_DATA_FP8_E5M2 as I/O data types. Using them as inputs to the operation will result in FP8 Tensor Cores being used. The precision of the accumulation inside the FP8 Tensor Cores is controlled by the compute type, which may have one of two possible values: CUDNN_DATA_FLOAT and CUDNN_DATA_F…

CUDNN_DATA_FAST_FLOAT_FOR_FP8 is faster and sufficiently accurate for inference or the forward pass of training. However, for FP8 training backward pass computations (that is, computing weight and activation gradients), we recommend choosing the more accurate CUDNN_DATA_FLOAT compute type to preserve a higher level of accuracy which may be necessary for some models.

| Operation | Recommended I/O type | Recommended compute type |
|---|---|---|
| ConvolutionFwd | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FAST_FLOAT_FOR_FP8 CUDNN_DATA_FLOAT |
| ConvolutionBwData | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FLOAT |
| BatchNorm | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FLOAT |
| Pooling | CUDNN_DATA_FP8_E4M3 CUDNN_DATA_FP8_E5M2 | CUDNN_DATA_FLOAT |
| Pointwise | CUDNN_DATA_FP8_E4M3 CUDNN_DATA_FP8_E5M2 | CUDNN_DATA_FLOAT |

##### 3.3.2.3.2. MatMul

The following two tables list the constraints for MatMul operations, in addition to any general constraints as listed in the NVIDIA cuDNN Backend API, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when MatMul is used in the runtime fusion engines. Besides the layouts of operand A, B, and…

| Attribute | Support |
|---|---|
| CUDNN_ATTR_MATMUL_COMP_TYPE | CUDNN_DATA_HALF,CUDNN_DATA_INT32, and CUDNN_DATA_FLOAT |

| Tensor A Data Type | Tensor B Data Type | Matmul Compute Type | Tensor C Data Type | Supported Architecture |
|---|---|---|---|---|
| INT8 | INT8 | INT32 | INT32/FLOAT | Ampere or newer |
| FP8_E4M3 | FP8_E4M3 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E4M3 | FP8_E5M2 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E5M2 | FP8_E4M3 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP8_E5M2 | FP8_E5M2 | FLOAT/FAST_FLOAT_FOR_FP8 | FLOAT | Hopper or newer |
| FP16 | FP16 | FLOAT | FP16/FLOAT | Volta or newer |
| BF16 | BF16 | FLOAT | FLOAT | Volta or newer |
| FP32(TF32) | FP32(TF32) | FLOAT | FLOAT | Ampere or newer |

| Tensor Data Type | Number of input and output channels for NVIDIA Hopper architecture | Innermost dimension for NVIDIA Ampere architecture and NVIDIA Ada Lovelace | Innermost dimension for NVIDIA Volta and NVIDIA Turing architecture |
|---|---|---|---|
| INT8 | Multiple of 4 | Multiple of 4 | Multiple of 16 |
| FP8 | Multiple of 16 | N/A | N/A |
| FP16/BF16 | Multiple of 2 | Multiple of 2 | Multiple of 8 |
| FP32(TF32) | Any value | Any value | Multiple of 4 |

##### 3.3.2.3.3. Pointwise

The following table lists the constraints for pointwise operations, in addition to the general constraints listed above, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when these operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_ATTR_OPERATION_POINTWISE_YDESC and, if applicable, CUDNN_ATTR_OPE… | For any of the logical operators (CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, and CUDNN_POINTWISE_LOGICAL_NOT), data… |
| CUDNN_ATTR_POINTWISE_MATH_PREC | For any of the logical operators (CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, and CUDNN_POINTWISE_LOGICAL_NOT), math… |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1 | 1.0f |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2 | 1.0f |

##### 3.3.2.3.4. GenStats

The following table lists the constraints for GenStats operations, in addition to the general constraints listed above, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when GenStats operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_GENSTATS_XDESC | Prior to the NVIDIA Ampere architecture GPU: CUDNN_DATA_HALF On NVIDIA Ampere architecture and later: CUDNN_DATA_HALF and CUDNN_DA… |
| Tensor shape for CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC and CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC | Both should be of shape [1, C, 1, 1] for 2D conv or [1, C, 1, 1, 1] for 3D conv. |
| Tensor data type for CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC and CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_POINTWISE_MATH_PREC | CUDNN_DATA_FLOAT |
| Tensor layout for CUDNN_ATTR_OPERATION_GENSTATS_XDESC, CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC and CUDNN_ATTR_OPERATION_GENSTATS_SQS… | NHWC fully packed |

##### 3.3.2.3.5. Reduction

The following two tables are constraints for Reduction forward operations, in addition to the general constraints listed above, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when Reduction operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_REDUCTION_YDESC | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_REDUCTION_COMP_TYPE | CUDNN_DATA_FLOAT |
| Tensor layout for CUDNN_ATTR_OPERATION_REDUCTION_XDESC and CUDNN_ATTR_OPERATION_REDUCTION_YDESC | NHWC/NDHWC/BMN fully packed |
| CUDNN_ATTR_REDUCTION_OPERATOR | CUDNN_REDUCE_TENSOR_ADD, CUDNN_REDUCE_TENSOR_MIN, and CUDNN_REDUCE_TENSOR_MAX |

| Reduction Operation | Reduction Pattern |  |
|---|---|---|
| Input | Output |  |
| Standalone reduction operation | [N, C, H, W] | [N, 1, H, W] |
| [1, C, 1, 1] |  |  |
| [1, 1, 1, 1] |  |  |
| Reduction fused after convolution fprop | [N, K, P, Q] | [N, 1, P, Q] |
| [1, K, 1, 1] |  |  |
| [1, 1, 1, 1] |  |  |
| Reduction fused after convolution backward data gradient | [N, C, H, W] | [N, 1, H, W] |
| [1, C, 1, 1] |  |  |
| [1, 1, 1, 1] |  |  |
| Reduction fused after convolution backward filter gradient | [K, C, R, S] | [K, 1, 1, 1] |
| [1, C, R, S] |  |  |
| [1, 1, 1, 1] |  |  |
| Reduction fused after matrix multiplication operation | [B, M, N] | [B, M, 1] |
| [B, 1, N] |  |  |

##### 3.3.2.3.6. ResampleFwd

The following are constraints for Resample operations, in addition to the general constraints listed above, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when Resample forward operations are used in the runtime fusion engines.

- Supported layout: NHWC or NDHWC, NCHW or NCDHW
- Spatial dimensions supported: 2 or 3
- Input dimensions supported: 4 or 5
- Packed boolean data type is not supported.
- If specified, the index tensor dimension should be equal to the response tensor dimension.
- Upsampling is not supported.
- Int64_t indices are not supported.
- Only supports symmetric padding using the prepadding backend API.
There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

- CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING
- CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING
- CUDNN_RESAMPLE_MAXPOOL
| Attribute | Average Pooling | Max Pooling |
|---|---|---|
| CUDNN_ATTR_RESAMPLE_PADDING_MODE | CUDNN_ZERO_PAD | CUDNN_NEG_INF_PAD |
| CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA | 1.0 | 1.0 |
| CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA | 0.0 | 0.0 |
| CUDNN_ATTR_RESAMPLE_COMP_TYPE | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |

For the upsampling modes, CUDNN_RESAMPLE_NEAREST is not supported for any combination of parameters. CUDNN_RESAMPLE_BILINEAR has the following support specifications.

| Attribute | Bilinear |
|---|---|
| Input dimensions | Equal to 0.5 x output dimensions |
| CUDNN_ATTR_RESAMPLE_PRE_PADDINGS | 0.5 |
| CUDNN_ATTR_RESAMPLE_POST_PADDINGS | 1 |
| CUDNN_ATTR_RESAMPLE_STRIDES | 0.5 |
| CUDNN_ATTR_RESAMPLE_WINDOW_DIMS | 2 |
| Data type for CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC and CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_RESAMPLE_COMP_TYPE | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA | 1.0 |
| CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA | 0.0 |
| CUDNN_ATTR_RESAMPLE_PADDING_MODE | CUDNN_EDGE_VAL_PAD |

###### 3.3.2.3.6.1. Resampling Index Tensor Dump for Training

- Zero-indexed row-major position of maximum value of input tensor in the resampling window.
- In case of multiple input pixels with maximum value, the first index in a left-to-right top-to-bottom scan is selected.
Select an appropriate element size for the index tensor. As a reference, any element size such that the maximum zero-indexed window position fits should be sufficient.

##### 3.3.2.3.7. ResampleBwd

The following are constraints for Resample backward operations, in addition to the general constraints listed above, and any constraints listed in the Limitations section, in relation to other operations. Note that these additional constraints only apply when Resample backward operations are used in the runtime fusion engines.

- Supported layout: NHWC or NDHWC, NCHW or NCDHW
- Spatial dimensions supported: 2 or 3
- Input dimensions supported: 4 or 5
- The index tensor should be provided for only max pooling mode, and should adhere to the format described in the resampling forward index dump section.
- The index tensor dimensions should be equal to the input gradient tensor dimensions.
- X, Y, and DY are required when max pooling mode is used.
- Int64_t indices are not supported.
There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

- CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING
- CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING
- CUDNN_RESAMPLE_MAXPOOL
| Attribute | Average Pooling | Max Pooling |
|---|---|---|
| CUDNN_ATTR_RESAMPLE_PADDING_MODE | CUDNN_ZERO_PAD | CUDNN_NEG_INF_PAD |
| CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA | 1.0 | 1.0 |
| CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA | 0.0 | 0.0 |
| CUDNN_ATTR_RESAMPLE_COMP_TYPE | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |

Backward upsampling modes are currently not supported.

### 3.3.3. Specialized Runtime Fusion Engines

The following sections highlight the supported patterns.

#### 3.3.3.1. BnAddRelu

- The pointwise nodes: Add, ReLU, and GT (greater than) are optional.
- All tensors should be in NHWC packed layout format.
- Both 4D and 5D tensors are supported.
- Only ReLU activation is supported.
- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_MODE for the norm forward operation must be set to CUDNN_BATCH_NORM.
- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_PHASE for the norm forward operation must be set to CUDNN_NORM_FWD_TRAINING.
- The batch norm input tensors: Scale, Bias, Input_running_mean, and Input_running_var must be of float data type.
- The batch norm output tensors: output_running_mean, output_running var, mean, and InvVariance must be of float data type.
- The batch norm input tensor BN_x, residual input Z and output tensor Y can be any of {FP32, FP16, BF16} data types. For FP16 and BF16 data types, the channel count C for the tensors must be a multiple of 8 while for float data type the channel count must be a…
- These patterns are supported on devices with compute capability >= 8.0.
- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS of the NormForward operation must be set.
- The size of the peerTensors vector should be equal to the number of GPUs in the node participating in the batch norm computation.
- The maximum size of the peerTensors vector is 32.
- Each GPU should operate on the same size of input data [N,C,H,W].
- The size of each peerTensor in the peerTensors vector should be equal to num_gpu * 4 * C where C is the channel count of the BN_x tensor and num_gpu is the number of GPUs in the node participating in the batch norm computation.
- All the elements of each tensor in the peerTensors vector should be memset to 0 before passing that tensor in the variant pack.

#### 3.3.3.2. DReluForkDBn

- The pointwise node dRelu is optional.
- The intermediate tensor dZ can be virtual or non-virtual.
- All tensors should be in NHWC packed layout format.
- Both 4D and 5D tensors are supported.
- Only dRelu activation is supported.
- Bitmask tensor input is needed for the dRelu node.
- The attribute CUDNN_ATTR_OPERATION_NORM_BWD_MODE for the norm backward operation must be set to CUDNN_BATCH_NORM.
- The batch norm backward input tensors: Scale, Mean, InvVariance and the output tensors dScale and dBias must be of float data type.
- dRelu input tensor dY, batch norm backward input BN_x, bias gradient dZ, and output tensor dX can be any of {FP32, FP16, BF16} data types. For FP16 and BF16 data types, the channel count C for the tensors must be a multiple of 8 while for float data type the c…
- These patterns are supported on devices with compute capability >= 8.0.
The single node multi-GPU version of this pattern is typically used for dScale and dBias gradient aggregation across GPUs. For using the multi-GPU version, the attribute CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS of the NormBackward operation must be set. Other restrictions for the peerTensors vector listed in the previous section apply for this pattern as well.

#### 3.3.3.3. Fused Attention fprop

- Input sizes supported contain small sequence lengths (<= 512).
- The operation graph is flexible to switch between different types of masks, different operations between the two matrix multiplications, and so on.
g3 can be an empty graph or a single scale operation with the scale being a scalar value (CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_MUL).

g4 can be empty or the combination of the following DAGs of cuDNN operations. Each of these DAGs is optional, as shown by the dotted line.

The combination has to obey the order in which we present them. For example, if you want to use the padding mask and softmax, the padding mask has to appear before softmax.

These operations are commonly used in attention. In the following diagram, we depict how to create a DAG for each of the operations. In later versions, we will be expanding the possible DAGs for g3 and g4.

##### Padding Mask

##### Causal Mask

##### Softmax

##### Dropout

g4 is capable of storing an intermediate tensor to global memory marked as S, which can be used for fused multi-head attention bprop. Both DAG:Softmax and DAG:Dropout have this capability. Set S as the output from the last DAG in the graph.

The tensor descriptor marked as S must have the CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16. This is because the tensor is stored in a special format and can only be consumed by fused attention bprop.

There is an additional option of generating the mask on the user end and passing it directly to the pointwise multiply. The mask needs to be of I/O data type FP16/BF16 and S will store the mask in the sign bit to communicate to bprop.

|  | Limitations Of Mha-fprop Fusions |
|---|---|
| MatMul | Compute type for both MatMul ops must be float. Input tensors must have data type FP16 or BF16. Output tensors must have data type… |
| Pointwise operations in g3 and g4 | Compute type must be FP32 (TF32). |
| Reduction operations in g3 and g4 | I/O types and compute types must be FP32 (TF32). |
| RNG operation in g3 and g4 | Data type of yTensor must be FP32 (TF32). The CUDNN_TYPE_RNG_DISTRIBUTION must be CUDNN_RNG_DISTRIBUTION_BERNOULLI. |

- All I/O tensors must have 4 dimensions, with the first two denoting the batch dimensions. The usage of rank-4 tensors in MatMul ops can be read from the NVIDIA cuDNN Backend API documentation.
- The contracting dimension (dimension K) for the first MatMul must be 64.
- The non-contracting dimension (dimensions M and N) for the first MatMul must be less than or equal to 512. In inference mode, any sequence length is functional. For training, support exists only for multiples of 64.
- The last dimension (corresponding to hidden dimensions) in Q, V, and O is expected to have stride 1.
- For the K tensor, the stride is expected to be 1 for the 2nd last dimension.
- The S tensor is expected to have CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16.

#### 3.3.3.4. Fused Attention bprop

dV   =   matmul   ( g 5   ( S ) ,   dO )

dS   =   matmul   ( dO ,   V T )

dQ   =   matmul   ( g 6   ( dS ) ,   K )

dK   =   matmul   ( Q ,   g 7   ( dS ) )

cuDNN supports the corresponding backpropagation graph for fused attention. This can be used together with the fused attention fprop graph to perform training on models that have similar architectures to BERT and T5. This is not compatible with the flash fused attention bprop operation graph.

g5, g6, and g7 can only support a fixed DAG. We are working towards generalizing these graphs.

|  | Limitations Of Mha-bprop Fusions |
|---|---|
| MatMul | Compute type for all MatMul ops must be float. Input tensors must have data type FP16 or BF16. Output tensors must have data type… |
| Pointwise operations in g5, g6, and g7 | Compute type must be FP32 (TF32). |
| Reduction operations in g5, g6, and g7 | I/O types and compute types must be FP32 (TF32). |

- All I/O tensors must have 4 dimensions, with the first two denoting the batch dimensions. The usage of rank-4 tensors in MatMul ops can be read from the NVIDIA cuDNN Backend API documentation.
- The contracting dimension (dimension K) for the second MatMul must be 64.
- The contracting dimension (dimension K) for the 1st, 2nd, and 3rd MatMul must be less than or equal to 512 and a multiple of 64.
- The last dimension (corresponding to hidden dimensions) in Q, K, V, O, and dO is expected to have stride 1.
- The S and dP tensors are expected to have CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16.

#### 3.3.3.5. Fused Flash Attention fprop

- pointwise Multiply node for attention scale after the first matmul
- pointwise Add node for the relative positional encoding to add a bias after the first matmul
- Different masking options like causal masking, padding masking, and alibi masking. Users can choose multiple masking schemes together or no masking.
- pointwise Multiply node that accepts a full tensor that can be used as a custom mask generated by the user
- pointwise Multiply node with a RNG node to signify dropout
- pointwise Multiply node with a user generated tensor acting as the dropout mask
All these DAGs are optional. A user can enable them depending on the cuDNN API they are targeting. If using the scaled_dot_product_attention_node in cuDNN frontend, they can set the provided API options to true, for example set_causal_mask(True)and internally, the frontend will add the correct graph automatically. While using the graph API directly, users can add the correspond…

The compound operations for example: Causal Mask, Softmax, and so on, can be represented using the following operation graphs in cuDNN.

| Tensor | Requirements |
|---|---|
| Q, K^T, and V tensor | All tensors must be either FP16 or BF16 data type. Contracting dimension for Q must be a multiple of 8 with maximum value 128 Non-… |
| Softmax stats | Data type must be either FP16 or BF16. Data must be be in row major format. |
| O tensor | Data type must be either FP16 or BF16. The stride for the last dimension corresponding to the hidden dim per head should be 1. |
| Seed and Offset | INT32 or INT64 scalar in host or GPU |
| Scale to Pointwise | Attention scale can be FP16/BF16/FP32. |

Inference mode can be turned on by passing the Softmax stats as a virtual tensor and setting the RNG node probability to 0.0f. The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

#### 3.3.3.6. Fused Flash Attention bprop

All the options mentioned in fprop are applicable in the bprop graph as well. The corresponding bprop frontend node contains the same options and can be configured to do the bprop. Users opting in for the graph API, again need to add the graphs of the operations they want. The graph shown below is for a standard attention layer in GPT with causal masking and dropout.

For Grouped Query Attention (GQA) and Multi Query Attention (MQA), you can configure an additional reduction node for dK and dV, which reduces the tensor from the full number of heads (Q heads) to the actual K and V heads.

| Tensor | Requirements |
|---|---|
| dQ, dK, and dV tensor | All tensors must be either FP16 or BF16 data type. The last dimension corresponding to the hidden dim per head must be a multiple… |
| Softmax sum | Data type must be FP32. Data must be in row major format. |
| dO tensor | Data type must be either FP16 or BF16. The last dimension corresponding to the hidden dim per head must be a multiple of 8 with ma… |
| dqAccum tensor | Data type must be FP32. The tensor must be memset to zero before passing to cuDNN. Data must be in row major format. |

The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

### 3.3.4. Specialized Pre-Compiled Engines

In most cases, the specialized patterns are just special cases of the generic patterns used in the runtime fusion engines, but there are some cases where the specialized pattern does not fit any of the generic patterns. If your graph pattern matches a specialized pattern, you will get at least a pattern matching engine, and you might also get runtime fusion engines as another o…

Currently, the following patterns are supported by the pattern matching engines. Some nodes are optional. Optional nodes are indicated by dashed outlines.

#### 3.3.4.1. ConvBNfprop

- The three pointwise nodes scale, bias, and ReLU are optional.
- X, Z, W, s1, b1 must all be of FP16 data type.
- Z needs to be of shape [N, C, H, W] with NHWC packed layout.
- W needs to be of shape [K, C, R, S] with KRSC packed layout.
- s1, b1 need to be of shape [1, C, 1, 1] with NHWC packed layout.
- Only ReLU activation is supported.
- All of the intermediate tensors need to be virtual, except Y needs to be non-virtual.
- I/O pointers should be 16 bytes aligned.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
- On devices with compute capability >= 9.0, we only support two patterns: the full pattern: scale + bias + ReLU + Conv + GenStats, and the partial pattern: Conv + GenStats.
- the full pattern: scale + bias + ReLU + Conv + GenStats, and
- the partial pattern: Conv + GenStats.
- The pointwise dual scale and dual bias nodes are either both present or not. This is indicated by the dashed block encircling the dual scale and dual bias nodes. In case both the nodes are missing, the dual_X tensor is directly fed as input to the add node.
- The pointwise nodes scale, bias, add, and ReLU are required nodes.
- Currently, only supported on Hopper GPUs.
- For all the other data types, layout and virtualness restrictions of the ConvBNfprop pattern apply to this pattern as well.
- dual_X, dual_scale, and dual_bias must all be of FP16 data type.
- dual_scale and dual_bias must be of shape [1,C,1,1] with NHWC packed layout.
- Intermediate outputs of the ReLU and Conv nodes: Relu_Y and Y are non-virtual. All the other intermediate outputs are virtual.
- The weight tensor W for the convolution needs to be of shape [K,C,1,1]. Only 1x1 filters with padding 0 are supported for the convolution in the DBARCS pattern.

#### 3.3.4.2. ConvBNwgrad

- The three pointwise operations are all optional, as indicated by the dashed outlines.
- Only ReLU activation is supported.
- X, s1, b1, and dy must all be of FP16 datatype.
- I/O pointers should be 16 bytes aligned.
- X, s1, b1, and dy must all have NHWC packed layouts.
- All the intermediate tensors need to be virtual.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
- On devices with compute capability >= 9.0, support is restricted to: the full pattern: scale + bias + ReLU + wgrad.
- the full pattern: scale + bias + ReLU + wgrad.

#### 3.3.4.3. ConvBiasAct

- α 1 and α 2 need to be scalars.
- The activation node is optional.
- The size of the bias tensor should be [1, K, 1, 1].
- Internal conversions are not supported. That is, the virtual output between nodes need to have the same data type as the node’s compute type, which should be the same as the epilog type of the convolution node.
- There are some restrictions on the supported combination of data types, which can be found in the API Reference (refer to cudnnConvolutionBiasActivationForward()).

#### 3.3.4.4. ConvScaleBiasAct

- α 1 and α 2 and b 2 should have the same data type/layout and can only be FP32.
- X, W, and Z can only be INT8x4 or INT8x32.
- The size of the bias tensor should be [1, K, 1, 1].
- Internal conversions are not supported. Meaning, "virtual output" between nodes needs to be the same as their compute type.
- Currently, Pointwise:ReLU is the only optional pointwise node.
This pattern is very similar as ConvBiasAct. The difference is that here, the scales α 1 and α 2 are tensors, not scalars. If they are scalars, this pattern becomes a normal ConvBiasAct.

#### 3.3.4.5. DgradDreluBNBwdWeight

- Dgrad input dy and W are of FP16 datatypes.
- Batch norm fwd inputs, X_bn is of FP16 datatype while the other tensors mean_bn, invstd_dev_bn, scale_bn, and bias_bn are FP32.
- Outputs: dScale, dBias, A,B,C are of FP32 data type.
- All pointers are 16 byte aligned.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
The BNBwdWeight operation takes in five inputs: X_bn, mean_bn, invstddev_bn, scale_bn, and dy_bn (that is, the output from the ReLUBwd node).

It produces five outputs: gradients of the batch norm scale and bias params, dScale, dBias, and coefficients A,B,C. Note that for illustration purposes, the inputs are duplicated. The inputs on the left and right are however exactly the same.

This pattern is typically used in the computation of the Batch Norm Backward Pass.

When computing the backward pass of batch norm, dScale, dBias, and dX_bn are needed. The DgradDreluBnBwdWeight pattern computes the former two. Using the generated A, B, and C we can use the following dBNApply pattern to compute dX, the input gradient, as follows dx_bn = A*dy_bn + B*X_bn +C.

The dBNApply pattern was initially supported by a pre-compiled static engine but is now supported by the generic runtime fusion engine.

Note that the DgradDreluBNBwdWeight pattern is used in combination with the forward pass pattern ConvBNfprop. Because of performance reasons, the output of batch norm Y_bn, which was calculated in ConvBNfprop (output of scale-bias), needs to be recalculated by DgradDreluBnBwdWeight. The pointwise add node subtracts mean_bn from X_bn, hence the alpha2 parameter for that node sho…

#### 3.3.4.6. FP8 Fused Flash Attention

Support exists for both training (forward and backward pass) and inference in FP8 format. The training forward pass is slightly different from the inference forward pass regarding whether some intermediate tensors are output or not.

Within the NVIDIA Hopper architecture, there are two new FP8 formats: E4M3 and E5M2. Currently, for forward pass, only when all the inputs and outputs are in E4M3 format is supported. For the backward pass, the support is only when some of the inputs and outputs are in E4M3 and some in E5M2. More general support for the FP8 formats will be added in future releases.

Due to the limited numerical precision of FP8 data type, for practical use cases, you must scale values computed in FP32 format before storing them in FP8 format, and descale the values stored in FP8 format before performing computations on them. For more information, refer to the Transformer Engine FP8 Primer.

- b - number of batches
- h - number of heads
- s - maximum length of sequences in a batch
- d - embedding dimension size of a word in a sequence

##### Scaling and Descaling

In the context of FP8, scaling refers to multiplying each element of a FP32 tensor by a quantization factor.

The quantization factor is computed as: (Max representable value in the fp8 format) / (Max absolute value seen in the tensor).

For the E4M3 format, the quantization factor is 448.f/ tensor_amax (rounded to the nearest lower power of two).

For the E5M2 format, the quantization factor is 57344.f / tensor_amax (rounded to the nearest lower power of two).

The meaning behind scaling is to spawn the full range of the FP8 format when computing on FP8 values and storing FP8 values, thereby, minimizing the precision loss. True values in FP32 format are multiplied by the quantization factor before storing them as scaled values in FP8 format. Computations on scaled values in FP8 format are descaled by multiplying with the dequantizatio…

Scaling and descaling are critical for convergence with the FP8 data type, hence cuDNN only supports graph patterns for FP8 fused attention with the scaling and descaling nodes present.

##### Unpadded Tensors

In fused flash attention, the length of different sequences in a batch can be different. The cuDNN operation graph supports an unpadded layout where all the sequences of different lengths in a batch are tightly packed. All the word embeddings after the useful length of the sequence are pushed towards the end of all sequences in the layout.

##### Forward Pass

The following figure shows the cuDNN operation graph for the fused attention forward pass. The same graph supports forward pass for both training and inference. The operation graph pattern is identified as training when M and Zinv tensors are non-virtual. When M and Zinv tensors are virtual, the operation graph pattern is identified as inference.

The FP8 tensors are expected to be scaled and the matrix multiplication computation is performed on the FP8 tensors in the scaled format. All non matrix multiplication computations are performed in FP32 precision. The output of the FP8 matrix multiplication is converted to real values in FP32 by format multiplying with the descale values.

| Tensor Name | Data Type | Dimensions |
|---|---|---|
| Q | E4M3 | [b, h, s, d] |
| K | E4M3 | [b, h, s, d] |
| V | E4M3 | [b, h, s, d] |
| Attention Scale | FP32 (by value) | [1, 1, 1, 1] |
| Descale Q | FP32 | [1, 1, 1, 1] |
| Descale K | FP32 | [1, 1, 1, 1] |
| Descale V | FP32 | [1, 1, 1, 1] |
| Scale S | FP32 | [1, 1, 1, 1] |
| Descale S | FP32 | [1, 1, 1, 1] |
| Scale O | FP32 | [1, 1, 1, 1] |
| RNG Seed | INT64 | [1, 1, 1, 1] |
| RNG Offset | INT64 | [1, 1, 1, 1] |
| Dropout Probability (p) or Keep Probability (1 - p) | FP32 | [1, 1, 1, 1] |

| Tensor Name | Data Type | Dimensions |
|---|---|---|
| O | E4M3 | [b, h, s, d] |
| Amax_O | FP32 | [1, 1, 1, 1] |
| M | FP32 (training only) | [b, h, s, 1] |
| Zinv | FP32 (training only) | [b, h, s, 1] |

| Item | Requirements |
|---|---|
| Q, K, and V tensors | Required to be interleaved. Packing layout is (b,s,3,h,d). Must be in the E4M3 FP8 data type. Can be in an unpadded tightly packed… |
| O tensor | Must be in (b,s,h,d) layout. Must be in the E4M3 format. Can be in an unpadded tightly packed layout. Either Q, K, V, and O can al… |
| All virtual tensors | All virtual tensors must be in FP32 format. |
| Compute precision | The compute precision of all operations must be FP32. |
| M, Zinv | Must be in FP32 format. Should not be in an unpadded tightly packed layout. |
| Attention Scale, Quantization (scale) and Dequantization (descale) tensors | Must be in FP32 format. |
| Match between cuDNN API specifications and passed in device tensors | There is an implicit dependency between specifications done through cuDNN API and device tensors passed in runtime. The execution… |
| Dropout probability for inference (p) | The dropout probability for forward pass inference must be zero. |
| Embedding dimension size (d) | Embedding dimension size of only 64 is supported. |
| Maximum sequence length (s) | Maximum sequence length sizes must be a multiple of 64. In addition, maximum sequence lengths sizes up-to only 512 are supported. |

##### Backward Pass

| Tensor Name | Data Type | Dimensions |
|---|---|---|
| Q | E4M3 | [b, h, s, d] |
| K | E4M3 | [b, h, s, d] |
| V | E4M3 | [b, h, s, d] |
| O | E4M3 | [b, h, s, d] |
| dO | E5M2 | [b, h, s, d] |
| M | FP32 | [b, h, s, 1] |
| Zinv | FP32 | [b, h, s, 1] |
| Attention Scale | FP32 (by value) | [1, 1, 1, 1] |
| Descale Q | FP32 | [1, 1, 1, 1] |
| Descale K | FP32 | [1, 1, 1, 1] |
| Descale V | FP32 | [1, 1, 1, 1] |
| Scale S | FP32 | [1, 1, 1, 1] |
| Descale S | FP32 | [1, 1, 1, 1] |
| Descale O | FP32 | [1, 1, 1, 1] |
| Descale dO | FP32 | [1, 1, 1, 1] |
| Scale dS | FP32 | [1, 1, 1, 1] |
| Descale dS | FP32 | [1, 1, 1, 1] |
| Scale dQ | FP32 | [1, 1, 1, 1] |
| Scale dK | FP32 | [1, 1, 1, 1] |
| Scale dV | FP32 | [1, 1, 1, 1] |
| RNG Seed | INT64 | [1, 1, 1, 1] |
| RNG Offset | INT64 | [1, 1, 1, 1] |
| Dropout Probability (p) or Keep Probability (1 - p) | FP32 | [1, 1, 1, 1] |

| Tensor Name | Data Type | Dimensions |
|---|---|---|
| dQ | E5M2 | [b, h, s, d] |
| dK | E5M2 | [b, h, s, d] |
| dV | E5M2 | [b, h, s, d] |
| Amax_dQ | FP32 | [1, 1, 1, 1] |
| Amax_dK | FP32 | [1, 1, 1, 1] |
| Amax_dV | FP32 | [1, 1, 1, 1] |
| Amax_dS | FP32 (virtual tensor dS is of E5M2 type) | [1, 1, 1, 1] |

| Item | Requirements |
|---|---|
| Q, K, and V tensors | Required to be interleaved. The packing layout is (b,s,3,h,d). Must be in the E4M3 FP8 format. Can be in an unpadded tightly packe… |
| dQ, dK, and dV tensors | Required to be interleaved. The packing layout is (b,s,3,h,d). Must be in the E5M2 FP8 format. Can be in an unpadded tightly packe… |
| O and dO tensor | Must be in (b,s,h,d) layout. Must be in the E4M3 format. Can be in an unpadded tightly packed layout. Either Q, K, V, O, dO, dQ, d… |
| All virtual tensors | All virtual tensors must be in FP32 format. |
| Compute precision | The compute precision of all operations must be FP32. |
| M, Zinv | Must be in FP32 format. Should not be in an unpadded tightly packed layout. |
| Attention Scale, Quantization (scale) and Dequantization (descale) tensors | Must be in FP32 format. |
| Match between cuDNN API specifications and passed in device tensors | There is an implicit dependency between specifications done through cuDNN API and device tensors passed in runtime. The execution… |
| Embedding dimension size (d) | Embedding dimension size of only 64 is supported. |
| Maximum sequence length (s) | Maximum sequence length sizes must be a multiple of 64. In addition, maximum sequence lengths sizes up-to only 512 are supported. |

### 3.3.5. Mapping with Backend Descriptors

| Notation used in this section | Backend descriptor |
|---|---|
| Pointwise:scale | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_MUL and with operand B broadcasting into operand X |
| Pointwise:bias | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_ADD and with operand B broadcasting into operand X |
| Pointwise:add | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_ADD and with operand B with same dimensions as X |
| Pointwise:mul | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_MUL and with operand B with same dimensions as X |
| Pointwise:ReLU | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_RELU_FWD |
| Pointwise:ReLUBwd | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_RELU_BWD |
| Pointwise:tanh | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_TANH_FWD |
| Pointwise:sigmoid | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_SIGMOID_FWD |
| Pointwise:ELU | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_ELU_FWD |
| Pointwise:{ReLU,tanh,sigmoid,ELU} | CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with one of the following modes: CUDNN_POINTWISE_RELU_FWD, CUDNN_POINTWISE_TANH_FWD,… |
| MatMul | CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR |
| ConvolutionFwd | CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR |
| ConvolutionBwFilter | CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR |
| ConvolutionBwData | CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR |
| GenStats | CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR |
| ResampleFwd | CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR |
| GenStats | CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR |
| Reduction | CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR |
| BnBwdWeight | CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR |
| NormForward | CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR |
| NormBackward | CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR |
| BOOLEAN/packed-BOOLEAN | CUDNN_DATA_BOOLEAN: As described in the NVIDIA cuDNN API Reference, this type implies that eight boolean values are packed in a si… |
| INT8 | CUDNN_DATA_INT8 |
| FP8 | CUDNN_DATA_FP8_E4M3 or CUDNN_DATA_FP8_E5M2 |
| FP16 | CUDNN_DATA_HALF |
| BF16 | CUDNN_DATA_BFLOAT16 |
| FP32 | CUDNN_DATA_FLOAT |
| TF32 | A tensor core operation mode used to accelerate floating point convolutions or matmuls. This can be used for an operation with com… |


---
上一章：[[cuDNN897-DG-Ch02-CoreConcepts]]｜索引：[[cuDNN/v8.9.7/DeveloperGuide/_index|索引]]｜下一章：[[cuDNN897-DG-Ch04-LegacyAPI]]
