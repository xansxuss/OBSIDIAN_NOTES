---
title: cuDNN 9.4.0 Developer Guide 03 - Graph API（第 1/2 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/developer/graph-api.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Developer Guide 第 3 篇：Graph API（第 1/2 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - developer-guide
---

# 3. Graph API（第 1/2 部分）

> 官方頁面：Developer Guide › Graph API（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）

- Graph API 概念：Operation Graph → Engine／EngineConfig → ExecutionPlan → VariantPack；支援 runtime fusion 與 heuristics。

The cuDNN library provides a declarative programming model for describing computation as a graph of operations. This graph API was introduced in cuDNN 8.0 to provide a more flexible API, especially with the growing importance of operation fusion.

The user starts by building a graph of operations. At a high level, the user is describing a dataflow graph of operations on tensors, which typically represents a partition of the user’s full network graph, which they would like to offload to a GPU kernel (or small set of kernels). Given a finalized graph, the user then selects and configures an engine that can execute that gra…

The graph API has two entry points:

- Backend Descriptor Types (lowest level entry point into the graph API)
- NVIDIA cuDNN Frontend API (convenience layer on top of the C backend API)
We expect that most users prefer the cuDNN frontend API because:

- It is less verbose without loss of control - all functionality accessible through the backend API is also accessible through the frontend API.
- It adds functionality on top of the backend API, like errata filters and autotuning.
- It is open source.
In either case (that is, the backend or frontend API), the high level concepts are the same.

## Key Concepts

As mentioned previously, the key concepts in the graph API are:

- Operations and Operation Graphs
- Engines and Engine Configurations
- Heuristics
These concepts are covered in the subsections below. Later we’ll go through an example to tie them all together.

### Operations and Operation Graphs

An operation graph is a dataflow graph of operations on tensors. It is meant to be a mathematical specification and is decoupled from the underlying engines that can implement it, as there may be more than one engine available for a given graph.

I/O tensors connect the operations implicitly, for example, an operation A may produce a tensor X, which is then consumed by operation B, implying that operation B depends on operation A.

### Engines and Engine Configurations

For a given operation graph, there are some number of engines that are candidates for implementing that graph. The typical way to query for a list of candidate engines is through a heuristics query, covered below.

An engine has knobs for configuring properties of the engine, like tile size (refer to cudnnBackendKnobType_t).

### Heuristics

A heuristic is a way to get a list of engine configurations that are intended to be sorted from the most performant to least performant for the given operation graph. There are three modes:

- CUDNN_HEUR_MODE_A - intended to be fast and be able to handle most operation graph patterns. It returns a list of engine configs ranked by the expected performance.
- CUDNN_HEUR_MODE_B - intended to be more generally accurate than mode A, but with the tradeoff of higher CPU latency to return the list of engine configs. The underlying implementation may fall back to the mode A heuristic in cases where we…
- CUDNN_HEUR_MODE_FALLBACK - intended to be fast and provide functional fallbacks without expectation of optimal performance.
The recommended workflow is to query either mode A or B and check for support. The first engine config with support is expected to have the best performance.

You can “auto-tune”, that is, iterate over the list and time for each engine config and choose the best one for a particular problem on a particular device. The cuDNN frontend API provides a convenient function, cudnnFindPlan(), which does this.

If all the engine configs are not supported, then use the mode fallback to find the functional fallbacks.

Expert users may also want to filter engine configs based on properties of the engine, such as numerical notes, behavior notes, or adjustable knobs. Numerical notes inform the user about the numerical properties of the engine such as whether it does datatype down conversion at the input or during output reduction. The behavior notes can signal something about the underlying imp…

## Graph API Example with Operation Fusion

The following example implements a fusion of convolution, bias, and activation.

### Creating Operation and Tensor Descriptors to Specify the Graph Dataflow

First, create three cuDNN backend operation descriptors.

In the following figure, the user specified one forward convolution operation (using CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR), a pointwise operation for the bias addition (using CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_ADD), and a pointwise operation for the ReLU activation (using CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mod…

You should also create tensor descriptors for the inputs and outputs of all of the operations in the graph. The graph dataflow is implied by the assignment of tensors, for example, by specifying the backend tensor Tmp0 as both the output of the convolution operation and the input of the bias operation, cuDNN infers that the dataflow runs from the convolution into the bias. The…

- Graphs with more than one operation node do not support in-place operations (that is, where any of the input UIDs matches any of the output UIDs). Such in-place operations are considered cyclic in later graph analysis and deemed unsupported…
- The operation descriptors can be created and passed into cuDNN in any order, as the tensor UIDs are enough to determine the dependencies in the graph.

### Finalizing The Operation Graph

Second, the user finalizes the operation graph. As part of finalization, cuDNN performs the dataflow analysis to establish the dependency relationship between operations and connect the edges, as illustrated in the following figure. In this step, cuDNN performs various checks to confirm the validity of the graph.

### Configuring An Engine That Can Execute The Operation Graph

Third, given the finalized operation graph, the user must select and configure an engine to execute that graph, which results in an execution plan. As mentioned in Heuristics, the typical way to do this is:

- Query heuristics mode A or B.
- Look for the first engine config with functional support (or auto-tune all the engine configs with functional support).
- If no engine config was found in (2), try querying the fallback heuristic for more options.
Executing The Engine

Finally, with the execution plan constructed and when it comes time to run it, the user should construct the backend variant pack by providing the workspace pointer, an array of UIDs, and an array of device pointers. The UIDs and the pointers should be in the corresponding order. With the handle, the execution plan and variant pack, the execution API can be called and the compu…

## Supported Graph Patterns

The cuDNN Graph API supports a set of graph patterns. These patterns are supported by a large number of engines, each with their own support surfaces. These engines are grouped into four different classes, as reflected by the following four subsections: pre-compiled single operation engines, generic runtime fusion engines, specialized runtime fusion engines, and specialized pre…

Since these engines have some overlap in the patterns they support, a given pattern may result in zero, one, or more engines.

### Pre-Compiled Single Operation Engines

One basic class of engines includes pre-compiled engines that support an operation graph with just one operation; specifically: ConvolutionFwd, ConvolutionBwdFilter, ConvolutionBwdData, or ConvolutionBwBias. Their more precise support surface can be found in the NVIDIA cuDNN API Reference.

#### ConvolutionBwdData

ConvolutionBwdData computes the convolution data gradient of the tensor dy. In addition, it uses scaling factors ɑ and ꞵ to blend this result with the previous output. This graph operation is similar to cudnnConvolutionBackwardData().

#### ConvolutionBwdFilter

ConvolutionBwdFilter computes the convolution filter gradient of the tensor dy. In addition, it uses scaling factors ɑ and ꞵ to blend this result with the previous output. This graph operation is similar to cudnnConvolutionBackwardFilter().

#### ConvolutionFwd

ConvolutionFwd computes the convolution of X with filter data W. In addition, it uses scaling factors ɑ and ꞵ to blend this result with the previous output. This graph operation is similar to cudnnConvolutionForward().

#### NormalizationBackward

NormalizationBackward computes the gradient dX and the scale and bias gradients dScale and dBias. This operation supports multiple modes which are set by the attribute CUDNN_ATTR_OPERATION_NORM_BWD_MODE. The precompiled engines support instance and layer norm backward while batch norm backward is supported by a specialized runtime compiled engine (refer to DReluForkDBn). The me…

| Node and Other Attributes | Instance Normalization Backward | Layer Normalization Backward | RMS Normalization Backward |
|---|---|---|---|
| operation | normBwd | normBwd | normBwd |
| X | [N, C, (D), H, W], input, I type | [N, C, (D), H, W], input, I type | [N, C, (D), H, W], input, I type |
| Mean | [N,C,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type | N/A |
| InvVariance | [N,C,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type | [N,1,(1),1,1], input, compute type |
| Scale | [1,C,(1),1,1], input weight, W type | [1,C,(D),H,W], input weight, W type | [1,C,(D),H,W], input weight, W type |
| DY | [N, C, (D), H, W], input, O type | [N, C, (D), H, W], input, O type | [N, C, (D), H, W], input, O type |
| DX | [N, C, (D), H, W], output, I type | [N, C, (D), H, W], output, I type | [N, C, (D), H, W], output, I type |
| Dscale | [1,C,(1),1,1], output, W type | [1,C,(D),H,W], output, W type | [1,C,(D),H,W], output, W type |
| Dbias | [1,C,(1),1,1], output, W type | [1,C,(D),H,W], output, W type | Optional |
| mode | CUDNN_INSTANCE_NORM | CUDNN_LAYER_NORM | CUDNN_RMS_NORM |
| Supported layout | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC |
| Supported I and O types | FP16, FP32, BF16 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Supported compute type | FP32 | FP32 | FP32 |
| Supported W types | FP32 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Alignment requirements for I/O type | 8 bytes aligned | 16 bytes aligned | 16 bytes aligned |

For each operation, all applicable tensors must have the same layout. Neither mixed I/O types, nor mixed compute types are supported.

Layer Norm and RMS Norm are also supported by specialized runtime compiled engines, CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 3 for normalization backward operations. For these more performant engines, sizeof(Itype) >= sizeof(Otype) restriction applies.

#### NormalizationForward

NormalizationForward computes the normalization output Y from the input X. This operation is used in both the inference and training phase. The phases are distinguished by the attribute CUDNN_ATTR_OPERATION_NORM_FWD_PHASE.

This operation supports different normalization modes which are set by the attribute CUDNN_ATTR_OPERATION_NORM_FWD_MODE. The dashed lines indicate optional inputs, which are typically used in the batch norm mode of this operation. Currently, instance norm and layer norm are supported via both precompiled and specialized runtime compiled engines while batch norm and RMS norm are…

| Node and Other Attributes | Instance Normalization Forward | Layer Normalization Forward | RMS Normalization Forward |
|---|---|---|---|
| operation | normFwd | normFwd | normFwd |
| X | [N, C, (D), H, W], input, I type | [N, C, (D), H, W], input, I type | [N, C, (D), H, W], input, I type |
| Mean | [N,C,(1),1,1], output, compute type, only applicable to fmode CUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type, only applicable to fmode CUDNN_NORM_FWD_TRAINING | N/A |
| InvVariance | [N,C,(1),1,1], output, compute type, only applicable to fmode CUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type, only applicable to fmode CUDNN_NORM_FWD_TRAINING | [N,1,(1),1,1], output, compute type,only applicable to fmode CUDNN_NORM_FWD_TRAINING |
| Scale | [1,C,(1),1,1], input weight, W type | [1,C,(D),H,W], input weight, W type | [1,C,(D),H,W], input weight, W type |
| Bias | [1,C,(1),1,1], input weight, W type | [1,C,(D),H,W], input weight, W type | Optional (no bias by default) |
| Y | [N, C, (D), H, W], output, O type | [N, C, (D), H, W], output, O type | [N, C, (D), H, W], output, O type |
| epsilonDesc | [1,1,1,1], input, constant | [1,1,1,1], input, constant | [1,1,1,1], input, constant |
| mode | CUDNN_INSTANCE_NORM | CUDNN_LAYER_NORM | CUDNN_RMS_NORM |
| Supported fmode | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE | CUDNN_NORM_FWD_TRAINING, CUDNN_NORM_FWD_INFERENCE |
| Supported layout | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC | NC(D)HW, N(D)HWC |
| Supported I and O types | FP16, FP32, BF16 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Supported compute type | FP32 | FP32 | FP32 |
| Supported weight types, W type | FP32 | FP16, FP32, BF16 | FP16, FP32, BF16 |
| Alignment requirements for I/O type | 8 bytes aligned | 16 bytes aligned | 16 bytes aligned |

For each operation, all applicable tensors must have the same layout.

Layer Norm and RMS Norm are also supported by specialized runtime compiled engines, CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 3 with fmode set to CUDNN_NORM_FWD_TRAINING and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 4 with fmode set to CUDNN_NORM_FWD_INFERENCE. For these more performant engines, sizeof(Itype) >= sizeof(Otype) restriction applies. For non-runtime compiled engines, W type is the c…

### Generic Runtime Fusion Engines

The engines documented in the previous section support single-op patterns. Of course, for fusion to be interesting, the graph needs to support multiple operations. And ideally, we want the supported patterns to be flexible to cover a diverse set of use cases. To accomplish this generality, cuDNN has runtime fusion engines that generate the kernel (or kernels) at runtime based o…

We can think of the support surface as covering the following generic patterns:

- Matmul fusions: \(g_{2}\left( C=Matmul\left( A=g_{1A} \left( inputs \right), B=g_{1B} \right(inputs)), inputs \right)\)
- ConvolutionFwd fusions: \(g_{2}\left( Y=ConvolutionFwd\left( X=g_{1} \left( inputs \right), W\right), inputs \right)\)
- ConvolutionBwdFilter fusions: \(g_{2}\left( dw=ConvolutionBwdFiler\left( dy, X=g_{1} \right(inputs)), inputs \right)\)
- ConvolutionBwdData fusions: \(g_{2}\left( dx=ConvolutionBwdData\left( dy=g_{1} \left( inputs \right), W \right), inputs \right)\)
- Pointwise fusions: \(g_{2}\left( inputs \right)\)
Note

- g 1 (including g 1A and g 1B) indicates fusion operations applied to the inputs of the matmul and convolution operation.
- g 2 indicates fusion operations apply to the output of the matmul and convolution operation.
- g 2 can have more than one output.
- The fusion patterns in g 1 will be referred to as the mainloop fusion, and the fusion patterns in g 2 will be referred to as the epilogue fusion.
- The arrow going into g 2 can go into any of g 2 nodes and does not necessarily need to feed into a root node.
- The abbreviated notations for operations are used in the diagrams and throughout the text for visualization purposes.

#### Support Surface

The generic runtime fusion engine includes three independent support surfaces indexed as 90, 80, and 70. A cuDNN graph that fulfills the requirements of at least one support surface will be able to be executed by the generic runtime fusion engine. The following table lists a summary of the features in each support surface. For best performance, we recommend targeting the highes…

| Feature | Support Surface 90 | Support Surface 80 | Support Surface 70 |
|---|---|---|---|
| Compute Capability | >= 9.0 | >= 8.0 | >= 7.0 |
| Matmul Fusions | Supported | Supported | Supported |
| ConvolutionFwd Fusions | Supported | Supported | Supported |
| ConvolutionBwdFilter Fusions | Supported | Not Supported | Supported |
| ConvolutionBwdData Fusions | Partially Supported | Not Supported | Supported |
| Pointwise and Reduction Fusions | Not Supported | Not Supported | Supported |
| FP8 Matmul and Convolution Operations | Supported | Supported for Compute Capability >= 8.9 | Not Supported |
| g 1 (Mainloop) Fusions | Supported | Supported | Partially Supported |
| g 2 (Epilogue) Fusions | Supported | Supported | Supported |
| Mixed Input Precision Matmul/Convolution | Supported | Supported | Not Supported |
| Grouped Convolution | Supported | Supported | Not Supported |

The detailed supported features of each support surface are listed in the following subsections.

##### Support Surface 90

Compute Capability

- NVIDIA GPUs with compute capability 9.0 are supported.
Generic Limitations

- Strided ConvolutionBwdData fusions are not supported.
- Pointwise and Reduction fusions are not supported.
Advanced Matmul/Convolution Variations

- Mixed input precision Matmul, ConvolutionFwd, and ConvolutionBwdData fusions are supported.
- Grouped ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData fusions are supported.
I/O and Intermediate Data Type

- The input tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}.
- The input tensor data type of Matmul, ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData operations can be any of {FLOAT, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}.
- The output tensor data type can be any of {INT64, FLOAT, INT32, HALF, BFLOAT16, INT8, UINT8, FP8_E4M3, FP8_E5M2}.
- The output data types of CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations can only be FLOAT.
- The intermediate virtual tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}, and this intermediate storage type is obeyed by the code-generator. Generally, FP32 is recommended.
Compute Data Type

- Compute data type can be either FP32 or INT32 for CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations.
- Compute data type can only be FP32 for CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations.
- The support surface of the compute data type of Matmul, ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData operations depends on the input data types of the operation. The combinatory support surface is listed in the following tab…
| matmul / convolution Operation Input Data Type | matmul / convolution Operation Compute Data Type |
|---|---|
| INT8 | INT32 |
| FP8_E4M3, FP8_E5M2 | FLOAT, FAST_FLOAT_FOR_FP8 |
| HALF | FLOAT, HALF |
| BFLOAT16 | FLOAT |
| FLOAT | FLOAT |

Mainloop Fusions: g :sub:`1`

- g 1 is a directed acyclic graph (DAG) that can consist of zero or any number of the CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations.
- All the input tensors must have an alignment of 128 bits. For grouped ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData fusions, the alignment requirement is per group.
- All the intermediate tensors must be virtual.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor A must have dimension dim[B, M, K] or dim[1, M, K]. Dimensions of input tensors to g 1A can be dim[1, 1, 1], dim[B, 1, 1],… | All tensors can be in either row-major or column-major layout. The leading dimension must be fully packed. |
| ConvolutionFwd fusions | Tensor X must have dimension dim[N, C, (D,) H, W]. Dimensions of tensors operating with X can be dim[1, 1, (1,) 1, 1], dim[1, C, (… | All tensors must be in NHWC layout. The leading dimension must be fully packed. |
| ConvolutionBwdFilter fusions | Tensor dy must have dimension dim[N, K, (O,) P, Q]. Tensor X must have dimension dim[N, C, (D,) H, W]. Fusion operation in g 1 is… | All tensors can be in either NHWC or CHWN layout. For INT8, FP8_E4M3, and FP8_E5M2 data types, dy or X being in NHWC layout may re… |
| ConvolutionBwdData fusions | Tensor dy must have dimension dim[N, K, (O,) P, Q]. Dimensions of tensors operating with dy can be dim[1, 1, (1,) 1, 1], dim[1, K,… | All tensors can be in either NHWC or CHWN layout. For INT8, FP8_E4M3, and FP8_E5M2 data types, dy being in CHWN layout or W being… |

Epilogue Fusion: g :sub:`2`

- g 2 is a directed acyclic graph (DAG) that can consist of zero or any number of the CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operation and zero or one CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation.
- CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation can only be the exit node of g 2.
- All the input and output tensors must have an alignment of 8 bits. For grouped ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData fusions, the alignment requirement is per group.
- In CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations, the tensors being broadcasted cannot be placed as the first input.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor C must have dimension dim[B, M, N] and be the first input operand of each operation. Dimensions of other input tensors to g… | All tensors can be in either row-major or column-major layout, but need to be the same. The leading dimension must be fully packed… |
| ConvolutionFwd fusions | Tensor Y must have dimension dim[N, K, (O,) P, Q] and be the first input operand of each operation. Dimensions of other input tens… | All tensors must be in an NHWC layout. The leading dimension must be fully packed. |
| ConvolutionBwdFilter fusions | Tensor dw must have dimension dim[K, C, (T,) R, S] and be the first input operand of each operation. Dimensions of other input ten… | All tensors must be in an NHWC layout. The leading dimension must be fully packed. |
| ConvolutionBwdData fusions | Tensor dx must have dimension dim[N, C, (D,) H, W]. Dimensions of other input tensors to g 2 can be dim[1, 1, (1,) 1, 1], dim[N, 1… | All tensors must be in an NHWC layout. The leading dimension must be fully packed. |
| Pointwise and Reduction fusions | Not Supported | Not Supported |

##### Support Surface 80

Compute Capability

- NVIDIA GPUs with compute capability 8.0, 8.6. 8.7, 8.9, and 9.0 are supported.
Generic Limitations

- ConvolutionBwdFilter fusions are not supported.
- ConvolutionBwdData fusions are not supported.
- Pointwise and Reduction fusions are not supported.
Advanced Matmul/Convolution Variations

- Mixed input precision Matmul and ConvolutionFwd fusions are supported.
- Grouped ConvolutionFwd fusions are supported.
I/O and Intermediate Data Type

- The input tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}.
- The input tensor data type of Matmul and ConvolutionFwd operations can be any of {FLOAT, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}. FP8_E4M3 and FP8_E5M2 input tensor data type of Matmul and ConvolutionFwd operations are only available with…
- The output tensor data type can be any of {INT64, FLOAT, INT32, HALF, BFLOAT16, INT8, UINT8, FP8_E4M3, FP8_E5M2}.
- The output data types of CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations can only be FLOAT.
- The intermediate virtual tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}, and this intermediate storage type is obeyed by the code-generator. Generally, FP32 is recommended.
- FP8_E4M3 and FP8_E5M2 input, output, and intermediate tensor data type is only available with compute capability 8.9 and 9.0.
Compute Data Type

- Compute data type can be either FP32 or INT32 for CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations.
- Compute data type can only be FP32 for CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations.
- The support surface of the compute data type of Matmul, ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData operations depends on the input data types of the operation. The combinatory support surface is listed in the following tab…
| matmul / convolution Operation Input Data Type | matmul / convolution Operation Compute Data Type | Note |
|---|---|---|
| INT8 | INT32 |  |
| FP8_E4M3, FP8_E5M2 | FLOAT, FAST_FLOAT_FOR_FP8 | Available with compute capability 8.9 only |
| HALF | FLOAT, HALF |  |
| BFLOAT16 | FLOAT |  |
| FLOAT | FLOAT |  |

Mainloop Fusions: g :sub:`1`

- g 1 is a directed acyclic graph (DAG) that can consist of zero or any number of the CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operation.
- All the input tensors must have an alignment of 32 bits. For ConvolutionFwd fusions with no operations in g 1, the input tensors can have an alignment of 8 bits. For grouped ConvolutionFwd fusions, the alignment requirement is per group.
- All the intermediate tensors must be virtual.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor A must have dimension dim[B, M, K] or dim[1, M, K]. Dimensions of input tensors to g 1A can be dim[1, 1, 1], dim[B, 1, 1],… | All tensors can be in either row-major or column-major layout. The leading dimension must be fully packed. |
| ConvolutionFwd fusions | Tensor X must have dimension dim[N, C, (D,) H, W]. Dimensions of tensors operating with X can be dim[1, 1, (1,) 1, 1], dim[1, C, (… | All tensors must be in an NHWC layout. The leading dimension must be fully packed. |
| ConvolutionBwdFilter fusions | Not Supported | Not Supported |
| ConvolutionBwdData fusions | Not Supported | Not Supported |

Epilogue Fusion: g :sub:`2`

- g 2 is a directed acyclic graph (DAG) that can consist of zero or any number of the CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operation and zero or one CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation.
- CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation can only be the exit node of g 2.
- All the input and output tensors must have an alignment of 8 bits. For grouped ConvolutionFwd fusions, the alignment requirement is per group.
- In CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations, the tensors being broadcasted cannot be placed as the first input.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor C must have dimension dim[B, M, N] and be the first input operand of each operation. Dimensions of other input tensors to g… | All tensors can be in either row-major or column-major layout, but need to be the same. The leading dimension must be fully packed… |
| ConvolutionFwd fusions | Tensor Y must have dimension dim[N, K, (O,) P, Q] and be the first input operand of each operation. Dimensions of other input tens… | All tensors must be in an NHWC layout. The leading dimension must be fully packed. |
| ConvolutionBwdFilter fusions | Not Supported | Not Supported |
| ConvolutionBwdData fusions | Not Supported | Not Supported |
| Pointwise and Reduction fusions | Not Supported | Not Supported |

##### Support Surface 70

Support Surface of Compute Capability

- NVIDIA GPUs with compute capability 7.0, 7.2, 7.5, 8.0, 8.6, 8.7, 8.9, and 9.0 are supported.
I/O and Intermediate Data Type

- The input tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2}.
- The input tensor data type of Matmul, ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData operations can be any of {FLOAT, HALF, BFLOAT16, INT8}.
- The output tensor data type can be any of {INT64, FLOAT, INT32, HALF, BFLOAT16, INT8, UINT8, FP8_E4M3, FP8_E5M2, BOOLEAN}.
- The output data types of CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations can only be FLOAT.
- The intermediate virtual tensor data type can be any of {FLOAT, INT32, HALF, BFLOAT16, INT8, FP8_E4M3, FP8_E5M2, BOOLEAN}, and this intermediate storage type is obeyed by the code-generator. Generally, FP32 is recommended.
- FP8_E4M3 and FP8_E5M2 data types are only allowed in pure Pointwise and Reduction fusions.
Compute Data Type

- Compute data type can be FP32 or BOOLEAN for CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations.
- Compute data type can only be FP32 for CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operations.
- The support surface of the compute data type of Matmul, ConvolutionFwd, ConvolutionBwdFilter, and ConvolutionBwdData operations depends on the input data types of the operation. The combinatory support surface is listed in the following tab…
| Matmul / Convolution Operation Input Data Type | Matmul / Convolution Operation Compute Data Type | Note |
|---|---|---|
| INT8 | INT32 | Not available for ConvolutionBwdFilter and ConvolutionBwdData fusions |
| HALF | FLOAT, HALF | Available with compute capability 8.9 only |
| HALF | FLOAT, HALF |  |
| BFLOAT16 | FLOAT |  |
| FLOAT | FLOAT |  |

Mainloop Fusions: g :sub:`1`

- g 1 is a directed acyclic graph (DAG) that can consist of zero or any number of the following operations: CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR or CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR operations, if present, should be before any Pointwise operations.
- For compute capability < 8.0, g 1 is not supported.
- All the input tensors must have an alignment of 32 bits.
- All the intermediate tensors must be virtual.
- In CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations, the tensors being broadcasted cannot be placed as the first input.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor A must have dimension dim[B, M, K] and be the first input operand of each operation. If g 1 presents, Tensor A must be in H… | All tensors can be in either fully packed row-major layout or fully packed column-major layout. All input tensors to g 1A must hav… |
| ConvolutionFwd fusions | Tensor X must have dimension dim[N, C, (D,) H, W] and be the first input operand of each operation. Tensor W must have dimension d… | All tensors must be in a fully packed NHWC layout. |
| ConvolutionBwdFilter fusions | Tensor dy must have dimension dim[N, K, (O,) P, Q] and be the first input operand of each operation. Tensor X must have dimension… | All tensors must be in a fully packed NHWC layout. |
| ConvolutionBwdData fusions | Tensor dy must have dimension dim[N, K, (O,) P, Q] and be the first input operand of each operation. Tensor W must have dimension… | All tensors must be in a fully packed NHWC layout. |

Epilogue Fusion: g :sub:`2`

- g 2 is a directed acyclic graph (DAG) that can consist of zero or any number of the following operations: CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESC…
- CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR
and zero or one CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation.

- CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR operation can only be the exit node of g 2.
- CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR operations, if present, must be the final nodes in g 2. Hence, CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR operations cannot be used in conjunction with the CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTO…
- The input tensor to a CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR or CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR operation should not be produced by another operation within this graph, but should come from global memory. These two…
- All the input and output tensors must have an alignment of 32 bits, except the output of a CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operation can have an alignment of 8 bits.
- In CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR operations, the tensors being broadcasted cannot be placed as the first input.
- The support surface of dimension and layout are listed in the table below.
| Pattern | Dimension | Layout |
|---|---|---|
| Matmul fusions | Tensor C must have dimension dim[B, M, N] and be the first input operand of each operation. Dimensions of other input tensors to g… | All tensors can be in either fully packed row-major layout or fully packed column-major layout, but need to be the same. If CUDNN_… |
| ConvolutionFwd fusions | Tensor Y must have dimension dim[N, K, (O,) P, Q] and be the first input operand of each operation. Dimensions of other input tens… | All tensors must be in a fully packed NHWC layout. |
| ConvolutionBwdFilter fusions | Tensor dw must have dimension dim[K, C, (T,) R, S] and be the first input operand of each operation. Dimensions of other input ten… | All tensors must be in a fully packed NHWC layout. |
| ConvolutionBwdData fusions | Tensor dx must have dimension dim[N, C, (D,) H, W] and be the first input operand of each operation. Dimensions of other input ten… | All tensors must be in a fully packed NHWC layout. |
| Pointwise and Reduction fusions | If all tensors are 3D, the same dimension requirements as Matmul g 2. If all tensors are 4D or 5D, the same dimension requirements… | If all tensors are 3D, the same layout requirements as Matmul g 2. If all tensors are 4D or 5D, the same layout requirements as Co… |

#### Operation Specific Constraints for the Runtime Fusion Engines

Every operation in the supported generic patterns of the runtime fusion engines is subject to a few specific constraints regarding their parameter surface. The following subsections document these.

Note that these constraints are in addition to (1) any constraints mentioned in the Backend Descriptor Types, and (2) limitations in relation to other operations in the directed acyclic graph (DAG), as mentioned in the Support Surface section.

##### Matmul

This operation represents matrix-matrix multiplication: A * B = C. For complete details on the interface, refer to the CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR section.

##### Convolutions

There are three operation nodes that represent different types of convolutions namely:

ConvolutionFwd

This operation represents forward convolution, that is, computing the response tensor of image tensor convoluted with filter tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR section.

ConvolutionBwdFilter

This operation represents convolution backward filters, that is, computing filter gradients from a response and an image tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR section.

ConvolutionBwdData

This operation represents convolution backward data, that is, computing input data gradients from a response and a filter tensor. For complete details on the interface, as well as general constraints, refer to the CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR section.

|  | Input Tensor Attribute Name | Output Tensor Attribute Name |
|---|---|---|
| ConvolutionFwd | CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W | CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y |
| ConvolutionBwdFilter | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W |
| ConvolutionBwdData | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY | CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X |

The FP8 data type since NVIDIA Ada Lovelace architecture has two variants: CUDNN_DATA_FP8_E4M3 and CUDNN_DATA_FP8_E5M2 as I/O data types. Using them as inputs to the operation will result in FP8 Tensor Cores being used. The precision of the accumulation inside the FP8 Tensor Cores is controlled by the compute type, which may have one of two possible values: CUDNN_DATA_FLOAT and…

CUDNN_DATA_FAST_FLOAT_FOR_FP8 is faster and sufficiently accurate for inference or the forward pass of training. However, for FP8 training backward pass computations (that is, computing weight and activation gradients), we recommend choosing the more accurate CUDNN_DATA_FLOAT compute type to preserve a higher level of accuracy which may be necessary for some models.

| Operation | Recommended I/O Type | Recommended Compute Type |
|---|---|---|
| ConvolutionFwd | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FAST_FLOAT_FOR_FP8, CUDNN_DATA_FLOAT |
| ConvolutionBwdData | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FLOAT |
| BatchNorm | CUDNN_DATA_FP8_E4M3 | CUDNN_DATA_FLOAT |
| Pooling | CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E5M2 | CUDNN_DATA_FLOAT |
| Pointwise | CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E5M2 | CUDNN_DATA_FLOAT |

##### Pointwise

Represents a pointwise operation that implements the equation Y = op (alpha1 * X) or Y = op (alpha1 * X, alpha2 * B). Refer to the CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR and CUDNN_BACKEND_POINTWISE_DESCRIPTOR sections for more information and general constraints.

The following tables list the constraints for Pointwise operations, in addition to the general constraints listed above, and any constraints listed in the Support Surface section, in relation to other operations. Note that these additional constraints only apply when these operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_ATTR_OPERATION_POINTWISE_YDESC and, if applicable, CUDNN_ATTR_OPE… | For all operators, all data types are supported. |
| CUDNN_ATTR_POINTWISE_MATH_PREC | For any of the logical operators (CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, and CUDNN_POINTWISE_LOGICAL_NOT), math… |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1 | 1.0f |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2 | 1.0f |

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_ATTR_OPERATION_POINTWISE_YDESC and, if applicable, CUDNN_ATTR_OPE… | For any of the logical operators (CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, and CUDNN_POINTWISE_LOGICAL_NOT), data… |
| CUDNN_ATTR_POINTWISE_MATH_PREC | For any of the logical operators (CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, and CUDNN_POINTWISE_LOGICAL_NOT), math… |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1 | 1.0f |
| CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2 | 1.0f |

##### GenStats

Represents an operation that generates per-channel statistics. Refer to the CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR section for more information and general constraints.

The following table lists the constraints for GenStats operations, in addition to the general constraints listed above, and any constraints listed in the Support Surface section, in relation to other operations. Note that these additional constraints only apply when GenStats operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_GENSTATS_XDESC | Prior to the NVIDIA Ampere architecture GPU: CUDNN_DATA_HALF On NVIDIA Ampere architecture and later: CUDNN_DATA_HALF and CUDNN_DA… |
| Tensor shape for CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC and CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC | Both should be of shape [1, C, 1, 1] for 2D conv or [1, C, 1, 1, 1] for 3D conv. |
| Tensor data type for CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC and CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_POINTWISE_MATH_PREC | CUDNN_DATA_FLOAT |
| Tensor layout for CUDNN_ATTR_OPERATION_GENSTATS_XDESC, CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC, and CUDNN_ATTR_OPERATION_GENSTATS_SQ… | NHWC fully packed |

##### Reduction

This operation represents reducing values of a tensor in one or more dimensions. Refer to the CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR section for more information and general constraints.

The following table lists constraints for Reduction forward operations, in addition to the general constraints listed above, and any constraints listed in the Support Surface section, in relation to other operations. Note that these additional constraints only apply when Reduction operations are used in the runtime fusion engines.

| Attribute | Requirement |
|---|---|
| Tensor data type for CUDNN_ATTR_OPERATION_REDUCTION_YDESC | CUDNN_DATA_FLOAT |
| CUDNN_ATTR_REDUCTION_COMP_TYPE | CUDNN_DATA_FLOAT |
| Tensor layout for CUDNN_ATTR_OPERATION_REDUCTION_XDESC and CUDNN_ATTR_OPERATION_REDUCTION_YDESC | NHWC/NDHWC/BMN fully packed |
| CUDNN_ATTR_REDUCTION_OPERATOR | CUDNN_REDUCE_TENSOR_ADD, CUDNN_REDUCE_TENSOR_MIN, and CUDNN_REDUCE_TENSOR_MAX |

##### ResampleFwd

This operation represents resampling of the spatial dimensions of an image to a desired value. Resampling is supported in both directions, upsampling and downsampling. Downsampling represents the standard operation of pooling, commonly used in convolutional neural networks. Refer to the CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR section for more information and general con…

The following are constraints for ResampleFwd operations, in addition to the general constraints listed above, and any constraints listed in the Support Surface section, in relation to other operations. Note that these additional constraints only apply when ResampleFwd operations are used in the runtime fusion engines.

We allow a choice amongst four modes for resample. All modes have the following common support specifications:

- Supported layout: NHWC or NDHWC, NCHW or NCDHW
- Spatial dimensions supported: 2 or 3
- Input dimensions supported: 4 or 5
- Packed boolean data type is not supported.
- If specified, the index tensor dimension should be equal to the response tensor dimension.
When the tensor format is NCHW/NCDHW, the following additional restrictions apply:

- Upsampling is not supported.
- Int64_t indices are not supported.
- Only supports symmetric padding using the prepadding backend API.
There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

The following downsampling modes are supported:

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

##### Resampling Index Tensor Dump for Training

For max-pooling resampling mode, an index tensor can be provided to be used as a mask for backpropagation.

Values in the index tensors are:

- Zero-indexed row-major position of maximum value of input tensor in the resampling window.
- In case of multiple input pixels with maximum value, the first index in a left-to-right top-to-bottom scan is selected.
An example of index element selection:

Select an appropriate element size for the index tensor. As a reference, any element size such that the maximum zero-indexed window position fits should be sufficient.

##### ResampleBwd

This operation represents backward resampling of the spatial dimensions of an output response to a desired value. Resampling is supported in both directions, upsampling and downsampling. Backwards downsampling represents the standard operation of backward pooling, commonly used in convolutional neural networks. Refer to the CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR sectio…

The following are constraints for Resample backward operations, in addition to the general constraints listed above, and any constraints listed in the Support Surface section, in relation to other operations. Note that these additional constraints only apply when Resample backward operations are used in the runtime fusion engines.

We allow a choice amongst four modes for resample. All modes have the following common support specifications:

- Supported layout: NHWC or NDHWC, NCHW or NCDHW
- Spatial dimensions supported: 2 or 3
- Input dimensions supported: 4 or 5
For layout NHWC or NDHWC:

- The index tensor should be provided for only max pooling mode, and should adhere to the format described in the Resampling Index Tensor Dump for Training section.
- The index tensor dimensions should be equal to the input gradient tensor dimensions.
For layout NCHW or NCDHW:

- X, Y, and DY are required when max pooling mode is used.
- Int64_t indices are not supported.
There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

The following backward downsampling modes are supported:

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

#### Examples of Supported Patterns

The following sections provide examples of supported patterns, in order of increasing complexity. We employ the same color scheme as in the overall pattern to aid in identifying the structure of g 1 (blue) and g 2 (purple).

For illustration purposes, we abbreviated the operations used. For a full mapping to the actual backend descriptors, refer to the Mapping with Backend Descriptors.

##### Single Operation

The following example illustrates a convolution operation without any operations before or after it. This means, g 1 and g 2, are empty graphs.

##### Pointwise Operations After Convolution 1

In this example, g 2 consists of a sequential set of two Pointwise operations after the convolution.

##### Pointwise Operations After Convolution 2

Similar to the previous example, g 2 consists of a sequential set of multiple Pointwise operations.

##### Pointwise Operations Before Matrix Multiplication

Pointwise operations can also precede a convolution or matrix multiplication, that is, g 1 is composed of Pointwise operations.

##### Convolution Producer Node in Middle of DAG

The following pattern shows g 1 as a DAG of Pointwise operations feeding into a convolution. In addition, g 2 is a DAG consisting of two Pointwise operations. Note that the convolution is being consumed in the middle of g 2 as opposed to g 2 first node. This is a valid pattern.

##### Mixed Input Precision Matmul and Convolution

Mixed input precision for matmuls and convolutions is implemented as a special case of mainloop fusion. Inputs may have different data types and will be converted to the desired data types serving as the inputs of the matmul or convolution operation by a Pointwise:Identity operation. The following pattern shows g 1 as a DAG of Pointwise:Identity operation converting the input d…

---
上一篇：[[cuDNN940-DG-Ch02-CoreConcepts]]｜索引：[[cuDNN/v9.4.0/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNN940-DG-Ch03-GraphAPI-P2]]
