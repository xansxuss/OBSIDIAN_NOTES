---
title: cuDNN 9.4.0 Developer Guide 03 - Graph API（第 2/2 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/developer/graph-api.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Developer Guide 第 3 篇：Graph API（第 2/2 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - developer-guide
---

# 3. Graph API（第 2/2 部分）

> 官方頁面：Developer Guide › Graph API（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### Specialized Runtime Fusion Engines

The specialized runtime fusion engines target and optimize specialized graph patterns that commonly occur in popular deep learning models. These engines offer limited flexibility regarding supported fusion patterns, supported data types, and supported tensor layouts. Long term, these patterns are expected to be more generic.

The following sections highlight the supported patterns.

#### BnAddRelu

In ResNet-like vision models, batch normalization followed by ReLU activation is a commonly occurring pattern. The BNAddRelu fusion pattern, supported using a runtime compiled engine, aims to optimize this recurring operation graph. It also supports single node multi-GPU batch normalization for speeding up batch norm computation in multi-GPU systems. The pattern is intended for…

The pattern is illustrated in the following diagram and its options and limitations include:

- The pointwise nodes: Add, ReLU, and GT (greater than) are optional.
- All tensors should be in NHWC packed layout format.
- Both 4D and 5D tensors are supported.
- Only ReLU activation is supported.
- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_MODE for the norm forward operation must be set to CUDNN_BATCH_NORM.
- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_PHASE for the norm forward operation must be set to CUDNN_NORM_FWD_TRAINING.
- The batch norm input tensors: Scale, Bias, Input_running_mean, and Input_running_var must be of float data type.
- The batch norm output tensors: output_running_mean, output_running_var, mean, and InvVariance must be of float data type.
- The batch norm input tensor BN_x, residual input Z and output tensor Y can be any of {FP32, FP16, BF16} data types. For FP16 and BF16 data types, the channel count C for the tensors must be a multiple of 8 while for float data type the chan…
- These patterns are supported on devices with compute capability >= 8.0.
In case of single node multi-GPU batch norm, each GPU computes the local statistics based on its input data and writes out the local statistics to the peerTensors. Each peerTensor resides on a separate GPU on the node and is used for reading and writing local statistics from the peer GPUs. This is followed by a global stats computation phase where each GPU aggregates the statis…

- The attribute CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS of the NormForward operation must be set.
- The size of the peerTensors vector should be equal to the number of GPUs in the node participating in the batch norm computation.
- The maximum size of the peerTensors vector is 32.
- Each GPU should operate on the same size of input data [N,C,H,W].
- The size of each peerTensor in the peerTensors vector should be equal to num_gpu * 4 * C where C is the channel count of the BN_x tensor and num_gpu is the number of GPUs in the node participating in the batch norm computation.
- All the elements of each tensor in the peerTensors vector should be memset to 0 before passing that tensor in the variant pack.

#### DReluForkDBn

Similar to the BnAddRelu pattern, the DReluForkDBn pattern also targets ResNet-like vision networks. It is intended to be used in backpropagation during the training phase. The DReluForkDBn pattern is supported through a runtime compiled engine that usually complements the BnAddRelu pattern. It also supports single node multi-GPU batch normalization for speeding up batch norm b…

The pattern is illustrated in the following diagram and its options and limitations include:

- The pointwise node dRelu is optional.
- The intermediate tensor dZ can be virtual or non-virtual.
- All tensors should be in NHWC packed layout format.
- Both 4D and 5D tensors are supported.
- Only dRelu activation is supported.
- Bitmask tensor input is needed for the dRelu node.
- The attribute CUDNN_ATTR_OPERATION_NORM_BWD_MODE for the norm backward operation must be set to CUDNN_BATCH_NORM.
- The batch norm backward input tensors: Scale, Mean, InvVariance and the output tensors dScale and dBias must be of float data type.
- dRelu input tensor dY, batch norm backward input BN_x, bias gradient dZ, and output tensor dX can be any of {FP32, FP16, BF16} data types. For FP16 and BF16 data types, the channel count C for the tensors must be a multiple of 8 while for f…
- These patterns are supported on devices with compute capability >= 8.0.
The single node multi-GPU version of this pattern is typically used for dScale and dBias gradient aggregation across GPUs. For using the multi-GPU version, the attribute CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS of the NormBackward operation must be set. Other restrictions for the peerTensors vector listed in the previous section apply for this pattern as well.

#### Fused Attention fprop

Mha-Fprop fusions \(O=matmul\left( S=g_{4} \left( P=matmul\left( Q, g_{3}\left( K \right) \right), V \right)\right)\) have been added to the runtime fusion engine to serve patterns that are commonly used in attention. These patterns can be used in BERT, T5, and so on.

There are two key differences to the flash fused attention patterns described in later sections:

- Input sizes supported contain small sequence lengths (<= 512).
- The operation graph is flexible to switch between different types of masks, different operations between the two matrix multiplications, and so on.
g 3 can be an empty graph or a single scale operation with the scale being a scalar value (CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR with mode CUDNN_POINTWISE_MUL).

g 4 can be empty or the combination of the following DAGs of cuDNN operations. Each of these DAGs is optional, as shown by the dotted line.

The combination has to obey the order in which we present them. For example, if you want to use the padding mask and softmax, the padding mask has to appear before softmax.

These operations are commonly used in attention. In the following diagram, we depict how to create a DAG for each of the operations. In later versions, we will be expanding the possible DAGs for g 3 and g 4.

Padding Mask

Causal Mask

Softmax

Dropout

g 4 is capable of storing an intermediate tensor to global memory marked as S, which can be used for fused multi-head attention bprop. Both DAG:Softmax and DAG:Dropout have this capability. Set S as the output from the last DAG in the graph.

The tensor descriptor marked as S must have the CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16. This is because the tensor is stored in a special format and can only be consumed by fused attention bprop.

There is an additional option of generating the mask on the user end and passing it directly to the pointwise multiplier. The mask needs to be of I/O data type FP16/BF16 and S will store the mask in the sign bit to communicate to bprop.

|  | Limitation |
|---|---|
| Matmul | Compute type for both matmul ops must be float. Input tensors must have data type FP16 or BF16. Output tensors must have data type… |
| Pointwise operations in g 3 and g 4 | Compute type must be FP32 (TF32). |
| Reduction operations in g 3 and g 4 | I/O types and compute types must be FP32 (TF32). |
| RNG operation in g 3 and g 4 | Data type of yTensor must be FP32 (TF32). The CUDNN_TYPE_RNG_DISTRIBUTION must be CUDNN_RNG_DISTRIBUTION_BERNOULLI. |

Layout requirements of Mha-fprop fusions include:

- All I/O tensors must have 4 dimensions, with the first two denoting the batch dimensions. The usage of rank-4 tensors in matmul ops can be read from the Backend Descriptor Types documentation.
- The contracting dimension (dimension K) for the first matmul must be 64.
- The non-contracting dimension (dimensions M and N) for the first matmul must be less than or equal to 512. In inference mode, any sequence length is functional. For training, support exists only for multiples of 64.
- The last dimension (corresponding to hidden dimensions) in Q, V, and O is expected to have stride 1.
- For the K tensor, the stride is expected to be 1 for the 2nd last dimension.
- The S tensor is expected to have CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16.

#### Fused Attention bprop

Mha-Bprop fusions are executed in a fused pattern in a single kernel.

\(dV=matmul\left( g_{5}\left( S \right), dO \right)\) \(dS=matmul\left( dO, VT\right)\) \(dQ=matmul\left( g_{6}\left( dS \right), K \right)\) \(dK=matmul\left( Q, g_{7}\left( dS \right)\right)\)

cuDNN supports the corresponding backpropagation graph for fused attention. This can be used together with the fused attention fprop graph to perform training on models that have similar architectures to BERT and T5. This is not compatible with the flash fused attention bprop operation graph.

g 5, g 6, and g 7 can only support a fixed DAG. We are working towards generalizing these graphs.

g 6 represents the backward pass of softmax and masking, to get dP.

There are options for the Mask DAG that you can opt-in. You can either use the padding/causal mask, general mask as an input, or not do any masking.

dBias DAG is useful to calculate the bprop of the relative positional encoding and is optional and available for you to opt-in.

g 7 is the transpose of dP the output of g 6.

|  | Limitation |
|---|---|
| Matmul | Compute type for both matmul ops must be float. Input tensors must have data type FP16 or BF16. Output tensors must have data type… |
| Pointwise operations in g 5, g 6, and g 7 | Compute type must be FP32 (TF32). |
| Reduction operations in g 5, g 6, and g 7 | I/O types and compute types must be FP32 (TF32). |

Layout requirements of Mha-bprop fusions include:

- All I/O tensors must have 4 dimensions, with the first two denoting the batch dimensions. The usage of rank-4 tensors in matmul ops can be read from the Backend Descriptor Types documentation.
- The contracting dimension (dimension K) for the second matmul must be 64.
- The contracting dimension (dimension K) for the first, second, and third matmul must be less than or equal to 512 and a multiple of 64.
- The last dimension (corresponding to hidden dimensions) in Q, K, V, O, and dO is expected to have stride 1.
- The S and dP tensors are expected to have CUDNN_ATTR_TENSOR_REORDERING_MODE set to CUDNN_TENSOR_REORDERING_F16x16.

#### Fused Flash Attention fprop

cuDNN supports flash fused attention to perform scale dot product attention commonly used in models like GPT, BERT, and so on. The general pattern supported by this engine is BMM-Softmax-BMM with many other optional features that you can opt into. You can choose to create the graph by yourself or use the custom sdpa node in cuDNN frontend. Using the frontend node will make opti…

The K-cache and V-cache inputs can be non-virtual tensors, or can optionally be composed of paged cache load operations

Pre-softmax optional DAGs cover multiple options for the users to configure:

- pointwise Multiply node for attention scale after the first matmul
- pointwise Add node for the relative positional encoding to add a bias after the first matmul
- Different masking options like causal masking, padding masking, sliding window attention, and alibi masking. Users can choose multiple masking schemes together or no masking.
- pointwise Multiply node that accepts a full tensor that can be used as a custom mask generated by the user
- pointwise nodes that represent activation functions like CUDNN_POINTWISE_TANH_FWD
Post-softmax optional DAGs cover multiple options for the users to configure:

- pointwise Multiply node with a RNG node to signify dropout
- pointwise Multiply node with a user generated tensor acting as the dropout mask
All these DAGs are optional. A user can enable them depending on the cuDNN API they are targeting. If using the sdpa node in cuDNN frontend, they can set the provided API options to true, for example use_causal_mask(True) and internally, the frontend will add the correct graph automatically. While using the graph API directly, users can add the corresponding graph of the operat…

The compound operations for example: Causal Mask, Sliding Window Mask, Softmax, and so on, can be represented using the following operation graphs in cuDNN.

Causal Mask

Padding Mask

Sliding Window Mask

Alibi Mask

Softmax

Dropout

Paged KV caches

|  | Limitation |
|---|---|
| Q, K^T, and V tensor | All tensors must be either FP16 or BF16 data type. Contracting dimension for Q must be a multiple of 8 with maximum value 256. Non… |
| Tensors for paged attention: container_K, container_V, page_table_K, page_table_v | Both containers have [b,h,block_size,d] dimensions. block_size must be a power of two. Both page_tables have [b,1,ceil(s_kv/block_… |
| Softmax stats | Data type must be FP32. Data must be in row major format. |
| O tensor | Data type must be either FP16 or BF16. The stride for the last dimension corresponding to the hidden dim per head should be 1. |
| Seed and Offset | INT32 or INT64 scalar in host or GPU |
| Scale to Pointwise | Attention scale can be FP16/BF16/FP32. |

Inference mode can be turned on by passing the Softmax stats as a virtual tensor and setting the RNG node probability to 0.0f. The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

cuDNN also supports Fused Flash Attention in FP8 data type supported on NVIDIA Hopper GPUs. In addition to the standard fprop graph, there are additional dequantization scales, quantization scales, and absolute max (amax) calculations. The current FP8 support is a subset of the features supported in BF16 support. We are actively working on expanding the support for the FP8 kern…

In the following diagram, red tensors indicate FP8 datatype tensors and black tensors are in FP32 datatype.

Pre-softmax optional DAGs cover multiple options for you to configure:

- pointwise Multiply node for attention scale after the first matmul
- Masking options include causal masking and no masking
Post-softmax optional DAGs cover multiple options for you to configure:

- Currently there is no support for dropout
|  | Limitation |
|---|---|
| Q, K^T, and V tensor | All tensors must be either E4M3 or E5M2 data type. Contracting dimension for Q must be a multiple of 16 with maximum value of 256.… |
| Softmax stats | Data type must be FP32. Data must be in row major format. |
| O tensor | Data type must be either E4M3 or E5M2. The stride for the last dimension corresponding to the hidden dim per head should be 1. |
| Scale to Pointwise | Attention scale can be FP32. |

#### Fused Flash Attention bprop

cuDNN supports the corresponding backpropagation graph for fused flash attention. This can be used together with the fprop graph to perform training on Large Language Models (LLMs).

All the options mentioned in fprop are applicable in the bprop graph as well. The corresponding bprop frontend node contains the same options and can be configured to do the bprop. Users opting in for the graph API, again need to add the graphs of the operations they want. The graph shown below is for a standard attention layer in GPT with causal masking and dropout.

Note

The bprop support for activation functions has not been added to NVIDIA Ampere GPUs; it only exists on NVIDIA Hopper GPUs.

For Grouped Query Attention (GQA) and Multi Query Attention (MQA), you can configure an additional reduction node for dK and dV, which reduces the tensor from the full number of heads (Q heads) to the actual K and V heads.

For the input and output tensors, the limitations from the fprop graph are carried over. For the bprop specific tensors, the limitations are as follows:

|  | Limitation |
|---|---|
| dQ, dK, and dV tensor | All tensors must be either FP16 or BF16 data type. The last dimension corresponding to the hidden dim per head must be a multiple… |
| Softmax sum | Data type must be FP32. Data must be in row major format. |
| dO tensor | Data type must be either FP16 or BF16. The last dimension corresponding to the hidden dim per head must be a multiple of 8 with ma… |
| dqAccum tensor | Data type must be FP32. The tensor must be memset to zero before passing to cuDNN. Data must be in row major format. |

The pattern is supported for GPUs with NVIDIA Ampere architecture and newer.

cuDNN also supports Fused Flash Attention bprop in native FP8 data type supported on NVIDIA Hopper GPUs. In addition to the standard bprop graph, there are additional dequantization scales, quantization scales, and absolute max (amax) calculations. The current FP8 Flash Attention bprop support is corresponding to the FP8 Flash Attention fprop support.

In the following diagram, red tensors indicate FP8 datatype tensors and black tensors are in FP32 datatype.

|  | Limitation |
|---|---|
| dQ, dK, and dV tensor | All tensors must be either E4M3 or E5M2 data type. The last dimension corresponding to the hidden dim per head must be 128. The st… |
| dO tensor | Data type must be either E4M3 or E5M2. The last dimension corresponding to the hidden dim per head must be 128. The stride for the… |

### Specialized Pre-Compiled Engines

The pre-compiled specialized engines target and optimize for a specialized graph pattern with a ragged support surface. Because of this targeting, these graphs do not require runtime compilation.

In most cases, the specialized patterns are just special cases of the generic patterns used in the runtime fusion engines, but there are some cases where the specialized pattern does not fit any of the generic patterns. If your graph pattern matches a specialized pattern, you will get at least a pattern matching engine, and you might also get runtime fusion engines as another o…

Currently, the following patterns are supported by the pattern matching engines. Some nodes are optional. Optional nodes are indicated by dashed outlines.

#### ConvBNfprop

The ConvBNfprop pattern is illustrated in the following figure. Its restrictions and options include:

- The three pointwise nodes scale, bias, and ReLU are optional.
- X, Z, W, s 1, b :sub:1 must all be of FP16 data type.
- Z needs to be of shape [N, C, H, W] with NHWC packed layout.
- W needs to be of shape [K, C, R, S] with KRSC packed layout.
- s 1, b :sub:1 need to be of shape [1, C, 1, 1] with NHWC packed layout.
- Only ReLU activation is supported.
- All of the intermediate tensors need to be virtual, except Y needs to be non-virtual.
- I/O pointers should be 16 bytes aligned.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
- On devices with compute capability >= 9.0, we only support two patterns: the full pattern: scale + bias + ReLU + Conv + GenStats, and the partial pattern: Conv + GenStats.
- the full pattern: scale + bias + ReLU + Conv + GenStats, and
- the partial pattern: Conv + GenStats.
Skip connections are commonly observed in ResNet-like models. To support fusions in skip connections, we support a variant of the pattern above, the DBARCS pattern (short for Dual, Scale, Bias, Add, ReLU, Conv genStats). The limitations and options of the DBARCS pattern include:

- The pointwise dual scale and dual bias nodes are either both present or not. This is indicated by the dashed block encircling the dual scale and dual bias nodes. In case both the nodes are missing, the dual_X tensor is directly fed as input…
- The pointwise nodes scale, bias, add, and ReLU are required nodes.
- Currently, only supported on Hopper GPUs.
- For all the other data types, layout and virtualness restrictions of the ConvBNfprop pattern apply to this pattern as well.
- dual_X, dual_scale, and dual_bias must all be of FP16 data type.
- dual_scale and dual_bias must be of shape [1,C,1,1] with NHWC packed layout.
- Intermediate outputs of the ReLU and Conv nodes: Relu_Y and Y are non-virtual. All the other intermediate outputs are virtual.
- The weight tensor W for the convolution needs to be of shape [K,C,1,1]. Only 1x1 filters with padding 0 are supported for the convolution in the DBARCS pattern.

#### ConvBNwgrad

The ConvBNwgrad pattern is illustrated in the following figure. Its restrictions and options include:

- The three pointwise operations are all optional, as indicated by the dashed outlines.
- Only ReLU activation is supported.
- X, s 1, b :sub:1, and dy must all be of FP16 datatype.
- I/O pointers should be 16 bytes aligned.
- X, s 1, b :sub:1, and dy must all have NHWC packed layouts.
- All the intermediate tensors need to be virtual.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
- On devices with compute capability >= 9.0, support is restricted to: the full pattern: scale + bias + ReLU + wgrad.
- the full pattern: scale + bias + ReLU + wgrad.

#### ConvBiasAct

The ConvBiasAct pattern is illustrated in the following figure. Its restrictions and options include:

- \(\alpha_{1}\) and \(\alpha_{2}\) need to be scalars.
- The activation node is optional.
- The size of the bias tensor should be [1, K, 1, 1].
- Internal conversions are not supported. That is, the virtual output between nodes needs to have the same data type as the nodes compute type, which should be the same as the epilog type of the convolution node.
- There are some restrictions on the supported combination of data types, which can be found in the API Reference (refer to cudnnConvolutionBiasActivationForward()).

#### ConvScaleBiasAct

The ConvScaleBiasAct pattern is illustrated in the following figure. Its restrictions and options include:

- \(\alpha_{1}\), \(\alpha_{2}\), and \(b_{1}\) should have the same data type/layout and can only be FP32.
- X, W, and Z can only be INT8x4 or INT8x32.
- The size of the bias tensor should be [1, K, 1, 1].
- Internal conversions are not supported. That is, the virtual output between nodes needs to be the same as their compute type.
- Currently, Pointwise:ReLU is the only optional pointwise node.
This pattern is very similar as ConvBiasAct. The difference is that here, the scales \(\alpha_{1}\) and \(\alpha_{2}\) are tensors, not scalars. If they are scalars, this pattern becomes a normal ConvBiasAct.

#### DgradDreluBNBwdWeight

The DgradDreluBNBwdWeight pattern is illustrated in the following figure. Its restrictions and options include:

- Dgrad input dy and W are of FP16 datatypes.
- Batch norm fwd inputs, X_bn is of FP16 datatype while the other tensors mean_bn, invstd_dev_bn, scale_bn, and bias_bn are FP32.
- Outputs: dScale, dBias, A, B, C are of FP32 data type.
- All pointers are 16 byte aligned.
- This pattern is only supported on devices with compute capability >= 8.0 (with the exception of NVIDIA Ada Lovelace architecture, 8.9).
DgradDreluBNBwdWeight is a pre-compiled engine that can be used in conjunction with the dBNApply pattern to compute the backwards path of batch norm.

The BNBwdWeight operation takes in five inputs: X_bn, mean_bn, invstddev_bn, scale_bn, and dy_bn (that is, the output from the ReLUBwd node).

It produces five outputs: gradients of the batch norm scale and bias params, dScale, dBias, and coefficients A, B, C. Note that for illustration purposes, the inputs are duplicated. The inputs on the left and right are however exactly the same.

This pattern is typically used in the computation of the Batch Norm Backward Pass.

When computing the backward pass of batch norm, dScale, dBias, and dX_bn are needed. The DgradDreluBnBwdWeight pattern computes the former two. Using the generated A, B, and C we can use the following dBNApply pattern to compute dX, the input gradient, as follows dx_bn = A*dy_bn + B*X_bn +C.

The dBNApply pattern was initially supported by a pre-compiled static engine but is now supported by the generic runtime fusion engine.

Note that the DgradDreluBNBwdWeight pattern is used in combination with the forward pass pattern ConvBNfprop. Because of performance reasons, the output of batch norm Y_bn, which was calculated in ConvBNfprop (output of scale-bias), needs to be recalculated by DgradDreluBnBwdWeight. The pointwise add node subtracts mean_bn from X_bn, hence the alpha2 parameter for that node sho…

#### FP8 Fused Flash Attention

cuDNN supports fused flash attention with input and output data types being in FP8 format. This FP8-specific graph pattern is supported only on Hopper (H100) GPUs.

Support exists for both training (forward and backward pass) and inference in FP8 format. The training forward pass is slightly different from the inference forward pass regarding whether some intermediate tensors are output or not.

Within the NVIDIA Hopper architecture, there are two new FP8 formats: E4M3 and E5M2. Currently, for forward pass, only when all the inputs and outputs are in E4M3 format is supported. For the backward pass, the support is only when some of the inputs and outputs are in E4M3 and some in E5M2. More general support for the FP8 formats will be added in future releases.

Due to the limited numerical precision of FP8 data type, for practical use cases, you must scale values computed in FP32 format before storing them in FP8 format, and descale the values stored in FP8 format before performing computations on them. For more information, refer to the Transformer Engine FP8 primer.

The following notation is used in this section.

- b - number of batches
- h - number of heads
- s - maximum length of sequences in a batch
- d - embedding dimension size of a word in a sequence
Scaling and Descaling

In the context of FP8, scaling refers to multiplying each element of a FP32 tensor by a quantization factor.

The quantization factor is computed as: (Max representable value in the FP8 format) / (Max absolute value seen in the tensor).

For the E4M3 format, the quantization factor is 448.f/ tensor_amax (rounded to the nearest lower power of two).

For the E5M2 format, the quantization factor is 57344.f / tensor_amax (rounded to the nearest lower power of two).

The dequantization factor is the reciprocal of the quantization factor.

The meaning behind scaling is to spawn the full range of the FP8 format when computing on FP8 values and storing FP8 values, thereby, minimizing the precision loss. True values in FP32 format are multiplied by the quantization factor before storing them as scaled values in FP8 format. Computations on scaled values in FP8 format are descaled by multiplying with the dequantizatio…

Scaling and descaling are critical for convergence with the FP8 data type, hence cuDNN only supports graph patterns for FP8 fused attention with the scaling and descaling nodes present.

Unpadded Tensors

In fused flash attention, the length of different sequences in a batch can be different. The cuDNN operation graph supports an unpadded layout where all the sequences of different lengths in a batch are tightly packed. All the word embeddings after the useful length of the sequence are pushed towards the end of all sequences in the layout.

Forward Pass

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

|  | Limitation |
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

Backward Pass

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

|  | Limitation |
|---|---|
| Q, K, and V tensors | Required to be interleaved. Packing layout is (b,s,3,h,d). Must be in the E4M3 FP8 format. Can be in an unpadded tightly packed la… |
| dQ, dK, and dV tensors | Required to be interleaved. Packing layout is (b,s,3,h,d). Must be in the E5M2 FP8 format. Can be in an unpadded tightly packed la… |
| O and dO tensor | Must be in (b,s,h,d) layout. Must be in the E4M3 format. Can be in an unpadded tightly packed layout. Either Q, K, V, O, dO, dQ, d… |
| All virtual tensors | All virtual tensors must be in FP32 format. |
| Compute precision | The compute precision of all operations must be FP32. |
| M, Zinv | Must be in FP32 format. Should not be in an unpadded tightly packed layout. |
| Attention Scale, Quantization (scale) and Dequantization (descale) tensors | Must be in FP32 format. |
| Match between cuDNN API specifications and passed in device tensors | There is an implicit dependency between specifications done through cuDNN API and device tensors passed in runtime. The execution… |
| Embedding dimension size (d) | Embedding dimension size of only 64 is supported. |
| Maximum sequence length (s) | Maximum sequence length sizes must be a multiple of 64. In addition, maximum sequence lengths sizes up-to only 512 are supported. |

### Mapping with Backend Descriptors

For readability, the operations used in this section are abbreviated. The mapping with the actual backend descriptors can be found in this table:

| Notations Used In This Section | Backend Descriptor |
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
| matmul | CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR |
| ConvolutionFwd | CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR |
| ConvolutionBwdFilter | CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR |
| ConvolutionBwdData | CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR |
| GenStats | CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR |
| ResampleFwd | CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR |
| Reduction | CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR |
| BnBwdWeight | CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR |
| NormForward | CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR |
| NormBackward | CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR |
| BOOLEAN / packed-BOOLEAN | CUDNN_DATA_BOOLEAN: As described in the cuDNN API Reference, this type implies that eight boolean values are packed in a single by… |
| INT8 | CUDNN_DATA_INT8 |
| FP8 | CUDNN_DATA_FP8_E4M3 or CUDNN_DATA_FP8_E5M2 |
| FP16 | CUDNN_DATA_HALF |
| BF16 | CUDNN_DATA_BFLOAT16 |

（表格共 27 列，僅列前 25 列，完整請見 PDF）

---
上一篇：[[cuDNN940-DG-Ch03-GraphAPI]]｜索引：[[cuDNN/v9.4.0/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNN940-DG-Ch04-LegacyAPI]]
