---
title: cuDNN 8.9.7 Developer Guide Ch04 - Legacy API
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Developer Guide 第 4 章：Legacy API
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/DeveloperGuide
tags:
  - cuDNN
  - developer-guide
  - nvidia
  - GPU
---

# 第 4 章 Legacy API

> 官方章節：4. Legacy API

- Legacy API 仍可用，但新功能集中在 Graph API：卷積、RNN 的支援演算法與資料格式、FP32↔FP16、padding、folding、NCHW↔NHWC 轉換，以及混合精度的數值精確度。

## 官方內容（節錄）

## 4.1. Convolution Functions

### 4.1.1. Prerequisites

### 4.1.2. Supported Algorithms

- cudnnConvolutionForward()
- cudnnConvolutionBackwardData()
- cudnnConvolutionBackwardFilter()
| Supported Convolution Function | Supported Algos |
|---|---|
| cudnnConvolutionForward | CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED |
| cudnnConvolutionBackwardData | CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED |
| cudnnConvolutionBackwardFilter | CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED |

### 4.1.3. Data and Filter Formats

- Input, filter, and output descriptors (xDesc, yDesc, wDesc, dxDesc, dyDesc and dwDesc as applicable) are of the dataType = CUDNN_DATA_HALF (that is, FP16). For FP32 dataType, refer to Conversion Between FP32 and FP16.
- The number of input and output feature maps (that is, channel dimension C) is a multiple of 8. When the channel dimension is not a multiple of 8, refer to Padding.
- The filter is of type CUDNN_TENSOR_NCHW or CUDNN_TENSOR_NHWC.
- If using a filter of type CUDNN_TENSOR_NHWC, then the input, filter, and output data pointers (X, Y, W, dX, dY, and dW as applicable) are aligned to 128-bit boundaries.

## 4.2. RNN Functions

### 4.2.1. Prerequisites

### 4.2.2. Supported Algorithms

- cudnnRNNForwardInference()
- cudnnRNNForwardTraining()
- cudnnRNNBackwardData()
- cudnnRNNBackwardWeights()
- cudnnRNNForwardInferenceEx()
- cudnnRNNForwardTrainingEx()
- cudnnRNNBackwardDataEx()
- cudnnRNNBackwardWeightsEx()
- cudnnRNNForward()
- cudnnRNNBackwardData_v8()
- cudnnRNNBackwardWeights_v8()
| RNN Function | Support Algos |
|---|---|
| All RNN functions that support Tensor Core operations. | CUDNN_RNN_ALGO_STANDARD CUDNN_RNN_ALGO_PERSIST_STATIC |

### 4.2.3. Data and Filter Formats

- For algo = CUDNN_RNN_ALGO_STANDARD: The hidden state size, input size, and the batch size is a multiple of 8. All user-provided tensors, workspace, and reserve space are aligned to 128-bit boundaries. For FP16 input/output, the CUDNN_TENSOR_OP_MATH or CUDNN_TE…
- The hidden state size, input size, and the batch size is a multiple of 8.
- All user-provided tensors, workspace, and reserve space are aligned to 128-bit boundaries.
- For FP16 input/output, the CUDNN_TENSOR_OP_MATH or CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION is selected.
- For FP32 input/output, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION is selected.
- For algo = CUDNN_RNN_ALGO_PERSIST_STATIC: The hidden state size and the input size is a multiple of 32. The batch size is a multiple of 8. If the batch size exceeds 96 (for forward training or inference) or 32 (for backward data), then the batch size constrain…
- The hidden state size and the input size is a multiple of 32.
- The batch size is a multiple of 8.
- If the batch size exceeds 96 (for forward training or inference) or 32 (for backward data), then the batch size constraints may be stricter, and large power-of-two batch sizes may be needed.
- All user-provided tensors, workspace, and reserve space are aligned to 128-bit boundaries.
- For FP16 input/output, CUDNN_TENSOR_OP_MATH or CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION is selected.
- For FP32 input/output, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION is selected.
For more information, refer to Features of RNN Functions.

### 4.2.4. Features of RNN Functions

For each of these terms, the short-form versions shown in the parenthesis are used in the tables below for brevity: CUDNN_RNN_ALGO_STANDARD (_ALGO_STANDARD), CUDNN_RNN_ALGO_PERSIST_STATIC (_ALGO_PERSIST_STATIC), CUDNN_RNN_ALGO_PERSIST_DYNAMIC (_ALGO_PERSIST_DYNAMIC), and CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION (_ALLOW_CONVERSION).

| Functions | I/O layout supported | Supports variable sequence length in batch | Commonly supported |
|---|---|---|---|
| cudnnRNNForwardInference() | Only Sequence major, packed (non-padded) | Only with _ALGO_STANDARD Require input sequences descending sorted according to length. | Mode (cell type) supported:CUDNN_RNN_RELU, CUDNN_RNN_TANH, CUDNN_LSTM, CUDNN_GRU Algo supported1 (refer to the table for for infor… |
| cudnnRNNForwardTraining() |  |  |  |
| cudnnRNNBackwardData() |  |  |  |
| cudnnRNNBackwardWeights() |  |  |  |
| cudnnRNNForwardInferenceEx() | Sequence major unpacked Batch major unpacked2 Sequence major packed3 | Only with _ALGO_STANDARD For unpacked layout, no input sorting required. 4 For packed layout, require input sequences descending s… |  |
| cudnnRNNForwardTrainingEx() |  |  |  |
| cudnnRNNBackwardDataEx() |  |  |  |
| cudnnRNNBackwardWeightsEx() |  |  |  |

| Features | _ALGO_STANDARD | _ALGO_PERSIST_STATIC | CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H | _ALGO_PERSIST_DYNAMIC |
|---|---|---|---|---|
| Half input Single accumulation Half output | Supported Half intermediate storage Single accumulation |  |  |  |
| Single input Single accumulation Single output | Supported If running on Volta, with CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION5, will down-convert and use half intermediate storage. O… |  |  |  |
| Double input Double accumulation Double output | Supported Double intermediate storage Double accumulation | Not Supported | Not Supported | Supported Double intermediate storage Double accumulation |
| LSTM recurrent projection | Supported | Not Supported | Not Supported | Not Supported |
| LSTM cell clipping | Supported |  |  |  |
| Variable sequence length in batch | Supported | Not Supported | Not Supported | Not Supported |
| Tensor Cores | Supported For half input/output, acceleration requires setting CUDNN_TENSOR_OP_MATH6 or CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION 7 Ac… | Not Supported, will execute normally ignoring CUDNN_TENSOR_OP_MATH10 or _ALLOW_CONVERSION11 |  |  |
| Other limitations |  | Max problem size is limited by GPU specifications. | Forward RNN: RELU and TANH RNN: hidden_size <= 384 LSTM and GRU: hidden_size <= 192 BackwardData RNN: RELU and TANH RNN: hidden_si… | Requires real time compilation through NVRTC |

## 4.3. Tensor Transformations

### 4.3.1. Conversion Between FP32 and FP16

#### For Convolutions

```c
// Set the math type to allow cuDNN to use Tensor Cores:
checkCudnnErr(cudnnSetConvolutionMathType(cudnnConvDesc, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
```

#### For RNNs

```c
// Set the math type to allow cuDNN to use Tensor Cores:
checkCudnnErr(cudnnSetRNNMatrixMathType(cudnnRnnDesc, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
```

### 4.3.2. Padding

### 4.3.3. Folding

With folding or channel-folding, cuDNN can implicitly format the input tensors within an internal workspace to accelerate the overall calculation. Performing this transformation for the user often allows cuDNN to use kernels with restrictions on convolution stride to support a strided convolution problem.

### 4.3.4. Conversion Between NCHW And NHWC

If your input (and output) are NCHW, then expect a layout change.

Non-Tensor Op convolutions will not perform conversions between NCHW and NHWC.

In very rare and difficult-to-qualify cases that are a complex function of padding and filter sizes, it is possible that Tensor Ops is not enabled. In such cases, users can pre-pad to enable the Tensor Ops path.

## 4.4. Mixed Precision Numerical Accuracy

For example, when the computation is performed in FP32 and the output is in FP16, the CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 (ALGO_0) has lower accuracy compared to the CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 (ALGO_1). This is because ALGO_0 does not use extra workspace, and is forced to accumulate the intermediate results in FP16, that is, half precision float, and this reduces the a…


---
上一章：[[cuDNN897-DG-Ch03-GraphAPI]]｜索引：[[cuDNN/v8.9.7/DeveloperGuide/_index|索引]]｜下一章：[[cuDNN897-DG-Ch05-OddsAndEnds]]
