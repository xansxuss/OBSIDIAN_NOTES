---
title: cuDNN Release Notes（至 8.9.7） Ch01 - cuDNN Release 8.x.x
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/release-notes/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 cuDNN Release Notes（至 8.9.7） 第 1 章：cuDNN Release 8.x.x
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/ReleaseNotes
tags:
  - cuDNN
  - release-notes
  - nvidia
  - GPU
---

# 第 1 章 cuDNN Release 8.x.x

> 官方章節：1. cuDNN Release 8.x.x

- cuDNN 8.0.0 Preview → 8.9.7 各版本：Key Features and Enhancements、Fixed Issues、Known Issues。每個段落只列前 6 項，其餘見官方文件／PDF。

## 官方內容（節錄）

## 1.1. cuDNN Release 8.9.7

These are the NVIDIA cuDNN 8.9.7 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Expanded support for FP16 and BF16 fused flash attention by adding Grouped Query Attention (GQA) for NVIDIA Hopper and NVIDIA Ampere GPUs. Added an additional reduction k…

### Fixed Issues

- When using the Runtime Fusion Engine to compile for convolution backward data related fusions, if the convolution operation has both strides != 1 and dilation !=1, incorr…
- Running convolution backward data with batch size > 65535 && stride > 1 could fail with CUDNN_STATUS_NOT_SUPPORTED during the execution. This issue has been fixed.

### Known Issues

- For the ConvBiasAct operation, CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 39 may return CUDNN_STATUS_EXECUTION_FAILED when running on a system with CUDA Toolkit version 11.0.3 thro…
- ZLIB version 1.2.13 is statically linked into the cuDNN Windows dynamic libraries. Changing to the static linkage of ZLIB for other platforms will be addressed in future…
- A race condition in memory write accesses was flagged by the "compute-sanitizer" tool in some cuBLAS kernels invoked by the cuDNN multihead attention API cudnnMultiHeadAt…
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 15 20 21 22 23 25 27 34 35 36 37 38 39 40 41 43 45 46 47 48 57 59 60 | 1 2 3 19 20 22 23 24 25 26 27 28 32 33 34 35 36 40 43 46 49 51 52 53 54 55 56 57 58 59 60 62 64 65 | 8 9 10 13 15 21 22 23 24 25 29 30 31 33 34 37 38 39 40 45 46 47 48 49 50 55 56 61 | 4005 4006 4007 4010 4017 4020 4023 4024 4025 4026 4027 4028 4029 4032 4033 4037 4038 |
| V100 | 7 8 9 10 11 12 16 17 26 29 30 31 32 33 34 42 43 49 57 | 1 2 3 8 9 10 11 12 13 14 15 16 19 21 25 26 29 37 38 41 44 47 62 | 2 3 6 7 11 14 21 32 35 36 42 43 44 51 52 61 | 4001 4002 4008 4015 4016 4017 4018 4019 4020 4021 4030 |
| T4 | 9 12 13 14 15 16 18 19 24 26 30 31 34 42 43 50 57 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 31 37 39 42 44 45 48 62 | 5 12 21 26 27 28 32 43 44 51 53 54 61 | 4003 4004 4007 4009 4015 4017 4018 4019 4020 4022 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.2. cuDNN Release 8.9.6

These are the NVIDIA cuDNN 8.9.6 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- RMS normalization is now supported by cuDNN for the forward training and backwards pass with CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 3 and with CUDNN_ATTR_ENGINE_GLOBAL_INDEX =…
- Expanded support of FP16 and BF16 flash attention by adding the gradient for relative positional encoding on NVIDIA Hopper GPUs.
- FP16 and BF16 fused flash attention engine fprop performance has been improved for NVIDIA Hopper and Ampere GPUs giving a speed-up of up to 20% over cuDNN 8.9.5.
- H100 only: For input fusion of matrix multiplications, tensor A now supports arbitrary input type with scalar, row, and column broadcast or full tensor operation, and the…
- Updated runtime fusion engine heuristics for FP16 and BF16 for Matmul operation and INT8 for both Convolution and Matmul operations on the NVIDIA Hopper architecture to s…

### Fixed Issues

- Fixed a race condition where a kernel hang was observed in the ConvBNfprop pattern matching engine on the NVIDIA Hopper architecture when multiple threads were executing…
- Fixed the behavior note for the CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 3 instance normalization engine.
- On NVIDIA Hopper architectures, incorrect results were possible in the backpropagation of FP16 and BF16 flash attention with dropout enabled. This issue has been fixed.
- Possibility of a race condition with multiple threads executing the same execution plan in BF16 and FP16 flash attention has been fixed.
- On Hopper architectures, FP16 and BF16 fused flash attention training needed the layout of the gradient and the input layout to be the same. This issue has been fixed.
- Fixed typos in the sample code of Use Cases in the cuDNN API Reference documentation.

### Known Issues

- For the ConvBiasAct operation, CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 39 may return CUDNN_STATUS_EXECUTION_FAILED when running on a system with CUDA Toolkit version 11.0.3 thro…
- ZLIB version 1.2.13 is statically linked into the cuDNN Windows dynamic libraries. Changing to the static linkage of ZLIB for other platforms will be addressed in future…
- A race condition in memory write accesses was flagged by the "compute-sanitizer" tool in some cuBLAS kernels invoked by the cuDNN multihead attention API cudnnMultiHeadAt…
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 15 20 21 22 23 25 27 34 35 36 37 38 39 40 41 43 45 46 47 48 57 59 60 | 1 2 3 19 20 22 23 24 25 26 27 28 32 33 34 35 36 40 43 46 49 51 52 53 54 55 56 57 58 59 60 62 64 65 | 8 9 10 13 15 21 22 23 24 25 29 30 31 33 34 37 38 39 40 45 46 47 48 49 50 55 56 61 | 4005 4006 4007 4010 4017 4020 4023 4024 4025 4026 4027 4028 4029 4032 4033 4037 4038 |
| V100 | 7 8 9 10 11 12 16 17 26 29 30 31 32 33 34 42 43 49 57 | 1 2 3 8 9 10 11 12 13 14 15 16 19 21 25 26 29 37 38 41 44 47 62 | 2 3 6 7 11 14 21 32 35 36 42 43 44 51 52 61 | 4001 4002 4008 4015 4016 4017 4018 4019 4020 4021 4030 |
| T4 | 9 12 13 14 15 16 18 19 24 26 30 31 34 42 43 50 57 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 31 37 39 42 44 45 48 62 | 5 12 21 26 27 28 32 43 44 51 53 54 61 | 4003 4004 4007 4009 4015 4017 4018 4019 4020 4022 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.3. cuDNN Release 8.9.5

These are the NVIDIA cuDNN 8.9.5 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Announcements

- cuDNN for CUDA 12.x no longer supports Ubuntu 18.04.

### Key Features and Enhancements

- Layer normalization forward pass and backward pass performance has been improved on NVIDIA Ampere and NVIDIA Hopper GPUs for popular large language models (LLM), providin…
- SM carveout is supported on NVIDIA Hopper; whereby you can set the number of SMs to target for parallel execution. This feature allows expert users to reserve SMs for con…
- FP16 and BF16 fused flash attention engine bprop performance has been improved for NVIDIA Hopper GPUs giving a speedup of nearly 2x-3x over cuDNN 8.9.4.
- For small batch sizes, FP8 fused flash attention is 25% - 50% faster compared to cuDNN 8.9.4.

### Fixed Issues

- For NVIDIA Hopper architectures, we fixed a memory leak in the DgradDreluBNBwdWeight, ConvBNwgrad, and ConvBNfprop pattern matching engines.
- A race condition that could cause numerically inaccurate results when computing batch normalization in a multi-GPU setting has been corrected. This issue affected all pre…
- On NVIDIA Ampere and Hopper architectures, incorrect results were possible in the backpropagation of FP16 and BF16 flash attention with dropout enabled. This issue has be…
- On NVIDIA Ampere and Hopper architectures, incorrect results were possible in variable sequence lengths and when the sequence length was not a multiple of 128. This issue…
- For NVIDIA Hopper architectures, for DgradDreluBNBwdWeight, ConvBNwgrad, and ConvBNfprop matched engines, static CGA was deprecated and dynamic CGA is supported. You can…
- The documentation of cudnnDestroy has been updated to reflect the proper ordering of this call with respect to destroying the CUDA context.
- …（其餘項目請見官方文件／PDF）

### Known Issues

- On Hopper architectures, FP16 and BF16 fused flash attention training needs the layout of the gradient and the input layout to be the same.
- ZLIB version 1.2.13 is statically linked into the cuDNN Windows dynamic libraries. Changing to the static linkage of ZLIB for other platforms will be addressed in future…
- A race condition in memory write accesses was flagged by the "compute-sanitizer" tool in some cuBLAS kernels invoked by the cuDNN multihead attention API cudnnMultiHeadAt…
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 15 20 21 22 23 25 27 34 35 36 37 38 39 40 41 43 45 46 47 48 57 59 60 | 1 2 3 19 20 22 23 24 25 26 27 28 32 33 34 35 36 40 43 46 49 51 52 53 54 55 56 57 58 59 60 62 64 65 | 8 9 10 13 15 21 22 23 24 25 29 30 31 33 34 37 38 39 40 45 46 47 48 49 50 55 56 61 | 4005 4006 4007 4010 4017 4020 4023 4024 4025 4026 4027 4028 4029 4032 4033 4037 4038 |
| V100 | 7 8 9 10 11 12 16 17 26 29 30 31 32 33 34 42 43 49 57 | 1 2 3 8 9 10 11 12 13 14 15 16 19 21 25 26 29 37 38 41 44 47 62 | 2 3 6 7 11 14 21 32 35 36 42 43 44 51 52 61 | 4001 4002 4008 4015 4016 4017 4018 4019 4020 4021 4030 |
| T4 | 9 12 13 14 15 16 18 19 24 26 30 31 34 42 43 50 57 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 31 37 39 42 44 45 48 62 | 5 12 21 26 27 28 32 43 44 51 53 54 61 | 4003 4004 4007 4009 4015 4017 4018 4019 4020 4022 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.4. cuDNN Release 8.9.4

These are the NVIDIA cuDNN 8.9.4 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- FP16 and BF16 fused flash attention engine fprop performance has been improved for NVIDIA Hopper GPUs giving a speedup of nearly 2x-3x over cuDNN 8.9.3.

### Fixed Issues

- Fixed IMA in the grouped_direct kernel for tensor sizes greater than 2^32 / [size of input element data type].
- Fixed large overhead of enabling dropout in FP16 and BF16 fused flash attention engine for training.
- Fixed the output for the dx tensor in FP8 backwards data grouped convolutions. Previously, the values for only the first group were written, with zeros written elsewhere.

### Known Issues

- On NVIDIA Ampere and Hopper architectures, incorrect results are possible in variable sequence lengths and when the sequence length is not a multiple of 128.
- ZLIB version 1.2.13 is statically linked into the cuDNN Windows dynamic libraries. Changing to the static linkage of ZLIB for other platforms will be addressed in future…
- For NVIDIA Hopper architectures, for DgradDreluBNBwdWeight, ConvBNwgrad, and ConvBNfprop matched engines, static CGA is deprecated and dynamic CGA is supported. You can o…
- A race condition in memory write accesses was flagged by the "compute-sanitizer" tool in some cuBLAS kernels invoked by the cuDNN multihead attention API cudnnMultiHeadAt…
- The FP8 fused flash attention is known to be slower than FP16 fused flash attention for small batch sizes.
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 15 20 21 22 23 25 27 34 35 36 37 38 39 40 41 43 45 46 47 48 57 59 60 | 1 2 3 19 20 22 23 24 25 26 27 28 32 33 34 35 36 40 43 46 49 51 52 53 54 55 56 57 58 59 60 62 64 65 | 8 9 10 13 15 21 22 23 24 25 29 30 31 33 34 37 38 39 40 45 46 47 48 49 50 55 56 61 | 4005 4006 4007 4010 4017 4020 4023 4024 4025 4026 4027 4028 4029 4032 4033 4037 4038 |
| V100 | 7 8 9 10 11 12 16 17 26 29 30 31 32 33 34 42 43 49 57 | 1 2 3 8 9 10 11 12 13 14 15 16 19 21 25 26 29 37 38 41 44 47 62 | 2 3 6 7 11 14 21 32 35 36 42 43 44 51 52 61 | 4001 4002 4008 4015 4016 4017 4018 4019 4020 4021 4030 |
| T4 | 9 12 13 14 15 16 18 19 24 26 30 31 34 42 43 50 57 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 31 37 39 42 44 45 48 62 | 5 12 21 26 27 28 32 43 44 51 53 54 61 | 4003 4004 4007 4009 4015 4017 4018 4019 4020 4022 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.5. cuDNN Release 8.9.3

These are the NVIDIA cuDNN 8.9.3 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Major improvements in the FP16/BF16 fused flash attention engine: The supported layout of Q, K, V and O tensors and their gradients have been generalized. Now, the only r…
- The supported layout of Q, K, V and O tensors and their gradients have been generalized. Now, the only requirement is that the d dimension must have stride 1. All other d…
- The engine now supports both self attention and cross attention.
- The engine now allows online generation of padding mask and causal mask; each one can be turned on/off independently.
- The engine now supports an extra additive bias passed in as a tensor after the first batch MatMul and before the Softmax, which can be used to pass in customized masks (f…
- The engine now supports multi-query attention where the headcount dimension of K and V tensors are 1
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- Use of CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 17 for fused convolutions with bias and ReLU could generate incorrect results on the Maxwell GPU architectures. This issue is now…
- Running Scale-Bias-Add-Relu-Conv-GenStats (refer to ConvBNfprop) with CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 0 could generate incorrect results on NVIDIA Ampere GPUs. This appl…
- A bug in FP16/BF16 fused flash attention for large problem sizes, that is, when b * h * s * d > 512 * 64 * number of SMs, which was resulting in incorrect values being co…

### Known Issues

- A race condition in memory write accesses was flagged by the "compute-sanitizer" tool in some cuBLAS kernels invoked by the cuDNN multihead attention API cudnnMultiHeadAt…
- The FP8 fused flash attention is known to be slower than FP16 fused flash attention for small batch sizes.
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.6. cuDNN Release 8.9.2

These are the NVIDIA cuDNN 8.9.2 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Improvements in the fused flash attention runtime fusion engine: Added new performance knobs for the engine. Updated heuristics for the engine for both fprop and bprop.
- Added new performance knobs for the engine.
- Updated heuristics for the engine for both fprop and bprop.
- Extended fused (non-flash) attention engine to accept dropout mask as an input rather than being generated inside the kernel.
- Improved the performance of the runtime fusion engine for the NVIDIA Hopper architecture and improved the compilation time.
- Updated runtime fusion engine heuristics for FP16 and FP8 convolution fprop, dgrad, and Matmul operations to support new kernels on the NVIDIA Hopper architecture.
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- Use of CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 15 for fused convolutions with bias and ReLU could generate incorrect results on the Pascal GPU architectures for cuDNN 8.9 releas…
- Additional fixes were implemented in cudnnRNNBackwardWeights_v8() to harden the process of transferring the variable sequence length array from the RNN data descriptor to…

### Known Issues

- The FP8 fused flash attention is known to be slower than FP16 fused flash attention for small batch sizes.
- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.7. cuDNN Release 8.9.1

These are the NVIDIA cuDNN 8.9.1 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Improved library-wide error reporting coverage by providing the triggered error condition for CUDNN_STATUS_BAD_PARAM and CUDNN_STATUS_NOT_SUPPORTED in the error and warni…
- Expanded support of fused flash attention inference and training to sequence lengths of multiples of 64 and hidden dimension of 64 and 128.
- Expanded support of fused attention to accept a general mask as an input for training, added backward pass for relative positional encoding, and added support for sequenc…
- Fine-tuned runtime fusion heuristics for NVIDIA Ada architecture for FP16 and INT8 convolution forward propagation.
- HEUR_MODE_A supports BnAddRelu and DReluForkDBn patterns. The support is currently limited to operation graphs with single node multi-GPU batch norms without any pointwis…

### Fixed Issues

- Corrected the engine config returned by heuristics for FP8 convolution.
- cudnnGetConvolutionForwardAlgorithm_v7(), cudnnGetConvolutionBackwardDataAlgorithm_v7(), and cudnnGetConvolutionBackwardFilterAlgorithm_v7() would exhibit a memory leak o…
- For packed NCHW tensors using the FP16 datatype, cuDNN attempted to run an optimized kernel if the values of N, C, H, and W were even. In cuDNN versions before 8.4, it wa…
- cuDNN 8.9.1 added tensor alignment checks to instance norm and layer norm engines to prevent IMA issues.
- Starting in cuDNN 8.9.1, the const int32_t devSeqLengths[] argument in cudnnRNNForward(), cudnnRNNBackwardData_v8(), and cudnnRNNBackwardWeights_v8() APIs will be ignored…
- Compared to cuDNN 7.6, there were known performance regressions up to 2x on select configurations for AlexNet-like models on NVIDIA Turing GPUs. This issue has been fixed…

### Known Issues

- cuDNN's usage of cuBLAS from CUDA Toolkit 12.1 may result in race-check failures when the library is tested under compute sanitizer. These failures are believed to be a c…
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 0 for DgradDreluBnBwdWeights may see a performance regression when moving from cuDNN 8.8 to cuDNN 8.9.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.8. cuDNN Release 8.9.0

These are the NVIDIA cuDNN 8.9.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Added support for transformer models training and inference using Flash Attention in cuDNN runtime fusion engine. For more information, refer to the flash fused multi-hea…
- Added support for FP8 fused-multi-head attention training and inference support targeting BERT on NVIDIA Hopper GPUs.
- The runtime fusion engine has been split into four engines (with engine id 0, 1, 2, and 3) according to functional coverage and device architecture. Engine id 0 targets g…
- Engine id 0 targets general runtime fusion for the NVIDIA Volta and NVIDIA Turing architectures.
- Engine id 1 targets general runtime fusion for the NVIDIA Ampere architecture.
- Engine id 2 targets general runtime fusion for the NVIDIA Hopper architecture.
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- When cuDNN executed FP8 matrix multiplication and convolution kernels with compute type CUDNN_DATA_FLOAT, the numerical precision was lower than expected. This issue has…
- Some engines incorrectly returned a success status when calling cudnnBackendFinalize() with a backend engine descriptor for a bfloat16 problem on hardware that did not su…

### Known Issues

- cudnnGetConvolutionForwardAlgorithm_v7(), cudnnGetConvolutionBackwardDataAlgorithm_v7(), and cudnnGetConvolutionBackwardFilterAlgorithm_v7() exhibit a memory leak on NVID…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 57 for convolution forward and CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 62 for convolution backward data may have performance regressions for non…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 0 for DgradDreluBnBwdWeights may see a performance regression when moving from cuDNN 8.8 to cuDNN 8.9.
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Disabling CUDA context preemption on Windows can sometimes lead to CUDNN_INTERNAL_ERRORS being returned from convolution runs. When using cuDNN, do not disable CUDA conte…
- When using the cuDNN static library, you will need to use the same major.minor version of the CUDA Toolkit by which cuDNN was built to build your application. Refer to th…
- In cuDNN 8.9.0, runtime fusion engines (with CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION) will only work with NVRTC from CUDA Toolkit 11.8, 12.0 and 12.1. They are not guaran…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- …（其餘項目請見官方文件／PDF）

## 1.9. cuDNN Release 8.8.1

These are the NVIDIA cuDNN 8.8.1 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Fixed Issues

- In cuDNN 8.8.0, the runtime fusion engine failed with NVRTC from CUDA 12.1. This bug is fixed in cuDNN 8.8.1, but the limitation still remains that the runtime fusion eng…

### Known Issues

- Some engines will incorrectly return a success status when calling cudnnBackendFinalize() with a backend engine descriptor for a bfloat16 problem on hardware that does no…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- The cuDNN 8.7.0 library may exhibit some slowdowns in wgrad calculation for EfficientDet, EfficientNet, Mask R-CNN, ResNet, ResNeXt, and SSD layers when it was built with…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- If cuDNN 8.4.1 or earlier statically links with libcudart.so from the CUDA Toolkit 11.7 or later, when the LFL feature is activated, the results from cudnnFind*Algo will…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- In cuDNN 8.8.1 for CUDA 12.x, runtime fusion engines will only work with NVRTC from CUDA Toolkit 12.0 and 12.1. It is not forward compatible with future CUDA 12.x Toolkit…
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- When performing batch normalization in cuDNN, the operation is allowed to proceed if the output tensor strides are overlapping, however, there is no guarantee of determin…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 25 for convolution backwards data (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the produ…
- …（其餘項目請見官方文件／PDF）

## 1.10. cuDNN Release 8.8.0

These are the NVIDIA cuDNN 8.8.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Announcements

- cuDNN 8.7.0 was the last release supporting NVIDIA Kepler (SM 3.x) devices. It has been removed in cuDNN 8.8.0.
- cuDNN 8.8.0 changed the linking procedure of NVRTC in the static build. cuDNN 8.8.0 requires NVRTC to be statically linked in the static build rather than the previous dy…

### Key Features and Enhancements

- This release adds CUDA 12 support.
- Added three precompiled engines for instance normalization: instance normalization forward training engine, instance normalization forward inference engine, and instance…
- Added three precompiled engines for layer normalization: layer normalization forward training engine, layer normalization forward inference engine, and layer normalizatio…
- Added further fusion patterns possible in Mha-Fprop fusions, which target causal masking, relative positional embedding bias, and cross attention giving cuDNN full suppor…
- Added support for Mha-Bprop fusions using the runtime fusion engine, targeting MHA training. For more information, refer to the Mha-Bprop fusion pattern in the NVIDIA cuD…
- Double precision is supported for the CTC loss in the cuDNN 8.x API by cudnnCTCLoss_v8(), cudnnSetCTCLossDescriptor_v8() and cudnnGetCTCLossWorkspaceSize_v8(), and in all…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- Use of CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 0 for convolution, backward data, and backward filter batch normalization fusions resulted in a performance regression in cuDNN v8…
- For NCHW spatially packed input tensors, cudnnBatchNormalizationForwardInference() with mode CUDNN_BATCHNORM_SPATIAL or CUDNN_BATCHNORM_SPATIAL_PERSISTENT can now support…
- Use of CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 0 for batch normalization forwards training and batch normalization backwards could generate illegal memory access errors for larg…
- Documentation was updated for the API function cudnnReorderFilterAndBias() to list other possible return statuses and what would cause them to be returned.
- The cuDNN static builds no longer dynamically load NVRTC, and therefore requires static linking of NVRTC instead.
- Fixed incorrect RNN results on Pascal family GPUs with 6.0 or 6.1 compute capability, also in the CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H algorithm, in the RNN forward and…

### Known Issues

- Some engines will incorrectly return a success status when calling cudnnBackendFinalize() with a backend engine descriptor for a bfloat16 problem on hardware that does no…
- Use of cudnnFusedOpsExecute() on NVIDIA Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDN…
- The cuDNN 8.7.0 library may exhibit some slowdowns in wgrad calculation for EfficientDet, EfficientNet, Mask R-CNN, ResNet, ResNeXt, and SSD layers when it was built with…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- If cuDNN 8.4.1 or earlier statically links with libcudart.so from the CUDA Toolkit 11.7 or later, when the LFL feature is activated, the results from cudnnFind*Algo will…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- cuDNN 8.8.0 runtime fusion will only work with NVRTC from CUDA ToolKit 12.0. It is not forward compatible with CUDA Toolkit 12.1 and later.
- Within the cuDNN version 8 backend API, the following engines are known not to be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- When performing batch normalization in cuDNN, the operation is allowed to proceed if the output tensor strides are overlapping, however, there is no guarantee of determin…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 25 for convolution backwards data (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the produ…
- …（其餘項目請見官方文件／PDF）

### Deprecated and Removed Features

- cuDNN 8.7.0 was the last release supporting NVIDIA Kepler (SM 3.x) devices. It has been removed in cuDNN 8.8.0.

## 1.11. cuDNN Release 8.7.0

These are the NVIDIA cuDNN 8.7.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Added the cudnnRngDistribution_t, CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR and CUDNN_BACKEND_RNG_DESCRIPTOR functions to the Backend API. This new operation helps a cuDNN g…
- Added support for MatMul-MatMul fusions via the runtime fusion engine, targeting MHA inference. For more information, refer to the MatMul-MatMul fusion pattern in the NVI…
- Added native NVIDIA Hopper support for matrix multiplication and its fusions in FP16 mixed precision (FP16 I/O with FP32 compute), which improves performance of matmul op…
- Added FP8 input support for convolution backward data and backward weights operations, with two possible compute precision types CUDNN_DATA_FLOAT and CUDNN_DATA_FAST_FLOA…
- cudnnPoolingBackward() enables both x and y data pointers (together with the related tensor descriptor handles) to be NULL for avg-pooling. This could save memory footpri…
- Added support for ConvBNfprop and ConvBNwgrad fusion patterns on NVIDIA Hopper GPU’s. For more information, refer to the ConvBNfprop and ConvBNwgrad patterns listed in th…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- The backend engine 6000 was not respecting the CUDNN_KNOB_TYPE_TILE_SIZE knob that was passed by the user and it had runtime failures on Windows. Both of these issues hav…
- In CUDA graph capture mode, CUDA streams internal to cuDNN were not guaranteed to have the same priority as the user stream that is set by cudnnSetStream(). This issue is…
- On Turing, Volta, Kepler, and Maxwell GPUs, 3D convolutions used to exhibit some slowdowns when the padding size was larger than the filter size. 2D convolutions used to…
- The performance of the runtime fusion engine was suboptimal on Windows. This has been fixed in this release.
- Users of cuDNN's CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING could see CUDNN_STATUS_BAD_PARAM returned for a problem that should otherwise be supported by that choice of a…
- cudnnDropoutForward() and cudnnDropoutBackward() would return incorrect results when input and/or output tensors have overlapping strides. This issue has been fixed in th…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Use of cudnnFusedOpsExecute() on Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDNN_FUSED…
- The cuDNN 8.7.0 library may exhibit some slowdowns in wgrad calculation for EfficientDet, EfficientNet, Mask R-CNN, ResNet, ResNeXt, and SSD layers when it was built with…
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in CUDA Toolkit 11.8 or later.
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- If cuDNN 8.4.1 or earlier statically links with libcudart.so from the CUDA Toolkit 11.7 or later, when the LFL feature is activated, the results from cudnnFind*Algo will…
- For packed NCHW tensors using the FP16 datatype, cuDNN attempts to run an optimized kernel if the values of N, C, H, and W are even. In cuDNN versions before 8.4, it is p…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Within the cuDNN version 8 backend API, the following engines are known to not be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | convolution forward | convolution backward data | convolution backward filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 | 4024 4026 4032 4033 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 | 4002 4015 4008 4018 4019 4020 4030 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 | 4015 4003 4004 4009 4018 4019 4020 4031 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The cuDNN static builds load NVRTC dynamically when using the runtime fusion engine.
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- When performing batch normalization in cuDNN, the operation is allowed to proceed if the output tensor strides are overlapping, however, there is no guarantee of determin…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 25 for convolution backwards data (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the produ…
- …（其餘項目請見官方文件／PDF）

## 1.12. cuDNN Release 8.6.0

These are the NVIDIA cuDNN 8.6.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Added support for the NVIDIA Hopper™ (H100) architecture.
- Added support for FP8 on H100 using the runtime fusion engine. Support is currently limited to convolution forward. We will release code examples in the cuDNN frontend Gi…
- Added support for the NVIDIA Ada Lovelace architecture.
- Added support for the following new resampling modes: Resampling forward: CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING Resampling backward: CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDI…
- Resampling forward: CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING
- Resampling backward: CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING, CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING, and CUDNN_RESAMPLE_MAXPOOL

### Fixed Issues

- CUDNN_ATTR_ENGINE_GLOBAL_INDEX 58 for forward convolution, 63 for backwards data, and 62 for backwards filter used to falsely advertise the Tensor Core numerical note on…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX 58 for forward convolution, 63 for backwards data, and 62 for backwards filter used to allow tensor alignments of less than 16 bytes. To ex…
- With the cuDNN version 8 backend API, CUDNN_ATTR_ENGINE_GLOBAL_INDEX=1 for forward convolution is not thread-safe when being executed simultaneously with multi-threads th…
- cudNN 8.5.0 introduced the approximated version of GELU for both forward and backward paths as new pointwise modes. While CUDNN_POINTWISE_GELU_APPROX_TANH_FWD introduced…

### Known Issues

- On Turing, Volta, Kepler, and Maxwell GPUs, 3D convolutions may exhibit some slowdowns when the padding size is larger than the filter size. 2D convolutions may encounter…
- The performance of the runtime fusion engine is suboptimal on Windows.
- Use of cudnnFusedOpsExecute() on Volta compatible architectures hosted on AArch64 systems may generate incorrect results when used with cudnnFusedOps_t set to CUDNN_FUSED…
- The cuDNN 8.6.0 library may exhibit some slowdowns in wgrad calculation for EfficientDet, EfficientNet, Mask R-CNN, ResNet, ResNeXt, and SSD layers when it was built with…
- cudnnNormalizationForwardTraining() does not currently support BFLOAT16. If an input tensor uses BFLOAT16, the API will return BAD_PARAM.
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in the next CUDA Toolkit update.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Within the cuDNN version 8 backend API, the following engines are known to not be thread-safe when executed simultaneously with multiple threads sharing the same executio…
| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | Fprop | Dgrad | Wgrad |
|---|---|---|---|
| A100 | 36 38 45 46 47 48 | 1 2 3 19 22 25 26 28 40 46 51 56 57 58 59 60 65 | 9 10 21 23 33 37 47 48 49 50 |
| V100 | 8 9 10 12 16 26 30 31 34 42 49 | 1 2 3 8 12 13 19 21 25 26 29 37 38 44 | 6 7 21 35 36 43 44 51 52 |
| T4 | 9 12 13 14 16 18 26 30 31 34 42 50 | 1 2 3 8 9 12 13 15 18 19 21 25 26 29 30 37 39 44 45 | 12 21 27 28 43 44 51 53 |

- The status returned by cudnnBackendFinalize() or cudnnBackendExecute() on a CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR may change depending on the version of the dynamic dep…
- The cuDNN static builds load NVRTC dynamically when using the runtime fusion engine.
- The functional support criteria of cuDNN's convolution kernels is not required to consider padding. Users of cuDNN can witness an unexpected lack of problem support when…
- When performing batch normalization in cuDNN, the operation is allowed to proceed if the output tensor strides are overlapping, however, there is no guarantee of determin…
- It is possible, starting in cuDNN 7.6 and up to but not including 8.1.1, to leak memory when computing common convolution operations in rare cases.
- …（其餘項目請見官方文件／PDF）

## 1.13. cuDNN Release 8.5.0

These are the NVIDIA cuDNN 8.5.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Achieved 30% reduction in library size by removing unused kernels. The current cuDNN 8.5.0 library size is 850 MB down from 1.2 GB compared to the 8.4.x releases.
- Four new pointwise modes were added: CUDNN_POINTWISE_GELU_APPROX_TANH_FWD and CUDNN_POINTWISE_GELU_APPROX_TANH_BWD, which are used for approximating GELU in the forward a…
- CUDNN_POINTWISE_GELU_APPROX_TANH_FWD and CUDNN_POINTWISE_GELU_APPROX_TANH_BWD, which are used for approximating GELU in the forward and backward pass, respectively.
- CUDNN_POINTWISE_ERF, which can be used to piecewise create the GELU operator.
- CUDNN_POINTWISE_IDENTITY, which can be used for explicitly converting between formats.
- Improved graph API runtime compilation support: Added support for performant adaptive pooling for NHWC layout supporting flexible I/O datatypes. It also supports large te…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- For packed NCHW tensors using the FP16 data-type, cuDNN attempted to run an optimized kernel if the values of N, C, H, and W were even. In cuDNN versions prior to 8.5, it…
- cuDNN was not enforcing the CUDNN_ATTR_EXECUTION_PLAN_HANDLE attribute for the CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR. It is now enforced in cuDNN 8.5.0. cudnnBackendFin…
- Running depthwise convolutions in NHWC layout with CUDNN_CONVOLUTION mode and batch size >= 8 could produce incorrect results with cuDNN 8.1 and later. This has been fixe…
- Cases of folding transform which were not supported were erroring out with BAD_PARAM, this has been fixed to return the correct error code of NOT_SUPPORTED.
- Improved runtime fusion heuristics for INT8 convolution, correcting small problem sizes.
- Fixed an issue to ensure CUDNN_HEUR_MODE_B redirects to CUDNN_HEUR_MODE_A when unsupported. Frontend version 0.6.3 has been updated with a similar change to redirect CUDN…
- …（其餘項目請見官方文件／PDF）

### Performance Results

| Model | Batchsize | A100 8.5.0 vs V100 8.4.1 | V100 8.5.0 vs V100 8.4.1 |  |  |
|---|---|---|---|---|---|
| FP16 | FP32 | FP16 | FP32 |  |  |
| V-Net (3D-Image segmentation) | 2 | 1.1x | 2.9x | 1.0x | 1.0x |
| 8 | 1.4x | 3.4x | 1.0x | 1.0x |  |
| 16 | 1.6x | 3.8x | 1.0x | 1.1x |  |
| 32 | 1.8x | 3.7x | 1.0x | 1.0x |  |
| 3D-UNet (3D-Image Segmentation) | 2 | 2.1x | 6.0x | 1.0x | 1.2x |
| 4 | 2.1x | 5.7x | 1.0x | 1.4x |  |

### Known Issues

- cudnnNormalizationForwardTraining() does not currently support BFLOAT16. If an input tensor uses BFLOAT16, the API will return BAD_PARAM.
- With CUDA 11.7, the NVRTC library may cause a small memory leak when using the runtime fusion engine. The issue has been addressed in the next CUDA Toolkit update.
- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- If cuDNN 8.4.1 or earlier statically links with libcudart.so from the CUDA Toolkit 11.7 or later, when the LFL feature is activated, the results from cudnnFind*Algo will…
- For packed NCHW tensors using the FP16 datatype, cuDNN attempts to run an optimized kernel if the values of N, C, H, and W are even. In cuDNN versions before 8.4, it is p…
- Users of cuDNN's CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING may see CUDNN_STATUS_BAD_PARAM returned for a problem that should otherwise be supported by that choice of alg…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- When performing batch normalization in cuDNN, the operation is allowed to proceed if the output tensor strides are overlapping, however, there is no guarantee of determin…
- It is possible, starting in cuDNN 7.6 and up to but not including 8.1.1, to leak memory when computing common convolution operations in rare cases.
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1025 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the product N*C*H*W of the output grad…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX =1001 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_1) does not support tensors in which the product N*H*W of the output gradien…
- Versions of cuDNN before the 8.0 release series do not support the NVIDIA Ampere Architecture and will generate incorrect results if used on that architecture. Furthermor…
- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later. It also requires the NVRTC from CUDA 11.2 update 1 or later.…
- …（其餘項目請見官方文件／PDF）

## 1.14. cuDNN Release 8.4.1

These are the NVIDIA cuDNN 8.4.1 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Improved runtime subgraph compilation support Added support for CUDNN_BACKEND_OPERATION_RESAMPLE_FWD for the CUDNN_ATTR_RESAMPLE_MODE set to CUDNN_RESAMPLE_AVGPOOL and CU…
- Added support for CUDNN_BACKEND_OPERATION_RESAMPLE_FWD for the CUDNN_ATTR_RESAMPLE_MODE set to CUDNN_RESAMPLE_AVGPOOL and CUDNN_RESAMPLE_MAXPOOL through the runtime fusio…
- Newly added micro tile sizes for pointwise fusions that provide significantly improved performance on smaller problem sizes.
- The NVIDIA cuDNN Developer Guide now includes an expanded section on supported patterns of the Graph API. It takes a systematic approach to explain which graph patterns a…

### Fixed Issues

- A buffer was shared between threads and caused segmentation faults. There was previously no way to have a per-thread buffer to avoid these segmentation faults. The buffer…
- Fixed operation graph logging under cudnnBackendExecuteGraphVisualize() section upon calling cudnnBackendExecute() on generic fusion patterns. Added logging for CUDNN_BAC…
- Users specifying backend engines 58, 1063, 2062, and 4039 using CUDNN_ATTR_ENGINE_GLOBAL_INDEX with 1x1 convolutions and tensors with more than two GB elements (2G) would…
- cuDNN returned CUDNN_STATUS_EXECUTION_FAILED from cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), or cudnnConvolutionBackwardData() when computing con…

### Known Issues

- A compiler bug in NVRTC in CUDA version 11.7 and earlier, was causing incorrect outputs when computing logical operations on boolean input tensors in the runtime fusion e…
- cuDNN is not enforcing the CUDNN_ATTR_EXECUTION_PLAN_HANDLE attribute for the CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR. This issue will be fixed in a future release.
- If cuDNN 8.4.1 or earlier statically links with libcudart.so from the CUDA Toolkit 11.7 or later, when the LFL feature is activated, the results from cudnnFind*Algo will…
- For packed NCHW tensors using the FP16 datatype, cuDNN attempts to run an optimized kernel if the values of N, C, H, and W are even. In cuDNN versions before 8.4, it is p…
- Users of cuDNN's CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING may see CUDNN_STATUS_BAD_PARAM returned for a problem that should otherwise be supported by that choice of alg…
- cudnnDropoutForward() and cudnnDropoutBackward() will return incorrect results when input or output tensors have overlapping strides.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- It is possible, starting in cuDNN 7.6 and up to but not including 8.1.1, to leak memory when computing common convolution operations in rare cases.
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1025 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the product N*C*H*W of the output grad…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1001 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_1) does not support tensors in which the product N*H*W of the output gradie…
- Versions of cuDNN before the 8.0 release series do not support the NVIDIA Ampere Architecture and will generate incorrect results if used on that architecture. Furthermor…
- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later. It also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples must be installed in a writable location. If not installed in a writable location, the samples can crash.
- …（其餘項目請見官方文件／PDF）

## 1.15. cuDNN Release 8.4.0

These are the NVIDIA cuDNN 8.4.0 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- API additions Added API and support for the GEN_INDEX capability. CUDNN_POINTWISE_GEN_INDEX returns the position of an element in an input tensor along a given axis. This…
- Added API and support for the GEN_INDEX capability. CUDNN_POINTWISE_GEN_INDEX returns the position of an element in an input tensor along a given axis. This operation is…
- Added API and support for the BINARY_SELECT capability. CUDNN_POINTWISE_BINARY_SELECT is similar to the ternary operation and selects between two input elements based on…
- Experimentally supports serialization of execution plans to or from a string representation to enable the user to avoid recompilation of the fusion kernels. This feature…
- Runtime fusion engine improvements Previous versions of the runtime fusion engine only supported a minimum 128-bit alignment for tensors in all the operations. From this…
- Previous versions of the runtime fusion engine only supported a minimum 128-bit alignment for tensors in all the operations. From this release onwards, the minimum alignm…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- Users of cuDNN’s CUDNN_ATTR_ENGINE_GLOBAL_INDEX when set to 3000 previously could experience a floating point exception when the filter size (filter width * filter height…
- Users of cuDNN's CUDNN_ATTR_ENGINE_GLOBAL_INDEX when set to 58, 1063, or 2062 may now use the knob count CUDNN_KNOB_TYPE_WORKSPACE to set the allowable workspace of these…
- The documentation of cudnnNormalizationForwardInference() and cudnnBatchNormalizationForwardInference() has been improved for clarity.
- Previous versions of cuDNN may produce wrong results when used to compute a matrix multiplication or fusions containing a matrix multiplication on NVIDIA Ampere Architect…

### Known Issues

- Users of cuDNN's CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING may see CUDNN_STATUS_BAD_PARAM returned for a problem that should otherwise be supported by that choice of alg…
- cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), and cudnnConvolutionBackwardData() may generate illegal memory address errors on the NVIDIA Volta and…
- cudnnDropoutForward() and cudnnDropoutBackward() will return incorrect results when input or output tensors have overlapping strides.
- Users specifying backend engines 58, 1063, 2062, and 4039 using CUDNN_ATTR_ENGINE_GLOBAL_INDEX with 1x1 convolutions and tensors with more than two GB elements (2G) will…
- cuDNN may return CUDNN_STATUS_EXECUTION_FAILED from cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), or cudnnConvolutionBackwardData() when computing c…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1025 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the product N*C*H*W of the output grad…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1001 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_1) does not support tensors in which the product N*H*W of the output gradie…
- Versions of cuDNN before the 8.0 release series do not support the NVIDIA Ampere Architecture and will generate incorrect results if used on that architecture. Furthermor…
- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later. It also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples must be installed in a writable location. If not installed in a writable location, the samples can crash.
- RNN and multihead attention API calls may exhibit nondeterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- …（其餘項目請見官方文件／PDF）

## 1.16. cuDNN Release 8.3.3

These are the NVIDIA cuDNN 8.3.3 Release Notes. These Release Notes include fixes from the previous cuDNN releases as well as the following additional changes.

These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Various improvements were made in the runtime fusion engine: Added heuristics for convolution + x fusion and matmul + x fusion for NVIDIA Volta and NVIDIA Turing architec…
- Added heuristics for convolution + x fusion and matmul + x fusion for NVIDIA Volta and NVIDIA Turing architectures.
- Updated the heuristics for matmul + x fusion for NVIDIA Ampere Architecture.
- Small performance improvement for the matmul + x fusion.
- Compilation time reduction.
- Improved the performance for NHWC INT8 max pooling.
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- Fixed an issue when fusing pointwise operation with a scalar (that is a [1, 1, 1, 1] shaped tensor) at the output of a matmul or a convolution. When the output is of inte…
- Fixed an issue inside the batch norm finalize descriptor where an implementation detail was erroneously logged. Such unexpected access could intermittently cause a segmen…
- Convolution batch norm fusion engines invoked through the graph API only worked with cudnnBackendTensor descriptors with dimensions specified in “n,c,g,h,w” format. This…
- Fixed a numerical overflow issue in the computation of softplus activation function in the runtime fusion engine that was resulting in log(exp(x)) being computed as infin…
- In previous releases, cudnnTransformFilter() andcudnnTransformTensorEx() could produce wrong values at some pixels when doing a folding transform. This has been fixed in…
- Documentation has been updated for pooling forward and backward API functions. The documentation now discusses which data types and vectorizations are supported for the t…

### Known Issues

- cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), and cudnnConvolutionBackwardData() may generate illegal memory address errors on the NVIDIA Volta and…
- cudnnDropoutForward() and cudnnDropoutBackward() will return incorrect results when input or output tensors have overlapping strides.
- Users specifying backend engines 58, 1063, 2062, and 4039 using CUDNN_ATTR_ENGINE_GLOBAL_INDEX with 1x1 convolutions and tensors with more than two GB elements (2G) will…
- cuDNN may return CUDNN_STATUS_EXECUTION_FAILED from cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), or cudnnConvolutionBackwardData() when computing c…
- CUDNN_ATTR_ENGINE_GLOBAL_INDEX = 1025 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the product N*C*H*W of the output grad…
- The documentation for cudnnReorderFilterAndBias() requires corrections for clarity.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- CUDNN_ATTR_ENGINE_GLOBAL_INDEX =1001 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_1) does not support tensors in which the product N*H*W of the output gradien…
- Versions of cuDNN before the 8.0 release series do not support the NVIDIA Ampere Architecture and will generate incorrect results if used on that architecture.
- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later. It also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples must be installed in a writable location. If not installed in a writable location, the samples can crash.
- RNN and multihead attention API calls may exhibit nondeterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- …（其餘項目請見官方文件／PDF）

### Deprecated Features

- We are deprecating the reporting of performance results in the Best Practices For Using cuDNN 3D Convolutions and will instead update these Release Notes if there is anyt…
- Updated and migrated the content from the Best Practices For Using cuDNN 3D Convolutions to the NVIDIA cuDNN Developer Guide. The Best Practices document has been depreca…

## 1.17. cuDNN Release 8.3.2

This is the NVIDIA cuDNN 8.3.2 Release Notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jet…

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- In the runtime fusion engine, pointwise fusion for batched matmul was extended to support operations with full tensor in the epilog.

### Announcements

- Debian and RPM local installers are now provided on the cuDNN download page. For more information, refer to the NVIDIA cuDNN Installation Guide.
- Individual cuDNN packages can be found in the CUDA repository:https://developer.download.nvidia.com/compute/cuda/repos/
- As part of a renewed effort to provide tarball and zip archive deliverables for NVIDIA products, the format has changed from existing .txz archives. For more information…

### Fixed Issues

- cuDNN multihead attention produces incorrect results in case the postDropout feature is enabled. The issue has been fixed in this release.
- Running convBiasAct in CUDNN_CROSS_CORRELATION mode could result in incorrect results if the GroupedDirect engine is selected.
- Documentation has been updated for pooling forward and backward API functions, to update which data types and vectorizations are supported for the tensor descriptor argum…
- The documentation in the Reproducibility section in the NVIDIA cuDNN Developer Guide has been improved upon for clarity.
- The documentation for the CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR, CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR, and CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR…
- Use of CUDNN_TENSOR_NCHW_VECT_C with cudnnReorderFilterAndBias() could generate incorrect results when the reordered filter data was used incorrectly within cuDNN. Direct…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- cuDNN may return CUDNN_STATUS_EXECUTION_FAILED from cudnnConvolutionForward(), cudnnConvolutionBiasActivationForward(), or cudnnConvolutionBackwardData() when computing c…
- Versions of cuDNN before the 8.0 release series do not support the NVIDIA Ampere Architecture and will generate incorrect results if used on that architecture.
- Data gradient backendEngine 25 (which is part of legacy CUDNN_CONVOLUTION_BWD_DATA_ALGO_0) does not support tensors in which the product N*C*H*W of the output gradient te…
- The documentation for cudnnReorderFilterAndBias() needs some corrections for clarity.
- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

### Deprecated Features

- We are deprecating the reporting of performance results in the Best Practices For Using cuDNN 3D Convolutions and will instead update these Release Notes if there is anyt…

## 1.18. cuDNN Release 8.3.1

This is the NVIDIA cuDNN 8.3.1 Release Notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These Release Notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jet…

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Announcements

- Debian and RPM local installers are now provided on the cuDNN download page. For more information, refer to the NVIDIA cuDNN Installation Guide.
- Individual cuDNN packages can be found in the CUDA repository:https://developer.download.nvidia.com/compute/cuda/repos/
- As part of a renewed effort to provide tarball and zip archive deliverables for NVIDIA products, the format has changed from existing .txz archives. For more information…

### Key Features and Enhancements

- In the runtime fusion engine: Pointwise logical and comparison operators are now supported, including CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, CUDNN_POINT…
- Pointwise logical and comparison operators are now supported, including CUDNN_POINTWISE_LOGICAL_AND, CUDNN_POINTWISE_LOGICAL_OR, CUDNN_POINTWISE_LOGICAL_NOT, CUDNN_POINTW…
- Batch support was added for matmul operation. Also, it is allowed to have batch broadcasting. The same matrix A or B can be broadcasted across the batch for matmul operat…
- The leading dimension support (reflected in the strides of the tensors) was added for matmul operation. It is allowed to compute matmul operation with unpacked tensors.

### Fixed Issues

- cudnnConvolutionBiasActivationForward() could in some cases silently apply a ReLU operation when Identity was requested. This issue has been fixed in this release.
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING, and CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING could exhibit illegal memory access in…
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 was wrongly marked with numerical note CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION when output data type is float or double. This…
- There was an error in the documentation for determinism of cudnnConvolutionBackwardFilter() by algo. This issue has been corrected in this release.
- When the user selected algo0 (CUDNN_RNN_ALGO_STANDARD) in cudnnRNNBackwardData_v8() or invoked the legacy functions, such as cudnnRNNBackwardDataEx(), cudnnRNNBackwardDat…
- Calling cudnnSoftmaxForward() with CUDNN_SOFTMAX_MODE_CHANNEL mode and N==1 in NCHW layout would result in incorrect results in cuDNN 8.3.0. This has been fixed in this r…

### Known Issues

- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Convolutions (ConvolutionForward, ConvolutionBackwardData, and ConvolutionBackwardFilter) may experience performance regressions when run with math type CUDNN_TENSOR_OP_M…
- Compared to cuDNN 7.6, there are known performance regressions up to 2x on select configurations for AlexNet-like models on NVIDIA Turing GPUs.
- Compared to cuDNN 8.1.0, there are known performance regressions on certain dgrad NHWC configurations from FastPitch and WaveGlow models on V100 and NVIDIA A100 GPUs.
- The numeric behavior of INT8 operations including saturation behavior, accumulator data types, and so on, have not been documented as of yet.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

## 1.19. cuDNN Release 8.3.0

This is the NVIDIA cuDNN 8.3.0 release notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack™ users of cuDNN unless appended specifically with (not applicable for Jet…

For previously released cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Announcements

- cuDNN version 8.3.0 depends on cuBLAS as a shared library dependency.
- The cuDNN version 8.3.0 libcudnn_static.a deliverable is replaced with the following: libcudnn_ops_infer_static.a libcudnn_ops_train_static.a libcudnn_cnn_infer_static.a…
- libcudnn_ops_infer_static.a
- libcudnn_ops_train_static.a
- libcudnn_cnn_infer_static.a
- libcudnn_cnn_train_static.a
- …（其餘項目請見官方文件／PDF）

### Key Features and Enhancements

- WSL 2 is released as a preview feature in this cuDNN 8.3.0.
- Various improvements were made in our multihead attention API: Added HSH support - FP16 data type with FP32 math precision. Allow to achieve FP16 mixed-precision Tensor C…
- Added HSH support - FP16 data type with FP32 math precision. Allow to achieve FP16 mixed-precision Tensor Core performance without sacrificing accuracy.
- Added support to bias gradient computation. Before cuDNN 8.3.0, bias was supported only for inference.
- Multihead attention has two dropout layers active in training mode. The first dropout operation is applied directly to the softmax output. The second dropout operation al…
- Significant performance improvement out of the box (no changes are required from users) for both multihead attention forward and backward paths.
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- cudnnAddTensor() did not support some tensor shapes that were previously specified as supported. This issue has been fixed in this release.
- When using the cuDNN CTC Loss API function, the computed gradients array was not zero initialized. This meant it was possible the gradients array returned a mix of valid…
- Compared to version 8.0.5, legacy convolution APIs increased CPU computational costs. On x86, this was measured to be as high as 10 microseconds. This issue has been fixe…
- cudnnSetStream() API was generating errors when graph capture was enabled. This issue is fixed in this release.
- There was a known 60% performance regression for ResNet-50 on the GTX 1080 when run using FP16 data with large batch sizes (over 128). This regression has been fixed in t…
- In some cases, cudnnConvolutionBackwardFilter() generates numerically imprecise results when used with algo set to CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1. This issue is most…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- When the user selects algo0 (CUDNN_RNN_ALGO_STANDARD) in cudnnRNNBackwardData_v8() or invokes the legacy functions, such as cudnnRNNBackwardDataEx(), cudnnRNNBackwardData…
- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Convolutions (ConvolutionForward, ConvolutionBackwardData, and ConvolutionBackwardFilter) may experience performance regressions when run with math type CUDNN_TENSOR_OP_M…
- Compared to cuDNN 7.6, there are known performance regressions up to 2x on select configurations for AlexNet-like models on NVIDIA Turing GPUs.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

## 1.20. cuDNN Release 8.2.4

This is the cuDNN 8.2.4 release notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all tensor shapes even though the cuDNN documentation says otherwise.
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Convolutions (ConvolutionForward, ConvolutionBackwardData, and ConvolutionBackwardFilter) may experience performance regressions when run with math type CUDNN_TENSOR_OP_M…
- …（其餘項目請見官方文件／PDF）

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

## 1.21. cuDNN Release 8.2.2

This is the cuDNN 8.2.2 release notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Experimental runtime fusion heuristics are now supported to facilitate an intelligent and efficient heuristic recommendation based on the predicted execution time for the…
- The cuDNN runtime fusion now supports pure pointwise fusion or pointwise plus reduction fusion. It supports FP16/FP32 as I/O type and FP32 as compute type.

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, see the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- For platforms that ship a compiler version older than GCC 6 by default, linking to static cuDNN using the default compiler is not supported.
- There was a 15% performance regression for inference on the PyTorch WaveGlow model on the NVIDIA Turing architecture. This regression has been fixed.
- The convolve_common_engine_int8_NHWC kernel had an undesired FP32 > INT32 truncation before outputting the FP32 result directly. This issue has been fixed in this release…
- In previous cuDNN versions, cudnnRNNBackwardData(), cudnnRNNBackwardDataEx(), or cudnnRNNBackwardData_v8() could return CUDNN_STATUS_INTERNAL_ERROR when CUDNN_RNN_ALGO_PE…
- NVIDIA Turing GTX 16xx users of cuDNN would observe invalid values in convolution output. This issue has been fixed in this release.
- Users would experience NCHW transformations causing a floating point exception and the CPU reference code producing incorrect results for tensor format CUDNN_TENSOR_NCHW_…

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all tensor shapes even though the cuDNN documentation says otherwise.
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Convolutions (ConvolutionForward, ConvolutionBackwardData, and ConvolutionBackwardFilter) may experience performance regressions when run with math type CUDNN_TENSOR_OP_M…
- …（其餘項目請見官方文件／PDF）

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

### Deprecated Features

- Support for Ubuntu 16.04 has been deprecated in cuDNN 8.2.2 for CUDA 11.4. For a list of supported OS, refer to the NVIDIA cuDNN Support Matrix.
- Support for RHEL7 for ppc64le has been deprecated in cuDNN 8.2.2 for CUDA 11.4. For a list of supported OS, refer to the NVIDIA cuDNN Support Matrix.

## 1.22. cuDNN Release 8.2.1

This is the cuDNN 8.2.1 release notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, see the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- The cuDNN runtime fusion engine now supports generating Tensor Core kernels with input tensors of: Bfloat16 type and compute precision of FP32 (requires compute capabilit…
- Bfloat16 type and compute precision of FP32 (requires compute capability 8.0 or later). For Bfloat16 support, convolution I/O channels are required to be a multiple of 8.
- INT8 and compute precision of INT32 (requires compute capability 7.5 or later) datatype and in NHWC layout. For INT8 support, the convolution I/O channels are required to…
- The cuDNN runtime fusion engine has added experimental Tensor Core kernel generation support for NVIDIA Volta (compute capability 7.0) and NVIDIA Xavier (compute capabili…
- Equations in the documentation are now supported in Chrome.
- The backend API now supports fused convolution-scale-bias-activation with per-channel-scaling by matching the operation graph.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- In some cases, NVIDIA Ampere Architecture users of cuDNN 8.1 cudnnGetConvolutionBackwardFilterAlgorithm_v7() could receive a workspace that was insufficient for computing…
- Many convolution models were experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This included ResNet-50 with up to 2x performance difference and ResNe…
- Compared to cuDNN version 8.0.5, there was a known 8% performance regression on the SSD ResNet-50 model on the NVIDIA Ampere Architecture. This issue has been fixed in th…
- L4T users of cuDNN could observe CUDNN_STATUS_EXECUTION_FAILED errors in some cases when performing convolutions using CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM. T…
- In cuDNN 8.2.0, if the user runs a Bi-directional RNN network with dropout enabled, the user may see non-deterministic outputs. This issue has been fixed in 8.2.1.
- There was a known 18% performance regression for inference on the PyTorch ResNet-50 v1.5 model on the NVIDIA Turing architecture. This issue has been fixed in this releas…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- Some convolution models are experiencing lower performance on NVIDIA RTX 3090 compared to 2080 Ti. This includes EfficientNet with up to 6x performance difference, UNet u…
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all tensor shapes even though the cuDNN documentation says otherwise.
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Convolutions (ConvolutionForward, ConvolutionBackwardData, and ConvolutionBackwardFilter) may experience performance regressions when run with math type CUDNN_TENSOR_OP_M…
- …（其餘項目請見官方文件／PDF）

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

### Deprecated Features

- Support for Ubuntu 16.04 will be deprecated in cuDNN 8.2.2 for CUDA 11.4. For a list of supported OS, refer to the NVIDIA cuDNN Support Matrix.
- Support for RHEL7 for ppc64le will be deprecated in cuDNN 8.2.2 for CUDA 11.4. For a list of supported OS, refer to the NVIDIA cuDNN Support Matrix.

## 1.23. cuDNN Release 8.2.0

This is the cuDNN 8.2.0 release notes. This release includes fixes from the previous cuDNN v8.1.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Convolution with the backend API now supports tensor with more than 2**31 elements. The size and stride of each tensor dimension are still limited to 32-bit values.
- Convolution Heuristics Generalization has been improved for several GPUs. These improvements can be observed in the legacy API and version 8 API. In the version 8 API, th…
- The cuDNN runtime fusion engine now supports generating Tensor Core based fusion kernels in the following scenarios: When there is a scale+bias+ReLU pattern in the graph…
- When there is a scale+bias+ReLU pattern in the graph fused to the x input of a convolution forward operation
- When the graph contains 3D convolution forward, backward data, or backward filter operation
- When the graph contains a convolution backward data operation with non-unit convolution strides
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- There was a performance regression in certain use cases comparing NVIDIA RTX 3090 using cuDNN version 8.x to NVIDIA RTX 2080 Ti using cuDNN version 7.x. This regression h…
- There was a performance regression in the runtime engine for convolution fused with ReLU in the epilog in cuDNN 8.1.1. This regression has been fixed in this release.
- Compared to cuDNN version 7.6.5, there was a performance regression in certain grouped ConvolutionBackwardFilter cases on the NVIDIA Volta GPU architecture. This regressi…
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT returned an internal error when the number of channels in the filter was greater than or equal to 65536. This issue has been fixed in…
- Compared to cuDNN version 8.0.2, there was a known 3x performance regression for a single cudnnConvolutionBackwardFilter() use case. This issue has been fixed in this rel…
- Although the overall cuDNN library size has improved in cuDNN 8.1.0 with CUDA Toolkit 11.2 and greater, as compared to cuDNN 8.0.x, the cuDNN library remains large. We ha…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all broadcast-able tensor shapes even though the cuDNN documentation says otherwise.
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Compared to cuDNN 8.0.0 Preview, there is a known ~12% performance regression on vgg16 when run on Jetson Nano and TX2.
- Compared to cuDNN 8.0.4, there is a known ~6% performance regression on ONNX-WaveGlow when run on NVIDIA TITAN RTX.
- …（其餘項目請見官方文件／PDF）

### Limitations

- The runtime fusion engine is only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1 or later; it also requires the NVRTC from CUDA 11.2 update 1 or later.…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

## 1.24. cuDNN Release 8.1.1

This is the cuDNN 8.1.1 release notes. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- The runtime fusion engine now supports the canonical NCHW/KCRS/NKPQ format for describing a tensor, in addition to the version 8 format that has the explicit group dimens…
- The runtime fusion engine now supports NVIDIA Ampere Architecture cards with compute capability 86 (that is, GA10x) in addition to compute capability 80 (GA100) and compu…
- The runtime fusion engine fully supports fusing configurable ReLU (a generalization of ReLU, clipped ReLU, and leaky ReLU), Tanh, Sigmoid, configurable EluGelu, configura…
- The runtime fusion engine now fully supports [N, H, W, C] to [1, 1, 1, C] reduction and [N, H, W, C] to [N, H, W, 1] reduction on the output of a convolution forward, a c…
- API logging in cudnnBackendExecute() has been greatly improved to print out the internal information in descriptors like operation graphs, engines, and execution plans.

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- In some cases, cudnnConvolutionBackwardData(), on the NVIDIA Turing and NVIDIA Volta architectures performs operations on the GPU resulting in illegal memory access. This…
- When running a convolution forward, convolution backward data/weights, or a matrix multiplication fusion with pointwise and reduction operations with engine index 0, the…
- The supported check in the runtime fusion engine has been improved to return proper error codes in currently unsupported operation graphs, such as: an operation graph tha…
- an operation graph that contains more than one convolution of matrix multiplication operations
- convolutions with compute type that is not FP32
- grouped convolutions
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- The ResNet-50 native FP32 inference issues have been fixed on NVIDIA Volta and NVIDIA Turing. Few performance regressions exist in the NVIDIA Ampere Architecture GPUs.
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all broadcast-able tensor shapes even though the cuDNN documentation says otherwise.
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Compared to cuDNN 8.0.0 Preview, there is a known ~12% performance regression on vgg16 when run on Jetson Nano and TX2.
- …（其餘項目請見官方文件／PDF）

### Limitations

- The runtime fusion engine was only supported in the cuDNN build based on CUDA Toolkit 11.2 update 1; it now requires the NVRTC from CUDA 11.2 update 1. If this condition…
- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

## 1.25. cuDNN Release 8.1.0

This is the cuDNN 8.1.0 release notes. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- A preview of the cuDNN runtime operation fusion capabilities is included in this release. This feature is exposed as a new backend engine in the version 8.0 graph API. Wi…
- We have released our C++ frontend via GitHub which implements a series of classes wrapping around the v8 backend C API. The user must include a few headers to enjoy the c…
- Heuristics have been improved for TF32 and PSEUDO_HALF (with Tensor Core enabled) convolutions. On one known model, performance was improved 1.3x (when not auto-tuning).…
- Added support for PSEUDO_BFLOAT16_CONFIG on NVIDIA Ampere Architecture GPU for CNNs. While most of the algos/engines that are available for PSEUDO_HALF_CONFIG are availab…
- EfficientNet performances have improved. Depthwise convolution is now optimized in NHWC layout in cuDNN 8.1.0. From EfficientNet, we see an average of 2.9x speed-up for 5…
- Added support for TF32 engines to compute operation graphs that match the fused conv-bias-activation pattern. TF32 kernels are also supported in cudnnConvolutionBiasActiv…
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- Kernel calc_bias_diff_nhwc_packedhas a known functional issue from 8.0.2. It happens when running cudnnConvolutionBackwardBias(bgrad) with NHWC/NDHWC packed tensors and e…
- Kernel convolve_common_engine_int8 may cause accuracy degradation when running cudnnConvolutionBiasActivationForward() with INT8 in cuDNN version 8.0.5 because there was…
- On some NVIDIA Turing GPUs, when users are running persistent RNN with hiddenSize greater than or equal to 768 but less than 1024, users may get incorrect results and ref…
- Calling cudnnConvolutionBiasActivationForward() or executing a cuDNN backend plan for fused convolution-bias-activation operation graphs, can lead to a memory leak. This…
- On Windows, calling API cudnnGetFoldedConvBackwardDataDescriptors() results in failure to find symbols. This issue has been present in all versions since cuDNN version 8.…
- The backend convolution operation had external dependencies on the user created backend tensor descriptors even after finalization. Deletion of the tensor descriptors mig…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Users of the static library requiring best possible convolution performance should use whole-archive linking. This will come at a cost to binary size that will require re…
- The ResNet-50 native FP32 inference issues have been fixed on NVIDIA Volta and NVIDIA Turing. Few performance regressions exist in the NVIDIA Ampere Architecture GPU.
- Compared to version 8.0.5, legacy convolution APIs have increased CPU computational costs. On x86, this has been measured to be as high as 10 microseconds.
- cudnnAddTensor() does not support all broadcast-able tensor shapes even though the cuDNN documentation says otherwise.
- Users have reported that in RNN training with non-zero dropout rate, and if the RNN network is unidirectional, the output of cudnnRNNBackwardWeights() may be non-determin…
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- …（其餘項目請見官方文件／PDF）

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- For the _ALGO_0 algorithm of convolution backward data and backward filter, grouped convolution with groups larger than 1 and with odd product of dimensions C, D (if 3D c…
- …（其餘項目請見官方文件／PDF）

## 1.26. cuDNN Release 8.0.5

This is the cuDNN 8.0.5 release notes. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- RNN now supports zero-length sequences within the batch when the RNN data layout is CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED or CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED…
- Users can now set the environment variable CUDNN_CONV_WSCAP_DBG to a value in MiB to limit the workspace size returned by cudnnConvolutionForwardGetWorkspaceSize(), cudnn…
- Significant performance improvements were made for NVIDIA RTX 3090 for many models on many configurations.
- Performance improvements were made: For EfficientNet, when run using NHWC FP16 Tenor Core configurations on V100 and A100 GPU architectures. For PilotNet, AH-Net, MobileN…
- For EfficientNet, when run using NHWC FP16 Tenor Core configurations on V100 and A100 GPU architectures.
- For PilotNet, AH-Net, MobileNet V3 on V100 and A100 GPU architectures.
- …（其餘項目請見官方文件／PDF）

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Fixed Issues

- cudnnBackendFinalize(descriptor), where descriptor is of type CUDNN_BACKEND_ENGINE_DESCRIPTOR() or CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR(), might result in a hang if th…
- Call to cudnnConvolutionBiasActivationForward() might result in a memory leak in release 8.0.1. This issue has been fixed.
- Performance regression on the U-Net Industrial network on NVIDIA Volta for certain batch sizes has been fixed.
- cudnnRNN*() with LSTM mode may produce incorrect results on the cy outputs when clipping is enabled on all GPUs. This issue also exists in previous cuDNN releases since v…
- cudnnRNNForward* with LSTM mode may produce incorrect results in case of clipping when CUDNN_RNN_ALGO_PERSIST_STATIC is used. This issue also exists in previous cuDNN rel…
- In previous cuDNN versions, cudnnRNNBackwardData() or cudnnRNNBackwardDataEx()may produce non-deterministic outputs when running configurations such as hiddenSize=128 or…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- When using cudnnRNN* APIs with the problem sizes (input size, hidden size) not being multiples of 16 for FP16 tensors or multiples of 8 for FP32 tensors, users encountere…
- The ResNet-50 native FP32 inference issues have been fixed on NVIDIA Volta and NVIDIA Turing. Few performance regressions exist in the NVIDIA Ampere Architecture GPU.
- cudnnAddTensor() does not support all broadcast-able tensor shapes even though the cuDNN documentation says otherwise.
- Users have reported that in RNN training with non-zero dropout rate, and if the RNN network is unidirectional, the output of cudnnRNNBackwardWeights() may be non-determin…
- cudnnPoolingForward() with pooling mode CUDNN_POOLING_AVG might output NaN for pixel in output tensor outside the value recommended by cudnnGetPoolingNdForwardOutputDim()…
- Compared to cuDNN 8.0.0 Preview, there is a known ~12% performance regression on vgg16 when run on Nano and TX2.
- …（其餘項目請見官方文件／PDF）

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN library is built with CUDA Toolkit 10.2 or higher. This is the result of a new…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 16 byte boun…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- For the _ALGO_0 algorithm of convolution backward data and backward filter, grouped convolution with groups larger than 1 and with odd product of dimensions C, D (if 3D c…
- …（其餘項目請見官方文件／PDF）

## 1.27. cuDNN Release 8.0.4

This is the cuDNN 8.0.4 release notes. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- **`GA102 support with improved convolution performance`**：Now includes convolution heuristics targeting the NVIDIA GA102 GPU. (not applicable for Jetson platforms)
- **`RNN API v8 sample`**：The new RNN sample illustrating the usage of the new RNN version 8 API has been added. The sample's workflow consists of the several routines to create RNN descriptors, c…
- **`RNN functional and performance improvements`**：When using RNN with padded data, the RNN padding and padding removal kernel at the beginning and at end of the computation may achieve up to 4x speedup, and has been gene…
- cudnnRNNBackwardDataEx()
- cudnnSetDropoutDescriptor()
- **`ARM Server Base System Architecture (SBSA)`**：Added support for ARM SBSA for Linux.

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN 8.0.4 library is built with CUDA Toolkit 10.2 or higher. This is the result of…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN 8.0.4 now require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 12…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- For the _ALGO_0 algorithm of convolution backward data and backward filter, grouped convolution with groups larger than 1 and with odd product of dimensions C, D (if 3D c…
- …（其餘項目請見官方文件／PDF）

### Deprecated Features

- Support for Ubuntu 18.04 ppc64le builds will be dropped post cuDNN 8.0.4.

### Fixed Issues

- cudnnConvolutionBackwardFilter() and cudnnGetConvolutionBackwardFilterWorkspaceSize() can result in a segmentation fault in multi-threaded usage due to a race condition.…
- The libfreeimage.a library in the RHEL 8 ppc64le RPM package was for the wrong architecture. This issue has been fixed in this release.
- In previous cuDNN versions, cudnnRNNBackwardData() or cudnnRNNBackwardDataEx() may return CUDNN_STATUS_INTERNAL_ERROR, NaN-s, or non-deterministic finite values when CUDN…
- There was an issue in upgrading the cuDNN version using the RPM and Debian packages in the 8.0.3 version. This issue has been fixed in this release.
- The ResNet-50 native FP32 inference issues have been fixed on NVIDIA Volta and NVIDIA Turing. Few performance regressions exist in the NVIDIA Ampere Architecture GPU.
- cuDNN exhibited performance regressions for GoogLeNet and U-Net on V100. This issue has been fixed in this release.
- …（其餘項目請見官方文件／PDF）

### Known Issues

- When using cudnnRNN* APIs with the problem sizes (input size, hidden size) not being multiples of 16 for FP16 tensors or multiples of 8 for FP32 tensors, users encountere…
- There is a known minor performance regression on small batch sizes for ResNet-50 native FP32 inference that exists on the NVIDIA Ampere Architecture GPU.

## 1.28. cuDNN Release 8.0.3

This is the cuDNN 8.0.3 release notes. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson plat…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- **`cuDNN backend API`**：Documentation for the cuDNN backend API has been included in this release. Users specify the computational case, set up an execution plan for it, and execute the computat…

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN 8.0.3 library is built with CUDA Toolkit 10.2 or higher. This is the result of…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN 8.0.3 now require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 12…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- For the _ALGO_0 algorithm of convolution backward data and backward filter, grouped convolution with groups larger than 1 and with odd product of dimensions C, D (if 3D c…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- For cudnnConvolutionBackwardFilter(), the 3D convolution table, wDesc: _NCHW, _ALGO_1 and FFT_TILING had incorrect data fields. This has been fixed in this release.
- In prior versions of cuDNN, cudnnPoolingForward() with pooling mode CUDNN_POOLING_MAX might return incorrect result when one of the spatial dimensions has negative paddin…
- In cudnnPoolingForward() with average-pooling, when the output tensor data is INT8 type, it is possible for some pixels result to be off by 1. Note that cudnnPoolingForwa…
- The performance of cudnnConvolutionBiasActivationForward() for INT8x4 use cases on NVIDIA Volta and NVIDIA Turing, INT8x32 use cases on NVIDIA Turing, FP32, and pseudo-FP…
- We have updated our public headers to fully reflect the documented dependencies between the six sub libraries.
- There were libcudnn_ops/cnn/adv_infer/train_static.a binaries in the cuDNN Debian and tgz packages. Users were advised not to link against those and link against libcudnn…
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Occasionally, inaccurate results were observed in outputs of the cudnnRNNBackwardWeights() and cudnnRNNBackwardWeightsEx() functions when the RNN cell type was GRU and th…
- cudnnRNN*() with LSTM mode may produce inaccurate results on the cy outputs when clipping is enabled on all GPUs. This issue exists in previous cuDNN releases as well.
- On NVIDIA Volta and NVIDIA Pascal architectures, performance regressions may be present for various TRUE_HALF convolutions.
- When the user is using cudnnRNN* APIs with the problem sizes (input size, hidden size) being not multiples of 16 for FP16 tensors or multiples of 8 for FP32 tensors, user…
- Some ResNet-50 and SSD mixed precision inference use-cases may have performance regressions compared to cuDNN 7.6 on V100. V-Net 3D models might have performance regressi…
- When using cudnnRNN*Ex() APIs, if the user used CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED or CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED as the layout of the RNN data descr…
- …（其餘項目請見官方文件／PDF）

## 1.29. cuDNN Release 8.0.2

This is the cuDNN 8.0.2 release notes and first GA release of cuDNN 8.x. This release includes fixes from the previous cuDNN v8.0.x releases as well as the following additional changes. These release notes are applicable to both cuDNN and NVIDIA JetPack users of cuDNN unless appended specifically wi…

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- **`cuDNN 8.0.1 Preview and 8.0.0 Preview`**：The key features mentioned in cuDNN 8.0.1 Preview and 8.0.0 Preview are now GA quality in this release.
- **`Added new API functions to the documentation`**：cudnnRNNBackwardData_v8() and cudnnRNNBackwardWeights_v8() are now documented in the cudnn_adv_train.so Library. For a list of functions and data types that were added in…
- **`TF32 performance`**：TF32 for 3D convolutions and deconvolution performance is significantly better, up to 3.9x, compared to cuDNN 8.0.1. TF32 for grouped convolutions on A100 were improved u…
- **`Performance improvements`**：This release includes performance improvements on all architectures for 2D and 3D grouped convolutions compared with version 7.6. Additionally, we improved kernel selecti…

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN 8.0.2 library is built with CUDA Toolkit 10.2 or higher. This is the result of…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN 8.0.2 now require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 12…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- For the _ALGO_0 algorithm of convolution backward data and backward filter, grouped convolution with groups larger than 1 and with odd product of dimensions C, D (if 3D c…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

- The implementation of cuDNNLRNCrossChannelBackward() for even-sized normalization windows was incorrect in all previous releases. This issue has been fixed in this releas…
- There is not a dedicated API to query the supported or the most performant algo for cudnnConvolutionBiasActivationForward() in cuDNN. It is not recommended to query w usi…
- A memcheck error may have occurred on cuDNN version 7.x builds when calling cudnnConvolutionBackwardFilter() on NVIDIA Volta or NVIDIA Turing GPUs. This issue has been fi…
- Various convolutions that exhibited sub-optimal performance on GA100 GPUs are now achieving ideal performance. (not applicable for Jetson platforms)
- cudnnCnnTrainVersionCheck() and cudnnCnnInferVersionCheck() were missing in past releases. This issue has been fixed in this release.
- Documentation of RNN new APIs and deprecations is not complete. The cudnnRNNBackwardData_v8() and cudnnRNNBackwardWeights_v8() have been added to this release.
- …（其餘項目請見官方文件／PDF）

### Known Issues

- In this release, the performance of cudnnConvolutionBiasActivationForward() for true-half use cases on NVIDIA Pascal, INT8x4 use cases on NVIDIA Volta, and NVIDIA Turing,…
- The new RNN APIs: cudnnRNNForward(), cudnnRNNBackwardData_v8(), and cudnnRNNBackwardWeights_v8() are available as a preview in the cuDNN 8.0.2 release.
- Occasionally, inaccurate results were observed in outputs of the cudnnRNNBackwardWeights() and cudnnRNNBackwardWeightsEx() functions when the RNN cell type was GRU and th…
- cudnnRNN*() with LSTM mode may produce inaccurate results on the cy outputs when clipping is enabled on all GPUs. This issue exists in previous cuDNN releases as well.
- On NVIDIA Volta and NVIDIA Pascal architectures, performance regressions may be present for TRUE_HALF convolution backward filter.
- When using cudnnRNN*Ex() APIs, if the user uses CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED or CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED as the layout of the RNN data descr…
- …（其餘項目請見官方文件／PDF）

## 1.30. cuDNN Release 8.0.1 Preview

These release notes are applicable to NVIDIA JetPack users of cuDNN unless appended specifically with (not applicable for Jetson platforms).

For previous cuDNN documentation, refer to the NVIDIA cuDNN Archives.

### Key Features and Enhancements

- Added new kernels to improve the performance of fusion.

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Samples can crash unless they are installed in a writable location.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN 8.0.1 library is built with CUDA Toolkit 10.2 or higher. This is the result of…
- Some data types are not widely supported by all cuDNN API. For example, CUDNN_DATA_INT8x4 is not supported by many functions. In such cases, support is available by using…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN 8.0.1 now require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 12…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…
- …（其餘項目請見官方文件／PDF）

### Fixed Issues

The following issues have been fixed in this release:

- The dimA and strideA parameters in cudnnSetTensorNdDescriptor() do not document the tensor layout. The documentation has been updated to include this information.
- cuDNN 8.0.0 Preview will not work with GA10x NVIDIA Ampere Architecture GPUs. This has been fixed in 8.0.1 Preview.
- cuDNN 8.0.0 Preview removed a restriction on convolution backward filter for output filter with odd products of dimensions (N*C*D*H*W) for a kernel in algo0 for pre-Volta…
- Fixed performance issues for pre-Vola architectures for convolutions (except when the compute type is half).
- Mitigated the performance regression to less than 10% end to end.

### Known Issues

- On pre-Volta, there are significant performance issues on convolution layers when the compute type is half.
- Sub-optimal performance is present in this release for all INT8 convolutions for all GPUs.
- The performance of cudnnConvolutionBiasActivationForward() is slower than v7.6 in most cases. This is being actively worked on and performance optimizations will be avail…
- There are some peer-to-peer documentation links that are broken within the NVIDIA cuDNN API Reference. These links will be fixed in the next release.
- cudnnCnnTrainVersionCheck() and cudnnCnnInferVersionCheck() are missing in this release and will be added in the GA release.
- Documentation of RNN new APIs and deprecations is not complete. The cudnnRNNBackwardData_v8() and cudnnRNNBackwardWeights_v8() functions will be implemented in the next r…
- …（其餘項目請見官方文件／PDF）

## 1.31. cuDNN Release 8.0.0 Preview

For previous cuDNN documentation, see the cuDNN Archived Documentation.

### Key Features and Enhancements

- **`cuDNN library`**：The cuDNN library has been split into the following libraries: cudnn_ops_infer - This entity contains the routines related to cuDNN context creation and destruction, tens…
- cudnn_adv_train - This entity contains all the training counterparts of cudnn_adv_infer. The cudnn_adv_train library depends on cudnn_ops_infer, cudnn_ops_train, and cudn…
- cudnn - This is an optional shim layer between the application layer and the cuDNN code. This layer opportunistically opens the correct library for the API at runtime.
- cuDNN does not support mixing sub library versions. If there is a mismatch in the cuDNN version numbers in the cuDNN sub library header files, the build will crash. The v…
- The cuDNN sub libraries must be installed under a single directory.
- **`Multiple dynamic libraries`**：In order to link against a subset of cuDNN, you must know which subset of the API you are using and then link against the appropriate cuDNN sub components. The cuDNN sub…
- **`cuDNN linking options`**：There are two different linking options: Linking against individual sub libraries: Users who link against individual sub libraries must be able to identify the API expose…
- **`cuDNN loading options`**：For users who want a smaller memory footprint, there are two ways of loading the library. Cherry-pick loading: Each sub library is loaded only when accessed. This will ca…
- **`New API functions`**：For a list of functions and data types that were added in this release, refer to the API changes for cuDNN 8.0.0.
- **`General Support of CUDA Graph Capture`**：CUDA Graphs are now supported for all functions in this release; with the following restrictions. CUDA Toolkit 10.2 or higher is required. cuDNN 8.0.0 graphs are captured…
- **`New APIs for convolution`**：A new set of API functions to provide a brand new approach to cuDNN that offers more fine-grain control of performance, numerical properties, and so on for convolution. U…
- **`NVIDIA Ampere architecture GPU support (not applicable for Jetson platforms)`**：Added support for A100 GPU based on NVIDIA Ampere Architecture. cuDNN 8.0.0 has seen significant improvements when using A100 GPUs compared to NVIDIA Volta V100 with cuDN…
- **`NVIDIA Turing and NVIDIA Volta architecture improvements`**：New kernels for Tensor Cores and heuristics update for 1D convolution resulting in performance improvements for speech networks such as Jasper and Tacotron2 and WaveGlow,…
- **`Operation fusion`**：Operation fusion can be achieved using the backend API. The general workflow is similar to running unfused operations, except that instead of creating a single operation…
- **`Depthwise convolution extension`**：We have extended the fprop and dgrad NHWC depthwise kernels to support more combinations (filter sizes/strides) such as 5x5/1x1, 5x5/2x2, 7x7/1x1, 7x7/2x2 (in addition to…

### Compatibility

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the NVIDIA cuDNN Support Matrix.

### Limitations

- Samples must be installed in a writable location, otherwise the samples can crash.
- RNN and multihead attention API calls may exhibit non-deterministic behavior when the cuDNN 8.0.0 library is built with CUDA Toolkit 10.2 or higher. This is the result of…
- Some data types are not widely supported by all cuDNN API. For example, CUDNN_DATA_INT8x4 is not supported by many functions. In such cases, support is available by using…
- The tensor pointers and the filter pointers require at a minimum 4-byte alignment, including INT8 data in the cuDNN library.
- Some computational options in cuDNN 8.0.0 now require increased alignment on tensors in order to run efficiently. As always, cuDNN recommends users to align tensors to 12…
- For certain algorithms, when the computation is in float (32-bit float) and the output is in FP16 (half float), there are cases where the numerical accuracy between the d…

### Deprecated Features

- Support for Ubuntu 14.04 has been deprecated in this release. Upgrade to 16.04 or 18.04 for continued support.
- Support for Mac OS X has been deprecated in this release. Linux and Windows OS are currently supported.
- cuDNN version 8 introduces a new API deprecation policy to enable a faster pace of innovation. A streamlined, two-step, deprecation policy will be used for all API change…
- Removed and deprecated API changes. For a list of removed and deprecated APIs, refer to the API changes for cuDNN 8.0.0.

### Fixed Issues

The following issues have been fixed in this release:

- There is a known issue in that cudnnDestroy() does not destroy all that cudnnCreate() created. Calling cudnnDestroy() after cudnnCreate() has a memory leak in some tests…
- Starting in cuDNN 7.6.1, when using the experimental multihead attention API, it is possible that the forward and backward paths produce different results for the BERT mo…
- The description of cudnnSetCTCLossDescriptorEx() is not clear. This issue has been fixed in cuDNN 8.0.0.
- Documentation affecting 1x1 convolution functions are not clear, for example cudnnFindConvolutionBackwardDataAlgorithm(). This issue has been fixed in cuDNN 8.0.0.
- cuDNN forward convolution with CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM does not propagate NANs in weights. This issue has been fixed in cuDNN 8.0.0.
- Document mathematical definitions of all operations in cuDNN. We include full mathematical descriptions for the convolution functions.
- …（其餘項目請見官方文件／PDF）

### Known Issues

- Performance regressions on V100 are observed in this release on SSD inference use cases if not using TensorRT.
- There are significant performance regressions on pre-Volta GPUs and some NVIDIA Turing GPUs based on the TU102 architecture. This performance regression is not applicable…
- Sub-optimal performance is present in this release for all INT8 convolutions for all GPUs.
- The performance of cudnnConvolutionBiasActivationForward() is slower than v7.6 in most cases. This is being actively worked on and performance optimizations will be avail…
- On K80 GPUs, when cudnnConvolutionForward() is used with CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM algorithm and half I/O data types a silent error might occur.
- There are some peer-to-peer documentation links that are broken within the NVIDIA cuDNN API Reference. These links will be fixed in the next release.
- …（其餘項目請見官方文件／PDF）

---
上一章：（首章）｜索引：[[cuDNN/v8.9.7/ReleaseNotes/_index|索引]]｜下一章：[[cuDNN897-RN-Ch02-Release7xx]]
