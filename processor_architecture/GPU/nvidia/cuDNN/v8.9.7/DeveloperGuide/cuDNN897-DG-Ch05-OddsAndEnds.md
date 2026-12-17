---
title: cuDNN 8.9.7 Developer Guide Ch05 - Odds and Ends
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Developer Guide 第 5 章：Odds and Ends
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/DeveloperGuide
tags:
  - cuDNN
  - developer-guide
  - nvidia
  - GPU
---

# 第 5 章 Odds and Ends

> 官方章節：5. Odds and Ends

- 重點：執行緒安全、可重現性（determinism）、縮放參數 `alpha/beta`（`dst = alpha*result + beta*prior`）、API 相容性與棄用政策、GPU／驅動需求、卷積公式與 grouped／3D 卷積、環境變數、SM carveout。

## 官方內容（節錄）

## 5.1. Thread Safety

When creating a per-thread cuDNN handle, it is recommended that a single synchronous call of cudnnCreate() be made first before each thread creates its own handle asynchronously.

Per cudnnCreate(), for multi-threaded applications that use the same device from different threads, the recommended programming model is to create one (or a few, as is convenient) cuDNN handles per thread and use that cuDNN handle for the entire life of the thread.

## 5.2. Reproducibility (Determinism)

- cudnnConvolutionBackwardFilter when CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 or CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 is used
- cudnnConvolutionBackwardData when CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 is used
- cudnnPoolingBackward when CUDNN_POOLING_MAX is used
- cudnnSpatialTfSamplerBackward
- cudnnCTCLoss and cudnnCTCLoss_v8 when CUDNN_CTC_LOSS_ALGO_NON_DETERMINSTIC is used
Across different architectures, no cuDNN routines guarantee bit-wise reproducibility. For example, there is no guarantee of bit-wise reproducibility when comparing the same routine run on NVIDIA Volta™ and NVIDIA Turing™, NVIDIA Turing, and NVIDIA Ampere architecture.

## 5.3. Scaling Parameters

```c
dstValue = alpha*computedValue + beta*priorDstValue
```

When beta is zero, the output is not read and may contain uninitialized data (including NaN).

- float for HALF and FLOAT tensors, and
- double for DOUBLE tensors.

### Type Conversion

When the data input x, the filter input w and the output y are all in INT8 data type, the function cudnnConvolutionBiasActivationForward() will perform the type conversion as shown in Figure 51:

## 5.4. cuDNN API Compatibility

- Any patch release x.y.z is forward or backward-compatible with applications built against another cuDNN patch release x.y.w (meaning, of the same major and minor version number, but having w!=z).
- cuDNN minor releases are binary backward-compatible with applications built against the same or earlier minor release (meaning, cuDNN x.y is binary compatible with an app built against cuDNN x.z, where z<=y).
- Applications compiled with a cuDNN version x.z are not guaranteed to work with x.y release when z>y.

## 5.5. Deprecation Policy

- Step 1: Label for deprecation The current major version marks an API function or enum as deprecated without changing its behavior. A deprecated enum value is marked with the CUDNN_DEPRECATED_ENUM macro. If it is simply renamed, the old name will map to the new…
- The current major version marks an API function or enum as deprecated without changing its behavior.
- A deprecated enum value is marked with the CUDNN_DEPRECATED_ENUM macro. If it is simply renamed, the old name will map to the new name, and the old name will be marked with the CUDNN_DEPRECATED_ENUM macro.
- If it is simply renamed, the old name will map to the new name, and the old name will be marked with the CUDNN_DEPRECATED_ENUM macro.
- A deprecated API function is marked with the CUDNN_DEPRECATED macro.
- Step 2: Removal The next major version removes the deprecated API function or enum value and its name is never reused.
- The next major version removes the deprecated API function or enum value and its name is never reused.
This depreciation scheme allows us to retire the deprecated API in just one major release. Functionality that is deprecated in the current major release can be compiled without any changes.The backward compatibility ends when another major cuDNN release is introduced.

```c
warning: ‘cudnnStatus_t cudnnSetRNNMatrixMathType(cudnnRNNDescriptor_t, cudnnMathType_t)’ is deprecated [-Wdeprecated-declarations]
```

```c
warning C4996: 'cudnnSetRNNMatrixMathType': was declared deprecated
```

The above warnings are disabled by default to avoid potential build breaks in software setups where compiler warnings are treated as errors.

```c
warning: ‘EXAMPLE_VAL’ is deprecated: value not allowed [-Wdeprecated-declarations]
```

```c
warning  C4996: ‘EXAMPLE_VAL’: was declared deprecated
```

### Special Case: API Behavior Change

To help ease the transition and avoid any surprises to developers, a behavior change between two major versions of a specific API function is accommodated by suffixing the function with a _v tag followed by the current, major cuDNN version. In the next major release, the deprecated function is removed, and its name is never reused. (Brand-new API’s are first introduced without…

Updating a function’s behavior in this way uses the API’s name to embed the cuDNN version where the API call was modified. As a result, the API changes will be easier to track and document.

- **`Major release 8`**：The updated API is introduced as foo_v8(). The deprecated API foo() is kept unchanged to maintain backward compatibility until the next major release.
- **`Major release 9`**：The deprecated API foo() is permanently removed and its name is not reused. The foo_v8() function supersedes the retired call foo().

## 5.6. GPU And Driver Requirements

## 5.7. Convolutions

- cudnnConvolutionBackwardData()
- cudnnConvolutionBiasActivationForward()
- cudnnConvolutionForward()
- cudnnConvolutionBackwardBias()
- cudnnConvolutionBackwardFilter()

### 5.7.1. Convolution Formulas

| Term | Description |
|---|---|
| x | Input (image) Tensor |
| w | Weight Tensor |
| y | Output Tensor |
| n | Current Batch Size |
| c | Current Input Channel |
| C | Total Input Channels |
| H | Input Image Height |
| W | Input Image Width |
| k | Current Output Channel |
| K | Total Output Channels |
| p | Current Output Height Position |
| q | Current Output Width Position |
| G | Group Count |
| pad | Padding Value |
| u | Vertical Subsample Stride (along Height) |
| v | Horizontal Subsample Stride (along Width) |
| dil h | Vertical Dilation (along Height) |
| dil w | Horizontal Dilation (along Width) |
| r | Current Filter Height |
| R | Total Filter Height |
| s | Current Filter Width |
| S | Total Filter Width |
| C g | C G |
| K g | K G |

#### Convolution (convolution mode set to CUDNN_CROSS_CORRELATION)

y n, k, p, q = ∑ c C ∑ r R ∑ s S x n, c, p+r, q+s × w k,c,r,s

#### Convolution with Padding

x <0, <0 = 0

x >H, >W = 0

y n, k, p, q = ∑ c C ∑ r R ∑ s S x n, c, p+r-pad, q+s-pad × w k,c,r,s

#### Convolution with Subsample-Striding

y n, k, p, q = ∑ c C ∑ r R ∑ s S x n, c, (p*u) + r, (q*v) + s × w k,c,r,s

#### Convolution with Dilation

y n, k, p, q = ∑ c C ∑ r R ∑ s S x n, c, p + (r*dilh), q + (s*dilw) × w k,c,r,s

#### Convolution (convolution mode set to CUDNN_CONVOLUTION)

y n, k, p, q = ∑ c C ∑ r R ∑ s S x n, c, p + r, q + s × w k, c, R-r-1, S-s-1

#### Convolution using Grouped Convolution

C g = C G

K g = K G

y n, k, p, q = ∑ c C g ∑ r R ∑ s S x n, Cg*floor(k/Kg)+c, p+r, q+s × w k,c,r,s

### 5.7.2. Grouped Convolutions

#### Basic Idea

Conceptually, in grouped convolutions, the input channels and the filter channels are split into a groupCount number of independent groups, with each group having a reduced number of channels. The convolution operation is then performed separately on these input and filter groups.

For example, consider the following: if the number of input channels is 4, and the number of filter channels of 12. For a normal, ungrouped convolution, the number of computation operations performed are 12*4.

If the groupCount is set to 2, then there are now two input channel groups of two input channels each, and two filter channel groups of six filter channels each.

As a result, each grouped convolution will now perform 2*6 computation operations, and two such grouped convolutions are performed. Hence the computation savings are 2x: (12*4)/(2*(2*6)) .

#### cuDNN Grouped Convolution

- When using groupCount for grouped convolutions, you must still define all tensor descriptors so that they describe the size of the entire convolution, instead of specifying the sizes per group.
- Grouped convolutions are supported for all formats that are currently supported by the functions cudnnConvolutionForward(), cudnnConvolutionBackwardData() and cudnnConvolutionBackwardFilter().
- The tensor stridings that are set for groupCount of 1 are also valid for any group count.
- By default, the convolution descriptor convDesc is set to groupCount of 1.

#### Example

- **`xDesc or dxDesc`**：Dimensions: [batch_size, input_channel, x_height, x_width] Strides: [input_channels*x_height*x_width, x_height*x_width, x_width, 1]
- **`wDesc or dwDesc`**：Dimensions: [output_channels, input_channels/groupCount, w_height, w_width] Format: NCHW
- **`convDesc`**：Group Count: groupCount
- **`yDesc or dyDesc`**：Dimensions: [batch_size, output_channels, y_height, y_width] Strides: [output_channels*y_height*y_width, y_height*y_width, y_width, 1]

### 5.7.3. Best Practices for 3D Convolutions

The following guidelines are for setting the cuDNN library parameters to enhance the performance of 3D convolutions. Specifically, these guidelines are focused on settings such as filter sizes, padding and dilation settings. Additionally, an application-specific use-case, namely, medical imaging, is presented to demonstrate the performance enhancement of 3D convolutions with th…

- cudnnConvolutionForward()
- cudnnConvolutionBackwardData()
- cudnnConvolutionBackwardFilter()
For more information, refer to the NVIDIA cuDNN API Reference.

#### 5.7.3.1. Recommended Settings

|  |  |  |
|---|---|---|
| Platform | NVIDIA Hopper architecture NVIDIA Ampere architecture NVIDIA Turing architecture NVIDIA Volta architecture |  |
| Convolution (3D or 2D) | 3D and 2D |  |
| Convolution or deconvolution (fprop, dgrad, or wgrad) | fprop dgrad wgrad |  |
| Grouped convolution size | C_per_group == K_per_group == {1,4,8,16,32,64,128,256} Not supported for INT8 |  |
| Data layout format (NHWC/NCHW)12 | NDHWC |  |
| Input/output precision (FP16, FP32, INT8, or FP64) | FP16, FP3213, INT814 |  |
| Accumulator (compute) precision (FP16, FP32, INT32 or FP64) | FP32, INT32 |  |
| Filter (kernel) sizes | No limitation |  |
| Padding | No limitation |  |
| Image sizes | 2 GB limitation for a tensor |  |
| Number of channels | C | 0 mod 8 0 mod 16 (for INT8) |
| K | 0 mod 8 0 mod 16 (for INT8) |  |
| Convolution mode | Cross-correlation and convolution |  |
| Strides | No limitation |  |
| Dilation | No limitation |  |
| Data pointer alignment | All data pointers are 16-bytes aligned. |  |

#### 5.7.3.2. Limitations

If the above is in the network, use cuDNNFind to get the best option.

## 5.8. Environment Variables

- NVIDIA_TF32_OVERRIDE
- NVIDIA_LICENSE_FILE
- CUDNN_LOGDEST_DBG
- CUDNN_LOGINFO_DBG
- CUDNN_LOGWARN_DBG
- CUDNN_LOGERR_DBG

## 5.9. SM Carveout

```c
// Create heuristics descriptor
cudnnBackendDescriptor_t engHeur;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, &engHeur);
cudnnBackendSetAttribute(engHeur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &opGraph);
cudnnBackendSetAttribute(engHeur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &heurMode);
// SM carveout
int32_t targetSMCount = 66;
cudnnBackendSetAttribute(engHeur, CUDNN_ATTR_ENGINEHEUR_SM_COUNT_TARGET, CUDNN_TYPE_INT32, 1, &targetSMCount);
cudnnBackendFinalize(engHeur);
// Create engine config descriptor
cudnnBackendDescriptor_t engConfig;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engConfig);
// Retrieve optimal engine config(s) from heuristics
cudnnBackendGetAttribute(engHeur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &returnedCount, engConfig);
// "engConfig" should now be ready with target SM count as 66
```

| CUDNN_ATTR_ENGINE_GLOBAL_INDEX | Convolution Forward | Convolution Backward Data | Convolution Backward Filter | cudnnConvolutionBiasActivationForward |
|---|---|---|---|---|
|  | 6 58 61 62 64 65 66 67 68 69 | 7 63 66 67 68 69 70 71 72 73 75 76 | 17 62 64 65 66 68 | 14 39 40 41 42 43 |


---
上一章：[[cuDNN897-DG-Ch04-LegacyAPI]]｜索引：[[cuDNN/v8.9.7/DeveloperGuide/_index|索引]]｜下一章：[[cuDNN897-DG-Ch06-Troubleshooting]]
