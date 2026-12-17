---
title: cuDNN 9.4.0 API Reference 04 - cudnn_cnn Library（第 2/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-cnn-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 4 篇：cudnn_cnn Library（第 2/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 4. cudnn_cnn Library（第 2/3 部分）

> 官方頁面：API Reference › cudnn_cnn Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnConvolutionBackwardFilter()

This function has been deprecated in cuDNN 9.0.

This function computes the convolution weight (filter) gradient of the tensor dy, where y is the output of the forward convolution in cudnnConvolutionForward(). It uses the specified algo, and returns the results in the output tensor dw. Scaling factors alpha and beta can be used to scale the computed result or accumulate with the current dw.

```c
cudnnStatus_t cudnnConvolutionBackwardFilter(
    cudnnHandle_t                       handle,
    const void                         *alpha,
    const cudnnTensorDescriptor_t       xDesc,
    const void                         *x,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                         *dy,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionBwdFilterAlgo_t     algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *beta,
    const cudnnFilterDescriptor_t       dwDesc,
    void                               *dw)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the backpropagation gradient tensor descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionBwdFilterAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`dwDesc`**：Input. Handle to a previously initialized filter gradient descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter gradient descriptor dwDesc that carries the result.
Supported Configurations

This function supports the following combinations of data types for xDesc, dyDesc, convDesc, and dwDesc.

| Data Type Configurations | xDesc, dyDesc, and dwDesc Data Type | convDesc Data Type |
|---|---|---|
| TRUE_HALF_CONFIG (only supported on architectures with true FP16 support, meaning, compute capability 5.3 and later) | CUDNN_DATA_HALF | CUDNN_DATA_HALF |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |

Supported Algorithms

Specifying a separate algorithm can cause changes in performance, support, and computation determinism. Refer to the following table for an exhaustive list of algorithm options and their respective supported parameters and deterministic behavior.

The table below shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

For the following terms, the short-form versions shown in parentheses are used in the table below, for brevity:

For brevity, the short-form versions followed by > are used in the table below:

- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 > _ALGO_0
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 > _ALGO_1
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 > _ALGO_3
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT > _FFT
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING > _FFT_TILING
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED > _WINOGRAD_NONFUSED
- CUDNN_TENSOR_NCHW > _NCHW
- CUDNN_TENSOR_NHWC > _NHWC
- CUDNN_TENSOR_NCHW_VECT_C > _NCHW_VECT_C
| Algo Name | Deterministic | Tensor Formats Supported for xDesc | Tensor Formats Supported for dyDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 and _ALGO_1 |  | All except _NCHW_VECT_C | NHWC HWC-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG |  |

| Algo Name | Deterministic | Tensor Formats Supported for xDesc | Tensor Formats Supported for dyDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 | No | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIG TRUE_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT | Yes | NCHW CHW-packed | NCHW CHW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 xDesc feature map height + 2 * convDesc zero-padding h… |
| _ALGO_3 | No | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 |
| _WINOGRAD_NONFUSED | Yes | All except _NCHW_VECT_C | NCHW CHW-packed | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |
| _FFT_TILING | Yes | NCHW CHW-packed | NCHW CHW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 dyDesc width or height must equal 1 (the same dimensio… |

| Algo Name (3D Convolutions) | Deterministic | Tensor Formats Supported for xDesc | Tensor Formats Supported for dyDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 | No | All except _NCDHW_VECT_C | NCDHW CDHW-packed NCDHW W-packed NDHWC | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | No | All except _NCDHW_VECT_C | NCDHW CDHW-packed NCDHW W-packed NDHWC | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_3 | No | NCDHW fully-packed | NCDHW fully-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

| Algo Name (3D Convolutions) | Deterministic | Tensor Formats Supported for xDesc | Tensor Formats Supported for dyDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_1 | Yes | NDHWC HWC-packed | NDHWC HWC-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG TRUE_HALF_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, dyDesc, convDesc, dwDesc, xData, dyData, dwData, alpha, or beta xDesc and dyDesc have a non-matching number of dimensions xDesc and dwDe…
- At least one of the following is NULL: handle, xDesc, dyDesc, convDesc, dwDesc, xData, dyData, dwData, alpha, or beta
- xDesc and dyDesc have a non-matching number of dimensions
- xDesc and dwDesc have a non-matching number of dimensions
- xDesc has fewer than three number of dimensions
- xDesc, dyDesc, and dwDesc have a non-matching data type
- xDesc and dwDesc have a non-matching number of input feature maps per image (or group in case of grouped convolutions)
- yDesc or dwDesc indicate an output channel count that isn’t a multiple of group count (if group count has been set in convDesc)
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: xDesc or dyDesc have negative tensor striding xDesc, dyDesc`,` or ``dwDesc has a number of dimensions that is not 4 or 5 The chosen algo does not support the parameters provided; see above f…
- xDesc or dyDesc have negative tensor striding
- xDesc, dyDesc`,` or ``dwDesc has a number of dimensions that is not 4 or 5
- The chosen algo does not support the parameters provided; see above for an exhaustive list of parameter support for each algo
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture object creation associated with the filter data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnConvolutionBiasActivationForward()

This function has been deprecated in cuDNN 9.0.

This function applies a bias and then an activation to the convolutions or cross-correlations of cudnnConvolutionForward(), returning results in y. The full computation follows the equation y = act (alpha1 * conv(x) + alpha2 * z + bias).

```c
cudnnStatus_t cudnnConvolutionBiasActivationForward(
    cudnnHandle_t                       handle,
    const void                         *alpha1,
    const cudnnTensorDescriptor_t       xDesc,
    const void                         *x,
    const cudnnFilterDescriptor_t       wDesc,
    const void                         *w,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionFwdAlgo_t           algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *alpha2,
    const cudnnTensorDescriptor_t       zDesc,
    const void                         *z,
    const cudnnTensorDescriptor_t       biasDesc,
    const void                         *bias,
    const cudnnActivationDescriptor_t   activationDesc,
    const cudnnTensorDescriptor_t       yDesc,
    void                               *y)
```

The routine cudnnGetConvolution2dForwardOutputDim() or cudnnGetConvolutionNdForwardOutputDim() can be used to determine the proper dimensions of the output tensor descriptor yDesc with respect to xDesc, convDesc, and wDesc.

Only the CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM algo is enabled with CUDNN_ACTIVATION_IDENTITY. In other words, in the cudnnActivationDescriptor_t structure of the input activationDesc, if the mode of the cudnnActivationMode_t field is set to the enum value CUDNN_ACTIVATION_IDENTITY, then the input cudnnConvolutionFwdAlgo_t of this function cudnnConvolutionBiasActivat…

Device pointer z and y may be pointing to the same buffer, however, x cannot point to the same buffer as z or y.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha1, alpha2`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result of convolution with z and bias as follows: y = act (alpha1 * conv(x) + alpha2 * z + bias) For more information, refer to Scaling Parameters.
```c
y = act (alpha1 * conv(x) + alpha2 * z + bias)
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionFwdAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`zDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`z`**：Input. Data pointer to GPU memory associated with the tensor descriptor zDesc.
- **`biasDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`bias`**：Input. Data pointer to GPU memory associated with the tensor descriptor biasDesc.
- **`activationDesc`**：Input. Handle to a previously initialized activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc that carries the result of the convolution.
For the convolution step, this function supports the specific combinations of data types for xDesc, wDesc, convDesc, and yDesc as listed in the documentation of cudnnConvolutionForward(). The following table specifies the supported combinations of data types for x, y, z, bias, alpha1, and alpha2.

| x | w | convDesc | y and z | bias | alpha1 and alpha2 |
|---|---|---|---|---|---|
| X_DOUBLE | X_DOUBLE | X_DOUBLE | X_DOUBLE | X_DOUBLE | X_DOUBLE |
| X_FLOAT | X_FLOAT | X_FLOAT | X_FLOAT | X_FLOAT | X_FLOAT |
| X_HALF | X_HALF | X_FLOAT | X_HALF | X_HALF | X_FLOAT |
| X_BFLOAT16 | X_BFLOAT16 | X_FLOAT | X_BFLOAT16 | X_BFLOAT16 | X_FLOAT |
| X_INT8 | X_INT8 | X_INT32 | X_INT8 | X_FLOAT | X_FLOAT |
| X_INT8 | X_INT8 | X_INT32 | X_FLOAT | X_FLOAT | X_FLOAT |
| X_INT8x4 | X_INT8x4 | X_INT32 | X_INT8x4 | X_FLOAT | X_FLOAT |
| X_INT8x4 | X_INT8x4 | X_INT32 | X_FLOAT | X_FLOAT | X_FLOAT |
| X_UINT8 | X_INT8 | X_INT32 | X_INT8 | X_FLOAT | X_FLOAT |
| X_UINT8 | X_INT8 | X_INT32 | X_FLOAT | X_FLOAT | X_FLOAT |
| X_UINT8x4 | X_INT8x4 | X_INT32 | X_INT8x4 | X_FLOAT | X_FLOAT |
| X_UINT8x4 | X_INT8x4 | X_INT32 | X_FLOAT | X_FLOAT | X_FLOAT |
| X_INT8x32 | X_INT8x32 | X_INT32 | X_INT8x32 | X_FLOAT | X_FLOAT |

Returns

In addition to the error values listed by the documentation of cudnnConvolutionForward(), the possible error values returned by this function and their meanings are listed below.

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, zDesc, biasDesc, activationDesc, xData, wData, yData, zData, bias, alpha1, and alpha2. The number of dimensions…
- At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, zDesc, biasDesc, activationDesc, xData, wData, yData, zData, bias, alpha1, and alpha2.
- The number of dimensions of xDesc, wDesc, yDesc, and zDesc is not equal to the array length of convDesc + 2.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples of non-supported configurations include: The mode of activationDesc is not CUDNN_ACTIVATION_RELU or CUDNN_ACTIVATION_IDENTITY. The reluNanOpt of activationDesc is not C…
- The mode of activationDesc is not CUDNN_ACTIVATION_RELU or CUDNN_ACTIVATION_IDENTITY.
- The reluNanOpt of activationDesc is not CUDNN_NOT_PROPAGATE_NAN.
- The second stride of biasDesc is not equal to 1.
- The first dimension of biasDesc is not equal to 1.
- The second dimension of biasDesc and the first dimension of filterDesc are not equal.
- The data type of biasDesc does not correspond to the data type of yDesc as listed in the above data type tables.
- zDesc and destDesc do not match.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnConvolutionForward()

This function has been deprecated in cuDNN 9.0.

This function executes convolutions or cross-correlations over x using filters specified with w, returning results in y. Scaling factors alpha and beta can be used to scale the input tensor and the output tensor respectively.

```c
cudnnStatus_t cudnnConvolutionForward(
    cudnnHandle_t                       handle,
    const void                         *alpha,
    const cudnnTensorDescriptor_t       xDesc,
    const void                         *x,
    const cudnnFilterDescriptor_t       wDesc,
    const void                         *w,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionFwdAlgo_t           algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *beta,
    const cudnnTensorDescriptor_t       yDesc,
    void                               *y)
```

The routine cudnnGetConvolution2dForwardOutputDim() or cudnnGetConvolutionNdForwardOutputDim() can be used to determine the proper dimensions of the output tensor descriptor yDesc with respect to xDesc, convDesc, and wDesc.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionFwdAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc that carries the result of the convolution.
Supported Configurations

This function supports the following combinations of data types for xDesc, wDesc, convDesc, and yDesc.

| Data Type Configurations | xDesc and wDesc Data Type | convDesc Data Type | yDesc Data Type |
|---|---|---|---|
| TRUE_HALF_CONFIG (only supported on architectures with true FP16 support, meaning, compute capability 5.3 and later) | CUDNN_DATA_HALF | CUDNN_DATA_HALF | CUDNN_DATA_HALF |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| PSEUDO_BFLOAT16_CONFIG (only support on architecture with bfloat16 support, meaning, compute capability 8.0 and later) | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| INT8_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | CUDNN_DATA_INT8 | CUDNN_DATA_INT32 | CUDNN_DATA_INT8 |
| INT8_EXT_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | CUDNN_DATA_INT8 | CUDNN_DATA_INT32 | CUDNN_DATA_FLOAT |
| INT8x4_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | CUDNN_DATA_INT8x4 | CUDNN_DATA_INT32 | CUDNN_DATA_INT8x4 |
| INT8x4_EXT_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | CUDNN_DATA_INT8x4 | CUDNN_DATA_INT32 | CUDNN_DATA_FLOAT |
| UINT8_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | xDesc: CUDNN_DATA_UINT8 wDesc: CUDNN_DATA_INT8 | CUDNN_DATA_INT32 | CUDNN_DATA_INT8 |
| UINT8x4_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | xDesc: CUDNN_DATA_UINT8x4 wDesc: CUDNN_DATA_INT8x4 | CUDNN_DATA_INT32 | CUDNN_DATA_INT8x4 |
| UINT8_EXT_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | xDesc: CUDNN_DATA_UINT8 wDesc: CUDNN_DATA_INT8 | CUDNN_DATA_INT32 | CUDNN_DATA_FLOAT |
| UINT8x4_EXT_CONFIG (only supported on architectures with DP4A support, meaning, compute capability 6.1 and later) | xDesc: CUDNN_DATA_UINT8x4 wDesc: CUDNN_DATA_INT8x4 | CUDNN_DATA_INT32 | CUDNN_DATA_FLOAT |
| INT8x32_CONFIG (only supported on architectures with IMMA support, meaning compute capability 7.5 and later) | CUDNN_DATA_INT8x32 | CUDNN_DATA_INT32 | CUDNN_DATA_INT8x32 |

Supported Algorithms

For this function, all algorithms perform deterministic computations. Specifying a separate algorithm can cause changes in performance and support.

The following table shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

For brevity, the short-form versions followed by > are used in the table below:

- CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM > _IMPLICIT_GEMM
- CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM > _IMPLICIT_PRECOMP_GEMM
- CUDNN_CONVOLUTION_FWD_ALGO_GEMM > _GEMM
- CUDNN_CONVOLUTION_FWD_ALGO_DIRECT > _DIRECT
- CUDNN_CONVOLUTION_FWD_ALGO_FFT > _FFT
- CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING > _FFT_TILING
- CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD > _WINOGRAD
- CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED > _WINOGRAD_NONFUSED
- CUDNN_TENSOR_NCHW > _NCHW
- CUDNN_TENSOR_NHWC > _NHWC
- CUDNN_TENSOR_NCHW_VECT_C > _NCHW_VECT_C
| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|
| _IMPLICIT_GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 for all algos |
| _IMPLICIT_PRECOMP_GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos |
| _GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos |
| _FFT | NCHW HW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos xDesc feature map height + 2 * convDesc… |
| _FFT_TILING | NCHW HW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG is also supported when the task can be handled by 1D FFT, meaning, one of the filter… | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos When neither of wDesc filter dimension i… |
| _WINOGRAD | All except _NCHW_VECT_C | All except _NCHW_VECT_C | PSEUDO_HALF_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos convDesc vertical and horizontal filter… |
| _WINOGRAD_NONFUSED | All except _NCHW_VECT_C | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos convDesc vertical and horizontal filter… |
| _DIRECT | Currently, not implemented in cuDNN. | Currently, not implemented in cuDNN. | Currently, not implemented in cuDNN. | Currently, not implemented in cuDNN. |

| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|
| _IMPLICIT_GEMM _IMPLICIT_PRECOMP_GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | INT8x4_CONFIG UINT8x4_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 |
| _IMPLICIT_PRECOMP_GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | INT8x32_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 for all algos Requires compute capability 7.2 or above… |

| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|
| _IMPLICIT_GEMM _IMPLICIT_PRECOMP_GEMM | NHWC fully-packed | NHWC fully-packed | INT8_CONFIG INT8_EXT_CONFIG UINT8_CONFIG UINT8_EXT_CONFIG | Dilation: 1 for all dimensions Input and output feature maps must be a multiple of 4. Output features maps can be non-multiple in… |
| _IMPLICIT_GEMM _IMPLICIT_PRECOMP_GEMM | NHWC HWC-packed | NHWC HWC-packed NCHW CHW-packed | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | convDesc Group Count Support: Greater than 0 |

| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|
| _IMPLICIT_GEMM _IMPLICIT_PRECOMP_GEMM | All except _NCHW_VECT_C | All except _NCHW_VECT_C | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 for all algos |
| _FFT_TILING | NCDHW DHW-packed | NCDHW DHW-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions wDesc filter height must equal 16 or less wDesc filter width must equal 16 or less wDesc filter dep… |

| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|
| _IMPLICIT_PRECOMP_GEMM | NDHWC DHWC-packed | NDHWC DHWC-packed | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 for all algos |

Tensors can be converted to and from CUDNN_TENSOR_NCHW_VECT_C with cudnnTransformTensor().

Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, xData, w, yData, alpha, and beta xDesc and yDesc have a non-matching number of dimensions xDesc and wDesc have a…
- At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, xData, w, yData, alpha, and beta
- xDesc and yDesc have a non-matching number of dimensions
- xDesc and wDesc have a non-matching number of dimensions
- xDesc has fewer than three number of dimensions
- xDesc number of dimensions is not equal to convDesc array length + 2
- xDesc and wDesc have a non-matching number of input feature maps per image (or group in case of grouped convolutions)
- yDesc or wDesc indicate an output channel count that isn’t a multiple of group count (if group count has been set in convDesc)
- xDesc, wDesc, and yDesc have a non-matching data type
- For some spatial dimension, wDesc has a spatial size that is larger than the input spatial size (including zero-padding size)
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: xDesc or yDesc have negative tensor striding xDesc, wDesc, or yDesc has a number of dimensions that is not 4 or 5 yDesc spatial sizes do not match with the expected size as determined by cud…
- xDesc or yDesc have negative tensor striding
- xDesc, wDesc, or yDesc has a number of dimensions that is not 4 or 5
- yDesc spatial sizes do not match with the expected size as determined by cudnnGetConvolutionNdForwardOutputDim()
- The chosen algo does not support the parameters provided; see above for an exhaustive list of parameters supported for each algo
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture object creation associated with the filter data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnCreateConvolutionDescriptor()

This function has been deprecated in cuDNN 9.0.

This function creates a convolution descriptor object by allocating the memory needed to hold its opaque structure. For more information, refer to cudnnConvolutionDescriptor_t.

```c
cudnnStatus_t cudnnCreateConvolutionDescriptor(
    cudnnConvolutionDescriptor_t *convDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateFusedOpsConstParamPack()

This function has been deprecated in cuDNN 9.0.

This function creates an opaque structure to store the various problem size information, such as the shape, layout and the type of tensors, and the descriptors for convolution and activation, for the selected sequence of cudnnFusedOps computations.

```c
cudnnStatus_t cudnnCreateFusedOpsConstParamPack(
  cudnnFusedOpsConstParamPack_t *constPack,
  cudnnFusedOps_t ops);
```

Parameters

- **`constPack`**：Input. The opaque structure that is created by this function. For more information, refer to cudnnFusedOpsConstParamPack_t.
- **`ops`**：Input. The specific sequence of computations to perform in the cudnnFusedOps computations, as defined in the enumerant type cudnnFusedOps_t.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If either constPack or ops is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：If the descriptor is created successfully.

### cudnnCreateFusedOpsPlan()

This function has been deprecated in cuDNN 9.0.

This function creates the plan descriptor for the cudnnFusedOps computation. This descriptor contains the plan information, including the problem type and size, which kernels should be run, and the internal workspace partition.

```c
cudnnStatus_t cudnnCreateFusedOpsPlan(
  cudnnFusedOpsPlan_t *plan,
  cudnnFusedOps_t ops);
```

Parameters

- **`plan`**：Input. A pointer to the instance of the descriptor created by this function.
- **`ops`**：Input. The specific sequence of fused operations computations for which this plan descriptor should be created. For more information, refer to cudnnFusedOps_t.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If either the input *plan is NULL or the ops input is not a valid cudnnFusedOp enum.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：The plan descriptor is created successfully.

### cudnnCreateFusedOpsVariantParamPack()

This function has been deprecated in cuDNN 9.0.

This function creates the variant pack descriptor for the cudnnFusedOps computation.

```c
cudnnStatus_t cudnnCreateFusedOpsVariantParamPack(
  cudnnFusedOpsVariantParamPack_t *varPack,
  cudnnFusedOps_t ops);
```

Parameters

- **`varPack`**：Input. Pointer to the descriptor created by this function. For more information, refer to cudnnFusedOpsVariantParamPack_t.
- **`ops`**：Input. The specific sequence of fused operations computations for which this descriptor should be created.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_BAD_PARAM`**：If any input is invalid.

### cudnnDestroyConvolutionDescriptor()

This function has been deprecated in cuDNN 9.0.

This function destroys a previously created convolution descriptor object.

```c
cudnnStatus_t cudnnDestroyConvolutionDescriptor(
    cudnnConvolutionDescriptor_t convDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### cudnnDestroyFusedOpsConstParamPack()

This function has been deprecated in cuDNN 9.0.

This function destroys a previously-created cudnnFusedOpsConstParamPack_t structure.

```c
cudnnStatus_t cudnnDestroyFusedOpsConstParamPack(
  cudnnFusedOpsConstParamPack_t constPack);
```

Parameters

- **`constPack`**：Input. The cudnnFusedOpsConstParamPack_t structure that should be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：The ops enum value is either not supported or is invalid.

### cudnnDestroyFusedOpsPlan()

This function has been deprecated in cuDNN 9.0.

This function destroys the plan descriptor provided.

```c
cudnnStatus_t cudnnDestroyFusedOpsPlan(
  cudnnFusedOpsPlan_t plan);
```

Parameters

- **`plan`**：Input. The descriptor that should be destroyed by this function.
Returns

- **`CUDNN_STATUS_SUCCESS`**：Either the plan descriptor is NULL or the descriptor was successfully destroyed.

### cudnnDestroyFusedOpsVariantParamPack()

This function has been deprecated in cuDNN 9.0.

This function destroys a previously-created descriptor for cudnnFusedOps constant parameters.

```c
cudnnStatus_t cudnnDestroyFusedOpsVariantParamPack(
  cudnnFusedOpsVariantParamPack_t varPack);
```

Parameters

- **`varPack`**：Input. The descriptor that should be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was successfully destroyed.

### cudnnFindConvolutionBackwardDataAlgorithm()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionBackwardData(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionBackwardDataAlgorithm(
    cudnnHandle_t                          handle,
    const cudnnFilterDescriptor_t          wDesc,
    const cudnnTensorDescriptor_t          dyDesc,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnTensorDescriptor_t          dxDesc,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t     *perfResults)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdDataAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionBackwardDataAlgorithmMaxCount().

Note

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.
Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly wDesc, dyDesc, or dxDesc is not allocated properly wDesc, dyDesc, or dxDesc has fewer than 1 dimension Either returnedCount or perfResults is NIL requestedCo…
- handle is not allocated properly
- wDesc, dyDesc, or dxDesc is not allocated properly
- wDesc, dyDesc, or dxDesc has fewer than 1 dimension
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
- **`CUDNN_STATUS_ALLOC_FAILED`**：This function was unable to allocate memory to store sample input, filters, and output.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects The function was unable to deallocate necessary timing objects The function was unable to deallocate sample input, filters, and o…
- The function was unable to allocate necessary timing objects
- The function was unable to deallocate necessary timing objects
- The function was unable to deallocate sample input, filters, and output

### cudnnFindConvolutionBackwardDataAlgorithmEx()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionBackwardData(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionBackwardDataAlgorithmEx(
    cudnnHandle_t                          handle,
    const cudnnFilterDescriptor_t          wDesc,
    const void                            *w,
    const cudnnTensorDescriptor_t          dyDesc,
    const void                            *dy,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnTensorDescriptor_t          dxDesc,
    void                                  *dx,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t     *perfResults,
    void                                  *workSpace,
    size_t                                 workSpaceSizeInBytes)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdDataAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionBackwardDataAlgorithmMaxCount().

Note

This function is host blocking.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the filter descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`dx`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor dxDesc. The content of this tensor will be overwritten with arbitrary values.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A NIL pointer is considered a workSpace of 0 bytes.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly wDesc, dyDesc, or dxDesc is not allocated properly wDesc, dyDesc, or dxDesc has fewer than 1 dimension Either returnedCount or perfResults is NIL requestedCo…
- handle is not allocated properly
- wDesc, dyDesc, or dxDesc is not allocated properly
- wDesc, dyDesc, or dxDesc has fewer than 1 dimension
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects The function was unable to deallocate necessary timing objects The function was unable to deallocate sample input, filters, and o…
- The function was unable to allocate necessary timing objects
- The function was unable to deallocate necessary timing objects
- The function was unable to deallocate sample input, filters, and output

### cudnnFindConvolutionBackwardFilterAlgorithm()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionBackwardFilter(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithm(
    cudnnHandle_t                          handle,
    const cudnnTensorDescriptor_t          xDesc,
    const cudnnTensorDescriptor_t          dyDesc,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnFilterDescriptor_t          dwDesc,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t     *perfResults)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdFilterAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionBackwardFilterAlgorithmMaxCount().

Note

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.
Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly xDesc, dyDesc, or dwDesc are not allocated properly xDesc, dyDesc, or dwDesc has fewer than 1 dimension Either returnedCount or perfResults is NIL requestedC…
- handle is not allocated properly
- xDesc, dyDesc, or dwDesc are not allocated properly
- xDesc, dyDesc, or dwDesc has fewer than 1 dimension
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
CUDNN_STATUS_ALLOC_FAILED This function was unable to allocate memory to store sample input, filters and output.

CUDNN_STATUS_INTERNAL_ERROR At least one of the following conditions are met:

- The function was unable to allocate necessary timing objects.
- The function was unable to deallocate necessary timing objects.
- The function was unable to deallocate sample input, filters, and output.

### cudnnFindConvolutionBackwardFilterAlgorithmEx()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionBackwardFilter(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithmEx(
    cudnnHandle_t                          handle,
    const cudnnTensorDescriptor_t          xDesc,
    const void                            *x,
    const cudnnTensorDescriptor_t          dyDesc,
    const void                            *dy,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnFilterDescriptor_t          dwDesc,
    void                                  *dw,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t   *perfResults,
    void                                  *workSpace,
    size_t                                 workSpaceSizeInBytes)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdFilterAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionBackwardFilterAlgorithmMaxCount().

Note

This function is host blocking.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the filter descriptor xDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter descriptor dwDesc. The content of this tensor will be overwritten with arbitrary values.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A NIL pointer is considered a workSpace of 0 bytes.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly xDesc, dyDesc, or dwDesc are not allocated properly xDesc, dyDesc, or dwDesc has fewer than 1 dimension x, dy, or dw is NIL Either returnedCount or perfResul…
- handle is not allocated properly
- xDesc, dyDesc, or dwDesc are not allocated properly
- xDesc, dyDesc, or dwDesc has fewer than 1 dimension
- x, dy, or dw is NIL
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
CUDNN_STATUS_INTERNAL_ERROR At least one of the following conditions are met:

- The function was unable to allocate necessary timing objects.
- The function was unable to deallocate necessary timing objects.
- The function was unable to deallocate sample input, filters, and output.

### cudnnFindConvolutionForwardAlgorithm()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionForward(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionForwardAlgorithm(
    cudnnHandle_t                      handle,
    const cudnnTensorDescriptor_t      xDesc,
    const cudnnFilterDescriptor_t      wDesc,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t      yDesc,
    const int                          requestedAlgoCount,
    int                               *returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t     *perfResults)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionFwdAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionForwardAlgorithmMaxCount().

Note

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.
Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly xDesc, dyDesc, or dwDesc are not allocated properly xDesc, dyDesc, or dwDesc has fewer than 1 dimension Either returnedCount or perfResults is NIL requestedC…
- handle is not allocated properly
- xDesc, dyDesc, or dwDesc are not allocated properly
- xDesc, dyDesc, or dwDesc has fewer than 1 dimension
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
- **`CUDNN_STATUS_ALLOC_FAILED`**：This function was unable to allocate memory to store sample input, filters, and output.
CUDNN_STATUS_INTERNAL_ERROR At least one of the following conditions are met:

- The function was unable to allocate necessary timing objects.
- The function was unable to deallocate necessary timing objects.
- The function was unable to deallocate sample input, filters, and output.

### cudnnFindConvolutionForwardAlgorithmEx()

This function has been deprecated in cuDNN 9.0.

This function attempts all algorithms available for cudnnConvolutionForward(). It will attempt both the provided convDesc mathType and CUDNN_DEFAULT_MATH (assuming the two differ).

```c
cudnnStatus_t cudnnFindConvolutionForwardAlgorithmEx(
    cudnnHandle_t                      handle,
    const cudnnTensorDescriptor_t      xDesc,
    const void                        *x,
    const cudnnFilterDescriptor_t      wDesc,
    const void                        *w,
    const cudnnConvolutionDescriptor_t convDesc,
    const cudnnTensorDescriptor_t      yDesc,
    void                              *y,
    const int                          requestedAlgoCount,
    int                               *returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t     *perfResults,
    void                              *workSpace,
    size_t                             workSpaceSizeInBytes)
```

Algorithms without the CUDNN_TENSOR_OP_MATH availability will only be tried with CUDNN_DEFAULT_MATH, and returned as such.

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionFwdAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through the API cudnnGetConvolutionForwardAlgorithmMaxCount().

Note

This function is host blocking.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc. The content of this tensor will be overwritten with arbitrary values.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A NIL pointer is considered a workSpace of 0 bytes.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly xDesc, dyDesc, or dwDesc are not allocated properly xDesc, dyDesc, or dwDesc has fewer than 1 dimension x, w, or y is NIL Either returnedCount or perfResults…
- handle is not allocated properly
- xDesc, dyDesc, or dwDesc are not allocated properly
- xDesc, dyDesc, or dwDesc has fewer than 1 dimension
- x, w, or y is NIL
- Either returnedCount or perfResults is NIL
- requestedCount is less than 1
CUDNN_STATUS_INTERNAL_ERROR At least one of the following conditions are met:

- The function was unable to allocate necessary timing objects.
- The function was unable to deallocate necessary timing objects.
- The function was unable to deallocate sample input, filters, and output.

### cudnnFusedOpsExecute()

This function executes the sequence of cudnnFusedOps operations.

```c
cudnnStatus_t cudnnFusedOpsExecute(
  cudnnHandle_t handle,
  const cudnnFusedOpsPlan_t plan,
  cudnnFusedOpsVariantParamPack_t varPack);
```

Parameters

- **`handle`**：Input. Pointer to the cuDNN library context.
- **`plan`**：Input. Pointer to a previously-created and initialized plan descriptor.
- **`varPack`**：Input. Pointer to the descriptor to the variant parameters pack.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If the type of cudnnFusedOps_t in the plan descriptor is unsupported.

### cudnnGetConvolution2dDescriptor()

This function has been deprecated in cuDNN 9.0.

This function queries a previously initialized 2D convolution descriptor object.

```c
cudnnStatus_t cudnnGetConvolution2dDescriptor(
    const cudnnConvolutionDescriptor_t  convDesc,
    int                                *pad_h,
    int                                *pad_w,
    int                                *u,
    int                                *v,
    int                                *dilation_h,
    int                                *dilation_w,
    cudnnConvolutionMode_t             *mode,
    cudnnDataType_t                    *computeType)
```

Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`pad_h`**：Output. Zero-padding height: number of rows of zeros implicitly concatenated onto the top and onto the bottom of input images.
- **`pad_w`**：Output. Zero-padding width: number of columns of zeros implicitly concatenated onto the left and onto the right of input images.
- **`u`**：Output. Vertical filter stride.
- **`v`**：Output. Horizontal filter stride.
- **`dilation_h`**：Output. Filter height dilation.
- **`dilation_w`**：Output. Filter width dilation.
- **`mode`**：Output. Convolution mode.
- **`computeType`**：Output. Compute precision.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter convDesc is NIL.

### cudnnGetConvolution2dForwardOutputDim()

This function has been deprecated in cuDNN 9.0.

This function returns the dimensions of the resulting 4D tensor of a 2D convolution, given the convolution descriptor, the input tensor descriptor and the filter descriptor. This function can help to set up the output tensor and allocate the proper amount of memory prior to launching the actual convolution.

```c
cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnTensorDescriptor_t       inputTensorDesc,
    const cudnnFilterDescriptor_t       filterDesc,
    int                                *n,
    int                                *c,
    int                                *h,
    int                                *w)
```

Each dimension h and w of the output images is computed as follows:

```c
outputDim = 1 + ( inputDim + 2*pad - (((filterDim-1)*dilation)+1) )/convolutionStride;
```

Note

The dimensions provided by this routine must be strictly respected when calling cudnnConvolutionForward() or cudnnConvolutionBackwardBias(). Providing a smaller or larger output tensor is not supported by the convolution routines.

Parameters

- **`convDesc`**：Input. Handle to a previously created convolution descriptor.
- **`inputTensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`n`**：Output. Number of output images.
- **`c`**：Output. Number of output feature maps per image.
- **`h`**：Output. Height of each output feature map.
- **`w`**：Output. Width of each output feature map.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：One or more of the descriptors has not been created correctly or there is a mismatch between the feature maps of inputTensorDesc and filterDesc.
- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

---
上一篇：[[cuDNN940-API-Ch04-CnnLibrary]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch04-CnnLibrary-P3]]
