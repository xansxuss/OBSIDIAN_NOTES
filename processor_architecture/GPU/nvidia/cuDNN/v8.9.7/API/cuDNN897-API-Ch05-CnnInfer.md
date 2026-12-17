---
title: cuDNN 8.9.7 API Reference Ch05 - cudnn_cnn_infer.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 5 章：cudnn_cnn_infer.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 5 章 cudnn_cnn_infer.so Library

> 官方章節：5. cudnn_cnn_infer.so Library

- `cudnn_cnn_infer.so`：卷積前向、融合卷積（ConvBiasAct）、演算法查詢與 workspace 大小估算。

## 官方內容（節錄）
For the backend data and descriptor types, refer to the cuDNN Backend API section.

## 5.1. Data Type References

### 5.1.1. Pointer To Opaque Struct Types

#### 5.1.1.1. cudnnConvolutionDescriptor_t

### 5.1.2. Struct Types

#### 5.1.2.1. cudnnConvolutionBwdDataAlgoPerf_t

##### Data Members

- **`cudnnConvolutionBwdDataAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionBackwardData(), this status will represent that error. Otherwise, this status will be the return st…
- **`float time`**：The execution time of cudnnConvolutionBackwardData() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

#### 5.1.2.2. cudnnConvolutionFwdAlgoPerf_t

##### Data Members

- **`cudnnConvolutionFwdAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionForward(), this status will represent that error. Otherwise, this status will be the return status…
- **`float time`**：The execution time of cudnnConvolutionForward() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

### 5.1.3. Enumeration Types

#### 5.1.3.1. cudnnConvolutionBwdDataAlgo_t

##### Values

- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_0`**：This algorithm expresses the convolution as a sum of matrix products without actually explicitly forming the matrix that holds the input tensor data. The sum is done using the atom…
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_1`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT`**：This algorithm uses a Fast-Fourier Transform approach to compute the convolution. A significant memory workspace is needed to store intermediate results. The results are determinis…
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach but splits the inputs into tiles. A significant memory workspace is needed to store intermediate results but less than CUDNN…
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD`**：This algorithm uses the Winograd Transform approach to compute the convolution. A reasonably sized workspace is needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results. The results are deterministic.

#### 5.1.3.2. cudnnConvolutionBwdFilterAlgo_t

##### Values

- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0`**：This algorithm expresses the convolution as a sum of matrix products without actually explicitly forming the matrix that holds the input tensor data. The sum is done using the atom…
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution. A significant workspace is needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3`**：This algorithm is similar to CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 but uses some small workspace to precompute some indices. The results are also non-deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution but splits the input tensor into tiles. A significant workspace may be needed to store intermedia…

#### 5.1.3.3. cudnnConvolutionFwdAlgo_t

##### Values

- **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data.
- **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM`**：This algorithm expresses convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data, but still needs some memory workspace to p…
- **`CUDNN_CONVOLUTION_FWD_ALGO_GEMM`**：This algorithm expresses the convolution as an explicit matrix product. A significant memory workspace is needed to store the matrix that holds the input tensor data.
- **`CUDNN_CONVOLUTION_FWD_ALGO_DIRECT`**：This algorithm expresses the convolution as a direct convolution (for example, without implicitly or explicitly doing a matrix multiplication).
- **`CUDNN_CONVOLUTION_FWD_ALGO_FFT`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution. A significant memory workspace is needed to store intermediate results.
- **`CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach but splits the inputs into tiles. A significant memory workspace is needed to store intermediate results but less than CUDNN…
- **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD`**：This algorithm uses the Winograd Transform approach to compute the convolution. A reasonably sized workspace is needed to store intermediate results.
- **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results.

#### 5.1.3.4. cudnnConvolutionMode_t

##### Values

- **`CUDNN_CONVOLUTION`**：In this mode, a convolution operation will be done when applying the filter to the images.
- **`CUDNN_CROSS_CORRELATION`**：In this mode, a cross-correlation operation will be done when applying the filter to the images.

#### 5.1.3.5. cudnnReorderType_t

```c
typedef enum {
	CUDNN_DEFAULT_REORDER = 0,
	CUDNN_NO_REORDER      = 1,
	} cudnnReorderType_t;		
```

## 5.2. API Functions

### 5.2.1. cudnnCnnInferVersionCheck()

```c
cudnnStatus_t cudnnCnnInferVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version is consistent with other sub-libraries.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of CnnInfer is not consistent with other sub-libraries. Users should check the installation and make sure all sub-component versions are consistent.

### 5.2.2. cudnnConvolutionBackwardData()

```c
cudnnStatus_t cudnnConvolutionBackwardData(
    cudnnHandle_t                       handle,
    const void                         *alpha,
    const cudnnFilterDescriptor_t       wDesc,
    const void                         *w,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                         *dy,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionBwdDataAlgo_t       algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *beta,
    const cudnnTensorDescriptor_t       dxDesc,
    void                               *dx)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the input differential tensor descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which backward data convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionBwdDataAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`dx`**：Input/Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc that carries the result.

#### Supported configurations

| Data Type Configurations | wDesc, dyDesc and dxDesc Data Type | convDesc Data Type |
|---|---|---|
| TRUE_HALF_CONFIG (only supported on architectures with true FP16 support, meaning, compute capability 5.3 and later) | CUDNN_DATA_HALF | CUDNN_DATA_HALF |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |

#### Supported algorithms

The table below shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

- CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 (_ALGO_0)
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 (_ALGO_1)
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT (_FFT)
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING (_FFT_TILING)
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD (_WINOGRAD)
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED (_WINOGRAD_NONFUSED)
- CUDNN_TENSOR_NCHW (_NCHW)
- CUDNN_TENSOR_NHWC (_NHWC)
- CUDNN_TENSOR_NCHW_VECT_C (_NCHW_VECT_C)
| Filter descriptor wDesc: _NHWC (refer to cudnnTensorFormat_t) |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 _ALGO_1 |  | NHWC HWC-packed | NHWC HWC-packed | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG |  |

| Filter descriptor wDesc: _NCHW. |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 | No | NCHW CHW-packed | All except _NCHW_VECT_C. | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | NCHW CHW-packed | All except _NCHW_VECT_C. | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT | Yes | NCHW CHW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 dxDesc feature map height + 2 * convDesc zero-padding… |
| _FFT_TILING | Yes | NCHW CHW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG DOUBLE_CONFIG is also supported when the task can be handled by 1D FFT, meaning, one of the filter… | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 When neither of wDesc filter dimension is 1, the filte… |
| _WINOGRAD | Yes | NCHW CHW-packed | All except _NCHW_VECT_C. | PSEUDO_HALF_CONFIGFLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |
| _WINOGRAD_NONFUSED | Yes | NCHW CHW-packed | All except _NCHW_VECT_C. | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |

| Filter descriptor wDesc: _NCHW. |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 | Yes | NCDHW CDHW-packed | All except _NCDHW_VECT_C. | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | NCDHW CDHW-packed | NCDHW CDHW-packed | TRUE_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG PSEUDO_HALF_CONFIG FLOAT_CONFIGDOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT_TILING | Yes | NCDHW CDHW-packed | NCDHW DHW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 wDesc filter height must equal 16 or less wDesc filter… |

| Filter descriptor wDesc: _NHWC |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name (3D Convolutions) | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_1 | Yes | NDHWC DHWC-packed | NDHWC DHWC-packed | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PESUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, dyDesc, wDesc, convDesc, dxDesc, dy, w, dx, alpha, and beta wDesc and dyDesc have a…
- dyDesc spatial sizes do not match with the expected size as determined by cudnnGetConvolutionNdForwardOutputDim
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: dyDesc or dxDesc have a negative tensor striding dyDesc, wDesc or dxDesc has a number of dimensions that is not 4 or 5 The chosen…
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture binding of texture object creation associated with the filter data or the input differential tensor data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 5.2.3. cudnnConvolutionBiasActivationForward()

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

Only the CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_​PRECOMP_GEMM algo is enabled with CUDNN_ACTIVATION_IDENTITY. In other words, in the cudnnActivationDescriptor_t structure of the input activationDesc, if the mode of the cudnnActivationMode_t field is set to the enum value CUDNN_ACTIVATION_IDENTITY, then…

Device pointer z and y may be pointing to the same buffer, however, x cannot point to the same buffer as z or y.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha1, alpha2`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result of convolution with z and bias as follows: y = act ( alpha1 * conv(x) + alpha2 * z + bias )…
```c
y = act ( alpha1 * conv(x) + alpha2 * z + bias )
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionFwdAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`zDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`z`**：Input. Data pointer to GPU memory associated with the tensor descriptor zDesc.
- **`biasDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`bias`**：Input. Data pointer to GPU memory associated with the tensor descriptor biasDesc.
- **`activationDesc`**：Input. Handle to a previously initialized activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc that carries the result of the convolution.
For the convolution step, this function supports the specific combinations of data types for xDesc, wDesc, convDesc, and yDesc as listed in the documentation of cudnnConvolutionForward(). The following table specifies the supported combinations of data types for x, y, z, bias, and alpha1/alpha2.

| x | w | convDesc | y and z | bias | alpha1/alpha2 |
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

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, zDesc, biasDesc, activationDesc, xData, wData, yData…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples of non-supported configurations are as follows: The mode of activationDesc is not CUDNN_ACTIVATION_RELU or C…
- zDesc and destDesc do not match.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 5.2.4. cudnnConvolutionForward()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionFwdAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc that carries the result of the convolution.

#### Supported configurations

This function supports the following combinations of data types for xDesc, wDesc, convDesc, and yDesc.

| Data Type Configurations | xDesc and wDesc | convDesc | yDesc |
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

#### Supported algorithms

The table below shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

- CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM (_IMPLICIT_GEMM)
- CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM (_IMPLICIT_PRECOMP_GEMM)
- CUDNN_CONVOLUTION_FWD_ALGO_GEMM (_GEMM)
- CUDNN_CONVOLUTION_FWD_ALGO_DIRECT (_DIRECT)
- CUDNN_CONVOLUTION_FWD_ALGO_FFT (_FFT)
- CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING (_FFT_TILING)
- CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD (_WINOGRAD)
- CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED (_WINOGRAD_NONFUSED)
- CUDNN_TENSOR_NCHW (_NCHW)
- CUDNN_TENSOR_NHWC (_NHWC)
- CUDNN_TENSOR_NCHW_VECT_C (_NCHW_VECT_C)
| Filter descriptor wDesc: _NCHW (refer to cudnnTensorFormat_t) convDesc Group count support: Greater than 0, for all algos. |  |  |  |  |
|---|---|---|---|---|
| Algo Name | Tensor Formats Supported for xDesc | Tensor Formats Supported for yDesc | Data Type Configurations Supported | Important |
| _IMPLICIT_GEMM | All except _NCHW_VECT_C. | All except _NCHW_VECT_C. | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions |
| _IMPLICIT_PRECOMP_GEMM | All except _NCHW_VECT_C. | All except _NCHW_VECT_C. | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions |
| _GEMM | All except _NCHW_VECT_C. | All except _NCHW_VECT_C. | PSEUDO_HALF_CONFIGFLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions |
| _FFT | NCHW HW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG | Dilation: 1 for all dimensions xDesc feature map height + 2 * convDesc zero-padding height must equal 256 or less xDesc feature ma… |
| _FFT_TILING | PSEUDO_HALF_CONFIGFLOAT_CONFIG DOUBLE_CONFIG is also supported when the task can be handled by 1D FFT, meaning, one of the filter… | Dilation: 1 for all dimensions When neither of wDesc filter dimension is 1, the filter width and height must not be larger than 32… |  |  |
| _WINOGRAD | All except_NCHW_VECT_C. | All except_NCHW_VECT_C. | PSEUDO_HALF_CONFIGFLOAT_CONFIG | Dilation: 1 for all dimensions convDesc vertical and horizontal filter stride must equal 1 wDesc filter height must be 3 wDesc fil… |
| _WINOGRAD_NONFUSED | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc vertical and horizontal filter stride must equal 1 wDesc filter (height, width) must be (3… |  |  |
| _DIRECT | Currently not implemented in cuDNN. |  |  |  |

| Filter descriptor wDesc: _NCHWCconvDesc Group count support: Greater than 0. |  |  |  |  |
|---|---|---|---|---|
| Algo Name | xDesc | yDesc | Data Type Configurations Supported | Important |
| _IMPLICIT_GEMM_IMPLICIT_PRECOMP_GEMM | _NCHW_VECT_C | _NCHW_VECT_C | INT8x4_CONFIG UINT8x4_CONFIG | Dilation: 1 for all dimensions |
| _IMPLICIT_PRECOMP_GEMM | _NCHW_VECT_C | _NCHW_VECT_C | INT8x32_CONFIG | Dilation: 1 for all dimensions Requires compute capability 7.2 or above. |

| Filter descriptor wDesc: _NHWCconvDesc Group count support: Greater than 0. |  |  |  |  |
|---|---|---|---|---|
| Algo Name | xDesc | yDesc | Data Type Configurations Supported | Important |
| _IMPLICIT_GEMM_IMPLICIT_PRECOMP_GEMM | NHWC fully-packed | NHWC fully-packed | INT8_CONFIGINT8_EXT_CONFIG UINT8_CONFIG UINT8_EXT_CONFIG | Dilation: 1 for all dimensions Input and output feature maps must be a multiple of 4. Output features maps can be non-multiple in… |
| _IMPLICIT_GEMM _IMPLICIT_PRECOMP_GEMM | NHWC HWC-packed. | NHWC HWC-packed. NCHW CHW-packed | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG |  |

| Filter descriptor wDesc: _NCHWconvDesc Group count support: Greater than 0, for all algos. |  |  |  |  |
|---|---|---|---|---|
| Algo Name | xDesc | yDesc | Data Type Configurations Supported | Important |
| _IMPLICIT_GEMM | All except _NCHW_VECT_C. | All except _NCHW_VECT_C. | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions |
| _IMPLICIT_PRECOMP_GEMM | Dilation: Greater than 0 for all dimensions |  |  |  |
| _FFT_TILING | NCDHW DHW-packed | NCDHW DHW-packed | Dilation: 1 for all dimensions wDesc filter height must equal 16 or less wDesc filter width must equal 16 or less wDesc filter dep… |  |

| Filter descriptor wDesc: _NHWCconvDesc Group count support: Greater than 0, for all algos. |  |  |  |  |
|---|---|---|---|---|
| Algo Name | xDesc | yDesc | Data Type Configurations Supported | Important |
| _IMPLICIT_PRECOMP_GEMM | NDHWC DHWC-packed | NDHWC DHWC-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: Greater than 0 for all dimensions |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, wDesc, convDesc, yDesc, xData, w, yData, alpha, and beta xDesc and yDesc hav…
- yDesc or wDesc indicate an output channel count that isn't a multiple of group count (if group count has been set in convDesc).
- xDesc, wDesc, and yDesc have a non-matching data type
- For some spatial dimension, wDesc has a spatial size that is larger than the input spatial size (including zero-padding size)
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: xDesc or yDesc have negative tensor striding xDesc, wDesc, or yDesc has a number of dimensions that is not 4 or 5 yDesc spatial si…
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture object creation associated with the filter data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 5.2.5. cudnnCreateConvolutionDescriptor()

```c
cudnnStatus_t cudnnCreateConvolutionDescriptor(
    cudnnConvolutionDescriptor_t *convDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 5.2.6. cudnnDestroyConvolutionDescriptor()

```c
cudnnStatus_t cudnnDestroyConvolutionDescriptor(
    cudnnConvolutionDescriptor_t convDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### 5.2.7. cudnnFindConvolutionBackwardDataAlgorithm()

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

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdDataAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried thro…

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. wDesc, dyDesc, or dxDesc is not allocated properly. wDesc, dyDesc, or dxDesc has fewer than 1 di…
- **`CUDNN_STATUS_ALLOC_FAILED`**：This function was unable to allocate memory to store sample input, filters and output.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 5.2.8. cudnnFindConvolutionBackwardDataAlgorithmEx()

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

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdDataAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried thro…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the filter descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`dxDesc`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor dxDesc. The content of this tensor will be overwritten with arbitrary values.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A nil pointer is considere…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. wDesc, dyDesc, or dxDesc is not allocated properly. wDesc, dyDesc, or dxDesc has fewer than 1 di…
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 5.2.9. cudnnFindConvolutionForwardAlgorithm()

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

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionFwdAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through…

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. xDesc, wDesc, or yDesc are not allocated properly. xDesc, wDesc, or yDesc has fewer than 1 dimen…
- **`CUDNN_STATUS_ALLOC_FAILED`**：This function was unable to allocate memory to store sample input, filters and output.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 5.2.10. cudnnFindConvolutionForwardAlgorithmEx()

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

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionFwdAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried through…

#### Parameters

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
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A nil pointer is considere…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. xDesc, wDesc, or yDesc are not allocated properly. xDesc, wDesc, or yDesc has fewer than 1 dimen…
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 5.2.11. cudnnGetConvolution2dDescriptor()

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

#### Parameters

- **`convDesc`**：Input. Handle to a previously created convolution descriptor.
- **`pad_h`**：Output. Zero-padding height: number of rows of zeros implicitly concatenated onto the top and onto the bottom of input images.
- **`pad_w`**：Output. Zero-padding width: number of columns of zeros implicitly concatenated onto the left and onto the right of input images.
- **`u`**：Output. Vertical filter stride.
- **`v`**：Output. Horizontal filter stride.
- **`dilation_h`**：Output. Filter height dilation.
- **`dilation_w`**：Output. Filter width dilation.
- **`mode`**：Output. Convolution mode.
- **`computeType`**：Output. Compute precision.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter convDesc is NIL.

### 5.2.12. cudnnGetConvolution2dForwardOutputDim()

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

#### Parameters

- **`convDesc`**：Input. Handle to a previously created convolution descriptor.
- **`inputTensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`n`**：Output. Number of output images.
- **`c`**：Output. Number of output feature maps per image.
- **`h`**：Output. Height of each output feature map.
- **`w`**：Output. Width of each output feature map.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：One or more of the descriptors has not been created correctly or there is a mismatch between the feature maps of inputTensorDesc and filterDesc.
- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### 5.2.13. cudnnGetConvolutionBackwardDataAlgorithmMaxCount()

```c
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithmMaxCount(
    cudnnHandle_t       handle,
    int                 *count)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum number of algorithms.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### 5.2.14. cudnnGetConvolutionBackwardDataAlgorithm_v7()

```c
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithm_v7(
    cudnnHandle_t                          handle,
    const cudnnFilterDescriptor_t          wDesc,
    const cudnnTensorDescriptor_t          dyDesc,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnTensorDescriptor_t          dxDesc,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdDataAlgoPerf_t     *perfResults)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, wDesc, dyDesc, convDesc, dxDesc, perfResults, or returnedAlgoCount is NULL. The numbers of feature m…

### 5.2.15. cudnnGetConvolutionBackwardDataWorkspaceSize()

```c
cudnnStatus_t cudnnGetConvolutionBackwardDataWorkspaceSize(
    cudnnHandle_t                       handle,
    const cudnnFilterDescriptor_t       wDesc,
    const cudnnTensorDescriptor_t       dyDesc,
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnTensorDescriptor_t       dxDesc,
    cudnnConvolutionBwdDataAlgo_t       algo,
    size_t                             *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The numbers of feature maps of the input tensor and output tensor differ. The dataType of the two tensor descriptors or the filter…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor and convolution descriptor is not supported for the specified algorithm.

### 5.2.16. cudnnGetConvolutionForwardAlgorithmMaxCount()

```c
cudnnStatus_t cudnnGetConvolutionForwardAlgorithmMaxCount(
    cudnnHandle_t   handle,
    int             *count)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum number of algorithms.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### 5.2.17. cudnnGetConvolutionForwardAlgorithm_v7()

```c
cudnnStatus_t cudnnGetConvolutionForwardAlgorithm_v7(
    cudnnHandle_t                       handle,
    const cudnnTensorDescriptor_t       xDesc,
    const cudnnFilterDescriptor_t       wDesc,
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnTensorDescriptor_t       yDesc,
    const int                           requestedAlgoCount,
    int                                *returnedAlgoCount,
    cudnnConvolutionFwdAlgoPerf_t      *perfResults)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized convolution filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, wDesc, convDesc, yDesc, perfResults, or returnedAlgoCount is NULL. Either yDesc or wDesc have…

### 5.2.18. cudnnGetConvolutionForwardWorkspaceSize()

```c
cudnnStatus_t cudnnGetConvolutionForwardWorkspaceSize(
    cudnnHandle_t   handle,
    const   cudnnTensorDescriptor_t         xDesc,
    const   cudnnFilterDescriptor_t         wDesc,
    const   cudnnConvolutionDescriptor_t    convDesc,
    const   cudnnTensorDescriptor_t         yDesc,
    cudnnConvolutionFwdAlgo_t               algo,
    size_t                                 *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized x tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized y tensor descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, wDesc, convDesc, or yDesc is NULL. The tensor yDesc or wDesc are not of the same dimension as…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor and convolution descriptor is not supported for the specified algorithm.

### 5.2.19. cudnnGetConvolutionGroupCount()

```c
cudnnStatus_t cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t    convDesc,
    int                            *groupCount)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The group count was returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### 5.2.20. cudnnGetConvolutionMathType()

```c
cudnnStatus_t cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t    convDesc,
    cudnnMathType_t                *mathType)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The math type was returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### 5.2.21. cudnnGetConvolutionNdDescriptor()

```c
cudnnStatus_t cudnnGetConvolutionNdDescriptor(
    const cudnnConvolutionDescriptor_t  convDesc,
    int                                 arrayLengthRequested,
    int                                *arrayLength,
    int                                 padA[],
    int                                 filterStrideA[],
    int                                 dilationA[],
    cudnnConvolutionMode_t             *mode,
    cudnnDataType_t                    *dataType)
```

#### Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`arrayLengthRequested`**：Input. Dimension of the expected convolution descriptor. It is also the minimum size of the arrays padA, filterStrideA, and dilationA in order to be able to hold the results.
- **`arrayLength`**：Output. Actual dimension of the convolution descriptor.
- **`padA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the padding parameters from the provided convolution descriptor.
- **`filterStrideA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the filter stride from the provided convolution descriptor.
- **`dilationA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the dilation parameters from the provided convolution descriptor.
- **`mode`**：Output. Convolution mode of the provided descriptor.
- **`datatype`**：Output. Datatype of the provided descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. The arrayLengthRequest is negative.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The arrayLengthRequested is greater than CUDNN_DIM_MAX-2.

### 5.2.22. cudnnGetConvolutionNdForwardOutputDim()

```c
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnTensorDescriptor_t       inputTensorDesc,
    const cudnnFilterDescriptor_t       filterDesc,
    int                                 nbDims,
    int                                 tensorOuputDimA[])
```

```c
    outputDim = 1 + ( inputDim + 2*pad - (((filterDim-1)*dilation)+1) )/convolutionStride;
    
```

#### Parameters

- **`convDesc`**：Input. Handle to a previously created convolution descriptor.
- **`inputTensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`nbDims`**：Input. Dimension of the output tensor.
- **`tensorOuputDimA`**：Output. Array of dimensions nbDims that contains on exit of this routine the sizes of the output tensor.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters convDesc, inputTensorDesc, and filterDesc is nil. The dimension of the filter descriptor filterDesc is diffe…
- **`CUDNN_STATUS_SUCCESS`**：The routine exited successfully.

### 5.2.23. cudnnGetConvolutionReorderType()

```c
cudnnStatus_t cudnnGetConvolutionReorderType(
	cudnnConvolutionDescriptor_t convDesc,
	cudnnReorderType_t *reorderType);		
```

#### Parameters

- **`convDesc`**：Input. The convolution descriptor from which the reorder type should be retrieved.
- **`reorderType`**：Output. The retrieved reorder type. For more information, refer to cudnnReorderType_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：One of the inputs to this function is not valid.
- **`CUDNN_STATUS_SUCCESS`**：The reorder type is retrieved successfully.

### 5.2.24. cudnnGetFoldedConvBackwardDataDescriptors()

```c
cudnnStatus_t
cudnnGetFoldedConvBackwardDataDescriptors(const cudnnHandle_t handle,
                                          const cudnnFilterDescriptor_t filterDesc,
                                          const cudnnTensorDescriptor_t diffDesc,
                                          const cudnnConvolutionDescriptor_t convDesc,
                                          const cudnnTensorDescriptor_t gradDesc,
                                          const cudnnTensorFormat_t transformFormat,
                                          cudnnFilterDescriptor_t foldedFilterDesc,
                                          cudnnTensorDescriptor_t paddedDiffDesc,
                                          cudnnConvolutionDescriptor_t foldedConvDesc,
                                          cudnnTensorDescriptor_t foldedGradDesc,
                                          cudnnTensorTransformDescriptor_t filterFoldTransDesc,
                                          cudnnTensorTransformDescriptor_t diffPadTransDesc,
                                          cudnnTensorTransformDescriptor_t gradFoldTransDesc,
                                          cudnnTensorTransformDescriptor_t gradUnfoldTransDesc) ;
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`filterDesc`**：Input. Filter descriptor before folding.
- **`diffDesc`**：Input. Diff descriptor before folding.
- **`convDesc`**：Input. Convolution descriptor before folding.
- **`gradDesc`**：Input. Gradient descriptor before folding.
- **`transformFormat`**：Input. Transform format for folding.
- **`foldedFilterDesc`**：Output. Folded filter descriptor.
- **`paddedDiffDesc`**：Output. Padded Diff descriptor.
- **`foldedConvDesc`**：Output. Folded convolution descriptor.
- **`foldedGradDesc`**：Output. Folded gradient descriptor.
- **`filterFoldTransDesc`**：Output. Folding transform descriptor for filter.
- **`diffPadTransDesc`**：Output. Folding transform descriptor for Desc.
- **`gradFoldTransDesc`**：Output. Folding transform descriptor for gradient.
- **`gradUnfoldTransDesc`**：Output. Unfolding transform descriptor for folded gradient.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：Folded descriptors were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If any of the input parameters is NULL or if the input tensor has more than 4 dimensions.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Computing the folded descriptors failed.

### 5.2.25. cudnnIm2Col()

```c
cudnnStatus_t cudnnIm2Col(
    cudnnHandle_t                   handle,
    cudnnTensorDescriptor_t         srcDesc,
    const void                      *srcData,
    cudnnFilterDescriptor_t         filterDesc,   
    cudnnConvolutionDescriptor_t    convDesc,
    void                            *colBuffer)
```

- batch_size is srcDesc first dimension
- y_height/y_width are computed from cudnnGetConvolutionNdForwardOutputDim()
- input_channels is srcDesc second dimension (when in NCHW layout)
- filter_height/filter_width are wDesc third and fourth dimension
The A matrix is stored in format HW fully-packed in GPU memory.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`srcDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`srcData`**：Input. Data pointer to GPU memory associated with the input tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Handle to a previously initialized convolution descriptor.
- **`colBuffer`**：Output. Data pointer to GPU memory storing the output matrix.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：srcData or colBuffer is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Any of srcDesc, filterDesc, convDesc has dataType of CUDNN_DATA_INT8, CUDNN_DATA_INT8x4, CUDNN_DATA_INT8 or CUDNN_DATA_INT8x4convDesc has groupCount larger than 1.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The CUDA kernel execution was unsuccessful.
- **`CUDNN_STATUS_SUCCESS`**：The output data array is successfully generated.

### 5.2.26. cudnnReorderFilterAndBias()

```c
cudnnStatus_t cudnnReorderFilterAndBias(
	cudnnHandle_t handle,
	const cudnnFilterDescriptor_t filterDesc,
	cudnnReorderType_t reorderType,
	const void *filterData,
	void *reorderedFilterData,
	int reorderBias,
	const void *biasData,
	void *reorderedBiasData);		
```

Filter and bias tensors with data type CUDNN_DATA_INT8x32 (also implying tensor format CUDNN_TENSOR_NCHW_VECT_C) requires permutation of output channel axes in order to take advantage of the Tensor Core IMMA instruction. This is done in every cudnnConvolutionForward() and cudnnConvolutionBiasActivat…

For example, convolutions in a neural network of multiple layers can require reordering of kernels at every layer, which can take up a significant fraction of the total inference time. Using this function, the reordering can be done one time on the filter and bias data. This is followed by the convo…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`filterDesc`**：Input. Descriptor for the kernel dataset.
- **`reorderType`**：Input. Setting to either perform reordering or not. For more information, refer to cudnnReorderType_t.
- **`filterData`**：Input. Pointer to the filter (kernel) data location in the device memory.
- **`reorderedFilterData`**：Output. Pointer to the location in the device memory where the reordered filter data will be written to, by this function. This tensor has the same dimensions as filterData.
- **`reorderBias`**：Input. If > 0, then reorders the bias data also. If <= 0 then does not perform reordering operations on the bias data.
- **`biasData`**：Input. Pointer to the bias data location in the device memory.
- **`reorderedBiasData`**：Output. Pointer to the location in the device memory where the reordered bias data will be written to, by this function. This tensor has the same dimensions as biasData.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：Reordering was successful.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Either the reordering of the filter data or of the bias data failed.
- **`CUDNN_STATUS_BAD_PARAM`**：The handle, filter descriptor, filter data, or reordered data is NULL. Or, if the bias reordering is requested (reorderBias > 0), the bias data or reordered bias data is NULL. This…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Filter descriptor data type is not CUDNN_DATA_INT8x32; the filter descriptor tensor is not in a vectorized layout (CUDNN_TENSOR_NCHW_VECT_C).

### 5.2.27. cudnnSetConvolution2dDescriptor()

```c
cudnnStatus_t cudnnSetConvolution2dDescriptor(
    cudnnConvolutionDescriptor_t    convDesc,
    int                             pad_h,
    int                             pad_w,
    int                             u,
    int                             v,
    int                             dilation_h,
    int                             dilation_w,
    cudnnConvolutionMode_t          mode,
    cudnnDataType_t                 computeType)
```

#### Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`pad_h`**：Input. Zero-padding height: number of rows of zeros implicitly concatenated onto the top and onto the bottom of input images.
- **`pad_w`**：Input. Zero-padding width: number of columns of zeros implicitly concatenated onto the left and onto the right of input images.
- **`u`**：Input. Vertical filter stride.
- **`v`**：Input. Horizontal filter stride.
- **`dilation_h`**：Input. Filter height dilation.
- **`dilation_w`**：Input. Filter width dilation.
- **`mode`**：Input. Selects between CUDNN_CONVOLUTION and CUDNN_CROSS_CORRELATION.
- **`computeType`**：Input. Compute precision.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. One of the parameters pad_h, pad_w is strictly negative. One of the parameters u, v is negative or…

### 5.2.28. cudnnSetConvolutionGroupCount()

```c
cudnnStatus_t cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t    convDesc,
    int                             groupCount)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The group count was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### 5.2.29. cudnnSetConvolutionMathType()

```c
cudnnStatus_t cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t    convDesc,
    cudnnMathType_t                 mathType)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The math type was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either an invalid convolution descriptor was provided or an invalid math type was specified.

### 5.2.30. cudnnSetConvolutionNdDescriptor()

```c
cudnnStatus_t cudnnSetConvolutionNdDescriptor(
    cudnnConvolutionDescriptor_t    convDesc,
    int                             arrayLength,
    const int                       padA[],
    const int                       filterStrideA[],
    const int                       dilationA[],
    cudnnConvolutionMode_t          mode,
    cudnnDataType_t                 dataType)
```

#### Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`arrayLength`**：Input. Dimension of the convolution.
- **`padA`**：Input. Array of dimension arrayLength containing the zero-padding size for each dimension. For every dimension, the padding represents the number of extra zeros implicitly concaten…
- **`filterStrideA`**：Input. Array of dimension arrayLength containing the filter stride for each dimension. For every dimension, the filter stride represents the number of elements to slide to reach th…
- **`dilationA`**：Input. Array of dimension arrayLength containing the dilation factor for each dimension.
- **`mode`**：Input. Selects between CUDNN_CONVOLUTION and CUDNN_CROSS_CORRELATION.
- **`datatype`**：Input. Selects the data type in which the computation will be done. Note:CUDNN_DATA_HALF in cudnnSetConvolutionNdDescriptor() with HALF_CONVOLUTION_BWD_FILTER is not recommended as…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. The arrayLengthRequest is negative. The enumerant mode has an invalid value. The enumerant datatyp…
- One of the elements of dilationA is negative or zero.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: The arrayLengthRequest is greater than CUDNN_DIM_MAX.

### 5.2.31. cudnnSetConvolutionReorderType()

```c
cudnnStatus_t cudnnSetConvolutionReorderType(
	cudnnConvolutionDescriptor_t convDesc, 
	cudnnReorderType_t reorderType);		
```

#### Parameters

- **`convDesc`**：Input. The convolution descriptor for which the reorder type should be set.
- **`reorderType`**：Input. Set the reorder type to this value. For more information, refer to cudnnReorderType_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：The reorder type supplied is not supported.
- **`CUDNN_STATUS_SUCCESS`**：Reorder type is set successfully.

---
上一章：[[cuDNN897-API-Ch04-OpsTrain]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch06-CnnTrain]]
