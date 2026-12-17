---
title: cuDNN 8.9.7 API Reference Ch03 - cudnn_ops_infer.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 3 章：cudnn_ops_infer.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 3 章 cudnn_ops_infer.so Library

> 官方章節：3. cudnn_ops_infer.so Library

- `cudnn_ops_infer.so`：資料型別（opaque struct、enum）與 API 函式（handle 管理、tensor／filter／pooling／activation／softmax／LRN／dropout／batchnorm 推論等）。

## 官方內容（節錄）

## 3.1. Data Type References

### 3.1.1. Pointer To Opaque Struct Types

#### 3.1.1.1. cudnnActivationDescriptor_t

#### 3.1.1.2. cudnnCTCLossDescriptor_t

#### 3.1.1.3. cudnnDropoutDescriptor_t

#### 3.1.1.4. cudnnFilterDescriptor_t

#### 3.1.1.5. cudnnHandle_t

#### 3.1.1.6. cudnnLRNDescriptor_t

#### 3.1.1.7. cudnnOpTensorDescriptor_t

#### 3.1.1.8. cudnnPoolingDescriptor_t

#### 3.1.1.9. cudnnReduceTensorDescriptor_t

#### 3.1.1.10. cudnnSpatialTransformerDescriptor_t

#### 3.1.1.11. cudnnTensorDescriptor_t

#### 3.1.1.12. cudnnTensorTransformDescriptor_t

### 3.1.2. Enumeration Types

#### 3.1.2.1. cudnnActivationMode_t

##### Values

- **`CUDNN_ACTIVATION_SIGMOID`**：Selects the sigmoid function.
- **`CUDNN_ACTIVATION_RELU`**：Selects the rectified linear function.
- **`CUDNN_ACTIVATION_TANH`**：Selects the hyperbolic tangent function.
- **`CUDNN_ACTIVATION_CLIPPED_RELU`**：Selects the clipped rectified linear function.
- **`CUDNN_ACTIVATION_ELU`**：Selects the exponential linear function.
- **`CUDNN_ACTIVATION_IDENTITY`**：Selects the identity function, intended for bypassing the activation step in cudnnConvolutionBiasActivationForward(). (The cudnnConvolutionBiasActivationForward() function must use…
- **`CUDNN_ACTIVATION_SWISH`**：Selects the swish function.

#### 3.1.2.2. cudnnAlgorithm_t

#### 3.1.2.3. cudnnBatchNormMode_t

##### Values

- **`CUDNN_BATCHNORM_PER_ACTIVATION`**：Normalization is performed per-activation. This mode is intended to be used after the non-convolutional network layers. In this mode, the tensor dimensions of bnBias and bnScale an…
- **`CUDNN_BATCHNORM_SPATIAL`**：Normalization is performed over N+spatial dimensions. This mode is intended for use after convolutional layers (where spatial invariance is desired). In this mode the bnBias and bn…
- **`CUDNN_BATCHNORM_SPATIAL_PERSISTENT`**：This mode is similar to CUDNN_BATCHNORM_SPATIAL but it can be faster for some tasks. An optimized path may be selected for CUDNN_DATA_FLOAT and CUDNN_DATA_HALF types, compute capab…

#### 3.1.2.4. cudnnBatchNormOps_t

##### Values

- **`CUDNN_BATCHNORM_OPS_BN`**：Only batch normalization is performed, per-activation.
- **`CUDNN_BATCHNORM_OPS_BN_ACTIVATION`**：First, the batch normalization is performed, and then the activation is performed.
- **`CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION`**：Performs the batch normalization, then element-wise addition, followed by the activation operation.

#### 3.1.2.5. cudnnCTCLossAlgo_t

##### Values

- **`CUDNN_CTC_LOSS_ALGO_DETERMINISTIC`**：Results are guaranteed to be reproducible.
- **`CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC`**：Results are not guaranteed to be reproducible.

#### 3.1.2.6. cudnnDataType_t

##### Values

- **`CUDNN_DATA_FLOAT`**：The data is a 32-bit single-precision floating-point (float).
- **`CUDNN_DATA_DOUBLE`**：The data is a 64-bit double-precision floating-point (double).
- **`CUDNN_DATA_HALF`**：The data is a 16-bit floating-point.
- **`CUDNN_DATA_INT8`**：The data is an 8-bit signed integer.
- **`CUDNN_DATA_INT32`**：The data is a 32-bit signed integer.
- **`CUDNN_DATA_INT8x4`**：The data is 32-bit elements each composed of 4 8-bit signed integers. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C.
- **`CUDNN_DATA_UINT8`**：The data is an 8-bit unsigned integer.
- **`CUDNN_DATA_UINT8x4`**：The data is 32-bit elements each composed of 4 8-bit unsigned integers. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C.
- **`CUDNN_DATA_INT8x32`**：The data is 32-element vectors, each element being an 8-bit signed integer. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C. Moreover, this data ty…
- **`CUDNN_DATA_BFLOAT16`**：The data is a 16-bit quantity, with 7 mantissa bits, 8 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_INT64`**：The data is a 64-bit signed integer.
- **`CUDNN_DATA_BOOLEAN`**：The data is a boolean (bool). Note that for type CUDNN_TYPE_BOOLEAN, elements are expected to be "packed": that is, one byte contains 8 elements of type CUDNN_TYPE_BOOLEAN. Further…
- **`CUDNN_DATA_FP8_E4M3`**：The data is an 8-bit quantity, with 3 mantissa bits, 4 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_FP8_E5M2`**：The data is an 8-bit quantity, with 2 mantissa bits, 5 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_FAST_FLOAT_FOR_FP8`**：The data type is a higher throughput but lower precision compute type (compared to CUDNN_DATA_FLOAT) used for FP8 tensor core operations

#### 3.1.2.7. cudnnDeterminism_t

##### Values

- **`CUDNN_NON_DETERMINISTIC`**：Results are not guaranteed to be reproducible.
- **`CUDNN_DETERMINISTIC`**：Results are guaranteed to be reproducible.

#### 3.1.2.8. cudnnDivNormMode_t

##### Values

- **`CUDNN_DIVNORM_PRECOMPUTED_MEANS`**：The means tensor data pointer is expected to contain means or other kernel convolution values precomputed by the user. The means pointer can also be NULL, in that case, it's consid…

#### 3.1.2.9. cudnnErrQueryMode_t

##### Values

- **`CUDNN_ERRQUERY_RAWCODE`**：Read the error storage location regardless of the kernel completion status.
- **`CUDNN_ERRQUERY_NONBLOCKING`**：Report if all tasks in the user stream of the cuDNN handle were completed. If that is the case, report the remote kernel error code.
- **`CUDNN_ERRQUERY_BLOCKING`**：Wait for all tasks to complete in the user stream before reporting the remote kernel error code.

#### 3.1.2.10. cudnnFoldingDirection_t

##### Data Member

- **`CUDNN_TRANSFORM_FOLD = 0U`**：Selects folding.
- **`CUDNN_TRANSFORM_UNFOLD = 1U`**：Selects unfolding.

#### 3.1.2.11. cudnnIndicesType_t

##### Values

- **`CUDNN_32BIT_INDICES`**：Compute unsigned int indices.
- **`CUDNN_64BIT_INDICES`**：Compute unsigned long indices.
- **`CUDNN_16BIT_INDICES`**：Compute unsigned short indices.
- **`CUDNN_8BIT_INDICES`**：Compute unsigned char indices.

#### 3.1.2.12. cudnnLRNMode_t

##### Values

- **`CUDNN_LRN_CROSS_CHANNEL_DIM1`**：LRN computation is performed across the tensor's dimension dimA[1].

#### 3.1.2.13. cudnnMathType_t

##### Values

- **`CUDNN_DEFAULT_MATH`**：Tensor Core operations are not used on pre-NVIDIA A100 GPU devices. On A100 GPU architecture devices, Tensor Core TF32 operation is permitted.
- **`CUDNN_TENSOR_OP_MATH`**：The use of Tensor Core operations is permitted but will not actively perform datatype down conversion on tensors in order to utilize Tensor Cores.
- **`CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION`**：The use of Tensor Core operations is permitted and will actively perform datatype down conversion on tensors in order to utilize Tensor Cores.
- **`CUDNN_FMA_MATH`**：Restricted to only kernels that use FMA instructions.
On pre-NVIDIA A100 GPU devices, CUDNN_DEFAULT_MATH and CUDNN_FMA_MATH have the same behavior: Tensor Core kernels will not be selected. With NVIDIA Ampere architecture and CUDA toolkit 11, CUDNN_DEFAULT_MATH permits TF32 Tensor Core operation and CUDNN_FMA_MATH does not. The TF32 behavior for CUDNN_…

#### 3.1.2.14. cudnnNanPropagation_t

##### Values

- **`CUDNN_NOT_PROPAGATE_NAN`**：Nan numbers are not propagated.
- **`CUDNN_PROPAGATE_NAN`**：Nan numbers are propagated.

#### 3.1.2.15. cudnnNormAlgo_t

##### Values

- **`CUDNN_NORM_ALGO_STANDARD`**：Standard normalization is performed.
- **`CUDNN_NORM_ALGO_PERSIST`**：This mode is similar to CUDNN_NORM_ALGO_STANDARD, however it only supports CUDNN_NORM_PER_CHANNEL and can be faster for some tasks. An optimized path may be selected for CUDNN_DATA…

#### 3.1.2.16. cudnnNormMode_t

##### Values

- **`CUDNN_NORM_PER_ACTIVATION`**：Normalization is performed per-activation. This mode is intended to be used after the non-convolutional network layers. In this mode, the tensor dimensions of normBias and normScal…
- **`CUDNN_NORM_PER_CHANNEL`**：Normalization is performed per-channel over N+spatial dimensions. This mode is intended for use after convolutional layers (where spatial invariance is desired). In this mode, the…

#### 3.1.2.17. cudnnNormOps_t

##### Values

- **`CUDNN_NORM_OPS_NORM`**：Only normalization is performed.
- **`CUDNN_NORM_OPS_NORM_ACTIVATION`**：First, the normalization is performed, then the activation is performed.
- **`CUDNN_NORM_OPS_NORM_ADD_ACTIVATION`**：Performs the normalization, then element-wise addition, followed by the activation operation.

#### 3.1.2.18. cudnnOpTensorOp_t

##### Values

- **`CUDNN_OP_TENSOR_ADD`**：The operation to be performed is addition.
- **`CUDNN_OP_TENSOR_MUL`**：The operation to be performed is multiplication.
- **`CUDNN_OP_TENSOR_MIN`**：The operation to be performed is a minimum comparison.
- **`CUDNN_OP_TENSOR_MAX`**：The operation to be performed is a maximum comparison.
- **`CUDNN_OP_TENSOR_SQRT`**：The operation to be performed is square root, performed on only the A tensor.
- **`CUDNN_OP_TENSOR_NOT`**：The operation to be performed is negation, performed on only the A tensor.

#### 3.1.2.19. cudnnPoolingMode_t

##### Values

- **`CUDNN_POOLING_MAX`**：The maximum value inside the pooling window is used.
- **`CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING`**：Values inside the pooling window are averaged. The number of elements used to calculate the average includes spatial locations falling in the padding region.
- **`CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING`**：Values inside the pooling window are averaged. The number of elements used to calculate the average excludes spatial locations falling in the padding region.
- **`CUDNN_POOLING_MAX_DETERMINISTIC`**：The maximum value inside the pooling window is used. The algorithm used is deterministic.

#### 3.1.2.20. cudnnReduceTensorIndices_t

##### Values

- **`CUDNN_REDUCE_TENSOR_NO_INDICES`**：Do not compute indices.
- **`CUDNN_REDUCE_TENSOR_FLATTENED_INDICES`**：Compute indices. The resulting indices are relative, and flattened.

#### 3.1.2.21. cudnnReduceTensorOp_t

##### Values

- **`CUDNN_REDUCE_TENSOR_ADD`**：The operation to be performed is addition.
- **`CUDNN_REDUCE_TENSOR_MUL`**：The operation to be performed is multiplication.
- **`CUDNN_REDUCE_TENSOR_MIN`**：The operation to be performed is a minimum comparison.
- **`CUDNN_REDUCE_TENSOR_MAX`**：The operation to be performed is a maximum comparison.
- **`CUDNN_REDUCE_TENSOR_AMAX`**：The operation to be performed is a maximum comparison of absolute values.
- **`CUDNN_REDUCE_TENSOR_AVG`**：The operation to be performed is averaging.
- **`CUDNN_REDUCE_TENSOR_NORM1`**：The operation to be performed is addition of absolute values.
- **`CUDNN_REDUCE_TENSOR_NORM2`**：The operation to be performed is a square root of the sum of squares.
- **`CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS`**：The operation to be performed is multiplication, not including elements of value zero.

#### 3.1.2.22. cudnnRNNAlgo_t

##### Values

- **`CUDNN_RNN_ALGO_STANDARD`**：Each RNN layer is executed as a sequence of operations. This algorithm is expected to have robust performance across a wide range of network parameters.
- **`CUDNN_RNN_ALGO_PERSIST_STATIC`**：The recurrent parts of the network are executed using a persistent kernel approach. This method is expected to be fast when the first dimension of the input tensor is small (meanin…
- **`CUDNN_RNN_ALGO_PERSIST_DYNAMIC`**：The recurrent parts of the network are executed using a persistent kernel approach. This method is expected to be fast when the first dimension of the input tensor is small (meanin…

#### 3.1.2.23. cudnnSamplerType_t

##### Values

- **`CUDNN_SAMPLER_BILINEAR`**：Selects the bilinear sampler.

#### 3.1.2.24. cudnnSeverity_t

##### Values

- **`CUDNN_SEV_FATAL`**：This value indicates a fatal error emitted by cuDNN.
- **`CUDNN_SEV_ERROR`**：This value indicates a normal error emitted by cuDNN.
- **`CUDNN_SEV_WARNING`**：This value indicates a warning emitted by cuDNN.
- **`CUDNN_SEV_INFO`**：This value indicates a piece of information (for example, API log) emitted by cuDNN.

#### 3.1.2.25. cudnnSoftmaxAlgorithm_t

##### Values

- **`CUDNN_SOFTMAX_FAST`**：This implementation applies the straightforward softmax operation.
- **`CUDNN_SOFTMAX_ACCURATE`**：This implementation scales each point of the softmax input domain by its maximum value to avoid potential floating point overflows in the softmax evaluation.
- **`CUDNN_SOFTMAX_LOG`**：This entry performs the log softmax operation, avoiding overflows by scaling each point in the input domain as in CUDNN_SOFTMAX_ACCURATE.

#### 3.1.2.26. cudnnSoftmaxMode_t

##### Values

- **`CUDNN_SOFTMAX_MODE_INSTANCE`**：The softmax operation is computed per image (N) across the dimensions C,H,W.
- **`CUDNN_SOFTMAX_MODE_CHANNEL`**：The softmax operation is computed per spatial location (H,W) per image (N) across dimension C.

#### 3.1.2.27. cudnnStatus_t

##### Values

- **`CUDNN_STATUS_SUCCESS`**：The operation was completed successfully.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The cuDNN library was not initialized properly. This error is usually returned when a call to cudnnCreate() fails or when cudnnCreate() has not been called prior to calling another…
- **`CUDNN_STATUS_ALLOC_FAILED`**：Resource allocation failed inside the cuDNN library. This is usually caused by an internal cudaMalloc() failure. To correct, prior to the function call, deallocate previously alloc…
- **`CUDNN_STATUS_BAD_PARAM`**：An incorrect value or parameter was passed to the function. To correct, ensure that all the parameters being passed have valid values.
- **`CUDNN_STATUS_ARCH_MISMATCH`**：The function requires a feature absent from the current GPU device. Note that cuDNN only supports devices with compute capabilities greater than or equal to 3.0. To correct, compil…
- **`CUDNN_STATUS_MAPPING_ERROR`**：An access to GPU memory space failed, which is usually caused by a failure to bind a texture. To correct, prior to the function call, unbind any previously bound textures. Otherwis…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The GPU program failed to execute. This is usually caused by a failure to launch some cuDNN kernel on the GPU, which can occur for multiple reasons. To correct, check that the hard…
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An internal cuDNN operation failed.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The functionality requested is not presently supported by cuDNN.
- **`CUDNN_STATUS_LICENSE_ERROR`**：The functionality requested requires some license and an error was detected when trying to check the current licensing. This error can happen if the license is not present or is ex…
- **`CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING`**：A runtime library required by cuDNN cannot be found in the predefined search paths. These libraries are libcuda.so (nvcuda.dll) and libnvrtc.so (nvrtc64_<Major Release Version><Min…
- **`CUDNN_STATUS_RUNTIME_IN_PROGRESS`**：Some tasks in the user stream are not completed.
- **`CUDNN_STATUS_RUNTIME_FP_OVERFLOW`**：Numerical overflow occurred during the GPU kernel execution.

#### 3.1.2.28. cudnnTensorFormat_t

##### Values

- **`CUDNN_TENSOR_NCHW`**：This tensor format specifies that the data is laid out in the following order: batch size, feature maps, rows, columns. The strides are implicitly defined in such a way that the da…
- **`CUDNN_TENSOR_NHWC`**：This tensor format specifies that the data is laid out in the following order: batch size, rows, columns, feature maps. The strides are implicitly defined in such a way that the da…
- **`CUDNN_TENSOR_NCHW_VECT_C`**：This tensor format specifies that the data is laid out in the following order: batch size, feature maps, rows, columns. However, each element of the tensor is a vector of multiple…

## 3.2. API Functions

### 3.2.1. cudnnActivationForward()

```c
cudnnStatus_t cudnnActivationForward(
    cudnnHandle_t handle,
    cudnnActivationDescriptor_t     activationDesc,
    const void                     *alpha,
    const cudnnTensorDescriptor_t   xDesc,
    const void                     *x,
    const void                     *beta,
    const cudnnTensorDescriptor_t   yDesc,
    void                           *y)
```

In-place operation is allowed for this routine; meaning, xData and yData pointers may be equal. However, this requires xDesc and yDesc descriptors to be identical (particularly, the strides of the input and output must match for an in-place operation to be allowed).

All tensor formats are supported for 4 and 5 dimensions, however, the best performance is obtained when the strides of xDesc and yDesc are equal and HW-packed. For more than 5 dimensions the tensors must have their spatial dimensions packed.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`activationDesc`**：Input. Activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The parameter mode has an invalid enumerant value. The dimensions n, c, h, and w of the input tensor and output tensor differ. The…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.2. cudnnAddTensor()

```c
cudnnStatus_t cudnnAddTensor(
    cudnnHandle_t                     handle,
    const void                       *alpha,
    const cudnnTensorDescriptor_t     aDesc,
    const void                       *A,
    const void                       *beta,
    const cudnnTensorDescriptor_t     cDesc,
    void                             *C)
```

Only 4D and 5D tensors are supported. Beyond these dimensions, this routine is not supported.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with the prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`aDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`A`**：Input. Pointer to data of the tensor described by the aDesc descriptor.
- **`cDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：The dimensions of the bias tensor refer to an amount of data that is incompatible with the output tensor dimensions or the dataType of the two tensor descriptors are different.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.3. cudnnBatchNormalizationForwardInference()

```c
 cudnnStatus_t cudnnBatchNormalizationForwardInference(
      cudnnHandle_t                    handle,
      cudnnBatchNormMode_t             mode,
      const void                      *alpha,
      const void                      *beta,
      const cudnnTensorDescriptor_t    xDesc,
      const void                      *x,
      const cudnnTensorDescriptor_t    yDesc,
      void                            *y,
      const cudnnTensorDescriptor_t    bnScaleBiasMeanVarDesc,
      const void                      *bnScale,
      const void                      *bnBias,
      const void                      *estimatedMean,
      const void                      *estimatedVariance,
      double                           epsilon)
```

Only 4D and 5D tensors are supported.

```c
y = beta*y + alpha *[bnBias + (bnScale * (x-estimatedMean)/sqrt(epsilon + estimatedVariance)]
```

For the training phase, refer to cudnnBatchNormalizationForwardTraining().

Higher performance can be obtained when HW-packed tensors are used for all of x and dx.

For more information, refer to cudnnDeriveBNTensorDescriptor() for the secondary tensor descriptor generation for the parameters used in this function.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + b…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Handles to the previously initialized tensor descriptors.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the youtput of the batch normalization layer.
- **`bnScaleBiasMeanVarDesc, bnScale, bnBias`**：Inputs. Tensor descriptors and pointers in device memory for the batch normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Re…
- **`estimatedMean, estimatedVariance`**：Inputs. Mean and variance tensors (these have the same descriptor as the bias and scale). The resultRunningMean and resultRunningVariance, accumulated during the training phase fro…
- **`epsilon`**：Input. Epsilon value used in the batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h.

#### Supported configurations

This function supports the following combinations of data types for various descriptors.

| Data Type Configurations | xDesc | bnScaleBiasMeanVarDesc | alpha, beta | yDesc |
|---|---|---|---|---|
| INT8_CONFIG | CUDNN_DATA_INT8 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_INT8 |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScale, bnBias, estimatedMean, and estimatedInvVariance is NULL. The number of xDesc or yD…

### 3.2.4. cudnnCopyAlgorithmDescriptor()

### 3.2.5. cudnnCreate()

```c
cudnnStatus_t cudnnCreate(cudnnHandle_t *handle)
```

The cuDNN library handle is tied to the current CUDA device (context). To use the library on multiple devices, one cuDNN handle needs to be created for each device.

For a given device, multiple cuDNN handles with different configurations (for example, different current CUDA streams) may be created. Because cudnnCreate() allocates some internal resources, the release of those resources by calling cudnnDestroy() will implicitly call cudaDeviceSynchronize(); there…

For multithreaded applications that use the same device from different threads, the recommended programming model is to create one (or a few, as is convenient) cuDNN handle(s) per thread and use that cuDNN handle for the entire life of the thread.

#### Parameters

- **`handle`**：Output. Pointer to pointer where to store the address to the allocated cuDNN handle. For more information, refer to cudnnHandle_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) input pointer supplied.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：No compatible GPU found, CUDA driver not installed or disabled, CUDA runtime API initialization failed.
- **`CUDNN_STATUS_ARCH_MISMATCH`**：NVIDIA GPU architecture is too old.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Host memory allocation failed.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：CUDA resource allocation failed.
- **`CUDNN_STATUS_LICENSE_ERROR`**：cuDNN license validation failed (only when the feature is enabled).
- **`CUDNN_STATUS_SUCCESS`**：cuDNN handle was created successfully.

### 3.2.6. cudnnCreateActivationDescriptor()

```c
cudnnStatus_t cudnnCreateActivationDescriptor(
        cudnnActivationDescriptor_t   *activationDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.7. cudnnCreateAlgorithmDescriptor()

This function creates an algorithm descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreateAlgorithmDescriptor(
    cudnnAlgorithmDescriptor_t *algoDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.8. cudnnCreateAlgorithmPerformance()

```c
cudnnStatus_t cudnnCreateAlgorithmPerformance(
    cudnnAlgorithmPerformance_t *algoPerf,
    int                         numberToCreate)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.9. cudnnCreateDropoutDescriptor()

```c
cudnnStatus_t cudnnCreateDropoutDescriptor(
    cudnnDropoutDescriptor_t    *dropoutDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.10. cudnnCreateFilterDescriptor()

```c
cudnnStatus_t cudnnCreateFilterDescriptor(
    cudnnFilterDescriptor_t *filterDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.11. cudnnCreateLRNDescriptor()

```c
cudnnStatus_t cudnnCreateLRNDescriptor(
            cudnnLRNDescriptor_t    *poolingDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

#### cudnnCreateOpTensorDescriptor()

```c
cudnnStatus_t cudnnCreateOpTensorDescriptor(
    cudnnOpTensorDescriptor_t* 	opTensorDesc)
```

#### Parameters

- **`opTensorDesc`**：Output. Pointer to the structure holding the description of the tensor pointwise math such as add, multiply, and more.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Tensor pointwise math descriptor passed to the function is invalid.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Memory allocation for this tensor pointwise math descriptor failed.

### 3.2.13. cudnnCreatePoolingDescriptor()

```c
cudnnStatus_t cudnnCreatePoolingDescriptor(
    cudnnPoolingDescriptor_t    *poolingDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.14. cudnnCreateReduceTensorDescriptor()

```c
cudnnStatus_t cudnnCreateReduceTensorDescriptor(
	cudnnReduceTensorDescriptor_t*	reduceTensorDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is a NULL pointer.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.15. cudnnCreateSpatialTransformerDescriptor()

```c
cudnnStatus_t cudnnCreateSpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t *stDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 3.2.16. cudnnCreateTensorDescriptor()

```c
cudnnStatus_t cudnnCreateTensorDescriptor(
    cudnnTensorDescriptor_t *tensorDesc)
```

#### Parameters

- **`tensorDesc`**：Output. Pointer to pointer where the address to the allocated tensor descriptor object should be stored.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid input argument.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.

### 3.2.17. cudnnCreateTensorTransformDescriptor()

```c
cudnnStatus_t cudnnCreateTensorTransformDescriptor(
	cudnnTensorTransformDescriptor_t *transformDesc);
```

#### Parameters

- **`transformDesc`**：Output. A pointer to an uninitialized tensor transform descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The transformDesc is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### 3.2.18. cudnnDeriveBNTensorDescriptor()

```c
cudnnStatus_t cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t         derivedBnDesc,
    const cudnnTensorDescriptor_t   xDesc,
    cudnnBatchNormMode_t            mode)
```

Use the tensor descriptor produced by this function as the bnScaleBiasMeanVarDesc parameter for the cudnnBatchNormalizationForwardInference() and cudnnBatchNormalizationForwardTraining() functions, and as the bnScaleBiasDiffDesc parameter in the cudnnBatchNormalizationBackward() function.

- 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for BATCHNORM_MODE_SPATIAL
- 1xCxHxW for 4D and 1xCxDxHxW for 5D for BATCHNORM_MODE_PER_ACTIVATION mode
- Only 4D and 5D tensors are supported.
- The derivedBnDesc should be first created using cudnnCreateTensorDescriptor().
- xDesc is the descriptor for the layer's x data and has to be set up with proper dimensions prior to calling this function.

#### Parameters

- **`derivedBnDesc`**：Output. Handle to a previously created tensor descriptor.
- **`xDesc`**：Input. Handle to a previously created and initialized layer's x data descriptor.
- **`mode`**：Input. Batch normalization layer mode of operation.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid batch normalization mode.

### 3.2.19. cudnnDeriveNormTensorDescriptor()

```c
cudnnStatus_t CUDNNWINAPI
cudnnDeriveNormTensorDescriptor(cudnnTensorDescriptor_t derivedNormScaleBiasDesc,
                                cudnnTensorDescriptor_t derivedNormMeanVarDesc,
                                const cudnnTensorDescriptor_t xDesc,
   	                         cudnnNormMode_t mode,
                                int groupCnt)
```

Use the tensor descriptor produced by this function as the normScaleBiasDesc or normMeanVarDesc parameter for the cudnnNormalizationForwardInference() and cudnnNormalizationForwardTraining() functions, and as the dNormScaleBiasDesc and normMeanVarDesc parameters in the cudnnNormalizationBackward() f…

- 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for CUDNN_NORM_PER_ACTIVATION
- 1xCxHxW for 4D and 1xCxDxHxW for 5D for CUDNN_NORM_PER_CHANNEL mode
- Only 4D and 5D tensors are supported.
- The derivedNormScaleBiasDesc and derivedNormMeanVarDesc should be created first using cudnnCreateTensorDescriptor().
- xDesc is the descriptor for the layer's x data and has to be set up with proper dimensions prior to calling this function.

#### Parameters

- **`derivedNormScaleBiasDesc`**：Output. Handle to a previously created tensor descriptor.
- **`derivedNormMeanVarDesc`**：Output. Handle to a previously created tensor descriptor.
- **`xDesc`**：Input. Handle to a previously created and initialized layer's x data descriptor.
- **`mode`**：Input. The normalization layer mode of operation.
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid batch normalization mode.

### 3.2.20. cudnnDestroy()

```c
cudnnStatus_t cudnnDestroy(cudnnHandle_t handle)
```

#### Parameters

- **`handle`**：Input. The cuDNN handle to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The cuDNN context destruction was successful.

### 3.2.21. cudnnDestroyActivationDescriptor()

```c
cudnnStatus_t cudnnDestroyActivationDescriptor(
        cudnnActivationDescriptor_t activationDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.22. cudnnDestroyAlgorithmDescriptor()

This function destroys a previously created algorithm descriptor object.

```c
cudnnStatus_t cudnnDestroyAlgorithmDescriptor(
        cudnnActivationDescriptor_t algorithmDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.23. cudnnDestroyAlgorithmPerformance()

```c
cudnnStatus_t cudnnDestroyAlgorithmPerformance(
        cudnnAlgorithmPerformance_t     algoPerf)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.24. cudnnDestroyDropoutDescriptor()

```c
cudnnStatus_t cudnnDestroyDropoutDescriptor(
    cudnnDropoutDescriptor_t dropoutDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.25. cudnnDestroyFilterDescriptor()

```c
cudnnStatus_t cudnnDestroyFilterDescriptor(
    cudnnFilterDescriptor_t filterDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.26. cudnnDestroyLRNDescriptor()

```c
cudnnStatus_t cudnnDestroyLRNDescriptor(
    cudnnLRNDescriptor_t lrnDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.27. cudnnDestroyOpTensorDescriptor()

```c
cudnnStatus_t cudnnDestroyOpTensorDescriptor(
    cudnnOpTensorDescriptor_t   opTensorDesc)
```

#### Parameters

- **`opTensorDesc`**：Input. Pointer to the structure holding the description of the tensor pointwise math to be deleted.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.

### 3.2.28. cudnnDestroyPoolingDescriptor()

```c
cudnnStatus_t cudnnDestroyPoolingDescriptor(
    cudnnPoolingDescriptor_t poolingDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.29. cudnnDestroyReduceTensorDescriptor()

```c
cudnnStatus_t cudnnDestroyReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t   tensorDesc)
```

#### Parameters

- **`tensorDesc`**：Input. Pointer to the reduce tensor descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.30. cudnnDestroySpatialTransformerDescriptor()

```c
cudnnStatus_t cudnnDestroySpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t stDesc)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.31. cudnnDestroyTensorDescriptor()

```c
cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensorDesc)
```

#### Parameters

- **`tensorDesc`**：Input. Pointer to the tensor descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 3.2.32. cudnnDestroyTensorTransformDescriptor()

```c
cudnnStatus_t cudnnDestroyTensorTransformDescriptor(
	cudnnTensorTransformDescriptor_t transformDesc);
```

#### Parameters

- **`transformDesc`**：Input. The tensor transform descriptor to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### 3.2.33. cudnnDivisiveNormalizationForward()

```c
cudnnStatus_t cudnnDivisiveNormalizationForward(
    cudnnHandle_t                    handle,
    cudnnLRNDescriptor_t             normDesc,
    cudnnDivNormMode_t               mode,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *means,
    void                            *temp,
    void                            *temp2,
    const void                      *beta,
    const cudnnTensorDescriptor_t    yDesc,
    void                            *y)
```

```c
x_m = x-mean(x);
y = x_m/max(c, sigma(x_m));
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor. This descriptor is used for both LRN and DivisiveNormalization layers.
- **`divNormMode`**：Input. DivisiveNormalization layer mode of operation. Currently only CUDNN_DIVNORM_PRECOMPUTED_MEANS is implemented. Normalization is performed using the means input tensor that is…
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Tensor descriptor objects for the input and output tensors. Note that xDesc is shared between x, means, temp, and temp2 tensors.
- **`x`**：Input. Input tensor data pointer in device memory.
- **`means`**：Input. Input means tensor data pointer in device memory. Note that this tensor can be NULL (in that case its values are assumed to be zero during the computation). This tensor also…
- **`temp, temp2`**：Workspace. Temporary tensors in device memory. These are used for computing intermediate values during the forward pass. These tensors do not have to be preserved as inputs from fo…
- **`y`**：Output. Pointer in device memory to a tensor for the result of the forward DivisiveNormalization computation.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y, temp, and temp2 is NULL. Number of input tensor or output tensor dimensions is outside of [4,5] r…
- Any of the tensor strides are negative.
- **`CUDNN_STATUS_UNSUPPORTED`**：The function does not support the provided configuration, for example, any of the input and output tensor strides mismatch (for the same dimension) is a non-supported configuration…

### 3.2.34. cudnnDropoutForward()

```c
cudnnStatus_t cudnnDropoutForward(
    cudnnHandle_t                       handle,
    const cudnnDropoutDescriptor_t      dropoutDesc,
    const cudnnTensorDescriptor_t       xdesc,
    const void                         *x,
    const cudnnTensorDescriptor_t       ydesc,
    void                               *y,
    void                               *reserveSpace,
    size_t                              reserveSpaceSizeInBytes)
```

- Better performance is obtained for fully packed tensors.
- This function should not be called during inference.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropoutDesc`**：Input. Previously created dropout descriptor object.
- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`x`**：Input. Pointer to data of the tensor described by the xDesc descriptor.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`reserveSpace`**：Output. Pointer to user-allocated GPU memory used by this function. It is expected that the contents of reserveSpace does not change between cudnnDropoutForward() and cudnnDropoutB…
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the reserve space.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The number of elements of input tensor and output tensors differ. The datatype of the input tensor and output tensors differs. The…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.35. cudnnDropoutGetReserveSpaceSize()

```c
cudnnStatus_t cudnnDropoutGetReserveSpaceSize(
    cudnnTensorDescriptor_t     xDesc,
    size_t                     *sizeInBytes)
```

#### Parameters

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor, describing input to a dropout operation.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as reserve space to be able to run dropout with an input tensor descriptor specified by xDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.

### 3.2.36. cudnnDropoutGetStatesSize()

```c
cudnnStatus_t cudnnDropoutGetStatesSize(
    cudnnHandle_t       handle,
    size_t             *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`sizeInBytes`**：Output. Amount of GPU memory needed to store random generator states.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.

### 3.2.37. cudnnGetActivationDescriptor()

```c
cudnnStatus_t cudnnGetActivationDescriptor(
        const cudnnActivationDescriptor_t   activationDesc,
        cudnnActivationMode_t              *mode,
        cudnnNanPropagation_t              *reluNanOpt,
        double                             *coef)
```

#### Parameters

- **`activationDesc`**：Input. Handle to a previously created activation descriptor.
- **`mode`**：Output. Enumerant to specify the activation mode.
- **`reluNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`coef`**：Output. Floating point number to specify the clipping threshold when the activation mode is set to CUDNN_ACTIVATION_CLIPPED_RELU or to specify the alpha coefficient when the activa…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.

### 3.2.38. cudnnGetActivationDescriptorSwishBeta()

```c
cudnnStatus_t
cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t
activationDesc, double* swish_beta)
```

#### Parameters

- **`activationDesc`**：Input. Handle to a previously created activation descriptor.
- **`swish_beta`**：Output. Pointer to a double value that will receive the currently configured SWISH beta parameter.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The beta parameter was queried successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of activationDesc or swish_beta were NULL.

### 3.2.39. cudnnGetAlgorithmDescriptor()

This function queries a previously initialized generic algorithm descriptor object.

```c
cudnnStatus_t cudnnGetAlgorithmDescriptor(        
        const cudnnAlgorithmDescriptor_t    algoDesc,
        cudnnAlgorithm_t                    *algorithm)
```

#### Parameters

- **`algorithmDesc`**：Input. Handle to a previously created algorithm descriptor.
- **`algorithm`**：Input. Struct to specify the algorithm.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.

### 3.2.40. cudnnGetAlgorithmPerformance()

This function queries a previously initialized generic algorithm performance object.

```c
cudnnStatus_t cudnnGetAlgorithmPerformance(
        const cudnnAlgorithmPerformance_t   algoPerf,
        cudnnAlgorithmDescriptor_t*         algoDesc,
        cudnnStatus_t*                      status,
        float*                              time,
        size_t*                             memory)
```

#### Parameters

- **`algoPerf`**：Input/Output. Handle to a previously created algorithm performance object.
- **`algoDesc`**：Output. The algorithm descriptor which the performance results describe.
- **`status`**：Output. The cuDNN status returned from running the algoDesc algorithm.
- **`timecoef`**：Output. The GPU time spent running the algoDesc algorithm.
- **`memory`**：Output. The GPU memory needed to run the algoDesc algorithm.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.

### 3.2.41. cudnnGetAlgorithmSpaceSize()

This function queries for the amount of host memory needed to call cudnnSaveAlgorithm(), much like the get workspace size function query for the amount of device memory needed.

```c
cudnnStatus_t cudnnGetAlgorithmSpaceSize(    
    cudnnHandle_t               handle,
    cudnnAlgorithmDescriptor_t  algoDesc,
    size_t*                     algoSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algoDesc`**：Input. A previously created algorithm descriptor.
- **`algoSpaceSizeInBytes`**：Output. Amount of host memory needed as a workspace to be able to save the metadata from the specified algoDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the arguments is NULL.

### 3.2.42. cudnnGetCallback()

```c
cudnnStatus_t cudnnGetCallback(
        unsigned            mask,
        void                **udata,
        cudnnCallback_t     fptr)
```

#### Parameters

- **`mask`**：Output. Pointer to the address where the current internal error reporting message bit mask will be outputted.
- **`udata`**：Output. Pointer to the address where the current internally stored udata address will be stored.
- **`fptr`**：Output. Pointer to the address where the current internally stored callback function pointer will be stored. When the built-in default callback function is used, NULL will be outpu…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If any of the input parameters are NULL.

### 3.2.43. cudnnGetCudartVersion()

```c
size_t cudnnGetCudartVersion()
```

### 3.2.44. cudnnGetDropoutDescriptor()

```c
cudnnStatus_t cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t    dropoutDesc,
    cudnnHandle_t               handle,
    float                      *dropout,
    void                       **states,
    unsigned long long         *seed)
```

#### Parameters

- **`dropoutDesc`**：Input. Previously initialized dropout descriptor.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Output. The probability with which the value from input is set to 0 during the dropout layer.
- **`states`**：Output. Pointer to user-allocated GPU memory that holds random number generator states.
- **`seed`**：Output. Seed used to initialize random number generator states.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：One or more of the arguments was an invalid pointer.

### 3.2.45. cudnnGetErrorString()

```c
const char * cudnnGetErrorString(cudnnStatus_t status)
```

#### Parameters

- **`status`**：Input. cuDNN enumerant status code.

#### Returns

Pointer to a static, NULL terminated string with the status name.

### 3.2.46. cudnnGetFilter4dDescriptor()

```c
cudnnStatus_t cudnnGetFilter4dDescriptor(
    const cudnnFilterDescriptor_t     filterDesc,
    cudnnDataType_t            *dataType,
    cudnnTensorFormat_t        *format,
    int                        *k,
    int                        *c,
    int                        *h,
    int                        *w)
```

#### Parameters

- **`filterDesc`**：Input. Handle to a previously created filter descriptor.
- **`datatype`**：Output. Data type.
- **`format`**：Output. Type of format.
- **`k`**：Output. Number of output feature maps.
- **`c`**：Output. Number of input feature maps.
- **`h`**：Output. Height of each filter.
- **`w`**：Output. Width of each filter.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### 3.2.47. cudnnGetFilterNdDescriptor()

```c
cudnnStatus_t cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t   wDesc,
    int                             nbDimsRequested,
    cudnnDataType_t                *dataType,
    cudnnTensorFormat_t            *format,
    int                            *nbDims,
    int                             filterDimA[])
```

#### Parameters

- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`nbDimsRequested`**：Input. Dimension of the expected filter descriptor. It is also the minimum size of the arrays filterDimA in order to be able to hold the results.
- **`datatype`**：Output. Data type.
- **`format`**：Output. Type of format.
- **`nbDims`**：Output. Actual dimension of the filter.
- **`filterDimA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the filter parameters from the provided filter descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter nbDimsRequested is negative.

### 3.2.48. cudnnGetFilterSizeInBytes()

```c
cudnnStatus_t
cudnnGetFilterSizeInBytes(const cudnnFilterDescriptor_t filterDesc, size_t *size) ;
```

#### Parameters

- **`filterDesc`**：Input. handle to a previously initialized filter descriptor.
- **`size`**：Output. size in bytes needed to hold the tensor in GPU memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：filterDesc is valid.
- **`CUDNN_STATUS_BAD_PARAM`**：filerDesc is invald.

### 3.2.49. cudnnGetLRNDescriptor()

```c
cudnnStatus_t cudnnGetLRNDescriptor(
    cudnnLRNDescriptor_t    normDesc,
    unsigned               *lrnN,
    double                 *lrnAlpha,
    double                 *lrnBeta,
    double                 *lrnK)
```

#### Parameters

- **`normDesc`**：Input. Handle to a previously created LRN descriptor.
- **`lrnN, lrnAlpha, lrnBeta, lrnK`**：Output. Pointers to receive values of parameters stored in the descriptor object. For more information, refer to cudnnSetLRNDescriptor(). Any of these pointers can be NULL (no valu…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：Function completed successfully.

### 3.2.50. cudnnGetOpTensorDescriptor()

```c
cudnnStatus_t cudnnGetOpTensorDescriptor(
    const cudnnOpTensorDescriptor_t opTensorDesc,
    cudnnOpTensorOp_t               *opTensorOp,
    cudnnDataType_t                 *opTensorCompType,
    cudnnNanPropagation_t           *opTensorNanOpt)
```

#### Parameters

- **`opTensorDesc`**：Input. Tensor pointwise math descriptor passed to get the configuration from.
- **`opTensorOp`**：Output. Pointer to the tensor pointwise math operation type, associated with this tensor pointwise math descriptor.
- **`opTensorCompType`**：Output. Pointer to the cuDNN data-type associated with this tensor pointwise math descriptor.
- **`opTensorNanOpt`**：Output. Pointer to the NAN propagation option associated with this tensor pointwise math descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input tensor pointwise math descriptor passed is invalid.

### 3.2.51. cudnnGetPooling2dDescriptor()

```c
cudnnStatus_t cudnnGetPooling2dDescriptor(
    const cudnnPoolingDescriptor_t      poolingDesc,
    cudnnPoolingMode_t                 *mode,
    cudnnNanPropagation_t              *maxpoolingNanOpt,
    int                                *windowHeight,
    int                                *windowWidth,
    int                                *verticalPadding,
    int                                *horizontalPadding,
    int                                *verticalStride,
    int                                *horizontalStride)
```

#### Parameters

- **`poolingDesc`**：Input. Handle to a previously created pooling descriptor.
- **`mode`**：Output. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`windowHeight`**：Output. Height of the pooling window.
- **`windowWidth`**：Output. Width of the pooling window.
- **`verticalPadding`**：Output. Size of vertical padding.
- **`horizontalPadding`**：Output. Size of horizontal padding.
- **`verticalStride`**：Output. Pooling vertical stride.
- **`horizontalStride`**：Output. Pooling horizontal stride.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### 3.2.52. cudnnGetPooling2dForwardOutputDim()

```c
cudnnStatus_t cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t      poolingDesc,
    const cudnnTensorDescriptor_t       inputDesc,
    int                                *outN,
    int                                *outC,
    int                                *outH,
    int                                *outW)
```

```c
    outputDim = 1 + (inputDim + 2*padding - windowDim)/poolingStride;
    
```

#### Parameters

- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`inputDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`N`**：Output. Number of images in the output.
- **`C`**：Output. Number of channels in the output.
- **`H`**：Output. Height of images in the output.
- **`W`**：Output. Width of images in the output.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: poolingDesc has not been initialized. poolingDesc or inputDesc has an invalid number of dimensions (2 and 4 respectively are requi…

### 3.2.53. cudnnGetPoolingNdDescriptor()

```c
cudnnStatus_t cudnnGetPoolingNdDescriptor(
const cudnnPoolingDescriptor_t      poolingDesc,
int                                 nbDimsRequested,
cudnnPoolingMode_t                 *mode,
cudnnNanPropagation_t              *maxpoolingNanOpt,
int                                *nbDims,
int                                 windowDimA[],
int                                 paddingA[],
int                                 strideA[])
```

#### Parameters

- **`poolingDesc`**：Input. Handle to a previously created pooling descriptor.
- **`nbDimsRequested`**：Input. Dimension of the expected pooling descriptor. It is also the minimum size of the arrays windowDimA, paddingA, and strideA in order to be able to hold the results.
- **`mode`**：Output. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`nbDims`**：Output. Actual dimension of the pooling descriptor.
- **`windowDimA`**：Output. Array of dimension of at least nbDimsRequested that will be filled with the window parameters from the provided pooling descriptor.
- **`paddingA`**：Output. Array of dimension of at least nbDimsRequested that will be filled with the padding parameters from the provided pooling descriptor.
- **`strideA`**：Output. Array of dimension at least nbDimsRequested that will be filled with the stride parameters from the provided pooling descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDimsRequested is greater than CUDNN_DIM_MAX.

### 3.2.54. cudnnGetPoolingNdForwardOutputDim()

```c
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t  poolingDesc,
    const cudnnTensorDescriptor_t   inputDesc,
    int                             nbDims,
    int                             outDimA[])
```

```c
    outputDim = 1 + (inputDim + 2*padding - windowDim)/poolingStride;
    
```

#### Parameters

- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`inputDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`nbDims`**：Input. Number of dimensions in which pooling is to be applied.
- **`outDimA`**：Output. Array of nbDims output dimensions.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: poolingDesc has not been initialized. The value of nbDims is inconsistent with the dimensionality of poolingDesc and inputDesc.

### 3.2.55. cudnnGetProperty()

```c
cudnnStatus_t cudnnGetProperty(
    libraryPropertyType     type,
    int                    *value)
```

#### Parameters

- **`type`**：Input. Enumerant type that instructs the function to report the numerical value of the cuDNN major version, minor version, or the patch level depending on whether type is set to MA…
- **`value`**：Output. Host pointer where the version information should be written.

#### Returns

- **`CUDNN_STATUS_INVALID_VALUE`**：Invalid value of the type argument.
- **`CUDNN_STATUS_SUCCESS`**：Version information was stored successfully at the provided address.

### 3.2.56. cudnnGetReduceTensorDescriptor()

```c
cudnnStatus_t cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t reduceTensorDesc,
    cudnnReduceTensorOp_t               *reduceTensorOp,
    cudnnDataType_t                     *reduceTensorCompType,
    cudnnNanPropagation_t               *reduceTensorNanOpt,
    cudnnReduceTensorIndices_t          *reduceTensorIndices,
    cudnnIndicesType_t                  *reduceTensorIndicesType)
```

#### Parameters

- **`reduceTensorDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`reduceTensorOp`**：Output. Enumerant to specify the reduced tensor operation.
- **`reduceTensorCompType`**：Output. Enumerant to specify the computation datatype of the reduction.
- **`reduceTensorNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`reduceTensorIndices`**：Output. Enumerant to specify the reduced tensor indices.
- **`reduceTensorIndicesType`**：Output. Enumerant to specify the reduced tensor indices type.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is NULL.

### 3.2.57. cudnnGetReductionIndicesSize()

```c
cudnnStatus_t cudnnGetReductionIndicesSize(
    cudnnHandle_t                       handle,
    const cudnnReduceTensorDescriptor_t reduceDesc,
    const cudnnTensorDescriptor_t       aDesc,
    const cudnnTensorDescriptor_t       cDesc,
    size_t                              *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`reduceDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`aDesc`**：Input. Pointer to the input tensor descriptor.
- **`cDesc`**：Input. Pointer to the output tensor descriptor.
- **`sizeInBytes`**：Output. Minimum size of the index space to be passed to the reduction.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The index space size is returned successfully.

### 3.2.58. cudnnGetReductionWorkspaceSize()

```c
cudnnStatus_t cudnnGetReductionWorkspaceSize(
    cudnnHandle_t                       handle,
    const cudnnReduceTensorDescriptor_t reduceDesc,
    const cudnnTensorDescriptor_t       aDesc,
    const cudnnTensorDescriptor_t       cDesc,
    size_t                              *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`reduceDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`aDesc`**：Input. Pointer to the input tensor descriptor.
- **`cDesc`**：Input. Pointer to the output tensor descriptor.
- **`sizeInBytes`**：Output. Minimum size of the index space to be passed to the reduction.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The workspace size is returned successfully.

### 3.2.59. cudnnGetStream()

```c
cudnnStatus_t cudnnGetStream(
    cudnnHandle_t   handle,
    cudaStream_t   *streamId)
```

#### Parameters

- **`handle`**：Input. Pointer to the cuDNN handle.
- **`streamID`**：Output. Pointer where the current CUDA stream from the cuDNN handle should be stored.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) handle.
- **`CUDNN_STATUS_SUCCESS`**：The stream identifier was retrieved successfully.

### 3.2.60. cudnnGetTensor4dDescriptor()

```c
cudnnStatus_t cudnnGetTensor4dDescriptor(
    const cudnnTensorDescriptor_t  tensorDesc,
    cudnnDataType_t         *dataType,
    int                     *n,
    int                     *c,
    int                     *h,
    int                     *w,
    int                     *nStride,
    int                     *cStride,
    int                     *hStride,
    int                     *wStride)
```

#### Parameters

- **`tensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`datatype`**：Output. Data type.
- **`n`**：Output. Number of images.
- **`c`**：Output. Number of feature maps per image.
- **`h`**：Output. Height of each feature map.
- **`w`**：Output. Width of each feature map.
- **`nStride`**：Output. Stride between two consecutive images.
- **`cStride`**：Output. Stride between two consecutive feature maps.
- **`hStride`**：Output. Stride between two consecutive rows.
- **`wStride`**：Output. Stride between two consecutive columns.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation succeeded.

### 3.2.61. cudnnGetTensorNdDescriptor()

```c
cudnnStatus_t cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t   tensorDesc,
    int                             nbDimsRequested,
    cudnnDataType_t                *dataType,
    int                            *nbDims,
    int                             dimA[],
    int                             strideA[])
```

#### Parameters

- **`tensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`nbDimsRequested`**：Input. Number of dimensions to extract from a given tensor descriptor. It is also the minimum size of the arrays dimA and strideA. If this number is greater than the resulting nbDi…
- **`datatype`**：Output. Data type.
- **`nbDims`**：Output. Actual number of dimensions of the tensor will be returned in nbDims[0].
- **`dimA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the dimensions from the provided tensor descriptor.
- **`strideA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the strides from the provided tensor descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either tensorDesc or nbDims pointer is NULL.

### 3.2.62. cudnnGetTensorSizeInBytes()

```c
cudnnStatus_t cudnnGetTensorSizeInBytes(
    const cudnnTensorDescriptor_t   tensorDesc,
    size_t                         *size)
```

#### Parameters

- **`tensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`size`**：Output. Size in bytes needed to hold the tensor in GPU memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were returned successfully.

### 3.2.63. cudnnGetTensorTransformDescriptor()

```c
cudnnStatus_t cudnnGetTensorTransformDescriptor(
	cudnnTensorTransformDescriptor_t transformDesc,
	uint32_t nbDimsRequested,
	cudnnTensorFormat_t *destFormat,
	int32_t padBeforeA[],
	int32_t padAfterA[],
	uint32_t foldA[],
	cudnnFoldingDirection_t *direction);
```

#### Parameters

- **`transformDesc`**：Input. A previously initialized tensor transform descriptor.
- **`nbDimsRequested`**：Input. The number of dimensions to consider. For more information, refer to Tensor Descriptor.
- **`destFormat`**：Output. The transform format that will be returned.
- **`padBeforeA[]`**：Output. An array filled with the amount of padding to add before each dimension. The dimension of this padBeforeA[] parameter is equal to nbDimsRequested.
- **`padAfterA[]`**：Output. An array filled with the amount of padding to add after each dimension. The dimension of this padBeforeA[] parameter is equal to nbDimsRequested.
- **`foldA[]`**：Output. An array that was filled with the folding parameters for each spatial dimension. The dimension of this foldA[] array is nbDimsRequested-2.
- **`direction`**：Output. The setting that selects folding or unfolding. For more information, refer to cudnnFoldingDirection_t.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were obtained successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If transformDesc is NULL or if nbDimsRequested is less than 3 or greater than CUDNN_DIM_MAX.

### 3.2.64. cudnnGetVersion()

```c
size_t cudnnGetVersion()
```

### 3.2.65. cudnnInitTransformDest()

```c
cudnnStatus_t cudnnInitTransformDest(
	const cudnnTensorTransformDescriptor_t transformDesc,
	const cudnnTensorDescriptor_t srcDesc,
	cudnnTensorDescriptor_t destDesc,
	size_t *destSizeInBytes);
```

#### Parameters

- **`transformDesc`**：Input. Handle to a previously initialized tensor transform descriptor.
- **`srcDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`destDesc`**：Output. Handle of the tensor descriptor that will be initialized and returned.
- **`destSizeInBytes`**：Output. A pointer to hold the size, in bytes, of the new tensor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The tensor descriptor was initialized successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either srcDesc or destDesc is NULL, or if the tensor descriptor’s nbDims is incorrect. For more information, refer to Tensor Descriptor.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If the provided configuration is not 4D.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Function failed to launch on the GPU.

### 3.2.66. cudnnLRNCrossChannelForward()

```c
cudnnStatus_t cudnnLRNCrossChannelForward(
    cudnnHandle_t                    handle,
    cudnnLRNDescriptor_t             normDesc,
    cudnnLRNMode_t                   lrnMode,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *beta,
    const cudnnTensorDescriptor_t    yDesc,
    void                            *y)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor.
- **`lrnMode`**：Input. LRN layer mode of operation. Currently only CUDNN_LRN_CROSS_CHANNEL_DIM1 is implemented. Normalization is performed along the tensor's dimA[1].
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Tensor descriptor objects for the input and output tensors.
- **`x`**：Input. Input tensor data pointer in device memory.
- **`y`**：Output. Output tensor data pointer in device memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y is NULL. Number of input tensor dimensions is 2 or less. LRN descriptor parameters are outside of…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following examples of non-supported configurations: Any of the input tensor datatypes is not the same as any…

### 3.2.67. cudnnNormalizationForwardInference()

```c
cudnnStatus_t
cudnnNormalizationForwardInference(cudnnHandle_t handle,
                                   cudnnNormMode_t mode,
                                   cudnnNormOps_t normOps,
                                   cudnnNormAlgo_t algo,
                                   const void *alpha,
                                   const void *beta,
                                   const cudnnTensorDescriptor_t xDesc,
                                   const void *x,
                                   const cudnnTensorDescriptor_t normScaleBiasDesc,
                                   const void *normScale,
                                   const void *normBias,
                                   const cudnnTensorDescriptor_t normMeanVarDesc,
                                   const void *estimatedMean,
                                   const void *estimatedVariance,
                                   const cudnnTensorDescriptor_t zDesc,
                                   const void *z,
                                   cudnnActivationDescriptor_t activationDesc,
                                   const cudnnTensorDescriptor_t yDesc,
                                   void *y,
                                   double epsilon,
                                   int groupCnt);
```

Only 4D and 5D tensors are supported.

```c
y = beta*y + alpha *[normBias + (normScale * (x-estimatedMean)/sqrt(epsilon + estimatedVariance)]
```

The epsilon value has to be the same during training, backpropagation, and inference.

For the training phase, refer to cudnnNormalizationForwardTraining().

Higher performance can be obtained when HW-packed tensors are used for all of x and y.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently, CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are not supported.
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows:dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Handles to the previously initialized tensor descriptors.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the normalization layer.
- **`zDesc, *z`**：Input. Tensor descriptors and pointers in device memory for residual addition to the result of the normalization operation, prior to the activation. zDesc and *z are optional and a…
- **`normScaleBiasDesc, normScale, normBias`**：Inputs. Tensor descriptors and pointers in device memory for the normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing…
- **`normMeanVarDesc, estimatedMean, estimatedVariance`**：Inputs. Mean and variance tensors and their tensor descriptors. The estimatedMean and estimatedVariance inputs, accumulated during the training phase from the cudnnNormalizationFor…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is…
- **`epsilon`**：Input. Epsilon value used in the normalization formula. Its value should be equal to or greater than zero.
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than what is supported was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, normScale, normBias, estimatedMean, and estimatedInvVariance is NULL. The number of xDesc o…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.68. cudnnOpsInferVersionCheck()

```c
cudnnStatus_t cudnnOpsInferVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version of this DLL file is consistent with cuDNN DLLs on which it depends.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of this DLL file does not match that of a cuDNN DLLs on which it depends.

### 3.2.69. cudnnOpTensor()

```c
cudnnStatus_t cudnnOpTensor(
    cudnnHandle_t                     handle,
    const cudnnOpTensorDescriptor_t   opTensorDesc,
    const void                       *alpha1,
    const cudnnTensorDescriptor_t     aDesc,
    const void                       *A,
    const void                       *alpha2,
    const cudnnTensorDescriptor_t     bDesc,
    const void                       *B,
    const void                       *beta,
    const cudnnTensorDescriptor_t     cDesc,
    void                             *C)
```

- Each dimension of the input tensor A must match the corresponding dimension of the destination tensor C, and each dimension of the input tensor B must match the corresponding dimen…
- The data types of the input tensors A and B, and the destination tensor C, must satisfy Table 13.
| opTensorCompType in opTensorDesc | A | B | C (destination) |
|---|---|---|---|
| FLOAT | FLOAT | FLOAT | FLOAT |
| FLOAT | INT8 | INT8 | FLOAT |
| FLOAT | HALF | HALF | FLOAT |
| FLOAT | BFLOAT16 | BFLOAT16 | FLOAT |
| DOUBLE | DOUBLE | DOUBLE | DOUBLE |
| FLOAT | FLOAT | FLOAT | HALF |
| FLOAT | HALF | HALF | HALF |
| FLOAT | INT8 | INT8 | INT8 |
| FLOAT | FLOAT | FLOAT | INT8 |
| FLOAT | FLOAT | FLOAT | BFLOAT16 |
| FLOAT | BFLOAT16 | BFLOAT16 | BFLOAT16 |

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`opTensorDesc`**：Input. Handle to a previously initialized op tensor descriptor.
- **`alpha1, alpha2, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows:dstValue = alpha[0]*resultValue + beta[0]*p…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`aDesc, bDesc, cDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`A, B`**：Input. Pointer to data of the tensors described by the aDesc and bDesc descriptors, respectively.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following examples of non-supported configurations: The dimensions of the bias tensor and the output tensor d…
- **`CUDNN_STATUS_BAD_PARAM`**：The data type of the destination tensor C is unrecognized, or the restrictions on the input and destination tensors, stated above, are not met.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.70. cudnnPoolingForward()

```c
cudnnStatus_t cudnnPoolingForward(
    cudnnHandle_t                    handle,
    const cudnnPoolingDescriptor_t   poolingDesc,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *beta,
    const cudnnTensorDescriptor_t    yDesc,
    void                            *y)
```

All tensor formats are supported, best performance is expected when using HW-packed tensors. Only 2 and 3 spatial dimensions are allowed. Vectorized tensors are only supported if they have 2 spatial dimensions.

The dimensions of the output tensor yDesc can be smaller or bigger than the dimensions advised by the routine cudnnGetPooling2dForwardOutputDim() or cudnnGetPoolingNdForwardOutputDim().

For average pooling, the compute type is float even for integer input and output data type. Output round is nearest-even and clamp to the most negative or most positive value of type if out of range.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*resultValue + beta[0]*…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, INT8, INT8x4, INT8x32, or BFLOAT16. For more information, refer to cudnnDa…
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, INT8, INT8x4, INT8x32, or BFLOAT16. For more information, refer to cudnnD…
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c of the input tensor and output tensors differ. The datatype of the input tensor and output tensors differs.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.71. cudnnQueryRuntimeError()

```c
cudnnStatus_t cudnnQueryRuntimeError(
    cudnnHandle_t            handle,
    cudnnStatus_t           *rstatus,
    cudnnErrQueryMode_t      mode,
    cudnnRuntimeTag_t       *tag)
```

When the CUDNN_BATCHNORM_SPATIAL_PERSISTENT mode is selected in cudnnBatchNormalizationForwardTraining() or cudnnBatchNormalizationBackward(), the algorithm may encounter numerical overflows where CUDNN_BATCHNORM_SPATIAL performs just fine albeit at a slower speed. The user can invoke cudnnQueryRunt…

cudnnQueryRuntimeError() can be used in polling and blocking software control flows. There are two polling modes (CUDNN_ERRQUERY_RAWCODE and CUDNN_ERRQUERY_NONBLOCKING) and one blocking mode CUDNN_ERRQUERY_BLOCKING.

CUDNN_ERRQUERY_RAWCODE reads the error storage location regardless of the kernel completion status. The kernel might not even start and the error storage (allocated per cuDNN handle) might be used by an earlier call.

CUDNN_ERRQUERY_NONBLOCKING checks if all tasks in the user stream are completed. The cudnnQueryRuntimeError() function will return immediately and report CUDNN_STATUS_RUNTIME_IN_PROGRESS in rstatus if some tasks in the user stream are pending. Otherwise, the function will copy the remote kernel erro…

In the blocking mode (CUDNN_ERRQUERY_BLOCKING), the function waits for all tasks to drain in the user stream before reporting the remote kernel error code. The blocking flavor can be further adjusted by calling cudaSetDeviceFlags with the cudaDeviceScheduleSpin, cudaDeviceScheduleYield, or cudaDevic…

CUDNN_ERRQUERY_NONBLOCKING and CUDNN_ERRQUERY_BLOCKING modes should not be used when the user stream is changed in the cuDNN handle, meaning, cudnnSetStream() is invoked between functions that report runtime kernel errors and the cudnnQueryRuntimeError() function.

The remote error status reported in rstatus can be set to: CUDNN_STATUS_SUCCESS, CUDNN_STATUS_RUNTIME_IN_PROGRESS, or CUDNN_STATUS_RUNTIME_FP_OVERFLOW. The remote kernel error is automatically cleared by cudnnQueryRuntimeError().

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rstatus`**：Output. Pointer to the user's error code storage.
- **`mode`**：Input. Remote error query mode.
- **`tag`**：Input/Output. Currently, this argument should be NULL.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors detected (rstatus holds a valid value).
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid input argument.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：A stream blocking synchronization or a non-blocking stream query failed.
- **`CUDNN_STATUS_MAPPING_ERROR`**：The device cannot access zero-copy memory to report kernel errors.

### 3.2.72. cudnnReduceTensor()

```c
cudnnStatus_t cudnnReduceTensor(
    cudnnHandle_t                           handle,
    const cudnnReduceTensorDescriptor_t     reduceTensorDesc,
    void                                   *indices,
    size_t                                  indicesSizeInBytes,
    void                                   *workspace,
    size_t                                  workspaceSizeInBytes,
    const void                             *alpha,
    const cudnnTensorDescriptor_t           aDesc,
    const void                             *A,
    const void                             *beta,
    const cudnnTensorDescriptor_t           cDesc,
    void                                   *C)
```

Each dimension of the output tensor C must match the corresponding dimension of the input tensor A or must be equal to 1. The dimensions equal to 1 indicate the dimensions of A to be reduced.

The implementation will generate indices for the min and max ops only, as indicated by the cudnnReduceTensorIndices_t enum of the reduceTensorDesc. Requesting indices for the other reduction ops results in an error. The data type of the indices is indicated by the cudnnIndicesType_t enum; currently…

The indices returned by the implementation are not absolute indices but relative to the dimensions being reduced. The indices are also flattened, meaning, not coordinate tuples.

The data types of the tensors A and C must match if of type double. In this case, alpha and beta and the computation enum of reduceTensorDesc are all assumed to be of type double.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`reduceTensorDesc`**：Input. Handle to a previously initialized reduce tensor descriptor.
- **`indices`**：Output. Handle to a previously allocated space for writing indices.
- **`indicesSizeInBytes`**：Input. Size of the above previously allocated space.
- **`workspace`**：Input. Handle to a previously allocated space for the reduction implementation.
- **`workspaceSizeInBytes`**：Input. Size of the above previously allocated space.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows:dstValue = alpha[0]*resultValue + beta[0]*p…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`aDesc, cDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`A`**：Input. Pointer to data of the tensor described by the aDesc descriptor.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. See the following for some examples of non-supported configurations: The dimensions of the input tensor and the output ten…
- **`CUDNN_STATUS_BAD_PARAM`**：The corresponding dimensions of the input and output tensors all match, or the conditions in the above paragraphs are unmet.
- **`CUDNN_INVALID_VALUE`**：The allocations for the indices or workspace are insufficient.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.73. cudnnRestoreAlgorithm()

This function reads algorithm metadata from the host memory space provided by the user in algoSpace, allowing the user to use the results of RNN finds from previous cuDNN sessions.

```c
cudnnStatus_t cudnnRestoreAlgorithm(
    cudnnHandle_t               handle,
    void*                       algoSpace,
    size_t                      algoSpaceSizeInBytes,
    cudnnAlgorithmDescriptor_t  algoDesc)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algoDesc`**：Input. A previously created algorithm descriptor.
- **`algoSpace`**：Input. Pointer to the host memory to be read.
- **`algoSpaceSizeInBytes`**：Input. Amount of host memory needed as a workspace to be able to hold the metadata from the specified algoDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The metadata is from a different cuDNN version.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions is met: One of the arguments is NULL. The metadata is corrupted.

### 3.2.74. cudnnRestoreDropoutDescriptor()

```c
cudnnStatus_t cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t dropoutDesc,
    cudnnHandle_t            handle,
    float                    dropout,
    void                    *states,
    size_t                   stateSizeInBytes,
    unsigned long long       seed)
```

#### Parameters

- **`dropoutDesc`**：Input/Output. Previously created dropout descriptor.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Input. Probability with which the value from an input tensor is set to 0 when performing dropout.
- **`states`**：Input. Pointer to GPU memory that holds random number generator states initialized by a prior call to cudnnSetDropoutDescriptor().
- **`stateSizeInBytes`**：Input. Size in bytes of buffer holding random number generator states.
- **`seed`**：Input. Seed used in prior calls to cudnnSetDropoutDescriptor() that initialized states buffer. Using a different seed from this has no effect. A change of seed, and subsequent upda…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_INVALID_VALUE`**：The states buffer size (as indicated in stateSizeInBytes) is too small.

### 3.2.75. cudnnSaveAlgorithm()

This function writes algorithm metadata into the host memory space provided by the user in algoSpace, allowing the user to preserve the results of RNN finds after cuDNN exits.

```c
cudnnStatus_t cudnnSaveAlgorithm(
    cudnnHandle_t          		handle,
    cudnnAlgorithmDescriptor_t 	algoDesc,
    void*                  		algoSpace
    size_t                 		algoSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algoDesc`**：Input. A previously created algorithm descriptor.
- **`algoSpace`**：Input. Pointer to the host memory to be written.
- **`algoSpaceSizeInBytes`**：Input. Amount of host memory needed as a workspace to be able to save the metadata from the specified algoDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions is met: One of the arguments is NULL. algoSpaceSizeInBytes is too small.

### 3.2.76. cudnnScaleTensor()

```c
cudnnStatus_t cudnnScaleTensor(
    cudnnHandle_t                   handle,
    const cudnnTensorDescriptor_t   yDesc,
    void                           *y,
    const void                     *alpha)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`alpha`**：Input. Pointer in the host memory to a single value that all elements of the tensor will be scaled with. For more information, refer to Scaling Parameters.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the provided pointers is NIL.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.77. cudnnSetActivationDescriptor()

```c
cudnnStatus_t cudnnSetActivationDescriptor(
    cudnnActivationDescriptor_t         activationDesc,
    cudnnActivationMode_t               mode,
    cudnnNanPropagation_t               reluNanOpt,
    double                              coef)
```

#### Parameters

- **`activationDesc`**：Input/Output. Handle to a previously created activation descriptor.
- **`mode`**：Input. Enumerant to specify the activation mode.
- **`reluNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`coef`**：Input. Floating point number. When the activation mode (refer to cudnnActivationMode_t) is set to CUDNN_ACTIVATION_CLIPPED_RELU, this input specifies the clipping threshold; and wh…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：mode or reluNanOpt has an invalid enumerant value.

### 3.2.78. cudnnSetActivationDescriptorSwishBeta()

```c
cudnnStatus_t cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t activationDesc, double swish_beta)
```

#### Parameters

- **`activationDesc`**：Input/Output. Handle to a previously created activation descriptor.
- **`swish_beta`**：Input. The value to set the SWISH activations' beta parameter to.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The value was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The activation descriptor is a NULL pointer.

### 3.2.79. cudnnSetAlgorithmDescriptor()

This function initializes a previously created generic algorithm descriptor object.

```c
cudnnStatus_t cudnnSetAlgorithmDescriptor(
    cudnnAlgorithmDescriptor_t      algorithmDesc,
    cudnnAlgorithm_t                algorithm)
```

#### Parameters

- **`algorithmDesc`**：Input/Output. Handle to a previously created algorithm descriptor.
- **`algorithm`**：Input. Struct to specify the algorithm.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### 3.2.80. cudnnSetAlgorithmPerformance()

This function initializes a previously created generic algorithm performance object.

```c
cudnnStatus_t cudnnSetAlgorithmPerformance(
    cudnnAlgorithmPerformance_t	    algoPerf,
    cudnnAlgorithmDescriptor_t      algoDesc,
    cudnnStatus_t                   status,
    float                           time,
    size_t                          memory)
```

#### Parameters

- **`algoPerf`**：Input/Output. Handle to a previously created algorithm performance object.
- **`algoDesc`**：Input. The algorithm descriptor which the performance results describe.
- **`status`**：Input. The cuDNN status returned from running the algoDesc algorithm.
- **`time`**：Input. The GPU time spent running the algoDesc algorithm.
- **`memory`**：Input. The GPU memory needed to run the algoDesc algorithm.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：mode or reluNanOpt has an invalid enumerate value.

### 3.2.81. cudnnSetCallback()

```c
cudnnStatus_t cudnnSetCallback(
        unsigned            mask,
        void                *udata,
        cudnnCallback_t     fptr)
```

#### Parameters

- **`mask`**：Input. An unsigned integer. The four least significant bits (LSBs) of this unsigned integer are used for switching on and off the different levels of error reporting messages. This…
- **`udata`**：Input. A pointer provided by the user. This pointer will be passed to the user’s custom logging callback function. The data it points to will not be read, nor be changed by cuDNN.…
- **`fptr`**：Input. A pointer to a user-supplied callback function. When NULL is passed to this pointer, then cuDNN switches back to the built-in default callback function. The user-supplied ca…
```c
void customizedLoggingCallback (cudnnSeverity_t sev, void *udata, const cudnnDebug_t *dbg, const char *msg);
```

- The structure cudnnDebug_t is defined in the header file. It provides the metadata, such as time, time since start, stream ID, process and thread ID, that the user may choose to pr…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.

### 3.2.82. cudnnSetDropoutDescriptor()

```c
cudnnStatus_t cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t    dropoutDesc,
    cudnnHandle_t               handle,
    float                       dropout,
    void                       *states,
    size_t                      stateSizeInBytes,
    unsigned long long          seed)
```

When the states argument is not NULL, a cuRAND initialization kernel is invoked by cudnnSetDropoutDescriptor(). This kernel requires a substantial amount of GPU memory for the stack. Memory is released when the kernel finishes. The CUDNN_STATUS_ALLOC_FAILED status is returned when no sufficient free…

#### Parameters

- **`dropoutDesc`**：Input/Output. Previously created dropout descriptor object.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Input. The probability with which the value from input is set to zero during the dropout layer.
- **`states`**：Output. Pointer to user-allocated GPU memory that will hold random number generator states.
- **`stateSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the states.
- **`seed`**：Input. Seed used to initialize random number generator states.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_INVALID_VALUE`**：The sizeInBytes argument is less than the value returned by cudnnDropoutGetStatesSize().
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function failed to temporarily extend the GPU stack.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Internally used CUDA functions returned an error status.

### 3.2.83. cudnnSetFilter4dDescriptor()

```c
cudnnStatus_t cudnnSetFilter4dDescriptor(
    cudnnFilterDescriptor_t    filterDesc,
    cudnnDataType_t            dataType,
    cudnnTensorFormat_t        format,
    int                        k,
    int                        c,
    int                        h,
    int                        w)
```

Tensor format CUDNN_TENSOR_NHWC has limited support in cudnnConvolutionForward(), cudnnConvolutionBackwardData(), and cudnnConvolutionBackwardFilter().

#### Parameters

- **`filterDesc`**：Input/Output. Handle to a previously created filter descriptor.
- **`datatype`**：Input. Data type.
- **`format`**：Input.Type of the filter layout format. If this input is set to CUDNN_TENSOR_NCHW, which is one of the enumerant values allowed by cudnnTensorFormat_t descriptor, then the layout o…
- **`k`**：Input. Number of output feature maps.
- **`c`**：Input. Number of input feature maps.
- **`h`**：Input. Height of each filter.
- **`w`**：Input. Width of each filter.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters k, c, h, w is negative or dataType or format has an invalid enumerant value.

### 3.2.84. cudnnSetFilterNdDescriptor()

```c
cudnnStatus_t cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t filterDesc,
    cudnnDataType_t         dataType,
    cudnnTensorFormat_t     format,
    int                     nbDims,
    const int               filterDimA[])
```

The tensor format CUDNN_TENSOR_NHWC has limited support in cudnnConvolutionForward(), cudnnConvolutionBackwardData(), and cudnnConvolutionBackwardFilter().

#### Parameters

- **`filterDesc`**：Input/Output. Handle to a previously created filter descriptor.
- **`datatype`**：Input. Data type.
- **`format`**：Input.Type of the filter layout format. If this input is set to CUDNN_TENSOR_NCHW, which is one of the enumerant values allowed by cudnnTensorFormat_t descriptor, then the layout o…
- For N=5 and greater, the layout of the higher dimensions immediately follows RS.
- For N=4, a 4D filter descriptor, the filter layout is in the form of KRSC.
- For N=3, a 3D filter descriptor, the number S (number of columns per filter) is omitted and the layout of C immediately follows R.
- For N=5 and greater, the layout of the higher dimensions are inserted between S and C. For more information, refer to cudnnTensorFormat_t.
- **`nbDims`**：Input. Dimension of the filter.
- **`filterDimA`**：Input. Array of dimension nbDims containing the size of the filter for each dimension.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the elements of the array filterDimA is negative or dataType or format has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDims exceeds CUDNN_DIM_MAX.

### 3.2.85. cudnnSetLRNDescriptor()

```c
cudnnStatus_t cudnnSetLRNDescriptor(
    cudnnLRNDescriptor_t   normDesc,
    unsigned               lrnN,
    double                 lrnAlpha,
    double                 lrnBeta,
    double                 lrnK)
```

- Macros CUDNN_LRN_MIN_N, CUDNN_LRN_MAX_N, CUDNN_LRN_MIN_K, CUDNN_LRN_MIN_BETA defined in cudnn.h specify valid ranges for parameters.
- Values of double parameters will be cast down to the tensor datatype during computation.

#### Parameters

- **`normDesc`**：Output. Handle to a previously created LRN descriptor.
- **`lrnN`**：Input. Normalization window width in elements. The LRN layer uses a window [center-lookBehind, center+lookAhead], where lookBehind = floor( (lrnN-1)/2 ), lookAhead = lrnN-lookBehin…
- **`lrnAlpha`**：Input. Value of the alpha variance scaling parameter in the normalization formula. Inside the library code, this value is divided by the window width for LRN and by (window width)^…
- **`lrnBeta`**：Input. Value of the beta power parameter in the normalization formula. By default, this value is set to 0.75 in cudnnCreateLRNDescriptor().
- **`lrnK`**：Input. Value of the k parameter in the normalization formula. By default, this value is set to 2.0.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the input parameters was out of valid range as described above.

### 3.2.86. cudnnSetOpTensorDescriptor()

```c
cudnnStatus_t cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t   opTensorDesc,
    cudnnOpTensorOp_t           opTensorOp,
    cudnnDataType_t             opTensorCompType,
    cudnnNanPropagation_t       opTensorNanOpt)
```

#### Parameters

- **`opTensorDesc`**：Output. Pointer to the structure holding the description of the tensor pointwise math descriptor.
- **`opTensorOp`**：Input. Tensor pointwise math operation for this tensor pointwise math descriptor.
- **`opTensorCompType`**：Input. Computation datatype for this tensor pointwise math descriptor.
- **`opTensorNanOpt`**：Input. NAN propagation policy.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### 3.2.87. cudnnSetPooling2dDescriptor()

```c
cudnnStatus_t cudnnSetPooling2dDescriptor(
    cudnnPoolingDescriptor_t    poolingDesc,
    cudnnPoolingMode_t          mode,
    cudnnNanPropagation_t       maxpoolingNanOpt,
    int                         windowHeight,
    int                         windowWidth,
    int                         verticalPadding,
    int                         horizontalPadding,
    int                         verticalStride,
    int                         horizontalStride)
```

#### Parameters

- **`poolingDesc`**：Input/Output. Handle to a previously created pooling descriptor.
- **`mode`**：Input. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`windowHeight`**：Input. Height of the pooling window.
- **`windowWidth`**：Input. Width of the pooling window.
- **`verticalPadding`**：Input. Size of vertical padding.
- **`horizontalPadding`**：Input. Size of horizontal padding.
- **`verticalStride`**：Input. Pooling vertical stride.
- **`horizontalStride`**：Input. Pooling horizontal stride.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters windowHeight, windowWidth, verticalStride, horizontalStride is negative or mode or maxpoolingNanOpt has an invalid enumerate value.

### 3.2.88. cudnnSetPoolingNdDescriptor()

```c
cudnnStatus_t cudnnSetPoolingNdDescriptor(
    cudnnPoolingDescriptor_t     poolingDesc,
    const cudnnPoolingMode_t     mode,
    const cudnnNanPropagation_t  maxpoolingNanOpt,
    int                          nbDims,
    const int                    windowDimA[],
    const int                    paddingA[],
    const int                    strideA[])
```

#### Parameters

- **`poolingDesc`**：Input/Output. Handle to a previously created pooling descriptor.
- **`mode`**：Input. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`nbDims`**：Input. Dimension of the pooling operation. Must be greater than zero.
- **`windowDimA`**：Input. Array of dimension nbDims containing the window size for each dimension. The value of array elements must be greater than zero.
- **`paddingA`**：Input. Array of dimension nbDims containing the padding size for each dimension. Negative padding is allowed.
- **`strideA`**：Input. Array of dimension nbDims containing the striding size for each dimension. The value of array elements must be greater than zero (meaning, negative striding size is not allo…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was initialized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If (nbDims > CUDNN_DIM_MAX-2).
- **`CUDNN_STATUS_BAD_PARAM`**：Either nbDims, or at least one of the elements of the arrays windowDimA or strideA is negative, or mode or maxpoolingNanOpt has an invalid enumerate value.

### 3.2.89. cudnnSetReduceTensorDescriptor()

```c
cudnnStatus_t cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t   reduceTensorDesc,
    cudnnReduceTensorOp_t           reduceTensorOp,
    cudnnDataType_t                 reduceTensorCompType,
    cudnnNanPropagation_t           reduceTensorNanOpt,
    cudnnReduceTensorIndices_t      reduceTensorIndices,
    cudnnIndicesType_t              reduceTensorIndicesType)
```

#### Parameters

- **`reduceTensorDesc`**：Input/Output. Handle to a previously created reduce tensor descriptor.
- **`reduceTensorOp`**：Input. Enumerant to specify the reduce tensor operation.
- **`reduceTensorCompType`**：Input. Enumerant to specify the computation datatype of the reduction.
- **`reduceTensorNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`reduceTensorIndices`**：Input. Enumerant to specify the reduced tensor indices.
- **`reduceTensorIndicesType`**：Input. Enumerant to specify the reduce tensor indices type.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is NULL (reduceTensorOp, reduceTensorCompType, reduceTensorNanOpt, reduceTensorIndices or reduceTensorIndicesType has an invalid enumerant value).

### 3.2.90. cudnnSetSpatialTransformerNdDescriptor()

```c
cudnnStatus_t cudnnSetSpatialTransformerNdDescriptor(
    cudnnSpatialTransformerDescriptor_t     stDesc,
    cudnnSamplerType_t                      samplerType,
    cudnnDataType_t                         dataType,
    const int                               nbDims,
    const int                               dimA[])
```

#### Parameters

- **`stDesc`**：Input/Output. Previously created spatial transformer descriptor object.
- **`samplerType`**：Input. Enumerant to specify the sampler type.
- **`dataType`**：Input. Data type.
- **`nbDims`**：Input. Dimension of the transformed tensor.
- **`dimA`**：Input. Array of dimension nbDims containing the size of the transformed tensor for every dimension.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Either stDesc or dimA is NULL. Either dataType or samplerType has an invalid enumerant value.

### 3.2.91. cudnnSetStream()

```c
cudnnStatus_t cudnnSetStream(
    cudnnHandle_t   handle,
    cudaStream_t    streamId)
```

With CUDA 11.x or later, internal streams have the same priority as the stream set by the last call to this function. In CUDA graph capture mode, CUDA 11.8 or later is required in order for the stream priorities to match.

#### Parameters

- **`handle`**：Input. Pointer to the cuDNN handle.
- **`streamID`**：Input. New CUDA stream to be written to the cuDNN handle.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) handle.
- **`CUDNN_STATUS_MAPPING_ERROR`**：Mismatch between the user stream and the cuDNN handle context.
- **`CUDNN_STATUS_SUCCESS`**：The new stream was set successfully.

### 3.2.92. cudnnSetTensor()

```c
cudnnStatus_t cudnnSetTensor(
    cudnnHandle_t                   handle,
    const cudnnTensorDescriptor_t   yDesc,
    void                           *y,
    const void                     *valuePtr)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`valuePtr`**：Input. Pointer in host memory to a single value. All elements of the y tensor will be set to value[0]. The data type of the element in value[0] has to match the data type of tensor…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the provided pointers is NIL.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.93. cudnnSetTensor4dDescriptor()

```c
cudnnStatus_t cudnnSetTensor4dDescriptor(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnTensorFormat_t     format,
    cudnnDataType_t         dataType,
    int                     n,
    int                     c,
    int                     h,
    int                     w)
```

The total size of a tensor including the potential padding between dimensions is limited to 2 Giga-elements of type datatype.

#### Parameters

- **`tensorDesc`**：Input/Output. Handle to a previously created tensor descriptor.
- **`format`**：Input. Type of format.
- **`datatype`**：Input. Data type.
- **`n`**：Input. Number of images.
- **`c`**：Input. Number of feature maps per image.
- **`h`**：Input. Height of each feature map.
- **`w`**：Input. Width of each feature map.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters n, c, h, w was negative or format has an invalid enumerant value or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### 3.2.94. cudnnSetTensor4dDescriptorEx()

```c
cudnnStatus_t cudnnSetTensor4dDescriptorEx(
    cudnnTensorDescriptor_t     tensorDesc,
    cudnnDataType_t             dataType,
    int                         n,
    int                         c,
    int                         h,
    int                         w,
    int                         nStride,
    int                         cStride,
    int                         hStride,
    int                         wStride)
```

At present, some cuDNN routines have limited support for strides. Those routines will return CUDNN_STATUS_NOT_SUPPORTED if a 4D tensor object with an unsupported stride is used. cudnnTransformTensor() can be used to convert the data to a supported layout.

The total size of a tensor including the potential padding between dimensions is limited to 2 Giga-elements of type datatype.

#### Parameters

- **`tensorDesc`**：Input/Output. Handle to a previously created tensor descriptor.
- **`datatype`**：Input. Data type.
- **`n`**：Input. Number of images.
- **`c`**：Input. Number of feature maps per image.
- **`h`**：Input. Height of each feature map.
- **`w`**：Input. Width of each feature map.
- **`nStride`**：Input. Stride between two consecutive images.
- **`cStride`**：Input. Stride between two consecutive feature maps.
- **`hStride`**：Input. Stride between two consecutive rows.
- **`wStride`**：Input. Stride between two consecutive columns.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters n, c, h, w or nStride, cStride, hStride, wStride is negative or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### 3.2.95. cudnnSetTensorNdDescriptor()

```c
cudnnStatus_t cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnDataType_t         dataType,
    int                     nbDims,
    const int               dimA[],
    const int               strideA[])
```

The total size of a tensor including the potential padding between dimensions is limited to 2 Giga-elements of type datatype. Tensors are restricted to having at least 4 dimensions, and at most CUDNN_DIM_MAX dimensions (defined in cudnn.h). When working with lower dimensional data, it is recommended…

#### Parameters

- **`tensorDesc`**：Input/Output. Handle to a previously created tensor descriptor.
- **`datatype`**：Input. Data type.
- **`nbDims`**：Input. Dimension of the tensor. Note: Do not use 2 dimensions. Due to historical reasons, the minimum number of dimensions in the filter descriptor is three. For more information,…
- **`dimA`**：Input. Array of dimension nbDims that contain the size of the tensor for every dimension. The size along unused dimensions should be set to 1. By convention, the ordering of dimens…
- **`strideA`**：Input. Array of dimension nbDims that contain the stride of the tensor for every dimension. By convention, the ordering of the strides in the array follows the format - [Nstride, C…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the elements of the array dimA was negative or zero, or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDims is outside the range [4, CUDNN_DIM_MAX], or the total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### 3.2.96. cudnnSetTensorNdDescriptorEx()

```c
cudnnStatus_t cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnTensorFormat_t     format,
    cudnnDataType_t         dataType,
    int                     nbDims,
    const int               dimA[])
```

#### Parameters

- **`tensorDesc`**：Output. Pointer to the tensor descriptor struct to be initialized.
- **`format`**：Input. Tensor format.
- **`dataType`**：Input. Tensor data type.
- **`nbDims`**：Input. Dimension of the tensor. Note: Do not use 2 dimensions. Due to historical reasons, the minimum number of dimensions in the filter descriptor is three. For more information,…
- **`dimA`**：Input. Array containing the size of each dimension.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：Tensor descriptor was not allocated properly; or input parameters are not set correctly.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Dimension size requested is larger than maximum dimension size supported.

### 3.2.97. cudnnSetTensorTransformDescriptor()

```c
cudnnStatus_t cudnnSetTensorTransformDescriptor(
	cudnnTensorTransformDescriptor_t transformDesc,
	const uint32_t nbDims,
	const cudnnTensorFormat_t destFormat,
	const int32_t padBeforeA[],
	const int32_t padAfterA[],
	const uint32_t foldA[],
	const cudnnFoldingDirection_t direction);
```

#### Parameters

- **`transformDesc`**：Output. The tensor transform descriptor to be initialized.
- **`nbDims`**：Input. The dimensionality of the transform operands. Must be greater than 2. For more information, refer to Tensor Descriptor.
- **`destFormat`**：Input. The desired destination format.
- **`padBeforeA[]`**：Input. An array that contains the amount of padding that should be added before each dimension. Set to NULL for no padding.
- **`padAfterA[]`**：Input. An array that contains the amount of padding that should be added after each dimension. Set to NULL for no padding.
- **`foldA[]`**：Input. An array that contains the folding parameters for each spatial dimension (dimensions 2 and up). Set to NULL for no folding.
- **`direction`**：Input. Selects folding or unfolding. This input has no effect when folding parameters are all <= 1. For more information, refer to cudnnFoldingDirection_t.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter transformDesc is NULL, or if direction is invalid, or nbDims is <= 2.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If the dimension size requested is larger than maximum dimension size supported (meaning, one of the nbDims is larger than CUDNN_DIM_MAX), or if destFromat is something other than…

### 3.2.98. cudnnSoftmaxForward()

```c
cudnnStatus_t cudnnSoftmaxForward(
    cudnnHandle_t                    handle,
    cudnnSoftmaxAlgorithm_t          algorithm,
    cudnnSoftmaxMode_t               mode,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *beta,
    const cudnnTensorDescriptor_t    yDesc,
    void                            *y)
```

All tensor formats are supported for all modes and algorithms with 4 and 5D tensors. Performance is expected to be highest with NCHW fully-packed tensors. For more than 5 dimensions tensors must be packed in their spatial dimensions.

#### Data Types

- CUDNN_DATA_FLOAT
- CUDNN_DATA_DOUBLE
- CUDNN_DATA_HALF
- CUDNN_DATA_BFLOAT16
- CUDNN_DATA_INT8

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algorithm`**：Input. Enumerant to specify the softmax algorithm.
- **`mode`**：Input. Enumerant to specify the softmax mode.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the input tensor and output tensors differ. The datatype of the input tensor and output tensors diffe…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.99. cudnnSpatialTfGridGeneratorForward()

```c
cudnnStatus_t cudnnSpatialTfGridGeneratorForward(
    cudnnHandle_t                               handle,
    const cudnnSpatialTransformerDescriptor_t   stDesc,
    const void                                 *theta,
    void                                       *grid)
```

Only 2D transformation is supported.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`theta`**：Input. Affine transformation matrix. It should be of size n*2*3 for a 2d transformation, where n is the number of images specified in stDesc.
- **`grid`**：Output. A grid of coordinates. It is of size n*h*w*2 for a 2d transformation, where n, h, w is specified in stDesc. In the 4th dimension, the first coordinate is x, and the second…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters grid or theta is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following examples of non-supported configurations: The dimension of the transformed tensor specified in stDe…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.100. cudnnSpatialTfSamplerForward()

```c
cudnnStatus_t cudnnSpatialTfSamplerForward(
    cudnnHandle_t                              handle,
    const cudnnSpatialTransformerDescriptor_t  stDesc,
    const void                                *alpha,
    const cudnnTensorDescriptor_t              xDesc,
    const void                                *x,
    const void                                *grid,
    const void                                *beta,
    cudnnTensorDescriptor_t                    yDesc,
    void                                      *y)
```

Only 2D transformation is supported.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*pri…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`grid`**：Input. A grid of coordinates generated by cudnnSpatialTfGridGeneratorForward().
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters x, y or grid is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following examples of non-supported configurations: The dimension of transformed tensor > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.101. cudnnTransformFilter()

```c
cudnnStatus_t cudnnTransformFilter(
	cudnnHandle_t handle,
	const cudnnTensorTransformDescriptor_t transDesc,                                    
	const void *alpha,                                           
	const cudnnFilterDescriptor_t srcDesc,                        
	const void *srcData,   
	const void *beta, 
	const cudnnFilterDescriptor_t destDesc, 
	void *destData);
```

This function copies the scaled data from the input filter srcDesc to the output tensor destDesc with a different layout. If the filter descriptors of srcDesc and destDesc have different dimensions, they must be consistent with folding and padding amount and order specified in transDesc.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`transDesc`**：Input. A descriptor containing the details of the requested filter transformation. For more information, refer to cudnnTensorTransformDescriptor_t.
- **`alpha, beta`**：Input. Pointers, in the host memory, to the scaling factors used to scale the data in the input tensor srcDesc. beta is used to scale the destination tensor, while alpha is used to…
- **`srcDesc, destDesc`**：Input. Handles to the previously initiated filter descriptors. srcDesc and destDesc must not overlap. For more information, refer to cudnnTensorDescriptor_t.
- **`srcData`**：Input. Pointers, in the host memory, to the data of the tensor described by srcDesc.
- **`destData`**：Output. Pointers, in the host memory, to the data of the tensor described by destDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：A parameter is uninitialized or initialized incorrectly, or the number of dimensions is different between srcDesc and destDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Also, in the folding and padding paths, any value other than A=1 and B=0 will result in a CUDNN_STATUS_NOT_SUPPORTED.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.102. cudnnTransformTensor()

```c
cudnnStatus_t cudnnTransformTensor(
    cudnnHandle_t                  handle,
    const void                    *alpha,
    const cudnnTensorDescriptor_t  xDesc,
    const void                    *x,
    const void                    *beta,
    const cudnnTensorDescriptor_t  yDesc,
    void                          *y)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*pri…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Pointer to data of the tensor described by the xDesc descriptor.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`y`**：Output. Pointer to data of the tensor described by the yDesc descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：The dimensions n, c, h, w or the dataType of the two tensor descriptors are different.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 3.2.103. cudnnTransformTensorEx()

```c
cudnnStatus_t cudnnTransformTensorEx(
	cudnnHandle_t handle,
	const cudnnTensorTransformDescriptor_t transDesc,                                    
	const void *alpha,                                           
	const cudnnTensorDescriptor_t srcDesc,                        
	const void *srcData,   
	const void *beta, 
	const cudnnTensorDescriptor_t destDesc, 
	void *destData);
```

This function copies the scaled data from the input tensor srcDesc to the output tensor destDesc with a different layout. The tensor descriptors of srcDesc and destDesc should have the same dimensions but need not have the same strides.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`transDesc`**：Input. A descriptor containing the details of the requested tensor transformation. For more information, refer to cudnnTensorTransformDescriptor_t.
- **`alpha, beta`**：Input. Pointers, in the host memory, to the scaling factors used to scale the data in the input tensor srcDesc. beta is used to scale the destination tensor, while alpha is used to…
- **`srcDesc, destDesc`**：Input. Handles to the previously initiated tensor descriptors. srcDesc and destDesc must not overlap. For more information, refer to cudnnTensorDescriptor_t.
- **`srcData`**：Input. Pointers, in the host memory, to the data of the tensor described by srcDesc.
- **`destData`**：Output. Pointers, in the host memory, to the data of the tensor described by destDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：A parameter is uninitialized or initialized incorrectly, or the number of dimensions is different between srcDesc and destDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Function does not support the provided configuration. Also, in the folding and padding paths, any value other than A=1 and B=0 will result in a CUDNN_STATUS_NOT_SUPPORTED.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Function failed to launch on the GPU.

---
上一章：[[cuDNN897-API-Ch02-APIChanges]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch04-OpsTrain]]
