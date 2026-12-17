---
title: cuDNN 9.4.0 API Reference 03 - cudnn_ops Library（第 1/4 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-ops-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 3 篇：cudnn_ops Library（第 1/4 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 3. cudnn_ops Library（第 1/4 部分）

> 官方頁面：API Reference › cudnn_ops Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## Data Type References

These are the data type references in the cudnn_ops library.

### Pointer To Opaque Struct Types

These are the pointers to the opaque struct types in the cudnn_ops library.

#### cudnnActivationDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnActivationDescriptor_t is a pointer to an opaque structure holding the description of an activation operation. cudnnCreateActivationDescriptor() is used to create one instance, and cudnnSetActivationDescriptor() must be used to initialize this instance.

#### cudnnCTCLossDescriptor_t

cudnnCTCLossDescriptor_t is a pointer to an opaque structure holding the description of a CTC loss operation. cudnnCreateCTCLossDescriptor() is used to create one instance, cudnnSetCTCLossDescriptor() is used to initialize this instance, and cudnnDestroyCTCLossDescriptor() is used to destroy this instance.

#### cudnnDropoutDescriptor_t

cudnnDropoutDescriptor_t is a pointer to an opaque structure holding the description of a dropout operation. cudnnCreateDropoutDescriptor() is used to create one instance, cudnnSetDropoutDescriptor() is used to initialize this instance, cudnnDestroyDropoutDescriptor() is used to destroy this instance, cudnnGetDropoutDescriptor() is used to query fields of a previously initializ…

#### cudnnFilterDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnFilterDescriptor_t is a pointer to an opaque structure holding the description of a filter dataset. cudnnCreateFilterDescriptor() is used to create one instance, and cudnnSetFilter4dDescriptor() or cudnnSetFilterNdDescriptor() must be used to initialize this instance.

#### cudnnLRNDescriptor_t

cudnnLRNDescriptor_t is a pointer to an opaque structure holding the parameters of a local response normalization. cudnnCreateLRNDescriptor() is used to create one instance, and the routine cudnnSetLRNDescriptor() must be used to initialize this instance.

#### cudnnOpTensorDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnOpTensorDescriptor_t is a pointer to an opaque structure holding the description of a Tensor Core operation, used as a parameter to cudnnOpTensor(). cudnnCreateOpTensorDescriptor() is used to create one instance, and cudnnSetOpTensorDescriptor() must be used to initialize this instance.

#### cudnnPoolingDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnPoolingDescriptor_t is a pointer to an opaque structure holding the description of a pooling operation. cudnnCreatePoolingDescriptor() is used to create one instance, and cudnnSetPoolingNdDescriptor() or cudnnSetPooling2dDescriptor() must be used to initialize this instance.

#### cudnnReduceTensorDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnReduceTensorDescriptor_t is a pointer to an opaque structure holding the description of a tensor reduction operation, used as a parameter to cudnnReduceTensor(). cudnnCreateReduceTensorDescriptor() is used to create one instance, and cudnnSetReduceTensorDescriptor() must be used to initialize this instance.

#### cudnnSpatialTransformerDescriptor_t

cudnnSpatialTransformerDescriptor_t is a pointer to an opaque structure holding the description of a spatial transformation operation. cudnnCreateSpatialTransformerDescriptor() is used to create one instance, cudnnSetSpatialTransformerNdDescriptor() is used to initialize this instance, and cudnnDestroySpatialTransformerDescriptor() is used to destroy this instance.

#### cudnnTensorDescriptor_t

cudnnTensorDescriptor_t is a pointer to an opaque structure holding the description of a generic n-D dataset. cudnnCreateTensorDescriptor() is used to create one instance, and one of the routines cudnnSetTensorNdDescriptor(), cudnnSetTensor4dDescriptor(), or cudnnSetTensor4dDescriptorEx() must be used to initialize this instance.

#### cudnnTensorTransformDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnTensorTransformDescriptor_t is an opaque structure containing the description of the tensor transform. Use the cudnnCreateTensorTransformDescriptor() function to create an instance of this descriptor, and cudnnDestroyTensorTransformDescriptor() function to destroy a previously created instance.

### Enumeration Types

These are the enumeration types in the cudnn_ops library.

#### cudnnBatchNormMode_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnBatchNormMode_t is an enumerated type used to specify the mode of operation in cudnnBatchNormalizationForwardInference(), cudnnBatchNormalizationForwardTraining(), cudnnBatchNormalizationBackward(), and cudnnDeriveBNTensorDescriptor() routines.

Values

- **`CUDNN_BATCHNORM_PER_ACTIVATION`**：Normalization is performed per-activation. This mode is intended to be used after the non-convolutional network layers. In this mode, the tensor dimensions of bnBias and bnScale and the parameters used in the cudnnBatchNormalization* functi…
- **`CUDNN_BATCHNORM_SPATIAL`**：Normalization is performed over N+spatial dimensions. This mode is intended for use after convolutional layers (where spatial invariance is desired). In this mode, the bnBias and bnScale tensor dimensions are 1xCx1x1.
- **`CUDNN_BATCHNORM_SPATIAL_PERSISTENT`**：This mode is similar to CUDNN_BATCHNORM_SPATIAL but it can be faster for some tasks. An optimized path may be selected for CUDNN_DATA_FLOAT and CUDNN_DATA_HALF types, compute capability 6.0 or higher for the following two batch normalizatio…
NCHW Mode Only This mode may use a scaled atomic integer reduction that is deterministic but imposes more restrictions on the input data range. When a numerical overflow occurs, the algorithm may produce NaN-s or Inf-s (infinity) in output buffers.

When Inf-s/NaN-s are present in the input data, the output in this mode is the same as from a pure floating-point implementation.

For finite but very large input values, the algorithm may encounter overflows more frequently due to a lower dynamic range and emit Inf-s/NaN-s while CUDNN_BATCHNORM_SPATIAL will produce finite results. The user can invoke cudnnQueryRuntimeError() to check if a numerical overflow occurred in this mode.

#### cudnnBatchNormOps_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnBatchNormOps_t is an enumerated type used to specify the mode of operation in cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(), cudnnBatchNormalizationForwardTrainingEx(), cudnnGetBatchNormalizationBackwardExWorkspaceSize(), cudnnBatchNormalizationBackwardEx(), and cudnnGetBatchNormalizationTrainingExReserveSpaceSize() functions.

Values

- **`CUDNN_BATCHNORM_OPS_BN`**：Only batch normalization is performed, per-activation.
- **`CUDNN_BATCHNORM_OPS_BN_ACTIVATION`**：First, the batch normalization is performed, and then the activation is performed.
- **`CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION`**：Performs the batch normalization, then element-wise addition, followed by the activation operation.

#### cudnnConvolutionBwdDataAlgo_t

cudnnConvolutionBwdDataAlgo_t is an enumerated type that exposes the different algorithms available to execute the backward data convolution operation.

Values

- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_0`**：This algorithm expresses the convolution as a sum of matrix products without actually explicitly forming the matrix that holds the input tensor data. The sum is done using the atomic add operation, thus the results are non-deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_1`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT`**：This algorithm uses a Fast-Fourier Transform approach to compute the convolution. A significant memory workspace is needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach but splits the inputs into tiles. A significant memory workspace is needed to store intermediate results but less than CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT for large size images. The re…
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD`**：This algorithm uses the Winograd Transform approach to compute the convolution. A reasonably sized workspace is needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results. The results are deterministic.

#### cudnnConvolutionBwdFilterAlgo_t

cudnnConvolutionBwdFilterAlgo_t is an enumerated type that exposes the different algorithms available to execute the backward filter convolution operation.

Values

- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0`**：This algorithm expresses the convolution as a sum of matrix products without actually explicitly forming the matrix that holds the input tensor data. The sum is done using the atomic add operation, thus the results are non-deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution. A significant workspace is needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3`**：This algorithm is similar to CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 but uses some small workspace to precompute some indices. The results are also non-deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results. The results are deterministic.
- **`CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution but splits the input tensor into tiles. A significant workspace may be needed to store intermediate results. The results are deterministic.

#### cudnnConvolutionFwdAlgo_t

cudnnConvolutionFwdAlgo_t is an enumerated type that exposes the different algorithms available to execute the forward convolution operation.

Values

- **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data.
- **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PPRECOMP_GEMM`**：This algorithm expresses the convolution as a matrix product without actually explicitly forming the matrix that holds the input tensor data, but still needs some memory workspace to precompute some indices in order to facilitate the implic…
- **`CUDNN_CONVOLUTION_FWD_ALGO_GEMM`**：This algorithm expresses convolution as an explicit matrix product. A significant memory workspace is needed to store the matrix that holds the input tensor data.
- **`CUDNN_CONVOLUTION_FWD_ALGO_DIRECT`**：This algorithm expresses the convolution as a direct convolution (for example, without implicitly or explicitly doing a matrix multiplication).
- **`CUDNN_CONVOLUTION_FWD_ALGO_FFT`**：This algorithm uses the Fast-Fourier Transform approach to compute the convolution. A significant memory workspace is needed to store intermediate results.
- **`CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING`**：This algorithm uses the Fast-Fourier Transform approach but splits the inputs into tiles. A significant memory workspace is needed to store intermediate results but less than CUDNN_CONVOLUTION_FWD_ALGO_FFT for large size images.
- **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD`**：This algorithm uses the Winograd Transform approach to compute the convolution. A reasonably sized workspace is needed to store intermediate results.
- **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED`**：This algorithm uses the Winograd Transform approach to compute the convolution. A significant workspace may be needed to store intermediate results.

#### cudnnCTCLossAlgo_t

cudnnCTCLossAlgo_t is an enumerated type that exposes the different algorithms available to execute the CTC loss operation.

Values

- **`CUDNN_CTC_LOSS_ALGO_DETERMINISTIC`**：Results are guaranteed to be reproducible.
- **`CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC`**：Results are not guaranteed to be reproducible.

#### cudnnDeterminism_t

cudnnDeterminism_t is an enumerated type used to indicate if the computed results are deterministic (reproducible). For more information, refer to Reproducibility (Determinism).

Values

- **`CUDNN_NON_DETERMINISTIC`**：Results are not guaranteed to be reproducible.
- **`CUDNN_DETERMINISTIC`**：Results are guaranteed to be reproducible.

#### cudnnDivNormMode_t

cudnnDivNormMode_t is an enumerated type used to specify the mode of operation in cudnnDivisiveNormalizationForward() and cudnnDivisiveNormalizationBackward().

Values

- **`CUDNN_DIVNORM_PRECOMPUTED_MEANS`**：The means tensor data pointer is expected to contain means or other kernel convolution values precomputed by the user. The means pointer can also be NULL, in that case, it’s considered to be filled with zeroes. This is equivalent to spatial…

#### cudnnFoldingDirection_t

cudnnFoldingDirection_t is an enumerated type used to select the folding direction. For more information, refer to cudnnTensorTransformDescriptor_t.

Data Member

- **`CUDNN_TRANSFORM_FOLD = 0U`**：Selects folding.
- **`CUDNN_TRANSFORM_UNFOLD = 1U`**：Selects unfolding.

#### cudnnIndicesType_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnIndicesType_t is an enumerated type used to indicate the data type for the indices to be computed by the cudnnReduceTensor() routine. This enumerated type is used as a field for the cudnnReduceTensorDescriptor_t descriptor.

Values

- **`CUDNN_32BIT_INDICES`**：Compute unsigned int indices.
- **`CUDNN_64BIT_INDICES`**：Compute unsigned long indices.
- **`CUDNN_16BIT_INDICES`**：Compute unsigned short indices.
- **`CUDNN_8BIT_INDICES`**：Compute unsigned char indices.

#### cudnnLRNMode_t

cudnnLRNMode_t is an enumerated type used to specify the mode of operation in cudnnLRNCrossChannelForward() and cudnnLRNCrossChannelBackward().

Values

- **`CUDNN_LRN_CROSS_CHANNEL_DIM1`**：LRN computation is performed across the tensor’s dimension dimA[1].

#### cudnnNormAlgo_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnNormAlgo_t is an enumerated type used to specify the algorithm to execute the normalization operation.

Values

- **`CUDNN_NORM_ALGO_STANDARD`**：Standard normalization is performed.
- **`CUDNN_NORM_ALGO_PERSIST`**：This mode is similar to CUDNN_NORM_ALGO_STANDARD, however it only supports CUDNN_NORM_PER_CHANNEL and can be faster for some tasks. An optimized path may be selected for CUDNN_DATA_FLOAT and CUDNN_DATA_HALF types, compute capability 6.0 or…
NCHW Mode Only This mode may use a scaled atomic integer reduction that is deterministic but imposes more restrictions on the input data range. When a numerical overflow occurs, the algorithm may produce NaN-s or Inf-s (infinity) in output buffers.

When Inf-s/NaN-s are present in the input data, the output in this mode is the same as from a pure floating-point implementation.

For finite but very large input values, the algorithm may encounter overflows more frequently due to a lower dynamic range and emit Inf-s/NaN-s while CUDNN_NORM_ALGO_STANDARD will produce finite results. The user can invoke cudnnQueryRuntimeError() to check if a numerical overflow occurred in this mode.

#### cudnnNormMode_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnNormMode_t is an enumerated type used to specify the mode of operation in cudnnNormalizationForwardInference(), cudnnNormalizationForwardTraining(), cudnnBatchNormalizationBackward(), cudnnGetNormalizationForwardTrainingWorkspaceSize(), cudnnGetNormalizationBackwardWorkspaceSize(), and cudnnGetNormalizationTrainingReserveSpaceSize() routines.

Values

- **`CUDNN_NORM_PER_ACTIVATION`**：Normalization is performed per-activation. This mode is intended to be used after the non-convolutional network layers. In this mode, the tensor dimensions of normBias and normScale and the parameters used in the cudnnNormalization* functio…
- **`CUDNN_NORM_PER_CHANNEL`**：Normalization is performed per-channel over N+spatial dimensions. This mode is intended for use after convolutional layers (where spatial invariance is desired). In this mode, the normBias and normScale tensor dimensions are 1xCx1x1.

#### cudnnNormOps_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnNormOps_t is an enumerated type used to specify the mode of operation in cudnnGetNormalizationForwardTrainingWorkspaceSize(), cudnnNormalizationForwardTraining(), cudnnGetNormalizationBackwardWorkspaceSize(), cudnnNormalizationBackward(), and cudnnGetNormalizationTrainingReserveSpaceSize() functions.

Values

- **`CUDNN_NORM_OPS_NORM`**：Only normalization is performed.
- **`CUDNN_NORM_OPS_NORM_ACTIVATION`**：First, the normalization is performed, then the activation is performed.
- **`CUDNN_NORM_OPS_NORM_ADD_ACTIVATION`**：Performs the normalization, then element-wise addition, followed by the activation operation.

#### cudnnOpTensorOp_t

cudnnOpTensorOp_t is an enumerated type used to indicate the Tensor Core operation to be used by the cudnnOpTensor() routine. This enumerated type is used as a field for the cudnnOpTensorDescriptor_t descriptor.

Values

- **`CUDNN_OP_TENSOR_ADD`**：The operation to be performed is addition.
- **`CUDNN_OP_TENSOR_MUL`**：The operation to be performed is multiplication.
- **`CUDNN_OP_TENSOR_MIN`**：The operation to be performed is a minimum comparison.
- **`CUDNN_OP_TENSOR_MAX`**：The operation to be performed is a maximum comparison.
- **`CUDNN_OP_TENSOR_SQRT`**：The operation to be performed is square root, performed on only the A tensor.
- **`CUDNN_OP_TENSOR_NOT`**：The operation to be performed is negation, performed on only the A tensor.

#### cudnnPoolingMode_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnPoolingMode_t is an enumerated type passed to cudnnSetPooling2dDescriptor() to select the pooling method to be used by cudnnPoolingForward() and cudnnPoolingBackward().

Values

- **`CUDNN_POOLING_MAX`**：The maximum value inside the pooling window is used.
- **`CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING`**：Values inside the pooling window are averaged. The number of elements used to calculate the average includes spatial locations falling in the padding region.
- **`CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING`**：Values inside the pooling window are averaged. The number of elements used to calculate the average excludes spatial locations falling in the padding region.
- **`CUDNN_POOLING_MAX_DETERMINISTIC`**：The maximum value inside the pooling window is used. The algorithm used is deterministic.

#### cudnnReduceTensorIndices_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnReduceTensorIndices_t is an enumerated type used to indicate whether indices are to be computed by the cudnnReduceTensor() routine. This enumerated type is used as a field for the cudnnReduceTensorDescriptor_t descriptor.

Values

- **`CUDNN_REDUCE_TENSOR_NO_INDICES`**：Do not compute indices.
- **`CUDNN_REDUCE_TENSOR_FLATTENED_INDICES`**：Compute indices. The resulting indices are relative, and flattened.

#### cudnnSamplerType_t

cudnnSamplerType_t is an enumerated type passed to cudnnSetSpatialTransformerNdDescriptor() to select the sampler type to be used by cudnnSpatialTfSamplerForward() and cudnnSpatialTfSamplerBackward().

Values

- **`CUDNN_SAMPLER_BILINEAR`**：Selects the bilinear sampler.

#### cudnnSoftmaxAlgorithm_t

cudnnSoftmaxAlgorithm_t is used to select an implementation of the softmax function used in cudnnSoftmaxForward() and cudnnSoftmaxBackward().

Values

- **`CUDNN_SOFTMAX_FAST`**：This implementation applies the straightforward softmax operation.
- **`CUDNN_SOFTMAX_ACCURATE`**：This implementation scales each point of the softmax input domain by its maximum value to avoid potential floating point overflows in the softmax evaluation.
- **`CUDNN_SOFTMAX_LOG`**：This entry performs the log softmax operation, avoiding overflows by scaling each point in the input domain as in CUDNN_SOFTMAX_ACCURATE.

#### cudnnSoftmaxMode_t

cudnnSoftmaxMode_t is used to select over which data the cudnnSoftmaxForward() and cudnnSoftmaxBackward() are computing their results.

Values

CUDNN_SOFTMAX_MODE_INSTANCE The softmax operation is computed per image (N) across the dimensions C,H,W.

CUDNN_SOFTMAX_MODE_CHANNEL The softmax operation is computed per spatial location (H,W) per image (N) across dimension C.

## API Functions

These are the API functions in the cudnn_ops library.

### cudnnActivationBackward()

This function has been deprecated in cuDNN 9.0.

This routine computes the gradient of a neuron activation function.

```c
cudnnStatus_t cudnnActivationBackward(
    cudnnHandle_t                    handle,
    cudnnActivationDescriptor_t      activationDesc,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    yDesc,
    const void                      *y,
    const cudnnTensorDescriptor_t    dyDesc,
    const void                      *dy,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *beta,
    const cudnnTensorDescriptor_t    dxDesc,
    void                            *dx)
```

In-place operation is allowed for this routine; meaning dy and dx pointers may be equal. However, this requires the corresponding tensor descriptors to be identical (particularly, the strides of the input and output must match for an in-place operation to be allowed).

All tensor formats are supported for 4 and 5 dimensions, however, the best performance is obtained when the strides of yDesc and xDesc are equal and HW-packed. For more than 5 dimensions the tensors must have their spatial dimensions packed.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`activationDesc`**：Input. Activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`xDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the output tensor descriptor xDesc.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The strides nStride, cStride, hStride, wStride of the input differential tensor and output differential tensor differ and in-place operation is used.
- The strides nStride, cStride, hStride, wStride of the input differential tensor and output differential tensor differ and in-place operation is used.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following for some examples of non-supported configurations: The dimensions n, c, h, and w of the input tensor and output tensor differ. The datatype of the input tensor…
- The dimensions n, c, h, and w of the input tensor and output tensor differ.
- The datatype of the input tensor and output tensor differs.
- The strides nStride, cStride, hStride, and wStride of the input tensor and the input differential tensor differ.
- The strides nStride, cStride, hStride, and wStride of the output tensor and the output differential tensor differ.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnActivationForward()

This function has been deprecated in cuDNN 9.0.

This routine applies a specified neuron activation function element-wise over each input value.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`activationDesc`**：Input. Activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The parameter mode has an invalid enumerant value. The dimensions n, c, h, w of the input tensor and output tensor differ. The datatype of the input tensor and output tensor differs. The str…
- The parameter mode has an invalid enumerant value.
- The dimensions n, c, h, w of the input tensor and output tensor differ.
- The datatype of the input tensor and output tensor differs.
- The strides nStride, cStride, hStride, wStride of the input tensor and output tensor differ and in-place operation is used (meaning, x and y pointers are equal).
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnAddTensor()

This function has been deprecated in cuDNN 9.0.

This function adds the scaled values of a bias tensor to another tensor. Each dimension of the bias tensor A must match the corresponding dimension of the destination tensor C or must be equal to 1. In the latter case, the same value from the bias tensor for those dimensions will be used to blend into the C tensor.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with the prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*priorDstValue For more information, refer to Scaling Parame…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`aDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`A`**：Input. Pointer to data of the tensor described by the aDesc descriptor.
- **`cDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：The dimensions of the bias tensor refer to an amount of data that is incompatible with the output tensor dimensions or the dataType of the two tensor descriptors are different.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnBatchNormalizationBackward()

This function has been deprecated in cuDNN 9.0.

This function performs the backward batch normalization layer computation. This layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

```c
cudnnStatus_t cudnnBatchNormalizationBackward(
    cudnnHandle_t                    handle,
    cudnnBatchNormMode_t             mode,
    const void                      *alphaDataDiff,
    const void                      *betaDataDiff,
    const void                      *alphaParamDiff,
    const void                      *betaParamDiff,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const cudnnTensorDescriptor_t    dyDesc,
    const void                      *dy,
    const cudnnTensorDescriptor_t    dxDesc,
    void                            *dx,
    const cudnnTensorDescriptor_t    bnScaleBiasDiffDesc,
    const void                      *bnScale,
    void                            *resultBnScaleDiff,
    void                            *resultBnBiasDiff,
    double                           epsilon,
    const void                      *savedMean,
    const void                      *savedInvVariance)
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, backpropagation, and inference.

Higher performance can be obtained when HW-packed tensors are used for all of x, dy, and dx.

For more information, refer to cudnnDeriveBNTensorDescriptor() for the secondary tensor descriptor generation for the parameters used in this function.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows: dstValue = alphaDataDiff[0]*resultValue + betaDataDiff[0]*priorDstValue For more information,…
```c
dstValue = alphaDataDiff[0]*resultValue + betaDataDiff[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs resultBnScaleDiff and resultBnBiasDiff with prior values in the destination tensor as follows: dstValue = alphaParamDiff[0]*resultValue + betaParamDiff[…
```c
dstValue = alphaParamDiff[0]*resultValue + betaParamDiff[0]*priorDstValue
```

- **`xDesc, dxDesc, dyDesc`**：Inputs. Handles to the previously initialized tensor descriptors.
- **`*x`**：Inputs. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x data.
- **`*dy`**：Inputs. Data pointer to GPU memory associated with the tensor descriptor dyDesc, for the backpropagated differential dy input.
- **`*dx`**：Inputs/Outputs. Data pointer to GPU memory associated with the tensor descriptor dxDesc, for the resulting differential output with respect to x.
- **`bnScaleBiasDiffDesc`**：Input. Shared tensor descriptor for the following five tensors: bnScale, resultBnScaleDiff, resultBnBiasDiff, savedMean, and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. For more informati…
- **`*bnScale`**：Input. Pointer in the device memory for the batch normalization scale parameter (in the original paper the quantity scale is referred to as gamma). Note The bnBias parameter is not needed for this layer’s computation.
- **`resultBnScaleDiff, resultBnBiasDiff`**：Outputs. Pointers in device memory for the resulting scale and bias differentials computed by this routine. Note that these scale and bias gradients are weight gradients specific to this batch normalization operation, and by definition are…
- **`epsilon`**：Input. Epsilon value used in batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value should be used in forward and backward functions.
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results that were computed during the forward pass. For this to work correctly, the layer’s x and bnScale data have to remain unchanged until this backward function is called.…
Supported Configurations

This function supports the following combinations of data types for various descriptors.

| Data Type Configurations Supported | xDesc Data Type | bnScaleBiasMeanVarDesc Data Type | alpha, beta Data Type | yDesc Data Type |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alpha, beta, x, dy, dx, bnScale, resultBnScaleDiff, and resultBnBiasDiff is NULL. The number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the ran…
- Any of the pointers alpha, beta, x, dy, dx, bnScale, resultBnScaleDiff, and resultBnBiasDiff is NULL.
- The number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- bnScaleBiasDiffDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of savedMean, savedInvVariance pointers is NULL.
- epsilon value is less than CUDNN_BN_MIN_EPSILON.
- Dimensions or data types mismatch for any pair of xDesc, dyDesc, or dxDesc.

### cudnnBatchNormalizationBackwardEx()

This function has been deprecated in cuDNN 9.0.

This function is an extension of the cudnnBatchNormalizationBackward() for performing the backward batch normalization layer computation with a fast NHWC semi-persistent kernel.

```c
cudnnStatus_t cudnnBatchNormalizationBackwardEx (
    cudnnHandle_t                       handle,
    cudnnBatchNormMode_t                mode,
    cudnnBatchNormOps_t                 bnOps,
    const void                          *alphaDataDiff,
    const void                          *betaDataDiff,
    const void                          *alphaParamDiff,
    const void                          *betaParamDiff,
    const cudnnTensorDescriptor_t       xDesc,
    const void                          *xData,
    const cudnnTensorDescriptor_t       yDesc,
    const void                          *yData,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                          *dyData,
    const cudnnTensorDescriptor_t       dzDesc,
    void                                *dzData,
    const cudnnTensorDescriptor_t       dxDesc,
    void                                *dxData,
    const cudnnTensorDescriptor_t       dBnScaleBiasDesc,
    const void                          *bnScaleData,
    const void                          *bnBiasData,
    void                                *dBnScaleData,
    void                                *dBnBiasData,
    double                              epsilon,
...
```

This API will trigger the new semi-persistent NHWC kernel when the following conditions are true:

- All tensors, namely, x, y, dz, dy, and dx must be NHWC-fully packed, and must be of the type CUDNN_DATA_HALF.
- The input parameter mode must be set to CUDNN_BATCHNORM_SPATIAL_PERSISTENT.
- Before cuDNN version 8.2.0, the tensor C dimension should always be a multiple of 4. After 8.2.0, the tensor C dimension should be a multiple of 4 only when bnOps is CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION.
- workspace is not NULL.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationBackwardExWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
- The content in reserveSpace stored by cudnnBatchNormalizationForwardTrainingEx() must be preserved.
If workspace is NULL and workSpaceSizeInBytes of zero is passed in, this API will function exactly like the non-extended function cudnnBatchNormalizationBackward().

This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The bnOps input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation, or batch normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, and dx.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation. Currently, CUDNN_BATCHNORM_OPS_BN_ACTIVATION and CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this f…
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scalin…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs dBnScaleData and dBnBiasData with prior values in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more in…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *x, yDesc, *yData, dyDesc, *dyData`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, backpropagated gradient input dy, the original forward output y data. yDesc and yData are not needed if bnOps is set to CUDNN_BATCHNORM_OPS_BN, users may p…
- **`dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz, and dx. dzDesc is not needed when bnOps is CUDNN_BATCHNORM_OPS_BN or CUDNN_BATCHNORM_OPS_BN_ACTIVATION, users may pass NULL. For more informat…
- **`*dzData, *dxData`**：Outputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz, and dx. *dzData is not needed when bnOps is CUDNN_BATCHNORM_OPS_BN or CUDNN_BATCHNORM_OPS_BN_ACTIVATION, users may pass NULL. For more inform…
- **`dBnScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. For more information, refer to cudnnDeriveBNTensorDescriptor(). The dimensions for this tens…
- **`*bnScaleData`**：Input. Pointer in the device memory for the batch normalization scale parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, the quantity scale is referred to as gamma).
- **`*bnBiasData`**：Input. Pointers in the device memory for the batch normalization bias parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta). This parameter is used…
- **`*dBnScaleData, *dBnBiasData`**：Outputs. Pointers in the device memory for the gradients of bnScaleData and bnBiasData, respectively.
- **`epsilon`**：Input. Epsilon value used in batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value should be used in forward and backward functions.
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer’s x and bnScaleData, bnBiasData data has to remain unchanged until this backward function is cal…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then this activation is used, otherwise the user may pass NULL.
- **`workspace`**：Input. Pointer to the GPU workspace. If workspace is NULL and workSpaceSizeInBytes of zero is passed in, then this API will function exactly like the non-extended function cudnnBatchNormalizationBackward().
- **`workSpaceSizeInBytes`**：Input. The size of the workspace. It must be large enough to trigger the fast NHWC semi-persistent kernel by this function.
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. It must be equal or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
Supported Configurations

This function supports the following combinations of data types for various descriptors.

| Data Type Configurations Supported | xDesc Data Type | bnScaleBiasMeanVarDesc Data Type | alpha, beta Data Type | yDesc Data Type |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, bnScale, resultBnScaleDiff, and resultBnBiasDiff is NULL. The number of xDesc, yDesc, or dxDesc ten…
- Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, bnScale, resultBnScaleDiff, and resultBnBiasDiff is NULL.
- The number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- dBnScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of savedMean, savedInvVariance pointers is NULL.
- epsilon value is less than CUDNN_BN_MIN_EPSILON.
- Dimensions or data types mismatch for any pair of xDesc, dyDesc, and dxDesc.

### cudnnBatchNormalizationForwardInference()

This function has been deprecated in cuDNN 9.0.

This function performs the forward batch normalization layer computation for the inference phase. This layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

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

The input transformation performed by this function is defined as:

```c
y = beta*y + alpha *[bnBias + (bnScale * (x-estimatedMean)/sqrt(epsilon + estimatedVariance)]
```

The epsilon value has to be the same during training, backpropagation and inference.

For the training phase, refer to cudnnBatchNormalizationForwardTraining().

Higher performance can be obtained when HW-packed tensors are used for all of x and dx.

For more information, refer to cudnnDeriveBNTensorDescriptor() for the secondary tensor descriptor generation for the parameters used in this function.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Handles to the previously initialized tensor descriptors.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Input/Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the batch normalization layer.
- **`bnScaleBiasMeanVarDesc, bnScale, bnBias`**：Inputs. Tensor descriptors and pointers in device memory for the batch normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to a…
- **`estimatedMean, estimatedVariance`**：Inputs. Mean and variance tensors (these have the same descriptor as the bias and scale). The resultRunningMean and resultRunningVariance, accumulated during the training phase from the cudnnBatchNormalizationForwardTraining() call, should…
- **`epsilon`**：Input. Epsilon value used in batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value should be used in forward and backward functions.
Supported Configurations

This function supports the following combinations of data types for various descriptors.

| Data Type Configurations Supported | xDesc Data Type | bnScaleBiasMeanVarDesc Data Type | alpha, beta Data Type | yDesc Data Type |
|---|---|---|---|---|
| INT8_CONFIG | CUDNN_DATA_INT8 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_INT8 |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScale, bnBias, estimatedMean, and estimatedInvVariance is NULL. The number of xDesc or yDesc tensor descriptor dimensions is not within the range of…
- One of the pointers alpha, beta, x, y, bnScale, bnBias, estimatedMean, and estimatedInvVariance is NULL.
- The number of xDesc or yDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported.)
- bnScaleBiasMeanVarDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- epsilon value is less than CUDNN_BN_MIN_EPSILON.
- Dimensions or data types mismatch for xDesc, yDesc.

### cudnnBatchNormalizationForwardTraining()

This function has been deprecated in cuDNN 9.0.

This function performs the forward batch normalization layer computation for the training phase. This layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

```c
cudnnStatus_t cudnnBatchNormalizationForwardTraining(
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
    double                           exponentialAverageFactor,
    void                            *resultRunningMean,
    void                            *resultRunningVariance,
    double                           epsilon,
    void                            *resultSaveMean,
    void                            *resultSaveInvVariance)
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, backpropagation, and inference.

For the inference phase, use cudnnBatchNormalizationForwardInference().

Higher performance can be obtained when HW-packed tensors are used for both x and y.

Refer to cudnnDeriveBNTensorDescriptor() for the secondary tensor descriptor generation for the parameters used in this function.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Tensor descriptors and pointers in device memory for the layer’s x and y data. For more information, refer to cudnnTensorDescriptor_t.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the batch normalization layer.
- **`bnScaleBiasMeanVarDesc`**：Input. Shared tensor descriptor desc for the secondary tensor that was derived by cudnnDeriveBNTensorDescriptor(). The dimensions for this tensor descriptor are dependent on the normalization mode.
- **`bnScale, bnBias`**：Inputs. Pointers in device memory for the batch normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta and scale as gam…
- **`exponentialAverageFactor`**：Input. Factor used in the moving average computation as follows: runningMean = runningMean*(1-factor) + newMean*factor Use a factor=1/(1+n) at N-th call to the function to get the Cumulative Moving Average (CMA) behavior, for example: CMA[n…
```c
runningMean = runningMean*(1-factor) + newMean*factor
```

```c
CMA[n] = (x[1]+...+x[n])/n
```

```c
CMA[n+1] = (n*CMA[n]+x[n+1])/(n+1)
= ((n+1)*CMA[n]-CMA[n])/(n+1) + x[n+1]/(n+1)
= CMA[n]*(1-1/(n+1))+x[n+1]*1/(n+1)
= CMA[n]*(1-factor) + x(n+1)*factor
```

- **`resultRunningMean, resultRunningVariance`**：Inputs/Outputs. Running mean and variance tensors (these have the same descriptor as the bias and scale). Both of these pointers can be NULL but only at the same time. The value stored in resultRunningVariance (or passed as an input in infe…
- **`epsilon`**：Input. Epsilon value used in the batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value should be used in forward and backward functions.
- **`resultSaveMean, resultSaveInvVariance`**：Outputs. Optional cache to save intermediate results computed during the forward pass. These buffers can be used to speed up the backward pass when supplied to the cudnnBatchNormalizationBackward() function. The intermediate results stored…
Supported Configurations

This function supports the following combinations of data types for various descriptors.

| Data Type Configurations Supported | xDesc Data Type | bnScaleBiasMeanVarDesc Data Type | alpha, beta Data Type | yDesc Data Type |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScale, and bnBias is NULL. The number of xDesc or yDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are sup…
- One of the pointers alpha, beta, x, y, bnScale, and bnBias is NULL.
- The number of xDesc or yDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported.)
- bnScaleBiasMeanVarDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of resultSaveMean, resultSaveInvVariance pointers are NULL.
- Exactly one of resultRunningMean, resultRunningInvVariance pointers are NULL.
- epsilon value is less than CUDNN_BN_MIN_EPSILON.
- Dimensions or data types mismatch for xDesc, yDesc.

---
上一篇：[[cuDNN940-API-Ch02-GraphLibrary-P3]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch03-OpsLibrary-P2]]
