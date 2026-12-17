---
title: cuDNN 9.4.0 API Reference 03 - cudnn_ops Library（第 2/4 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-ops-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 3 篇：cudnn_ops Library（第 2/4 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 3. cudnn_ops Library（第 2/4 部分）

> 官方頁面：API Reference › cudnn_ops Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnBatchNormalizationForwardTrainingEx()

This function has been deprecated in cuDNN 9.0.

This function is an extension of the cudnnBatchNormalizationForwardTraining() for performing the forward batch normalization layer computation.

```c
cudnnStatus_t cudnnBatchNormalizationForwardTrainingEx(
    cudnnHandle_t                       handle,
    cudnnBatchNormMode_t                mode,
    cudnnBatchNormOps_t                 bnOps,
    const void                          *alpha,
    const void                          *beta,
    const cudnnTensorDescriptor_t       xDesc,
    const void                          *xData,
    const cudnnTensorDescriptor_t       zDesc,
    const void                          *zData,
    const cudnnTensorDescriptor_t       yDesc,
    void                                *yData,
    const cudnnTensorDescriptor_t       bnScaleBiasMeanVarDesc,
    const void                          *bnScaleData,
    const void                          *bnBiasData,
    double                              exponentialAverageFactor,
    void                                *resultRunningMeanData,
    void                                *resultRunningVarianceData,
    double                              epsilon,
    void                                *saveMean,
    void                                *saveInvVariance,
    const cudnnActivationDescriptor_t   activationDesc,
    void                                *workspace,
    size_t                              workSpaceSizeInBytes
...
```

This API will trigger the new semi-persistent NHWC kernel when the following conditions are true:

- All tensors, namely, x, y, dz, dy, and dx must be NHWC-fully packed and must be of the type CUDNN_DATA_HALF.
- The input parameter mode must be set to CUDNN_BATCHNORM_SPATIAL_PERSISTENT.
- workspace is not NULL.
- Before cuDNN version 8.2.0, the tensor C dimension should always be a multiple of 4. After 8.2.0, the tensor C dimension should be a multiple of 4 only when bnOps is CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
- The content in reserveSpace stored by cudnnBatchNormalizationForwardTrainingEx() must be preserved.
If workspace is NULL and workSpaceSizeInBytes of zero is passed in, this API will function exactly like the non-extended function cudnnBatchNormalizationForwardTraining().

This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The bnOps input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation, or batch normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, and dx.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation…
- **`*alpha, *beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *xData, zDesc, *zData, yDesc, *yData`**：Inputs. Tensor descriptors and pointers in device memory for the layer’s input x and output y, and for the optional z tensor input for residual addition to the result of the batch normalization operation, prior to the activation. The option…
- **`bnScaleBiasMeanVarDesc`**：Input. Shared tensor descriptor desc for the secondary tensor that was derived by cudnnDeriveBNTensorDescriptor(). The dimensions for this tensor descriptor are dependent on the normalization mode.
- **`*bnScaleData, *bnBiasData`**：Inputs. Pointers in the device memory for the batch normalization scale and bias data. In the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta and scale as gamma…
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

- **`*resultRunningMeanData, *resultRunningVarianceData`**：Inputs/Outputs. Pointers to the running mean and running variance data. Both these pointers can be NULL but only at the same time. The value stored in resultRunningVarianceData (or passed as an input in inference mode) is the sample varianc…
- **`epsilon`**：Input. Epsilon value used in the batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value should be used in forward and backward functions.
- **`*saveMean, *saveInvVariance`**：Outputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer’s x and bnScaleData, bnBiasData data has to remain unchanged until this backward function is ca…
- **`activationDesc`**：Input. The tensor descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then this activation is used, otherwise user may pass NULL.
- **`*workspace, workSpaceSizeInBytes`**：Inputs. *workspace is a pointer to the GPU workspace, and workSpaceSizeInBytes is the size of the workspace. When *workspace is not NULL and *workSpaceSizeInBytes is large enough, and the tensor layout is NHWC and the data type configuratio…
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. Must be equal or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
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
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScaleData, and bnBiasData is NULL. The number of xDesc or yDesc tensor descriptor dimensions is not within the [4,5] range (only 4D and 5D tensors ar…
- One of the pointers alpha, beta, x, y, bnScaleData, and bnBiasData is NULL.
- The number of xDesc or yDesc tensor descriptor dimensions is not within the [4,5] range (only 4D and 5D tensors are supported.)
- bnScaleBiasMeanVarDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of saveMean, saveInvVariance pointers are NULL.
- Exactly one of resultRunningMeanData, resultRunningInvVarianceData pointers are NULL.
- epsilon value is less than CUDNN_BN_MIN_EPSILON.
- Dimensions or data types mismatch for xDesc and yDesc.

### cudnnCreateActivationDescriptor()

This function creates an activation descriptor object by allocating the memory needed to hold its opaque structure. For more information, refer to cudnnActivationDescriptor_t.

```c
cudnnStatus_t cudnnCreateActivationDescriptor(
        cudnnActivationDescriptor_t   *activationDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateDropoutDescriptor()

This function creates a generic dropout descriptor object by allocating the memory needed to hold its opaque structure. For more information, refer to cudnnDropoutDescriptor_t.

```c
cudnnStatus_t cudnnCreateDropoutDescriptor(
    cudnnDropoutDescriptor_t    *dropoutDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateFilterDescriptor()

This function has been deprecated in cuDNN 9.0.

This function creates a filter descriptor object by allocating the memory needed to hold its opaque structure. For more information, refer to cudnnFilterDescriptor_t.

```c
cudnnStatus_t cudnnCreateFilterDescriptor(
    cudnnFilterDescriptor_t *filterDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateLRNDescriptor()

This function allocates the memory needed to hold the data needed for LRN and DivisiveNormalization layers operation and returns a descriptor used with subsequent layer forward and backward calls.

```c
cudnnStatus_t cudnnCreateLRNDescriptor(
            cudnnLRNDescriptor_t    *poolingDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateOpTensorDescriptor()

This function creates a tensor pointwise math descriptor. For more information, refer to cudnnOpTensorDescriptor_t.

```c
cudnnStatus_t cudnnCreateOpTensorDescriptor(
    cudnnOpTensorDescriptor_t*  opTensorDesc)
```

Parameters

- **`opTensorDesc`**：Output. Pointer to the structure holding the description of the tensor pointwise math such as add, multiply, and more.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Tensor pointwise math descriptor passed to the function is invalid.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Memory allocation for this tensor pointwise math descriptor failed.

### cudnnCreatePoolingDescriptor()

This function creates a pooling descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreatePoolingDescriptor(
    cudnnPoolingDescriptor_t    *poolingDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateReduceTensorDescriptor()

This function creates a reduced tensor descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreateReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t*      reduceTensorDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is a NULL pointer.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateSpatialTransformerDescriptor()

This function creates a generic spatial transformer descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreateSpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t *stDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateTensorDescriptor()

This function creates a generic tensor descriptor object by allocating the memory needed to hold its opaque structure. The data is initialized to all zeros.

```c
cudnnStatus_t cudnnCreateTensorDescriptor(
    cudnnTensorDescriptor_t *tensorDesc)
```

Parameters

- **`tensorDesc`**：Input. Pointer to pointer where the address to the allocated tensor descriptor object should be stored.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid input argument.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.

### cudnnCreateTensorTransformDescriptor()

This function has been deprecated in cuDNN 9.0.

This function creates a tensor transform descriptor object by allocating the memory needed to hold its opaque structure. The tensor data is initialized to all zeros. Use the cudnnSetTensorTransformDescriptor() function to initialize the descriptor created by this function.

```c
cudnnStatus_t cudnnCreateTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t *transformDesc);
```

Parameters

- **`transformDesc`**：Output. A pointer to an uninitialized tensor transform descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The transformDesc is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### cudnnDeriveBNTensorDescriptor()

This function derives a secondary tensor descriptor for the batch normalization scale, invVariance, bnBias, and bnScale subtensors from the layer’s x data descriptor.

```c
cudnnStatus_t cudnnDeriveBNTensorDescriptor(
    cudnnTensorDescriptor_t         derivedBnDesc,
    const cudnnTensorDescriptor_t   xDesc,
    cudnnBatchNormMode_t            mode)
```

Use the tensor descriptor produced by this function as the bnScaleBiasMeanVarDesc parameter for the cudnnBatchNormalizationForwardInference() and cudnnBatchNormalizationForwardTraining() functions, and as the bnScaleBiasDiffDesc parameter in the cudnnBatchNormalizationBackward() function.

The resulting dimensions will be:

- 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for BATCHNORM_MODE_SPATIAL
- 1xCxHxW for 4D and 1xCxDxHxW for 5D for BATCHNORM_MODE_PER_ACTIVATION mode
For HALF input data type the resulting tensor descriptor will have a FLOAT type. For other data types, it will have the same type as the input data.

Note

- Only 4D and 5D tensors are supported.
- The derivedBnDesc should be first created using cudnnCreateTensorDescriptor().
- xDesc is the descriptor for the layer’s x data and has to be set up with proper dimensions prior to calling this function.
Parameters

- **`derivedBnDesc`**：Output. Handle to a previously created tensor descriptor.
- **`xDesc`**：Input. Handle to a previously created and initialized layer’s x data descriptor.
- **`mode`**：Input. Batch normalization layer mode of operation.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid batch normalization mode.

### cudnnDeriveNormTensorDescriptor()

This function derives tensor descriptors for the normalization mean, invariance, normBias, and normScale subtensors from the layer’s x data descriptor and norm mode. Normalization mean and invariance share the same descriptor while bias and scale share the same descriptor.

```c
cudnnStatus_t CUDNNWINAPI
cudnnDeriveNormTensorDescriptor(cudnnTensorDescriptor_t derivedNormScaleBiasDesc,
                                cudnnTensorDescriptor_t derivedNormMeanVarDesc,
                                const cudnnTensorDescriptor_t xDesc,
                            cudnnNormMode_t mode,
                                int groupCnt)
```

Use the tensor descriptor produced by this function as the normScaleBiasDesc or normMeanVarDesc parameter for the cudnnNormalizationForwardInference() and cudnnNormalizationForwardTraining() functions, and as the dNormScaleBiasDesc and normMeanVarDesc parameters in the cudnnNormalizationBackward() function.

The resulting dimensions will be:

- 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for CUDNN_NORM_PER_ACTIVATION
- 1xCxHxW for 4D and 1xCxDxHxW for 5D for CUDNN_NORM_PER_CHANNEL mode
For HALF input data type the resulting tensor descriptor will have a FLOAT type. For other data types, it will have the same type as the input data.

Note

- Only 4D and 5D tensors are supported.
- The derivedNormScaleBiasDesc and derivedNormMeanVarDesc should be first created using cudnnCreateTensorDescriptor().
- xDesc is the descriptor for the layer’s x data and has to be set up with proper dimensions prior to calling this function.
Parameters

- **`derivedNormScaleBiasDesc`**：Output. Handle to a previously created tensor descriptor.
- **`derivedNormMeanVarDesc`**：Output. Handle to a previously created tensor descriptor.
- **`xDesc`**：Input. Handle to a previously created and initialized layer’s x data descriptor.
- **`mode`**：Input. Batch normalization layer mode of operation.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid batch normalization mode.

### cudnnDestroyActivationDescriptor()

This function destroys a previously created activation descriptor object.

```c
cudnnStatus_t cudnnDestroyActivationDescriptor(
        cudnnActivationDescriptor_t activationDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyDropoutDescriptor()

This function destroys a previously created dropout descriptor object.

```c
cudnnStatus_t cudnnDestroyDropoutDescriptor(
    cudnnDropoutDescriptor_t dropoutDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyFilterDescriptor()

This function has been deprecated in cuDNN 9.0.

This function destroys a filter object.

```c
cudnnStatus_t cudnnDestroyFilterDescriptor(
    cudnnFilterDescriptor_t filterDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyLRNDescriptor()

This function destroys a previously created LRN descriptor object.

```c
cudnnStatus_t cudnnDestroyLRNDescriptor(
    cudnnLRNDescriptor_t lrnDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyOpTensorDescriptor()

This function deletes a tensor pointwise math descriptor object.

```c
cudnnStatus_t cudnnDestroyOpTensorDescriptor(
    cudnnOpTensorDescriptor_t   opTensorDesc)
```

Parameters

- **`opTensorDesc`**：Input. Pointer to the structure holding the description of the tensor pointwise math to be deleted.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.

### cudnnDestroyPoolingDescriptor()

This function destroys a previously created pooling descriptor object.

```c
cudnnStatus_t cudnnDestroyPoolingDescriptor(
    cudnnPoolingDescriptor_t poolingDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyReduceTensorDescriptor()

This function destroys a previously created reduce tensor descriptor object. When the input pointer is NULL, this function performs no destroy operation.

```c
cudnnStatus_t cudnnDestroyReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t   tensorDesc)
```

Parameters

- **`tensorDesc`**：Input. Pointer to the reduce tensor descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroySpatialTransformerDescriptor()

This function destroys a previously created spatial transformer descriptor object.

```c
cudnnStatus_t cudnnDestroySpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t stDesc)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyTensorDescriptor()

This function destroys a previously created tensor descriptor object. When the input pointer is NULL, this function performs no destroy operation.

```c
cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t tensorDesc)
```

Parameters

- **`tensorDesc`**：Input. Pointer to the tensor descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroyTensorTransformDescriptor()

This function has been deprecated in cuDNN 9.0.

Destroys a previously created tensor transform descriptor.

```c
cudnnStatus_t cudnnDestroyTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t transformDesc);
```

Parameters

- **`transformDesc`**：Input. The tensor transform descriptor to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDivisiveNormalizationBackward()

This function performs the backward DivisiveNormalization layer computation.

```c
cudnnStatus_t cudnnDivisiveNormalizationBackward(
    cudnnHandle_t                    handle,
    cudnnLRNDescriptor_t             normDesc,
    cudnnDivNormMode_t               mode,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    xDesc,
    const void                      *x,
    const void                      *means,
    const void                      *dy,
    void                            *temp,
    void                            *temp2,
    const void                      *beta,
    const cudnnTensorDescriptor_t    dxDesc,
    void                            *dx,
    void                            *dMeans)
```

Supported tensor formats are NCHW for 4D and NCDHW for 5D with any non-overlapping non-negative strides. Only 4D and 5D tensors are supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor (this descriptor is used for both LRN and DivisiveNormalization layers).
- **`mode`**：Input. DivisiveNormalization layer mode of operation. Currently only CUDNN_DIVNORM_PRECOMPUTED_MEANS is implemented. Normalization is performed using the means input tensor that is expected to be precomputed by the user.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue. For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue.
```

- **`xDesc, x, means`**：Inputs. Tensor descriptor and pointers in device memory for the layer’s x and means data. Note that the means tensor is expected to be precomputed by the user. It can also contain any valid values (not required to be actual means, and can b…
- **`dy`**：Input. Tensor pointer in device memory for the layer’s dy cumulative loss differential data (error backpropagation).
- **`temp, temp2`**：Workspace. Temporary tensors in device memory. These are used for computing intermediate values during the backward pass. These tensors do not have to be preserved from forward to backward pass. Both use xDesc as a descriptor.
- **`dxDesc`**：Input. Tensor descriptor for dx and dMeans.
- **`dx, dMeans`**：Outputs. Tensor pointers (in device memory) for the layers resulting in cumulative gradients dx and dMeans (dLoss/dx and dLoss/dMeans). Both share the same descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, dx, temp, tmep2, and dy is NULL. Number of any of the input or output tensor dimensions is not within the [4,5] range. Either alpha or beta pointer is NULL. A m…
- One of the tensor pointers x, dx, temp, tmep2, and dy is NULL.
- Number of any of the input or output tensor dimensions is not within the [4,5] range.
- Either alpha or beta pointer is NULL.
- A mismatch in dimensions between xDesc and dxDesc.
- LRN descriptor parameters are outside of their valid ranges.
- Any of the tensor strides is negative.
- **`CUDNN_STATUS_UNSUPPORTED`**：The function does not support the provided configuration, for example, any of the input and output tensor strides mismatch (for the same dimension) is a non-supported configuration.

### cudnnDivisiveNormalizationForward()

This function performs the forward spatial DivisiveNormalization layer computation. It divides every value in a layer by the standard deviation of its spatial neighbors. Note that DivisiveNormalization only implements the x/max(c, sigma_x) portion of the computation, where sigma_x is the variance over the spatial neighborhood of x.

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

The full LCN (Local Contrastive Normalization) computation can be implemented as a two-step process:

```c
x_m = x-mean(x);
y = x_m/max(c, sigma(x_m));
```

The x-mean(x) which is often referred to as “subtractive normalization” portion of the computation can be implemented using cuDNN average pooling layer followed by a call to addTensor.

Supported tensor formats are NCHW for 4D and NCDHW for 5D with any non-overlapping non-negative strides. Only 4D and 5D tensors are supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor. This descriptor is used for both LRN and DivisiveNormalization layers.
- **`divNormMode`**：Input. DivisiveNormalization layer mode of operation. Currently only CUDNN_DIVNORM_PRECOMPUTED_MEANS is implemented. Normalization is performed using the means input tensor that is expected to be precomputed by the user.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling P…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Tensor descriptor objects for the input and output tensors. Note that xDesc is shared between x, means, temp, and temp2 tensors.
- **`x`**：Input. Input tensor data pointer in device memory.
- **`means`**：Input. Input means tensor data pointer in device memory. Note that this tensor can be NULL (in that case its values are assumed to be zero during the computation). This tensor also doesn’t have to contain means, these can be any values, a f…
- **`temp, temp2`**：Workspace. Temporary tensors in device memory. These are used for computing intermediate values during the forward pass. These tensors do not have to be preserved as inputs from forward to the backward pass. Both use xDesc as their descript…
- **`y`**：Output. Pointer in device memory to a tensor for the result of the forward DivisiveNormalization computation.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y, temp, and temp2 is NULL. Number of input tensor or output tensor dimensions is outside of [4,5] range. A mismatch in dimensions between any two of the input…
- One of the tensor pointers x, y, temp, and temp2 is NULL.
- Number of input tensor or output tensor dimensions is outside of [4,5] range.
- A mismatch in dimensions between any two of the input or output tensors.
- For in-place computation when pointers x == y, a mismatch in strides between the input data and output data tensors.
- alpha or beta pointer is NULL.
- LRN descriptor parameters are outside of their valid ranges.
- Any of the tensor strides are negative.
- **`CUDNN_STATUS_UNSUPPORTED`**：The function does not support the provided configuration, for example, any of the input and output tensor strides mismatch (for the same dimension) is a non-supported configuration.

### cudnnDropoutBackward()

This function performs backward dropout operation over dy returning results in dx. If during forward dropout operation value from x was propagated to y then during backward operation value from dy will be propagated to dx, otherwise, dx value will be set to 0.

```c
cudnnStatus_t cudnnDropoutBackward(
    cudnnHandle_t                   handle,
    const cudnnDropoutDescriptor_t  dropoutDesc,
    const cudnnTensorDescriptor_t   dydesc,
    const void                     *dy,
    const cudnnTensorDescriptor_t   dxdesc,
    void                           *dx,
    void                           *reserveSpace,
    size_t                          reserveSpaceSizeInBytes)
```

Better performance is obtained for fully packed tensors.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropoutDesc`**：Input. Previously created dropout descriptor object.
- **`dyDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`dy`**：Input. Pointer to data of the tensor described by the dyDesc descriptor.
- **`dxDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`dx`**：Output. Pointer to data of the tensor described by the dxDesc descriptor.
- **`reserveSpace`**：Input. Pointer to user-allocated GPU memory used by this function. It is expected that reserveSpace was populated during a call to cudnnDropoutForward and has not been changed.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the reserve space
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The number of elements of input tensor and output tensors differ. The datatype of the input tensor and output tensors differs. The strides of the input tensor and output tensors differ and i…
- The number of elements of input tensor and output tensors differ.
- The datatype of the input tensor and output tensors differs.
- The strides of the input tensor and output tensors differ and in-place operation is used (meaning, x and y pointers are equal).
- The provided reserveSpaceSizeInBytes is less than the value returned by cudnnDropoutGetReserveSpaceSize().
- cudnnSetDropoutDescriptor() has not been called on dropoutDesc with non-NULL states argument.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnDropoutForward()

This function performs forward dropout operation over x returning results in y. If dropout was used as a parameter to cudnnSetDropoutDescriptor(), the approximate dropout fraction of x values will be replaced by a 0, and the rest will be scaled by 1/(1-dropout). This function should not be running concurrently with another cudnnDropoutForward() function using the same states.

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

Note

- Better performance is obtained for fully packed tensors.
- This function should not be called during inference.
Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropoutDesc`**：Input. Previously created dropout descriptor object.
- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`x`**：Input. Pointer to data of the tensor described by the xDesc descriptor.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`reserveSpace`**：Output. Pointer to user-allocated GPU memory used by this function. It is expected that the contents of reserveSpace does not change between cudnnDropoutForward() and cudnnDropoutBackward() calls.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the reserve space.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The number of elements of input tensor and output tensors differ. The datatype of the input tensor and output tensors differs. The strides of the input tensor and output tensors differ and i…
- The number of elements of input tensor and output tensors differ.
- The datatype of the input tensor and output tensors differs.
- The strides of the input tensor and output tensors differ and in-place operation is used (meaning, x and y pointers are equal).
- The provided reserveSpaceSizeInBytes is less than the value returned by cudnnDropoutGetReserveSpaceSize().
- cudnnSetDropoutDescriptor() has not been called on dropoutDesc with non-NULL states argument.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnDropoutGetReserveSpaceSize()

This function is used to query the amount of reserve needed to run dropout with the input dimensions given by xDesc. The same reserve space is expected to be passed to cudnnDropoutForward() and cudnnDropoutBackward(), and its contents is expected to remain unchanged between cudnnDropoutForward() and cudnnDropoutBackward() calls.

```c
cudnnStatus_t cudnnDropoutGetReserveSpaceSize(
    cudnnTensorDescriptor_t     xDesc,
    size_t                     *sizeInBytes)
```

Parameters

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor, describing input to a dropout operation.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as reserve space to be able to run dropout with an input tensor descriptor specified by xDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.

### cudnnDropoutGetStatesSize()

This function is used to query the amount of space required to store the states of the random number generators used by the cudnnDropoutForward() function.

```c
cudnnStatus_t cudnnDropoutGetStatesSize(
    cudnnHandle_t       handle,
    size_t             *sizeInBytes)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`sizeInBytes`**：Output. Amount of GPU memory needed to store random generator states.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.

### cudnnGetActivationDescriptor()

This function queries a previously initialized generic activation descriptor object.

```c
cudnnStatus_t cudnnGetActivationDescriptor(
        const cudnnActivationDescriptor_t   activationDesc,
        cudnnActivationMode_t              *mode,
        cudnnNanPropagation_t              *reluNanOpt,
        double                             *coef)
```

Parameters

- **`activationDesc`**：Input. Handle to a previously created activation descriptor.
- **`mode`**：Output. Enumerant to specify the activation mode.
- **`reluNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`coef`**：Output. Floating point number to specify the clipping threshold when the activation mode is set to CUDNN_ACTIVATION_CLIPPED_RELU or to specify the alpha coefficient when the activation mode is set to CUDNN_ACTIVATION_ELU.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.

### cudnnGetActivationDescriptorSwishBeta()

This function queries the current beta parameter set for SWISH activation.

```c
cudnnStatus_t
cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t
activationDesc, double* swish_beta)
```

Parameters

- **`activationDesc`**：Input. Handle to a previously created activation descriptor.
- **`swish_beta`**：Output. Pointer to a double value that will receive the currently configured SWISH beta parameter.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The beta parameter was queried successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of activationDesc or swish_beta were NULL.

### cudnnGetBatchNormalizationBackwardExWorkspaceSize()

This function returns the amount of GPU memory workspace the user should allocate to be able to call cudnnGetBatchNormalizationBackwardExWorkspaceSize() function for the specified bnOps input setting. The workspace allocated will then be passed to the function cudnnGetBatchNormalizationBackwardExWorkspaceSize().

```c
cudnnStatus_t cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    cudnnHandle_t                       handle,
    cudnnBatchNormMode_t                mode,
    cudnnBatchNormOps_t                 bnOps,
    const cudnnTensorDescriptor_t       xDesc,
    const cudnnTensorDescriptor_t       yDesc,
    const cudnnTensorDescriptor_t       dyDesc,
    const cudnnTensorDescriptor_t       dzDesc,
    const cudnnTensorDescriptor_t       dxDesc,
    const cudnnTensorDescriptor_t       dBnScaleBiasDesc,
    const cudnnActivationDescriptor_t   activationDesc,
    size_t                              *sizeInBytes);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation…
- **`xDesc, yDesc, dyDesc, dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, back propagated differential dy (inputs), the optional y input data, the optional dz output, and the dx output, which is the resulting differential with re…
- **`dBnScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. This is the shared tensor descriptor desc for the secondary tensor that was derived by cudnn…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION, then this activation is used, otherwise user may pass NULL.
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetBatchNormalizationBackwardExWorkspaceSize() function with the specified bnOps input setting.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported). dBnScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xC…
- Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- dBnScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Dimensions or data types mismatch for any pair of xDesc, dyDesc, or dxDesc.

### cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize()

This function has been deprecated in cuDNN 9.0.

This function returns the amount of GPU memory workspace the user should allocate to be able to call cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize() function for the specified bnOps input setting. The workspace allocated should then be passed by the user to the function cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize().

```c
cudnnStatus_t cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
    cudnnHandle_t                           handle,
    cudnnBatchNormMode_t                    mode,
    cudnnBatchNormOps_t                     bnOps,
    const cudnnTensorDescriptor_t           xDesc,
    const cudnnTensorDescriptor_t           zDesc,
    const cudnnTensorDescriptor_t           yDesc,
    const cudnnTensorDescriptor_t           bnScaleBiasMeanVarDesc,
    const cudnnActivationDescriptor_t       activationDesc,
    size_t                                  *sizeInBytes);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation…
- **`xDesc, zDesc, yDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, the optional z input data, and the y output. zDesc is only needed when bnOps is CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION, otherwise the user may pass NULL. Fo…
- **`bnScaleBiasMeanVarDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. This is the shared tensor descriptor desc for the secondary tensor that was derived by cudnn…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION, then this activation is used, otherwise user may pass NULL.
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetBatchNormalizationBackwardExWorkspaceSize() function with the specified bnOps input setting.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported). dBnScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xC…
- Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- dBnScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for spatial, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Dimensions or data types mismatch for any pair of xDesc or dyDesc.

### cudnnGetBatchNormalizationTrainingExReserveSpaceSize()

This function has been deprecated in cuDNN 9.0.

This function returns the amount of reserve GPU memory workspace the user should allocate for the batch normalization operation, for the specified bnOps input setting. In contrast to the workspace, the reserved space should be preserved between the forward and backward calls, and the data should not be altered.

```c
cudnnStatus_t cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t                       handle,
    cudnnBatchNormMode_t                mode,
    cudnnBatchNormOps_t                 bnOps,
    const cudnnActivationDescriptor_t   activationDesc,
    const cudnnTensorDescriptor_t       xDesc,
    size_t                              *sizeInBytes);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation…
- **`xDesc`**：Input. Tensor descriptors and pointers in the device memory for the layer’s x data. For more information, refer to cudnnTensorDescriptor_t.
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION, then this activation is used, otherwise user may pass NULL.
- **`*sizeInBytes`**：Output. Amount of GPU memory reserved.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).
- The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).

### cudnnGetDropoutDescriptor()

This function queries the fields of a previously initialized dropout descriptor.

```c
cudnnStatus_t cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t    dropoutDesc,
    cudnnHandle_t               handle,
    float                      *dropout,
    void                       **states,
    unsigned long long         *seed)
```

Parameters

- **`dropoutDesc`**：Input. Previously initialized dropout descriptor.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Output. The probability with which the value from input is set to 0 during the dropout layer.
- **`states`**：Output. Pointer to user-allocated GPU memory that holds random number generator states.
- **`seed`**：Output. Seed used to initialize random number generator states.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：One or more of the arguments was an invalid pointer.

### cudnnGetFilter4dDescriptor()

This function has been deprecated in cuDNN 9.0.

This function queries the parameters of the previously initialized Filter4d descriptor object.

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

Parameters

- **`filterDesc`**：Input. Handle to a previously created filter descriptor.
- **`datatype`**：Output. Data type.
- **`format`**：Output. Type of format.
- **`k`**：Output. Number of output feature maps.
- **`c`**：Output. Number of input feature maps.
- **`h`**：Output. Height of each filter.
- **`w`**：Output. Width of each filter.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### cudnnGetFilterNdDescriptor()

This function has been deprecated in cuDNN 9.0.

This function queries a previously initialized FilterNd descriptor object.

```c
cudnnStatus_t cudnnGetFilterNdDescriptor(
    const cudnnFilterDescriptor_t   wDesc,
    int                             nbDimsRequested,
    cudnnDataType_t                *dataType,
    cudnnTensorFormat_t            *format,
    int                            *nbDims,
    int                             filterDimA[])
```

Parameters

- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`nbDimsRequested`**：Input. Dimension of the expected filter descriptor. It is also the minimum size of the arrays filterDimA in order to be able to hold the results
- **`datatype`**：Output. Data type.
- **`format`**：Output. Type of format.
- **`nbDims`**：Output. Actual dimension of the filter.
- **`filterDimA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the filter parameters from the provided filter descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter nbDimsRequested is negative.

### cudnnGetFilterSizeInBytes()

This function has been deprecated in cuDNN 9.0.

This function returns the size of the filter tensor in memory with respect to the given descriptor. It can be used to know the amount of GPU memory to be allocated to hold that filter tensor.

```c
cudnnStatus_t
cudnnGetFilterSizeInBytes(const cudnnFilterDescriptor_t filterDesc, size_t *size);
```

Parameters

- **`filterDesc`**：Input. handle to a previously initialized filter descriptor.
- **`size`**：Output. size in bytes needed to hold the tensor in GPU memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：filterDesc is valid.
- **`CUDNN_STATUS_BAD_PARAM`**：filerDesc is invalid.

### cudnnGetLRNDescriptor()

This function retrieves values stored in the previously initialized LRN descriptor object.

```c
cudnnStatus_t cudnnGetLRNDescriptor(
    cudnnLRNDescriptor_t    normDesc,
    unsigned               *lrnN,
    double                 *lrnAlpha,
    double                 *lrnBeta,
    double                 *lrnK)
```

Parameters

- **`normDesc`**：Output. Handle to a previously created LRN descriptor.
lrnN, lrnAlpha, lrnBeta, lrnK Outputs. Pointers to receive values of parameters stored in the descriptor object. For more information, refer to cudnnSetLRNDescriptor(). Any of these pointers can be NULL (no value is returned for the corresponding parameter).

Returns

- **`CUDNN_STATUS_SUCCESS`**：Function completed successfully.

### cudnnGetNormalizationBackwardWorkspaceSize()

This function returns the amount of GPU memory workspace the user should allocate to be able to call cudnnNormalizationBackward() function for the specified normOps and algo input setting. The workspace allocated will then be passed to the function cudnnNormalizationBackward().

```c
cudnnStatus_t
cudnnGetNormalizationBackwardWorkspaceSize(cudnnHandle_t handle,
                                        cudnnNormMode_t mode,
                                        cudnnNormOps_t normOps,
                                        cudnnNormAlgo_t algo,
                                        const cudnnTensorDescriptor_t xDesc,
                                        const cudnnTensorDescriptor_t yDesc,
                                        const cudnnTensorDescriptor_t dyDesc,
                                            const cudnnTensorDescriptor_t dzDesc,
                                        const cudnnTensorDescriptor_t dxDesc,
                                        const cudnnTensorDescriptor_t dNormScaleBiasDesc,
                                    const cudnnActivationDescriptor_t activationDesc,
                                        const cudnnTensorDescriptor_t normMeanVarDesc,
                                        size_t *sizeInBytes,
                                        int groupCnt);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc, yDesc, dyDesc, dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, back propagated differential dy (inputs), the optional y input data, the optional dz output, and the dx output, which is the resulting differential with re…
- **`dNormScaleBiasDesc`**：Input. Shared tensor descriptor for the following four tensors: normScaleData, normBiasData, dNormScaleData, dNormBiasData. The dimensions for this tensor descriptor are dependent on normalization mode. Note that the data type of this tenso…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION, then this activation is used, otherwise the user may pass NULL.
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. Note that the data type of this tensor descriptor must be float for FP…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetNormalizationForwardTrainingWorkspaceSize() function with the specified normOps input setting.
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported). dNormScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1…
- Number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- dNormScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for per-channel, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Dimensions or data types mismatch for any pair of xDesc, dyDesc, or dxDesc.

### cudnnGetNormalizationForwardTrainingWorkspaceSize()

This function returns the amount of GPU memory workspace the user should allocate to be able to call cudnnNormalizationForwardTraining() function for the specified normOps and algo input setting. The workspace allocated should then be passed by the user to the function cudnnNormalizationForwardTraining().

```c
cudnnStatus_t
cudnnGetNormalizationForwardTrainingWorkspaceSize(cudnnHandle_t handle,
                                                cudnnNormMode_t mode,
                                                cudnnNormOps_t normOps,
                                                cudnnNormAlgo_t algo,
                                                const cudnnTensorDescriptor_t xDesc,
                                                const cudnnTensorDescriptor_t zDesc,
                                                const cudnnTensorDescriptor_t yDesc,
                                                    const cudnnTensorDescriptor_t normScaleBiasDesc,
                                                const cudnnActivationDescriptor_t activationDesc,
                                                const cudnnTensorDescriptor_t normMeanVarDesc,
                                                size_t *sizeInBytes,
                                                int groupCnt);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc, zDesc, yDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, back propagated differential dy (inputs), the optional y input data, the optional dz output, and the dx output, which is the resulting differential with re…
- **`normScaleBiasDesc`**：Input. Shared tensor descriptor for the following four tensors: normScaleData and normBiasData. The dimensions for this tensor descriptor are dependent on normalization mode. Note that the data type of this tensor descriptor must be float f…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION, then this activation is used, otherwise the user may pass NULL.
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. Note that the data type of this tensor descriptor must be float for FP…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetNormalizationForwardTrainingWorkspaceSize() function with the specified normOps input setting.
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc, or zDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported). normScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xC…
- Number of xDesc, yDesc, or zDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- normScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for per-channel, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Dimensions or data types mismatch for any pair of xDesc or yDesc.

---
上一篇：[[cuDNN940-API-Ch03-OpsLibrary]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch03-OpsLibrary-P3]]
