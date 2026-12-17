---
title: cuDNN 8.9.7 API Reference Ch04 - cudnn_ops_train.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 4 章：cudnn_ops_train.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 4 章 cudnn_ops_train.so Library

> 官方章節：4. cudnn_ops_train.so Library

- `cudnn_ops_train.so`：訓練用運算（BatchNorm 反向、softmax backward、dropout、LRN backward、pooling backward、normalization 等）。

## 官方內容（節錄）

## 4.1. API Functions

### 4.1.1. cudnnActivationBackward()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`activationDesc`**：Input. Activation descriptor. For more information, refer to cudnnActivationDescriptor_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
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

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The strides nStride, cStride, hStride and wStride of the input differential tensor and output differential tensor differ and in-pl…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Refer to the following examples of non-supported configurations: The dimensions n, c, h, and w of the input tensor and out…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 4.1.2. cudnnBatchNormalizationBackward()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows: dstValue = alphaDataDiff[0]*resul…
```c
dstValue = alphaDataDiff[0]*resultValue + betaDataDiff[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs resultBnScaleDiff and resultBnBiasDiff with prior values in the destination tensor as follow…
```c
dstValue = alphaParamDiff[0]*resultValue + betaParamDiff[0]*priorDstValue
```

- **`xDesc, dxDesc, dyDesc`**：Inputs. Handles to the previously initialized tensor descriptors.
- **`*x`**：Inputs. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x data.
- **`*dy`**：Inputs. Data pointer to GPU memory associated with the tensor descriptor dyDesc, for the backpropagated differential dy input.
- **`*dx`**：Inputs/Outputs. Data pointer to GPU memory associated with the tensor descriptor dxDesc, for the resulting differential output with respect to x.
- **`bnScaleBiasDiffDesc`**：Input. Shared tensor descriptor for the following five tensors: bnScale, resultBnScaleDiff, resultBnBiasDiff, savedMean, and savedInvVariance. The dimensions for this tensor descri…
- **`*bnScale`**：Input. Pointer in the device memory for the batch normalization scale parameter (in the original paper the quantity scale is referred to as gamma). Note: The bnBias parameter is no…
- **`resultBnScaleDiff, resultBnBiasDiff`**：Outputs. Pointers in device memory for the resulting scale and bias differentials computed by this routine. Note that these scale and bias gradients are weight gradients specific t…
- **`epsilon`**：Input. Epsilon value used in batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value…
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results that were computed during the forward pass. For this to work correctly, the layer's x and bnScale data have…

#### Supported configurations

| Data Type Configurations | xDesc | bnScaleBiasMeanVarDesc | alpha, beta | yDesc |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alpha, beta, x, dy, dx, bnScale, resultBnScaleDiff, and resultBnBiasDiff is NULL. The number of xDesc, yDesc o…

### 4.1.3. cudnnBatchNormalizationBackwardEx()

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
    const void                          *savedMean,
    const void                          *savedInvVariance,
    const cudnnActivationDescriptor_t   activationDesc,
    void                                *workspace,
    size_t                              workSpaceSizeInBytes
    void                                *reserveSpace
...
```

- All tensors, namely, x, y, dz, dy and dx must be NHWC-fully packed, and must be of the type CUDNN_DATA_HALF.
- The input parameter mode must be set to CUDNN_BATCHNORM_SPATIAL_PERSISTENT.
- workspace is not NULL.
- Before cuDNN version 8.2.0, the tensor C dimension should always be a multiple of 4. After 8.2.0, the tensor C dimension should be a multiple of 4 only when bnOps is CUDNN_BATCHNOR…
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationBackwardExWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
- The content in reserveSpace stored by cudnnBatchNormalizationForwardTrainingEx() must be preserved.
If workspace is NULL and workSpaceSizeInBytes of zero is passed in, this API will function exactly like the non-extended function cudnnBatchNormalizationBackward.

This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The bnOps input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation, or batch normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, and dx.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation. Currently, CUDNN_BATCHNORM_OPS_BN_ACTIVATION and CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer…
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue +…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs dBnScaleData and dBnBiasData with prior values in the destination tensor as follows: dstValu…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *x, yDesc, *yData, dyDesc, *dyData`**：Inputs. Tensor descriptors and pointers in the device memory for the layer's x data, backpropagated gradient input dy, the original forward output y data. yDesc and yData are not n…
- **`dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz, and dx. dzDesc is not needed when bnOps is CUDNN_BATCHNORM_OPS_BN or CUDNN_BATCHNO…
- **`*dzData, *dxData`**：Outputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz, and dx. *dzData is not needed when bnOps is CUDNN_BATCHNORM_OPS_BN or CUDNN_BATCH…
- **`dBnScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. For more information, refer to c…
- **`*bnScaleData`**：Input. Pointer in the device memory for the batch normalization scale parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift…
- **`*bnBiasData`**：Input. Pointers in the device memory for the batch normalization bias parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift…
- **`*dBnScaleData, *dBnBiasData`**：Outputs. Pointers in the device memory for the gradients of bnScaleData and bnBiasData, respectively.
- **`epsilon`**：Input. Epsilon value used in batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon value…
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer's x and bnScaleData, bnBiasData data…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then this activatio…
- **`workspace`**：Input. Pointer to the GPU workspace. If workspace is NULL and workSpaceSizeInBytes of zero is passed in, then this API will function exactly like the non-extended function cudnnBat…
- **`workSpaceSizeInBytes`**：Input. The size of the workspace. It must be large enough to trigger the fast NHWC semi-persistent kernel by this function.
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. It must be equal or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().

#### Supported configurations

| Data Type Configurations | xDesc | bnScaleBiasMeanVarDesc | alpha, beta | yDesc |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, x, dy, dx, bnScale, resultBnScaleDiff, and resultB…

### 4.1.4. cudnnBatchNormalizationForwardTraining()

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

For the inference phase, use cudnnBatchNormalizationForwardInference.

Higher performance can be obtained when HW-packed tensors are used for both x and y.

Refer to cudnnDeriveBNTensorDescriptor() for the secondary tensor descriptor generation for the parameters used in this function.

#### Parameters

- **`handle`**：Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + b…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Tensor descriptors and pointers in device memory for the layer's x and y data. For more information, refer to cudnnTensorDescriptor_t.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the youtput of the batch normalization layer.
- **`bnScaleBiasMeanVarDesc`**：Shared tensor descriptor desc for the secondary tensor that was derived by cudnnDeriveBNTensorDescriptor(). The dimensions for this tensor descriptor are dependent on the normaliza…
- **`bnScale, bnBias`**：Inputs. Pointers in device memory for the batch normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covaria…
- **`exponentialAverageFactor`**：Input. Factor used in the moving average computation as follows:runningMean = runningMean*(1-factor) + newMean*factor Use a factor=1/(1+n) at N-th call to the function to get the C…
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

- **`resultRunningMean, resultRunningVariance`**：Inputs/Outputs. Running mean and variance tensors (these have the same descriptor as the bias and scale). Both of these pointers can be NULL but only at the same time. The value st…
- **`epsilon`**：Input. Epsilon value used in the batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon v…
- **`resultSaveMean, resultSaveInvVariance`**：Outputs. Optional cache to save intermediate results computed during the forward pass. These buffers can be used to speed up the backward pass when supplied to the cudnnBatchNormal…

#### Supported configurations

| Data Type Configurations | xDesc | bnScaleBiasMeanVarDesc | alpha, beta | yDesc |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScale, and bnBias is NULL. The number of xDesc or yDesc tensor descriptor dimensions is n…
- Dimensions or data types mismatch for xDesc or yDesc.

### 4.1.5. cudnnBatchNormalizationForwardTrainingEx()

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
    void                                *reserveSpace
    size_t                              reserveSpaceSizeInBytes);
```

- All tensors, namely, x, y, dz, dy and dx must be NHWC-fully packed and must be of the type CUDNN_DATA_HALF.
- The input parameter mode must be set to CUDNN_BATCHNORM_SPATIAL_PERSISTENT.
- workspace is not NULL.
- Before cuDNN version 8.2.0, the tensor C dimension should always be a multiple of 4. After 8.2.0, the tensor C dimension should be a multiple of 4 only when bnOps is CUDNN_BATCHNOR…
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().
- The content in reserveSpace stored by cudnnBatchNormalizationForwardTrainingEx() must be preserved.
If workspace is NULL and workSpaceSizeInBytes of zero is passed in, this API will function exactly like the non-extended function cudnnBatchNormalizationForwardTraining().

This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The bnOps input can be used to set this function to perform either only the batch normalization, or batch normalization followed by activation, or batch normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, and dx.

#### Parameters

- **`handle`**：Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch…
- **`*alpha, *beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + b…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *xData, zDesc, *zData, yDesc, *yData`**：Tensor descriptors and pointers in device memory for the layer's input x and output y, and for the optional z tensor input for residual addition to the result of the batch normaliz…
- **`bnScaleBiasMeanVarDesc`**：Shared tensor descriptor desc for the secondary tensor that was derived by cudnnDeriveBNTensorDescriptor(). The dimensions for this tensor descriptor are dependent on the normaliza…
- **`*bnScaleData, *bnBiasData`**：Inputs. Pointers in device memory for the batch normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covaria…
- **`exponentialAverageFactor`**：Input. Factor used in the moving average computation as follows:runningMean = runningMean*(1-factor) + newMean*factorUse a factor=1/(1+n) at N-th call to the function to get the Cu…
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

- **`*resultRunningMeanData, *resultRunningVarianceData`**：Inputs/Outputs. Pointers to the running mean and running variance data. Both these pointers can be NULL but only at the same time. The value stored in resultRunningVarianceData (or…
- **`epsilon`**：Input. Epsilon value used in the batch normalization formula. Its value should be equal to or greater than the value defined for CUDNN_BN_MIN_EPSILON in cudnn.h. The same epsilon v…
- **`*saveMean, *saveInvVariance`**：Outputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer's x and bnScaleData, bnBiasData dat…
- **`activationDesc`**：Input. The tensor descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then thi…
- **`*workspace, workSpaceSizeInBytes`**：Inputs. *workspace is a pointer to the GPU workspace, and workSpaceSizeInBytes is the size of the workspace. When *workspace is not NULL and *workSpaceSizeInBytes is large enough,…
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. Must be equal or larger than the amount required by cudnnGetBatchNormalizationTrainingExReserveSpaceSize().

#### Supported configurations

| Data Type Configurations | xDesc | bnScaleBiasMeanVarDesc | alpha, beta | yDesc |
|---|---|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_HALF |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DATA_BFLOAT16 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, bnScaleData, and bnBiasData is NULL. The number of xDesc or yDesc tensor descriptor dimensi…
- Dimensions or data types mismatch for xDesc and yDesc.

### 4.1.6. cudnnDivisiveNormalizationBackward()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor (this descriptor is used for both LRN and DivisiveNormalization layers).
- **`mode`**：Input. DivisiveNormalization layer mode of operation. Currently only CUDNN_DIVNORM_PRECOMPUTED_MEANS is implemented. Normalization is performed using the means input tensor that is…
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, x, means`**：Input. Tensor descriptor and pointers in device memory for the layer's x and means data. Note that the means tensor is expected to be precomputed by the user. It can also contain a…
- **`dy`**：Input. Tensor pointer in device memory for the layer's dy cumulative loss differential data (error backpropagation).
- **`temp, temp2`**：Workspace. Temporary tensors in device memory. These are used for computing intermediate values during the backward pass. These tensors do not have to be preserved from forward to…
- **`dxDesc`**：Input. Tensor descriptor for dx and dMeans.
- **`dx, dMeans`**：Output. Tensor pointers (in device memory) for the layers resulting in cumulative gradients dx and dMeans (dLoss/dx and dLoss/dMeans). Both share the same descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, dx, temp, tmep2, and dy is NULL. Number of any of the input or output tensor dimensions is not withi…
- **`CUDNN_STATUS_UNSUPPORTED`**：The function does not support the provided configuration, for example, any of the input and output tensor strides mismatch (for the same dimension) is a non-supported configuration…

### 4.1.7. cudnnDropoutBackward()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropoutDesc`**：Input. Previously created dropout descriptor object.
- **`dyDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`dy`**：Input. Pointer to data of the tensor described by the dyDesc descriptor.
- **`dxDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`dx`**：Output. Pointer to data of the tensor described by the dxDesc descriptor.
- **`reserveSpace`**：Input. Pointer to user-allocated GPU memory used by this function. It is expected that reserveSpace was populated during a call to cudnnDropoutForward and has not been changed.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the reserve space.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The number of elements of input tensor and output tensors differ. The datatype of the input tensor and output tensors differs. The…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 4.1.8. cudnnGetBatchNormalizationBackwardExWorkspaceSize()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch…
- **`xDesc, yDesc, dyDesc, dzDesc, dxDesc`**：Tensor descriptors and pointers in the device memory for the layer's x data, back propagated differential dy (inputs), the optional y input data, the optional dz output, and the dx…
- **`dBnScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. This is the shared tensor descri…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION, then this activati…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize() functi…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are support…

### 4.1.9. cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch…
- **`xDesc, zDesc, yDesc`**：Tensor descriptors and pointers in the device memory for the layer's x data, the optional z input data, and the y output. zDesc is only needed when bnOps is CUDNN_BATCHNORM_OPS_BN_…
- **`bnScaleBiasMeanVarDesc`**：Input. Shared tensor descriptor for the following six tensors: bnScaleData, bnBiasData, dBnScaleData, dBnBiasData, savedMean, and savedInvVariance. This is the shared tensor descri…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then this activatio…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize() functi…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are support…

### 4.1.10. cudnnGetBatchNormalizationTrainingExReserveSpaceSize()

```c
cudnnStatus_t cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
    cudnnHandle_t                       handle,
    cudnnBatchNormMode_t                mode,
    cudnnBatchNormOps_t                 bnOps,
    const cudnnActivationDescriptor_t   activationDesc, 
    const cudnnTensorDescriptor_t       xDesc, 
    size_t                              *sizeInBytes);
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (spatial or per-activation). For more information, refer to cudnnBatchNormMode_t.
- **`bnOps`**：Input. Mode of operation for the fast NHWC kernel. For more information, refer to cudnnBatchNormOps_t. This input can be used to set this function to perform either only the batch…
- **`xDesc`**：Tensor descriptors for the layer's x data. For more information, refer to cudnnTensorDescriptor_t.
- **`activationDesc`**：Input. Descriptor for the activation operation. When the bnOps input is set to either CUDNN_BATCHNORM_OPS_BN_ACTIVATION or CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION then this activatio…
- **`*sizeInBytes`**：Output. Amount of GPU memory reserved.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).

### 4.1.11. cudnnGetNormalizationBackwardWorkspaceSize()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc, yDesc, dyDesc, dzDesc, dxDesc`**：Tensor descriptors and pointers in the device memory for the layer's x data, back propagated differential dy (inputs), the optional y input data, the optional dz output, and the dx…
- **`dNormScaleBiasDesc`**：Input. Shared tensor descriptor for the following four tensors: normScaleData, normBiasData, dNormScaleData, dNormBiasData. The dimensions for this tensor descriptor are dependent…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION, then this activation i…
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. Note that…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetNormalizationForwardTrainingWorkspaceSize() function with…
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are support…

### 4.1.12. cudnnGetNormalizationForwardTrainingWorkspaceSize()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc, zDesc, yDesc`**：Tensor descriptors and pointers in the device memory for the layer's x data, the optional z input data, and the y output. zDesc is only needed when normOps is CUDNN_NORM_OPS_NORM_A…
- **`normScaleBiasDesc`**：Input. Shared tensor descriptor for the following tensors: normScaleData and normBiasData. The dimensions for this tensor descriptor are dependent on normalization mode. Note that…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION, then this activation i…
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. Note that…
- **`*sizeInBytes`**：Output. Amount of GPU memory required for the workspace, as determined by this function, to be able to execute the cudnnGetNormalizationForwardTrainingWorkspaceSize() function with…
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Number of xDesc, yDesc or zDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supporte…

### 4.1.13. cudnnGetNormalizationTrainingReserveSpaceSize()

```c
cudnnStatus_t
cudnnGetNormalizationTrainingReserveSpaceSize(cudnnHandle_t handle,
                                              cudnnNormMode_t mode,
                     	                  cudnnNormOps_t normOps,
                                              cudnnNormAlgo_t algo,
                                              const cudnnActivationDescriptor_t activationDesc,
                                              const cudnnTensorDescriptor_t xDesc,
                                              size_t *sizeInBytes,
                                              int groupCnt);
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc`**：Tensor descriptors for the layer's x data. For more information, refer to cudnnTensorDescriptor_t.
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is…
- **`*sizeInBytes`**：Output. Amount of GPU memory reserved.
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).

### 4.1.14. cudnnLRNCrossChannelBackward()

```c
cudnnStatus_t cudnnLRNCrossChannelBackward(
    cudnnHandle_t                    handle,
    cudnnLRNDescriptor_t             normDesc,
    cudnnLRNMode_t                   lrnMode,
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

Supported formats are: positive-strided, NCHW and NHWC for 4D x and y, and only NCDHW DHW-packed for 5D (for both x and y). Only non-overlapping 4D and 5D tensors are supported. NCHW layout is preferred for performance.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor.
- **`lrnMode`**：Input. LRN layer mode of operation. Currently, only CUDNN_LRN_CROSS_CHANNEL_DIM1 is implemented. Normalization is performed along the tensor's dimA[1].
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`yDesc, y`**：Input. Tensor descriptor and pointer in device memory for the layer's y data.
- **`dyDesc, dy`**：Input. Tensor descriptor and pointer in device memory for the layer's input cumulative loss differential data dy (including error backpropagation).
- **`xDesc, x`**：Input. Tensor descriptor and pointer in device memory for the layer's x data. Note that these values are not modified during backpropagation.
- **`dxDesc, dx`**：Output. Tensor descriptor and pointer in device memory for the layer's resulting cumulative loss differential data dx (including error backpropagation).

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y is NULL. Number of input tensor dimensions is 2 or less. LRN descriptor parameters are outside of…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. See the following for some examples of non-supported configurations: Any of the input tensor datatypes is not the same as…

### 4.1.15. cudnnNormalizationBackward()

```c
cudnnStatus_t
cudnnNormalizationBackward(cudnnHandle_t handle,
                           cudnnNormMode_t mode,
                           cudnnNormOps_t normOps,
                           cudnnNormAlgo_t algo,
                           const void *alphaDataDiff,
          	          const void *betaDataDiff,
                           const void *alphaParamDiff,
                           const void *betaParamDiff,
                           const cudnnTensorDescriptor_t xDesc,
                           const void *xData,
                           const cudnnTensorDescriptor_t yDesc,
                           const void *yData,
                           const cudnnTensorDescriptor_t dyDesc,
                           const void *dyData,
               	     const cudnnTensorDescriptor_t dzDesc,
                           void *dzData,
                           const cudnnTensorDescriptor_t dxDesc,
                           void *dxData,
                           const cudnnTensorDescriptor_t dNormScaleBiasDesc,
                           const void *normScaleData,
                           const void *normBiasData,
                           void *dNormScaleData,
                           void *dNormBiasData,
                           double epsilon,
                           const cudnnTensorDescriptor_t normMeanVarDesc,
                           const void *savedMean,
                           const void *savedInvVariance,
                           cudnnActivationDescriptor_t activationDesc,
                           void *workSpace,
...
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, backpropagation, and inference. This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The normOps input can be used to set this function to perform either only the normalization, or normalization followed by activation, or normalization followed by element-wise addition and then activation.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, or dx.

- All tensors, namely, x, y, dz, dy, and dx must be NHWC-fully packed, and must be of the type CUDNN_DATA_HALF.
- The tensor C dimension should be a multiple of 4.
- The input parameter mode must be set to CUDNN_NORM_PER_CHANNEL.
- The input parameter algo must be set to CUDNN_NORM_ALGO_PERSIST.
- Workspace is not NULL.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationBackwardWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- The content in reserveSpace stored by cudnnNormalizationForwardTraining() must be preserved.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows:dstValue = alpha[0]*resultValue +…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs dNormScaleData and dNormBiasData with prior values in the destination tensor as follows:dstV…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *xData, yDesc, *yData, dyDesc, *dyData`**：Inputs. Tensor descriptors and pointers in the device memory for the layer's x data, backpropagated gradient input dy, the original forward output y data. yDesc and yData are not n…
- **`dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz and dx. dzDesc is not needed when normOps is CUDNN_NORM_OPS_NORM or CUDNN_NORM_OPS_…
- **`*dzData, *dxData`**：Outputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz and dx. *dzData is not needed when normOps is CUDNN_NORM_OPS_NORM or CUDNN_NORM_OP…
- **`dNormScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: normScaleData, normBiasData, dNormScaleData, and dNormBiasData. The dimensions for this tensor descriptor are depende…
- **`*normScaleData`**：Input. Pointer in the device memory for the normalization scale parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper…
- **`*normBiasData`**：Input. Pointers in the device memory for the normalization bias parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper…
- **`*dNormScaleData, *dNormBiasData`**：Outputs. Pointers in the device memory for the gradients of normScaleData and normBiasData, respectively.
- **`epsilon`**：Input. Epsilon value used in normalization formula. Its value should be equal to or greater than zero. The same epsilon value should be used in forward and backward functions.
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. Note: The…
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer's x and normScaleData, normBiasData…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is…
- **`workspace`**：Input. Pointer to the GPU workspace.
- **`workSpaceSizeInBytes`**：Input. The size of the workspace. It must be large enough to trigger the fast NHWC semi-persistent kernel by this function.
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. It must be equal or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xData, dyData, dxData, normScaleData, dNormScaleDa…

### 4.1.16. cudnnNormalizationForwardTraining()

```c
cudnnStatus_t
cudnnNormalizationForwardTraining(cudnnHandle_t handle,
                                  cudnnNormMode_t mode,
                                  cudnnNormOps_t normOps,
                                  cudnnNormAlgo_t algo,
                                  const void *alpha,
                                  const void *beta,
                                  const cudnnTensorDescriptor_t xDesc,
                     	      const void *xData,
                                  const cudnnTensorDescriptor_t normScaleBiasDesc,
                                  const void *normScale,
                                  const void *normBias,
                                  double exponentialAverageFactor,
                                  const cudnnTensorDescriptor_t normMeanVarDesc,
                                  void *resultRunningMean,
                           	void *resultRunningVariance,
                                  double epsilon,
                                  void *resultSaveMean,
                                  void *resultSaveInvVariance,
                                  cudnnActivationDescriptor_t activationDesc,
                       	    const cudnnTensorDescriptor_t zDesc,
                                  const void *zData,
                                  const cudnnTensorDescriptor_t yDesc,
                                  void *yData,
                                  void *workspace,
                                  size_t workSpaceSizeInBytes,
                                  void *reserveSpace,
                                  size_t reserveSpaceSizeInBytes,
                                  int groupCnt);
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, back propagation, and inference.

For the inference phase, refer to cudnnNormalizationForwardInference().

Higher performance can be obtained when HW-packed tensors are used for both x and y.

- All tensors, namely, xData, yData must be NHWC-fully packed and must be of the type CUDNN_DATA_HALF.
- The tensor C dimension should be a multiple of 4.
- The input parameter mode must be set to CUDNN_NORM_PER_CHANNEL.
- The input parameter algo must be set to CUDNN_NORM_ALGO_PERSIST.
- workspace is not NULL.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationForwardTrainingWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- The content in reserveSpace stored by cudnnNormalizationForwardTraining() must be preserved.
This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information. This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size…

The normOps input can be used to set this function to perform either only the normalization, or normalization followed by activation, or normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for xData, yData.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`*alpha, *beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows:dstValue = alpha[0]*resultValue + be…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Input. Handles to the previously initialized tensor descriptors.
- **`*xData`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*yData`**：Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the normalization layer.
- **`zDesc, *zData`**：Input. Tensor descriptors and pointers in device memory for residual addition to the result of the normalization operation, prior to the activation. zDesc and *zData are optional a…
- **`normScaleBiasDesc, normScale, normBias`**：Inputs. Tensor descriptors and pointers in device memory for the normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing…
- **`exponentialAverageFactor`**：Input. Factor used in the moving average computation as follows:runningMean = runningMean*(1-factor) + newMean*factor Use a factor=1/(1+n) at N-th call to the function to get the C…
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

- **`normMeanVarDesc`**：Inputs. Tensor descriptor used for following tensors: resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance.
- **`*resultRunningMean, *resultRunningVariance`**：Inputs/Outputs. Pointers to the running mean and running variance data. Both these pointers can be NULL but only at the same time. The value stored in resultRunningVariance (or pas…
- **`epsilon`**：Input. Epsilon value used in the normalization formula. Its value should be equal to or greater than zero.
- **`*resultSaveMean, *resultSaveInvVariance`**：Outputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer's x and normScale, normBias data ha…
- **`activationDesc`**：Input. The tensor descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this ac…
- **`*workspace, workSpaceSizeInBytes`**：Inputs. *workspace is a pointer to the GPU workspace, and workSpaceSizeInBytes is the size of the workspace. When *workspace is not NULL and *workSpaceSizeInBytes is large enough,…
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. Must be equal or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- **`groupCnt`**：Input. The number of grouped convolutions. Currently, only 1 is supported.

#### Supported configurations

| Data Type Configurations | xDesc, yDesc, zDesc | normScaleBiasDesc, normMeanVarDesc |
|---|---|---|
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, xData, yData, normScale, and normBias is NULL. The number of xDesc or yDesc tensor descriptor dim…
- Dimensions or data types mismatch for xDesc or yDesc.

### 4.1.17. cudnnOpsTrainVersionCheck()

```c
cudnnStatus_t cudnnOpsTrainVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version is consistent with other sub-libraries.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of OpsTrain is not consistent with other sub-libraries. Users should check the installation and make sure all sub-component versions are consistent.

### 4.1.18. cudnnPoolingBackward()

```c
cudnnStatus_t cudnnPoolingBackward(
    cudnnHandle_t                       handle,
    const cudnnPoolingDescriptor_t      poolingDesc,
    const void                         *alpha,
    const cudnnTensorDescriptor_t       yDesc,
    const void                         *y,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                         *dy,
    const cudnnTensorDescriptor_t       xDesc,
    const void                         *xData,
    const void                         *beta,
    const cudnnTensorDescriptor_t       dxDesc,
    void                               *dx)
```

cudnnPoolingBackward() allows both x and y data pointers (together with the related tensor descriptor handles) to be NULL for avg-pooling. This could save memory footprint and bandwidth.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`poolingDesc`**：Input. Handle to the previously initialized pooling descriptor.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*resultValue + beta[0]*…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor. Can be NULL for average pooling.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc. Can be NULL for average pooling.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyData.
- **`xDesc`**：Input. Handle to the previously initialized output tensor descriptor. Can be NULL for average pooling.
- **`x`**：Input. Data pointer to GPU memory associated with the output tensor descriptor xDesc. Can be NULL for average pooling.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the yDesc and dyDesc tensors differ. The strides nStride, cStride, hStride, wStride of the yDesc and…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. See the following for some examples of non-supported configurations: The wStride of input tensor or output tensor is not 1…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 4.1.19. cudnnSoftmaxBackward()

```c
cudnnStatus_t cudnnSoftmaxBackward(
    cudnnHandle_t                    handle,
    cudnnSoftmaxAlgorithm_t          algorithm,
    cudnnSoftmaxMode_t               mode,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    yDesc,
    const void                      *yData,
    const cudnnTensorDescriptor_t    dyDesc,
    const void                      *dy,
    const void                      *beta,
    const cudnnTensorDescriptor_t    dxDesc,
    void                            *dx)
```

In-place operation is allowed for this routine; meaning, dy and dx pointers may be equal. However, this requires dyDesc and dxDesc descriptors to be identical (particularly, the strides of the input and output must match for in-place operation to be allowed).

All tensor formats are supported for all modes and algorithms with 4 and 5D tensors. Performance is expected to be highest with NCHW fully-packed tensors. For more than 5 dimensions tensors must be packed in their spatial dimensions.

#### Data Types

- CUDNN_DATA_FLOAT
- CUDNN_DATA_DOUBLE
- CUDNN_DATA_HALF
- CUDNN_DATA_BFLOAT16

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algorithm`**：Input. Enumerant to specify the softmax algorithm.
- **`mode`**：Input. Enumerant to specify the softmax mode.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyData.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the yDesc, dyDesc and dxDesc tensors differ. The strides nStride, cStride, hStride, wStride of the yD…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 4.1.20. cudnnSpatialTfGridGeneratorBackward()

```c
cudnnStatus_t cudnnSpatialTfGridGeneratorBackward(
    cudnnHandle_t                               handle,
    const cudnnSpatialTransformerDescriptor_t   stDesc,
    const void                                 *dgrid,
    void                                       *dtheta)
```

Only 2d transformation is supported.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`dgrid`**：Input. Data pointer to GPU memory contains the input differential data.
- **`dtheta`**：Output. Data pointer to GPU memory contains the output differential data.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters dgrid or dtheta is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. See the following for some examples of non-supported configurations: The dimension of the transformed tensor specified in…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 4.1.21. cudnnSpatialTfSamplerBackward()

```c
cudnnStatus_t cudnnSpatialTfSamplerBackward(
    cudnnHandle_t                              handle,
    const cudnnSpatialTransformerDescriptor_t  stDesc,
    const void                                *alpha,
    const cudnnTensorDescriptor_t              xDesc,
    const void                                *x,
    const void                                *beta,
    const cudnnTensorDescriptor_t              dxDesc,
    void                                      *dx,
    const void                                *alphaDgrid,
    const cudnnTensorDescriptor_t              dyDesc,
    const void                                *dy,
    const void                                *grid,
    const void                                *betaDgrid,
    void                                      *dgrid)
```

Only 2d transformation is supported.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*pri…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.
- **`alphaDgrid, betaDgrid`**：Input. Pointers to scaling factors (in host memory) used to blend the gradient outputs dgrid with prior value in the destination pointer as follows: dstValue = alpha[0]*srcValue +…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`grid`**：Input. A grid of coordinates generated by cudnnSpatialTfGridGeneratorForward().
- **`dgrid`**：Output. Data pointer to GPU memory contains the output differential data.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters x, dx, y, dy, grid, dgrid is NULL. The dimension of dy differs from those specified in stDes…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. See the following for some examples of non-supported configurations: The dimension of transformed tensor > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

---
上一章：[[cuDNN897-API-Ch03-OpsInfer]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch05-CnnInfer]]
