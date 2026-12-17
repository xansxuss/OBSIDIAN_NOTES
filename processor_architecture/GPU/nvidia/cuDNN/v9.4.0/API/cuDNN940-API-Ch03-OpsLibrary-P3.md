---
title: cuDNN 9.4.0 API Reference 03 - cudnn_ops Library（第 3/4 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-ops-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 3 篇：cudnn_ops Library（第 3/4 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 3. cudnn_ops Library（第 3/4 部分）

> 官方頁面：API Reference › cudnn_ops Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnGetNormalizationTrainingReserveSpaceSize()

This function returns the amount of reserve GPU memory workspace the user should allocate for the normalization operation, for the specified normOps input setting. In contrast to the workspace, the reserved space should be preserved between the forward and backward calls, and the data should not be altered.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`xDesc`**：Input. Tensor descriptors for the layer’s x data. For more information, refer to cudnnTensorDescriptor_t.
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION, then this activation is used, otherwise the user may pass NULL.
- **`*sizeInBytes`**：Output. Amount of GPU memory reserved.
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).
- The xDesc tensor descriptor dimension is not within the [4,5] range (only 4D and 5D tensors are supported).

### cudnnGetOpTensorDescriptor()

This function returns the configuration of the passed tensor pointwise math descriptor.

```c
cudnnStatus_t cudnnGetOpTensorDescriptor(
    const cudnnOpTensorDescriptor_t opTensorDesc,
    cudnnOpTensorOp_t               *opTensorOp,
    cudnnDataType_t                 *opTensorCompType,
    cudnnNanPropagation_t           *opTensorNanOpt)
```

Parameters

- **`opTensorDesc`**：Input. Tensor pointwise math descriptor passed to get the configuration from.
- **`opTensorOp`**：Output. Pointer to the tensor pointwise math operation type, associated with this tensor pointwise math descriptor.
- **`opTensorCompType`**：Output. Pointer to the cuDNN data-type associated with this tensor pointwise math descriptor.
- **`opTensorNanOpt`**：Output. Pointer to the NAN propagation option associated with this tensor pointwise math descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input tensor pointwise math descriptor passed is invalid.

### cudnnGetPooling2dDescriptor()

This function queries a previously created Pooling2d descriptor object.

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

Parameters

- **`poolingDesc`**：Input. Handle to a previously created pooling descriptor.
- **`mode`**：Output. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Output. Enumerant to specify the Nan propagation mode.
- **`windowHeight`**：Output. Height of the pooling window.
- **`windowWidth`**：Output. Width of the pooling window.
- **`verticalPadding`**：Output. Size of vertical padding.
- **`horizontalPadding`**：Output. Size of horizontal padding.
- **`verticalStride`**：Output. Pooling vertical stride.
- **`horizontalStride`**：Output. Pooling horizontal stride.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.

### cudnnGetPooling2dForwardOutputDim()

This function provides the output dimensions of a tensor after Pooling2d has been applied.

```c
cudnnStatus_t cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t      poolingDesc,
    const cudnnTensorDescriptor_t       inputDesc,
    int                                *outN,
    int                                *outC,
    int                                *outH,
    int                                *outW)
```

Each dimension h and w of the output images is computed as follows:

```c
outputDim = 1 + (inputDim + 2*padding - windowDim)/poolingStride;
```

Parameters

- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`inputDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`N`**：Output. Number of images in the output.
- **`C`**：Output. Number of channels in the output.
- **`H`**：Output. Height of images in the output.
- **`W`**：Output. Width of images in the output.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: poolingDesc has not been initialized. poolingDesc or inputDesc has an invalid number of dimensions (2 and 4 respectively are required).
- poolingDesc has not been initialized.
- poolingDesc or inputDesc has an invalid number of dimensions (2 and 4 respectively are required).

### cudnnGetPoolingNdDescriptor()

This function queries a previously initialized generic PoolingNd descriptor object.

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

Parameters

- **`poolingDesc`**：Input. Handle to a previously created pooling descriptor.
- **`nbDimsRequested`**：Input. Dimension of the expected pooling descriptor. It is also the minimum size of the arrays windowDimA, paddingA, and strideA in order to be able to hold the results.
- **`mode`**：Output. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`nbDims`**：Output. Actual dimension of the pooling descriptor.
- **`windowDimA`**：Output. Array of dimension of at least nbDimsRequested that will be filled with the window parameters from the provided pooling descriptor.
- **`paddingA`**：Output. Array of dimension of at least nbDimsRequested that will be filled with the padding parameters from the provided pooling descriptor.
- **`strideA`**：Output. Array of dimension at least nbDimsRequested that will be filled with the stride parameters from the provided pooling descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDimsRequested is greater than CUDNN_DIM_MAX.

### cudnnGetPoolingNdForwardOutputDim()

This function provides the output dimensions of a tensor after PoolingNd has been applied.

```c
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t  poolingDesc,
    const cudnnTensorDescriptor_t   inputDesc,
    int                             nbDims,
    int                             outDimA[])
```

Each dimension of the (nbDims-2)-D images of the output tensor is computed as follows:

```c
outputDim = 1 + (inputDim + 2*padding - windowDim)/poolingStride;
```

Parameters

- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`inputDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`nbDims`**：Input. Number of dimensions in which pooling is to be applied.
- **`outDimA`**：Output. Array of nbDims output dimensions.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: poolingDesc has not been initialized. The value of nbDims is inconsistent with the dimensionality of poolingDesc and inputDesc.
- poolingDesc has not been initialized.
- The value of nbDims is inconsistent with the dimensionality of poolingDesc and inputDesc.

### cudnnGetReduceTensorDescriptor()

This function queries a previously initialized reduce tensor descriptor object.

```c
cudnnStatus_t cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t reduceTensorDesc,
    cudnnReduceTensorOp_t               *reduceTensorOp,
    cudnnDataType_t                     *reduceTensorCompType,
    cudnnNanPropagation_t               *reduceTensorNanOpt,
    cudnnReduceTensorIndices_t          *reduceTensorIndices,
    cudnnIndicesType_t                  *reduceTensorIndicesType)
```

Parameters

- **`reduceTensorDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`reduceTensorOp`**：Output. Enumerant to specify the reduced tensor operation.
- **`reduceTensorCompType`**：Output. Enumerant to specify the computation datatype of the reduction.
- **`reduceTensorNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`reduceTensorIndices`**：Output. Enumerant to specify the reduced tensor indices.
- **`reduceTensorIndicesType`**：Output. Enumerant to specify the reduced tensor indices type.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was queried successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is NULL.

### cudnnGetReductionIndicesSize()

This is a helper function to return the minimum size of the index space to be passed to the reduction given the input and output tensors.

```c
cudnnStatus_t cudnnGetReductionIndicesSize(
    cudnnHandle_t                       handle,
    const cudnnReduceTensorDescriptor_t reduceDesc,
    const cudnnTensorDescriptor_t       aDesc,
    const cudnnTensorDescriptor_t       cDesc,
    size_t                              *sizeInBytes)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`reduceDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`aDesc`**：Input. Pointer to the input tensor descriptor.
- **`cDesc`**：Input. Pointer to the output tensor descriptor.
- **`sizeInBytes`**：Output. Minimum size of the index space to be passed to the reduction.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The index space size is returned successfully.

### cudnnGetReductionWorkspaceSize()

This is a helper function to return the minimum size of the workspace to be passed to the reduction given the input and output tensors.

```c
cudnnStatus_t cudnnGetReductionWorkspaceSize(
    cudnnHandle_t                       handle,
    const cudnnReduceTensorDescriptor_t reduceDesc,
    const cudnnTensorDescriptor_t       aDesc,
    const cudnnTensorDescriptor_t       cDesc,
    size_t                              *sizeInBytes)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`reduceDesc`**：Input. Pointer to a previously initialized reduce tensor descriptor object.
- **`aDesc`**：Input. Pointer to the input tensor descriptor.
- **`cDesc`**：Input. Pointer to the output tensor descriptor.
- **`sizeInBytes`**：Output. Minimum size of the index space to be passed to the reduction.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The workspace size is returned successfully.

### cudnnGetTensor4dDescriptor()

This function queries the parameters of the previously initialized Tensor4d descriptor object.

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

Parameters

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
Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation succeeded.

### cudnnGetTensorNdDescriptor()

This function retrieves values stored in a previously initialized TensorNd descriptor object.

```c
cudnnStatus_t cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t   tensorDesc,
    int                             nbDimsRequested,
    cudnnDataType_t                *dataType,
    int                            *nbDims,
    int                             dimA[],
    int                             strideA[])
```

Parameters

- **`tensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`nbDimsRequested`**：Input. Number of dimensions to extract from a given tensor descriptor. It is also the minimum size of the arrays dimA and strideA. If this number is greater than the resulting nbDims[0], only nbDims[0] dimensions will be returned.
- **`datatype`**：Output. Data type.
- **`nbDims`**：Output. Actual number of dimensions of the tensor will be returned in nbDims[0].
- **`dimA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the dimensions from the provided tensor descriptor.
- **`strideA`**：Output. Array of dimensions of at least nbDimsRequested that will be filled with the strides from the provided tensor descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either tensorDesc or nbDims pointer is NULL.

### cudnnGetTensorSizeInBytes()

This function returns the size of the tensor in memory in respect to the given descriptor. This function can be used to know the amount of GPU memory to be allocated to hold that tensor.

```c
cudnnStatus_t cudnnGetTensorSizeInBytes(
    const cudnnTensorDescriptor_t   tensorDesc,
    size_t                         *size)
```

Parameters

- **`tensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`size`**：Output. Size in bytes needed to hold the tensor in GPU memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were returned successfully.

### cudnnGetTensorTransformDescriptor()

This function has been deprecated in cuDNN 9.0.

This function returns the values stored in a previously initialized tensor transform descriptor.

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

Parameters

- **`transformDesc`**：Input. A previously initialized tensor transform descriptor.
- **`nbDimsRequested`**：Input. The number of dimensions to consider. For more information, refer to Tensor Descriptor.
- **`destFormat`**：Output. The transform format that will be returned.
- **`padBeforeA[]`**：Output. An array filled with the amount of padding to add before each dimension. The dimension of this padBeforeA[] parameter is equal to nbDimsRequested.
- **`padAfterA[]`**：Output. An array filled with the amount of padding to add after each dimension. The dimension of this padBeforeA[] parameter is equal to nbDimsRequested.
- **`foldA[]`**：Output. An array that was filled with the folding parameters for each spatial dimension. The dimension of this foldA[] array is nbDimsRequested-2.
- **`direction`**：Output. The setting that selects folding or unfolding. For more information, refer to cudnnFoldingDirection_t.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The results were obtained successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If transformDesc is NULL or if nbDimsRequested is less than 3 or greater than CUDNN_DIM_MAX.

### cudnnInitTransformDest()

This function has been deprecated in cuDNN 9.0.

This function initializes and returns a destination tensor descriptor destDesc for tensor transform operations. The initialization is done with the desired parameters described in the transform descriptor cudnnTensorDescriptor_t.

```c
cudnnStatus_t cudnnInitTransformDest(
    const cudnnTensorTransformDescriptor_t transformDesc,
    const cudnnTensorDescriptor_t srcDesc,
    cudnnTensorDescriptor_t destDesc,
    size_t *destSizeInBytes);
```

The returned Tensor descriptor will be packed.

Parameters

- **`transformDesc`**：Input. Handle to a previously initialized tensor transform descriptor.
- **`srcDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`destDesc`**：Output. Handle of the tensor descriptor that will be initialized and returned.
- **`destSizeInBytes`**：Output. A pointer to hold the size, in bytes, of the new tensor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The tensor descriptor was initialized successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either srcDesc or destDesc is NULL, or if the tensor descriptors nbDims is incorrect. For more information, refer to Tensor Descriptor..
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If the provided configuration is not 4D.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Function failed to launch on the GPU.

### cudnnLRNCrossChannelBackward()

This function performs the backward LRN layer computation.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor.
- **`lrnMode`**：Input. LRN layer mode of operation. Currently only CUDNN_LRN_CROSS_CHANNEL_DIM1 is implemented. Normalization is performed along the tensor’s dimA[1].
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`yDesc, y`**：Inputs. Tensor descriptor and pointer in device memory for the layer’s y data.
- **`dyDesc, dy`**：Inputs. Tensor descriptor and pointer in device memory for the layer’s input cumulative loss differential data dy (including error backpropagation).
- **`xDesc, x`**：Inputs. Tensor descriptor and pointer in device memory for the layer’s x data. Note that these values are not modified during backpropagation.
- **`dxDesc, dx`**：Outputs. Tensor descriptor and pointer in device memory for the layer’s resulting cumulative loss differential data dx (including error backpropagation).
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y is NULL. Number of input tensor dimensions is 2 or less. LRN descriptor parameters are outside of their valid ranges. One of the tensor parameters is 5D but i…
- One of the tensor pointers x, y is NULL.
- Number of input tensor dimensions is 2 or less.
- LRN descriptor parameters are outside of their valid ranges.
- One of the tensor parameters is 5D but is not in NCDHW DHW-packed format.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: Any of the input tensor datatypes is not the same as any of the output tensor datatype. Any pairwise tensor dimensions mismatch for x, y, dx, or dy. Any tensor…
- Any of the input tensor datatypes is not the same as any of the output tensor datatype.
- Any pairwise tensor dimensions mismatch for x, y, dx, or dy.
- Any tensor parameters strides are negative.

### cudnnLRNCrossChannelForward()

This function performs the forward LRN layer computation.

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

Supported formats are: positive-strided, NCHW and NHWC for 4D x and y, and only NCDHW DHW-packed for 5D (for both x and y). Only non-overlapping 4D and 5D tensors are supported. NCHW layout is preferred for performance.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`normDesc`**：Input. Handle to a previously initialized LRN parameter descriptor.
- **`lrnMode`**：Input. LRN layer mode of operation. Currently only CUDNN_LRN_CROSS_CHANNEL_DIM1 is implemented. Normalization is performed along the tensor’s dimA[1].
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Inputs. Tensor descriptor objects for the input and output tensors.
- **`x`**：Input. Input tensor data pointer in device memory.
- **`y`**：Output. Output tensor data pointer in device memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the tensor pointers x, y is NULL. Number of input tensor dimensions is 2 or less. LRN descriptor parameters are outside of their valid ranges. One of the tensor parameters is 5D but i…
- One of the tensor pointers x, y is NULL.
- Number of input tensor dimensions is 2 or less.
- LRN descriptor parameters are outside of their valid ranges.
- One of the tensor parameters is 5D but is not in NCDHW DHW-packed format.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: Any of the input tensor datatypes is not the same as any of the output tensor datatype. x and y tensor dimensions mismatch. Any tensor parameters strides are n…
- Any of the input tensor datatypes is not the same as any of the output tensor datatype.
- x and y tensor dimensions mismatch.
- Any tensor parameters strides are negative.

### cudnnNormalizationBackward()

This function has been deprecated in cuDNN 9.0.

This function performs backward normalization layer computation that is specified by mode. Per-channel normalization layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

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
...
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, backpropagation, and inference. This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information.

This function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The normOps input can be used to set this function to perform either only the normalization, or normalization followed by activation, or normalization followed by element-wise addition and then activation.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for x, dy, dx.

Higher performance for CUDNN_NORM_PER_CHANNEL mode can be obtained when the following conditions are true:

- All tensors, namely, x, y, dz, dy, and dx must be NHWC-fully packed, and must be of the type CUDNN_DATA_HALF.
- The tensor C dimension should be a multiple of 4.
- The input parameter mode must be set to CUDNN_NORM_PER_CHANNEL.
- The input parameter algo must be set to CUDNN_NORM_ALGO_PERSIST.
- Workspace is not NULL.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationBackwardWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- The content in reserveSpace stored by cudnnNormalizationForwardTraining() must be preserved.
Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`*alphaDataDiff, *betaDataDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient output dx with a prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scalin…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`*alphaParamDiff, *betaParamDiff`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs dNormScaleData and dNormBiasData with prior values in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For mor…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, *xData, yDesc, *yData, dyDesc, *dyData`**：Inputs. Tensor descriptors and pointers in the device memory for the layer’s x data, backpropagated gradient input dy, the original forward output y data. yDesc and yData are not needed if normOps is set to CUDNN_NORM_OPS_NORM, users may pa…
- **`dzDesc, dxDesc`**：Inputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz and dx. dzDesc is not needed when normOps is CUDNN_NORM_OPS_NORM or CUDNN_NORM_OPS_NORM_ACTIVATION, users may pass NULL. For more information,…
- **`*dzData, *dxData`**：Outputs. Tensor descriptors and pointers in the device memory for the computed gradient output dz and dx. *dzData is not needed when normOps is CUDNN_NORM_OPS_NORM or CUDNN_NORM_OPS_NORM_ACTIVATION, users may pass NULL. For more information…
- **`dNormScaleBiasDesc`**：Input. Shared tensor descriptor for the following six tensors: normScaleData, normBiasData, dNormScaleData, and dNormBiasData. The dimensions for this tensor descriptor are dependent on normalization mode. The data type of this tensor descr…
- **`*normScaleData`**：Input. Pointer in the device memory for the normalization scale parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, the quantity scale is referred to as gamma).
- **`*normBiasData`**：Input. Pointers in the device memory for the normalization bias parameter (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta). This parameter is used only…
- **`*dNormScaleData, *dNormBiasData`**：Outputs. Pointers in the device memory for the gradients of normScaleData and normBiasData, respectively.
- **`epsilon`**：Input. Epsilon value used in normalization formula. Its value should be equal to or greater than zero. The same epsilon value should be used in forward and backward functions.
- **`normMeanVarDesc`**：Input. Shared tensor descriptor for the following tensors: savedMean and savedInvVariance. The dimensions for this tensor descriptor are dependent on normalization mode. The data type of this tensor descriptor must be float for FP16 and FP3…
- **`*savedMean, *savedInvVariance`**：Inputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer’s x and normScaleData, normBiasData data has to remain unchanged until this backward function is…
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is used, otherwise the user may pass NULL.
- **`workspace`**：Input. Pointer to the GPU workspace.
- **`workSpaceSizeInBytes`**：Input. The size of the workspace. It must be large enough to trigger the fast NHWC semi-persistent kernel by this function.
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. It must be equal or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xData, dyData, dxData, normScaleData, dNormScaleData, and dNormBiasData is NULL. The number of xDesc, yDesc, o…
- Any of the pointers alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xData, dyData, dxData, normScaleData, dNormScaleData, and dNormBiasData is NULL.
- The number of xDesc, yDesc, or dxDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- dNormScaleBiasDesc dimensions not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for per-channel, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of savedMean, savedInvVariance pointers is NULL.
- epsilon value is less than zero.
- Dimensions or data types mismatch for any pair of xDesc, dyDesc, dxDesc, dNormScaleBiasDesc, or normMeanVarDesc.

### cudnnNormalizationForwardInference()

This function has been deprecated in cuDNN 9.0.

This function performs the forward normalization layer computation for the inference phase. Per-channel normalization layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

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

The input transformation performed by this function is defined as:

```c
y = beta*y + alpha *[normBias + (normScale * (x-estimatedMean)/sqrt(epsilon + estimatedVariance)]
```

The epsilon value has to be the same during training, backpropagation, and inference.

For the training phase, refer to cudnnNormalizationForwardTraining().

Higher performance can be obtained when HW-packed tensors are used for all of x and y.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`*alpha, *beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Inputs. Handles to the previously initialized tensor descriptors.
- **`*x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*y`**：Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the normalization layer.
- **`zDesc, *z`**：Inputs. Tensor descriptors and pointers in device memory for residual addition to the result of the normalization operation, prior to the activation. zDesc and *z are optional and are only used when normOps is CUDNN_NORM_OPS_NORM_ADD_ACTIVA…
- **`normScaleBiasDesc, normScale, normBias`**：Inputs. Tensor descriptors and pointers in device memory for the normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta…
- **`normMeanVarDesc, estimatedMean, estimatedVariance`**：Inputs. Mean and variance tensors and their tensor descriptors. The estimatedMean and estimatedVariance inputs, accumulated during the training phase from the cudnnNormalizationForwardTraining() call, should be passed as inputs here.
- **`activationDesc`**：Input. Descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is used, otherwise the user may pass NULL. Since normOps is on…
- **`epsilon`**：Input. Epsilon value used in the normalization formula. Its value should be equal to or greater than zero.
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than what is supported was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, x, y, normScale, normBias, estimatedMean, and estimatedInvVariance is NULL. The number of xDesc or yDesc tensor descriptor dimensions is not within the range…
- One of the pointers alpha, beta, x, y, normScale, normBias, estimatedMean, and estimatedInvVariance is NULL.
- The number of xDesc or yDesc tensor descriptor dimensions is not within the range of [4,5] (only 4D and 5D tensors are supported).
- normScaleBiasDesc and normMeanVarDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for per-channel, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- epsilon value is less than zero.
- Dimensions or data types mismatch for xDesc and yDesc.

### cudnnNormalizationForwardTraining()

This function has been deprecated in cuDNN 9.0.

This function performs the forward normalization layer computation for the training phase. Depending on mode, different normalization operations will be performed. Per-channel layer is based on the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.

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
...
```

Only 4D and 5D tensors are supported.

The epsilon value has to be the same during training, back propagation, and inference.

For the inference phase, refer to cudnnNormalizationForwardInference().

Higher performance can be obtained when HW-packed tensors are used for both x and y.

This API will trigger the new semi-persistent NHWC kernel when the following conditions are true:

- All tensors, namely, xData, yData must be NHWC-fully packed and must be of the type CUDNN_DATA_HALF.
- The tensor C dimension should be a multiple of 4.
- The input parameter mode must be set to CUDNN_NORM_PER_CHANNEL.
- The input parameter algo must be set to CUDNN_NORM_ALGO_PERSIST.
- workspace is not NULL.
- workSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationForwardTrainingWorkspaceSize().
- reserveSpaceSizeInBytes is equal to or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- The content in reserveSpace stored by cudnnNormalizationForwardTraining() must be preserved.
This workspace is not required to be clean. Moreover, the workspace does not have to remain unchanged between the forward and backward pass, as it is not used for passing any information. This extended function can accept a *workspace pointer to the GPU workspace, and workSpaceSizeInBytes, the size of the workspace, from the user.

The normOps input can be used to set this function to perform either only the normalization, or normalization followed by activation, or normalization followed by element-wise addition and then activation.

Only 4D and 5D tensors are supported. The epsilon value has to be the same during the training, the backpropagation, and the inference.

When the tensor layout is NCHW, higher performance can be obtained when HW-packed tensors are used for xData, yData.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor. For more information, refer to cudnnHandle_t.
- **`mode`**：Input. Mode of operation (per-channel or per-activation). For more information, refer to cudnnNormMode_t.
- **`normOps`**：Input. Mode of post-operative. Currently CUDNN_NORM_OPS_NORM_ACTIVATION and CUDNN_NORM_OPS_NORM_ADD_ACTIVATION are only supported in the NHWC layout. For more information, refer to cudnnNormOps_t. This input can be used to set this function…
- **`algo`**：Input. Algorithm to be performed. For more information, refer to cudnnNormAlgo_t.
- **`*alpha, *beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the layer output value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`xDesc, yDesc`**：Inputs. Handles to the previously initialized tensor descriptors.
- **`*xData`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc, for the layer’s x input data.
- **`*yData`**：Output. Data pointer to GPU memory associated with the tensor descriptor yDesc, for the y output of the normalization layer.
- **`zDesc, *zData`**：Inputs. Tensor descriptors and pointers in device memory for residual addition to the result of the normalization operation, prior to the activation. zDesc and *zData are optional and are only used when normOps is CUDNN_NORM_OPS_NORM_ADD_AC…
- **`normScaleBiasDesc, normScale, normBias`**：Inputs. Tensor descriptors and pointers in device memory for the normalization scale and bias parameters (in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper, bias is referred to as beta…
- **`exponentialAverageFactor`**：Input. Factor used in the moving average computation as follows: runningMean = runningMean*(1-factor) + newMean*factor Use a factor=1/(1+n) at N-th call to the function to get Cumulative Moving Average (CMA) behavior such that: CMA[n] = (x[…
```c
runningMean = runningMean*(1-factor) + newMean*factor
```

```c
CMA[n] = (x[1]+...+x[n])/n
```

```c
Writing
CMA[n+1] = (n*CMA[n]+x[n+1])/(n+1)
= ((n+1)*CMA[n]-CMA[n])/(n+1) + x[n+1]/(n+1)
= CMA[n]*(1-1/(n+1))+x[n+1]*1/(n+1)
= CMA[n]*(1-factor) + x(n+1)*factor
```

- **`normMeanVarDesc`**：Inputs. Tensor descriptor used for following tensors: resultRunningMean, resultRunningVariance, resultSaveMean, resultSaveInvVariance.
- **`*resultRunningMean, *resultRunningVariance`**：Inputs/Outputs. Pointers to the running mean and running variance data. Both these pointers can be NULL but only at the same time. The value stored in resultRunningVariance (or passed as an input in inference mode) is the sample variance an…
- **`epsilon`**：Input. Epsilon value used in the normalization formula. Its value should be equal to or greater than zero.
- **`*resultSaveMean, *resultSaveInvVariance`**：Outputs. Optional cache parameters containing saved intermediate results computed during the forward pass. For this to work correctly, the layer’s x and normScale, normBias data has to remain unchanged until this backward function is called…
- **`activationDesc`**：Input. The tensor descriptor for the activation operation. When the normOps input is set to either CUDNN_NORM_OPS_NORM_ACTIVATION or CUDNN_NORM_OPS_NORM_ADD_ACTIVATION then this activation is used, otherwise the user may pass NULL.
- **`*workspace, workSpaceSizeInBytes`**：Inputs. *workspace is a pointer to the GPU workspace, and workSpaceSizeInBytes is the size of the workspace. When *workspace is not NULL and *workSpaceSizeInBytes is large enough, and the tensor layout is NHWC and the data type configuratio…
- **`*reserveSpace`**：Input. Pointer to the GPU workspace for the reserveSpace.
- **`reserveSpaceSizeInBytes`**：Input. The size of the reserveSpace. Must be equal or larger than the amount required by cudnnGetNormalizationTrainingReserveSpaceSize().
- **`groutCnt`**：Input. Only support 1 for now.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The computation was performed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the pointers alpha, beta, xData, yData, normScale, and normBias is NULL. The number of xDesc or yDesc tensor descriptor dimensions is not within the [4,5] range (only 4D and 5D tensor…
- One of the pointers alpha, beta, xData, yData, normScale, and normBias is NULL.
- The number of xDesc or yDesc tensor descriptor dimensions is not within the [4,5] range (only 4D and 5D tensors are supported).
- normScaleBiasDesc dimensions are not 1xCx1x1 for 4D and 1xCx1x1x1 for 5D for per-channel mode, and are not 1xCxHxW for 4D and 1xCxDxHxW for 5D for per-activation mode.
- Exactly one of resultSaveMean, resultSaveInvVariance pointers are NULL.
- Exactly one of resultRunningMean, resultRunningInvVariance pointers are NULL.
- epsilon value is less than zero.
- Dimensions or data types mismatch for xDesc or yDesc.

### cudnnOpTensor()

This function has been deprecated in cuDNN 9.0.

This function implements the equation C = op(alpha1[0] * A, alpha2[0] * B) + beta[0] * C, given the tensors A, B, and C and the scaling factors alpha1, alpha2, and beta. The op to use is indicated by the descriptor cudnnOpTensorDescriptor_t, meaning, the type of opTensorDesc. Currently-supported ops are listed by the cudnnOpTensorOp_t enum.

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

The following restrictions on the input and destination tensors apply:

- Each dimension of the input tensor A must match the corresponding dimension of the destination tensor C, and each dimension of the input tensor B must match the corresponding dimension of the destination tensor C or must be equal to 1. In t…
| opTensorCompType in opTensorDesc | Tensor A | Tensor B | Destination Tensor C |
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

CUDNN_TENSOR_NCHW_VECT_C is not supported as input tensor format. All tensors up to dimension five (5) are supported. This routine does not support tensor formats beyond these dimensions.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`opTensorDesc`**：Input. Handle to a previously initialized op tensor descriptor.
- **`alpha1, alpha2, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling Parame…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`aDesc, bDesc, cDesc`**：Inputs. Handle to a previously initialized tensor descriptor.
- **`A, B`**：Inputs. Pointer to data of the tensors described by the aDesc and bDesc descriptors, respectively.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: The dimensions of the bias tensor and the output tensor dimensions are above 5. opTensorCompType is not set as stated above.
- The dimensions of the bias tensor and the output tensor dimensions are above 5.
- opTensorCompType is not set as stated above.
- **`CUDNN_STATUS_BAD_PARAM`**：The data type of the destination tensor C is unrecognized, or the restrictions on the input and destination tensors, stated above, are not met.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnOpsVersionCheck()

Cross-library version checker. Each sublibrary has a version checker that checks whether its own version matches that of its dependencies.

```c

```

cudnnStatus_t cudnnOpsVersionCheck(void)

Returns

- **`CUDNN_STATUS_SUCCESS`**：The version check passed.
- **`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`**：The versions are inconsistent.

### cudnnPoolingBackward()

This function has been deprecated in cuDNN 9.0.

This function computes the gradient of a pooling operation.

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

As of cuDNN version 6.0, a deterministic algorithm is implemented for max backwards pooling. This algorithm can be chosen via the pooling mode enum of poolingDesc. The deterministic algorithm has been measured to be up to 50% slower than the legacy max backwards pooling algorithm, or up to 20% faster, depending upon the use case.

Tensor vectorization is not supported for any tensor descriptor arguments in this function. Best performance is expected when using HW-packed tensors. Only 2 and 3 spatial dimensions are supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`poolingDesc`**：Input. Handle to the previously initialized pooling descriptor.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor. Can be NULL for avg pooling.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc. Can be NULL for avg pooling.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyData.
- **`xDesc`**：Input. Handle to the previously initialized output tensor descriptor. Can be NULL for avg pooling.
- **`x`**：Input. Data pointer to GPU memory associated with the output tensor descriptor xDesc. Can be NULL for avg pooling.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the yDesc and dyDesc tensors differ. The strides nStride, cStride, hStride, wStride of the yDesc and dyDesc tensors differ. The dimensions n, c, h, w of the dxDe…
- The dimensions n, c, h, w of the yDesc and dyDesc tensors differ.
- The strides nStride, cStride, hStride, wStride of the yDesc and dyDesc tensors differ.
- The dimensions n, c, h, w of the dxDesc and dxDesc tensors differ.
- The strides nStride, cStride, hStride, wStride of the xDesc and dxDesc tensors differ.
- The datatype of the four tensors differ.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples includes: The wStride of input tensor or output tensor is not 1.
- The wStride of input tensor or output tensor is not 1.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnPoolingForward()

This function has been deprecated in cuDNN 9.0.

This function computes pooling of input values (meaning, the maximum or average of several adjacent values) to produce an output with smaller height and/or width.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`poolingDesc`**：Input. Handle to a previously initialized pooling descriptor.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, INT8, INT8x4, INT8x32, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor. Must be of type FLOAT, DOUBLE, HALF, INT8, INT8x4, INT8x32, or BFLOAT16. For more information, refer to cudnnDataType_t.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c of the input tensor and output tensors differ. The datatype of the input tensor and output tensors differs.
- The dimensions n, c of the input tensor and output tensors differ.
- The datatype of the input tensor and output tensors differs.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

---
上一篇：[[cuDNN940-API-Ch03-OpsLibrary-P2]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch03-OpsLibrary-P4]]
