---
title: cuDNN 8.9.7 API Reference Ch08 - cudnn_adv_train.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 8 章：cudnn_adv_train.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 8 章 cudnn_adv_train.so Library

> 官方章節：8. cudnn_adv_train.so Library

- `cudnn_adv_train.so`：RNN／attention／CTC 的訓練（backward）部分。

## 官方內容（節錄）

## 8.1. Data Type References

### 8.1.1. Enumeration Types

#### 8.1.1.1. cudnnLossNormalizationMode_t

##### Values

- **`CUDNN_LOSS_NORMALIZATION_NONE`**：The input probs of the cudnnCTCLoss() function is expected to be the normalized probability, and the output gradients is the gradient of loss with respect to the unnormalized proba…
- **`CUDNN_LOSS_NORMALIZATION_SOFTMAX`**：The input probs of the cudnnCTCLoss() function is expected to be the unnormalized activation from the previous layer, and the output gradients is the gradient with respect to the a…

#### 8.1.1.2. cudnnWgradMode_t

##### Values

- **`CUDNN_WGRAD_MODE_ADD`**：A weight gradient component corresponding to a new batch of inputs is added to previously evaluated weight gradients. Before using this mode, the buffer holding weight gradients sh…
- **`CUDNN_WGRAD_MODE_SET`**：A weight gradient component, corresponding to a new batch of inputs, overwrites previously stored weight gradients in the output buffer.

## 8.2. API Functions

### 8.2.1. cudnnAdvTrainVersionCheck()

```c
cudnnStatus_t cudnnAdvTrainVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version is consistent with other sub-libraries.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of AdvTrain is not consistent with other sub-libraries. Users should check the installation and make sure all sub-component versions are consistent.

### 8.2.2. cudnnCreateCTCLossDescriptor()

```c
cudnnStatus_t cudnnCreateCTCLossDescriptor(
    cudnnCTCLossDescriptor_t* ctcLossDesc)
```

#### Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set. For more information, refer to cudnnCTCLossDescriptor_t.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：CTC loss descriptor passed to the function is invalid.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Memory allocation for this CTC loss descriptor failed.

### 8.2.3. cudnnCTCLoss()

```c
cudnnStatus_t cudnnCTCLoss(
    cudnnHandle_t                        handle,
    const   cudnnTensorDescriptor_t      probsDesc,
    const   void                        *probs,
    const   int                          hostLabels[],
    const   int                          hostLabelLengths[],
    const   int                          hostInputLengths[],
    void                                *costs,
    const   cudnnTensorDescriptor_t      gradientsDesc,
    const   void                        *gradients,
    cudnnCTCLossAlgo_t                   algo,
    const   cudnnCTCLossDescriptor_t     ctcLossDesc,
    void                                *workspace,
    size_t                              *workSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`probs`**：Input. Pointer to a previously initialized probabilities tensor. These input probabilities are normalized by softmax.
- **`hostLabels`**：Input. Pointer to a previously initialized labels list, in CPU memory.
- **`hostLabelLengths`**：Input. Pointer to a previously initialized lengths list in CPU memory, to walk the above labels list.
- **`hostInputLengths`**：Input. Pointer to a previously initialized list of the lengths of the timing steps in each batch, in CPU memory.
- **`costs`**：Output. Pointer to the computed costs of CTC.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`gradients`**：Output. Pointer to the computed gradients of CTC. These computed gradient outputs are with respect to the unnormalized activation.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm. For more information, refer to cudnnCTCLossAlgo_t.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor. For more information, refer to cudnnCTCLossDescriptor_t.
- **`workspace`**：Input. Pointer to GPU memory of a workspace needed to be able to execute the specified algorithm.
- **`sizeInBytes`**：Input. Amount of GPU memory needed as workspace to be able to execute the CTC loss computation with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc. The inputLengths do not agree with the first dimension o…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 8.2.4. cudnnCTCLoss_v8()

```c
cudnnStatus_t cudnnCTCLoss_v8(
    cudnnHandle_t                        handle,
    cudnnCTCLossAlgo_t                   algo,
    const   cudnnCTCLossDescriptor_t     ctcLossDesc,
    const   cudnnTensorDescriptor_t      probsDesc,
    const   void                        *probs,
    const   int                          labels[],
    const   int                          labelLengths[],
    const   int                          inputLengths[],
    void                                *costs,
    const   cudnnTensorDescriptor_t      gradientsDesc,
    const   void                        *gradients,
    size_t                              *workSpaceSizeInBytes,
    void                                *workspace)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm. For more information, refer to cudnnCTCLossAlgo_t.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor. To use this _v8 function, this descriptor must be set using cudnnSetCTCLossDescriptor_v8(). For more information, r…
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`probs`**：Input. Pointer to a previously initialized probabilities tensor. These input probabilities are normalized by softmax.
- **`labels`**：Input. Pointer to a previously initialized labels list, in GPU memory.
- **`labelLengths`**：Input. Pointer to a previously initialized lengths list in GPU memory, to walk the above labels list.
- **`inputLengths`**：Input. Pointer to a previously initialized list of the lengths of the timing steps in each batch, in GPU memory.
- **`costs`**：Output. Pointer to the computed costs of CTC.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`gradients`**：Output. Pointer to the computed gradients of CTC. These computed gradient outputs are with respect to the unnormalized activation.
- **`workspace`**：Input. Pointer to GPU memory of a workspace needed to be able to execute the specified algorithm.
- **`sizeInBytes`**：Input. Amount of GPU memory needed as a workspace to be able to execute the CTC loss computation with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc. The inputLengths do not agree with the first dimension o…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 8.2.5. cudnnDestroyCTCLossDescriptor()

```c
cudnnStatus_t cudnnDestroyCTCLossDescriptor(
    cudnnCTCLossDescriptor_t 	ctcLossDesc)
```

#### Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.

### 8.2.6. cudnnFindRNNBackwardDataAlgorithmEx()

This function attempts all available cuDNN algorithms for cudnnRNNBackwardData(), using user-allocated GPU memory. It outputs the parameters that influence the performance of the algorithm to a user-allocated array of cudnnAlgorithmPerformance_t. These parameter metrics are written in sorted fashion…

```c
cudnnStatus_t cudnnFindRNNBackwardDataAlgorithmEx(
    cudnnHandle_t                    handle,
    const cudnnRNNDescriptor_t       rnnDesc,
    const int                        seqLength,
    const cudnnTensorDescriptor_t    *yDesc,
    const void                       *y,
    const cudnnTensorDescriptor_t    *dyDesc,
    const void                       *dy,
    const cudnnTensorDescriptor_t    dhyDesc,
    const void                       *dhy,
    const cudnnTensorDescriptor_t    dcyDesc,
    const void                       *dcy,
    const cudnnFilterDescriptor_t    wDesc,
    const void                       *w,
    const cudnnTensorDescriptor_t    hxDesc,
    const void                       *hx,
    const cudnnTensorDescriptor_t    cxDesc,
    const void                       *cx,
    const cudnnTensorDescriptor_t    *dxDesc,
    void                             *dx,
    const cudnnTensorDescriptor_t    dhxDesc,
    void                             *dhx,
    const cudnnTensorDescriptor_t    dcxDesc,
    void                             *dcx,
    const float                      findIntensity,
    const int                        requestedAlgoCount,
    int                              *returnedAlgoCount,
    cudnnAlgorithmPerformance_t      *perfResults,
    void                             *workspace,
    size_t                           workSpaceSizeInBytes,
...
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Input. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`dyDesc`**：Input. An array of fully packed tensor descriptors describing the gradient at the output from each recurrent iteration (one descriptor per iteration). The second dimension of the t…
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array dyDesc.
- **`dhyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to i…
- **`dhy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dhyDesc. If a NULL pointer is passed, the gradients at the final hidden state of the network will be initial…
- **`dcyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final cell state of the RNN. The first dimension of the tensor depends on the direction argument used to ini…
- **`dcy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dcyDesc. If a NULL pointer is passed, the gradients at the final cell state of the network will be initializ…
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`dxDesc`**：Input. An array of fully packed tensor descriptors describing the gradient at the input of each recurrent iteration (one descriptor per iteration). The first dimension (batch size)…
- **`dx`**：Output. Data pointer to GPU memory associated with the tensor descriptors in the array dxDesc.
- **`dhxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to…
- **`dhx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dhxDesc. If a NULL pointer is passed, the gradient at the hidden input of the network will not be set.
- **`dcxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial cell state of the RNN. The first dimension of the tensor depends on the direction argument used to in…
- **`dcx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dcxDesc. If a NULL pointer is passed, the gradient at the cell input of the network will not be set.
- **`findIntensity`**：Input.This input was previously unused in versions prior to cuDNN 7.2.0. It is used in cuDNN 7.2.0 and later versions to control the overall runtime of the RNN find algorithms, by…
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors dhxDesc, wDesc, hxDesc, cxDesc, dcxDesc, dhyDesc, or dcyDesc or…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.7. cudnnFindRNNBackwardWeightsAlgorithmEx()

This function attempts all available cuDNN algorithms for cudnnRNNBackwardWeights(), using user-allocated GPU memory. It outputs the parameters that influence the performance of the algorithm to a user-allocated array of cudnnAlgorithmPerformance_t. These parameter metrics are written in sorted fash…

```c
cudnnStatus_t cudnnFindRNNBackwardWeightsAlgorithmEx(
    cudnnHandle_t                    handle,
    const cudnnRNNDescriptor_t       rnnDesc,
    const int                        seqLength,
    const cudnnTensorDescriptor_t    *xDesc,
    const void                       *x,
    const cudnnTensorDescriptor_t    hxDesc,
    const void                       *hx,
    const cudnnTensorDescriptor_t    *yDesc,
    const void                       *y,
    const float                      findIntensity,
    const int                        requestedAlgoCount,
    int                              *returnedAlgoCount,
    cudnnAlgorithmPerformance_t      *perfResults,
    const void                       *workspace,
    size_t                           workSpaceSizeInBytes,
    const cudnnFilterDescriptor_t    dwDesc,
    void                             *dw,
    const void                       *reserveSpace,
    size_t                           reserveSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`xDesc`**：Input. An array of fully packed tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors…
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array xDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Input. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`findIntensity`**：Input.This input was previously unused in versions prior to cuDNN 7.2.0. It is used in cuDNN 7.2.0 and later versions to control the overall runtime of the RNN find algorithms, by…
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor describing the gradients of the weights for the RNN.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter descriptor dwDesc.
- **`reserveSpace`**：Input. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, dwDesc or one of the descriptors in xDesc, yDesc is inv…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.8. cudnnFindRNNForwardTrainingAlgorithmEx()

This function attempts all available cuDNN algorithms for cudnnRNNForwardTraining(), using user-allocated GPU memory. It outputs the parameters that influence the performance of the algorithm to a user-allocated array of cudnnAlgorithmPerformance_t. These parameter metrics are written in sorted fash…

```c
cudnnStatus_t cudnnFindRNNForwardTrainingAlgorithmEx(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *xDesc,
    const void                     *x,
    const cudnnTensorDescriptor_t   hxDesc,
    const void                     *hx,
    const cudnnTensorDescriptor_t   cxDesc,
    const void                     *cx,
    const cudnnFilterDescriptor_t   wDesc,
    const void                     *w,
    const cudnnTensorDescriptor_t  *yDesc,
    void                           *y,
    const cudnnTensorDescriptor_t   hyDesc,
    void                           *hy,
    const cudnnTensorDescriptor_t   cyDesc,
    void                           *cy,
    const float                    findIntensity,
    const int                      requestedAlgoCount,
    int                            *returnedAlgoCount,
    cudnnAlgorithmPerformance_t    *perfResults,
    void                           *workspace,
    size_t                          workSpaceSizeInBytes,
    void                           *reserveSpace,
    size_t                          reserveSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`xDesc`**：Input. An array of fully packed tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors…
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array xDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDesc…
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize rn…
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`findIntensity`**：Input.This input was previously unused in versions prior to cuDNN 7.2.0. It is used in cuDNN 7.2.0 and later versions to control the overall runtime of the RNN find algorithms, by…
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, cxDesc, wDesc, hyDesc, or cyDesc or one of the descript…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.9. cudnnGetCTCLossDescriptor()

```c
cudnnStatus_t cudnnGetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t*                 compType)
```

#### Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### 8.2.10. cudnnGetCTCLossDescriptorEx()

```c
cudnnStatus_t cudnnGetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t                 *compType,
    cudnnLossNormalizationMode_t    *normMode,
    cudnnNanPropagation_t           *gradMode)
```

#### Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
- **`normMode`**：Output. Input normalization type for this CTC loss function descriptor. For more information, see cudnnLossNormalizationMode_t.
- **`gradMode`**：Output. NaN propagation type for this CTC loss function descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### 8.2.11. cudnnGetCTCLossDescriptor_v8()

```c
cudnnStatus_t cudnnGetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t                 *compType,
    cudnnLossNormalizationMode_t    *normMode,
    cudnnNanPropagation_t           *gradMode,
    int                             *maxLabelLength)
```

#### Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
- **`normMode`**：Output. Input normalization type for this CTC loss function descriptor. For more information, see cudnnLossNormalizationMode_t.
- **`gradMode`**：Output. NaN propagation type for this CTC loss function descriptor.
- **`maxLabelLength`**：Output. The max label length for this CTC loss function descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### 8.2.12. cudnnGetCTCLossWorkspaceSize()

```c
cudnnStatus_t cudnnGetCTCLossWorkspaceSize(
    cudnnHandle_t                        handle,
    const   cudnnTensorDescriptor_t      probsDesc,
    const   cudnnTensorDescriptor_t      gradientsDesc,
    const   int                         *labels,
    const   int                         *labelLengths,
    const   int                         *inputLengths,
    cudnnCTCLossAlgo_t                   algo,
    const   cudnnCTCLossDescriptor_t     ctcLossDesc,
    size_t                              *sizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`labels`**：Input. Pointer to a previously initialized labels list.
- **`labelLengths`**：Input. Pointer to a previously initialized lengths list, to walk the above labels list.
- **`inputLengths`**：Input. Pointer to a previously initialized list of the lengths of the timing steps in each batch.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute the CTC loss computation with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc. The inputLengths do not agree with the first dimension o…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.

### 8.2.13. cudnnGetCTCLossWorkspaceSize_v8()

```c
cudnnStatus_t cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t                        handle,
    cudnnCTCLossAlgo_t                   algo,
    const   cudnnCTCLossDescriptor_t     ctcLossDesc,
    const   cudnnTensorDescriptor_t      probsDesc,
    const   cudnnTensorDescriptor_t      gradientsDesc,
    size_t                              *sizeInBytes
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor.
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute the CTC loss computation with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.

### 8.2.14. cudnnGetRNNBackwardDataAlgorithmMaxCount()

### 8.2.15. cudnnGetRNNForwardTrainingAlgorithmMaxCount()

### 8.2.16. cudnnMultiHeadAttnBackwardData()

```c
cudnnStatus_t cudnnMultiHeadAttnBackwardData(
	cudnnHandle_t handle,
	const cudnnAttnDescriptor_t attnDesc,
	const int loWinIdx[],
	const int hiWinIdx[],
	const int devSeqLengthsDQDO[],
	const int devSeqLengthsDKDV[],
	const cudnnSeqDataDescriptor_t doDesc,
	const void *dout,
	const cudnnSeqDataDescriptor_t dqDesc,
	void *dqueries,
	const void *queries,
	const cudnnSeqDataDescriptor_t dkDesc,
	void *dkeys,
	const void *keys,
	const cudnnSeqDataDescriptor_t dvDesc,
	void *dvalues,
	const void *values,
	size_t weightSizeInBytes,
	const void *weights,
	size_t workSpaceSizeInBytes,
	void *workSpace,
	size_t reserveSpaceSizeInBytes,
	void *reserveSpace);
```

The cudnnMultiHeadAttnBackwardData() function does not output partial derivatives for residual connections because this result is equal to δ out . If the multi-head attention model enables residual connections sourced directly from Q, then the dout tensor needs to be added to dqueries to obtain the…

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`loWinIdx[], hiWinIdx[]`**：Input. Two host integer arrays specifying the start and end indices of the attention window for each Q time-step. The start index in K, V sets is inclusive, and the end index is ex…
- **`devSeqLengthsDQDO[]`**：Input. Device array containing a copy of the sequence length array from the dqDesc or doDesc sequence data descriptor.
- **`devSeqLengthsDKDV[]`**：Input. Device array containing a copy of the sequence length array from the dkDesc or dvDesc sequence data descriptor.
- **`doDesc`**：Input. Descriptor for the δ out gradients (vectors of partial derivatives of the loss function with respect to the multi-head attention outputs).
- **`dout`**：Pointer to δ out gradient data in the device memory.
- **`dqDesc`**：Input. Descriptor for queries and dqueries sequence data.
- **`dqueries`**：Output. Device pointer to gradients of the loss function computed with respect to queries vectors.
- **`queries`**：Input. Pointer to queries data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`dkDesc`**：Input. Descriptor for keys and dkeys sequence data.
- **`dkeys`**：Output. Device pointer to gradients of the loss function computed with respect to keys vectors.
- **`keys`**：Input. Pointer to keys data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`dvDesc`**：Input. Descriptor for values and dvalues sequence data.
- **`dvalues`**：Output. Device pointer to gradients of the loss function computed with respect to values vectors.
- **`values`**：Input. Pointer to values data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`weightSizeInBytes`**：Input. Size of the weight buffer in bytes where all multi-head attention trainable parameters are stored.
- **`weights`**：Input. Address of the weight buffer in the device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the work-space buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Address of the work-space buffer in the device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls.
- **`reserveSpace`**：Input/Output. Address to the reserve-space buffer in the device memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Insufficient amount of shared memory to launch a GPU kernel.

### 8.2.17. cudnnMultiHeadAttnBackwardWeights()

```c
cudnnStatus_t cudnnMultiHeadAttnBackwardWeights(
	cudnnHandle_t handle,
	const cudnnAttnDescriptor_t attnDesc,
	cudnnWgradMode_t addGrad,
	const cudnnSeqDataDescriptor_t qDesc,
	const void *queries,
	const cudnnSeqDataDescriptor_t kDesc,
	const void *keys,
	const cudnnSeqDataDescriptor_t vDesc,
	const void *values,
	const cudnnSeqDataDescriptor_t doDesc,
	const void *dout,
	size_t weightSizeInBytes,
	const void *weights,
	void *dweights,
	size_t workSpaceSizeInBytes,
	void *workSpace,
	size_t reserveSpaceSizeInBytes,
	void *reserveSpace);
```

All gradient results with respect to weights and biases are written to the dweights buffer. The size and the organization of the dweights buffer is the same as the weights buffer that holds multi-head attention weights and biases. The cuDNN multiHeadAttention sample code demonstrates how to access t…

Gradient of the loss function with respect to weights or biases is typically computed over multiple batches. In such a case, partial results computed for each batch should be summed together. The addGrad argument specifies if the gradients from the current batch should be added to previously compute…

The cudnnMultiHeadAttnBackwardWeights() function should be invoked after cudnnMultiHeadAttnBackwardData(). The queries, keys, values, weights, and reserveSpace arguments should be the same as in cudnnMultiHeadAttnForward() and cudnnMultiHeadAttnBackwardData() calls. The dout argument should be the s…

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`addGrad`**：Input. Weight gradient output mode.
- **`qDesc`**：Input. Descriptor for the query sequence data.
- **`queries`**：Input. Pointer to queries sequence data in the device memory.
- **`kDesc`**：Input. Descriptor for the keys sequence data.
- **`keys`**：Input. Pointer to keys sequence data in the device memory.
- **`vDesc`**：Input. Descriptor for the values sequence data.
- **`values`**：Input. Pointer to values sequence data in the device memory.
- **`doDesc`**：Input. Descriptor for the δ out gradients (vectors of partial derivatives of the loss function with respect to the multi-head attention outputs).
- **`dout`**：Input. Pointer to δ out gradient data in the device memory.
- **`weightSizeInBytes`**：Input. Size of the weights and dweights buffers in bytes.
- **`weights`**：Input. Address of the weight buffer in the device memory.
- **`dweights`**：Output. Address of the weight gradient buffer in the device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the work-space buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Address of the work-space buffer in the device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls.
- **`reserveSpace`**：Input/Output. Address to the reserve-space buffer in the device memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.

### 8.2.18. cudnnRNNBackwardData()

```c
cudnnStatus_t cudnnRNNBackwardData(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *yDesc,
    const void                     *y,
    const cudnnTensorDescriptor_t  *dyDesc,
    const void                     *dy,
    const cudnnTensorDescriptor_t   dhyDesc,
    const void                     *dhy,
    const cudnnTensorDescriptor_t   dcyDesc,
    const void                     *dcy,
    const cudnnFilterDescriptor_t   wDesc,
    const void                     *w,
    const cudnnTensorDescriptor_t   hxDesc,
    const void                     *hx,
    const cudnnTensorDescriptor_t   cxDesc,
    const void                     *cx,
    const cudnnTensorDescriptor_t  *dxDesc,
    void                           *dx,
    const cudnnTensorDescriptor_t   dhxDesc,
    void                           *dhx,
    const cudnnTensorDescriptor_t   dcxDesc,
    void                           *dcx,
    void                           *workspace,
    size_t                          workSpaceSizeInBytes,
    const void                     *reserveSpace,
    size_t                          reserveSpaceSizeInBytes)
```

This routine executes the recurrent neural network described by rnnDesc with output gradients dy, dhy, and dhc, weights w and input gradients dx, dhx, and dcx. workspace is required for intermediate storage. The data in reserveSpace must have previously been generated by cudnnRNNForwardTraining(). T…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor. For more information, refer to cudnnRNNDescriptor_t.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). For more information, refer to cudnnTensorDes…
- **`y`**：Input. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`dyDesc`**：Input. An array of fully packed tensor descriptors describing the gradient at the output from each recurrent iteration (one descriptor per iteration). The second dimension of the t…
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array dyDesc.
- **`dhyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to i…
- **`dhy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dhyDesc. If a NULL pointer is passed, the gradients at the final hidden state of the network will be initial…
- **`dcyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final cell state of the RNN. The first dimension of the tensor depends on the direction argument used to ini…
- **`dcy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dcyDesc. If a NULL pointer is passed, the gradients at the final cell state of the network will be initializ…
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`dxDesc`**：Input. An array of fully packed tensor descriptors describing the gradient at the input of each recurrent iteration (one descriptor per iteration). The first dimension (batch size)…
- **`dx`**：Output. Data pointer to GPU memory associated with the tensor descriptors in the array dxDesc.
- **`dhxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to…
- **`dhx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dhxDesc. If a NULL pointer is passed, the gradient at the hidden input of the network will not be set.
- **`dcxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial cell state of the RNN. The first dimension of the tensor depends on the direction argument used to in…
- **`dcx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dcxDesc. If a NULL pointer is passed, the gradient at the cell input of the network will not be set.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors dhxDesc, wDesc, hxDesc, cxDesc, dcxDesc, dhyDesc, or dcyDesc or…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN i…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.19. cudnnRNNBackwardData_v8()

```c
cudnnStatus_t cudnnRNNBackwardData_v8(
    cudnnHandle_t handle,
    cudnnRNNDescriptor_t rnnDesc,
    const int32_t devSeqLengths[],
    cudnnRNNDataDescriptor_t yDesc,
    const void *y,
    const void *dy,
    cudnnRNNDataDescriptor_t xDesc,
    void *dx,
    cudnnTensorDescriptor_t hDesc,
    const void *hx,
    const void *dhy,
    void *dhx,
    cudnnTensorDescriptor_t cDesc,
    const void *cx,
    const void *dcy,
    void *dcx,
    size_t weightSpaceSize,
    const void *weightSpace,
    size_t workSpaceSize,
    void *workSpace,
    size_t reserveSpaceSize,
    void *reserveSpace);
```

Locations of x, y, hx, cx, hy, cy, dx, dy, dhx, dcx, dhy, and dcy signals a multi-layer RNN model are shown in the following figure. Note that internal RNN signals (between time-steps and between layers) are not exposed by the cudnnRNNBackwardData_v8() function.

Memory addresses to the primary RNN output y, the initial hidden state hx, and the initial cell state cx (for LSTM only) should point to the same data as in the preceding cudnnRNNForward() call. The dy and dx pointers cannot be NULL.

The cudnnRNNBackwardData_v8() function accepts any combination of dhy, dhx, dcy, dcx buffer addresses being NULL. When dhy or dcy are NULL, it is assumed that those inputs are zero. When dhx or dcx pointers are NULL then the corresponding results are not written by cudnnRNNBackwardData_v8().

When all hx, dhy, dhx pointers are NULL, then the corresponding tensor descriptor hDesc can be NULL too. The same rule applies to the cx, dcy, dcx pointers and the cDesc tensor descriptor.

The cudnnRNNBackwardData_v8() function allows the user to use padded layouts for inputs y, dy, and output dx. In padded or unpacked layouts (CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED) each sequence of vectors in a mini-batch has a fixed length defined by th…

Each padded, fixed-length sequence starts from a segment of valid vectors. The valid vector count is stored in seqLengthArray passed to cudnnSetRNNDataDescriptor(), such that 0 < seqLengthArray[i] <= maxSeqLength for all sequences in a mini-batch, that is, for i=0..batchSize-1. The remaining padding…

In addition, a packed sequence-major layout: CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED can be selected by the user. In the latter layout, sequences of vectors in a mini-batch are sorted in the descending order according to the sequence lengths. First, all vectors for time step zero are stored. They are…

The same layout type must be specified in xDesc and yDesc descriptors.

Two host arrays named seqLengthArray in xDesc and yDesc RNN data descriptors must be the same. In addition, a copy of seqLengthArray in the device memory must be passed via the devSeqLengths argument. This array is supplied directly to GPU kernels. Starting in cuDNN 8.9.1, the devSeqLengths paramete…

The cudnnRNNBackwardData_v8() function does not verify that sequence lengths stored in devSeqLengths in GPU memory are the same as in xDesc and yDesc descriptors in CPU memory. Sequence length arrays from xDesc and yDesc descriptors are checked for consistency, however.

The cudnnRNNBackwardData_v8() function must be called after cudnnRNNForward(). The cudnnRNNForward() function should be invoked with the fwdMode argument of type cudnnRNNForward() set to CUDNN_FWD_MODE_TRAINING.

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`devSeqLengths`**：Input. A copy of seqLengthArray from xDesc or yDesc RNN data descriptors. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, poss…
- **`yDesc`**：Input. A previously initialized descriptor corresponding to the RNN model primary output. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray need to match that of xD…
- **`y, dy`**：Input. Data pointers to GPU buffers holding the RNN model primary output and gradient deltas (gradient of the loss function with respect to y). The y output should be produced by t…
- **`xDesc`**：Input. A previously initialized RNN data descriptor corresponding to the gradient of the loss function with respect to the RNN primary model input. The dataType, layout, maxSeqLeng…
- **`dx`**：Output. Data pointer to GPU memory where back-propagated gradients of the loss function with respect to the RNN primary input x should be stored. The vectors are expected to be arr…
- **`hDesc`**：Input. A tensor descriptor describing the initial RNN hidden state hx and gradients of the loss function with respect to the initial of the final hidden state. Hidden state data an…
- **`hx, dhy`**：Input. Addresses of GPU buffers with the RNN initial hidden state hx and gradient deltas dhy. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is pas…
- **`dhx`**：Output. Pointer to the GPU buffer where first-order derivatives corresponding to initial hidden state variables should be stored. Data dimensions are described by the hDesc tensor…
- **`cDesc`**：Input. For LSTM networks only. A tensor descriptor describing the initial cell state cx and gradients of the loss function with respect to the initial of the final cell state. Cell…
- **`cx, dcy`**：Input. For LSTM networks only. Addresses of GPU buffers with the initial LSTM state data and gradient deltas dcy. Data dimensions are described by the cDesc tensor descriptor. If a…
- **`dcx`**：Output. For LSTM networks only. Pointer to the GPU buffer where first-order derivatives corresponding to initial LSTM state variables should be stored. Data dimensions are describe…
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight-space buffer.
- **`weightSpace`**：Input. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is specified CUDNN_…
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. For example: some input descriptors are NULL settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descriptors are invalid w…
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN i…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory.

### 8.2.20. cudnnRNNBackwardDataEx()

```c
cudnnStatus_t cudnnRNNBackwardDataEx(
    cudnnHandle_t                     handle,
    const cudnnRNNDescriptor_t        rnnDesc,
    const cudnnRNNDataDescriptor_t    yDesc,
    const void                        *y,
    const cudnnRNNDataDescriptor_t    dyDesc,
    const void                        *dy,
    const cudnnRNNDataDescriptor_t    dcDesc,
    const void                        *dcAttn,
    const cudnnTensorDescriptor_t     dhyDesc,
    const void                        *dhy,
    const cudnnTensorDescriptor_t     dcyDesc,
    const void                        *dcy,
    const cudnnFilterDescriptor_t     wDesc,
    const void                        *w,
    const cudnnTensorDescriptor_t     hxDesc,
    const void                        *hx,
    const cudnnTensorDescriptor_t     cxDesc,
    const void                        *cx,
    const cudnnRNNDataDescriptor_t    dxDesc,
    void                              *dx,
    const cudnnTensorDescriptor_t     dhxDesc,
    void                              *dhx,
    const cudnnTensorDescriptor_t     dcxDesc,
    void                              *dcx,
    const cudnnRNNDataDescriptor_t    dkDesc,
    void                              *dkeys,
    void                              *workSpace,
    size_t                            workSpaceSizeInBytes,
    void                              *reserveSpace,
...
```

This routine is the extended version of the function cudnnRNNBackwardData(). This function cudnnRNNBackwardDataEx() allows the user to use an unpacked (padded) layout for input y and output dx.

In the unpacked layout, each sequence in the mini-batch is considered to be of fixed length, specified by maxSeqLength in its corresponding RNNDataDescriptor. Each fixed-length sequence, for example, the nth sequence in the mini-batch, is composed of a valid segment specified by the seqLengthArray[n…

With the unpacked layout, both sequence major (meaning, time major) and batch major are supported. For backward compatibility, the packed sequence major layout is supported. However, similar to the non-extended function cudnnRNNBackwardData(), the sequences in the mini-batch need to be sorted in des…

#### Parameters

- **`handle`**：Input. Handle to a previously created This function is deprecated starting in cuDNN 8.0.0. context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`yDesc`**：Input. A previously initialized RNN data descriptor. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTrainingEx().
- **`y`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor yDesc. The vectors are expected to be laid out in memory according to the layout specified by yDesc. T…
- **`dyDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength, batchSize, vectorSize, and seqLengthArray need to match the yDesc previously passed to cudn…
- **`dy`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor dyDesc. The vectors are expected to be laid out in memory according to the layout specified by dyDesc.…
- **`dhyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to i…
- **`dhy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dhyDesc. If a NULL pointer is passed, the gradients at the final hidden state of the network will be initial…
- **`dcyDesc`**：Input. A fully packed tensor descriptor describing the gradients at the final cell state of the RNN. The first dimension of the tensor depends on the direction argument used to ini…
- **`dcy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dcyDesc. If a NULL pointer is passed, the gradients at the final cell state of the network will be initializ…
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTrainingEx(…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero. Mu…
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTraini…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero. Must…
- **`dxDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength, batchSize, vectorSize and seqLengthArray need to match that of xDesc previously passed to c…
- **`dx`**：Output. Data pointer to the GPU memory associated with the RNN data descriptor dxDesc. The vectors are expected to be laid out in memory according to the layout specified by dxDesc…
- **`dhxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial hidden state of the RNN. The descriptor must be set exactly the same way as dhyDesc.
- **`dhx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dhxDesc. If a NULL pointer is passed, the gradient at the hidden input of the network will not be set.
- **`dcxDesc`**：Input. A fully packed tensor descriptor describing the gradient at the initial cell state of the RNN. The descriptor must be set exactly the same way as dcyDesc.
- **`dcx`**：Output. Data pointer to GPU memory associated with the tensor descriptor dcxDesc. If a NULL pointer is passed, the gradient at the cell input of the network will not be set.
- **`dkDesc`**：Reserved. Users may pass in NULL.
- **`dkeys`**：Reserved. Users may pass in NULL.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: Variable sequence length input is passed in while CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is used. CUDNN_R…
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors yDesc, dxdesc, dydesc, dhxDesc, wDesc, hxDesc, cxDesc, dcxDesc,…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN i…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.21. cudnnRNNBackwardWeights()

```c
cudnnStatus_t cudnnRNNBackwardWeights(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *xDesc,
    const void                     *x,
    const cudnnTensorDescriptor_t   hxDesc,
    const void                     *hx,
    const cudnnTensorDescriptor_t  *yDesc,
    const void                     *y,
    const void                     *workspace,
    size_t                          workSpaceSizeInBytes,
    const cudnnFilterDescriptor_t   dwDesc,
    void                           *dw,
    const void                     *reserveSpace,
    size_t                          reserveSpaceSizeInBytes)
```

This routine accumulates weight gradients dw from the recurrent neural network described by rnnDesc with inputs x, hx and outputs y. The mode of operation in this case is additive, the weight gradients calculated will be added to those already existing in dw. workspace is required for intermediate s…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`xDesc`**：Input. An array of fully packed tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors…
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array xDesc.
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Input. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor describing the gradients of the weights for the RNN.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter descriptor dwDesc.
- **`reserveSpace`**：Input. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, dwDesc or one of the descriptors in xDesc, yDesc is inv…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.22. cudnnRNNBackwardWeights_v8()

```c
cudnnStatus_t cudnnRNNBackwardWeights_v8(
    cudnnHandle_t handle,
    cudnnRNNDescriptor_t rnnDesc,
    cudnnWgradMode_t addGrad,
    const int32_t devSeqLengths[],
    cudnnRNNDataDescriptor_t xDesc,
    const void *x,
    cudnnTensorDescriptor_t hDesc,
    const void *hx,
    cudnnRNNDataDescriptor_t yDesc,
    const void *y,
    size_t weightSpaceSize,
    void *dweightSpace,
    size_t workSpaceSize,
    void *workSpace,
    size_t reserveSpaceSize,
    void *reserveSpace);
```

All gradient results ∂ o i / ∂ w j T δ out with respect to weights and biases are written to the dweightSpace buffer. The size and the organization of the dweightSpace buffer is the same as the weightSpace buffer that holds RNN weights and biases.

Gradient of the loss function with respect to weights and biases is typically computed over multiple mini-batches. In such a case, partial results computed for each mini-batch should be aggregated. The addGrad argument specifies if gradients from the current mini-batch should be added to previously…

The same sequence lengths must be specified in the xDesc descriptor and in the device array devSeqLengths. Starting in cuDNN 8.9.1, the devSeqLengths parameter is no longer required and can be set to NULL. The variable sequence length array is transferred automatically to GPU memory by thecudnnRNNBa…

The cudnnRNNBackwardWeights_v8() function should be invoked after cudnnRNNBackwardData().

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`addGrad`**：Input. Weight gradient output mode. For more details, see the description of the cudnnWgradMode_t enumerated type. Currently, only the CUDNN_WGRAD_MODE_ADD mode is supported by the…
- **`devSeqLengths`**：Input. A copy of seqLengthArray from the xDesc RNN data descriptor. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, possibly a…
- **`xDesc`**：Input. A previously initialized descriptor corresponding to the RNN model input data. This is the same RNN data descriptor as used in the preceding cudnnRNNForward() and cudnnRNNBa…
- **`x`**：Input. Pointer to the GPU buffer with the primary RNN input. The same buffer address x should be provided in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`hDesc`**：Input. A tensor descriptor describing the initial RNN hidden state. Hidden state data are fully packed. This is the same tensor descriptor as used in prior cudnnRNNForward() and cu…
- **`hx`**：Input. Pointer to the GPU buffer with the RNN initial hidden state. The same buffer address hx should be provided in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`yDesc`**：Input. A previously initialized descriptor corresponding to the RNN model output data. This is the same RNN data descriptor as used in prior cudnnRNNForward() and cudnnRNNBackwardD…
- **`y`**：Output. Pointer to the GPU buffer with the primary RNN output as generated by the prior cudnnRNNForward() call. Data in the y buffer are described by the yDesc descriptor. Elements…
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight-space buffer.
- **`dweightSpace`**：Output. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. For example: some input descriptors are NULL settings in rnnDesc, xDesc, yDesc, or hDesc descriptors are invalid weightSp…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory.

### 8.2.23. cudnnRNNBackwardWeightsEx()

```c
cudnnStatus_t cudnnRNNBackwardWeightsEx(
    cudnnHandle_t                    handle,
    const cudnnRNNDescriptor_t       rnnDesc,
    const cudnnRNNDataDescriptor_t   xDesc,
    const void                       *x,
    const cudnnTensorDescriptor_t    hxDesc,
    const void                       *hx,
    const cudnnRNNDataDescriptor_t   yDesc,
    const void                       *y,
    void                             *workSpace,
    size_t                           workSpaceSizeInBytes,
    const cudnnFilterDescriptor_t    dwDesc,
    void                             *dw,
    void                             *reserveSpace,
    size_t                           reserveSpaceSizeInBytes)
```

This routine is the extended version of the function cudnnRNNBackwardWeights(). This function cudnnRNNBackwardWeightsEx() allows the user to use an unpacked (padded) layout for input x and output dw.

In the unpacked layout, each sequence in the mini-batch is considered to be of fixed length, specified by maxSeqLength in its corresponding RNNDataDescriptor. Each fixed-length sequence, for example, the nth sequence in the mini-batch, is composed of a valid segment specified by the seqLengthArray[n…

With the unpacked layout, both sequence major (meaning, time major) and batch major are supported. For backward compatibility, the packed sequence major layout is supported. However, similar to the non-extended function cudnnRNNBackwardWeights(), the sequences in the mini-batch need to be sorted in…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`xDesc`**：Input. A previously initialized RNN data descriptor. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTrainingEx().
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array xDesc. Must contain the exact same data previously passed into cudnnRNNForwardTrainingEx().
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTrainingEx(…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero. Mu…
- **`yDesc`**：Input. A previously initialized RNN data descriptor. Must match or be the exact same descriptor previously passed into cudnnRNNForwardTrainingEx().
- **`y`**：Input. Data pointer to GPU memory associated with the output tensor descriptor yDesc. Must contain the exact same data previously produced by cudnnRNNForwardTrainingEx().
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor describing the gradients of the weights for the RNN.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter descriptor dwDesc.
- **`reserveSpace`**：Input. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors xDesc, yDesc, hxDesc, dwDesc is invalid, or has incorrect strid…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.24. cudnnRNNForwardTraining()

```c
cudnnStatus_t cudnnRNNForwardTraining(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *xDesc,
    const void                     *x,
    const cudnnTensorDescriptor_t   hxDesc,
    const void                     *hx,
    const cudnnTensorDescriptor_t   cxDesc,
    const void                     *cx,
    const cudnnFilterDescriptor_t   wDesc,
    const void                     *w,
    const cudnnTensorDescriptor_t  *yDesc,
    void                           *y,
    const cudnnTensorDescriptor_t   hyDesc,
    void                           *hy,
    const cudnnTensorDescriptor_t   cyDesc,
    void                           *cy,
    void                           *workspace,
    size_t                          workSpaceSizeInBytes,
    void                           *reserveSpace,
    size_t                          reserveSpaceSizeInBytes)
```

This routine executes the recurrent neural network described by rnnDesc with inputs x, hx, and cx, weights w and outputs y, hy, and cy. workspace is required for intermediate storage. reserveSpace stores data required for training. The same reserveSpace data must be used for future calls to cudnnRNN…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`xDesc`**：Input. An array of seqLength fully packed tensor descriptors. Each descriptor in the array should have three dimensions that describe the input data format to one recurrent iterati…
```c
strideA[0]=inputSize, strideA[1]=1, strideA[2]=1
```

- **`x`**：Input. Data pointer to GPU memory associated with the array of tensor descriptors xDesc. The input vectors are expected to be packed contiguously with the first vector of iteration…
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDesc…
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize rn…
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, cxDesc, wDesc, hyDesc, cyDesc or one of the descriptors…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.25. cudnnRNNForwardTrainingEx()

```c
cudnnStatus_t cudnnRNNForwardTrainingEx(
    cudnnHandle_t                        handle,
    const cudnnRNNDescriptor_t           rnnDesc,
    const cudnnRNNDataDescriptor_t       xDesc,
    const void                           *x,
    const cudnnTensorDescriptor_t        hxDesc,
    const void                           *hx,
    const cudnnTensorDescriptor_t        cxDesc,
    const void                           *cx,
    const cudnnFilterDescriptor_t        wDesc,
    const void                           *w,
    const cudnnRNNDataDescriptor_t       yDesc,
    void                                 *y,
    const cudnnTensorDescriptor_t        hyDesc,
    void                                 *hy,
    const cudnnTensorDescriptor_t        cyDesc,
    void                                 *cy,
    const cudnnRNNDataDescriptor_t       kDesc,
    const void                           *keys,
    const cudnnRNNDataDescriptor_t       cDesc,
    void                                 *cAttn,
    const cudnnRNNDataDescriptor_t       iDesc,
    void                                 *iAttn,
    const cudnnRNNDataDescriptor_t       qDesc,
    void                                 *queries,
    void                                 *workSpace,
    size_t                               workSpaceSizeInBytes,
    void                                 *reserveSpace,
    size_t                               reserveSpaceSizeInBytes);
```

This routine is the extended version of the cudnnRNNForwardTraining() function. The cudnnRNNForwardTrainingEx() allows the user to use unpacked (padded) layout for input x and output y.

In the unpacked layout, each sequence in the mini-batch is considered to be of fixed length, specified by maxSeqLength in its corresponding RNNDataDescriptor. Each fixed-length sequence, for example, the nth sequence in the mini-batch, is composed of a valid segment specified by the seqLengthArray[n…

With the unpacked layout, both sequence major (meaning, time major) and batch major are supported. For backward compatibility, the packed sequence major layout is supported. However, similar to the non-extended function cudnnRNNForwardTraining(), the sequences in the mini-batch need to be sorted in…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`xDesc`**：Input. A previously initialized RNN Data descriptor. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray need to match that of yDesc.
- **`x`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor xDesc. The input vectors are expected to be laid out in memory according to the layout specified by xD…
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`yDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray need to match that of dyDesc and dxDesc. The parameter vector…
- **`y`**：Output. Data pointer to GPU memory associated with the RNN data descriptor yDesc. The input vectors are expected to be laid out in memory according to the layout specified by yDesc…
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The descriptor must be set exactly the same as hxDesc.
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The descriptor must be set exactly the same as cxDesc.
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`kDesc`**：Reserved. Users may pass in NULL.
- **`keys`**：Reserved. Users may pass in NULL.
- **`cDesc`**：Reserved. Users may pass in NULL.
- **`cAttn`**：Reserved. Users may pass in NULL.
- **`iDesc`**：Reserved. Users may pass in NULL.
- **`iAttn`**：Reserved. Users may pass in NULL.
- **`qDesc`**：Reserved. Users may pass in NULL.
- **`queries`**：Reserved. Users may pass in NULL.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.
- **`reserveSpace`**：Input/Output. Data pointer to GPU memory to be used as a reserve space for this call.
- **`reserveSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided reserveSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: Variable sequence length input is passed in while CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is used. CUDNN_R…
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors xDesc, yDesc, hxDesc, cxDesc, wDesc, hyDesc, and cyDesc is inva…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 8.2.26. cudnnSetCTCLossDescriptor()

```c
cudnnStatus_t cudnnSetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType)
```

```c
cudnnSetCtcLossDescriptor(*) = cudnnSetCtcLossDescriptorEx(*, normMode=CUDNN_LOSS_NORMALIZATION_NONE, gradMode=CUDNN_NOT_PROPAGATE_NAN)
```

#### Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### 8.2.27. cudnnSetCTCLossDescriptorEx()

```c
cudnnStatus_t cudnnSetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType,
    cudnnLossNormalizationMode_t    normMode,
    cudnnNanPropagation_t           gradMode)
```

```c
cudnnSetCtcLossDescriptor(*) = cudnnSetCtcLossDescriptorEx(*, normMode=CUDNN_LOSS_NORMALIZATION_NONE, gradMode=CUDNN_NOT_PROPAGATE_NAN)
```

#### Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
- **`normMode`**：Input. Input normalization type for this CTC loss function. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Input. NaN propagation type for this CTC loss function. For L the sequence length, R the number of repeated letters in the sequence, and T the length of sequential data, the follow…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### 8.2.28. cudnnSetCTCLossDescriptor_v8()

```c
cudnnStatus_t cudnnSetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType,
    cudnnLossNormalizationMode_t    normMode,
    cudnnNanPropagation_t           gradMode,
    int                             maxLabelLength)
```

#### Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
- **`normMode`**：Input. Input normalization type for this CTC loss function. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Input. NaN propagation type for this CTC loss function. For L the sequence length, R the number of repeated letters in the sequence, and T the length of sequential data, the follow…
- **`maxLabelLength`**：Input. The maximum label length from the labels data.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of input parameters passed is invalid.

---
上一章：[[cuDNN897-API-Ch07-AdvInfer]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch09-BackendAPI]]
