---
title: cuDNN 9.4.0 API Reference 04 - cudnn_cnn Library（第 3/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-cnn-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 4 篇：cudnn_cnn Library（第 3/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 4. cudnn_cnn Library（第 3/3 部分）

> 官方頁面：API Reference › cudnn_cnn Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnGetConvolutionBackwardDataAlgorithm_v7()

This function has been deprecated in cuDNN 9.0.

This function serves as a heuristic for obtaining the best suited algorithm for cudnnConvolutionBackwardData() for the given layer specifications. This function will return all algorithms (including CUDNN_TENSOR_OP_MATH and CUDNN_DEFAULT_MATH versions of algorithms where CUDNN_TENSOR_OP_MATH may be available) sorted by expected (based on internal heuristic) relative performance…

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
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, wDesc, dyDesc, convDesc, dxDesc, perfResults, or returnedAlgoCount is NULL. The numbers of feature maps of the input tensor and output tensor differ. The dataTy…
- One of the parameters handle, wDesc, dyDesc, convDesc, dxDesc, perfResults, or returnedAlgoCount is NULL.
- The numbers of feature maps of the input tensor and output tensor differ.
- The dataType of the two tensor descriptors or the filters are different.
- requestedAlgoCount is less than or equal to 0.

### cudnnGetConvolutionBackwardDataAlgorithmMaxCount()

This function has been deprecated in cuDNN 9.0.

This function returns the maximum number of algorithms which can be returned from cudnnFindConvolutionBackwardDataAlgorithm() and cudnnGetConvolutionForwardAlgorithm_v7(). This is the sum of all algorithms plus the sum of all algorithms with Tensor Core operations supported for the current device.

```c
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithmMaxCount(
    cudnnHandle_t       handle,
    int                 *count)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum number of algorithms.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### cudnnGetConvolutionBackwardDataWorkspaceSize()

This function has been deprecated in cuDNN 9.0.

This function returns the amount of GPU memory workspace the user needs to allocate to be able to call cudnnConvolutionBackwardData() with the specified algorithm. The workspace allocated will then be passed to the routine cudnnConvolutionBackwardData(). The specified algorithm can be the result of the call to cudnnGetConvolutionBackwardDataAlgorithm_v7() or can be chosen arbit…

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The numbers of feature maps of the input tensor and output tensor differ. The dataType of the two tensor descriptors or the filter are different.
- The numbers of feature maps of the input tensor and output tensor differ.
- The dataType of the two tensor descriptors or the filter are different.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor, and convolution descriptor is not supported for the specified algorithm.

### cudnnGetConvolutionBackwardFilterAlgorithm_v7()

This function has been deprecated in cuDNN 9.0.

This function serves as a heuristic for obtaining the best suited algorithm for cudnnConvolutionBackwardFilter() for the given layer specifications. This function will return all algorithms (including CUDNN_TENSOR_OP_MATH and CUDNN_DEFAULT_MATH versions of algorithms where CUDNN_TENSOR_OP_MATH may be available) sorted by expected (based on internal heuristic) relative performan…

```c
cudnnStatus_t cudnnGetConvolutionBackwardFilterAlgorithm_v7(
    cudnnHandle_t                          handle,
    const cudnnTensorDescriptor_t          xDesc,
    const cudnnTensorDescriptor_t          dyDesc,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnFilterDescriptor_t          dwDesc,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t   *perfResults)
```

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
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, dyDesc, convDesc, dwDesc, perfResults, or returnedAlgoCount is NULL. The numbers of feature maps of the input tensor and output tensor differ. The dataTy…
- One of the parameters handle, xDesc, dyDesc, convDesc, dwDesc, perfResults, or returnedAlgoCount is NULL.
- The numbers of feature maps of the input tensor and output tensor differ.
- The dataType of the two tensor descriptors or the filter are different.
- requestedAlgoCount is less than or equal to 0.

### cudnnGetConvolutionBackwardFilterAlgorithmMaxCount()

This function has been deprecated in cuDNN 9.0.

This function returns the maximum number of algorithms which can be returned from cudnnFindConvolutionBackwardFilterAlgorithm() and cudnnGetConvolutionForwardAlgorithm_v7(). This is the sum of all algorithms plus the sum of all algorithms with Tensor Core operations supported for the current device.

```c
cudnnStatus_t cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(
    cudnnHandle_t       handle,
    int                 *count)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum count of algorithms.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### cudnnGetConvolutionBackwardFilterWorkspaceSize()

This function has been deprecated in cuDNN 9.0.

This function returns the amount of GPU memory workspace the user needs to allocate to be able to call cudnnConvolutionBackwardFilter() with the specified algorithm. The workspace allocated will then be passed to the routine cudnnConvolutionBackwardFilter(). The specified algorithm can be the result of the call to cudnnGetConvolutionBackwardFilterAlgorithm_v7() or can be chosen…

```c
cudnnStatus_t cudnnGetConvolutionBackwardFilterWorkspaceSize(
    cudnnHandle_t                       handle,
    const cudnnTensorDescriptor_t       xDesc,
    const cudnnTensorDescriptor_t       dyDesc,
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnFilterDescriptor_t       dwDesc,
    cudnnConvolutionBwdFilterAlgo_t     algo,
    size_t                             *sizeInBytes)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The numbers of feature maps of the input tensor and output tensor differ. The dataType of the two tensor descriptors or the filter are different.
- The numbers of feature maps of the input tensor and output tensor differ.
- The dataType of the two tensor descriptors or the filter are different.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor and convolution descriptor is not supported for the specified algorithm.

### cudnnGetConvolutionForwardAlgorithm_v7()

This function has been deprecated in cuDNN 9.0.

This function serves as a heuristic for obtaining the best suited algorithm for cudnnConvolutionForward() for the given layer specifications. This function will return all algorithms (including CUDNN_TENSOR_OP_MATH and CUDNN_DEFAULT_MATH versions of algorithms where CUDNN_TENSOR_OP_MATH may be available) sorted by expected (based on internal heuristic) relative performance with…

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized convolution filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, wDesc, convDesc, yDesc, perfResults, or returnedAlgoCount is NULL. Either yDesc or wDesc have different dimensions from xDesc. The data types of tensors…
- One of the parameters handle, xDesc, wDesc, convDesc, yDesc, perfResults, or returnedAlgoCount is NULL.
- Either yDesc or wDesc have different dimensions from xDesc.
- The data types of tensors xDesc, yDesc, or wDesc are not all the same.
- The number of feature maps in xDesc and wDesc differs.
- The tensor xDesc has a dimension smaller than 3.
- requestedAlgoCount is less than or equal to 0.

### cudnnGetConvolutionForwardAlgorithmMaxCount()

This function has been deprecated in cuDNN 9.0.

This function returns the maximum number of algorithms which can be returned from cudnnFindConvolutionForwardAlgorithm() and cudnnGetConvolutionForwardAlgorithm_v7(). This is the sum of all algorithms plus the sum of all algorithms with Tensor Core operations supported for the current device.

```c
cudnnStatus_t cudnnGetConvolutionForwardAlgorithmMaxCount(
    cudnnHandle_t   handle,
    int             *count)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum number of algorithms.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### cudnnGetConvolutionForwardWorkspaceSize()

This function has been deprecated in cuDNN 9.0.

This function returns the amount of GPU memory workspace the user needs to allocate to be able to call cudnnConvolutionForward() with the specified algorithm. The workspace allocated will then be passed to the routine cudnnConvolutionForward(). The specified algorithm can be the result of the call to cudnnGetConvolutionForwardAlgorithm_v7() or can be chosen arbitrarily by the u…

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized x tensor descriptor.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`yDesc`**：Input. Handle to the previously initialized y tensor descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, wDesc, convDesc, or yDesc is NULL. The tensor yDesc or wDesc are not of the same dimension as xDesc. The tensor xDesc, yDesc, or wDesc are not of the sam…
- One of the parameters handle, xDesc, wDesc, convDesc, or yDesc is NULL.
- The tensor yDesc or wDesc are not of the same dimension as xDesc.
- The tensor xDesc, yDesc, or wDesc are not of the same data type.
- The numbers of feature maps of the tensor xDesc and wDesc differ.
- The tensor xDesc has a dimension smaller than 3.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor, and convolution descriptor is not supported for the specified algorithm.

### cudnnGetConvolutionGroupCount()

This function has been deprecated in cuDNN 9.0.

This function returns the group count specified in the given convolution descriptor.

```c
cudnnStatus_t cudnnGetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t    convDesc,
    int                            *groupCount)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The group count was returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### cudnnGetConvolutionMathType()

This function has been deprecated in cuDNN 9.0.

This function returns the math type specified in a given convolution descriptor.

```c
cudnnStatus_t cudnnGetConvolutionMathType(
    cudnnConvolutionDescriptor_t    convDesc,
    cudnnMathType_t                *mathType)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The math type was returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### cudnnGetConvolutionNdDescriptor()

This function has been deprecated in cuDNN 9.0.

This function queries a previously initialized convolution descriptor object.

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

Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`arrayLengthRequested`**：Input. Dimension of the expected convolution descriptor. It is also the minimum size of the arrays padA, filterStrideA, and dilationA in order to be able to hold the results
- **`arrayLength`**：Output. Actual dimension of the convolution descriptor.
- **`padA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the padding parameters from the provided convolution descriptor.
- **`filterStrideA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the filter stride from the provided convolution descriptor.
- **`dilationA`**：Output. Array of dimension of at least arrayLengthRequested that will be filled with the dilation parameters from the provided convolution descriptor.
- **`mode`**：Output. Convolution mode of the provided descriptor.
- **`datatype`**：Output. Datatype of the provided descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. The arrayLengthRequest is negative.
- The descriptor convDesc is NIL.
- The arrayLengthRequest is negative.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The arrayLengthRequested is greater than CUDNN_DIM_MAX-2.

### cudnnGetConvolutionNdForwardOutputDim()

This function has been deprecated in cuDNN 9.0.

This function returns the dimensions of the resulting Nd tensor of a nbDims-2-D convolution, given the convolution descriptor, the input tensor descriptor and the filter descriptor This function can help to setup the output tensor and allocate the proper amount of memory prior to launch the actual convolution.

```c
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(
    const cudnnConvolutionDescriptor_t  convDesc,
    const cudnnTensorDescriptor_t       inputTensorDesc,
    const cudnnFilterDescriptor_t       filterDesc,
    int                                 nbDims,
    int                                 tensorOuputDimA[])
```

Each dimension of the (nbDims-2)-D images of the output tensor is computed as follows:

```c
outputDim = 1 + ( inputDim + 2*pad - (((filterDim-1)*dilation)+1) )/convolutionStride;
```

The dimensions provided by this routine must be strictly respected when calling cudnnConvolutionForward() or cudnnConvolutionBackwardBias(). Providing a smaller or larger output tensor is not supported by the convolution routines.

Parameters

- **`convDesc`**：Input. Handle to a previously created convolution descriptor.
- **`inputTensorDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`nbDims`**：Input. Dimension of the output tensor
- **`tensorOuputDimA`**：Output. Array of dimensions nbDims that contains on exit of this routine the sizes of the output tensor
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters convDesc, inputTensorDesc, and filterDesc is NIL. The dimension of the filter descriptor filterDesc is different from the dimension of input tensor descriptor inputTens…
- One of the parameters convDesc, inputTensorDesc, and filterDesc is NIL.
- The dimension of the filter descriptor filterDesc is different from the dimension of input tensor descriptor inputTensorDesc.
- The dimension of the convolution descriptor is different from the dimension of input tensor descriptor inputTensorDesc-2.
- The features map of the filter descriptor filterDesc is different from the one of input tensor descriptor inputTensorDesc.
- The size of the dilated filter filterDesc is larger than the padded sizes of the input tensor.
- The dimension nbDims of the output array is negative or greater than the dimension of input tensor descriptor inputTensorDesc.
- **`CUDNN_STATUS_SUCCESS`**：The routine exited successfully.

### cudnnGetConvolutionReorderType()

This function has been deprecated in cuDNN 9.0.

This function retrieves the convolution reorder type from the given convolution descriptor.

```c
cudnnStatus_t cudnnGetConvolutionReorderType(
  cudnnConvolutionDescriptor_t convDesc,
  cudnnReorderType_t *reorderType);
```

Parameters

- **`convDesc`**：Input. The convolution descriptor from which the reorder type should be retrieved.
- **`reorderType`**：Output. The retrieved reorder type. For more information, refer to cudnnReorderType_t.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：One of the inputs to this function is not valid.
- **`CUDNN_STATUS_SUCCESS`**：The reorder type is retrieved successfully.

### cudnnGetFoldedConvBackwardDataDescriptors()

This function calculates folding descriptors for backward data gradients. It takes as input the data descriptors along with the convolution descriptor and computes the folded data descriptors and the folding transform descriptors. These can then be used to do the actual folding transform.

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

Parameters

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
Returns

- **`CUDNN_STATUS_SUCCESS`**：Folded descriptors were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If any of the input parameters is NULL or if the input tensor has more than 4 dimensions.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Computing the folded descriptors failed.

### cudnnGetFusedOpsConstParamPackAttribute()

This function retrieves the values of the descriptor pointed to by the param pointer input. The type of the descriptor is indicated by the enum value of paramLabel input.

```c
cudnnStatus_t cudnnGetFusedOpsConstParamPackAttribute(
  const cudnnFusedOpsConstParamPack_t constPack,
  cudnnFusedOpsConstParamLabel_t paramLabel,
  void *param,
  int *isNULL);
```

Parameters

- **`constPack`**：Input. The opaque cudnnFusedOpsConstParamPack_t structure that contains the various problem size information, such as the shape, layout, and the type of tensors, and the descriptors for convolution and activation, for the selected sequence…
- **`paramLabel`**：Input. Several types of descriptors can be retrieved by this getter function. The param input points to the descriptor itself, and this input indicates the type of the descriptor pointed to by the param input. The cudnnFusedOpsConstParamLab…
- **`param`**：Input. Data pointer to the host memory associated with the descriptor that should be retrieved. The type of this descriptor depends on the value of paramLabel. For the given paramLabel, if the associated value inside the constPack is set to…
- **`isNULL`**：Input/Output. Users must pass a pointer to an integer in the host memory in this field. If the value in the constPack associated with the given paramLabel is by default NULL or previously set by the user to NULL, then cuDNN will write a non…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor values are retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either constPack, param, or isNULL is NULL; or if paramLabel is invalid.

### cudnnGetFusedOpsVariantParamPackAttribute()

This function retrieves the settings of the variable parameter pack descriptor.

```c
cudnnStatus_t cudnnGetFusedOpsVariantParamPackAttribute(
  const cudnnFusedOpsVariantParamPack_t varPack,
  cudnnFusedOpsVariantParamLabel_t paramLabel,
  void *ptr);
```

Parameters

- **`varPack`**：Input. Pointer to the cudnnFusedOps variant parameter pack (varPack) descriptor.
- **`paramLabel`**：Input. Type of the buffer pointer parameter (in the varPack descriptor). For more information, refer to cudnnFusedOpsConstParamLabel_t. The retrieved descriptor values vary according to this type.
- **`ptr`**：Output. Pointer to the host or device memory where the retrieved value is written by this function. The data type of the pointer, and the host/device memory location, depend on the paramLabel input selection. For more information, refer to…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor values are retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either varPack or ptr is NULL, or if paramLabel is set to invalid value.

### cudnnIm2Col()

This function has been deprecated in cuDNN 9.0.

This function constructs the A matrix necessary to perform a forward pass of GEMM convolution.

```c
cudnnStatus_t cudnnIm2Col(
    cudnnHandle_t                   handle,
    cudnnTensorDescriptor_t         srcDesc,
    const void                      *srcData,
    cudnnFilterDescriptor_t         filterDesc,
    cudnnConvolutionDescriptor_t    convDesc,
    void                            *colBuffer)
```

This A matrix has a height of batch_size*y_height*y_width and width of input_channels*filter_height*filter_width, where:

- batch_size is srcDesc first dimension
- y_height/y_width are computed from cudnnGetConvolutionNdForwardOutputDim()
- input_channels is srcDesc second dimension (when in NCHW layout)
- filter_height/filter_width are wDesc third and fourth dimension
The A matrix is stored in format HW fully-packed in GPU memory.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`srcDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`srcData`**：Input. Data pointer to GPU memory associated with the input tensor descriptor.
- **`filterDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`convDesc`**：Input. Handle to a previously initialized convolution descriptor.
- **`colBuffer`**：Output. Data pointer to GPU memory storing the output matrix.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：srcData or colBuffer is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Any of srcDesc, filterDesc, convDesc has dataType of CUDNN_DATA_INT8, CUDNN_DATA_INT8x4, CUDNN_DATA_INT8, or CUDNN_DATA_INT8x4 convDesc has groupCount larger than 1.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The CUDA kernel execution was unsuccessful.
- **`CUDNN_STATUS_SUCCESS`**：The output data array is successfully generated.

### cudnnMakeFusedOpsPlan()

This function has been deprecated in cuDNN 9.0.

This function determines the optimum kernel to execute, and the workspace size the user should allocate, prior to the actual execution of the fused operations by cudnnFusedOpsExecute().

```c
cudnnStatus_t cudnnMakeFusedOpsPlan(
  cudnnHandle_t handle,
  cudnnFusedOpsPlan_t plan,
  const cudnnFusedOpsConstParamPack_t constPack,
  size_t *workspaceSizeInBytes);
```

Parameters

- **`handle`**：Input. Pointer to the cuDNN library context.
- **`plan`**：Input. Pointer to a previously-created and initialized plan descriptor.
- **`constPack`**：Input. Pointer to the descriptor to the const parameters pack.
- **`workspaceSizeInBytes`**：Output. The amount of workspace size the user should allocate for the execution of this plan.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If any of the inputs is NULL, or if the type of cudnnFusedOps_t in the constPack descriptor is unsupported.
- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.

### cudnnReorderFilterAndBias()

This function has been deprecated in cuDNN 9.0.

This function reorders the filter and bias values for tensors with data type CUDNN_DATA_INT8x32 and tensor format CUDNN_TENSOR_NCHW_VECT_C. It can be used to enhance the inference time by separating the reordering operation from convolution.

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

Filter and bias tensors with data type CUDNN_DATA_INT8x32 (also implying tensor format CUDNN_TENSOR_NCHW_VECT_C) requires permutation of output channel axes in order to take advantage of the Tensor Core IMMA instruction. This is done in every cudnnConvolutionForward() and cudnnConvolutionBiasActivationForward() call when the reorder type attribute of the convolution descriptor…

For example, convolutions in a neural network of multiple layers can require reordering of kernels at every layer, which can take up a significant fraction of the total inference time. Using this function, the reordering can be done one time on the filter and bias data. This is followed by the convolution operations at the multiple layers, which enhance the inference time.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`filterDesc`**：Input. Descriptor for the kernel dataset.
- **`reorderType`**：Input. Setting to either perform reordering or not. For more information, refer to cudnnReorderType_t.
- **`filterData`**：Input. Pointer to the filter (kernel) data location in the device memory.
- **`reorderedFilterData`**：Output. Pointer to the location in the device memory where the reordered filter data will be written to, by this function. This tensor has the same dimensions as filterData.
- **`reorderBias`**：Input. If > 0, then reorders the biasData also. If <= 0 then does not perform reordering operations on the biasData.
- **`biasData`**：Input. Pointer to the bias data location in the device memory.
- **`reorderedBiasData`**：Output. Pointer to the location in the device memory where the reordered biasData will be written to, by this function. This tensor has the same dimensions as biasData.
Returns

- **`CUDNN_STATUS_SUCCESS`**：Reordering was successful.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Either the reordering of the filter data or of the biasData failed.
- **`CUDNN_STATUS_BAD_PARAM`**：The handle, filter descriptor, filter data, or reordered data is NULL. Or, if the bias reordering is requested (reorderBias > 0), the biasData or reordered biasData is NULL. This status can also be returned if the filter dimension size is n…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Filter descriptor data type is not CUDNN_DATA_INT8x32; the filter descriptor tensor is not in a vectorized layout (CUDNN_TENSOR_NCHW_VECT_C).

### cudnnSetConvolution2dDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a previously created convolution descriptor object into a 2D correlation. This function assumes that the tensor and filter descriptors correspond to the forward convolution path and checks if their settings are valid. That same convolution descriptor can be reused in the backward path provided it corresponds to the same layer.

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

Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`pad_h`**：Input. Zero-padding height: number of rows of zeros implicitly concatenated onto the top and onto the bottom of input images.
- **`pad_w`**：Input. Zero-padding width: number of columns of zeros implicitly concatenated onto the left and onto the right of input images.
- **`u`**：Input. Vertical filter stride.
- **`v`**：Input. Horizontal filter stride.
- **`dilation_h`**：Input. Filter height dilation.
- **`dilation_w`**：Input. Filter width dilation.
- **`mode`**：Input. Selects between CUDNN_CONVOLUTION and CUDNN_CROSS_CORRELATION.
- **`computeType`**：Input. compute precision.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. One of the parameters pad_h, pad_w is strictly negative. One of the parameters u, v is negative or zero. One of the parameters dilation_h, dilation_w is negat…
- The descriptor convDesc is NIL.
- One of the parameters pad_h, pad_w is strictly negative.
- One of the parameters u, v is negative or zero.
- One of the parameters dilation_h, dilation_w is negative or zero.
- The parameter mode has an invalid enumerant value.

### cudnnSetConvolutionGroupCount()

This function has been deprecated in cuDNN 9.0.

This function allows the user to specify the number of groups to be used in the associated convolution.

```c
cudnnStatus_t cudnnSetConvolutionGroupCount(
    cudnnConvolutionDescriptor_t    convDesc,
    int                             groupCount)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The group count was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid convolution descriptor was provided.

### cudnnSetConvolutionMathType()

This function has been deprecated in cuDNN 9.0.

This function allows the user to specify whether or not the use of tensor op is permitted in the library routines associated with a given convolution descriptor.

```c
cudnnStatus_t cudnnSetConvolutionMathType(
    cudnnConvolutionDescriptor_t    convDesc,
    cudnnMathType_t                 mathType)
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The math type was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either an invalid convolution descriptor was provided or an invalid math type was specified.

### cudnnSetConvolutionNdDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a previously created generic convolution descriptor object into a Nd correlation. That same convolution descriptor can be reused in the backward path provided it corresponds to the same layer. The convolution computation will be done in the specified dataType, which can be potentially different from the input/output tensors.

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

Parameters

- **`convDesc`**：Input/Output. Handle to a previously created convolution descriptor.
- **`arrayLength`**：Input. Dimension of the convolution.
- **`padA`**：Input. Array of dimension arrayLength containing the zero-padding size for each dimension. For every dimension, the padding represents the number of extra zeros implicitly concatenated at the start and at the end of every element of that di…
- **`filterStrideA`**：Input. Array of dimension arrayLength containing the filter stride for each dimension. For every dimension, the filter stride represents the number of elements to slide to reach the next start of the filtering window of the next point.
- **`dilationA`**：Input. Array of dimension arrayLength containing the dilation factor for each dimension.
- **`mode`**：Input. Selects between CUDNN_CONVOLUTION and CUDNN_CROSS_CORRELATION.
- **`datatype`**：Input. Selects the data type in which the computation will be done. Note CUDNN_DATA_HALF in cudnnSetConvolutionNdDescriptor() with HALF_CONVOLUTION_BWD_FILTER is not recommended as it is known to not be useful for any practical use case for…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor convDesc is NIL. The arrayLengthRequest is negative. The enumerant mode has an invalid value. The enumerant datatype has an invalid value. One of the elements of padA is stric…
- The descriptor convDesc is NIL.
- The arrayLengthRequest is negative.
- The enumerant mode has an invalid value.
- The enumerant datatype has an invalid value.
- One of the elements of padA is strictly negative.
- One of the elements of strideA is negative or zero.
- One of the elements of dilationA is negative or zero.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: The arrayLengthRequest is greater than CUDNN_DIM_MAX.
- The arrayLengthRequest is greater than CUDNN_DIM_MAX.

### cudnnSetConvolutionReorderType()

This function has been deprecated in cuDNN 9.0.

This function sets the convolution reorder type for the given convolution descriptor.

```c
cudnnStatus_t cudnnSetConvolutionReorderType(
  cudnnConvolutionDescriptor_t convDesc,
  cudnnReorderType_t reorderType);
```

Parameters

- **`convDesc`**：Input. The convolution descriptor for which the reorder type should be set.
- **`reorderType`**：Input. Set the reorder type to this value. For more information, refer to cudnnReorderType_t.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：The reorder type supplied is not supported.
- **`CUDNN_STATUS_SUCCESS`**：Reorder type is set successfully.

### cudnnSetFusedOpsConstParamPackAttribute()

This function has been deprecated in cuDNN 9.0.

This function sets the descriptor pointed to by the param pointer input. The type of the descriptor to be set is indicated by the enum value of the paramLabel input.

```c
cudnnStatus_t cudnnSetFusedOpsConstParamPackAttribute(
  cudnnFusedOpsConstParamPack_t constPack,
  cudnnFusedOpsConstParamLabel_t paramLabel,
  const void *param);
```

Parameters

- **`constPack`**：Input. The opaque cudnnFusedOpsConstParamPack_t structure that contains the various problem size information, such as the shape, layout and the type of tensors, the descriptors for convolution and activation, and settings for operations suc…
- **`paramLabel`**：Input. Several types of descriptors can be set by this setter function. The param input points to the descriptor itself, and this input indicates the type of the descriptor pointed to by the param input. The cudnnFusedOpsConstParamPack_t en…
- **`param`**：Input. Data pointer to the host memory, associated with the specific descriptor. The type of the descriptor depends on the value of paramLabel. For more information, refer to the table in cudnnFusedOpsConstParamPack_t. If this pointer is se…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor is set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If constPack is NULL, or if paramLabel or the ops setting for constPack is invalid.

### cudnnSetFusedOpsVariantParamPackAttribute()

This function has been deprecated in cuDNN 9.0.

This function sets the variable parameter pack descriptor.

```c
cudnnStatus_t cudnnSetFusedOpsVariantParamPackAttribute(
  cudnnFusedOpsVariantParamPack_t varPack,
  cudnnFusedOpsVariantParamLabel_t paramLabel,
  void *ptr);
```

Parameters

- **`varPack`**：Input. Pointer to the cudnnFusedOps variant parameter pack (varPack) descriptor.
- **`paramLabel`**：Input. Type to which the buffer pointer parameter (in the varPack descriptor) is set by this function. For more information, refer to cudnnFusedOpsConstParamLabel_t.
- **`ptr`**：Input. Pointer to the host or device memory, to the value to which the descriptor parameter is set. The data type of the pointer, and the host/device memory location, depend on the paramLabel input selection. For more information, refer to…
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If varPack is NULL or if paramLabel is set to an unsupported value. CUDNN_STATUS_SUCCESS The descriptor is set successfully.
---
上一篇：[[cuDNN940-API-Ch04-CnnLibrary-P2]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch05-AdvLibrary]]
