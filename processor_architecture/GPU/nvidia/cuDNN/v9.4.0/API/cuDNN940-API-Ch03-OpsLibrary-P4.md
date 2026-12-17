---
title: cuDNN 9.4.0 API Reference 03 - cudnn_ops Library（第 4/4 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-ops-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 3 篇：cudnn_ops Library（第 4/4 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 3. cudnn_ops Library（第 4/4 部分）

> 官方頁面：API Reference › cudnn_ops Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnReduceTensor()

This function has been deprecated in cuDNN 9.0.

This function reduces tensor A by implementing the equation C = alpha * reduce op ( A ) + beta * C, given tensors A and C and scaling factors alpha and beta. The reduction op to use is indicated by the descriptor reduceTensorDesc. Currently-supported ops are listed by the cudnnReduceTensorOp_t enum.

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

The implementation will generate indices for the min and max ops only, as indicated by the cudnnReduceTensorIndices_t enum of the reduceTensorDesc. Requesting indices for the other reduction ops results in an error. The data type of the indices is indicated by the cudnnIndicesType_t enum; currently only the 32-bit (unsigned int) type is supported.

The indices returned by the implementation are not absolute indices but relative to the dimensions being reduced. The indices are also flattened, meaning, not coordinate tuples.

The data types of the tensors A and C must match if of type double. In this case, alpha and beta and the computation enum of reduceTensorDesc are all assumed to be of type double.

The HALF and INT8 data types may be mixed with the FLOAT data types. In these cases, the computation enum of reduceTensorDesc is required to be of type FLOAT.

Up to dimension 8, all tensor formats are supported. Beyond those dimensions, this routine is not supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`reduceTensorDesc`**：Input. Handle to a previously initialized reduce tensor descriptor.
- **`indices`**：Output. Handle to a previously allocated space for writing indices.
- **`indicesSizeInBytes`**：Input. Size of the above previously allocated space.
- **`workspace`**：Input. Handle to a previously allocated space for the reduction implementation.
- **`workspaceSizeInBytes`**：Input. Size of the above previously allocated space.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*resultValue + beta[0]*priorDstValue For more information, refer to Scaling Parame…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`aDesc, cDesc`**：Inputs. Handle to a previously initialized tensor descriptor.
- **`A`**：Input. Pointer to data of the tensor described by the aDesc descriptor.
- **`C`**：Input/Output. Pointer to data of the tensor described by the cDesc descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: The dimensions of the input tensor and the output tensor are above 8. reduceTensorCompType is not set as stated above.
- The dimensions of the input tensor and the output tensor are above 8.
- reduceTensorCompType is not set as stated above.
- **`CUDNN_STATUS_BAD_PARAM`**：The corresponding dimensions of the input and output tensors all match, or the conditions in the above paragraphs are unmet.
- **`CUDNN_INVALID_VALUE`**：The allocations for the indices or workspace are insufficient.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnRestoreDropoutDescriptor()

This function restores a dropout descriptor to a previously saved-off state.

```c
cudnnStatus_t cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t dropoutDesc,
    cudnnHandle_t            handle,
    float                    dropout,
    void                    *states,
    size_t                   stateSizeInBytes,
    unsigned long long       seed)
```

Parameters

- **`dropoutDesc`**：Input/Output. Previously created dropout descriptor.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Input. Probability with which the value from an input tensor is set to 0 when performing dropout.
- **`states`**：Input. Pointer to GPU memory that holds random number generator states initialized by a prior call to cudnnSetDropoutDescriptor().
- **`stateSizeInBytes`**：Input. Size in bytes of buffer holding random number generator states.
- **`seed`**：Input. Seed used in prior calls to cudnnSetDropoutDescriptor() that initialized states buffer. Using a different seed from this has no effect. A change of seed, and subsequent update to random number generator states can be achieved by call…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_INVALID_VALUE`**：The states buffer size (as indicated in stateSizeInBytes) is too small.

### cudnnScaleTensor()

This function has been deprecated in cuDNN 9.0.

This function scales all the elements of a tensor by a given factor.

```c
cudnnStatus_t cudnnScaleTensor(
    cudnnHandle_t                   handle,
    const cudnnTensorDescriptor_t   yDesc,
    void                           *y,
    const void                     *alpha)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`alpha`**：Input. Pointer in Host memory to a single value that all elements of the tensor will be scaled with. For more information, refer to Scaling Parameters.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the provided pointers is NIL.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSetActivationDescriptor()

This function initializes a previously created generic activation descriptor object.

```c
cudnnStatus_t cudnnSetActivationDescriptor(
    cudnnActivationDescriptor_t         activationDesc,
    cudnnActivationMode_t               mode,
    cudnnNanPropagation_t               reluNanOpt,
    double                              coef)
```

Parameters

- **`activationDesc`**：Input/Output. Handle to a previously created activation descriptor.
- **`mode`**：Input. Enumerant to specify the activation mode.
- **`reluNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`coef`**：Input. Floating point number. When the activation mode (refer to cudnnActivationMode_t) is set to CUDNN_ACTIVATION_CLIPPED_RELU, this input specifies the clipping threshold; and when the activation mode is set to CUDNN_ACTIVATION_RELU, this…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：mode or reluNanOpt has an invalid enumerant value.

### cudnnSetActivationDescriptorSwishBeta()

This function sets the beta parameter of the SWISH activation function to swish_beta.

```c
cudnnStatus_t cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t activationDesc, double swish_beta)
```

Parameters

- **`activationDesc`**：Input/Output. Handle to a previously created activation descriptor.
- **`swish_beta`**：Input. The value to set the SWISH activations’ beta parameter to.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The value was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The activation descriptor is a NULL pointer.

### cudnnSetDropoutDescriptor()

This function initializes a previously created dropout descriptor object. If the states argument is equal to NULL, then the random number generator states won’t be initialized, and only the dropout value will be set. The user is expected not to change the memory pointed at by states for the duration of the computation.

```c
cudnnStatus_t cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t    dropoutDesc,
    cudnnHandle_t               handle,
    float                       dropout,
    void                       *states,
    size_t                      stateSizeInBytes,
    unsigned long long          seed)
```

When the states argument is not NULL, a cuRAND initialization kernel is invoked by cudnnSetDropoutDescriptor(). This kernel requires a substantial amount of GPU memory for the stack. Memory is released when the kernel finishes. The CUDNN_STATUS_ALLOC_FAILED status is returned when no sufficient free memory is available for the GPU stack.

Parameters

- **`dropoutDesc`**：Input/Output. Previously created dropout descriptor object.
- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`dropout`**：Input. The probability with which the value from input is set to zero during the dropout layer.
- **`states`**：Output. Pointer to user-allocated GPU memory that will hold random number generator states.
- **`stateSizeInBytes`**：Input. Specifies the size in bytes of the provided memory for the states.
- **`seed`**：Input. Seed used to initialize random number generator states.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_INVALID_VALUE`**：The sizeInBytes argument is less than the value returned by cudnnDropoutGetStatesSize().
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function failed to temporarily extend the GPU stack.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Internally used CUDA functions returned an error status.

### cudnnSetFilter4dDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a previously created filter descriptor object into a 4D filter. The layout of the filters must be contiguous in memory.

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

Parameters

- **`filterDesc`**：Input/Output. Handle to a previously created filter descriptor.
- **`datatype`**：Input. Data type.
- **`format`**：Input. Type of the filter layout format. If this input is set to CUDNN_TENSOR_NCHW, which is one of the enumerant values allowed by cudnnTensorFormat_t descriptor, then the layout of the filter is in the form of KCRS, where: K represents th…
- K represents the number of output feature maps
- C is the number of input feature maps
- R is the number of rows per filter
- S is the number of columns per filter
- **`k`**：Input. Number of output feature maps.
- **`c`**：Input. Number of input feature maps.
- **`h`**：Input. Height of each filter.
- **`w`**：Input. Width of each filter.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters k, c, h, w is negative or dataType or format has an invalid enumerant value.

### cudnnSetFilterNdDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a previously created filter descriptor object. The layout of the filters must be contiguous in memory.

```c
cudnnStatus_t cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t filterDesc,
    cudnnDataType_t         dataType,
    cudnnTensorFormat_t     format,
    int                     nbDims,
    const int               filterDimA[])
```

The tensor format CUDNN_TENSOR_NHWC has limited support in cudnnConvolutionForward(), cudnnConvolutionBackwardData(), and cudnnConvolutionBackwardFilter().

Parameters

- **`filterDesc`**：Input/Output. Handle to a previously created filter descriptor.
- **`datatype`**：Input. Data type.
- **`format`**：Input.Type of the filter layout format. If this input is set to CUDNN_TENSOR_NCHW, which is one of the enumerant values allowed by cudnnTensorFormat_t descriptor, then the layout of the filter is as follows: For N=4, a 4D filter descriptor,…
- For N=4, a 4D filter descriptor, the filter layout is in the form of KCRS: K represents the number of output feature maps C is the number of input feature maps R is the number of rows per filter S is the number of columns per filter
- **`For N=4, a 4D filter descriptor, the filter layout is in the form of KCRS:`**：K represents the number of output feature maps C is the number of input feature maps R is the number of rows per filter S is the number of columns per filter
- K represents the number of output feature maps
- C is the number of input feature maps
- R is the number of rows per filter
- S is the number of columns per filter
- For N=3, a 3D filter descriptor, the number S (number of columns per filter) is omitted.
- For N=5 and greater, the layout of the higher dimensions immediately follows RS.
- For N=4, a 4D filter descriptor, the filter layout is in the form of KRSC.
- For N=3, a 3D filter descriptor, the number S (number of columns per filter) is omitted, and the layout of C immediately follows R.
- For N=5 and greater, the layout of the higher dimensions are inserted between S and C.
- **`nbDims`**：Input. Dimension of the filter.
- **`filterDimA`**：Input. Array of dimension nbDims containing the size of the filter for each dimension.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the elements of the array filterDimA is negative or dataType or format has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDims exceeds CUDNN_DIM_MAX.

### cudnnSetLRNDescriptor()

This function initializes a previously created LRN descriptor object.

```c
cudnnStatus_t cudnnSetLRNDescriptor(
    cudnnLRNDescriptor_t   normDesc,
    unsigned               lrnN,
    double                 lrnAlpha,
    double                 lrnBeta,
    double                 lrnK)
```

Note

- Macros CUDNN_LRN_MIN_N, CUDNN_LRN_MAX_N, CUDNN_LRN_MIN_K, CUDNN_LRN_MIN_BETA defined in cudnn.h specify valid ranges for parameters.
- Values of double parameters will be cast down to the tensor datatype during computation.
Parameters

- **`normDesc`**：Output. Handle to a previously created LRN descriptor.
- **`lrnN`**：Input. Normalization window width in elements. The LRN layer uses a window [center-lookBehind, center+lookAhead], where lookBehind = floor( (lrnN-1)/2 ), lookAhead = lrnN-lookBehind-1. So for n=10, the window is [k-4...k...k+5] with a total…
- **`lrnAlpha`**：Input. Value of the alpha variance scaling parameter in the normalization formula. Inside the library code, this value is divided by the window width for LRN and by (window width)^#spatialDimensions for DivisiveNormalization. By default, th…
- **`lrnBeta`**：Input. Value of the beta power parameter in the normalization formula. By default, this value is set to 0.75 in cudnnCreateLRNDescriptor().
- **`lrnK`**：Input. Value of the k parameter in the normalization formula. By default, this value is set to 2.0.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the input parameters was out of valid range as described above.

### cudnnSetOpTensorDescriptor()

This function initializes a tensor pointwise math descriptor.

```c
cudnnStatus_t cudnnSetOpTensorDescriptor(
    cudnnOpTensorDescriptor_t   opTensorDesc,
    cudnnOpTensorOp_t           opTensorOp,
    cudnnDataType_t             opTensorCompType,
    cudnnNanPropagation_t       opTensorNanOpt)
```

Parameters

- **`opTensorDesc`**：Output. Pointer to the structure holding the description of the tensor pointwise math descriptor.
- **`opTensorOp`**：Input. Tensor pointwise math operation for this tensor pointwise math descriptor.
- **`opTensorCompType`**：Input. Computation datatype for this tensor pointwise math descriptor.
- **`opTensorNanOpt`**：Input. NAN propagation policy.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### cudnnSetPooling2dDescriptor()

This function initializes a previously created generic pooling descriptor object into a 2D description.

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

Parameters

- **`poolingDesc`**：Input/Output. Handle to a previously created pooling descriptor.
- **`mode`**：Input. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`windowHeight`**：Input. Height of the pooling window.
- **`windowWidth`**：Input. Width of the pooling window.
- **`verticalPadding`**：Input. Size of vertical padding.
- **`horizontalPadding`**：Input. Size of horizontal padding
- **`verticalStride`**：Input. Pooling vertical stride.
- **`horizontalStride`**：Input. Pooling horizontal stride.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters windowHeight, windowWidth, verticalStride, horizontalStride is negative or mode or maxpoolingNanOpt has an invalid enumerate value.

### cudnnSetPoolingNdDescriptor()

This function initializes a previously created generic pooling descriptor object.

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

Parameters

- **`poolingDesc`**：Input/Output. Handle to a previously created pooling descriptor.
- **`mode`**：Input. Enumerant to specify the pooling mode.
- **`maxpoolingNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`nbDims`**：Input. Dimension of the pooling operation. Must be greater than zero.
- **`windowDimA`**：Input. Array of dimension nbDims containing the window size for each dimension. The value of array elements must be greater than zero.
- **`paddingA`**：Input. Array of dimension nbDims containing the padding size for each dimension. Negative padding is allowed.
- **`strideA`**：Input. Array of dimension nbDims containing the striding size for each dimension. The value of array elements must be greater than zero (meaning, negative striding size is not allowed).
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was initialized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If (nbDims > CUDNN_DIM_MAX-2).
- **`CUDNN_STATUS_BAD_PARAM`**：Either nbDims, or at least one of the elements of the arrays windowDimA or strideA is negative, or mode or maxpoolingNanOpt has an invalid enumerate value.

### cudnnSetReduceTensorDescriptor()

This function initializes a previously created reduce tensor descriptor object.

```c
cudnnStatus_t cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t   reduceTensorDesc,
    cudnnReduceTensorOp_t           reduceTensorOp,
    cudnnDataType_t                 reduceTensorCompType,
    cudnnNanPropagation_t           reduceTensorNanOpt,
    cudnnReduceTensorIndices_t      reduceTensorIndices,
    cudnnIndicesType_t              reduceTensorIndicesType)
```

Parameters

- **`reduceTensorDesc`**：Input/Output. Handle to a previously created reduce tensor descriptor.
- **`reduceTensorOp`**：Input. Enumerant to specify the reduced tensor operation.
- **`reduceTensorCompType`**：Input. Enumerant to specify the computation datatype of the reduction.
- **`reduceTensorNanOpt`**：Input. Enumerant to specify the Nan propagation mode.
- **`reduceTensorIndices`**：Input. Enumerant to specify the reduced tensor indices.
- **`reduceTensorIndicesType`**：Input. Enumerant to specify the reduced tensor indices type.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：reduceTensorDesc is NULL (reduceTensorOp, reduceTensorCompType, reduceTensorNanOpt, reduceTensorIndices or reduceTensorIndicesType has an invalid enumerant value).

### cudnnSetSpatialTransformerNdDescriptor()

This function initializes a previously created generic spatial transformer descriptor object.

```c
cudnnStatus_t cudnnSetSpatialTransformerNdDescriptor(
    cudnnSpatialTransformerDescriptor_t     stDesc,
    cudnnSamplerType_t                      samplerType,
    cudnnDataType_t                         dataType,
    const int                               nbDims,
    const int                               dimA[])
```

Parameters

- **`stDesc`**：Input/Output. Previously created spatial transformer descriptor object.
- **`samplerType`**：Input. Enumerant to specify the sampler type.
- **`dataType`**：Input. Data type.
- **`nbDims`**：Input. Dimension of the transformed tensor.
- **`dimA`**：Input. Array of dimension nbDims containing the size of the transformed tensor for every dimension.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: Either stDesc or dimA is NULL. Either dataType or samplerType has an invalid enumerant value.
- Either stDesc or dimA is NULL.
- Either dataType or samplerType has an invalid enumerant value.

### cudnnSetTensor()

This function sets all the elements of a tensor to a given value.

```c
cudnnStatus_t cudnnSetTensor(
    cudnnHandle_t                   handle,
    const cudnnTensorDescriptor_t   yDesc,
    void                           *y,
    const void                     *valuePtr)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor.
- **`y`**：Input/Output. Pointer to data of the tensor described by the yDesc descriptor.
- **`valuePtr`**：Input. Pointer in host memory to a single value. All elements of the y tensor will be set to value[0]. The data type of the element in value[0] has to match the data type of tensor y.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：One of the provided pointers is NIL.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSetTensor4dDescriptor()

This function initializes a previously created generic tensor descriptor object into a 4D tensor. The strides of the four dimensions are inferred from the format parameter and set in such a way that the data is contiguous in memory with no padding between dimensions.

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

Parameters

- **`tensorDesc`**：Input/Output. Handle to a previously created tensor descriptor.
- **`format`**：Input. Type of format.
- **`datatype`**：Input. Data type.
- **`n`**：Input. Number of images.
- **`c`**：Input. Number of feature maps per image.
- **`h`**：Input. Height of each feature map.
- **`w`**：Input. Width of each feature map.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters n, c, h, w was negative or format has an invalid enumerant value or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### cudnnSetTensor4dDescriptorEx()

This function initializes a previously created generic tensor descriptor object into a 4D tensor, similarly to cudnnSetTensor4dDescriptor() but with the strides explicitly passed as parameters. This can be used to lay out the 4D tensor in any order or simply to define gaps between dimensions.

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

Parameters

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
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the parameters n, c, h, w or nStride, cStride, hStride, wStride is negative or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### cudnnSetTensorNdDescriptor()

This function initializes a previously created generic tensor descriptor object.

```c
cudnnStatus_t cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnDataType_t         dataType,
    int                     nbDims,
    const int               dimA[],
    const int               strideA[])
```

The total size of a tensor including the potential padding between dimensions is limited to 2 Giga-elements of type datatype. Tensors are restricted to having at least 4 dimensions, and at most CUDNN_DIM_MAX dimensions (defined in cudnn.h). When working with lower dimensional data, it is recommended that the user create a 4D tensor, and set the size along unused dimensions to 1…

Parameters

- **`tensorDesc`**：Input/Output. Handle to a previously created tensor descriptor.
- **`datatype`**：Input. Data type.
- **`nbDims`**：Input. Dimension of the tensor. Do not use 2 dimensions. Due to historical reasons, the minimum number of dimensions in the filter descriptor is three.
- **`dimA`**：Input. Array of dimension nbDims that contain the size of the tensor for every dimension. The size along unused dimensions should be set to 1. By convention, the ordering of dimensions in the array follows the format - [N, C, D, H, W], with…
- **`strideA`**：Input. Array of dimension nbDims that contain the stride of the tensor for every dimension. By convention, the ordering of the strides in the array follows the format - [Nstride, Cstride, Dstride, Hstride, Wstride], with Wstride occupying t…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the elements of the array dimA was negative or zero, or dataType has an invalid enumerant value.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The parameter nbDims is outside the range [4, CUDNN_DIM_MAX], or the total size of the tensor descriptor exceeds the maximum limit of 2 Giga-elements.

### cudnnSetTensorNdDescriptorEx()

This function initializes an Nd tensor descriptor.

```c
cudnnStatus_t cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t tensorDesc,
    cudnnTensorFormat_t     format,
    cudnnDataType_t         dataType,
    int                     nbDims,
    const int               dimA[])
```

Parameters

- **`tensorDesc`**：Output. Pointer to the tensor descriptor struct to be initialized.
- **`format`**：Input. Tensor format.
- **`dataType`**：Input. Tensor data type.
- **`nbDims`**：Input. Dimension of the tensor. Do not use 2 dimensions. Due to historical reasons, the minimum number of dimensions in the filter descriptor is three.
- **`dimA`**：Input. Array containing the size of each dimension.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：Tensor descriptor was not allocated properly; or input parameters are not set correctly.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Dimension size requested is larger than maximum dimension size supported.

### cudnnSetTensorTransformDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a tensor transform descriptor that was previously created using the cudnnCreateTensorTransformDescriptor() function.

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

Parameters

- **`transformDesc`**：Output. The tensor transform descriptor to be initialized.
- **`nbDims`**：Input. The dimensionality of the transform operands. Must be greater than 2. For more information, refer to Tensor Descriptor.
- **`destFormat`**：Input. The desired destination format.
- **`padBeforeA[]`**：Input. An array that contains the amount of padding that should be added before each dimension. Set to NULL for no padding.
- **`padAfterA[]`**：Input. An array that contains the amount of padding that should be added after each dimension. Set to NULL for no padding.
- **`foldA[]`**：Input. An array that contains the folding parameters for each spatial dimension (dimensions 2 and up). Set to NULL for no folding.
- **`direction`**：Input. Selects folding or unfolding. This input has no effect when folding parameters are all <= 1. For more information, refer to cudnnFoldingDirection_t.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The parameter transformDesc is NULL, or if direction is invalid, or nbDims is <= 2.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：If the dimension size requested is larger than maximum dimension size supported (meaning, one of the nbDims is larger than CUDNN_DIM_MAX), or if destFromat is something other than NCHW or NHWC.

### cudnnSoftmaxBackward()

This routine computes the gradient of the softmax function.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algorithm`**：Input. Enumerant to specify the softmax algorithm.
- **`mode`**：Input. Enumerant to specify the softmax mode.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`yDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`y`**：Input. Data pointer to GPU memory associated with the tensor descriptor yDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyData.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the yDesc, dyDesc and dxDesc tensors differ. The strides nStride, cStride, hStride, wStride of the yDesc and dyDesc tensors differ. The datatype of the three ten…
- The dimensions n, c, h, w of the yDesc, dyDesc and dxDesc tensors differ.
- The strides nStride, cStride, hStride, wStride of the yDesc and dyDesc tensors differ.
- The datatype of the three tensors differs.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSoftmaxForward()

This routine computes the softmax function.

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

In-place operation is allowed for this routine; meaning, x and y pointers may be equal. However, this requires xDesc and yDesc descriptors to be identical (particularly, the strides of the input and output must match for in-place operation to be allowed).

All tensor formats are supported for all modes and algorithms with 4 and 5D tensors. Performance is expected to be highest with NCHW fully-packed tensors. For more than 5 dimensions tensors must be packed in their spatial dimensions.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algorithm`**：Input. Enumerant to specify the softmax algorithm.
- **`mode`**：Input. Enumerant to specify the softmax mode.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions n, c, h, w of the input tensor and output tensors differ. The datatype of the input tensor and output tensors differ. The parameters algorithm or mode have an invalid enumeran…
- The dimensions n, c, h, w of the input tensor and output tensors differ.
- The datatype of the input tensor and output tensors differ.
- The parameters algorithm or mode have an invalid enumerant value.
CUDNN_STATUS_EXECUTION_FAILED The function failed to launch on the GPU.

### cudnnSpatialTfGridGeneratorBackward()

This function computes the gradient of a grid generation operation.

```c
cudnnStatus_t cudnnSpatialTfGridGeneratorBackward(
    cudnnHandle_t                               handle,
    const cudnnSpatialTransformerDescriptor_t   stDesc,
    const void                                 *dgrid,
    void                                       *dtheta)
```

Only 2D transformation is supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`dgrid`**：Input. Data pointer to GPU memory contains the input differential data.
- **`dtheta`**：Output. Data pointer to GPU memory contains the output differential data.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters dgrid or dtheta is NULL.
- handle is NULL.
- One of the parameters dgrid or dtheta is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples incldue: The dimension of the transformed tensor specified in stDesc > 4.
- The dimension of the transformed tensor specified in stDesc > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSpatialTfGridGeneratorForward()

This function generates a grid of coordinates in the input tensor corresponding to each pixel from the output tensor.

```c
cudnnStatus_t cudnnSpatialTfGridGeneratorForward(
    cudnnHandle_t                               handle,
    const cudnnSpatialTransformerDescriptor_t   stDesc,
    const void                                 *theta,
    void                                       *grid)
```

Only 2D transformation is supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`theta`**：Input. Affine transformation matrix. It should be of size n*2*3 for a 2D transformation, where n is the number of images specified in stDesc.
- **`grid`**：Output. A grid of coordinates. It is of size n*h*w*2 for a 2D transformation, where n, h, w is specified in stDesc. In the 4th dimension, the first coordinate is x, and the second coordinate is y.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters grid or theta is NULL.
- handle is NULL.
- One of the parameters grid or theta is NULL.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: The dimension of the transformed tensor specified in stDesc > 4.
- The dimension of the transformed tensor specified in stDesc > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSpatialTfSamplerBackward()

This function computes the gradient of a sampling operation.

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

Only 2D transformation is supported.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*priorDstValue For more information, refer to Scaling Parameter…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`dxDesc`**：Input. Handle to the previously initialized output differential tensor descriptor.
- **`dx`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc.
- **`alphaDgrid, betaDgrid`**：Inputs. Pointers to scaling factors (in host memory) used to blend the gradient outputs dgrid with prior value in the destination pointer as follows: dstValue = alpha[0]*srcValue + beta[0]*priorDstValue For more information, refer to Scalin…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`grid`**：Input. A grid of coordinates generated by cudnnSpatialTfGridGeneratorForward().
- **`dgrid`**：Output. Data pointer to GPU memory contains the output differential data.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters x, dx, y, dy, grid, and dgrid is NULL. The dimension of dy differs from those specified in stDesc.
- handle is NULL.
- One of the parameters x, dx, y, dy, grid, and dgrid is NULL.
- The dimension of dy differs from those specified in stDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: The dimension of transformed tensor > 4.
- The dimension of transformed tensor > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnSpatialTfSamplerForward()

This function performs a sampler operation and generates the output tensor using the grid given by the grid generator.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`stDesc`**：Input. Previously created spatial transformer descriptor object.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*priorDstValue For more information, refer to Scaling Parameter…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`grid`**：Input. A grid of coordinates generated by cudnnSpatialTfGridGeneratorForward().
- **`yDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The call was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is NULL. One of the parameters x, y, or grid is NULL. The dimension of dy differs from those specified in stDesc.
- handle is NULL.
- One of the parameters x, y, or grid is NULL.
- The dimension of dy differs from those specified in stDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Some examples include: The dimension of transformed tensor > 4.
- The dimension of transformed tensor > 4.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnTransformFilter()

This function has been deprecated in cuDNN 9.0.

This function converts the filter between different formats, data types, or dimensions based on the described transformation. It can be used to convert a filter with an unsupported layout format to a filter with a supported layout format.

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

The srcDesc and destDesc tensors must not overlap in any way (meaning, tensors cannot be transformed in place).

When performing a folding transform or a zero-padding transform, the scaling factors (alpha, beta) should be set to (1, 0). However, unfolding transforms support any (alpha, beta) values. This function is thread safe.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`transDesc`**：Input. A descriptor containing the details of the requested filter transformation. For more information, refer to cudnnTensorTransformDescriptor_t.
- **`alpha, beta`**：Inputs. Pointers, in the host memory, to the scaling factors used to scale the data in the input tensor srcDesc. beta is used to scale the destination tensor, while alpha is used to scale the source tensor. For more information, refer to Sc…
- **`srcDesc, destDesc`**：Inputs. Handles to the previously initiated filter descriptors. srcDesc and destDesc must not overlap. For more information, refer to cudnnTensorDescriptor_t.
- **`srcData, destData`**：Inputs. Pointers, in the host memory, to the data of the tensor described by srcDesc and destDesc respectively.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：A parameter is uninitialized or initialized incorrectly, or the number of dimensions is different between srcDesc and destDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration. Also, in the folding and padding paths, any value other than A=1 and B=0 will result in a CUDNN_STATUS_NOT_SUPPORTED.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnTransformTensor()

This function has been deprecated in cuDNN 9.0.

This function copies the scaled data from one tensor to another tensor with a different layout. Those descriptors need to have the same dimensions but not necessarily the same strides. The input and output tensors must not overlap in any way (meaning, tensors cannot be transformed in place). This function can be used to convert a tensor with an unsupported format to a supported…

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`alpha, beta`**：Inputs. Pointers to scaling factors (in host memory) used to blend the source value with prior value in the destination tensor as follows: dstValue = alpha[0]*srcValue + beta[0]*priorDstValue For more information, refer to Scaling Parameter…
```c
dstValue = alpha[0]*srcValue + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Pointer to data of the tensor described by the xDesc descriptor.
- **`yDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`y`**：Output. Pointer to data of the tensor described by the yDesc descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：The dimensions n, c, h, w or the dataType of the two tensor descriptors are different.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnTransformTensorEx()

This function has been deprecated in cuDNN 9.0.

This function converts the tensor layouts between different formats. It can be used to convert a tensor with an unsupported layout format to a tensor with a supported layout format.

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

The srcDesc and destDesc tensors must not overlap in any way (meaning, tensors cannot be transformed in place).

When performing a folding transform or a zero-padding transform, the scaling factors (alpha, beta) should be set to (1, 0). However, unfolding transforms support any (alpha, beta) values. This function is thread safe.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`transDesc`**：Input. A descriptor containing the details of the requested tensor transformation. For more information, refer to cudnnTensorTransformDescriptor_t.
- **`alpha, beta`**：Inputs. Pointers, in the host memory, to the scaling factors used to scale the data in the input tensor srcDesc. beta is used to scale the destination tensor, while alpha is used to scale the source tensor. For more information, refer to Sc…
- **`srcDesc, destDesc`**：Inputs. Handles to the previously initiated tensor descriptors. srcDesc and destDesc must not overlap. For more information, refer to cudnnTensorDescriptor_t.
- **`srcData, destData`**：Input. Pointers, in the host memory, to the data of the tensor described by srcDesc and destDesc respectively.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：A parameter is uninitialized or initialized incorrectly, or the number of dimensions is different between srcDesc and destDesc.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Function does not support the provided configuration. Also, in the folding and padding paths, any value other than A=1 and B=0 will result in a CUDNN_STATUS_NOT_SUPPORTED.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：Function failed to launch on the GPU.
---
上一篇：[[cuDNN940-API-Ch03-OpsLibrary-P3]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch04-CnnLibrary]]
