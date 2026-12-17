---
title: cuDNN 9.4.0 API Reference 02 - cudnn_graph Library（第 2/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-graph-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 2 篇：cudnn_graph Library（第 2/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 2. cudnn_graph Library（第 2/3 部分）

> 官方頁面：API Reference › cudnn_graph Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnQueryRuntimeError()

cuDNN library functions perform extensive input argument checking before launching GPU kernels. The last step is to verify that the GPU kernel actually started. When a kernel fails to start, CUDNN_STATUS_EXECUTION_FAILED is returned by the corresponding API call. Typically, after a GPU kernel starts, no runtime checks are performed by the kernel itself - numerical results are s…

```c
cudnnStatus_t cudnnQueryRuntimeError(
    cudnnHandle_t            handle,
    cudnnStatus_t           *rstatus,
    cudnnErrQueryMode_t      mode)
```

When the CUDNN_BATCHNORM_SPATIAL_PERSISTENT mode is selected in cudnnBatchNormalizationForwardTraining() or cudnnBatchNormalizationBackward(), the algorithm may encounter numerical overflows where CUDNN_BATCHNORM_SPATIAL performs just fine albeit at a slower speed. The user can invoke cudnnQueryRuntimeError() to make sure numerical overflows did not occur during the kernel exec…

cudnnQueryRuntimeError() can be used in polling and blocking software control flows. There are two polling modes (CUDNN_ERRQUERY_RAWCODE and CUDNN_ERRQUERY_NONBLOCKING) and one blocking mode CUDNN_ERRQUERY_BLOCKING.

CUDNN_ERRQUERY_RAWCODE reads the error storage location regardless of the kernel completion status. The kernel might not even start and the error storage (allocated per cuDNN handle) might be used by an earlier call.

CUDNN_ERRQUERY_NONBLOCKING checks if all tasks in the user stream are completed. The cudnnQueryRuntimeError() function will return immediately and report CUDNN_STATUS_RUNTIME_IN_PROGRESS in rstatus if some tasks in the user stream are pending. Otherwise, the function will copy the remote kernel error code to rstatus.

In the blocking mode (CUDNN_ERRQUERY_BLOCKING), the function waits for all tasks to drain in the user stream before reporting the remote kernel error code. The blocking flavor can be further adjusted by calling cudaSetDeviceFlags with the cudaDeviceScheduleSpin, cudaDeviceScheduleYield, or cudaDeviceScheduleBlockingSync flag.

CUDNN_ERRQUERY_NONBLOCKING and CUDNN_ERRQUERY_BLOCKING modes should not be used when the user stream is changed in the cuDNN handle, meaning, cudnnSetStream() is invoked between functions that report runtime kernel errors and the cudnnQueryRuntimeError() function.

The remote error status reported in rstatus can be set to: CUDNN_STATUS_SUCCESS, CUDNN_STATUS_RUNTIME_IN_PROGRESS, or CUDNN_STATUS_RUNTIME_FP_OVERFLOW. The remote kernel error is automatically cleared by cudnnQueryRuntimeError().

The cudnnQueryRuntimeError() function should be used in conjunction with cudnnBatchNormalizationForwardTraining() and cudnnBatchNormalizationBackward() when the cudnnBatchNormMode_t argument is CUDNN_BATCHNORM_SPATIAL_PERSISTENT.

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rstatus`**：Output. Pointer to the user’s error code storage.
- **`mode`**：Input. Remote error query mode.
- **`tag`**：Input/Output. Currently, this argument should be NULL.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors detected (rstatus holds a valid value).
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid input argument.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：A stream blocking synchronization or a non-blocking stream query failed.
- **`CUDNN_STATUS_MAPPING_ERROR`**：The device cannot access zero-copy memory to report kernel errors.

### cudnnSetCallback()

This function sets the internal states of cuDNN error reporting functionality.

```c
cudnnStatus_t cudnnSetCallback(
        unsigned            mask,
        void                *udata,
        cudnnCallback_t     fptr)
```

Parameters

- **`mask`**：Input. An unsigned integer. The four least significant bits (LSBs) of this unsigned integer are used for switching on and off the different levels of error reporting messages. This applies for both the default callbacks, and for the customi…
- **`udata`**：Input. A pointer provided by the user. This pointer will be passed to the user’s custom logging callback function. The data it points to will not be read, nor be changed by cuDNN. This pointer may be used in many ways, such as in a mutex or…
- **`fptr`**：Input. A pointer to a user-supplied callback function. When NULL is passed to this pointer, then cuDNN switches back to the built-in default callback function. The user-supplied callback function prototype must be similar to the following (…
```c
void customizedLoggingCallback (cudnnSeverity_t sev, void *udata, const cudnnDebug_t *dbg, const char *msg);
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.

### cudnnSetStream()

This function sets the user’s CUDA stream in the cuDNN handle. The new stream will be used to launch cuDNN GPU kernels or to synchronize to this stream when cuDNN kernels are launched in the internal streams. If the cuDNN library stream is not set, all kernels use the default (NULL) stream. Setting the user stream in the cuDNN handle guarantees the issue-order execution of cuDN…

```c
cudnnStatus_t cudnnSetStream(
    cudnnHandle_t   handle,
    cudaStream_t    streamId)
```

With CUDA 11.x or later, internal streams have the same priority as the stream set by the last call to this function. In CUDA graph capture mode, CUDA 11.8 or later is required in order for the stream priorities to match.

Parameters

- **`handle`**：Input. Pointer to the cuDNN handle.
- **`streamID`**：Input. New CUDA stream to be written to the cuDNN handle.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) handle.
- **`CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH`**：Mismatch between the user stream and the cuDNN handle context.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The stream priority is out of range.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：CUDA stream APIs reported further errors inside cuDNN.
- **`CUDNN_STATUS_SUCCESS`**：The new stream was set successfully.

## Backend Descriptor Types

This section enumerates all valid attributes of various descriptors.

### CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, &desc); the cuDNN backend convolution descriptor specifies the parameters for a convolution operator for both forward and backward propagation: compute data type, convolution mode, filter dilation and stride, and padding on both sides.

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_CONVOLUTION_:

- **`CUDNN_ATTR_CONVOLUTION_COMP_TYPE`**：The compute type of the convolution operator. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- CUDNN_TYPE_DATA_TYPE; one element.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_MODE`**：Convolution or cross-correlation mode. CUDNN_TYPE_CONVOLUTION_MODE; one element. Required attribute.
- CUDNN_TYPE_CONVOLUTION_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS`**：The number of spatial dimensions, expected array length for each of dilations, filter strides, and padding arrays. CUDNN_TYPE_INT64; one element. Required attribute.
- CUDNN_TYPE_INT64; one element.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_DILATIONS`**：Filter dilation. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES`**：Filter stride. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS`**：Padding at the beginning of each spatial dimension. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements.
- Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_POST_PADDINGS`**：Padding at the end of each spatial dimension. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements.
- Required attribute.
Finalization

cudnnBackendFinalize() with a CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：An elemCount argument for setting CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, and CUDNN_ATTR_CONVOLUTION_POST_PADDINGS is not equal to the value set for CUDNN_ATTR_CONVOLUTIO…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_ENGINE_DESCRIPTOR

Created with descriptor type value CUDNN_BACKEND_ENGINE_DESCRIPTOR, cuDNN backend engine descriptor describes an engine to compute an operation graph. An engine is a grouping of kernels with similar compute and numerical attributes.

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_ENGINE_:

- **`CUDNN_ATTR_ENGINE_OPERATION_GRAPH`**：The operation graph to compute. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_ENGINE_GLOBAL_INDEX`**：The index for the engine. CUDNN_TYPE_INT64; one element. Valid values are between 0 and CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT-1. Required attribute.
- CUDNN_TYPE_INT64; one element.
- Valid values are between 0 and CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT-1.
- Required attribute.
- **`CUDNN_ATTR_ENGINE_KNOB_INFO`**：The descriptors of performance knobs of the engine. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR. Read-only attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR.
- Read-only attribute.
- **`CUDNN_ATTR_ENGINE_NUMERICAL_NOTE`**：The numerical attributes of the engine. CUDNN_TYPE_NUMERICAL_NOTE; zero or more elements. Read-only attribute.
- CUDNN_TYPE_NUMERICAL_NOTE; zero or more elements.
- Read-only attribute.
- **`CUDNN_ATTR_ENGINE_LAYOUT_INFO`**：The preferred tensor layouts of the engine. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR. Read-only attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR.
- Read-only attribute.
- **`CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE`**：The behavior attributes of the engine. CUDNN_TYPE_BEHAVIOR_NOTE; zero or more elements. Read-only attribute.
- CUDNN_TYPE_BEHAVIOR_NOTE; zero or more elements.
- Read-only attribute.
- **`CUDNN_ATTR_ENGINE_SM_COUNT_TARGET`**：The number of SMs to target. CUDNN_TYPE_INT32; one element. Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used. Optional attribute.
- CUDNN_TYPE_INT32; one element.
- Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used.
- Optional attribute.
Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The descriptor attribute set is not supported by the current version of cuDNN. For example, the value of CUDNN_ATTR_ENGINE_GLOBAL_INDEX is not in a valid range.
- **`CUDNN_STATUS_BAD_PARAM`**：The descriptor attribute set is inconsistent or in an unexpected state. For example, the operation graph descriptor set is not already finalized.

### CUDNN_BACKEND_ENGINECFG_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &desc); the cuDNN backend engine configuration descriptor consists of an engine descriptor and an array of knob choice descriptors. Users can query from engine config information about intermediates: computational intermediate results that can be reused between executions.

Attributes

- **`CUDNN_ATTR_ENGINECFG_ENGINE`**：The backend engine. CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_ENGINE_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_ENGINE_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_ENGINECFG_KNOB_CHOICES`**：The engine tuning knobs and choices. CUDNN_TYPE_BACKEND_DESCRIPTOR: zero or more elements, backend descriptors of type CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR.
- CUDNN_TYPE_BACKEND_DESCRIPTOR: zero or more elements, backend descriptors of type CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR.
- **`CUDNN_ATTR_ENGINECFG_INTERMEDIATE_INFO`**：Information of the computational intermediate of this engine config. CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR. Read-only attribute. Currently unsupported. Placeholde…
- CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR.
- Read-only attribute.
- Currently unsupported. Placeholder for future implementation.
- **`CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE`**：The size of the workspace buffer required to execute this engine config. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The descriptor attribute set is not supported by the current version of cuDNN. For example, the value knob.

### CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, &desc); the cuDNN backend engine heuristics descriptor allows users to obtain for an operation graph engine configuration descriptors ranked by performance according to cuDNN’s heuristics.

Attributes

- **`CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH`**：The operation graph for which heuristics result in a query. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element.
- Required attribute.
- **`CUDNN_ATTR_ENGINEHEUR_MODE`**：The heuristic mode to query the result. CUDNN_TYPE_HEUR_MODE; one element. Required attribute.
- CUDNN_TYPE_HEUR_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_ENGINEHEUR_RESULTS`**：The result of the heuristics query. CUDNN_TYPE_BACKEND_DESCRIPTOR; zero or more elements of descriptor type CUDNN_BACKEND_ENGINECFG_DESCRIPTOR. Get-only attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; zero or more elements of descriptor type CUDNN_BACKEND_ENGINECFG_DESCRIPTOR.
- Get-only attribute.
- **`CUDNN_ATTR_ENGINEHEUR_SM_COUNT_TARGET`**：The number of SMs to target. CUDNN_TYPE_INT32; one element. Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used. Optional attribute.
- CUDNN_TYPE_INT32; one element.
- Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used.
- Optional attribute.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is a cuDNN backend engine heuristics descriptor:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &desc); the cuDNN backend execution plan descriptor allows the user to specify an execution plan, consists of a cuDNN handle, an engine configuration, and optionally an array of intermediates to compute.

Attributes

- **`CUDNN_ATTR_EXECUTION_PLAN_HANDLE`**：A cuDNN handle. CUDNN_TYPE_HANDLE; one element. Required attribute.
- CUDNN_TYPE_HANDLE; one element.
- Required attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG`**：An engine configuration to execute. CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; one element. Required attribute.
- CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; one element.
- Required attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS`**：Unique identifiers of intermediates to compute. CUDNN_TYPE_INT64; zero or more elements. Optional attribute. If set, the execution plan will only compute the specified intermediate and not any of the output tensors on the operation graph in…
- CUDNN_TYPE_INT64; zero or more elements.
- Optional attribute. If set, the execution plan will only compute the specified intermediate and not any of the output tensors on the operation graph in the engine configuration.
- **`CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS`**：Unique identifiers of precomputed intermediates. CUDNN_TYPE_INT64; zero or more elements. Optional attribute. If set, the plan will expect and use pointers for each intermediate in the variant pack descriptor during execution. Currently uns…
- CUDNN_TYPE_INT64; zero or more elements.
- Optional attribute. If set, the plan will expect and use pointers for each intermediate in the variant pack descriptor during execution.
- Currently unsupported. Placeholder for future implementation.
- **`CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE`**：The size of the workspace buffer required to execute this plan. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`**：The JSON representation of the serialized execution plan. Serialization and deserialization can be done by getting and setting this attribute, respectively. CUDNN_TYPE_CHAR; many elements, the same amount as the size of a null-terminated st…
- CUDNN_TYPE_CHAR; many elements, the same amount as the size of a null-terminated string of the json representation of the execution plan.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is a cuDNN backend execution plan descriptor:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR, &desc); the cuDNN backend intermediate descriptor is a read-only descriptor that contains information about an execution intermediate. An execution intermediate is some intermediate computation for an engine config in device memory that can be reused between plan execution to amortize the kern…

This is a read-only descriptor. Users cannot set the descriptor attributes or finalize the descriptor. User query for a finalized descriptor from an engine config descriptor.

Attributes

- **`CUDNN_ATTR_INTERMEDIATE_INFO_UNIQUE_ID`**：A unique identifier of the intermediate. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_SIZE`**：The required device memory size for the intermediate. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_DATA_UIDS`**：UID of tensors on which the intermediate depends. CUDNN_TYPE_INT64; zero or more elements. Read-only attribute.
- CUDNN_TYPE_INT64; zero or more elements.
- Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES`**：Currently unsupported. Placeholder for future implementation.
Finalization

User does not finalize this descriptor. cudnnBackendFinalize(desc) with a backend intermediate descriptor returns CUDNN_STATUS_NOT_SUPPORTED.

### CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR, &desc); the cuDNN backend knob choice descriptor consists of the type of knobs to be set and the value to which the knob is set.

Attributes

- **`CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE`**：The type of knobs to be set. CUDNN_TYPE_KNOB_TYPE: one element. Required attribute.
- CUDNN_TYPE_KNOB_TYPE: one element.
- Required attribute.
- **`CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE`**：The value of the knobs to be set. CUDNN_TYPE_INT64: one element. Required attribute.
- CUDNN_TYPE_INT64: one element.
- Required attribute.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is a cuDNN backend knob choice descriptor:

- **`CUDNN_STATUS_SUCCESS`**：The knob choice descriptor was finalized successfully.

### CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_INFO_DESCRIPTOR, &desc); the cuDNN backend knob info descriptor consists of the type and valid value range of an engine performance knob. Valid value range is given in terms of minimum, maximum, and stride of valid values. This is a purely informative descriptor type. Setting descriptor attributes is not supported. User ob…

Attributes

- **`CUDNN_ATTR_KNOB_INFO_TYPE`**：The type of the performance knob. CUDNN_TYPE_KNOB_TYPE: one element. Read-only attribute.
- CUDNN_TYPE_KNOB_TYPE: one element.
- Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_MAXIMUM_VALUE`**：The smallest valid value choice value for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.
- CUDNN_TYPE_INT64: one element.
- Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_MINIMUM_VALUE`**：The largest valid choice value for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.
- CUDNN_TYPE_INT64: one element.
- Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_STRIDE`**：The stride of valid choice values for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.
- CUDNN_TYPE_INT64: one element.
- Read-only attribute.
Finalization

This descriptor is read-only; it is retrieved and finalized from a cuDNN backend engine configuration descriptor. Users cannot set or finalize.

### CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR

Created with descriptor type value CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR, cuDNN backend layout info descriptor provides information on the preferred layout for a tensor.

Attributes

- **`CUDNN_ATTR_LAYOUT_INFO_TENSOR_UID`**：The UID of the tensor. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- **`CUDNN_ATTR_LAYOUT_INFO_TYPES`**：The preferred layout of the tensor. CUDNN_TYPE_LAYOUT_TYPE: zero or more element cudnnBackendLayoutType_t. Read-only attribute.
- CUDNN_TYPE_LAYOUT_TYPE: zero or more element cudnnBackendLayoutType_t.
- Read-only attribute.
Finalization

This descriptor is read-only; it is retrieved and finalized from a cuDNN backend engine configuration descriptor. Users cannot set its attribute or finalize it.

### CUDNN_BACKEND_MATMUL_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_MATMUL_DESCRIPTOR, &desc); the cuDNN backend matmul descriptor specifies any metadata needed for the matmul operation.

Attributes

- **`CUDNN_ATTR_MATMUL_COMP_TYPE`**：The compute precision used for the matmul operation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- CUDNN_TYPE_DATA_TYPE; one element.
- Required attribute.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is a cuDNN backend matmul descriptor:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR, &desc); the cuDNN backend concatenation operation descriptor specifies an operation node for concatenating a given vector of tensors along a given concatenation axis.

This operation also supports an in-place mode, where one of the input tensors is already assumed to be at the correct location in the output tensor, that is, they share the same device buffer.

Attributes

Attributes of a cuDNN backend concat operation descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_CONCAT_:

- **`CUDNN_ATTR_OPERATION_CONCAT_AXIS`**：The dimension which tensors are being concatenated over. Type: CUDNN_TYPE_INT64 Required attribute.
- Type: CUDNN_TYPE_INT64
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONCAT_INPUT_DESCS`**：A vector of input tensor descriptors, which are concatenated in the same order as provided in this vector. CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONCAT_INPLACE_INDEX`**：The index of input tensor in the vector of input tensor descriptors that is already present in-place in the output tensor. Type: CUDNN_TYPE_INT64 Optional attribute.
- Type: CUDNN_TYPE_INT64
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_CONCAT_OUTPUT_DESC`**：The output tensor descriptor for the result from concatenation of input tensors. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
Finalization

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR() can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The tensors involved in the operation should have the same shape in all dimensions except the dimension that they are being concatenated over. The output tenso…
- The tensors involved in the operation should have the same shape in all dimensions except the dimension that they are being concatenated over.
- The output tensor shape in the concatenating dimension should equal the sum of tensor shape of all input tensors in that same dimension.
- Concatenation axis should be a valid tensor dimension.
- If provided, the in-place input tensor index should be a valid index in the vector of input tensor descriptors.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR, &desc); the cuDNN backend convolution backward data operation descriptor specifies an operation node for convolution backward data to compute the gradient of input data dx with filter tensor w and gradient of response dy with output \(\alpha\) scaling and residue add with \(\…

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_:

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX`**：The image gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY`**：The response gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor DX, W, and DY are bound based on the same interpretations as the X, W, and Y tensor dimensions described in the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR section.

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. For example, the DX, W, and DY tensors do not constitute a valid convolution operation under the convolution operator.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR, &desc); the cuDNN backend convolution backward filter operation descriptor specifies an operation node for convolution backward filter to compute the gradient of filter dw with image tensor x and gradient of response dy with output \(\alpha\) scaling and residue add with \(…

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_:

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR.
- Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X`**：The image gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY`**：The response gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set before finalization.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute. Required to be set before finalization.
Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor X, DW, and DY are bound based on the same interpretations as the X, W, and Y tensor dimensions described in the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR section.

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR() can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. For example, the X, DW, and DY tensors do not constitute a valid convolution operation under the convolution operator.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR, &desc); the cuDNN backend convolution forward operation descriptor specifies an operation node for forward convolution to compute the response tensor y of image tensor x convoluted with filter tensor w with output scaling \(\alpha\) and residual add with \(\beta\) scaling. That is,…

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_:

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required to be set before finalization.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X`**：The image tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y`**：The response tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor X, W, and Y are bound based on the following interpretations:

The CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS attribute of CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC is the number of spatial dimension of the convolution. The number of dimensions for tensor X, W, and Y must be larger than the number of spatial dimensions by 2 or 3 depending on how users choose to specify the convolution tensors.

If the number of tensor dimension is the number of spatial dimensions plus 2:

- X tensor dimension and stride arrays are [N, GC, …]
- W tensor dimension and stride arrays are [GK, C, …]
- Y tensor dimension and stride arrays are [N, GK, …]
Where the ellipsis … are shorthand for spatial dimensions of each tensor, G is the number of convolution groups, and C and K are the number of input and output feature maps per group. In this interpretation, it is assumed that the memory layout for each group is packed. cudnnBackendFinalize() asserts the tensors dimensions and strides are consistent with this interpretation or…

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. For example, the X, W, and Y tensors do not constitute a valid convolution operation under the convolution operator.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR

Represents an operation that will generate per-channel statistics. The specific statistics that will be generated depends on the CUDNN_ATTR_OPERATION_GENSTATS_MODE attribute in the descriptor. Currently, only CUDNN_GENSTATS_SUM_SQSUM is supported for the CUDNN_ATTR_OPERATION_GENSTATS_MODE. It will generate the sum and quadratic sum of per-channel elements of the input tensor x.…

Attributes

- **`CUDNN_ATTR_OPERATION_GENSTATS_MODE`**：Sets the CUDNN_TYPE_GENSTATS_MODE of the operation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_MATH_PREC`**：The math precision of the computation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_XDESC`**：Sets the descriptor for the input tensor X. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC`**：Sets the descriptor for the output tensor sum. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC`**：Sets the descriptor for the output tensor quadratic sum. This attribute is required.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The number of dimensions do not match between the input and output tensors. The input/output tensor dimensions do not agree with the above description.
- The number of dimensions do not match between the input and output tensors.
- The input/output tensor dimensions do not agree with the above description.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR, &desc); the cuDNN backend matmul operation descriptor specifies an operation node for matmul to compute the matrix product C by multiplying Matrix A and Matrix B, as shown in the following equation: C=AB

When using the matmul operation, the matrices are expected to be at least rank-2 tensors. The last two dimensions are expected to correspond to either M, K or N. All the preceding dimensions are interpreted as batch dimensions. If there are zero batch dimensions then the requirements are as follows:

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Single Matmul | M x K | K x N | M x N |

For a single batch dimension we have the following requirements:

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Single Matmul | 1 x M x K | 1 x K x N | 1 x M x N |
| Batch Matmul | B x M x K | B x K x N | B x M x N |
| Broadcast A | (B/c) x M x K | B x K x N | B x M x N |
| Broadcast B | B x M x K | (B/c) x K x N | B x M x N |

Where:

- B indicates the batch size
- M is the number of rows of the Matrix A
- K is the number or columns of the input Matrix A (which is the same as the number of rows as the input Matrix B)
- N is the number of columns of the input Matrix B
- c is a constant integer and a factor of B
If either the batch size of Matrix A or B is set to B/c, this indicates that the matrix will be broadcasted in the batch matmul. The resulting output Matrix C will be a tensor of B x M x N.

The above broadcasting convention is extended to all the batch dimensions. Concretely, for tensors with three batch dimensions:

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Multiple Batched Matmul | B1 x 1 x B3 x M x K | 1 x B2 x (B3/c) x K x N | B1 x B2 x B3 x M x N |

The functionality of having multiple batch dimensions allows you to have layouts where the batch is not packed at a single stride. This case is especially seen in multihead attention. c is only allowed to be B (leading to a batch dimension for 1) for matmul and matmul fusions. The other possible values of c are supported for Grouped Query Attention in the cuDNN Fused Flash Atte…

The addressing of the matrix elements from a given tensor can be specified using strides in the tensor descriptor. The strides represent the spacing between elements for each tensor dimension. Considering a matrix tensor A (B x M x N) with strides [BS, MS, NS], it indicates that the actual matrix element A[x, y, z] is found at (A_base_address + x * BS + y * MS + z * NS) from th…

This representation provides support for some common usages, such as leading dimension and matrix transpose as we will explain through the following examples.

- The most basic case is a fully packed row-major batch matrix, without any consideration of leading dimension or transpose. In this case, BS = M*N, MS = N, and NS = 1.
- Matrix transpose can be achieved by exchanging the inner and outer dimensions using strides. Namely: To specify a non-transposed matrix: BS = M*N, MS = N, and NS = 1. To specify matrix transpose: BS = M*N, MS = 1, and NS = M.
- To specify a non-transposed matrix: BS = M*N, MS = N, and NS = 1.
- To specify matrix transpose: BS = M*N, MS = 1, and NS = M.
- Leading dimension, a widely used concept in BLAS-like APIs, describes the inner dimension of the 2D array memory allocation (as opposed to the conceptual matrix dimension). It resembles the stride in a way that it defines the spacing betwee…
Other commonly used GEMM features, such as alpha/beta output blending, can also be achieved using this matmul operation along with other pointwise operations.

Attributes

Attributes of a cuDNN backend matmul descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_MATMUL_:

- **`CUDNN_ATTR_OPERATION_MATMUL_ADESC`**：The Matrix A descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_BDESC`**：The Matrix B descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_CDESC`**：The Matrix C descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT`**：Number of matmul operations to perform in the batch on matrix. CUDNN_TYPE_INT64; one element. Default value is 1.
- CUDNN_TYPE_INT64; one element.
- Default value is 1.
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC`**：The tensor gemm_m_override descriptor. Allows you to override the M dimension of a batch matmul through this tensor. It is only supported as documented in the Fused Attention fprop, Fused Attention bprop, Fused Flash Attention fprop, and Fu…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_N_OVERRIDE_DESC`**：The tensor gemm_n_override descriptor. Allows you to override the N dimension of a batch matmul through this tensor. It is only supported as documented in the Fused Attention fprop, Fused Attention bprop, Fused Flash Attention fprop, and Fu…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC`**：The tensor gemm_k_override descriptor. Allows you to override the K dimension of a batch matmul through this tensor. It is only supported as documented in the Fused Attention fprop, Fused Attention bprop, Fused Flash Attention fprop, and Fu…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_DESC`**：The matmul operation descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_MATMUL_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_MATMUL_DESCRIPTOR.
- Required attribute.
Finalization

In the finalization of the matmul operation, the tensor dimensions of the Matrices A, B, and C will be checked to ensure that they satisfy the requirements of matmul:

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. For example, if not all of the Matrices A, B, and C are at least rank-2 tensors.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT specified is a negative value. The CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT…
- The CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT specified is a negative value.
- The CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT and one or more of the batch sizes of the Matrices A, B, and C are not equal to one. That is to say there is a conflict where both irregularly and regularly strided batched mat…
- The dimensions of the Matrices A, B, and C do not satisfy the matmul requirements.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR, &desc); the cuDNN backend normalization backward operation specifies a node for a backward normalization that takes as input the gradient tensor dY and outputs the gradient tensor dX and weight gradients dScale and dBias. The normalization mode is set using the CUDNN_ATTR_OPERATION_NORM_…

Limitations

- Does not support CUDNN_GROUP_NORM mode.
| CUDNN_LAYER_NORM | CUDNN_INSTANCE_NORM | CUDNN_BATCH_NORM | CUDNN_GROUP_NORM | CUDNN_RMS_NORM |
|---|---|---|---|---|
| Yes | Yes | Yes | No | Yes |

Note

In addition to single GPU, CUDNN_BATCH_NORM also supports single node multi-GPU batch norm, while other normalization modes only support running on a single GPU. For more information, refer to the DReluForkDBn pattern.

Attributes

- **`CUDNN_ATTR_OPERATION_NORM_BWD_MODE`**：Chooses the normalization mode for the norm backward operation. CUDNN_TYPE_NORM_MODE; one element. Required attribute.
- CUDNN_TYPE_NORM_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC`**：Saved mean input tensor descriptor for reusing the mean computed during the forward computation of the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC`**：Saved inverse variance input tensor descriptor for reusing the mean computed during the forward computation of the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attri…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC`**：Gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC`**：Normalization scale descriptor. Note that the bias descriptor is not necessary for the backward pass. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC`**：Scalar input tensor descriptor for the epsilon value. The epsilon values are needed only if the saved mean and variances are not passed as inputs to the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC`**：Scale gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC`**：Bias gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC`**：Input gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS`**：Vector of tensor descriptors for the communication buffers used in multi-GPU normalization. Typically, one buffer is provided for every GPU in the node. This is an optional attribute only used for multi-GPU tensor stats reduction. CUDNN_TYP…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
Finalization

In the finalization stage, the attributes are checked to ensure there are no conflicts.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The tensor dimensions of the gradient tensors dY, dX, and input tensor X, do not match. The channel count C for the mean, scale, and inv_variance tensors do no…
- The tensor dimensions of the gradient tensors dY, dX, and input tensor X, do not match.
- The channel count C for the mean, scale, and inv_variance tensors do not match.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR, &desc); the cuDNN backend normalization forward operation specifies a node for a forward normalization that takes as input a tensor X and produces a normalized output Y with the normalization mode set by the CUDNN_ATTR_OPERATION_NORM_FWD_MODE attribute. The operation supports optional run…

Limitations

- Does not support CUDNN_GROUP_NORM mode.
- Batch norm only supports forward training and not forward inference.
| CUDNN_ATTR_OPERATION_NORM_FWD_PHASE | CUDNN_LAYER_NORM | CUDNN_INSTANCE_NORM | CUDNN_BATCH_NORM | CUDNN_GROUP_NORM | CUDNN_RMS_NORM |
|---|---|---|---|---|---|
| CUDNN_NORM_FWD_TRAINING | Yes | Yes | Yes | No | Yes |
| CUDNN_NORM_FWD_INFERENCE | Yes | Yes | No | No | Yes |

Note

In addition to single-GPU, batch normalization supports running on single node multi-GPUs, while other normalization modes only support running on a single GPU. For more information, refer to the BNAddRelu pattern.

Attributes

- **`CUDNN_ATTR_OPERATION_NORM_FWD_MODE`**：Chooses the normalization mode for the norm forward operation. CUDNN_TYPE_NORM_MODE; one element. Required attribute.
- CUDNN_TYPE_NORM_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_PHASE`**：Selects the training or inference phase for the norm forward operation. CUDNN_TYPE_NORM_FWD_PHASE; one element. Required attribute.
- CUDNN_TYPE_NORM_FWD_PHASE; one element.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC`**：Estimated mean input tensor descriptor for the inference phase and the computed mean output tensor descriptor for the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional at…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC`**：Estimated inverse variance input tensor descriptor for the inference phase and the computed inverse variance output tensor descriptor for the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC`**：Normalization scale input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC`**：Normalization bias input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC`**：Scalar input tensor descriptor for the epsilon value used in normalization calculation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC`**：Scalar input tensor descriptor for the exponential average factor value used in running stats computation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC`**：Input running mean tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC`**：Input running variance tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_MEAN_DESC`**：Output running mean tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC`**：Output running variance tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_YDESC`**：Tensor descriptor for the output of the normalization operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS`**：Vector of tensor descriptors for the communication buffers used in multi-GPU normalization. Typically, one buffer is provided for every GPU in the node. This is an optional attribute only used for multi-GPU tensor stats reduction. CUDNN_TYP…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
Finalization

In the finalization stage, the attributes are checked to ensure there are no conflicts.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The output tensor dimensions do not match the input tensor dimensions. The channel count C for the mean, scale, bias, and inv_variance tensors do not match.
- The output tensor dimensions do not match the input tensor dimensions.
- The channel count C for the mean, scale, bias, and inv_variance tensors do not match.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

---
上一篇：[[cuDNN940-API-Ch02-GraphLibrary]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch02-GraphLibrary-P3]]
