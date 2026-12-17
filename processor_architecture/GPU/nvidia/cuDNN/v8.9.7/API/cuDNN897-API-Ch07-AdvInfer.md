---
title: cuDNN 8.9.7 API Reference Ch07 - cudnn_adv_infer.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 7 章：cudnn_adv_infer.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 7 章 cudnn_adv_infer.so Library

> 官方章節：7. cudnn_adv_infer.so Library

- `cudnn_adv_infer.so`：RNN（v8 API）、CTC loss、multi-head attention、sequence 資料描述符等推論部分。

## 官方內容（節錄）

## 7.1. Data Type References

### 7.1.1. Pointer To Opaque Struct Types

#### 7.1.1.1. cudnnAttnDescriptor_t

- weight and bias tensor shapes (vector lengths before and after linear projections)
- parameters that can be set in advance and do not change when invoking functions to evaluate forward responses and gradients (number of attention heads, softmax smoothing/sharpening…
- other settings that are necessary to compute temporary buffer sizes.
Use the cudnnCreateAttnDescriptor() function to create an instance of the attention descriptor object and cudnnDestroyAttnDescriptor() to delete the previously created descriptor. Use the cudnnSetAttnDescriptor() function to configure the descriptor.

#### 7.1.1.2. cudnnPersistentRNNPlan_t

cudnnPersistentRNNPlan_t is a pointer to an opaque structure holding a plan to execute a dynamic persistent RNN. cudnnCreatePersistentRNNPlan() is used to create and initialize one instance.

#### 7.1.1.3. cudnnRNNDataDescriptor_t

#### 7.1.1.4. cudnnRNNDescriptor_t

#### 7.1.1.5. cudnnSeqDataDescriptor_t

The TIME dimension is used to bundle vectors into sequences of vectors. The actual sequences can be shorter than the TIME dimension, therefore, additional information is needed about each sequence length and how unused (padding) vectors should be saved.

It is assumed that the sequence data container is fully packed. The TIME, BATCH and BEAM dimensions can be in any order when vectors are traversed in the ascending order of addresses. Six data layouts (permutation of TIME, BATCH and BEAM) are possible.

- data type used by vectors
- TIME, BATCH, BEAM and VECT dimensions
- data layout
- the length of each sequence along the TIME dimension
- an optional value to be copied to output padding vectors
Use the cudnnCreateSeqDataDescriptor() function to create one instance of the sequence data descriptor object and cudnnDestroySeqDataDescriptor() to delete a previously created descriptor. Use the cudnnSetSeqDataDescriptor() function to configure the descriptor.

This descriptor is used by multi-head attention API functions.

### 7.1.2. Enumeration Types

#### 7.1.2.1. cudnnDirectionMode_t

##### Values

- **`CUDNN_UNIDIRECTIONAL`**：The network iterates recurrently from the first input to the last.
- **`CUDNN_BIDIRECTIONAL`**：Each layer of the network iterates recurrently from the first input to the last and separately from the last input to the first. The outputs of the two are concatenated at each ite…

#### 7.1.2.2. cudnnForwardMode_t

##### Values

- **`CUDNN_FWD_MODE_INFERENCE`**：Selects the inference mode.
- **`CUDNN_FWD_MODE_TRAINING`**：Selects the training mode.

#### 7.1.2.3. cudnnMultiHeadAttnWeightKind_t

##### Values

- **`CUDNN_MH_ATTN_Q_WEIGHTS`**：Selects the input projection weights for queries.
- **`CUDNN_MH_ATTN_K_WEIGHTS`**：Selects the input projection weights for keys.
- **`CUDNN_MH_ATTN_V_WEIGHTS`**：Selects the input projection weights for values.
- **`CUDNN_MH_ATTN_O_WEIGHTS`**：Selects the output projection weights.
- **`CUDNN_MH_ATTN_Q_BIASES`**：Selects the input projection biases for queries.
- **`CUDNN_MH_ATTN_K_BIASES`**：Selects the input projection biases for keys.
- **`CUDNN_MH_ATTN_V_BIASES`**：Selects the input projection biases for values.
- **`CUDNN_MH_ATTN_O_BIASES`**：Selects the output projection biases.

#### 7.1.2.4. cudnnRNNBiasMode_t

##### Values

- **`CUDNN_RNN_NO_BIAS`**：Applies RNN cell formulas that do not use biases.
- **`CUDNN_RNN_SINGLE_INP_BIAS`**：Applies RNN cell formulas that use one input bias vector in the input GEMM.
- **`CUDNN_RNN_DOUBLE_BIAS`**：Applies RNN cell formulas that use two bias vectors.
- **`CUDNN_RNN_SINGLE_REC_BIAS`**：Applies RNN cell formulas that use one recurrent bias vector in the recurrent GEMM.

#### 7.1.2.5. cudnnRNNClipMode_t

##### Values

- **`CUDNN_RNN_CLIP_NONE`**：Disables LSTM cell clipping.
- **`CUDNN_RNN_CLIP_MINMAX`**：Enables LSTM cell clipping.

#### 7.1.2.6. cudnnRNNDataLayout_t

##### Values

- **`CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED`**：Data layout is padded, with outer stride from one time-step to the next.
- **`CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED`**：The sequence length is sorted and packed as in the basic RNN API.
- **`CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED`**：Data layout is padded, with outer stride from one batch to the next.

#### 7.1.2.7. cudnnRNNInputMode_t

##### Values

- **`CUDNN_LINEAR_INPUT`**：A biased matrix multiplication is performed at the input of the first recurrent layer.
- **`CUDNN_SKIP_INPUT`**：No operation is performed at the input of the first recurrent layer. If CUDNN_SKIP_INPUT is used the leading dimension of the input tensor must be equal to the hidden state size of…

#### 7.1.2.8. cudnnRNNMode_t

##### Values

- **`CUDNN_RNN_RELU`**：A single-gate recurrent neural network with a ReLU activation function. In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t - 1 a…
- **`CUDNN_RNN_TANH`**：A single-gate recurrent neural network with a tanh activation function. In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t - 1 a…
- **`CUDNN_LSTM`**：A four-gate Long Short-Term Memory (LSTM) network with no peephole connections. In the forward pass, the output h t and cell output c t for a given iteration can be computed from t…
- **`CUDNN_GRU`**：A three-gate network consisting of Gated Recurrent Units. In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t - 1 and the previou…

#### 7.1.2.9. cudnnRNNPaddingMode_t

##### Values

- **`CUDNN_RNN_PADDED_IO_DISABLED`**：Disables the padded input/output.
- **`CUDNN_RNN_PADDED_IO_ENABLED`**：Enables the padded input/output.

#### 7.1.2.10. cudnnSeqDataAxis_t

cudnnSeqDataAxis_t constants are also used in the axis[] argument of the cudnnSetSeqDataDescriptor() call to define the layout of the sequence data buffer in memory.

Refer to cudnnSetSeqDataDescriptor() for a detailed description on how to use the cudnnSeqDataAxis_t enumerated type.

The CUDNN_SEQDATA_DIM_COUNT macro defines the number of constants in the cudnnSeqDataAxis_t enumerated type. This value is currently set to 4.

##### Values

- **`CUDNN_SEQDATA_TIME_DIM`**：Identifies the TIME (sequence length) dimension or specifies the TIME in the data layout.
- **`CUDNN_SEQDATA_BATCH_DIM`**：Identifies the BATCH dimension or specifies the BATCH in the data layout.
- **`CUDNN_SEQDATA_BEAM_DIM`**：Identifies the BEAM dimension or specifies the BEAM in the data layout.
- **`CUDNN_SEQDATA_VECT_DIM`**：Identifies the VECT (vector) dimension or specifies the VECT in the data layout.

## 7.2. API Functions

### 7.2.1. cudnnAdvInferVersionCheck()

```c
cudnnStatus_t cudnnAdvInferVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version is consistent with other sub-libraries.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of AdvInfer is not consistent with other sub-libraries. Users should check the installation and make sure all sub-component versions are consistent.

### 7.2.2. cudnnBuildRNNDynamic()

```c
cudnnStatus_t cudnnBuildRNNDynamic(
	cudnnHandle_t handle,
	cudnnRNNDescriptor_t rnnDesc,
	int32_t miniBatch);
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`miniBatch`**：Input. The exact number of sequences in a batch.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The code was built and linked successfully.
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN i…
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING`**：The prerequisite runtime library could not be found.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The current hyper-parameters are invalid.

### 7.2.3. cudnnCreateAttnDescriptor()

```c
cudnnStatus_t cudnnCreateAttnDescriptor(cudnnAttnDescriptor_t *attnDesc);
```

Use the cudnnSetAttnDescriptor() function to configure the attention descriptor and cudnnDestroyAttnDescriptor() to destroy it and release the allocated memory.

#### Parameters

- **`attnDesc`**：Output. Pointer where the address to the newly created attention descriptor should be written.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered (attnDesc=NULL).
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### 7.2.4. cudnnCreatePersistentRNNPlan()

```c
cudnnStatus_t cudnnCreatePersistentRNNPlan(
    cudnnRNNDescriptor_t        rnnDesc,
    const int                   minibatch,
    const cudnnDataType_t       dataType,
    cudnnPersistentRNNPlan_t   *plan)
```

This function creates a plan to execute persistent RNNs when using the CUDNN_RNN_ALGO_PERSIST_DYNAMIC algo. This plan is tailored to the current GPU and RNN model hyperparameters. This function call is expected to be expensive in terms of runtime and should be used infrequently. However, the user mu…

#### Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`minibatch`**：Input. The exact number of vectors in a batch.
- **`dataType`**：Input. Specifies data type for RNN weights/biases and input and output data.
- **`plan`**：Output. Pointer to where the address to the newly created RNN persistent plan should be written.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN i…
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING`**：A prerequisite runtime library cannot be found.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The current hyperparameters are invalid.

### 7.2.5. cudnnCreateRNNDataDescriptor()

```c
cudnnStatus_t cudnnCreateRNNDataDescriptor(
    cudnnRNNDataDescriptor_t *RNNDataDesc)
```

#### Parameters

- **`RNNDataDesc`**：Output. Pointer to where the address to the newly created RNN data descriptor should be written.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN data descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The RNNDataDesc argument is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 7.2.6. cudnnCreateRNNDescriptor()

```c
cudnnStatus_t cudnnCreateRNNDescriptor(
    cudnnRNNDescriptor_t    *rnnDesc)
```

#### Parameters

- **`rnnDesc`**：Output. Pointer to where the address to the newly created RNN descriptor should be written.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The rnnDesc argument is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### 7.2.7. cudnnCreateSeqDataDescriptor()

```c
cudnnStatus_t cudnnCreateSeqDataDescriptor(cudnnSeqDataDescriptor_t *seqDataDesc);	
```

Use the cudnnSetSeqDataDescriptor() function to configure the sequence data descriptor and cudnnDestroySeqDataDescriptor() to destroy it and release the allocated memory.

#### Parameters

- **`seqDataDesc`**：Output. Pointer where the address to the newly created sequence data descriptor should be written.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered (seqDataDesc=NULL).
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### 7.2.8. cudnnDestroyAttnDescriptor()

```c
cudnnStatus_t cudnnDestroyAttnDescriptor(cudnnAttnDescriptor_t attnDesc);
```

The cudnnDestroyAttnDescriptor() function is not able to detect if the attnDesc argument holds a valid address. Undefined behavior will occur in case of passing an invalid pointer, not returned by the cudnnCreateAttnDescriptor() function, or in the double deletion scenario of a valid address.

#### Parameters

- **`attnDesc`**：Input. Pointer to the attention descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### 7.2.9. cudnnDestroyPersistentRNNPlan()

This function destroys a previously created persistent RNN plan object. Invoking cudnnDestroyPersistentRNNPlan() with the NULL argument is a no operation (NOP).

```c
cudnnStatus_t cudnnDestroyPersistentRNNPlan(
    cudnnPersistentRNNPlan_t plan)
```

The cudnnDestroyPersistentRNNPlan() function is not able to detect if the plan argument holds a valid address. Undefined behavior will occur in cases of passing an invalid pointer, not returned by the cudnnCreatePersistentRNNPlan() function, or in the double deletion scenario of a valid address.

#### Parameters

- **`plan`**：Input. Pointer to the RNN persistent plan object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 7.2.10. cudnnDestroyRNNDataDescriptor()

```c
cudnnStatus_t cudnnDestroyRNNDataDescriptor(
    cudnnRNNDataDescriptor_t RNNDataDesc)
```

The cudnnDestroyRNNDataDescriptor() function is not able to detect if the RNNDataDesc argument holds a valid address. Undefined behavior will occur in cases of passing an invalid pointer, not returned by the cudnnCreateRNNDataDescriptor() function, or in the double deletion scenario of a valid addre…

#### Parameters

- **`RNNDataDesc`**：Input. Pointer to the RNN data descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN data descriptor object was destroyed successfully.

### 7.2.11. cudnnDestroyRNNDescriptor()

```c
cudnnStatus_t cudnnDestroyRNNDescriptor(
    cudnnRNNDescriptor_t rnnDesc)
```

The cudnnDestroyRNNDescriptor() function is not able to detect if the rnnDesc argument holds a valid address. Undefined behavior will occur in cases of passing an invalid pointer, not returned by the cudnnCreateRNNDescriptor() function, or in the double deletion scenario of a valid address.

#### Parameters

- **`rnnDesc`**：Input. Pointer to the RNN descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### 7.2.12. cudnnDestroySeqDataDescriptor()

```c
cudnnStatus_t cudnnDestroySeqDataDescriptor(cudnnSeqDataDescriptor_t seqDataDesc);
```

The cudnnDestroySeqDataDescriptor() function is not able to detect if the seqDataDesc argument holds a valid address. Undefined behavior will occur in case of passing an invalid pointer, not returned by the cudnnCreateSeqDataDescriptor() function, or in the double deletion scenario of a valid addres…

#### Parameters

- **`seqDataDesc`**：Input. Pointer to the sequence data descriptor object to be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### 7.2.13. cudnnFindRNNForwardInferenceAlgorithmEx()

This function attempts all available cuDNN algorithms for cudnnRNNForwardInference(), using user-allocated GPU memory. It outputs the parameters that influence the performance of the algorithm to a user-allocated array of cudnnAlgorithmPerformance_t. These parameter metrics are written in sorted fas…

```c
cudnnStatus_t cudnnFindRNNForwardInferenceAlgorithmEx(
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
    const cudnnTensorDescriptor_t   *yDesc,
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
    size_t                          workSpaceSizeInBytes)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`xDesc`**：Input. An array of fully packed tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors…
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptors in the array xDesc. The data are expected to be packed contiguously with the first element of iteration n+1…
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`yDesc`**：Input. An array of fully packed tensor descriptors describing the output from each recurrent iteration (one descriptor per iteration). The second dimension of the tensor depends on…
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc. The data are expected to be packed contiguously with the first element of iteration n+1 follo…
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDesc…
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize rn…
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`findIntensity`**：Input.This input was previously unused in versions prior to 7.2.0. It is used in cuDNN 7.2.0 and later versions to control the overall runtime of the RNN find algorithms, by select…
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, cxDesc, wDesc, hyDesc or cyDesc, or one of the descript…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 7.2.14. cudnnGetAttnDescriptor()

```c
cudnnStatus_t cudnnGetAttnDescriptor(
    cudnnAttnDescriptor_t attnDesc,
    unsigned *attnMode,
    int *nHeads,
    double *smScaler,
    cudnnDataType_t *dataType,
    cudnnDataType_t *computePrec,
    cudnnMathType_t *mathType,
    cudnnDropoutDescriptor_t *attnDropoutDesc,
    cudnnDropoutDescriptor_t *postDropoutDesc,
    int *qSize,
    int *kSize,
    int *vSize,
    int *qProjSize,
    int *kProjSize,
    int *vProjSize,
    int *oProjSize,
    int *qoMaxSeqLength,
    int *kvMaxSeqLength,
    int *maxBatchSize,
    int *maxBeamSize);
```

#### Parameters

- **`attnDesc`**：Input. Attention descriptor.
- **`attnMode`**：Output. Pointer to the storage for binary attention flags.
- **`nHeads`**：Output. Pointer to the storage for the number of attention heads.
- **`smScaler`**：Output. Pointer to the storage for the softmax smoothing/sharpening coefficient.
- **`dataType`**：Output. Data type for attention weights, sequence data inputs, and outputs.
- **`computePrec`**：Output. Pointer to the storage for the compute precision.
- **`mathType`**：Output. NVIDIA Tensor Core settings.
- **`attnDropoutDesc`**：Output. Descriptor of the dropout operation applied to the softmax output.
- **`postDropoutDesc`**：Output. Descriptor of the dropout operation applied to the multi-head attention output.
- **`qSize, kSize, vSize`**：Output. Q, K, and V embedding vector lengths.
- **`qProjSize, kProjSize, vProjSize`**：Output. Q, K, and V embedding vector lengths after input projections.
- **`oProjSize`**：Output. Pointer to store the output vector length after projection.
- **`qoMaxSeqLength`**：Output. Largest sequence length expected in sequence data descriptors related to Q, O, dQ, dO inputs and outputs.
- **`kvMaxSeqLength`**：Output. Largest sequence length expected in sequence data descriptors related to K, V, dK, dV inputs and outputs.
- **`maxBatchSize`**：Output. Largest batch size expected in the cudnnSeqDataDescriptor_t container.
- **`maxBeamSize`**：Output. Largest beam size expected in the cudnnSeqDataDescriptor_t container.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：Requested attention descriptor fields were retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.

### 7.2.15. cudnnGetMultiHeadAttnBuffers()

- cudnnMultiHeadAttnForward()
- cudnnMultiHeadAttnBackwardData()
- cudnnMultiHeadAttnBackwardWeights()
```c
cudnnStatus_t cudnnGetMultiHeadAttnBuffers(
	cudnnHandle_t handle,
	const cudnnAttnDescriptor_t attnDesc,
	size_t *weightSizeInBytes,
	size_t *workSpaceSizeInBytes,
	size_t *reserveSpaceSizeInBytes);
```

The user must allocate weight, work, and reserve space buffer sizes in the GPU memory using cudaMalloc() with the reported buffer sizes. The buffers can be also carved out from a larger chunk of allocated memory but the buffer addresses must be at least 16B aligned.

The work-space buffer is used for temporary storage. Its content can be discarded or modified after all GPU kernels launched by the corresponding API complete. The reserve-space buffer is used to transfer intermediate results from cudnnMultiHeadAttnForward() to cudnnMultiHeadAttnBackwardData(), and…

All multi-head attention weight and bias tensors are stored in a single weight buffer. For speed optimizations, the cuDNN API may change tensor layouts and their relative locations in the weight buffer based on the provided attention parameters. Use the cudnnGetMultiHeadAttnWeights() function to obt…

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. Pointer to a previously initialized attention descriptor.
- **`weightSizeInBytes`**：Output. Minimum buffer size required to store all multi-head attention trainable parameters.
- **`workSpaceSizeInBytes`**：Output. Minimum buffer size required to hold all temporary surfaces used by the forward and gradient multi-head attention API calls.
- **`reserveSpaceSizeInBytes`**：Output. Minimum buffer size required to store all intermediate data exchanged between forward and backward (gradient) multi-head attention functions. Set this parameter to NULL in…

#### Returns

- **`CUDNN_STATUS_ARCH_MISMATCH`**：The GPU device does not support the input data type.
- **`CUDNN_STATUS_SUCCESS`**：The requested buffer sizes were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.

### 7.2.16. cudnnGetMultiHeadAttnWeights()

```c
cudnnStatus_t cudnnGetMultiHeadAttnWeights(
    cudnnHandle_t handle,
    const cudnnAttnDescriptor_t attnDesc,
    cudnnMultiHeadAttnWeightKind_t wKind,
    size_t weightSizeInBytes,
    const void *weights,
    cudnnTensorDescriptor_t wDesc,
    void **wAddr);
```

Biases are used in the input and output projections when the CUDNN_ATTN_ENABLE_PROJ_BIASES flag is set in the attention descriptor. Refer to cudnnSetAttnDescriptor() for the description of flags to control projection biases.

When the corresponding weight or bias tensor does not exist, the function writes NULL to the storage location pointed by wAddr and returns zeros in the wDesc tensor descriptor. The return status of the cudnnGetMultiHeadAttnWeights() function is CUDNN_STATUS_SUCCESS in this case.

The cuDNN multiHeadAttention sample code demonstrates how to access multi-head attention weights. Although the buffer with weights and biases should be allocated in the GPU memory, the user can copy it to the host memory and invoke the cudnnGetMultiHeadAttnWeights() function with the host weights ad…

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously configured attention descriptor.
- **`wKind`**：Input. Enumerant type to specify which weight or bias tensor should be retrieved.
- **`weightSizeInBytes`**：Input. Buffer size that stores all multi-head attention weights and biases.
- **`weights`**：Input. Pointer to the weight buffer in the host or device memory.
- **`wDesc`**：Output. The descriptor specifying weight or bias tensor shape. For weights, the wDesc.dimA[] array has three elements: [nHeads, projected size, original size]. For biases, the wDes…
- **`wAddr`**：Output. Pointer to a location where the start address of the requested tensor should be written. When the corresponding projection is disabled, the address written to wAddr is NULL…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The weight tensor descriptor and the address of data in the device memory were successfully retrieved.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. For example, wKind did not have a valid value or weightSizeInBytes was too small.

### 7.2.17. cudnnGetRNNBackwardWeightsAlgorithmMaxCount()

### 7.2.18. cudnnGetRNNBiasMode()

```c
cudnnStatus_t cudnnGetRNNBiasMode(
   cudnnRNNDescriptor_t   rnnDesc,
   cudnnRNNBiasMode_t     *biasMode)
```

This function retrieves the RNN bias mode that was configured by cudnnSetRNNBiasMode(). The default value of biasMode in rnnDesc after cudnnCreateRNNDescriptor() is CUDNN_RNN_DOUBLE_BIAS.

#### Parameters

- **`rnnDesc`**：Input. A previously created RNN descriptor.
- **`*biasMode`**：Output. Pointer to where RNN bias mode should be saved.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Either the rnnDesc or *biasMode is NULL.
- **`CUDNN_STATUS_SUCCESS`**：The biasMode parameter was retrieved successfully.

### 7.2.19. cudnnGetRNNDataDescriptor()

```c
cudnnStatus_t cudnnGetRNNDataDescriptor(
    cudnnRNNDataDescriptor_t       RNNDataDesc,
    cudnnDataType_t                *dataType,
    cudnnRNNDataLayout_t           *layout,
    int                            *maxSeqLength,
    int                            *batchSize,
    int                            *vectorSize,
    int                            arrayLengthRequested,
    int                            seqLengthArray[],
    void                           *paddingFill);
```

#### Parameters

- **`RNNDataDesc`**：Input. A previously created and initialized RNN descriptor.
- **`dataType`**：Output. Pointer to the host memory location to store the datatype of the RNN data tensor.
- **`layout`**：Output. Pointer to the host memory location to store the memory layout of the RNN data tensor.
- **`maxSeqLength`**：Output. The maximum sequence length within this RNN data tensor, including the padding vectors.
- **`batchSize`**：Output. The number of sequences within the mini-batch.
- **`vectorSize`**：Output. The vector length (meaning, embedding size) of the input or output tensor at each time-step.
- **`arrayLengthRequested`**：Input. The number of elements that the user requested for seqLengthArray.
- **`seqLengthArray`**：Output. Pointer to the host memory location to store the integer array describing the length (meaning, number of time-steps) of each sequence. This is allowed to be a NULL pointer…
- **`paddingFill`**：Output. Pointer to the host memory location to store the user defined symbol. The symbol should be interpreted as the same data type as the RNN data tensor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The parameters are fetched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Any one of these have occurred: Any of RNNDataDesc, dataType, layout, maxSeqLength, batchSize, vectorSize, or paddingFill is NULL. seqLengthArray is NULL while arrayLengthRequested…

### 7.2.20. cudnnGetRNNDescriptor_v6()

```c
cudnnStatus_t cudnnGetRNNDescriptor_v6(
	cudnnHandle_t handle,
	cudnnRNNDescriptor_t rnnDesc,
	int *hiddenSize,
	int *numLayers,
    cudnnDropoutDescriptor_t *dropoutDesc,
	cudnnRNNInputMode_t *inputMode,
	cudnnDirectionMode_t *direction,
	cudnnRNNMode_t *cellMode,
	cudnnRNNAlgo_t *algo,
	cudnnDataType_t *mathPrec) {
```

This function retrieves RNN network parameters that were configured by cudnnSetRNNDescriptor_v6(). All pointers passed to the function should be not-NULL or CUDNN_STATUS_BAD_PARAM is reported. The function does not check the validity of retrieved parameters.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`hiddenSize`**：Output. Pointer to where the size of the hidden state should be stored (the same value is used in every RNN layer).
- **`numLayers`**：Output. Pointer to where the number of RNN layers should be stored.
- **`dropoutDesc`**：Output. Pointer to where the handle to a previously configured dropout descriptor should be stored.
- **`inputMode`**：Output. Pointer to where the mode of the first RNN layer should be saved.
- **`direction`**：Output. Pointer to where RNN unidirectional/bidirectional mode should be saved.
- **`mode`**：Output. Pointer to where RNN cell type should be saved.
- **`algo`**：Output. Pointer to where RNN algorithm type should be stored.
- **`mathPrec`**：Output. Pointer to where the math precision type should be stored.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one pointer passed to the function is NULL.

### 7.2.21. cudnnGetRNNDescriptor_v8()

```c
cudnnStatus_t cudnnGetRNNDescriptor_v8(
	cudnnRNNDescriptor_t rnnDesc,
	cudnnRNNAlgo_t *algo,
	cudnnRNNMode_t *cellMode,
	cudnnRNNBiasMode_t *biasMode,
	cudnnDirectionMode_t *dirMode,
	cudnnRNNInputMode_t *inputMode,
	cudnnDataType_t *dataType,
	cudnnDataType_t *mathPrec,
	cudnnMathType_t *mathType,
	int32_t *inputSize,
	int32_t *hiddenSize,
	int32_t *projSize,
	int32_t *numLayers,
    cudnnDropoutDescriptor_t *dropoutDesc,
	uint32_t *auxFlags);
```

#### Parameters

- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`algo`**：Output. Pointer to where RNN algorithm type should be stored.
- **`cellMode`**：Output. Pointer to where RNN cell type should be saved.
- **`biasMode`**：Output. Pointer to where RNN bias mode cudnnRNNBiasMode_t should be saved.
- **`dirMode`**：Output. Pointer to where RNN unidirectional/bidirectional mode should be saved.
- **`inputMode`**：Output. Pointer to where the mode of the first RNN layer should be saved.
- **`dataType`**：Output. Pointer to where the data type of RNN weights/biases should be stored.
- **`mathPrec`**：Output. Pointer to where the math precision type should be stored.
- **`mathType`**：Output. Pointer to where the preferred option for Tensor Cores are saved.
- **`inputSize`**：Output. Pointer to where the RNN input vector size is stored.
- **`hiddenSize`**：Output. Pointer to where the size of the hidden state should be stored (the same value is used in every RNN layer).
- **`projSize`**：Output. Pointer to where the LSTM cell output size after the recurrent projection is stored.
- **`numLayers`**：Output. Pointer to where the number of RNN layers should be stored.
- **`dropoutDesc`**：Output. Pointer to where the handle to a previously configured dropout descriptor should be stored.
- **`auxFlags`**：Output. Pointer to miscellaneous RNN options (flags) that do not require passing additional numerical values to configure.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc was NULL).
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The RNN descriptor was configured with the legacy cudnnSetRNNDescriptor_v6() call.

### 7.2.22. cudnnGetRNNForwardInferenceAlgorithmMaxCount()

### 7.2.23. cudnnGetRNNLinLayerBiasParams()

```c
cudnnStatus_t cudnnGetRNNLinLayerBiasParams(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       pseudoLayer,
    const cudnnTensorDescriptor_t   xDesc,
    const cudnnFilterDescriptor_t   wDesc,
    const void                     *w,
    const int                       linLayerID,
    cudnnFilterDescriptor_t         linLayerBiasDesc,
    void                           **linLayerBias)
```

This function is used to obtain a pointer and a descriptor of every RNN bias column vector in each pseudo-layer within the recurrent network defined by rnnDesc and its input width specified in xDesc.

The cudnnGetRNNLinLayerBiasParams() function returns the RNN bias vector size in two dimensions: rows and columns.

```c
filterDimA[0]=total_size, 
filterDimA[1]=1, 
filterDimA[2]=1
```

```c
filterDimA[0]=1, 
filterDimA[1]=rows, 
filterDimA[2]=1 (number of columns)
```

```c
filterDimA[0]=0, 
filterDimA[1]=0, and 
filterDimA[2]=2
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`pseudoLayer`**：Input. The pseudo-layer to query. In unidirectional RNNs, a pseudo-layer is the same as a physical layer (pseudoLayer=0 is the RNN input layer, pseudoLayer=1 is the first hidden la…
- **`xDesc`**：Input. A fully packed tensor descriptor describing the input to one recurrent iteration (to retrieve the RNN input width).
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`linLayerID`**：Input. Linear ID index of the weight matrix. If cellMode in rnnDesc was set to CUDNN_RNN_RELU or CUDNN_RNN_TANH: Value 0 references the weight matrix used in conjunction with the i…
- linLayerID1 and 5 correspond to the forget gate.
- linLayerID2 and 6 correspond to the new cell state calculations with a hyperbolic tangent.
- linLayerID3 and 7 correspond to the output gate.
- Values 0, 1, and 2 reference weight matrices used in conjunction with the input from the previous layer or input to the RNN model.
- Values 3, 4, and 5 reference weight matrices used in conjunction with the hidden state from the previous time step or the initial hidden state.
- linLayerID0 and 3 correspond to the reset gate.
- linLayerID1 and 4 references to the update gate.
- linLayerID2 and 5 correspond to the new hidden state calculations with a hyperbolic tangent.
- **`linLayerBiasDesc`**：Output. Handle to a previously created filter descriptor.
- **`linLayerBias`**：Output. Data pointer to GPU memory associated with the filter descriptor linLayerBiasDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the following arguments is NULL: handle, rnnDesc, xDesc, wDesc, linLayerBiasDesc, or linLayerBias. A data type mismatch was…
- **`CUDNN_STATUS_INVALID_VALUE`**：Some elements of the linLayerBias vector are outside the w buffer boundaries as specified by the wDesc descriptor.

### 7.2.24. cudnnGetRNNLinLayerMatrixParams()

```c
cudnnStatus_t cudnnGetRNNLinLayerMatrixParams(
cudnnHandle_t                   handle,
const cudnnRNNDescriptor_t      rnnDesc,
const int                       pseudoLayer,
const cudnnTensorDescriptor_t   xDesc,
const cudnnFilterDescriptor_t   wDesc,
const void                     *w,
const int                       linLayerID,
cudnnFilterDescriptor_t         linLayerMatDesc,
void                           **linLayerMat)
```

This function is used to obtain a pointer and a descriptor of every RNN weight matrix in each pseudo-layer within the recurrent network defined by rnnDesc and its input width specified in xDesc.

The cudnnGetRNNLinLayerMatrixParams() function returns the RNN matrix size in two dimensions: rows and columns. This allows the user to easily print and initialize RNN weight matrices. Elements in each weight matrix are arranged in the row-major order. Due to historical reasons, the minimum number o…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`pseudoLayer`**：Input. The pseudo-layer to query. In unidirectional RNNs, a pseudo-layer is the same as a physical layer (pseudoLayer=0 is the RNN input layer, pseudoLayer=1 is the first hidden la…
- **`xDesc`**：Input. A fully packed tensor descriptor describing the input to one recurrent iteration (to retrieve the RNN input width).
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`linLayerID`**：Input. The linear layer to obtain information about: If mode in rnnDesc was set to CUDNN_RNN_RELU or CUDNN_RNN_TANH: Value 0 references the bias applied to the input from the previ…
- Values and their associated gates: Values 0 and 4 reference the input gate. Values 1 and 5 reference the forget gate. Values 2 and 6 reference the new memory gate. Values 3 and 7 r…
- Values 0 and 4 reference the input gate.
- Values 1 and 5 reference the forget gate.
- Values 2 and 6 reference the new memory gate.
- Values 3 and 7 reference the output gate.
- If mode in rnnDesc was set to CUDNN_GRU: Values of 0, 1 and 2 reference bias applied to the input from the previous layer (relevant if biasMode in rnnDesc is CUDNN_RNN_SINGLE_INP_B…
- Values of 0, 1 and 2 reference bias applied to the input from the previous layer (relevant if biasMode in rnnDesc is CUDNN_RNN_SINGLE_INP_BIAS or CUDNN_RNN_DOUBLE_BIAS).
- Values of 3, 4 and 5 reference bias applied to the recurrent input (relevant if biasMode in rnnDesc is CUDNN_RNN_DOUBLE_BIAS or CUDNN_RNN_SINGLE_REC_BIAS).
- Values and their associated gates: Values 0 and 3 reference the reset gate. Values 1 and 4 reference the update gate. Values 2 and 5 reference the new memory gate.
- Values 0 and 3 reference the reset gate.
- Values 1 and 4 reference the update gate.
- Values 2 and 5 reference the new memory gate.
- **`linLayerMatDesc`**：Output. Handle to a previously created filter descriptor. When the weight matrix does not exist, the returned filer descriptor has all fields set to zero.
- **`linLayerMat`**：Output. Data pointer to GPU memory associated with the filter descriptor linLayerMatDesc. When the weight matrix does not exist, the returned pointer is NULL.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the following arguments is NULL: handle, rnnDesc, xDesc, wDesc, linLayerMatDesc, or linLayerMat. A data type mismatch was d…
- **`CUDNN_STATUS_INVALID_VALUE`**：Some elements of the linLayerMat vector are outside the w buffer boundaries as specified by the wDesc descriptor.

### 7.2.25. cudnnGetRNNMatrixMathType()

```c
cudnnStatus_t cudnnGetRNNMatrixMathType(
	cudnnRNNDescriptor_t rnnDesc,
	cudnnMathType_t *mType);
```

This function retrieves the preferred settings for NVIDIA Tensor Cores on NVIDIA Volta™ (SM 7.0) or higher GPUs. Refer to the cudnnMathType_t description for more details.

#### Parameters

- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`mType`**：Output. Address where the preferred Tensor Core settings should be stored.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The requested RNN descriptor field was retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc or mType was NULL).

### 7.2.26. cudnnGetRNNPaddingMode()

```c
cudnnStatus_t cudnnGetRNNPaddingMode(
    cudnnRNNDescriptor_t        rnnDesc,
    cudnnRNNPaddingMode_t       *paddingMode)
```

This function retrieves the RNN padding mode from the RNN descriptor.

#### Parameters

- **`rnnDesc`**：Input/Output. A previously created RNN descriptor.
- **`*paddingMode`**：Input. Pointer to the host memory where the RNN padding mode is saved.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN padding mode parameter was retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either the rnnDesc or *paddingMode is NULL.

### 7.2.27. cudnnGetRNNParamsSize()

```c
cudnnStatus_t cudnnGetRNNParamsSize(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const cudnnTensorDescriptor_t   xDesc,
    size_t                         *sizeInBytes,
    cudnnDataType_t                 dataType)
```

This function is used to query the amount of parameter space required to execute the RNN described by rnnDesc with input dimensions defined by xDesc.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`xDesc`**：Input. A fully packed tensor descriptor describing the input to one recurrent iteration.
- **`sizeInBytes`**：Output. Minimum amount of GPU memory needed as parameter space to be able to execute an RNN with the specified descriptor and input tensors.
- **`dataType`**：Input. The data type of the parameters.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. The descriptor xDesc is invalid. The descriptor xDesc is not fully packed. The combination of d…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the RNN descriptor and tensor descriptors is not supported.

### 7.2.28. cudnnGetRNNProjectionLayers()

```c
cudnnStatus_t cudnnGetRNNProjectionLayers(
    cudnnHandle_t           handle,
    cudnnRNNDescriptor_t    rnnDesc,
    int                     *recProjSize,
    int                     *outProjSize)
```

This function retrieves the current RNN projection parameters. By default, the projection feature is disabled so invoking this function will yield recProjSize equal to hiddenSize and outProjSize set to zero. The cudnnSetRNNProjectionLayers() method enables the RNN projection.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`recProjSize`**：Output. Pointer where the recurrent projection size should be stored.
- **`outProjSize`**：Output. Pointer where the output projection size should be stored.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN projection parameters were retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：A NULL pointer was passed to the function.

### 7.2.29. cudnnGetRNNTempSpaceSizes()

```c
cudnnStatus_t cudnnGetRNNTempSpaceSizes(
	cudnnHandle_t handle,
	cudnnRNNDescriptor_t rnnDesc,
	cudnnForwardMode_t fMode,
    cudnnRNNDataDescriptor_t xDesc,
	size_t *workSpaceSize,
	size_t *reserveSpaceSize);
```

The user can assign NULL to workSpaceSize or reserveSpaceSize pointers when the corresponding value is not needed.

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`fMode`**：Input. Specifies whether temporary buffers are used in inference or training modes. The reserve-space buffer is not used during inference. Therefore, the returned size of the reser…
- **`xDesc`**：Input. A single RNN data descriptor that specifies current RNN data dimensions: maxSeqLength and batchSize.
- **`workSpaceSize`**：Output. Minimum amount of GPU memory in bytes needed as a workspace buffer. The workspace buffer is not used to pass intermediate results between APIs but as a temporary read/write…
- **`reserveSpaceSize`**：Output. Minimum amount of GPU memory in bytes needed as the reserve-space buffer. The reserve space buffer is used to pass intermediate results from cudnnRNNForward() to RNN Backwa…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN temporary buffer sizes were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was detected.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An incompatible or unsupported combination of input arguments was detected.

### 7.2.30. cudnnGetRNNTrainingReserveSize()

```c
cudnnStatus_t cudnnGetRNNTrainingReserveSize(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *xDesc,
    size_t                         *sizeInBytes)
```

This function is used to query the amount of reserved space required for training the RNN described by rnnDesc with input dimensions defined by xDesc. The same reserved space buffer must be passed to cudnnRNNForwardTraining(), cudnnRNNBackwardData(), and cudnnRNNBackwardWeights(). Each of these call…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. The value of this seqLength must not exceed the value that was used in the cudnnGetRNNWorkspaceSize() function for querying the workspac…
- **`xDesc`**：Input. An array of tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors may decrease…
- **`sizeInBytes`**：Output. Minimum amount of GPU memory needed as reserve space to be able to train an RNN with the specified descriptor and input tensors.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors in xDesc is invalid. The descriptors in xDesc have inconsistent…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The data types in tensors described by xDesc are not supported.

### 7.2.31. cudnnGetRNNWeightParams()

```c
cudnnStatus_t cudnnGetRNNWeightParams(
	cudnnHandle_t handle,
	cudnnRNNDescriptor_t rnnDesc,
	int32_t pseudoLayer,
	size_t weightSpaceSize,
	const void *weightSpace,
	int32_t linLayerID,
    cudnnTensorDescriptor_t mDesc,
	void **mAddr,
    cudnnTensorDescriptor_t bDesc,
	void **bAddr);
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`pseudoLayer`**：Input. The pseudo-layer to query. In unidirectional RNNs, a pseudo-layer is the same as a physical layer (pseudoLayer=0 is the RNN input layer, pseudoLayer=1 is the first hidden la…
- **`weightSpaceSize`**：Input. Size of the weight space buffer in bytes.
- **`weightSpace`**：Input. Pointer to the weight space buffer.
- **`linLayerID`**：Input. Weight matrix or bias vector linear ID index. If cellMode in rnnDesc was set to CUDNN_RNN_RELU or CUDNN_RNN_TANH: Value 0 references the weight matrix or bias vector used in…
- linLayerID1 and 5 correspond to the forget gate.
- linLayerID2 and 6 correspond to the new cell state calculations with hyperbolic tangent.
- linLayerID3 and 7 correspond to the output gate.
- Values 0, 1 and 2 reference weight matrices or bias vectors used in conjunction with the input from the previous layer or input to the RNN model.
- Values 3, 4 and 5 reference weight matrices or bias vectors used in conjunction with the hidden state from the previous time step or the initial hidden state.
- linLayerID0 and 3 correspond to the reset gate.
- linLayerID1 and 4 reference to the update gate.
- linLayerID2 and 5 correspond to the new hidden state calculations with hyperbolic tangent.
- **`mDesc`**：Output. Handle to a previously created tensor descriptor. The shape of the corresponding weight matrix is returned in this descriptor in the following format: dimA[3] = {1, rows, c…
- **`mAddr`**：Output. Pointer to the beginning of the weight matrix within the weight space buffer. When the weight matrix does not exist, the returned address is NULL.
- **`bDesc`**：Output. Handle to a previously created tensor descriptor. The shape of the corresponding bias vector is returned in this descriptor in the following format: dimA[3] = {1, rows, 1}.…
- **`bAddr`**：Output. Pointer to the beginning of the bias vector within the weight space buffer. When the bias vector does not exist, the returned address is NULL.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was completed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. For example, the value of pseudoLayer is out of range or linLayerID is negative or larger than 8.
- **`CUDNN_STATUS_INVALID_VALUE`**：Some weight/bias elements are outside the weight space buffer boundaries.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The RNN descriptor was configured with the legacy cudnnSetRNNDescriptor_v6() call.

### 7.2.32. cudnnGetRNNWeightSpaceSize()

```c
cudnnStatus_t cudnnGetRNNWeightSpaceSize(
	cudnnHandle_t handle,
	cudnnRNNDescriptor_t rnnDesc,
	size_t *weightSpaceSize);
```

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`weightSpaceSize`**：Output. Minimum size in bytes of GPU memory needed for all RNN trainable parameters.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. For example, any input argument was NULL.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The RNN descriptor was configured with the legacy cudnnSetRNNDescriptor_v6() call.

### 7.2.33. cudnnGetRNNWorkspaceSize()

```c
cudnnStatus_t cudnnGetRNNWorkspaceSize(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const int                       seqLength,
    const cudnnTensorDescriptor_t  *xDesc,
    size_t                         *sizeInBytes)
```

This function is used to query the amount of work space required to execute the RNN described by rnnDesc with input dimensions defined by xDesc.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`seqLength`**：Input. Number of iterations to unroll over. Workspace that is allocated, based on the size that this function provides, cannot be used for sequences longer than seqLength.
- **`xDesc`**：Input. An array of tensor descriptors describing the input to each recurrent iteration (one descriptor per iteration). The first dimension (batch size) of the tensors may decrease…
- **`sizeInBytes`**：Output. Minimum amount of GPU memory needed as workspace to be able to execute an RNN with the specified descriptor and input tensors.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors in xDesc is invalid. The descriptors in xDesc have inconsistent…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The data types in tensors described by xDesc are not supported.

### 7.2.34. cudnnGetSeqDataDescriptor()

```c
cudnnStatus_t cudnnGetSeqDataDescriptor(
	const cudnnSeqDataDescriptor_t seqDataDesc,
	cudnnDataType_t *dataType,
	int *nbDims,
	int nbDimsRequested,
	int dimA[],
	cudnnSeqDataAxis_t axes[],
	size_t *seqLengthArraySize,
	size_t seqLengthSizeRequested,
	int seqLengthArray[],
	void *paddingFill);
```

```c
// Array holding sequence data strides.
size_t strA[CUDNN_SEQDATA_DIM_COUNT] = {0};
 
// Compute strides from dimension and order arrays.
size_t stride = 1;
for (int i = nbDims - 1; i >= 0; i--) {
	int j = int(axes[i]);
	if (unsigned(j) < CUDNN_SEQDATA_DIM_COUNT-1 && strA[j] == 0) {
   	strA[j] = stride;
   	stride *= dimA[j];
	} else {
	    fprintf(stderr, "ERROR: invalid axes[%d]=%d\n\n", i, j);
    	abort();
	}
}
```

```c
// Using four indices (batch, beam, time, vect) with ranges already checked.
size_t base = strA[CUDNN_SEQDATA_BATCH_DIM] * batch
	        + strA[CUDNN_SEQDATA_BEAM_DIM]  * beam
       	 + strA[CUDNN_SEQDATA_TIME_DIM]  * time;
val = seqDataPtr[base + vect];
```

The above code assumes that all four indices (batch, beam, time, vect) are less than the corresponding value in the dimA[] array. The sample code also omits the strA[CUDNN_SEQDATA_VECT_DIM] stride because its value is always 1, meaning, elements of one vector occupy a contiguous block of memory.

#### Parameters

- **`seqDataDesc`**：Input. Sequence data descriptor.
- **`dataType`**：Output. Data type used in the sequence data buffer.
- **`nbDims`**：Output. The number of active dimensions in the dimA[] and axes[] arrays.
- **`nbDimsRequested`**：Input. The maximum number of consecutive elements that can be written to dimA[] and axes[] arrays starting from index zero. The recommended value for this argument is CUDNN_SEQDATA…
- **`dimA[]`**：Output. Integer array holding sequence data dimensions.
- **`axes[]`**：Output. Array of cudnnSeqDataAxis_t that defines the layout of sequence data in memory.
- **`seqLengthArraySize`**：Output. The number of required elements in seqLengthArray[] to save all sequence lengths.
- **`seqLengthSizeRequested`**：Input. The maximum number of consecutive elements that can be written to the seqLengthArray[] array starting from index zero.
- **`seqLengthArray[]`**：Output. Integer array holding sequence lengths.
- **`paddingFill`**：Output. Pointer to a storage location of dataType with the fill value that should be written to all padding vectors. Use NULL when an explicit initialization of output padding vect…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：Requested sequence data descriptor fields were retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.

### 7.2.35. cudnnMultiHeadAttnForward()

```c
cudnnStatus_t cudnnMultiHeadAttnForward(
	cudnnHandle_t handle,
	const cudnnAttnDescriptor_t attnDesc,
	int currIdx,
	const int loWinIdx[],
	const int hiWinIdx[],
	const int devSeqLengthsQO[],
	const int devSeqLengthsKV[],
	const cudnnSeqDataDescriptor_t qDesc,
	const void *queries,
	const void *residuals,
	const cudnnSeqDataDescriptor_t kDesc,
	const void *keys,
	const cudnnSeqDataDescriptor_t vDesc,
	const void *values,
	const cudnnSeqDataDescriptor_t oDesc,
       void *out,
	size_t weightSizeInBytes,
	const void *weights,
	size_t workSpaceSizeInBytes,
	void *workSpace,
	size_t reserveSpaceSizeInBytes,
	void *reserveSpace);
```

In the inference mode, the currIdx specifies the time-step or sequence index of the embedding vectors to be processed. In this mode, the user can perform one iteration for time-step zero (currIdx=0), then update Q, K, V vectors and the attention window, and execute the next step (currIdx=1). The ite…

When all Q time-steps are available (for example, in the training mode or in the inference mode on the encoder side in self-attention),the user can assign a negative value to currIdx and the cudnnMultiHeadAttnForward() API will automatically sweep through all Q time-steps.

```c
currIdx=0: loWinIdx[0]=0; hiWinIdx[0]=0;  // initial time-step, no attention window
currIdx=1: loWinIdx[1]=0; hiWinIdx[1]=1;  // attention window spans one vector
currIdx=2: loWinIdx[2]=0; hiWinIdx[2]=2;  // attention window spans two vectors
(...)
```

When currIdx is negative in cudnnMultiHeadAttnForward(), the loWinIdx[] and hiWinIdx[] arrays must be fully initialized for all time-steps. When cudnnMultiHeadAttnForward() is invoked with currIdx=0, currIdx=1, currIdx=2, etc., then the user can update loWinIdx[currIdx] and hiWinIdx[currIdx] element…

```c
currIdx=0: loWinIdx[0]=0; hiWinIdx[0]=maxSeqLenK;
currIdx=1: loWinIdx[1]=0; hiWinIdx[1]=maxSeqLenK;
currIdx=2: loWinIdx[2]=0; hiWinIdx[2]=maxSeqLenK;
(...)
```

devSeqLengthsQO[] and devSeqLengthsKV[] are pointers to device (not host) arrays with Q, O, and K, V sequence lengths. Note that the same information is also passed in the corresponding descriptors of type cudnnSeqDataDescriptor_t on the host side. The need for extra device arrays comes from the asy…

To reduce the cudnnMultiHeadAttnForward() API overhead, devSeqLengthsQO[] and devSeqLengthsKV[] device arrays are not validated to contain the same settings as seqLengthArray[] in the sequence data descriptors.

Sequence lengths in the kDesc and vDesc descriptors should be the same. Similarly, sequence lengths in the qDesc and oDesc descriptors should match. The user can define six different data layouts in the qDesc, kDesc, vDesc and oDesc descriptors. Refer to the cudnnSetSeqDataDescriptor() function for…

Queries and residuals share the same qDesc descriptor in cudnnMultiHeadAttnForward(). When residual connections are disabled, the residuals pointer should be NULL. When residual connections are enabled, the vector length in qDesc should match the vector length specified in the oDesc descriptor, so t…

The queries, keys, and values pointers are not allowed to be NULL, even when K and V are the same inputs or Q, K, V are the same inputs.

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`currIdx`**：Input. Time-step in queries to process. When the currIdx argument is negative, all Q time-steps are processed. When currIdx is zero or positive, the forward response is computed fo…
- **`loWinIdx[], hiWinIdx[]`**：Input. Two host integer arrays specifying the start and end indices of the attention window for each Q time-step. The start index in K, V sets is inclusive, and the end index is ex…
- **`devSeqLengthsQO[]`**：Input. Device array specifying sequence lengths of query, residual, and output sequence data.
- **`devSeqLengthsKV[]`**：Input. Device array specifying sequence lengths of key and value input data.
- **`qDesc`**：Input. Descriptor for the query and residual sequence data.
- **`queries`**：Input. Pointer to queries data in the device memory.
- **`residuals`**：Input. Pointer to residual data in device memory. Set this argument to NULL if no residual connections are required.
- **`kDesc`**：Input. Descriptor for the keys sequence data.
- **`keys`**：Input. Pointer to keys data in device memory.
- **`vDesc`**：Input. Descriptor for the values sequence data.
- **`values`**：Input. Pointer to values data in device memory.
- **`oDesc`**：Input. Descriptor for the multi-head attention output sequence data.
- **`out`**：Output. Pointer to device memory where the output response should be written.
- **`weightSizeInBytes`**：Input. Size of the weight buffer in bytes where all multi-head attention trainable parameters are stored.
- **`weights`**：Input. Pointer to the weight buffer in device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the work-space buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Pointer to the work-space buffer in device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls. This parameter should be zero in the inference mode and n…
- **`reserveSpace`**：Input/Output. Pointer to the reserve-space buffer in device memory. This argument should be NULL in inference mode and non-NULL in the training mode.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. Some examples include: a required input pointer was NULL currIdx was out of bound the descriptor value for attention, que…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Insufficient amount of shared memory to launch a GPU kernel.

### 7.2.36. cudnnRNNForward()

```c
cudnnStatus_t cudnnRNNForward(
    cudnnHandle_t handle,
    cudnnRNNDescriptor_t rnnDesc,
    cudnnForwardMode_t fwdMode,
    const int32_t devSeqLengths[],
    cudnnRNNDataDescriptor_t xDesc,
    const void *x,
    cudnnRNNDataDescriptor_t yDesc,
    void *y,
    cudnnTensorDescriptor_t hDesc,
    const void *hx,
    void *hy,
    cudnnTensorDescriptor_t cDesc,
    const void *cx,
    void *cy,
    size_t weightSpaceSize,
    const void *weightSpace,
    size_t workSpaceSize,
    void *workSpace,
    size_t reserveSpaceSize,
    void *reserveSpace);
```

The next figure depicts data flow when the RNN model is bidirectional. In this mode each RNN physical layer consists of two consecutive pseudo-layers, each with its own weights, biases, the initial hidden state hx, and for LSTM, also the initial cell state cx. Even pseudo-layers 0, 2, 4 process inpu…

When the fwdMode parameter is set to CUDNN_FWD_MODE_TRAINING, the cudnnRNNForward() function stores intermediate data required to compute first order derivatives in the reserve space buffer. Work and reserve space buffer sizes should be computed by the cudnnGetRNNTempSpaceSizes() function with the s…

The same layout type must be specified in xDesc and yDesc descriptors. The same sequence lengths must be configured in xDesc, yDesc and in the device array devSeqLengths. Starting in cuDNN 8.9.1, the devSeqLengths parameter is no longer required and can be set to NULL. The variable sequence length a…

The cudnnRNNForward() function does not verify that sequence lengths stored in devSeqLengths in GPU memory are the same as in xDesc and yDesc descriptors in CPU memory. Sequence length arrays from xDesc and yDesc descriptors are checked for consistency, however.

#### Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`fwdMode`**：Input. Specifies inference or training mode (CUDNN_FWD_MODE_INFERENCE and CUDNN_FWD_MODE_TRAINING). In the training mode, additional data is stored in the reserve space buffer. Thi…
- **`devSeqLengths`**：Input. A copy of seqLengthArray from xDesc or yDesc RNN data descriptor. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, possi…
- **`xDesc`**：Input. A previously initialized descriptor corresponding to the RNN model primary input. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray must match that of yDesc.…
- **`x`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor xDesc. The vectors are expected to be arranged in memory according to the layout specified by xDesc. T…
- **`yDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray must match that of xDesc. The parameter vectorSize depends on…
- **`y`**：Output. Data pointer to the GPU memory associated with the RNN data descriptor yDesc. The vectors are expected to be laid out in memory according to the layout specified by yDesc.…
- **`hDesc`**：Input. A tensor descriptor describing the initial or final hidden state of RNN. Hidden state data are fully packed. The first dimension of the tensor depends on the dirMode argumen…
- **`hx`**：Input. Pointer to the GPU buffer with the RNN initial hidden state. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is passed, the initial hidden st…
- **`hy`**：Output. Pointer to the GPU buffer where the final RNN hidden state should be stored. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is passed, the…
- **`cDesc`**：Input. For LSTM networks only. A tensor descriptor describing the initial or final cell state for LSTM networks only. Cell state data are fully packed. The first dimension of the t…
- **`cx`**：Input. For LSTM networks only. Pointer to the GPU buffer with the initial LSTM state data. Data dimensions are described by the cDesc tensor descriptor. If a NULL pointer is passed…
- **`cy`**：Output. For LSTM networks only. Pointer to the GPU buffer where final LSTM state data should be stored. Data dimensions are described by the cDesc tensor descriptor. If a NULL poin…
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight-space buffer.
- **`weightSpace`**：Input. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is specified CUDNN_…
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. For example: some input descriptors are NULL at least one of the settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descr…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory.

### 7.2.37. cudnnRNNForwardInference()

```c
cudnnStatus_t cudnnRNNForwardInference(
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
    const cudnnTensorDescriptor_t   *yDesc,
    void                           *y,
    const cudnnTensorDescriptor_t   hyDesc,
    void                           *hy,
    const cudnnTensorDescriptor_t   cyDesc,
    void                           *cy,
    void                           *workspace,
    size_t                          workSpaceSizeInBytes)
```

This routine executes the recurrent neural network described by rnnDesc with inputs x, hx, and cx, weights w and outputs y, hy, and cy. workspace is required for intermediate storage. This function does not store intermediate data required for training; cudnnRNNForwardTraining() should be used for t…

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
- **`y`**：Output. Data pointer to GPU memory associated with the output tensor descriptor yDesc. The data are expected to be packed contiguously with the first element of iteration n+1 follo…
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDesc…
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize rn…
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors hxDesc, cxDesc, wDesc, hyDesc, cyDesc or one of the descriptors…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 7.2.38. cudnnRNNForwardInferenceEx()

```c
cudnnStatus_t cudnnRNNForwardInferenceEx(
    cudnnHandle_t                   handle,
    const cudnnRNNDescriptor_t      rnnDesc,
    const cudnnRNNDataDescriptor_t  xDesc,
    const void                      *x,
    const cudnnTensorDescriptor_t   hxDesc,
    const void                      *hx,
    const cudnnTensorDescriptor_t   cxDesc,
    const void                      *cx,
    const cudnnFilterDescriptor_t   wDesc,
    const void                      *w,
    const cudnnRNNDataDescriptor_t  yDesc,
    void                            *y,
    const cudnnTensorDescriptor_t   hyDesc,
    void                            *hy,
    const cudnnTensorDescriptor_t   cyDesc,
    void                            *cy,
    const cudnnRNNDataDescriptor_t  kDesc,
    const void                      *keys,
    const cudnnRNNDataDescriptor_t  cDesc,
    void                            *cAttn,
    const cudnnRNNDataDescriptor_t  iDesc,
    void                            *iAttn,
    const cudnnRNNDataDescriptor_t  qDesc,
    void                            *queries,
    void                            *workSpace,
    size_t                          workSpaceSizeInBytes)
```

This routine is the extended version of the cudnnRNNForwardInference() function. The cudnnRNNForwardTrainingEx() function allows the user to use an unpacked (padded) layout for input x and output y. In the unpacked layout, each sequence in the mini-batch is considered to be of fixed length, specifie…

With an unpacked layout, both sequence major (meaning, time major) and batch major are supported. For backward compatibility, the packed sequence major layout is supported. However, similar to the non-extended function cudnnRNNForwardInference(), the sequences in the mini-batch need to be sorted in…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`xDesc`**：Input. A previously initialized RNN Data descriptor. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray need to match that of yDesc.
- **`x`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor xDesc. The vectors are expected to be laid out in memory according to the layout specified by xDesc. T…
- **`hxDesc`**：Input. A fully packed tensor descriptor describing the initial hidden state of the RNN. The first dimension of the tensor depends on the direction argument used to initialize rnnDe…
- **`hx`**：Input. Data pointer to GPU memory associated with the tensor descriptor hxDesc. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`cxDesc`**：Input. A fully packed tensor descriptor describing the initial cell state for LSTM networks. The first dimension of the tensor depends on the direction argument used to initialize…
- **`cx`**：Input. Data pointer to GPU memory associated with the tensor descriptor cxDesc. If a NULL pointer is passed, the initial cell state of the network will be initialized to zero.
- **`wDesc`**：Input. Handle to a previously initialized filter descriptor describing the weights for the RNN.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`yDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength , batchSize, and seqLengthArray must match that of dyDesc and dxDesc. The parameter vectorSi…
- **`y`**：Output. Data pointer to the GPU memory associated with the RNN data descriptor yDesc. The vectors are expected to be laid out in memory according to the layout specified by yDesc.…
- **`hyDesc`**：Input. A fully packed tensor descriptor describing the final hidden state of the RNN. The descriptor must be set exactly the same way as hxDesc.
- **`hy`**：Output. Data pointer to GPU memory associated with the tensor descriptor hyDesc. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cyDesc`**：Input. A fully packed tensor descriptor describing the final cell state for LSTM networks. The descriptor must be set exactly the same way as cxDesc.
- **`cy`**：Output. Data pointer to GPU memory associated with the tensor descriptor cyDesc. If a NULL pointer is passed, the final cell state of the network will not be saved.
- **`kDesc`**：Reserved. User may pass in NULL.
- **`keys`**：Reserved. Users may pass in NULL.
- **`cDesc`**：Reserved. Users may pass in NULL.
- **`cAttn`**：Reserved. Users may pass in NULL.
- **`iDesc`**：Reserved. Users may pass in NULL.
- **`iAttn`**：Reserved. Users may pass in NULL.
- **`qDesc`**：Reserved. Users may pass in NULL.
- **`queries`**：Reserved. Users may pass in NULL.
- **`workspace`**：Input. Data pointer to GPU memory to be used as a workspace for this call.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workspace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: Variable sequence length input is passed in while CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is used. CUDNN_R…
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The descriptor rnnDesc is invalid. At least one of the descriptors in xDesc, yDesc, hxDesc, cxDesc, wDesc, hyDesc, or cyDesc is in…
- **`CUDNN_STATUS_INVALID_VALUE`**：cudnnSetPersistentRNNPlan() was not called prior to the current function when CUDNN_RNN_ALGO_PERSIST_DYNAMIC was selected in the RNN descriptor.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate memory.

### 7.2.39. cudnnRNNGetClip()

```c
cudnnStatus_t cudnnRNNGetClip(
    cudnnHandle_t               handle,
    cudnnRNNDescriptor_t        rnnDesc,
    cudnnRNNClipMode_t          *clipMode,
    cudnnNanPropagation_t       *clipNanOpt,
    double                      *lclip,
    double                      *rclip);
```

Retrieves the current LSTM cell clipping parameters, and stores them in the arguments provided.

#### Parameters

- **`*clipMode`**：Output. Pointer to the location where the retrieved clipMode is stored. The clipMode can be CUDNN_RNN_CLIP_NONE in which case no LSTM cell state clipping is being performed; or CUD…
- **`*lclip, *rclip`**：Output. Pointers to the location where the retrieved LSTM cell clipping range [lclip, rclip] is stored.
- **`*clipNanOpt`**：Output. Pointer to the location where the retrieved clipNanOpt is stored.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If any of the pointer arguments provided are NULL.

### 7.2.40. cudnnRNNGetClip_v8()

```c
cudnnStatus_t cudnnRNNGetClip_v8(
	cudnnRNNDescriptor_t rnnDesc,
	cudnnRNNClipMode_t *clipMode,
	cudnnNanPropagation_t *clipNanOpt,
	double *lclip,
	double *rclip);
```

#### Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Output. Pointer to the location where the retrieved cudnnRNNClipMode_t value is stored. The clipMode can be CUDNN_RNN_CLIP_NONE in which case no LSTM cell state clipping is being p…
- **`clipNanOpt`**：Output. Pointer to the location where the retrieved cudnnNanPropagation_t value is stored.
- **`lclip, rclip`**：Output. Pointers to the location where the retrieved LSTM cell clipping range [lclip, rclip] is stored.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：LSTM clipping parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc was NULL).

### 7.2.41. cudnnRNNSetClip()

```c
cudnnStatus_t cudnnRNNSetClip(
    cudnnHandle_t               handle,
    cudnnRNNDescriptor_t        rnnDesc,
    cudnnRNNClipMode_t          clipMode,
    cudnnNanPropagation_t       clipNanOpt,
    double                      lclip,
    double                      rclip);
```

Sets the LSTM cell clipping mode. The LSTM clipping is disabled by default. When enabled, clipping is applied to all layers. This cudnnRNNSetClip() function may be called multiple times.

#### Parameters

- **`clipMode`**：Input. Enables or disables the LSTM cell clipping. When clipMode is set to CUDNN_RNN_CLIP_NONE no LSTM cell state clipping is performed. When clipMode is CUDNN_RNN_CLIP_MINMAX the…
- **`lclip, rclip`**：Input. The range [lclip, rclip] to which the LSTM cell clipping should be set.
- **`clipNanOpt`**：Input. When set to CUDNN_PROPAGATE_NAN (see the description for cudnnNanPropagation_t), NaN is propagated from the LSTM cell, or it can be set to one of the clipping range boundary…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Returns this value if lclip > rclip; or if either lclip or rclip is NaN.

### 7.2.42. cudnnRNNSetClip_v8()

```c
cudnnStatus_t cudnnRNNSetClip_v8(
	cudnnRNNDescriptor_t rnnDesc,
	cudnnRNNClipMode_t clipMode,
	cudnnNanPropagation_t clipNanOpt,
	double lclip,
	double rclip);
```

#### Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Input. Enables or disables the LSTM cell clipping. When clipMode is set to CUDNN_RNN_CLIP_NONE no LSTM cell state clipping is performed. When clipMode is CUDNN_RNN_CLIP_MINMAX the…
- **`clipNanOpt`**：Input. When set to CUDNN_PROPAGATE_NAN (see the description for cudnnNanPropagation_t), NaN is propagated from the LSTM cell, or it can be set to one of the clipping range boundary…
- **`lclip, rclip`**：Input. The range [lclip, rclip] to which the LSTM cell clipping should be set.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function completed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found, for example: rnnDesc was NULL lclip > rclip either lclip or rclip is NaN

### 7.2.43. cudnnSetAttnDescriptor()

```c
cudnnStatus_t cudnnSetAttnDescriptor(
	cudnnAttnDescriptor_t attnDesc,
	unsigned attnMode,
	int nHeads,
	double smScaler,
	cudnnDataType_t dataType,
	cudnnDataType_t computePrec,
	cudnnMathType_t mathType,
	cudnnDropoutDescriptor_t attnDropoutDesc,
	cudnnDropoutDescriptor_t postDropoutDesc,
	int qSize,
	int kSize,
	int vSize,
	int qProjSize,
	int kProjSize,
	int vProjSize,
	int oProjSize,
	int qoMaxSeqLength,
	int kvMaxSeqLength,
	int maxBatchSize,
	int maxBeamSize);
```

Input sequence data descriptors in cudnnMultiHeadAttnForward(), cudnnMultiHeadAttnBackwardData() and cudnnMultiHeadAttnBackwardWeights() functions are checked against the configuration parameters stored in the attention descriptor. Some parameters must match exactly while max arguments such as maxBa…

The multi-head attention model can be described by the following equations:

h i = W V , i V softmax smScaler K T W K , i T W Q , i q ,   for   i   = 0   ...   nHeads - 1

MultiHeadAttn q , K , V , W Q , W K , W V , W O = ∑ i = 0 nHeads - 1 W O , i h i

- nHeads is the number of independent attention heads that evaluate h i vectors.
- q is a primary input, a single query column vector.
- K , V are two matrices of key and value column vectors.
For simplicity, the above equations are presented using a single embedding vector q but the cuDNN API can handle multiple q candidates in the beam search scheme, process q vectors from multiple sequences bundled into a batch, or automatically iterate through all embedding vectors (time-steps) of a s…

In some publications, W O , i matrices are combined into one output projection matrix and h i vectors are merged explicitly into a single vector. This is an equivalent notation. In the cuDNN library, W O , i matrices are conceptually treated the same way as W Q , i , W K , i or W V , i input project…

Weight matrices W Q , i , W K , i , W V , i and W O , i play similar roles, adjusting vector lengths in q , K , V inputs and in the multi-head attention final output. The user can disable any or all projections by setting qProjSize , kProjSize , vProjSize or oProjSize arguments to zero.

Embedding vector sizes in q , K , V and the vector lengths after projections need to be selected in such a way that matrix multiplications described above are feasible. Otherwise, CUDNN_STATUS_BAD_PARAM is returned by the cudnnSetAttnDescriptor() function. All four weight matrices are used when it i…

- W Q , i - size qProjSize   x   qSize ,   i = O   ..   nHeads - 1
- W K , i - size kProjSize   x   kSize ,   i = 0   ..   nHeads - 1 ,   kProjSize = qProjSize
- W V , i - size vProjSize   x   vSize ,   i = 0   ..   nHeads - 1
- W O , i - size oProjSize   x   vProjSize   >   0   ?   vProjSize   :   vSize ,   i = 0   ..   nHeads - 1
When the output projection is disabled oProjSize = 0 , the output vector length is nHead s  *   vProjSize   >   0   ?   vProjSize   :   vSize , meaning, the output is a concatenation of all h i vectors. In the alternative interpretation, a concatenated matrix W O = W O , 0 ,   W O , 1 ,   W O , 2 ,…

Softmax is a normalized, exponential vector function that takes and outputs vectors of the same size. The multi-head attention API utilizes softmax of the CUDNN_SOFTMAX_ACCURATE type to reduce the likelihood of the floating-point overflow.

The smScaler parameter is the softmax sharpening/smoothing coefficient. When smScaler=1.0, softmax uses the natural exponential function exp(x) or 2.7183*. When smScaler<1.0, for example smScaler=0.2, the function used by the softmax block will not grow as fast because exp(0.2*x) ≈ 1.2214*.

The smScaler parameter can be adjusted to process larger ranges of values fed to softmax. When the range is too large (or smScaler is not sufficiently small for the given range), the output vector of the softmax block becomes categorical, meaning, one vector element is close to 1.0 and other outputs…

The qoMaxSeqLength, kvMaxSeqLength, maxBatchSize, and maxBeamSize arguments declare the maximum sequence lengths, maximum batch size, and maximum beam size respectively, in the cudnnSeqDataDescriptor_t containers. The actual dimensions supplied to forward and backward (gradient) API functions should…

The attnMode argument is treated as a binary mask where various on/off options are set. These options can affect the internal buffer sizes, enforce certain argument checks, select optimized code execution paths, or enable attention variants that do not require additional numerical arguments. An exam…

#### Parameters

- **`attnDesc`**：Output. Attention descriptor to be configured.
- **`attnMode`**：Input. Enables various attention options that do not require additional numerical values. See the table below for the list of supported flags. The user should assign a preferred se…
- **`nHeads`**：Input. Number of attention heads.
- **`smScaler`**：Input. Softmax smoothing (1.0 >= smScaler >= 0.0) or sharpening (smScaler > 1.0) coefficient. Negative values are not accepted.
- **`dataType`**：Input. Data type used to represent attention inputs, attention weights and attention outputs.
- **`computePrec`**：Input. Compute precision.
- **`mathType`**：Input. NVIDIA Tensor Core settings.
- **`attnDropoutDesc`**：Input. Descriptor of the dropout operation applied to the softmax output. See the table below for a list of unsupported features.
- **`postDropoutDesc`**：Input. Descriptor of the dropout operation applied to the multi-head attention output, just before the point where residual connections are added. See the table below for a list of…
- **`qSize, kSize, vSize`**：Input. Q , K , V embedding vector lengths.
- **`qProjSize, kProjSize, vProjSize`**：Input. Q , K , V embedding vector lengths after input projections. Use zero to disable the corresponding projection.
- **`oProjSize`**：Input. The h i vector length after the output projection. Use zero to disable this projection.
- **`qoMaxSeqLength`**：Input. Largest sequence length expected in sequence data descriptors related to Q , O , dQ and dO inputs and outputs.
- **`kvMaxSeqLength`**：Input. Largest sequence length expected in sequence data descriptors related to K , V , dK and dV inputs and outputs.
- **`maxBatchSize`**：Input. Largest batch size expected in any cudnnSeqDataDescriptor_t container.
- **`maxBeamSize`**：Input. Largest beam size expected in any cudnnSeqDataDescriptor_t container.

#### Supported attnMode flags

- **`CUDNN_ATTN_QUERYMAP_ALL_TO_ONE`**：Forward declaration of mapping between Q and K , V vectors when the beam size is greater than one in the Q input. Multiple Q vectors from the same beam bundle map to the same K , V…
- **`CUDNN_ATTN_QUERYMAP_ONE_TO_ONE`**：Forward declaration of mapping between Q and K , V vectors when the beam size is greater than one in the Q input. Multiple Q vectors from the same beam bundle map to different K ,…
- **`CUDNN_ATTN_DISABLE_PROJ_BIASES`**：Use no biases in the attention input and output projections.
- **`CUDNN_ATTN_ENABLE_PROJ_BIASES`**：Use extra biases in the attention input and output projections. In this case the projected K ¯ vectors are computed as K i ¯ = W K , i K + b * 1 , 1 , ..., 1 1 × n , where n is the…

#### Supported combinations of dataType, computePrec, and mathType

| dataType | computePrec | mathType |
|---|---|---|
| CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DEFAULT_MATH |
| CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DEFAULT_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION |
| CUDNN_DATA_HALF | CUDNN_DATA_HALF, CUDNN_DATA_FLOAT | CUDNN_DEFAULT_MATH, CUDNN_TENSOR_OP_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION |

#### Unsupported features

- The paddingFill argument in cudnnSeqDataDescriptor_t is currently ignored by all multi-head attention functions.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The attention descriptor was configured successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. Some examples include: post projection Q and K sizes were not equal dataType, computePrec, or mathType were invalid one or more of the fo…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.

### 7.2.44. cudnnSetPersistentRNNPlan()

This function sets the persistent RNN plan to be executed when using rnnDesc and CUDNN_RNN_ALGO_PERSIST_DYNAMIC algo.

```c
cudnnStatus_t cudnnSetPersistentRNNPlan(
    cudnnRNNDescriptor_t        rnnDesc,
    cudnnPersistentRNNPlan_t    plan)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The plan was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The algo selected in rnnDesc is not CUDNN_RNN_ALGO_PERSIST_DYNAMIC.

### 7.2.45. cudnnSetRNNAlgorithmDescriptor()

### 7.2.46. cudnnSetRNNBiasMode()

```c
cudnnStatus_t cudnnSetRNNBiasMode(
   cudnnRNNDescriptor_t   rnnDesc, 
   cudnnRNNBiasMode_t     biasMode)
```

The cudnnSetRNNBiasMode() function sets the number of bias vectors for a previously created and initialized RNN descriptor. This function should be called to enable the specified bias mode in an RNN. The default value of biasMode in rnnDesc after cudnnCreateRNNDescriptor() is CUDNN_RNN_DOUBLE_BIAS.

#### Parameters

- **`rnnDesc`**：Input/Output. A previously created RNN descriptor.
- **`biasMode`**：Input. Sets the number of bias vectors. For more information, refer to cudnnRNNBiasMode_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Either the rnnDesc is NULL or biasMode has an invalid enumerant value.
- **`CUDNN_STATUS_SUCCESS`**：The biasMode was set successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Non-default bias mode (an enumerated type besides CUDNN_RNN_DOUBLE_BIAS) applied to an RNN algo other than CUDNN_RNN_ALGO_STANDARD.

### 7.2.47. cudnnSetRNNDataDescriptor()

```c
cudnnStatus_t cudnnSetRNNDataDescriptor(
    cudnnRNNDataDescriptor_t       RNNDataDesc,
    cudnnDataType_t                dataType,
    cudnnRNNDataLayout_t           layout,
    int                            maxSeqLength,
    int                            batchSize,
    int                            vectorSize,
    const int                      seqLengthArray[],
    void                           *paddingFill);
```

#### Parameters

- **`RNNDataDesc`**：Input/Output. A previously created RNN descriptor. For more information, refer to cudnnRNNDataDescriptor_t.
- **`dataType`**：Input. The datatype of the RNN data tensor. For more information, refer to cudnnDataType_t.
- **`layout`**：Input. The memory layout of the RNN data tensor.
- **`maxSeqLength`**：Input. The maximum sequence length within this RNN data tensor. In the unpacked (padded) layout, this should include the padding vectors in each sequence. In the packed (unpadded)…
- **`batchSize`**：Input. The number of sequences within the mini-batch.
- **`vectorSize`**：Input. The vector length (embedding size) of the input or output tensor at each time-step.
- **`seqLengthArray`**：Input. An integer array with batchSize number of elements. Describes the length (number of time-steps) of each sequence. Each element in seqLengthArray must be greater than or equa…
- **`paddingFill`**：Input. A user-defined symbol for filling the padding position in RNN output. This is only effective when the descriptor is describing the RNN output, and the unpacked layout is spe…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Any one of these have occurred: dataType is not one of CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, CUDNN_DATA_DOUBLE. maxSeqLength is larger than 65535 (0xffff).
- **`CUDNN_STATUS_BAD_PARAM`**：Any one of these have occurred: RNNDataDesc is NULL. Any one of maxSeqLength, batchSize or vectorSize is less than or equal to zero. An element of seqLengthArray is less than zero…
- **`CUDNN_STATUS_ALLOC_FAILED`**：The allocation of internal array storage has failed.

### 7.2.48. cudnnSetRNNDescriptor_v6()

```c
cudnnStatus_t cudnnSetRNNDescriptor_v6(
	cudnnHandle_t                    handle,
	cudnnRNNDescriptor_t             rnnDesc,
	const int                        hiddenSize,
	const int                        numLayers,
	cudnnDropoutDescriptor_t         dropoutDesc,
	cudnnRNNInputMode_t              inputMode,
	cudnnDirectionMode_t             direction,
	cudnnRNNMode_t                   mode,
	cudnnRNNAlgo_t                   algo,
	cudnnDataType_t                  mathPrec)
```

This function initializes a previously created RNN descriptor object.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input/Output. A previously created RNN descriptor.
- **`hiddenSize`**：Input. Size of the internal hidden state for each layer.
- **`numLayers`**：Input. Number of stacked layers.
- **`dropoutDesc`**：Input. Handle to a previously created and initialized dropout descriptor. Dropout will be applied between layers, for example, a single layer network will have no dropout applied.
- **`inputMode`**：Input. Specifies the behavior at the input to the first layer.
- **`direction`**：Input. Specifies the recurrence pattern, for example, bidirectional.
- **`mode`**：Input. Specifies the type of RNN to compute.
- **`algo`**：Input. Specifies which RNN algorithm should be used to compute the results.
- **`mathPrec`**：Input. Math precision. This parameter is used for controlling the math precision in RNN. The following applies: For the input/output in FP16, the parameter mathPrec can be CUDNN_DA…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either at least one of the parameters hiddenSize or numLayers was zero or negative, one of inputMode, direction, mode, algo or dataType has an invalid enumerant value, dropoutDesc…

### 7.2.49. cudnnSetRNNDescriptor_v8()

```c
cudnnStatus_t cudnnSetRNNDescriptor_v8(
	cudnnRNNDescriptor_t rnnDesc,
	cudnnRNNAlgo_t algo,
	cudnnRNNMode_t cellMode,
	cudnnRNNBiasMode_t biasMode,
	cudnnDirectionMode_t dirMode,
	cudnnRNNInputMode_t inputMode,
	cudnnDataType_t dataType,
	cudnnDataType_t mathPrec,
	cudnnMathType_t mathType,
	int32_t inputSize,
	int32_t hiddenSize,
	int32_t projSize,
	int32_t numLayers,
    cudnnDropoutDescriptor_t dropoutDesc,
    uint32_t auxFlags);
```

#### Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`algo`**：Input. RNN algo (CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_ALGO_PERSIST_STATIC, or CUDNN_RNN_ALGO_PERSIST_DYNAMIC).
- **`cellMode`**：Input. Specifies the RNN cell type in the entire model (CUDNN_RNN_RELU, CUDNN_RNN_TANH, CUDNN_RNN_LSTM, CUDNN_RNN_GRU).
- **`biasMode`**：Input. Sets the number of bias vectors (CUDNN_RNN_NO_BIAS, CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_RNN_SINGLE_REC_BIAS, CUDNN_RNN_DOUBLE_BIAS). The two single bias settings are functional…
- **`dirMode`**：Input. Specifies the recurrence pattern: CUDNN_UNIDIRECTIONAL or CUDNN_BIDIRECTIONAL. In bidirectional RNNs, the hidden states passed between physical layers are concatenations of…
- **`inputMode`**：Input. Specifies how the input to the RNN model is processed by the first layer. When inputMode is CUDNN_LINEAR_INPUT, original input vectors of size inputSize are multiplied by th…
- **`dataType`**：Input. Specifies data type for RNN weights/biases and input and output data.
- **`mathPrec`**：Input. This parameter is used to control the compute math precision in the RNN model. The following applies: For the input/output in FP16, the parameter mathPrec can be CUDNN_DATA_…
- **`mathType`**：Input. Sets the preferred option to use NVIDIA Tensor Cores accelerators on Volta (SM 7.0) or higher GPU-s). When dataType is CUDNN_DATA_HALF, the mathType parameter can be CUDNN_D…
- **`inputSize`**：Input. Size of the input vector in the RNN model. When the inputMode=CUDNN_SKIP_INPUT, the inputSize should match the hiddenSize value.
- **`hiddenSize`**：Input. Size of the hidden state vector in the RNN model. The same hidden size is used in all RNN layers.
- **`projSize`**：Input. The size of the LSTM cell output after the recurrent projection. This value should not be larger than hiddenSize. It is legal to set projSize equal to hiddenSize, however, i…
- **`numLayers`**：Input. Number of stacked, physical layers in the deep RNN model. When dirMode= CUDNN_BIDIRECTIONAL, the physical layer consists of two pseudo-layers corresponding to forward and ba…
- **`dropoutDesc`**：Input. Handle to a previously created and initialized dropout descriptor. Dropout operation will be applied between physical layers. A single layer network will have no dropout app…
- **`auxFlags`**：Input. This argument is used to pass miscellaneous switches that do not require additional numerical values to configure the corresponding feature. In future cuDNN releases, this p…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN descriptor was configured successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was detected.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The dimensions of the bias tensor refer to an amount of data that is incompatible with the output tensor dimensions or the dataType of the two tensor descriptors are different.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：An incompatible or unsupported combination of input arguments was detected.

### 7.2.50. cudnnSetRNNMatrixMathType()

```c
cudnnStatus_t cudnnSetRNNMatrixMathType(
    cudnnRNNDescriptor_t    rnnDesc,
    cudnnMathType_t         mType)
```

This function sets the preferred option to use NVIDIA Tensor Cores accelerators on Volta GPUs (SM 7.0 or higher). When the mType parameter is CUDNN_TENSOR_OP_MATH, inference and training RNN APIs will attempt use Tensor Cores when weights/biases are of type CUDNN_DATA_HALF or CUDNN_DATA_FLOAT. When…

#### Parameters

- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`mType`**：Input. A preferred compute option when performing RNN GEMMs (general matrix-matrix multiplications). This option has an advisory status meaning that Tensor Cores may not be utilize…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The preferred compute option for the RNN network was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input parameter was detected.

### 7.2.51. cudnnSetRNNPaddingMode()

```c
cudnnStatus_t cudnnSetRNNPaddingMode(
    cudnnRNNDescriptor_t        rnnDesc,
    cudnnRNNPaddingMode_t       paddingMode)
```

This function enables or disables the padded RNN input/output for a previously created and initialized RNN descriptor. This information is required before calling the cudnnGetRNNWorkspaceSize() and cudnnGetRNNTrainingReserveSize() functions, to determine whether additional workspace and training res…

#### Parameters

- **`rnnDesc`**：Input/Output. A previously created RNN descriptor.
- **`paddingMode`**：Input. Enables or disables the padded input/output. For more information, refer to cudnnRNNPaddingMode_t.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The paddingMode was set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Either the rnnDesc is NULL or paddingMode has an invalid enumerant value.

### 7.2.52. cudnnSetRNNProjectionLayers()

```c
cudnnStatus_t cudnnSetRNNProjectionLayers(
    cudnnHandle_t           handle,
    cudnnRNNDescriptor_t    rnnDesc,
    int                     recProjSize,
    int                     outProjSize)
```

The cudnnSetRNNProjectionLayers() function should be called to enable the recurrent and/or output projection in a recursive neural network. The recurrent projection is an additional matrix multiplication in the LSTM cell to project hidden state vectors h t into smaller vectors r t   =   W r h t , wh…

The recurrent projection can be enabled for LSTM cells and CUDNN_RNN_ALGO_STANDARD only. The recProjSize parameter should be smaller than the hiddenSize value. It is legal to set recProjSize equal to hiddenSize but in that case the recurrent projection feature is disabled.

The output projection is currently not implemented.

For more information on the recurrent and output RNN projections, refer to the paper by Hasim Sak, et al.: Long Short-Term Memory Based Recurrent Neural Network Architectures For Large Vocabulary Speech Recognition.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously created and initialized RNN descriptor.
- **`recProjSize`**：Input. The size of the LSTM cell output after the recurrent projection. This value should not be larger than hiddenSize.
- **`outProjSize`**：Input. This parameter should be zero.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN projection parameters were set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was detected (for example, NULL handles, negative values for projection parameters).
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Projection applied to RNN algo other than CUDNN_RNN_ALGO_STANDARD, cell type other than CUDNN_LSTM, recProjSize larger than hiddenSize.

### 7.2.53. cudnnSetSeqDataDescriptor()

```c
cudnnStatus_t cudnnSetSeqDataDescriptor(
	cudnnSeqDataDescriptor_t seqDataDesc,
    cudnnDataType_t dataType,
	int nbDims,
	const int dimA[],
	const cudnnSeqDataAxis_t axes[],
	size_t seqLengthArraySize,
	const int seqLengthArray[],
	void *paddingFill);
```

```c
CUDNN_SEQDATA_TIME_DIM
CUDNN_SEQDATA_BATCH_DIM
CUDNN_SEQDATA_BEAM_DIM
CUDNN_SEQDATA_VECT_DIM
```

For example, to express information that vectors in our sequence data buffer are five elements long, we need to assign dimA[CUDNN_SEQDATA_VECT_DIM]=5 in the dimA[] array.

The number of active dimensions in the dimA[] and axes[] arrays is defined by the nbDims argument. Currently, the value of this argument should be four. The actual size of the dimA[] and axes[] arrays should be declared using the CUDNN_SEQDATA_DIM_COUNT macro.

The cudnnSeqDataDescriptor_t container is treated as a collection of fixed length vectors that form sequences, similarly to words (vectors of characters) constructing sentences. The TIME dimension spans the sequence length. Different sequences are bundled together in a batch. A BATCH may be a group…

Every sequence can have a different length, even within the same beam, so vectors toward the end of the sequence can be just padding. The paddingFill argument specifies how the padding vectors should be written in output sequence data buffers. The paddingFill argument points to one value of type dat…

```c
{batch_idx=0, beam_idx=0}
{batch_idx=0, beam_idx=1}
{batch_idx=1, beam_idx=0}
{batch_idx=1, beam_idx=1}
{batch_idx=2, beam_idx=0}
{batch_idx=2, beam_idx=1}
```

- All data is fully packed. There are no unused spaces or gaps between individual vector elements or consecutive vectors.
- The most inner dimension of the container is the vector. In other words, the first contiguous group of dimA[CUDNN_SEQDATA_VECT_DIM] elements belongs to the first vector, followed b…
```c
int dimA[CUDNN_SEQDATA_DIM_COUNT];
dimA[CUDNN_SEQDATA_TIME_DIM]  = 4;
dimA[CUDNN_SEQDATA_BATCH_DIM] = 3;
dimA[CUDNN_SEQDATA_BEAM_DIM]  = 2;
dimA[CUDNN_SEQDATA_VECT_DIM]  = 5;
```

```c
cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT];
axes[3] = CUDNN_SEQDATA_VECT_DIM;   // 3 = nbDims-1
```

```c
axes[2] = CUDNN_SEQDATA_BEAM_DIM;
```

```c
axes[1] = CUDNN_SEQDATA_BATCH_DIM;
```

```c
axes[0] = CUDNN_SEQDATA_TIME_DIM;
```

The four values of the axes[] array fully describe the data layout depicted in the figure.

The sequence data descriptor allows the user to select 3! = 6 different data layouts or permutations of BEAM, BATCH and TIME dimensions. The multi-head attention API supports all six layouts.

#### Parameters

- **`seqDataDesc`**：Output. Pointer to a previously created sequence data descriptor.
- **`dataType`**：Input. Data type of the sequence data buffer (CUDNN_DATA_HALF, CUDNN_DATA_FLOAT or CUDNN_DATA_DOUBLE).
- **`nbDims`**：Input. Must be 4. The number of active dimensions in dimA[] and axes[] arrays. Both arrays should be declared to contain at least CUDNN_SEQDATA_DIM_COUNT elements.
- **`dimA[]`**：Input. Integer array specifying sequence data dimensions. Use the cudnnSeqDataAxis_t enumerated type to index all active dimA[] elements.
- **`axes[]`**：Input. Array of cudnnSeqDataAxis_t that defines the layout of sequence data in memory. The first nbDims elements of axes[] should be initialized with the outermost dimension in axe…
- **`seqLengthArraySize`**：Input. Number of elements in the sequence length array, seqLengthArray[].
- **`seqLengthArray[]`**：Input. An integer array that defines all sequence lengths of the container.
- **`paddingFill`**：Input. Must be NULL. Pointer to a value of dataType that is used to fill up output vectors beyond the valid length of each sequence or NULL to ignore this setting.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：All input arguments were validated and the sequence data descriptor was successfully updated.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found. Some examples include: seqDataDesc=NULL dateType was not a valid type of cudnnDataType_t nbDims was negative or zero seqLengthArraySize did not…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported input argument was encountered. Some examples include: nbDims is not equal to 4 paddingFill is not NULL
- **`CUDNN_STATUS_ALLOC_FAILED`**：Failed to allocate storage for the sequence data descriptor object.

---
上一章：[[cuDNN897-API-Ch06-CnnTrain]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch08-AdvTrain]]
