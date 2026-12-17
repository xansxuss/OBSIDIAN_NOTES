---
title: cuDNN 9.4.0 API Reference 05 - cudnn_adv Library（第 1/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-adv-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 5 篇：cudnn_adv Library（第 1/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 5. cudnn_adv Library（第 1/3 部分）

> 官方頁面：API Reference › cudnn_adv Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## Data Type References

These are the data type references in the cudnn_adv library.

### Pointer To Opaque Struct Types

These are the pointers to the opaque struct types in the cudnn_adv library.

#### cudnnAttnDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnAttnDescriptor_t is a pointer to an opaque structure holding parameters of the multihead attention layer, such as:

- weight and bias tensor shapes (vector lengths before and after linear projections)
- parameters that can be set in advance and do not change when invoking functions to evaluate forward responses and gradients (number of attention heads, softmax smoothing and sharpening coefficient)
- other settings that are necessary to compute temporary buffer sizes.
Use the cudnnCreateAttnDescriptor() function to create an instance of the attention descriptor object and cudnnDestroyAttnDescriptor() to delete the previously created descriptor. Use the cudnnSetAttnDescriptor() function to configure the descriptor.

#### cudnnRNNDataDescriptor_t

cudnnRNNDataDescriptor_t is a pointer to an opaque structure holding the description of an RNN data set. The function cudnnCreateRNNDataDescriptor() is used to create one instance, and cudnnSetRNNDataDescriptor() must be used to initialize this instance.

#### cudnnRNNDescriptor_t

cudnnRNNDescriptor_t is a pointer to an opaque structure holding the description of an RNN operation. cudnnCreateRNNDescriptor() is used to create one instance.

#### cudnnSeqDataDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnSeqDataDescriptor_t is a pointer to an opaque structure holding parameters of the sequence data container or buffer. The sequence data container is used to store fixed size vectors defined by the VECT dimension. Vectors are arranged in additional three dimensions: TIME, BATCH, and BEAM.

The TIME dimension is used to bundle vectors into sequences of vectors. The actual sequences can be shorter than the TIME dimension, therefore, additional information is needed about each sequence length and how unused (padding) vectors should be saved.

It is assumed that the sequence data container is fully packed. The TIME, BATCH, and BEAM dimensions can be in any order when vectors are traversed in the ascending order of addresses. Six data layouts (permutation of TIME, BATCH, and BEAM) are possible.

The cudnnSeqDataDescriptor_t object holds the following parameters:

- data type used by vectors
- TIME, BATCH, BEAM, and VECT dimensions
- data layout
- the length of each sequence along the TIME dimension
- an optional value to be copied to output padding vectors
Use the cudnnCreateSeqDataDescriptor() function to create one instance of the sequence data descriptor object and cudnnDestroySeqDataDescriptor() to delete a previously created descriptor. Use the cudnnSetSeqDataDescriptor() function to configure the descriptor.

This descriptor is used by multihead attention API functions.

### Enumeration Types

These are the enumeration types in the cudnn_adv library.

#### cudnnDirectionMode_t

cudnnDirectionMode_t is an enumerated type used to specify the recurrence pattern.

Values

- **`CUDNN_UNIDIRECTIONAL`**：The network iterates recurrently from the first input to the last.
- **`CUDNN_BIDIRECTIONAL`**：Each layer of the network iterates recurrently from the first input to the last and separately from the last input to the first. The outputs of the two are concatenated at each iteration giving the output of the layer.

#### cudnnForwardMode_t

cudnnForwardMode_t is an enumerated type to specify inference or training mode in RNN API. This parameter allows the cuDNN library to tune more precisely the size of the workspace buffer that could be different in inference and training regimens.

Values

- **`CUDNN_FWD_MODE_INFERENCE`**：Selects the inference mode.
- **`CUDNN_FWD_MODE_TRAINING`**：Selects the training mode.

#### cudnnLossNormalizationMode_t

cudnnLossNormalizationMode_t is an enumerated type that controls the input normalization mode for a loss function. This type can be used with cudnnSetCTCLossDescriptorEx().

Values

- **`CUDNN_LOSS_NORMALIZATION_NONE`**：The input probs of the cudnnCTCLoss() function is expected to be the normalized probability, and the output gradients is the gradient of loss with respect to the unnormalized probability.
- **`CUDNN_LOSS_NORMALIZATION_SOFTMAX`**：The input probs of the cudnnCTCLoss() function is expected to be the unnormalized activation from the previous layer, and the output gradients is the gradient with respect to the activation. Internally the probability is computed by softmax…

#### cudnnMultiHeadAttnWeightKind_t

cudnnMultiHeadAttnWeightKind_t is an enumerated type that specifies a group of weights or biases in the cudnnGetMultiHeadAttnWeights() function.

Values

- **`CUDNN_MH_ATTN_Q_WEIGHTS`**：Selects the input projection weights for queries.
- **`CUDNN_MH_ATTN_K_WEIGHTS`**：Selects the input projection weights for keys.
- **`CUDNN_MH_ATTN_V_WEIGHTS`**：Selects the input projection weights for values.
- **`CUDNN_MH_ATTN_O_WEIGHTS`**：Selects the output projection weights.
- **`CUDNN_MH_ATTN_Q_BIASES`**：Selects the input projection biases for queries.
- **`CUDNN_MH_ATTN_K_BIASES`**：Selects the input projection biases for keys.
- **`CUDNN_MH_ATTN_V_BIASES`**：Selects the input projection biases for values.
- **`CUDNN_MH_ATTN_O_BIASES`**：Selects the output projection biases.

#### cudnnRNNAlgo_t

cudnnRNNAlgo_t is an enumerated type used to specify the algorithm.

Values

- **`CUDNN_RNN_ALGO_STANDARD`**：This algorithm uses cuBLASLt to perform all matrix multiplications and dedicated kernels for cell-specific operations such as applying nonlinearities or adding biases. This is the most versatile RNN algorithm. It supports pseudo-random drop…
- **`CUDNN_RNN_ALGO_PERSIST_STATIC`**：Input GEMMs in this algorithm are performed by cuBLASLt. Recurrent GEMMs, typically with fused element-wise cell operations, are handled by persistent kernels that require all thread blocks of a grid to run concurrently on GPU and communica…
- **`CUDNN_RNN_ALGO_PERSIST_DYNAMIC`**：The recurrent parts of the network are executed using a persistent kernel approach. This method is expected to perform reasonably well for small RNN models. CUDNN_RNN_ALGO_PERSIST_DYNAMIC kernels are compiled at runtime and are optimized fo…
- **`CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H`**：Despite its name, this algorithm does not rely on persistent GPU kernels (all thread blocks being active at the same time) but in other aspects it operates similarly to CUDNN_RNN_ALGO_PERSIST_STATIC. Input GEMMs for all time-steps are perfo…

#### cudnnRNNBiasMode_t

cudnnRNNBiasMode_t is an enumerated type used to specify the number of bias vectors for RNN functions. Refer to the description of the cudnnRNNMode_t enumerated type for the equations for each cell type based on the bias mode.

Values

- **`CUDNN_RNN_NO_BIAS`**：Applies RNN cell formulas that do not use biases.
- **`CUDNN_RNN_SINGLE_INP_BIAS`**：Applies RNN cell formulas that use one input bias vector in the input GEMM.
- **`CUDNN_RNN_DOUBLE_BIAS`**：Applies RNN cell formulas that use two bias vectors.
- **`CUDNN_RNN_SINGLE_REC_BIAS`**：Applies RNN cell formulas that use one recurrent bias vector in the recurrent GEMM.

#### cudnnRNNClipMode_t

cudnnRNNClipMode_t is an enumerated type used to select the LSTM cell clipping mode.

Values

- **`CUDNN_RNN_CLIP_NONE`**：Disables LSTM cell clipping.
- **`CUDNN_RNN_CLIP_MINMAX`**：Enables LSTM cell clipping.

#### cudnnRNNDataLayout_t

cudnnRNNDataLayout_t is an enumerated type used to select the RNN data layout. It is used in the API calls cudnnGetRNNDataDescriptor() and cudnnSetRNNDataDescriptor().

Values

- **`CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED`**：Data layout is padded, with outer stride from one time-step to the next.
- **`CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED`**：The sequence length is sorted and packed as in the basic RNN API.
- **`CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED`**：Data layout is padded, with outer stride from one batch to the next.

#### cudnnRNNInputMode_t

cudnnRNNInputMode_t is an enumerated type used to specify the behavior of the first layer.

Values

- **`CUDNN_LINEAR_INPUT`**：A biased matrix multiplication is performed at the input of the first recurrent layer.
- **`CUDNN_SKIP_INPUT`**：No operation is performed at the input of the first recurrent layer. If CUDNN_SKIP_INPUT is used the leading dimension of the input tensor must be equal to the hidden state size of the network.

#### cudnnRNNMode_t

cudnnRNNMode_t is an enumerated type used to specify the type of network.

Values

- **`CUDNN_RNN_RELU`**：A single-gate recurrent neural network with a ReLU activation function. In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t-1 and the previous layer input x t, given the matrices W, R, the…
- **`CUDNN_RNN_TANH`**：A single-gate recurrent neural network with a tanh activation function. In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t-1 and the previous layer input x t, given the matrices W, R the b…
- **`CUDNN_LSTM`**：A four-gate LSTM (Long Short-Term Memory) network with no peephole connections. In the forward pass, the output h t and cell output c t for a given iteration can be computed from the recurrent input h t-1, the cell input c t-1 and the previ…
- σ is the sigmoid operator such that: σ(x) = 1 / (1 + e -x),
- ◦ represents a point-wise multiplication,
- tanh is the hyperbolic tangent function, and
- i t, f t, o t, c’ t represent the input, forget, output and new gates respectively.
- **`CUDNN_GRU`**：A three-gate network consisting of Gated Recurrent Units (GRU). In the forward pass, the output h t for a given iteration can be computed from the recurrent input h t-1 and the previous layer input x t given matrices W, R, and the bias vect…
- σ is the sigmoid operator such that: σ(x) = 1 / (1 + e -x),
- ◦ represents a point-wise multiplication,
- tanh is the hyperbolic tangent function, and
- i t, r t, h’ t represent the input, reset, and new gates respectively.

#### cudnnSeqDataAxis_t

cudnnSeqDataAxis_t is an enumerated type that indexes active dimensions in the dimA[] argument that is passed to the cudnnSetSeqDataDescriptor() function to configure the sequence data descriptor of type cudnnSeqDataDescriptor_t.

cudnnSeqDataAxis_t constants are also used in the axis[] argument of the cudnnSetSeqDataDescriptor() call to define the layout of the sequence data buffer in memory. Refer to cudnnSetSeqDataDescriptor() for a detailed description on how to use the cudnnSeqDataAxis_t enumerated type.

The CUDNN_SEQDATA_DIM_COUNT macro defines the number of constants in the cudnnSeqDataAxis_t enumerated type. This value is currently set to 4.

Values

- **`CUDNN_SEQDATA_TIME_DIM`**：Identifies the TIME (sequence length) dimension or specifies the TIME in the data layout.
- **`CUDNN_SEQDATA_BATCH_DIM`**：Identifies the BATCH dimension or specifies the BATCH in the data layout.
- **`CUDNN_SEQDATA_BEAM_DIM`**：Identifies the BEAM dimension or specifies the BEAM in the data layout.
- **`CUDNN_SEQDATA_VECT_DIM`**：Identifies the VECT (vector) dimension or specifies the VECT in the data layout.

#### cudnnWgradMode_t

cudnnWgradMode_t is an enumerated type that selects how buffers holding gradients of the loss function, computed with respect to trainable parameters, are updated. Currently, this type is used by the cudnnMultiHeadAttnBackwardWeights() and cudnnRNNBackwardWeights_v8() functions only.

Values

- **`CUDNN_WGRAD_MODE_ADD`**：A weight gradient component corresponding to a new batch of inputs is added to previously evaluated weight gradients. Before using this mode, the buffer holding weight gradients should be initialized to zero. Alternatively, the first API ca…
- **`CUDNN_WGRAD_MODE_SET`**：A weight gradient component, corresponding to a new batch of inputs, overwrites previously stored weight gradients in the output buffer.

## API Functions

These are the API functions for the cudnn_adv library.

### cudnnAdvVersionCheck()

Cross-library version checker. Each sublibrary has a version checker that checks whether its own version matches that of its dependencies.

Returns

- **`CUDNN_STATUS_SUCCESS`**：The version check passed.
- **`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`**：The versions are inconsistent.

### cudnnBuildRNNDynamic()

This function compiles the RNN persistent code using CUDA runtime compilation library (NVRTC) when the CUDNN_RNN_ALGO_PERSIST_DYNAMIC algo is selected. The code is tailored to the current GPU and specific hyperparameters (miniBatch). This call is expected to be expensive in terms of runtime and should be invoked infrequently. Note that the CUDNN_RNN_ALGO_PERSIST_DYNAMIC algo do…

```c
cudnnStatus_t cudnnBuildRNNDynamic(
    cudnnHandle_t handle,
    cudnnRNNDescriptor_t rnnDesc,
    int32_t miniBatch);
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`miniBatch`**：Input. The exact number of sequences in a batch.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The code was built and linked successfully.
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN internal resources. A resource mismatch may occur, for exampl…
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING`**：The prerequisite runtime library could not be found.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The current hyper-parameters are invalid.

### cudnnCreateAttnDescriptor()

This function has been deprecated in cuDNN 9.0.

This function creates one instance of an opaque attention descriptor object by allocating the host memory for it and initializing all descriptor fields. The function writes NULL to attnDesc when the attention descriptor object cannot be allocated.

```c
cudnnStatus_t cudnnCreateAttnDescriptor(cudnnAttnDescriptor_t *attnDesc);
```

Use the cudnnSetAttnDescriptor() function to configure the attention descriptor and cudnnDestroyAttnDescriptor() to destroy it and release the allocated memory.

Parameters

- **`attnDesc`**：Output. Pointer where the address to the newly created attention descriptor should be written.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered (attnDesc=NULL).
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### cudnnCreateCTCLossDescriptor()

This function creates a CTC loss function descriptor.

```c
cudnnStatus_t cudnnCreateCTCLossDescriptor(
    cudnnCTCLossDescriptor_t* ctcLossDesc)
```

Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set. For more information, refer to cudnnCTCLossDescriptor_t.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The CTC loss descriptor passed to the function is invalid.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Memory allocation for this CTC loss descriptor failed.

### cudnnCreateRNNDataDescriptor()

This function creates a RNN data descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreateRNNDataDescriptor(
    cudnnRNNDataDescriptor_t *RNNDataDesc)
```

Parameters

- **`RNNDataDesc`**：Output. Pointer to where the address to the newly created RNN data descriptor should be written.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN data descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The RNNDataDesc argument is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateRNNDescriptor()

This function creates a generic RNN descriptor object by allocating the memory needed to hold its opaque structure.

```c
cudnnStatus_t cudnnCreateRNNDescriptor(
    cudnnRNNDescriptor_t    *rnnDesc)
```

Parameters

- **`rnnDesc`**：Output. Pointer to where the address to the newly created RNN descriptor should be written.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：The rnnDesc argument is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.

### cudnnCreateSeqDataDescriptor()

This function has been deprecated in cuDNN 9.0.

This function creates one instance of an opaque sequence data descriptor object by allocating the host memory for it and initializing all descriptor fields. The function writes NULL to seqDataDesc when the sequence data descriptor object cannot be allocated.

```c
cudnnStatus_t cudnnCreateSeqDataDescriptor(cudnnSeqDataDescriptor_t *seqDataDesc)
```

Use the cudnnSetSeqDataDescriptor() function to configure the sequence data descriptor and cudnnDestroySeqDataDescriptor() to destroy it and release the allocated memory.

Parameters

- **`seqDataDesc`**：Output. Pointer where the address to the newly created sequence data descriptor should be written.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor object was created successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered (seqDataDesc=NULL).
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### cudnnCTCLoss()

This function returns the CTC costs and gradients, given the probabilities and labels.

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

This function can have an inconsistent interface depending on the cudnnLossNormalizationMode_t chosen (bound to the cudnnCTCLossDescriptor_t with cudnnSetCTCLossDescriptorEx()). For the CUDNN_LOSS_NORMALIZATION_NONE, this function has an inconsistent interface, for example, the probs input is probability normalized by softmax, but the gradients output is with respect to the unn…

Parameters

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
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc. The inputLengths do not agree with the first dimension of probsDesc. The workSpaceSizeInBytes is not sufficient. The…
- The dimensions of probsDesc do not match the dimensions of gradientsDesc.
- The inputLengths do not agree with the first dimension of probsDesc.
- The workSpaceSizeInBytes is not sufficient.
- The labelLengths is greater than 255.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnCTCLoss_v8()

This function returns the CTC costs and gradients, given the probabilities and labels. Many CTC API functions were updated in version 8 with the _v8 suffix to support CUDA graphs. Label and input data is now passed in GPU memory.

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

This function can have an inconsistent interface depending on the cudnnLossNormalizationMode_t chosen (bound to the cudnnCTCLossDescriptor_t with cudnnSetCTCLossDescriptorEx()). For the CUDNN_LOSS_NORMALIZATION_NONE, this function has an inconsistent interface, for example, the probs input is probability normalized by softmax, but the gradients output is with respect to the unn…

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm. For more information, refer to cudnnCTCLossAlgo_t.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor. For more information, refer to cudnnCTCLossDescriptor_t.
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
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc. The inputLengths do not agree with the first dimension of probsDesc. The workSpaceSizeInBytes is not sufficient. The…
- The dimensions of probsDesc do not match the dimensions of gradientsDesc.
- The inputLengths do not agree with the first dimension of probsDesc.
- The workSpaceSizeInBytes is not sufficient.
- The labelLengths is greater than 256.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### cudnnDestroyAttnDescriptor()

This function has been deprecated in cuDNN 9.0.

This function destroys the attention descriptor object and releases its memory. The attnDesc argument can be NULL. Invoking cudnnDestroyAttnDescriptor() with a NULL argument is a no operation (NOP).

```c
cudnnStatus_t cudnnDestroyAttnDescriptor(cudnnAttnDescriptor_t attnDesc);
```

The cudnnDestroyAttnDescriptor() function is not able to detect if the attnDesc argument holds a valid address. Undefined behavior will occur in case of passing an invalid pointer, not returned by the cudnnCreateAttnDescriptor() function, or in the double deletion scenario of a valid address.

Parameters

- **`attnDesc`**：Input. Pointer to the attention descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### cudnnDestroyCTCLossDescriptor()

This function destroys a CTC loss function descriptor object.

```c
cudnnStatus_t cudnnDestroyCTCLossDescriptor(
    cudnnCTCLossDescriptor_t    ctcLossDesc)
```

Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.

### cudnnDestroyRNNDataDescriptor()

This function destroys a previously created RNN data descriptor object. Invoking cudnnDestroyRNNDataDescriptor() with the NULL argument is a no operation (NOP).

```c
cudnnStatus_t cudnnDestroyRNNDataDescriptor(
    cudnnRNNDataDescriptor_t RNNDataDesc)
```

The cudnnDestroyRNNDataDescriptor() function is not able to detect if the RNNDataDesc argument holds a valid address. Undefined behavior will occur in cases of passing an invalid pointer, not returned by the cudnnCreateRNNDataDescriptor() function, or in the double deletion scenario of a valid address.

Parameters

- **`RNNDataDesc`**：Input. Pointer to the RNN data descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN data descriptor object was destroyed successfully.

### cudnnDestroyRNNDescriptor()

This function destroys a previously created RNN descriptor object. Invoking cudnnDestroyRNNDescriptor() with the NULL argument is a no operation (NOP).

```c
cudnnStatus_t cudnnDestroyRNNDescriptor(
    cudnnRNNDescriptor_t rnnDesc)
```

The cudnnDestroyRNNDescriptor() function is not able to detect if the rnnDesc argument holds a valid address. Undefined behavior will occur in cases of passing an invalid pointer, not returned by the cudnnCreateRNNDescriptor() function, or in the double deletion scenario of a valid address.

Parameters

- **`rnnDesc`**：Input. Pointer to the RNN descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was destroyed successfully.

### cudnnDestroySeqDataDescriptor()

This function has been deprecated in cuDNN 9.0.

This function destroys the sequence data descriptor object and releases its memory. The seqDataDesc argument can be NULL. Invoking cudnnDestroySeqDataDescriptor() with a NULL argument is a no operation (NOP).

```c
cudnnStatus_t cudnnDestroySeqDataDescriptor(cudnnSeqDataDescriptor_t seqDataDesc);
```

The cudnnDestroySeqDataDescriptor() function is not able to detect if the seqDataDesc argument holds a valid address. Undefined behavior will occur in case of passing an invalid pointer, not returned by the cudnnCreateSeqDataDescriptor() function, or in the double deletion scenario of a valid address.

Parameters

- **`seqDataDesc`**：Input. Pointer to the sequence data descriptor object to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was destroyed successfully.

### cudnnGetAttnDescriptor()

This function has been deprecated in cuDNN 9.0.

This function retrieves settings from the previously created attention descriptor. The user can assign NULL to any pointer except attnDesc when the retrieved value is not needed.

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

Parameters

- **`attnDesc`**：Input. Attention descriptor.
- **`attnMode`**：Output. Pointer to the storage for binary attention flags.
- **`nHeads`**：Output. Pointer to the storage for the number of attention heads.
- **`smScaler`**：Output. Pointer to the storage for the softmax smoothing/sharpening coefficient.
- **`dataType`**：Output. Data type for attention weights, sequence data inputs, and outputs.
- **`computePrec`**：Output. Pointer to the storage for the compute precision.
- **`mathType`**：Output. NVIDIA Tensor Core settings.
- **`attnDropoutDesc`**：Output. Descriptor of the dropout operation applied to the softmax output.
- **`postDropoutDesc`**：Output. Descriptor of the dropout operation applied to the multihead attention output.
- **`qSize, kSize, vSize`**：Output. Q, K, and V embedding vector lengths.
- **`qProjSize, kProjSize, vProjSize`**：Output. Q, K, and V embedding vector lengths after input projections.
- **`oProjSize`**：Output. Pointer to store the output vector length after projection.
- **`qoMaxSeqLength`**：Output. Largest sequence length expected in sequence data descriptors related to Q, O, dQ, dO inputs and outputs.
- **`kvMaxSeqLength`**：Output. Largest sequence length expected in sequence data descriptors related to K, V, dK, dV inputs and outputs.
- **`maxBatchSize`**：Output. Largest batch size expected in the cudnnSeqDataDescriptor_t container.
- **`maxBeamSize`**：Output. Largest beam size expected in the cudnnSeqDataDescriptor_t container.
Returns

- **`CUDNN_STATUS_SUCCESS`**：Requested attention descriptor fields were retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.

### cudnnGetCTCLossDescriptor()

This function has been deprecated in cuDNN 9.0; use cudnnGetCTCLossDescriptor_v9() instead.

This function returns the configuration of the passed CTC loss function descriptor.

```c
cudnnStatus_t cudnnGetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t*                 compType)
```

Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### cudnnGetCTCLossDescriptor_v8()

This function has been deprecated in cuDNN 9.0; use cudnnGetCTCLossDescriptor_v9() instead.

This function returns the configuration of the passed CTC loss function descriptor.

```c
cudnnStatus_t cudnnGetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t                 *compType,
    cudnnLossNormalizationMode_t    *normMode,
    cudnnNanPropagation_t           *gradMode,
    int                             *maxLabelLength)
```

Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
- **`normMode`**：Output. Input normalization type for this CTC loss function descriptor. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Output. NaN propagation type for this CTC loss function descriptor.
- **`maxLabelLength`**：Output. The max label length for this CTC loss function descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### cudnnGetCTCLossDescriptor_v9()

This function returns the configuration of the passed CTC loss function descriptor.

```c
cudnnStatus_t cudnnGetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t                 *compType,
    cudnnLossNormalizationMode_t    *normMode,
    cudnnCTCGradMode_t              *ctcGradMode,
    int                             *maxLabelLength)
```

Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
- **`normMode`**：Output. Input normalization type for this CTC loss function descriptor. For more information, refer to cudnnLossNormalizationMode_t.
- **`ctcGradMode`**：Output. The gradient mode for handling OOB samples for this CTC loss function descriptor. Refer to cudnnSetCTCLossDescriptor_v9() for more information.
- **`maxLabelLength`**：Output. The max label length for this CTC loss function descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### cudnnGetCTCLossDescriptorEx()

This function has been deprecated in cuDNN 9.0; use cudnnGetCTCLossDescriptor_v9() instead.

This function returns the configuration of the passed CTC loss function descriptor.

```c
cudnnStatus_t cudnnGetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t         ctcLossDesc,
    cudnnDataType_t                 *compType,
    cudnnLossNormalizationMode_t    *normMode,
    cudnnNanPropagation_t           *gradMode)
```

Parameters

- **`ctcLossDesc`**：Input. CTC loss function descriptor passed, from which to retrieve the configuration.
- **`compType`**：Output. Compute type associated with this CTC loss function descriptor.
- **`normMode`**：Output. Input normalization type for this CTC loss function descriptor. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Output. NaN propagation type for this CTC loss function descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Input ctcLossDesc descriptor passed is invalid.

### cudnnGetCTCLossWorkspaceSize()

This function returns the amount of GPU memory workspace the user needs to allocate to be able to call cudnnCTCLoss() with the specified algorithm. The workspace allocated will then be passed to the routine cudnnCTCLoss().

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`labels`**：Input. Pointer to a previously initialized labels list.
- **`labelLengths`**：Input. Pointer to a previously initialized lengths list, to walk the above labels list.
- **`inputLengths`**：Input. Pointer to a previously initialized list of the lengths of the timing steps in each batch.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute the CTC loss computation with the specified algo.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc The inputLengths do not agree with the first dimension of probsDesc The workSpaceSizeInBytes is not sufficient The la…
- The dimensions of probsDesc do not match the dimensions of gradientsDesc
- The inputLengths do not agree with the first dimension of probsDesc
- The workSpaceSizeInBytes is not sufficient
- The labelLengths is greater than 256
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.

### cudnnGetCTCLossWorkspaceSize_v8()

This function returns the amount of GPU memory workspace the user needs to allocate to be able to call cudnnCTCLoss_v8 with the specified algorithm. The workspace allocated will then be passed to the routine cudnnCTCLoss_v8().

```c
cudnnStatus_t cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t                        handle,
    cudnnCTCLossAlgo_t                   algo,
    const   cudnnCTCLossDescriptor_t     ctcLossDesc,
    const   cudnnTensorDescriptor_t      probsDesc,
    const   cudnnTensorDescriptor_t      gradientsDesc,
    size_t                              *sizeInBytes)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`algo`**：Input. Enumerant that specifies the chosen CTC loss algorithm.
- **`ctcLossDesc`**：Input. Handle to the previously initialized CTC loss descriptor.
- **`probsDesc`**：Input. Handle to the previously initialized probabilities tensor descriptor.
- **`gradientsDesc`**：Input. Handle to a previously initialized gradient tensor descriptor.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute the CTC loss computation with the specified algo.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The dimensions of probsDesc do not match the dimensions of gradientsDesc
- The dimensions of probsDesc do not match the dimensions of gradientsDesc
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A compute or data type other than FLOAT was chosen, or an unknown algorithm type was chosen.

### cudnnGetMultiHeadAttnBuffers()

This function has been deprecated in cuDNN 9.0.

This function computes weight, work, and reserve space buffer sizes used by the following functions:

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

Assigning NULL to the reserveSpaceSizeInBytes argument indicates that the user does not plan to invoke multihead attention gradient functions: cudnnMultiHeadAttnBackwardData() and cudnnMultiHeadAttnBackwardWeights(). This situation occurs in the inference mode.

Note

NULL cannot be assigned to weightSizeInBytes and workSpaceSizeInBytes pointers.

The user must allocate weight, work, and reserve space buffer sizes in the GPU memory using cudaMalloc() with the reported buffer sizes. The buffers can be also carved out from a larger chunk of allocated memory but the buffer addresses must be at least 16B aligned.

The workspace buffer is used for temporary storage. Its content can be discarded or modified after all GPU kernels launched by the corresponding API complete. The reserve-space buffer is used to transfer intermediate results from cudnnMultiHeadAttnForward() to cudnnMultiHeadAttnBackwardData(), and from cudnnMultiHeadAttnBackwardData() to cudnnMultiHeadAttnBackwardWeights(). The…

All multihead attention weight and bias tensors are stored in a single weight buffer. For speed optimizations, the cuDNN API may change tensor layouts and their relative locations in the weight buffer based on the provided attention parameters. Use the cudnnGetMultiHeadAttnWeights() function to obtain the start address and the shape of each weight or bias tensor.

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. Pointer to a previously initialized attention descriptor.
- **`weightSizeInBytes`**：Output. Minimum buffer size required to store all multihead attention trainable parameters.
- **`workSpaceSizeInBytes`**：Output. Minimum buffer size required to hold all temporary surfaces used by the forward and gradient multihead attention API calls.
- **`reserveSpaceSizeInBytes`**：Output. Minimum buffer size required to store all intermediate data exchanged between forward and backward (gradient) multihead attention functions. Set this parameter to NULL in the inference mode indicating that gradient API calls will no…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The requested buffer sizes were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.

### cudnnGetMultiHeadAttnWeights()

This function has been deprecated in cuDNN 9.0.

This function obtains the shape of the weight or bias tensor. It also retrieves the start address of tensor data located in the weight buffer. Use the wKind argument to select a particular tensor. For more information, refer to cudnnMultiHeadAttnWeightKind_t for the description of the enumerant type.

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

The cuDNN multiHeadAttention sample code demonstrates how to access multihead attention weights. Although the buffer with weights and biases should be allocated in the GPU memory, the user can copy it to the host memory and invoke the cudnnGetMultiHeadAttnWeights() function with the host weights address to obtain tensor pointers in the host memory. This scheme allows the user t…

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously configured attention descriptor.
- **`wKind`**：Input. Enumerant type to specify which weight or bias tensor should be retrieved.
- **`weightSizeInBytes`**：Input. Buffer size that stores all multihead attention weights and biases.
- **`weights`**：Input. Pointer to the weight buffer in the host or device memory.
- **`wDesc`**：Output. The descriptor specifying weight or bias tensor shape. For weights, the wDesc.dimA[] array has three elements: [nHeads, projected size, original size]. For biases, the wDesc.dimA[] array also has three elements: [nHeads, projected s…
- **`wAddr`**：Output. Pointer to a location where the start address of the requested tensor should be written. When the corresponding projection is disabled, the address written to wAddr is NULL.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The weight tensor descriptor and the address of data in the device memory were successfully retrieved.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. For example, wKind did not have a valid value or weightSizeInBytes was too small.

### cudnnGetRNNDataDescriptor()

This function retrieves a previously created RNN data descriptor object.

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

Parameters

- **`RNNDataDesc`**：Input. A previously created and initialized RNN descriptor.
- **`dataType`**：Output. Pointer to the host memory location to store the datatype of the RNN data tensor.
- **`layout`**：Output. Pointer to the host memory location to store the memory layout of the RNN data tensor.
- **`maxSeqLength`**：Output. The maximum sequence length within this RNN data tensor, including the padding vectors.
- **`batchSize`**：Output. The number of sequences within the mini-batch.
- **`vectorSize`**：Output. The vector length (meaning, embedding size) of the input or output tensor at each time-step.
- **`arrayLengthRequested`**：Input. The number of elements that the user requested for seqLengthArray.
- **`seqLengthArray`**：Output. Pointer to the host memory location to store the integer array describing the length (meaning, number of timesteps) of each sequence. This is allowed to be a NULL pointer if arrayLengthRequested is 0.
- **`paddingFill`**：Output. Pointer to the host memory location to store the user defined symbol. The symbol should be interpreted as the same data type as the RNN data tensor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The parameters are fetched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Any one of these have occurred: Any of RNNDataDesc, dataType, layout, maxSeqLength, batchSize, vectorSize, or paddingFill is NULL. seqLengthArray is NULL while arrayLengthRequested is greater than zero. arrayLengthRequested is less than zer…
- Any of RNNDataDesc, dataType, layout, maxSeqLength, batchSize, vectorSize, or paddingFill is NULL.
- seqLengthArray is NULL while arrayLengthRequested is greater than zero.
- arrayLengthRequested is less than zero.

### cudnnGetRNNDescriptor_v8()

This function retrieves RNN network parameters that were configured by cudnnSetRNNDescriptor_v8(). The user can assign NULL to any pointer except rnnDesc when the retrieved value is not needed. The function does not check the validity of retrieved parameters.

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

Parameters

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
Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc was NULL).
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The cuDNN library was not initialized properly.

### cudnnGetRNNTempSpaceSizes()

This function computes the work and reserve space buffer sizes based on the RNN network geometry stored in rnnDesc, designated usage (inference or training) defined by the fMode argument, and the current RNN data dimensions (maxSeqLength, batchSize) retrieved from xDesc. When RNN data dimensions change, the cudnnGetRNNTempSpaceSizes() must be called again because RNN temporary…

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

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`fMode`**：Input. Specifies whether temporary buffers are used in inference or training modes. The reserve-space buffer is not used during inference. Therefore, the returned size of the reserve space buffer will be zero when the fMode argument is CUDN…
- **`xDesc`**：Input. A single RNN data descriptor that specifies current RNN data dimensions: maxSeqLength and batchSize.
- **`workSpaceSize`**：Output. Minimum amount of GPU memory in bytes needed as a workspace buffer. The workspace buffer is not used to pass intermediate results between APIs but as a temporary read/write buffer.
- **`reserveSpaceSize`**：Output. Minimum amount of GPU memory in bytes needed as the reserve-space buffer. The reserve space buffer is used to pass intermediate results from cudnnRNNForward() to RNN BackwardData and BackwardWeights routines that compute first order…
Returns

- **`CUDNN_STATUS_SUCCESS`**：RNN temporary buffer sizes were computed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was detected.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An incompatible or unsupported combination of input arguments was detected.

### cudnnGetRNNWeightParams()

This function is used to obtain the start address and shape of every RNN weight matrix and bias vector in each pseudo-layer within the recurrent neural network model.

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

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN library descriptor.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`pseudoLayer`**：Input. The pseudo-layer to query. In unidirectional RNNs, a pseudo-layer is the same as a physical layer (pseudoLayer=0 is the RNN input layer, pseudoLayer=1 is the first hidden layer). In bidirectional RNNs, there are twice as many pseudo-…
- pseudoLayer=0 refers to the forward direction sub-layer of the physical input layer
- pseudoLayer=1 refers to the backward direction sub-layer of the physical input layer
- pseudoLayer=2 is the forward direction sub-layer of the first hidden layer, and so on
- **`weightSpaceSize`**：Input. Address of the weight space buffer. Starting from cuDNN version 9.1, this parameter can be NULL. This allows you to retrieve weight/bias offsets instead of the actual pointers within the buffer. For best performance, the recommended…
- **`weightSpace`**：Input. Pointer to the weight space buffer.
- **`linLayerID`**：Input. Weight matrix or bias vector linear ID index. If cellMode in rnnDesc was set to CUDNN_RNN_RELU or CUDNN_RNN_TANH: Value 0 references the weight matrix or bias vector used in conjunction with the input from the previous layer or input…
- Value 0 references the weight matrix or bias vector used in conjunction with the input from the previous layer or input to the RNN model.
- Value 1 references the weight matrix or bias vector used in conjunction with the hidden state from the previous time step or the initial hidden state.
- Values 0, 1, 2, and 3 reference weight matrices or bias vectors used in conjunction with the input from the previous layer or input to the RNN model.
- Values 4, 5, 6, and 7 reference weight matrices or bias vectors used in conjunction with the hidden state from the previous time step or the initial hidden state.
- Value 8 corresponds to the projection matrix, if enabled (there is no bias in this operation).
- linLayerID 0 and 4 correspond to the input gate.
- linLayerID 1 and 5 correspond to the forget gate.
- linLayerID 2 and 6 correspond to the new cell state calculations with hyperbolic tangent.
- linLayerID 3 and 7 correspond to the output gate.
- Values 0, 1, and 2 reference weight matrices or bias vectors used in conjunction with the input from the previous layer or input to the RNN model.
- Values 3, 4, and 5 reference weight matrices or bias vectors used in conjunction with the hidden state from the previous time step or the initial hidden state.
- linLayerID 0 and 3 correspond to the reset gate.
- linLayerID 1 and 4 reference to the update gate.
- linLayerID 2 and 5 correspond to the new hidden state calculations with hyperbolic tangent.
For more information on modes and bias modes, refer to cudnnRNNMode_t.

- **`mDesc`**：Output. Handle to a previously created tensor descriptor. The shape of the corresponding weight matrix is returned in this descriptor in the following format: dimA[3] = {1, rows, cols}. The reported number of tensor dimensions is zero when…
- **`mAddr`**：Output. Pointer to the beginning of the weight matrix within the weight space buffer. When the weight matrix does not exist, the returned address written to mAddr is NULL. Starting from cuDNN version 9.1, the mDesc and mAddr arguments can b…
- **`bDesc`**：Output. Handle to a previously created tensor descriptor. The shape of the corresponding bias vector is returned in this descriptor in the following format: dimA[3] = {1, rows, 1}. The reported number of tensor dimensions is zero when the b…
- **`bAddr`**：Output. Pointer to the beginning of the bias vector within the weight space buffer. When the bias vector does not exist, the returned address is NULL. Starting from cuDNN version 9.1, the bDesc and bAddr arguments can be both NULL. In this…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was completed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. For example, the value of pseudoLayer is out of range or linLayerID is negative or larger than 8.
- **`CUDNN_STATUS_INVALID_VALUE`**：Some weight/bias elements are outside the weight space buffer boundaries.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The cuDNN library was not initialized properly.

### cudnnGetRNNWeightSpaceSize()

This function reports the required size of the weight space buffer in bytes. The weight space buffer holds all RNN weight matrices and bias vectors.

```c
cudnnStatus_t cudnnGetRNNWeightSpaceSize(
    cudnnHandle_t handle,
    cudnnRNNDescriptor_t rnnDesc,
    size_t *weightSpaceSize);
```

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`weightSpaceSize`**：Output. Minimum size in bytes of GPU memory needed for all RNN trainable parameters.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. For example, any input argument was NULL.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The cuDNN library was not initialized properly.

---
上一篇：[[cuDNN940-API-Ch04-CnnLibrary-P3]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch05-AdvLibrary-P2]]
