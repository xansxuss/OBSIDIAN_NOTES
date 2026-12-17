---
title: cuDNN 9.4.0 API Reference 05 - cudnn_adv Library（第 2/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-adv-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 5 篇：cudnn_adv Library（第 2/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 5. cudnn_adv Library（第 2/3 部分）

> 官方頁面：API Reference › cudnn_adv Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnGetSeqDataDescriptor()

This function has been deprecated in cuDNN 9.0.

This function retrieves settings from a previously created sequence data descriptor. The user can assign NULL to any pointer except seqDataDesc when the retrieved value is not needed. The nbDimsRequested argument applies to both dimA[] and axes[] arrays. A positive value of nbDimsRequested or seqLengthSizeRequested is ignored when the corresponding array, dimA[], axes[], or seq…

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

The cudnnGetSeqDataDescriptor() function does not report the actual strides in the sequence data buffer. Those strides can be handy in computing the offset to any sequence data element. The user must precompute strides based on the axes[] and dimA[] arrays reported by the cudnnGetSeqDataDescriptor() function. Below is sample code that performs this task:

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

Now, the strA[] array can be used to compute the index to any sequence data element, for example:

```c
// Using four indices (batch, beam, time, vect) with ranges already checked.
size_t base = strA[CUDNN_SEQDATA_BATCH_DIM] * batch
            + strA[CUDNN_SEQDATA_BEAM_DIM]  * beam
        + strA[CUDNN_SEQDATA_TIME_DIM]  * time;
val = seqDataPtr[base + vect];
```

The above code assumes that all four indices (batch, beam, time, vect) are less than the corresponding value in the dimA[] array. The sample code also omits the strA[CUDNN_SEQDATA_VECT_DIM] stride because its value is always 1, meaning, elements of one vector occupy a contiguous block of memory.

Parameters

- **`seqDataDesc`**：Input. Sequence data descriptor.
- **`dataType`**：Output. Data type used in the sequence data buffer.
- **`nbDims`**：Output. The number of active dimensions in the dimA[] and axes[] arrays.
- **`nbDimsRequested`**：Input. The maximum number of consecutive elements that can be written to dimA[] and axes[] arrays starting from index zero. The recommended value for this argument is CUDNN_SEQDATA_DIM_COUNT.
- **`dimA[]`**：Output. Integer array holding sequence data dimensions.
- **`axes[]`**：Output. Array of cudnnSeqDataAxis_t that defines the layout of sequence data in memory.
- **`seqLengthArraySize`**：Output. The number of required elements in seqLengthArray[] to save all sequence lengths.
- **`seqLengthSizeRequested`**：Input. The maximum number of consecutive elements that can be written to the seqLengthArray[] array starting from index zero.
- **`seqLengthArray[]`**：Output. Integer array holding sequence lengths.
- **`paddingFill`**：Output. Pointer to a storage location of dataType with the fill value that should be written to all padding vectors. Use NULL when an explicit initialization of output padding vectors was not requested.
Returns

- **`CUDNN_STATUS_SUCCESS`**：Requested sequence data descriptor fields were retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.

### cudnnMultiHeadAttnBackwardData()

This function has been deprecated in cuDNN 9.0.

This function computes exact, first-order derivatives of the multihead attention block with respect to its inputs: Q, K, V. If y=F(w) is a vector-valued function that represents the multihead attention layer and it takes some vector \(\chi\epsilon\mathbb{R}^{n}\) as an input (with all other parameters and inputs constant), and outputs vector \(\chi\epsilon\mathbb{R}^{m}\), then…

The cudnnMultiHeadAttnBackwardData() function does not output partial derivatives for residual connections because this result is equal to \(\delta_{out}\). If the multihead attention model enables residual connections sourced directly from Q, then the dout tensor needs to be added to dqueries to obtain the correct result of the latter. This operation is demonstrated in the cuD…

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

The cudnnMultiHeadAttnBackwardData() function must be invoked after cudnnMultiHeadAttnForward(). The loWinIdx[], hiWinIdx[], queries, keys, values, weights, and reserveSpace arguments should be the same as in the cudnnMultiHeadAttnForward() call. devSeqLengthsDQDO[] and devSeqLengthsDKDV[] device arrays should contain the same start and end attention window indices as devSeqLen…

Note

cudnnMultiHeadAttnBackwardData() does not verify that sequence lengths stored in devSeqLengthsDQDO[] and devSeqLengthsDKDV[] contain the same settings as seqLengthArray[] in the corresponding sequence data descriptor.

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`loWinIdx[], hiWinIdx[]`**：Input. Two host integer arrays specifying the start and end indices of the attention window for each Q time-step. The start index in K, V sets is inclusive, and the end index is exclusive.
- **`devSeqLengthsDQDO[]`**：Input. Device array containing a copy of the sequence length array from the dqDesc or doDesc sequence data descriptor.
- **`devSeqLengthsDKDV[]`**：Input. Device array containing a copy of the sequence length array from the dkDesc or dvDesc sequence data descriptor.
- **`doDesc`**：Input. Descriptor for the \(\delta_{out}\) gradients (vectors of partial derivatives of the loss function with respect to the multihead attention outputs).
- **`dout`**：Input. Pointer to the \(\delta_{out}\) gradient data in the device memory.
- **`dqDesc`**：Input. Descriptor for queries and dqueries sequence data.
- **`dqueries`**：Output. Device pointer to gradients of the loss function computed with respect to queries vectors.
- **`queries`**：Input. Pointer to queries data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`dkDesc`**：Input. Descriptor for keys and dkeys sequence data.
- **`dkeys`**：Output. Device pointer to gradients of the loss function computed with respect to keys vectors.
- **`keys`**：Input. Pointer to keys data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`dvDesc`**：Input. Descriptor for values and dvalues sequence data.
- **`dvalues`**：Output. Device pointer to gradients of the loss function computed with respect to values vectors.
- **`values`**：Input. Pointer to values data in the device memory. This is the same input as in cudnnMultiHeadAttnForward().
- **`weightSizeInBytes`**：Input. Size of the weight buffer in bytes where all multihead attention trainable parameters are stored.
- **`weights`**：Input. Address of the weight buffer in the device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the workspace buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Address of the workspace buffer in the device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls.
- **`reserveSpace`**：Input/Output. Address to the reserve-space buffer in the device memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Insufficient amount of shared memory to launch a GPU kernel.

### cudnnMultiHeadAttnBackwardWeights()

This function has been deprecated in cuDNN 9.0.

This function computes exact, first-order derivatives of the multihead attention block with respect to its trainable parameters: projection weights and projection biases. If y=F(w) is a vector-valued function that represents the multihead attention layer and it takes some vector \(\chi\epsilon\mathbb{R}^{n}\) of “flatten” weights or biases as an input (with all other parameters…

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

All gradient results with respect to weights and biases are written to the dweights buffer. The size and the organization of the dweights buffer is the same as the weights buffer that holds multihead attention weights and biases. The cuDNN multiHeadAttention sample code demonstrates how to access those weights.

Gradient of the loss function with respect to weights or biases is typically computed over multiple batches. In such a case, partial results computed for each batch should be summed together. The addGrad argument specifies if the gradients from the current batch should be added to previously computed results or the dweights buffer should be overwritten with the new results.

The cudnnMultiHeadAttnBackwardWeights() function should be invoked after cudnnMultiHeadAttnBackwardData(). The queries, keys, values, weights, and reserveSpace arguments should be the same as in cudnnMultiHeadAttnForward() and cudnnMultiHeadAttnBackwardData() calls. The dout argument should be the same as in cudnnMultiHeadAttnBackwardData().

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`addGrad`**：Input. Weight gradient output mode.
- **`qDesc`**：Input. Descriptor for the query sequence data.
- **`queries`**：Input. Pointer to queries sequence data in the device memory.
- **`kDesc`**：Input. Descriptor for the keys sequence data.
- **`keys`**：Input. Pointer to keys sequence data in the device memory.
- **`vDesc`**：Input. Descriptor for the values sequence data.
- **`values`**：Input. Pointer to values sequence data in the device memory.
- **`doDesc`**：Input. Descriptor for the \(\delta_{out}\) gradients (vectors of partial derivatives of the loss function with respect to the multihead attention outputs).
- **`dout`**：Input. Pointer to the \(\delta_{out}\) gradient vectors in the device memory.
- **`weightSizeInBytes`**：Input. Size of the weights and dweights buffers in bytes.
- **`weights`**：Input. Address of the weight buffer in the device memory.
- **`dweights`**：Output. Address of the weight gradient buffer in the device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the workspace buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Address of the workspace buffer in the device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls.
- **`reserveSpace`**：Input/Output. Address to the reserve-space buffer in the device memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.

### cudnnMultiHeadAttnForward()

This function has been deprecated in cuDNN 9.0.

The cudnnMultiHeadAttnForward() function computes the forward responses of the multihead attention layer. When reserveSpaceSizeInBytes=0 and reserveSpace=NULL, the function operates in the inference mode in which backward (gradient) functions are not invoked, otherwise, the training mode is assumed. In the training mode, the reserve space is used to pass intermediate results fr…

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

In the inference mode, the currIdx specifies the time-step or sequence index of the embedding vectors to be processed. In this mode, the user can perform one iteration for time-step zero (currIdx=0), then update Q, K, V vectors and the attention window, and execute the next step (currIdx=1). The iterative process can be repeated for all time-steps.

When all Q time-steps are available (for example, in the training mode or in the inference mode on the encoder side in self-attention), the user can assign a negative value to currIdx and the cudnnMultiHeadAttnForward() API will automatically sweep through all Q time-steps.

The loWinIdx[] and hiWinIdx[] host arrays specify the attention window size for each Q time-step. In a typical self-attention case, the user must include all previously visited embedding vectors but not the current or future vectors. In this situation, the user should set:

```c
currIdx=0: loWinIdx[0]=0; hiWinIdx[0]=0;  // initial time-step, no attention window
currIdx=1: loWinIdx[1]=0; hiWinIdx[1]=1;  // attention window spans one vector
currIdx=2: loWinIdx[2]=0; hiWinIdx[2]=2;  // attention window spans two vectors
(...)
```

When currIdx is negative in cudnnMultiHeadAttnForward(), the loWinIdx[] and hiWinIdx[] arrays must be fully initialized for all time-steps. When cudnnMultiHeadAttnForward() is invoked with currIdx=0, currIdx=1, currIdx=2, and so on, then the user can update loWinIdx[currIdx] and hiWinIdx[currIdx] elements only before invoking the forward response function. All other elements in…

Use the following settings when the attention window should be the maximum size, for example, in cross-attention:

```c
currIdx=0: loWinIdx[0]=0; hiWinIdx[0]=maxSeqLenK;
currIdx=1: loWinIdx[1]=0; hiWinIdx[1]=maxSeqLenK;
currIdx=2: loWinIdx[2]=0; hiWinIdx[2]=maxSeqLenK;
(...)
```

The maxSeqLenK value above should be equal to or larger than dimA[CUDNN_SEQDATA_TIME_DIM] in the kDesc descriptor. A good choice is to use maxSeqLenK=INT_MAX from limits.h.

Note

The actual length of any K sequence defined in seqLengthArray[] in cudnnSetSeqDataDescriptor() can be shorter than maxSeqLenK. The effective attention window span is computed based on seqLengthArray[] stored in the K sequence descriptor and indices held in loWinIdx[] and hiWinIdx[] arrays.

devSeqLengthsQO[] and devSeqLengthsKV[] are pointers to device (not host) arrays with Q, O, and K, V sequence lengths. Note that the same information is also passed in the corresponding descriptors of type cudnnSeqDataDescriptor_t on the host side. The need for extra device arrays comes from the asynchronous nature of cuDNN calls and limited size of the constant memory dedicate…

To reduce the cudnnMultiHeadAttnForward() API overhead, devSeqLengthsQO[] and devSeqLengthsKV[] device arrays are not validated to contain the same settings as seqLengthArray[] in the sequence data descriptors.

Sequence lengths in the kDesc and vDesc descriptors should be the same. Similarly, sequence lengths in the qDesc and oDesc descriptors should match. The user can define six different data layouts in the qDesc, kDesc, vDesc, and oDesc descriptors. Refer to the cudnnSetSeqDataDescriptor() function for the discussion of those layouts. All multihead attention API calls require that…

In the transformer model, the multihead attention block is tightly coupled with the layer normalization and residual connections. cudnnMultiHeadAttnForward() does not encompass the layer normalization but it can be used to handle residual connections as depicted in the following figure.

Queries and residuals share the same qDesc descriptor in cudnnMultiHeadAttnForward(). When residual connections are disabled, the residuals pointer should be NULL. When residual connections are enabled, the vector length in qDesc should match the vector length specified in the oDesc descriptor, so that a vector addition is feasible.

The queries, keys, and values pointers are not allowed to be NULL, even when K and V are the same inputs or Q, K, V are the same inputs.

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`attnDesc`**：Input. A previously initialized attention descriptor.
- **`currIdx`**：Input. Time-step in queries to process. When the currIdx argument is negative, all Q time-steps are processed. When currIdx is zero or positive, the forward response is computed for the selected time-step only. The latter input can be used…
- **`loWinIdx[], hiWinIdx[]`**：Input. Two host integer arrays specifying the start and end indices of the attention window for each Q time-step. The start index in K, V sets is inclusive, and the end index is exclusive.
- **`devSeqLengthsQO[]`**：Input. Device array specifying sequence lengths of query, residual, and output sequence data.
- **`devSeqLengthsKV[]`**：Input. Device array specifying sequence lengths of key and value input data.
- **`qDesc`**：Input. Descriptor for the query and residual sequence data.
- **`queries`**：Input. Pointer to queries data in the device memory.
- **`residuals`**：Input. Pointer to residual data in device memory. Set this argument to NULL if no residual connections are required.
- **`kDesc`**：Input. Descriptor for the keys sequence data.
- **`keys`**：Input. Pointer to keys data in the device memory.
- **`vDesc`**：Input. Descriptor for the values sequence data.
- **`values`**：Input. Pointer to values data in the device memory.
- **`oDesc`**：Input. Descriptor for the multihead attention output sequence data.
- **`out`**：Output. Pointer to device memory where the output response should be written.
- **`weightSizeInBytes`**：Input. Size of the weight buffer in bytes where all multihead attention trainable parameters are stored.
- **`weights`**：Input. Pointer to the weight buffer in device memory.
- **`workSpaceSizeInBytes`**：Input. Size of the workspace buffer in bytes used for temporary API storage.
- **`workSpace`**：Input/Output. Pointer to the workspace buffer in device memory.
- **`reserveSpaceSizeInBytes`**：Input. Size of the reserve-space buffer in bytes used for data exchange between forward and backward (gradient) API calls. This parameter should be zero in the inference mode and non-zero in the training mode.
- **`reserveSpace`**：Input/Output. Pointer to the reserve-space buffer in device memory. This argument should be NULL in inference mode and non-NULL in the training mode.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. Some examples include: a required input pointer was NULL currIdx was out of bound the descriptor value for attention, query, key, value, and output were incompatible with one anothe…
- a required input pointer was NULL
- currIdx was out of bound
- the descriptor value for attention, query, key, value, and output were incompatible with one another
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：An inconsistent internal state was encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Insufficient amount of shared memory to launch a GPU kernel.

### cudnnRNNBackwardData_v8()

This function computes exact, first-order derivatives of the RNN model with respect to its inputs: x, hx and for the LSTM cell type also cx. If o = [y, hy, cy] = F(x, hx, cx) = F(z) is a vector-valued function that represents the entire RNN model and it takes vectors x (for all time-steps) and vectors hx, cx (for all layers) as inputs, concatenated into \(\textbf{z}\epsilon\mat…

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

The cudnnRNNBackwardData_v8() function accepts any combination of dhy, dhx, dcy, dcx buffer addresses being NULL. When dhy or dcy are NULL, it is assumed that those inputs are zero. When dhx or dcx pointers are NULL, then the corresponding results are not written by cudnnRNNBackwardData_v8(). When all hx, dhy, dhx pointers are NULL, then the corresponding tensor descriptor hDes…

The cudnnRNNBackwardData_v8() function allows the user to use padded layouts for inputs y, dy, and output dx. In padded or unpacked layouts (CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED) each sequence of vectors in a mini-batch has a fixed length defined by the maxSeqLength argument in the cudnnSetRNNDataDescriptor() function. The term “u…

Each padded, fixed-length sequence starts from a segment of valid vectors. The valid vector count is stored in seqLengthArray passed to cudnnSetRNNDataDescriptor(), such that 0 < seqLengthArray[i] <= maxSeqLength for all sequences in a mini-batch, that is, for i=0..batchSize-1. The remaining, padding vectors make the combined sequence length equal to maxSeqLength. Both sequence…

In the latter layout, sequences of vectors in a mini-batch are sorted in the descending order according to the sequence lengths. First all vectors for time step zero are stored. They are followed by all vectors for time step one, and so on. This layout uses no padding vectors.

The same layout type must be specified in xDesc and yDesc descriptors.

Two host arrays named seqLengthArray in xDesc and yDesc RNN data descriptors must be the same. In addition, a copy of seqLengthArray in the device memory must be passed via the devSeqLengths argument. This array is supplied directly to GPU kernels. Starting in cuDNN 8.9.1, the devSeqLengths parameter is no longer required and can be set to NULL. The variable sequence length arr…

The cudnnRNNBackwardData_v8() function does not verify that sequence lengths stored in devSeqLengths in GPU memory are the same as in xDesc and yDesc descriptors in CPU memory. Sequence length arrays from xDesc and yDesc descriptors are checked for consistency, however.

The cudnnRNNBackwardData_v8() function must be called after cudnnRNNForward(). The cudnnRNNForward() function should be invoked with the fwdMode argument of type cudnnForwardMode_t set to CUDNN_FWD_MODE_TRAINING.

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`devSeqLengths`**：Input. A copy of seqLengthArray from xDesc or yDesc RNN data descriptors. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, possibly after the cudnnRNNBackwardData_v8() function exists. In…
- **`yDesc`**：Input. A previously initialized descriptor corresponding to the RNN model primary output. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray need to match that of xDesc.
- **`y, dy`**：Input. Data pointers to GPU buffers holding the RNN model primary output and gradient deltas (gradient of the loss function with respect to y). The y output should be produced by the preceding cudnnRNNForward() call. The y and dy vectors ar…
- **`xDesc`**：Input. A previously initialized RNN data descriptor corresponding to the gradient of the loss function with respect to the RNN primary model input. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray must match that of yDesc.…
- **`dx`**：Output. Data pointer to GPU memory where back-propagated gradients of the loss function with respect to the RNN primary input x should be stored. The vectors are expected to be arranged in memory according to the layout specified by xDesc.…
- **`hDesc`**：Input. A tensor descriptor describing the initial RNN hidden state hx and gradient deltas dhy, dhx of the loss function. Hidden state data and gradients must be fully packed. The first dimension of the tensor depends on the dirMode argument…
- If dirMode is CUDNN_UNIDIRECTIONAL, then the first dimension should match the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If dirMode is CUDNN_BIDIRECTIONAL, then the first dimension should be double the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If RNN mode is CUDNN_LSTM and LSTM projection is enabled, the third dimension must match the projSize argument.
- Otherwise, the third dimension must match the hiddenSize argument.
- **`hx, dhy`**：Input. Addresses of GPU buffers with the RNN initial hidden state hx and gradient deltas dhy. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is passed in hx or dhy arguments, the corresponding buffer is assu…
- **`dhx`**：Output. Pointer to the GPU buffer where first-order derivatives corresponding to initial hidden state variables should be stored. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is assigned to dhx, the back-p…
- **`cDesc`**：Input. For LSTM networks only. This argument should be NULL for RELU, TANH, or GRU cell types. cDesc is a tensor descriptor specifying buffer layouts of the initial cell state cx and gradient deltas dcy, dcx of the loss function. Cell state…
- If dirMode is CUDNN_UNIDIRECTIONAL, then the first dimension should match the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If dirMode is CUDNN_BIDIRECTIONAL, then the first dimension should be double the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- **`cx, dcy`**：Input. For LSTM networks only. Addresses of GPU buffers with the initial LSTM state data and gradient deltas dcy. Data dimensions are described by the cDesc tensor descriptor. If a NULL pointer is passed in cx or dcy arguments, the correspo…
- **`dcx`**：Output. For LSTM networks only. Pointer to the GPU buffer where first-order derivatives corresponding to initial LSTM state variables should be stored. Data dimensions are described by the cDesc tensor descriptor. If a NULL pointer is assig…
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight space buffer.
- **`weightSpace`**：Input. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, or CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H is specified CUDNN_RNN_ALGO_PERSIST_STA…
- variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, or CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H is specified
- CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is requested on pre-Pascal devices
- the ‘double’ floating point type is used for input/output and the CUDNN_RNN_ALGO_PERSIST_STATIC algo
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. Some examples include: some descriptors or data buffer addresses are NULL settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descriptors are invalid weightSpaceSize, workSpaceSize,…
- some descriptors or data buffer addresses are NULL
- settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descriptors are invalid
- weightSpaceSize, workSpaceSize, or reserveSpaceSize is too small
- **`CUDNN_STATUS_MAPPING_ERROR`**：A GPU/CUDA resource, such as a texture object, shared memory, or zero-copy memory is not available in the required size or there is a mismatch between the user resource and cuDNN internal resources. A resource mismatch may occur, for exampl…
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory.

### cudnnRNNBackwardWeights_v8()

This function computes exact, first-order derivatives of the RNN model with respect to all trainable parameters: weights and biases. If o = [y, hy, cy] = F(w) is a vector-valued function that represents the multi-layer RNN model and it takes some vector \(\textbf{w}\epsilon\mathbb{R}^{n}\) of “flatten” weights or biases as input (with all other data inputs constant), and output…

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

All gradient results \(\left(\partial o_{i}/\partial w_{j}\right)^{T} \delta_{out}\) with respect to weights and biases are written to the dweightSpace buffer. The size and the organization of the dweightSpace buffer is the same as the weightSpace buffer that holds RNN weights and biases.

Gradient of the loss function with respect to weights and biases is typically computed over multiple mini-batches. In such a case, partial results computed for each mini-batch should be aggregated. The addGrad argument specifies if gradients from the current mini-batch should be added to previously computed results (CUDNN_WGRAD_MODE_ADD) or the dweightSpace buffer should be ove…

The same sequence lengths must be specified in the xDesc descriptor and in the device array devSeqLengths. Starting in cuDNN 8.9.1, the devSeqLengths parameter is no longer required and can be set to NULL. The variable sequence length array is transferred automatically to GPU memory by the cudnnRNNBackwardWeights_v8() function.

The cudnnRNNBackwardWeights_v8() function should be invoked after cudnnRNNBackwardData_v8().

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`addGrad`**：Input. Weight gradient output mode. For more details, refer to the description of the cudnnWgradMode_t enumerated type. Currently, only the CUDNN_WGRAD_MODE_ADD mode is supported by the cudnnRNNBackwardWeights_v8() function.
- **`devSeqLengths`**：Input. A copy of seqLengthArray from the xDesc RNN data descriptor. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, possibly after the cudnnRNNBackwardWeights_v8() function exists. In cu…
- **`xDesc`**：Input. A previously initialized descriptor corresponding to the RNN model input data. This is the same RNN data descriptor as used in the preceding cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`x`**：Input. Pointer to the GPU buffer with the primary RNN input. The same buffer address x should be provided in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`hDesc`**：Input. A tensor descriptor describing the initial RNN hidden state. Hidden state data are fully packed. This is the same tensor descriptor as used in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`hx`**：Input. Pointer to the GPU buffer with the RNN initial hidden state. The same buffer address hx should be provided in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`yDesc`**：Input. A previously initialized descriptor corresponding to the RNN model output data. This is the same RNN data descriptor as used in prior cudnnRNNForward() and cudnnRNNBackwardData_v8() calls.
- **`y`**：Output. Pointer to the GPU buffer with the primary RNN output as generated by the prior cudnnRNNForward() call. Data in the y buffer are described by the yDesc descriptor. Elements in the y tensor (including elements in padding vectors) mus…
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight space buffer.
- **`dweightSpace`**：Output. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. Some examples include: some descriptors or data buffer addresses are NULL settings in rnnDesc, xDesc, yDesc, or hDesc descriptors are invalid weightSpaceSize, workSpaceSize, or rese…
- some descriptors or data buffer addresses are NULL
- settings in rnnDesc, xDesc, yDesc, or hDesc descriptors are invalid
- weightSpaceSize, workSpaceSize, or reserveSpaceSize values are too small
- the addGrad argument is not equal to CUDNN_WGRAD_MODE_ADD
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory

### cudnnRNNForward()

This routine computes the forward response of the recurrent neural network described by rnnDesc with inputs in x, hx, cx, and weights/biases in the weightSpace buffer. RNN outputs are written to y, hy, and cy buffers. Locations of x, y, hx, cx, hy, and cy signals in the multi-layer RNN model are shown in the following figure. Note that internal RNN signals between time-steps an…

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

The next figure depicts data flow when the RNN model is bidirectional. In this mode, each RNN physical layer consists of two consecutive pseudo-layers, each with its own weights, biases, the initial hidden state hx, and for LSTM, also the initial cell state cx. Even pseudo-layers 0, 2, 4 process input vectors from left to right or in the forward (F) direction. Odd pseudo-layers…

When the fwdMode parameter is set to CUDNN_FWD_MODE_TRAINING, the cudnnRNNForward() function stores intermediate data required to compute first order derivatives in the reserve space buffer. Work and reserve space buffer sizes should be computed by the cudnnGetRNNTempSpaceSizes() function with the same fwdMode setting as used in the cudnnRNNForward() call.

The same layout type must be specified in xDesc and yDesc descriptors. The same sequence lengths must be configured in xDesc, yDesc and in the device array devSeqLengths. Starting in cuDNN 8.9.1, the devSeqLengths parameter is no longer required and can be set to NULL. The variable sequence length array is transferred automatically to GPU memory by the cudnnRNNForward() functio…

The cudnnRNNForward() function does not verify that sequence lengths stored in devSeqLengths in GPU memory are the same as in xDesc and yDesc descriptors in CPU memory. Sequence length arrays from xDesc and yDesc descriptors are checked for consistency, however.

Parameters

- **`handle`**：Input. The current cuDNN context handle.
- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`fwdMode`**：Input. Specifies inference or training mode (CUDNN_FWD_MODE_INFERENCE and CUDNN_FWD_MODE_TRAINING). In the training mode, additional data is stored in the reserve space buffer. This information is used in the backward pass to compute deriva…
- **`devSeqLengths`**：Input. A copy of seqLengthArray from xDesc or yDesc RNN data descriptor. The devSeqLengths array must be stored in GPU memory as it is accessed asynchronously by GPU kernels, possibly after the cudnnRNNForward() function exists. In cuDNN 8.…
- **`xDesc`**：Input. A previously initialized descriptor corresponding to the RNN model primary input. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray must match that of yDesc. The parameter vectorSize must match the inputSize argument…
- **`x`**：Input. Data pointer to the GPU memory associated with the RNN data descriptor xDesc. The vectors are expected to be arranged in memory according to the layout specified by xDesc. The elements in the tensor (including padding vectors) must b…
- **`yDesc`**：Input. A previously initialized RNN data descriptor. The dataType, layout, maxSeqLength, batchSize, and seqLengthArray must match that of xDesc. The parameter vectorSize depends on whether LSTM projection is enabled and whether the network…
- For unidirectional models, the parameter vectorSize must match the hiddenSize argument passed to cudnnSetRNNDescriptor_v8(). If the LSTM projection is enabled, the vectorSize must be the same as the projSize argument passed to cudnnSetRNNDe…
- For bidirectional models, if the RNN cellMode is CUDNN_LSTM and the projection feature is enabled, the parameter vectorSize must be 2x the projSize argument passed to cudnnSetRNNDescriptor_v8(). Otherwise, it should be 2x the hiddenSize val…
- **`y`**：Output. Data pointer to the GPU memory associated with the RNN data descriptor yDesc. The vectors are expected to be laid out in memory according to the layout specified by yDesc. The elements in the tensor (including elements in the paddin…
- **`hDesc`**：Input. A tensor descriptor specifying layouts of the initial or final hidden state buffers (hx, hy). Hidden state data must be fully packed. The first dimension of the tensor depends on the dirMode argument passed to the cudnnSetRNNDescript…
- If dirMode is CUDNN_UNIDIRECTIONAL, then the first dimension should match the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If dirMode is CUDNN_BIDIRECTIONAL, then the first dimension should be double the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If RNN mode is CUDNN_LSTM and LSTM projection is enabled, the third dimension must match the projSize argument.
- Otherwise, the third dimension must match the hiddenSize argument passed to the cudnnSetRNNDescriptor_v8() call used to initialize rnnDesc.
- **`hx`**：Input. Pointer to the GPU buffer with the RNN initial hidden state. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is passed, the initial hidden state of the network will be initialized to zero.
- **`hy`**：Output. Pointer to the GPU buffer where the final RNN hidden state should be stored. Data dimensions are described by the hDesc tensor descriptor. If a NULL pointer is passed, the final hidden state of the network will not be saved.
- **`cDesc`**：Input. For LSTM networks only. This argument should be NULL for RELU, TANH, or GRU cell types. cDesc is a tensor descriptor specifying layouts of the initial or final cell state buffers (cx, cy) used byLSTM networks. Cell state data must be…
- If dirMode is CUDNN_UNIDIRECTIONAL the first dimension should match the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- If dirMode is CUDNN_BIDIRECTIONAL the first dimension should match double the numLayers argument passed to cudnnSetRNNDescriptor_v8().
- **`cx`**：Input. For LSTM networks only. Pointer to the GPU buffer with the initial LSTM state data. Data dimensions are described by the cDesc tensor descriptor. If a NULL pointer is passed, the initial cell state of the network will be initialized…
- **`cy`**：Output. For LSTM networks only. Pointer to the GPU buffer where final LSTM state data should be stored. Data dimensions are described by the cDesc tensor descriptor. If a NULL pointer is passed, the final LSTM cell state will not be saved.
- **`weightSpaceSize`**：Input. Specifies the size in bytes of the provided weight space buffer.
- **`weightSpace`**：Input. Address of the weight space buffer in GPU memory.
- **`workSpaceSize`**：Input. Specifies the size in bytes of the provided workspace buffer.
- **`workSpace`**：Input/Output. Address of the workspace buffer in GPU memory to store temporary data.
- **`reserveSpaceSize`**：Input. Specifies the size in bytes of the reserve-space buffer.
- **`reserveSpace`**：Input/Output. Address of the reserve-space buffer in GPU memory.
Returns

- **`CUDNN_STATUS_SUCCESS`**：No errors were detected while processing API input arguments and launching GPU kernels.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, or CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H is specified CUDNN_RNN_ALGO_PERSIST_STA…
- variable sequence length input is passed while CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, or CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H is specified
- CUDNN_RNN_ALGO_PERSIST_STATIC or CUDNN_RNN_ALGO_PERSIST_DYNAMIC is requested on pre-Pascal devices
- the ‘double’ floating point type is used for input/output and the CUDNN_RNN_ALGO_PERSIST_STATIC algo
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or incompatible input argument was encountered. Some examples include: some input descriptors are NULL at least one of the settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descriptors is invalid weightSpaceSize, workSpaceSize,…
- some input descriptors are NULL
- at least one of the settings in rnnDesc, xDesc, yDesc, hDesc, or cDesc descriptors is invalid
- weightSpaceSize, workSpaceSize, or reserveSpaceSize is too small
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The process of launching a GPU kernel returned an error, or an earlier kernel did not complete successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The function was unable to allocate CPU memory.

### cudnnRNNGetClip_v8()

This function has been deprecated in cuDNN 9.0; use cudnnRNNGetClip_v9() instead.

Retrieves the current LSTM cell clipping parameters, and stores them in the arguments provided. The user can assign NULL to any pointer except rnnDesc when the retrieved value is not needed. The function does not check the validity of retrieved parameters.

```c
cudnnStatus_t cudnnRNNGetClip_v8(
    cudnnRNNDescriptor_t rnnDesc,
    cudnnRNNClipMode_t *clipMode,
    cudnnNanPropagation_t *clipNanOpt,
    double *lclip,
    double *rclip);
```

Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Output. Pointer to the location where the retrieved cudnnRNNClipMode_t value is stored. The clipMode can be CUDNN_RNN_CLIP_NONE in which case no LSTM cell state clipping is being performed; or CUDNN_RNN_CLIP_MINMAX, in which case the cell s…
- **`clipNanOpt`**：Output. Pointer to the location where the retrieved cudnnNanPropagation_t value is stored.
- **`lclip, rclip`**：Output. Pointers to the location where the retrieved LSTM cell clipping range [lclip, rclip] is stored.
Returns

- **`CUDNN_STATUS_SUCCESS`**：LSTM clipping parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc was NULL).

### cudnnRNNGetClip_v9()

Retrieves the current LSTM cell clipping parameters, and stores them in the arguments provided. The user can assign NULL to any pointer except rnnDesc when the retrieved value is not needed. The function does not check the validity of retrieved parameters.

```c
cudnnStatus_t cudnnRNNGetClip_v9(
    cudnnRNNDescriptor_t rnnDesc,
    cudnnRNNClipMode_t *clipMode,
    double *lclip,
    double *rclip);
```

Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Output. Pointer to the location where the retrieved cudnnRNNClipMode_t value is stored. The clipMode can be CUDNN_RNN_CLIP_NONE in which case no LSTM cell state clipping is being performed; or CUDNN_RNN_CLIP_MINMAX, in which case the cell s…
- **`lclip, rclip`**：Output. Pointers to the location where the retrieved LSTM cell clipping range [lclip, rclip] is stored.
Returns

- **`CUDNN_STATUS_SUCCESS`**：LSTM clipping parameters were successfully retrieved from the RNN descriptor.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found (rnnDesc was NULL).

### cudnnRNNSetClip_v8()

This function has been deprecated in cuDNN 9.0; use cudnnRNNSetClip_v9() instead.

Sets the LSTM cell clipping mode. The LSTM clipping is disabled by default. When enabled, clipping is applied to all layers. This cudnnRNNSetClip_v8() function does not affect the work, reserve, and weight-space buffer sizes and may be called multiple times.

```c
cudnnStatus_t cudnnRNNSetClip_v8(
    cudnnRNNDescriptor_t rnnDesc,
    cudnnRNNClipMode_t clipMode,
    cudnnNanPropagation_t clipNanOpt,
    double lclip,
    double rclip);
```

Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Input. Enables or disables the LSTM cell clipping. When clipMode is set to CUDNN_RNN_CLIP_NONE no LSTM cell state clipping is performed. When clipMode is CUDNN_RNN_CLIP_MINMAX the cell state activation to other units is clipped.
- **`clipNanOpt`**：Input. When set to CUDNN_PROPAGATE_NAN (see the description for cudnnNanPropagation_t), NaN is propagated from the LSTM cell, or it can be set to one of the clipping range boundary values, instead of propagating.
- **`lclip, rclip`**：Input. The range [lclip, rclip] to which the LSTM cell clipping should be set.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function completed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found, for example: rnnDesc was NULL lclip > rclip either lclip or rclip is NaN
- rnnDesc was NULL
- lclip > rclip
- either lclip or rclip is NaN

### cudnnRNNSetClip_v9()

Sets the LSTM cell clipping mode. The LSTM clipping is disabled by default. When enabled, clipping is applied to all layers. This cudnnRNNSetClip_v8() function does not affect the work, reserve, and weight-space buffer sizes and may be called multiple times.

```c
cudnnStatus_t cudnnRNNSetClip_v9(
    cudnnRNNDescriptor_t rnnDesc,
    cudnnRNNClipMode_t clipMode,
    double lclip,
    double rclip);
```

Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`clipMode`**：Input. Enables or disables the LSTM cell clipping. When clipMode is set to CUDNN_RNN_CLIP_NONE no LSTM cell state clipping is performed. When clipMode is CUDNN_RNN_CLIP_MINMAX the cell state activation to other units is clipped.
- **`lclip, rclip`**：Input. The range [lclip, rclip] to which the LSTM cell clipping should be set.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function completed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found, for example: rnnDesc was NULL lclip > rclip either lclip or rclip is NaN
- rnnDesc was NULL
- lclip > rclip
- either lclip or rclip is NaN

---
上一篇：[[cuDNN940-API-Ch05-AdvLibrary]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch05-AdvLibrary-P3]]
