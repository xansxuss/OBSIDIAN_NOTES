---
title: cuDNN 9.4.0 API Reference 05 - cudnn_adv Library（第 3/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-adv-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 5 篇：cudnn_adv Library（第 3/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 5. cudnn_adv Library（第 3/3 部分）

> 官方頁面：API Reference › cudnn_adv Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### cudnnSetAttnDescriptor()

This function has been deprecated in cuDNN 9.0.

This function configures a multihead attention descriptor that was previously created using the cudnnCreateAttnDescriptor() function. The function sets attention parameters that are necessary to compute internal buffer sizes, dimensions of weight and bias tensors, or to select optimized code paths.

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

Input sequence data descriptors in cudnnMultiHeadAttnForward(), cudnnMultiHeadAttnBackwardData(), and cudnnMultiHeadAttnBackwardWeights() functions are checked against the configuration parameters stored in the attention descriptor. Some parameters must match exactly while max arguments such as maxBatchSize or qoMaxSeqLength establish upper limits for the corresponding dimensio…

The multihead attention model can be described by the following equations:

\(\textbf{h}_{i}=\left( \textbf{W}_{V,i} \textbf{V}\right)softmax\left( smScaler\left( \textbf{K}^{\textbf{T}}\mathrm{\textbf{W}}_{K,i}^{T} \right)\left( \textbf{W}_{Q,i} \textbf{q}\right) \right), for i=0 \cdots nHeads -1\)

\(MultiHeadAttn\left( \textbf{q},\textbf{K},\textbf{V},\textbf{W}_{Q},\textbf{W}_{K},\textbf{W}_{V},\textbf{W}_{O} \right)=\sum_{i=0}^{nHeads-1}\textbf{W}_{O,i}\textbf{h}_{i}\)

Where:

- nHeads is the number of independent attention heads that evaluate h i vectors
- q is a primary input, a single query column vector
- K, V are two matrices of key and value column vectors
The lengths of query, key, and value vectors are defined by the qSize, kSize, and vSize arguments respectively.

For simplicity, the above equations are presented using a single embedding vector q but the cuDNN API can handle multiple q candidates in the beam search scheme, process q vectors from multiple sequences bundled into a batch, or automatically iterate through all embedding vectors (time-steps) of a sequence. Thus, in general, q, K, V inputs are tensors with additional pieces of…

In some publications, W O,i matrices are combined into one output projection matrix and h i vectors are merged explicitly into a single vector. This is an equivalent notation. In the cuDNN library, W O,i matrices are conceptually treated the same way as W Q,i, W K,i, or W V,i input projection weights. Refer to the description of the cudnnGetMultiHeadAttnWeights() function for m…

Weight matrices W Q,i, W K,i, W V,i, and W O,i play similar roles, adjusting vector lengths in q, K, V inputs and in the multihead attention final output. The user can disable any or all projections by setting qProjSize, kProjSize, vProjSize, or oProjSize arguments to zero.

Embedding vector sizes in q, K, V and the vector lengths after projections need to be selected in such a way that matrix multiplications described above are feasible. Otherwise, CUDNN_STATUS_BAD_PARAM is returned by the cudnnSetAttnDescriptor() function. All four weight matrices are used when it is desirable to maintain rank deficiency \(\textbf{W}_{KQ,i}=\mathrm{\textbf{W}}_{K…

For each attention head, weight matrix sizes are defined as follows:

- W Q,i - size [qProjSize x qSize], i = 0 .. nHeads-1
- W K,i - size [kProjSize x kSize], i = 0 .. nHeads-1, kProjSize=qProjSize
- W V,i - size [vProjSize x vSize], i = 0 .. nHeads-1
- W O,i - size [oProjSize x (vProjSize > 0 ? vProjSize : vSize)], i = 0 .. nHeads-1
When the output projection is disabled (oProjSize=0), the output vector length is nHeads * (vProjSize > 0 ? vProjSize : vSize), meaning, the output is a concatenation of all h i vectors. In the alternative interpretation, a concatenated matrix W O = [W O,0, W O,1, W O,2, …] forms the identity matrix.

Softmax is a normalized, exponential vector function that takes and outputs vectors of the same size. The multihead attention API utilizes softmax of the CUDNN_SOFTMAX_ACCURATE type to reduce the likelihood of the floating-point overflow.

The smScaler parameter is the softmax sharpening/smoothing coefficient. When smScaler=1.0, softmax uses the natural exponential function exp(x) or 2.7183*. When smScaler<1.0, for example smScaler=0.2, the function used by the softmax block will not grow as fast because exp(0.2*x) ≈ 1.2214 x.

The smScaler parameter can be adjusted to process larger ranges of values fed to softmax. When the range is too large (or smScaler is not sufficiently small for the given range), the output vector of the softmax block becomes categorical, meaning, one vector element is close to 1.0 and other outputs are zero or very close to zero. When this occurs, the Jacobian matrix of the so…

The qoMaxSeqLength, kvMaxSeqLength, maxBatchSize, and maxBeamSize arguments declare the maximum sequence lengths, maximum batch size, and maximum beam size respectively, in the cudnnSeqDataDescriptor_t containers. The actual dimensions supplied to forward and backward (gradient) API functions should not exceed the max limits. The max arguments should be set carefully because to…

The attnMode argument is treated as a binary mask where various on/off options are set. These options can affect the internal buffer sizes, enforce certain argument checks, select optimized code execution paths, or enable attention variants that do not require additional numerical arguments. An example of such options is the inclusion of biases in input and output projections.

The attnDropoutDesc and postDropoutDesc arguments are descriptors that define two dropout layers active in the training mode. The first dropout operation defined by attnDropoutDesc, is applied directly to the softmax output. The second dropout operation, specified by postDropoutDesc, alters the multihead attention output, just before the point where residual connections are add…

Note

The cudnnSetAttnDescriptor() function performs a shallow copy of attnDropoutDesc and postDropoutDesc, meaning, the addresses of both dropout descriptors are stored in the attention descriptor and not the entire structure. Therefore, the user should keep dropout descriptors during the entire life of the attention descriptor.

Parameters

- **`attnDesc`**：Output. Attention descriptor to be configured.
- **`attnMode`**：Input. Enables various attention options that do not require additional numerical values. Refer to the table below for the list of supported flags. The user should assign a preferred set of bitwise OR-ed flags to this argument.
- **`nHeads`**：Input. Number of attention heads.
- **`smScaler`**：Input. Softmax smoothing (1.0 >= smScaler >= 0.0) or sharpening (smScaler > 1.0) coefficient. Negative values are not accepted.
- **`dataType`**：Input. Data type used to represent attention inputs, attention weights and attention outputs.
- **`computePrec`**：Input.Compute precision.
- **`mathType`**：Input. NVIDIA Tensor Core settings.
- **`attnDropoutDesc`**：Input. Descriptor of the dropout operation applied to the softmax output. Refer to the table below for a list of unsupported features.
- **`postDropoutDesc`**：Input. Descriptor of the dropout operation applied to the multihead attention output, just before the point where residual connections are added. Refer to the table below for a list of unsupported features.
- **`qSize, kSize, vSize`**：Input. Q, K, V embedding vector lengths.
- **`qProjSize, kProjSize, vProjSize`**：Input. Q, K, V embedding vector lengths after input projections. Use zero to disable the corresponding projection.
- **`oProjSize`**：Input. The h i vector length after the output projection. Use zero to disable this projection.
- **`qoMaxSeqLength`**：Input. Largest sequence length expected in sequence data descriptors related to Q, O, dQ, and dO inputs and outputs.
- **`kvMaxSeqLength`**：Input. Largest sequence length expected in sequence data descriptors related to K, V, dK, and dV inputs and outputs.
- **`maxBatchSize`**：Input. Largest batch size expected in any cudnnSeqDataDescriptor_t container.
- **`maxBeamSize`**：Input. Largest beam size expected in any cudnnSeqDataDescriptor_t container.
Supported ``attnMode`` Flags

- **`CUDNN_ATTN_QUERYMAP_ALL_TO_ONE`**：Forward declaration of mapping between Q and K, V vectors when the beam size is greater than one in the Q input. Multiple Q vectors from the same beam bundle map to the same K, V vectors. This means that beam sizes in the K, V sets are equa…
- **`CUDNN_ATTN_QUERYMAP_ONE_TO_ONE`**：Forward declaration of mapping between Q and K, V vectors when the beam size is greater than one in the Q input. Multiple Q vectors from the same beam bundle map to different K, V vectors. This requires beam sizes in K, V sets to be the sam…
- **`CUDNN_ATTN_DISABLE_PROJ_BIASES`**：Use no biases in the attention input and output projections.
- **`CUDNN_ATTN_ENABLE_PROJ_BIASES`**：Use extra biases in the attention input and output projections. In this case the projected \(\bar{\textbf{K}}\) vectors are computed as \(\bar{\textbf{K}}_{i}=\textbf{W}_{K,i}\textbf{K}+\textbf{b}\ast \left[ 1,1,\cdots ,1 \right]_{1xn}\), w…
| dataType | computePrec | mathType |
|---|---|---|
| CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE | CUDNN_DEFAULT_MATH |
| CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT | CUDNN_DEFAULT_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION |
| CUDNN_DATA_HALF | CUDNN_DATA_HALF, CUDNN_DATA_FLOAT | CUDNN_DEFAULT_MATH, CUDNN_TENSOR_OP_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION |

Unsupported Features

- The paddingFill argument in cudnnSeqDataDescriptor_t is currently ignored by all multihead attention functions.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The attention descriptor was configured successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was encountered. Some examples include: post projection Q and K sizes were not equal dataType, computePrec, or mathType were invalid one or more of the following arguments were either negative or zero: nHeads, qSiz…
- post projection Q and K sizes were not equal
- dataType, computePrec, or mathType were invalid
- one or more of the following arguments were either negative or zero: nHeads, qSize, kSize, vSize, qoMaxSeqLength, kvMaxSeqLength, maxBatchSize, maxBeamSize
- one or more of the following arguments were negative: qProjSize, kProjSize, vProjSize, smScaler
- **`CUDNN_STATUS_NOT_SUPPORTED`**：A requested option or a combination of input arguments is not supported.

### cudnnSetCTCLossDescriptor()

This function has been deprecated in cuDNN 9.0; use cudnnSetCTCLossDescriptor_v9() instead.

This function sets a CTC loss function descriptor. Refer to the extended version cudnnSetCTCLossDescriptorEx() to set the input normalization mode.

```c
cudnnStatus_t cudnnSetCTCLossDescriptor(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType)
```

When the extended version cudnnSetCTCLossDescriptorEx() is used with normMode set to CUDNN_LOSS_NORMALIZATION_NONE and the gradMode set to CUDNN_NOT_PROPAGATE_NAN, then it is the same as the current function cudnnSetCTCLossDescriptor(), meaning:

```c
cudnnSetCtcLossDescriptor(*) = cudnnSetCtcLossDescriptorEx(*, normMode=CUDNN_LOSS_NORMALIZATION_NONE, gradMode=CUDNN_NOT_PROPAGATE_NAN)
```

Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### cudnnSetCTCLossDescriptor_v8()

This function has been deprecated in cuDNN 9.0; use cudnnSetCTCLossDescriptor_v9() instead.

Many CTC API functions are updated in v8 to support CUDA graphs. In order to do so, a new parameter is needed, maxLabelLength. Now that label and input data are assumed to be in GPU memory, this information is not otherwise readily available.

```c
cudnnStatus_t cudnnSetCTCLossDescriptor_v8(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType,
    cudnnLossNormalizationMode_t    normMode,
    cudnnNanPropagation_t           gradMode,
    int                             maxLabelLength)
```

Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
- **`normMode`**：Input. Input normalization type for this CTC loss function. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Input. NaN propagation type for this CTC loss function. For L the sequence length, R the number of repeated letters in the sequence, and T the length of sequential data, the following applies: when a sample with L+R > T is encountered durin…
- **`maxLabelLength`**：Input. The maximum label length from the labels data.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### cudnnSetCTCLossDescriptor_v9()

This function sets a CTC loss function descriptor.

```c
cudnnStatus_t cudnnSetCTCLossDescriptor_v9(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType,
    cudnnLossNormalizationMode_t    normMode,
    cudnnCTCGradMode_t              ctcGradMode,
    int                             maxLabelLength)
```

Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
- **`normMode`**：Input. Input normalization type for this CTC loss function. For more information, refer to cudnnLossNormalizationMode_t.
- **`ctcGradMode`**：Behavior for out of boundary (OOB) samples. OOB samples are samples where L+R > T is encountered during the gradient calculation. If ctcGradMode is set to CUDNN_CTC_SKIP_OOB_GRADIENTS, then the CTC loss function does not write to the gradie…
- If ctcGradMode is set to CUDNN_CTC_SKIP_OOB_GRADIENTS, then the CTC loss function does not write to the gradient buffer for that sample. Instead, the current values, even not finite, are retained.
- If ctcGradMode is set to CUDNN_CTC_ZERO_OOB_GRADIENTS, then the gradient for that sample is set to zero. This guarantees a finite gradient.
- **`maxLabelLength`**：Input. The maximum label length from the labels data.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### cudnnSetCTCLossDescriptorEx()

This function has been deprecated in cuDNN 9.0; use cudnnSetCTCLossDescriptor_v9() instead.

This function is an extension of cudnnSetCTCLossDescriptor(). This function provides an additional interface normMode to set the input normalization mode for the CTC loss function, and gradMode to control the NaN propagation type.

```c
cudnnStatus_t cudnnSetCTCLossDescriptorEx(
    cudnnCTCLossDescriptor_t        ctcLossDesc,
    cudnnDataType_t                 compType,
    cudnnLossNormalizationMode_t    normMode,
    cudnnNanPropagation_t           gradMode)
```

When this function cudnnSetCTCLossDescriptorEx() is used with normMode set to CUDNN_LOSS_NORMALIZATION_NONE and the gradMode set to CUDNN_NOT_PROPAGATE_NAN, then it is the same as cudnnSetCTCLossDescriptor(), meaning:

```c
cudnnSetCtcLossDescriptor(*) = cudnnSetCtcLossDescriptorEx(*, normMode=CUDNN_LOSS_NORMALIZATION_NONE, gradMode=CUDNN_NOT_PROPAGATE_NAN)
```

Parameters

- **`ctcLossDesc`**：Output. CTC loss descriptor to be set.
- **`compType`**：Input. Compute type for this CTC loss function.
- **`normMode`**：Input. Input normalization type for this CTC loss function. For more information, refer to cudnnLossNormalizationMode_t.
- **`gradMode`**：Input. NaN propagation type for this CTC loss function. For L the sequence length, R the number of repeated letters in the sequence, and T the length of sequential data, the following applies: when a sample with L+R > T is encountered durin…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function returned successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the input parameters passed is invalid.

### cudnnSetRNNDataDescriptor()

This function initializes a previously created RNN data descriptor object. This data structure is intended to support the unpacked (padded) layout for input and output of extended RNN inference and training functions. A packed (unpadded) layout is also supported for backward compatibility.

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

Parameters

- **`RNNDataDesc`**：Input/Output. A previously created RNN descriptor. For more information, refer to cudnnRNNDataDescriptor_t.
- **`dataType`**：Input. The datatype of the RNN data tensor. For more information, refer to cudnnDataType_t.
- **`layout`**：Input. The memory layout of the RNN data tensor.
- **`maxSeqLength`**：Input. The maximum sequence length within this RNN data tensor. In the unpacked (padded) layout, this should include the padding vectors in each sequence. In the packed (unpadded) layout, this should be equal to the greatest element in seqL…
- **`batchSize`**：Input. The number of sequences within the mini-batch.
- **`vectorSize`**：Input. The vector length (embedding size) of the input or output tensor at each time-step.
- **`seqLengthArray`**：Input. An integer array with batchSize number of elements. Describes the length (number of time-steps) of each sequence. Each element in seqLengthArray must be greater than or equal to 0 but less than or equal to maxSeqLength. In the packed…
- **`paddingFill`**：Input. A user-defined symbol for filling the padding position in RNN output. This is only effective when the descriptor is describing the RNN output, and the unpacked layout is specified. The symbol should be in the host memory, and is inte…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The object was set successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Any one of these have occurred: dataType is not one of CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, CUDNN_DATA_DOUBLE. maxSeqLength is larger than 65535 (0xffff).
- dataType is not one of CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, CUDNN_DATA_DOUBLE.
- maxSeqLength is larger than 65535 (0xffff).
- **`CUDNN_STATUS_BAD_PARAM`**：Any one of these have occurred: RNNDataDesc is NULL. Any one of maxSeqLength, batchSize, or vectorSize is less than or equal to zero. An element of seqLengthArray is less than zero or greater than maxSeqLength. Layout is not one of CUDNN_RN…
- RNNDataDesc is NULL.
- Any one of maxSeqLength, batchSize, or vectorSize is less than or equal to zero.
- An element of seqLengthArray is less than zero or greater than maxSeqLength.
- Layout is not one of CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED, or CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The allocation of internal array storage has failed.

### cudnnSetRNNDescriptor_v8()

This function initializes a previously created RNN descriptor object. The RNN descriptor configured by cudnnSetRNNDescriptor_v8() was enhanced to store all information needed to compute the total number of adjustable weights/biases in the RNN model.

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

Parameters

- **`rnnDesc`**：Input. A previously initialized RNN descriptor.
- **`algo`**：Input. RNN algo (CUDNN_RNN_ALGO_STANDARD, CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_PERSIST_DYNAMIC, or CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H).
- **`cellMode`**：Input. Specifies the RNN cell type in the entire model (CUDNN_RNN_RELU, CUDNN_RNN_TANH, CUDNN_RNN_LSTM, CUDNN_RNN_GRU).
- **`biasMode`**：Input. Sets the number of bias vectors (CUDNN_RNN_NO_BIAS, CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_RNN_SINGLE_REC_BIAS, CUDNN_RNN_DOUBLE_BIAS). The two single bias settings are functionally the same for RELU, TANH, and LSTM cell types. For differe…
- **`dirMode`**：Input. Specifies the recurrence pattern: CUDNN_UNIDIRECTIONAL or CUDNN_BIDIRECTIONAL. In bidirectional RNNs, the hidden states passed between physical layers are concatenations of forward and backward hidden states.
- **`inputMode`**：Input. Specifies how the input to the RNN model is processed by the first layer. When inputMode is CUDNN_LINEAR_INPUT, original input vectors of size inputSize are multiplied by the weight matrix to obtain vectors of hiddenSize. When inputM…
- **`dataType`**：Input. Specifies data type for RNN weights/biases and input and output data.
- **`mathPrec`**：Input. This parameter is used to control the compute math precision in the RNN model. The following applies: For the input/output in FP16, the parameter mathPrec can be CUDNN_DATA_HALF or CUDNN_DATA_FLOAT. For the input/output in FP32, the…
- For the input/output in FP16, the parameter mathPrec can be CUDNN_DATA_HALF or CUDNN_DATA_FLOAT.
- For the input/output in FP32, the parameter mathPrec can only be CUDNN_DATA_FLOAT.
- For the input/output in FP64, double type, the parameter mathPrec can only be CUDNN_DATA_DOUBLE.
- **`mathType`**：Input. Sets the preferred option to use NVIDIA Tensor Cores accelerators on Volta (SM 7.0) or higher GPUs. When dataType is CUDNN_DATA_HALF, the mathType parameter can be CUDNN_DEFAULT_MATH or CUDNN_TENSOR_OP_MATH. The ALLOW_CONVERSION sett…
- When dataType is CUDNN_DATA_HALF, the mathType parameter can be CUDNN_DEFAULT_MATH or CUDNN_TENSOR_OP_MATH. The ALLOW_CONVERSION setting is treated the same as CUDNN_TENSOR_OP_MATH for this data type.
- When dataType is CUDNN_DATA_FLOAT, the mathType parameter can be CUDNN_DEFAULT_MATH or CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION. When the latter settings are used, original weights and intermediate results will be down-converted to CUDNN_DATA_…
- When dataType is CUDNN_DATA_DOUBLE, the mathType parameter can be CUDNN_DEFAULT_MATH.
- **`inputSize`**：Input. Size of the input vector in the RNN model. When the inputMode=CUDNN_SKIP_INPUT, the inputSize should match the hiddenSize value.
- **`hiddenSize`**：Input. Size of the hidden state vector in the RNN model. The same hidden size is used in all RNN layers.
- **`projSize`**：Input. The size of the LSTM cell output after the recurrent projection. When the LSTM projection is enabled, this value should be smaller than hiddenSize. When the LSTM projection is disabled, and for all other RNN cell types (CUDNN_RNN_REL…
- **`numLayers`**：Input. Number of stacked, physical layers in the deep RNN model. When dirMode= CUDNN_BIDIRECTIONAL, the physical layer consists of two pseudo-layers corresponding to forward and backward directions.
- **`dropoutDesc`**：Input. Handle to a previously created and initialized dropout descriptor. Dropout operation will be applied between physical layers. A single layer network will have no dropout applied. Dropout is used in the training mode only.
- **`auxFlags`**：Input. This argument is used to pass miscellaneous switches that do not require additional numerical values to configure the corresponding feature. In future cuDNN releases, this parameter will be used to extend the RNN functionality withou…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The RNN descriptor was configured successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was detected.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An incompatible or unsupported combination of input arguments was detected.

### cudnnSetSeqDataDescriptor()

This function has been deprecated in cuDNN 9.0.

This function initializes a previously created sequence data descriptor object. In the most simplified view, this descriptor defines dimensions (dimA) and the data layout (axes) of a four-dimensional tensor.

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

All four dimensions of the sequence data descriptor have unique identifiers that can be used to index the dimA[] array:

```c
CUDNN_SEQDATA_TIME_DIM
CUDNN_SEQDATA_BATCH_DIM
CUDNN_SEQDATA_BEAM_DIM
CUDNN_SEQDATA_VECT_DIM
```

For example, to express information that vectors in our sequence data buffer are five elements long, we need to assign dimA[CUDNN_SEQDATA_VECT_DIM]=5 in the dimA[] array.

The number of active dimensions in the dimA[] and axes[] arrays is defined by the nbDims argument. Currently, the value of this argument should be four. The actual size of the dimA[] and axes[] arrays should be declared using the CUDNN_SEQDATA_DIM_COUNT macro.

The cudnnSeqDataDescriptor_t container is treated as a collection of fixed length vectors that form sequences, similarly to words (vectors of characters) constructing sentences. The TIME dimension spans the sequence length. Different sequences are bundled together in a batch. A BATCH may be a group of individual sequences or beams. A BEAM is a cluster of alternative sequences o…

Every sequence can have a different length, even within the same beam, so vectors toward the end of the sequence can be just padding. The paddingFill argument specifies how the padding vectors should be written in output sequence data buffers. The paddingFill argument points to one value of type dataType that should be copied to all elements in padding vectors. Currently, the o…

It is assumed that a non-empty sequence always starts from the time index zero. The seqLengthArray[] must specify all sequence lengths in the container so the total size of this array should be dimA[CUDNN_SEQDATA_BATCH_DIM] * dimA[CUDNN_SEQDATA_BEAM_DIM]. Each element of the seqLengthArray[] array should have a non-negative value, less than or equal to dimA[CUDNN_SEQDATA_TIME_D…

```c
{batch_idx=0, beam_idx=0}
{batch_idx=0, beam_idx=1}
{batch_idx=1, beam_idx=0}
{batch_idx=1, beam_idx=1}
{batch_idx=2, beam_idx=0}
{batch_idx=2, beam_idx=1}
```

When dimA[CUDNN_SEQDATA_BATCH_DIM]=3 and dimA[CUDNN_SEQDATA_BEAM_DIM]=2.

Data stored in the cudnnSeqDataDescriptor_t container must comply with the following constraints:

- All data is fully packed. There are no unused spaces or gaps between individual vector elements or consecutive vectors.
- The most inner dimension of the container is the vector. In other words, the first contiguous group of dimA[CUDNN_SEQDATA_VECT_DIM] elements belongs to the first vector, followed by elements of the second vector, and so on.
The axes argument in the cudnnSeqDataDescriptor_t function is a bit more complicated. This array should have the same capacity as dimA[]. The axes[] array specifies the actual data layout in the GPU memory. In this function, the layout is described in the following way: as we move from one element of a vector to another in memory by incrementing the element pointer, what is the…

That corresponds to tensor dimensions:

```c
int dimA[CUDNN_SEQDATA_DIM_COUNT];
dimA[CUDNN_SEQDATA_TIME_DIM]  = 4;
dimA[CUDNN_SEQDATA_BATCH_DIM] = 3;
dimA[CUDNN_SEQDATA_BEAM_DIM]  = 2;
dimA[CUDNN_SEQDATA_VECT_DIM]  = 5;
```

Now, let’s initialize the axes[] array. Note that the most inner dimension is described by the last active element of axes[]. There is only one valid configuration here as we always traverse a full vector first. Thus, we need to write CUDNN_SEQDATA_VECT_DIM in the last active element of axes[].

```c
cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT];
axes[3] = CUDNN_SEQDATA_VECT_DIM;   // 3 = nbDims-1
```

Now, let’s work on the remaining three elements of axes[]. When we reach the end of the first vector, we jump to the next BEAM, therefore:

```c
axes[2] = CUDNN_SEQDATA_BEAM_DIM;
```

When we approach the end of the second vector, we move to the next batch, therefore:

```c
axes[1] = CUDNN_SEQDATA_BATCH_DIM;
```

The last (outermost) dimension is TIME:

```c
axes[0] = CUDNN_SEQDATA_TIME_DIM;
```

The four values of the axes[] array fully describe the data layout depicted in the figure.

The sequence data descriptor allows the user to select 3! = 6 different data layouts or permutations of BEAM, BATCH, and TIME dimensions. The multihead attention API supports all six layouts.

Parameters

- **`seqDataDesc`**：Output. Pointer to a previously created sequence data descriptor.
- **`dataType`**：Input. Data type of the sequence data buffer (CUDNN_DATA_HALF, CUDNN_DATA_FLOAT, or CUDNN_DATA_DOUBLE).
- **`nbDims`**：Input. Must be 4. The number of active dimensions in dimA[] and axes[] arrays. Both arrays should be declared to contain at least CUDNN_SEQDATA_DIM_COUNT elements.
- **`dimA[]`**：Input. Integer array specifying sequence data dimensions. Use the cudnnSeqDataAxis_t enumerated type to index all active dimA[] elements.
- **`axes[]`**：Input. Array of cudnnSeqDataAxis_t that defines the layout of sequence data in memory. The first nbDims elements of axes[] should be initialized with the outermost dimension in axes[0] and the innermost dimension in axes[nbDims-1].
- **`seqLengthArraySize`**：Input. Number of elements in the sequence length array, seqLengthArray[].
- **`seqLengthArray[]`**：Input. An integer array that defines all sequence lengths of the container.
- **`paddingFill`**：Input. Must be NULL. Pointer to a value of dataType that is used to fill up output vectors beyond the valid length of each sequence or NULL to ignore this setting.
Returns

- **`CUDNN_STATUS_SUCCESS`**：All input arguments were validated and the sequence data descriptor was successfully updated.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid input argument was found. Some examples include: seqDataDesc=NULL dateType was not a valid type of cudnnDataType_t nbDims was negative or zero seqLengthArraySize did not match the expected length some elements of seqLengthArray[]…
- seqDataDesc=NULL
- dateType was not a valid type of cudnnDataType_t
- nbDims was negative or zero
- seqLengthArraySize did not match the expected length
- some elements of seqLengthArray[] were invalid
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported input argument was encountered. Some examples include: nbDims is not equal to 4 paddingFill is not NULL
- nbDims is not equal to 4
- paddingFill is not NULL
- **`CUDNN_STATUS_ALLOC_FAILED`**：Failed to allocate storage for the sequence data descriptor object.
---
上一篇：[[cuDNN940-API-Ch05-AdvLibrary-P2]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：（最後一篇）
